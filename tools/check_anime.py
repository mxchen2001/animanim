"""Score a drawn face against a corpus of anime faces, and suggest proportions that fit it better.

    python tools/check_anime.py --character examples/turnaround.py:KAITO --style modern
    python tools/check_anime.py --character examples/turnaround.py:KAITO --style modern --tune

``check_anatomy.py`` asks if a face could be a real head. This asks if it looks like anime: whether
each proportion lies within the range of the faces in ``anime_faces.json``, at every angle. Lengths
are in percent of the height from the eyes to the chin. A measure outside the range isn't wrong, as
a style may want it there, but it should be on purpose.

``--like`` compares with some of the faces only, by name. ``--extra`` adds faces of your own, from
a file of landmarks like those that ``compare_face.py`` reads. ``--tune`` looks for the ``Face``
values that come closest to the middle of the chosen faces, and prints them. ``-o`` saves a picture
of the face at every angle, with the tuned one below it, and with ``--sheets``, the folder that
``build_corpus.py`` wrote, the most alike of the models below that.
"""

import argparse
import json
import runpy
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import skia

sys.path.insert(0, str(Path(__file__).parent))
from compare_face import FLAT, as_drawn, measure

from animanim import Character, Config, Scene, styles

CORPUS = Path(__file__).with_name("anime_faces.json")
ANGLES = (0, 15, 25, 35, 45, 55, 65, 75, 90)
#: How far a view may be turned from an angle and still count for it, in degrees.
NEAR = 5
#: The fewest faces that make a range.
ENOUGH = 4
#: What ``--tune`` may change, and how far.
KNOBS = {
    "chin": (0.75, 1.3),
    "jaw": (0.85, 1.15),
    "eye_width": (0.7, 1.4),
    "eye_height": (0.3, 1.4),
    "eye_spacing": (0.8, 1.2),
    "eye_level": (-0.25, 0.15),
    "iris": (0.5, 1.4),
    "brow_level": (-0.2, 0.2),
    "nose_level": (-0.2, 0.2),
    "mouth": (0.5, 1.4),
}


def measures(view: dict) -> dict[str, float]:
    """The proportions of a view, given as landmarks with y downwards and the head turned right.

    Landmarks that a drawing hides are left out, and so are the measures that need them.
    """
    eye, size = view["eye"], (view["chin"] - view["eye"]) / 100
    found = {}

    def width(pair):
        return (pair[1] - pair[0]) / size

    def middle(pair):
        return (pair[0] + pair[1]) / 2

    if "nose" in view:
        found["nose height"] = (view["nose"] - eye) / size
    found["mouth height"] = (view["mouth"] - eye) / size
    found["near eye width"] = width(view["near"])
    if "lids" in view:
        found["eye height"] = width(view["lids"])
    if "iris" in view:
        found["iris / eye width"] = 100 * width(view["iris"]) / width(view["near"])
    if "brow" in view:
        found["brow above eye"] = (eye - view["brow"]) / size
    if "ear" in view:
        found["ear top"] = (view["ear"][2] - eye) / size
        found["ear bottom"] = (view["ear"][3] - eye) / size
    if "far" in view:
        found["far eye / near eye"] = 100 * width(view["far"]) / width(view["near"])
    if view["yaw"] == 0:
        found["gap between eyes"] = (view["far"][0] - view["near"][1]) / size
        if "lips" in view:
            found["mouth width"] = width(view["lips"])
        if "sides" in view:
            found["face width at eyes"] = width(view["sides"][:2])
            found["face width at mouth"] = width(view["sides"][2:])
    elif "edge" in view:
        edge = view["edge"]
        found["near eye from edge"] = (edge - middle(view["near"])) / size
        if "far" in view:
            found["far eye from edge"] = (edge - middle(view["far"])) / size
        if "ear" in view:
            found["ear from edge"] = (edge - middle(view["ear"])) / size
        if "mid" in view and view["yaw"] < 80:  # In profile they are the edge.
            found["nose from edge"] = (edge - view["mid"][0]) / size
            found["mouth from edge"] = (edge - view["mid"][1]) / size
        if "chin_x" in view:
            found["chin from edge"] = (edge - view["chin_x"]) / size
        if "tip" in view:
            found["nose sticks out"] = (view["tip"] - edge) / size
    return found


def facing_right(view: dict) -> dict:
    """The view with the head turned to the right, mirrored if it was turned to the left."""
    if view["yaw"] >= 0:
        return view
    flipped = dict(view, yaw=-view["yaw"])
    for name in ("near", "far", "iris", "lips", "hair"):
        if name in view:
            flipped[name] = [-view[name][1], -view[name][0]]
    if "ear" in view:
        flipped["ear"] = [-view["ear"][1], -view["ear"][0], *view["ear"][2:]]
    for name in ("edge", "tip", "chin_x"):
        if name in view:
            flipped[name] = -view[name]
    if "mid" in view:
        flipped["mid"] = [-x for x in view["mid"]]
    return flipped


def load(extra=(), like=()) -> list[dict]:
    """The faces of the corpus, and of files with more of them."""
    faces = json.loads(CORPUS.read_text())["faces"]
    for path in extra:
        data = json.loads(Path(path).read_text())
        faces += data["faces"] if "faces" in data else [{"name": Path(path).stem, **data}]
    if like:
        if unknown := set(like) - {face["name"] for face in faces}:
            raise SystemExit(f"no face called {', '.join(sorted(unknown))} in the corpus")
        faces = [face for face in faces if face["name"] in like]
    return faces


def ranges(faces, enough: int = ENOUGH) -> dict[int, dict[str, dict[str, float]]]:
    """For each angle and measure, the value of each face that shows it."""
    table = {yaw: defaultdict(dict) for yaw in ANGLES}
    for face in faces:
        for view in map(facing_right, face["views"]):
            yaw = min(ANGLES, key=lambda angle: abs(angle - view["yaw"]))
            if abs(yaw - view["yaw"]) <= NEAR:
                for name, value in measures(view).items():
                    # A face seen from both sides counts once.
                    seen = table[yaw][name].setdefault(face["name"], [])
                    seen.append(value)
    return {
        yaw: {
            name: {face: float(np.mean(values)) for face, values in row.items()}
            for name, row in rows.items()
            if len(row) >= enough
        }
        for yaw, rows in table.items()
    }


def landmarks(hero: Character, yaw: float) -> dict:
    """The landmarks of a drawing that has been prepared at that angle, as the corpus has them."""
    marks, face = measure(hero, yaw), hero.face
    (_, cy), (_, y), wide, tall, _ = hero._eyes[-1]
    view = {
        "yaw": yaw,
        "eye": -y,
        "lids": (-y - 0.29 * face.eye_height * tall, -y + 0.29 * face.eye_height * tall),
        "near": marks["near"],
        "chin": -marks["chin"],
        "chin_x": marks["chin_x"],
        # The corpus has the base of the nose, which is a little below the mark drawn for it.
        "nose": -(hero._lower(-0.65) + face.nose_level + hero._cheat("lift")),
        "mouth": -marks["mouth"],
        "ear": (*marks["ear"][:2], -marks["ear"][2], -marks["ear"][3]),
        "brow": -y - (0.29 + 0.3 * (face.eye_height - 1) + face.brow_level + face.eye_level - cy),
        "mid": [
            hero._on_head([(0, hero._lower(-0.56) + face.nose_level)], part="nose")[0][0],
            hero._on_head([(0, hero._lower(-0.82))], part="mouth")[0][0],
        ],
    }
    # From the side the iris is drawn at the very front, so it has no width to compare there.
    if yaw < 60:
        iris = 0.165 * hero.iris_size * face.iris * hero.design.iris * face.eye_width * wide
        view["iris"] = (-iris, iris)
    if hero._eye_seen(1):
        view["far"] = marks["far"]
    if yaw:
        view["edge"], view["tip"] = marks["edge"], marks["tip"]
    else:
        across = [float(hero._edge(-view[name])) for name in ("eye", "mouth")]
        view["sides"] = -across[0], across[0], -across[1], across[1]
        lips = [x for x, _ in hero._marks["mouth"]]
        view["lips"] = min(lips), max(lips)
    return view


def drawn(design, style, angles=ANGLES) -> dict[int, dict[str, float]]:
    table, design = {}, as_drawn(design)
    for yaw in angles:
        hero = Character(design).turn_to(yaw)
        hero.prepare(style)
        table[yaw] = measures(landmarks(hero, yaw))
    return table


def spread(values) -> tuple[float, float, float]:
    """The low end, middle and high end of a measure."""
    return tuple(np.percentile(list(values), (0, 50, 100)))


def check(ours: dict, corpus: dict) -> tuple[float, list[tuple[float, str]]]:
    """How far the drawing lies outside the ranges on average, and where, worst first."""
    outside = []
    for yaw, rows in corpus.items():
        for name in rows.keys() & ours.get(yaw, {}).keys():
            low, _, high = spread(rows[name].values())
            value = ours[yaw][name]
            off = max(low - value, value - high, 0)
            text = f"{name} at {yaw}°: {value:.0f}, corpus {low:.0f} to {high:.0f}"
            outside.append((off, text))
    outside.sort(key=lambda item: (-item[0], item[1]))
    average = float(np.mean([off for off, _ in outside])) if outside else 0.0
    return average, [item for item in outside if item[0] >= 1]


def nearest(ours: dict, corpus: dict) -> list[tuple[float, str]]:
    """The faces of the corpus from the most to the least alike, with the average difference."""
    apart = defaultdict(list)
    for yaw, rows in corpus.items():
        for name in rows.keys() & ours.get(yaw, {}).keys():
            for face, value in rows[name].items():
                apart[face].append(abs(value - ours[yaw][name]))
    most = max(map(len, apart.values()))
    # A drawing from one angle can't be compared with a head from nine.
    return sorted((float(np.mean(v)), k) for k, v in apart.items() if len(v) > most / 2)


def tune(design, style, corpus, angles=(0, 45), rounds: int = 8) -> dict[str, float]:
    """The values of ``Face`` that bring a style closest to the middle of the corpus."""
    design = as_drawn(design)
    face = design.face or style.face
    names = list(KNOBS)
    low, high = np.array(list(KNOBS.values())).T
    now = start = np.clip([getattr(face, name) for name in names], low, high)
    goals = [
        (yaw, name, spread(values.values()))
        for yaw in angles
        for name, values in corpus[yaw].items()
    ]

    def miss(values):
        change = dict(zip(names, map(float, values), strict=True))
        if design.face is None:
            ours = drawn(design, style.but(face=change), angles)
        else:
            changed = style.but(face={**vars(design.face), **change}).face
            ours = drawn(design.but(face=changed), style, angles)
        # A measure on which the faces agree counts for more.
        gaps = [
            (ours[yaw][name] - middle) / max(top - bottom, 5)
            for yaw, name, (bottom, middle, top) in goals
            if name in ours[yaw]
        ]
        # Knobs that hardly matter stay where they are.
        return np.array([*gaps, *(0.15 * (values - start) / (high - low))])

    gaps, step = miss(now), (high - low) / 50
    for _ in range(rounds):
        slopes = np.stack(
            [(miss(now + np.eye(len(now))[i] * step[i]) - gaps) / step[i] for i in range(len(now))],
            axis=1,
        )
        move = np.linalg.lstsq(slopes, -gaps, rcond=None)[0]
        for share in (1, 0.5, 0.25, 0.1):
            trial = np.clip(now + move * share, low, high)
            after = miss(trial)
            if after @ after < gaps @ gaps * 0.999:
                now, gaps = trial, after
                break
        else:
            break
    return dict(zip(names, np.round(now, 3).tolist(), strict=True))


def draw(faces, model: Path | None, output: Path, cell: int = 400):
    """Each ``(design, style)`` in a row, and a model without hair, all with one size of face."""
    surface = skia.Surface(cell * len(ANGLES), cell * (len(faces) + bool(model)))
    canvas, size, level = surface.getCanvas(), cell * 0.36, cell * 0.5
    canvas.clear(skia.ColorWHITE)
    smooth = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
    for row, (design, style) in enumerate(faces):
        design = as_drawn(design)
        for i, yaw in enumerate(ANGLES):
            hero = Character(design).turn_to(yaw)
            hero.prepare(style)
            marks, head = measure(hero, yaw), hero.face.head
            scene = Scene(Config(cell, cell))
            scene.style, scene.background = style.but(finish=FLAT), "white"
            scale = size / ((marks["eye"] - marks["chin"]) * head) / (cell / 8)
            height = (0.5 - level / cell) * 8
            height -= (marks["eye"] * head + hero.face.neck_length) * scale
            scene.add(Character(design).turn_to(yaw).scale(scale).place(0, height))
            picture = skia.Image.fromarray(scene.snapshot(), colorType=skia.kRGBA_8888_ColorType)
            canvas.drawImage(picture, i * cell, row * cell)
    if model:
        data = json.loads(model.read_text())
        sheet, (wide, tall) = skia.Image.open(str(model.parent / data["image"])), data["cell"]
        for i, view in enumerate(data["views"]):
            scale = size / (view["chin"] - view["eye"])
            place = skia.Rect.MakeXYWH(i * cell, len(faces) * cell, cell, cell)
            canvas.save()
            canvas.clipRect(place)
            canvas.translate((i + 0.5) * cell, len(faces) * cell + level)
            canvas.scale(scale, scale)
            source = skia.Rect.MakeXYWH(i * wide, tall, wide, tall)  # The row without hair.
            target = skia.Rect.MakeXYWH(-wide / 2, -view["eye"], wide, tall)
            canvas.drawImageRect(sheet, source, target, smooth)
            canvas.restore()
    surface.makeImageSnapshot().save(str(output), skia.kPNG)


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--character", required=True, help="a Design, as path/to/file.py:NAME")
    parser.add_argument("--style", default="cinematic")
    parser.add_argument("--like", nargs="+", default=(), help="names of faces to compare with")
    parser.add_argument("--extra", nargs="+", default=(), help="files with more faces")
    parser.add_argument("--tune", action="store_true", help="suggest values for Face")
    parser.add_argument("--sheets", type=Path, help="folder with pictures of the models")
    parser.add_argument("-o", "--output", type=Path, help="save a picture")
    args = parser.parse_args()

    path, _, name = args.character.rpartition(":")
    design = as_drawn(runpy.run_path(path)[name])
    style = getattr(styles, args.style.upper().replace("-", "_"))
    corpus = ranges(load(args.extra, args.like), 1 if args.like else ENOUGH)
    ours = drawn(design, style)
    print(f"{'low / middle / high = ours':28}" + "".join(f"{yaw:>18}°" for yaw in ANGLES))
    for name in sorted({name for rows in corpus.values() for name in rows}):
        cells = []
        for yaw in ANGLES:
            if name in corpus[yaw] and name in ours[yaw]:
                low, middle, high = spread(corpus[yaw][name].values())
                cells.append(f"{low:.0f} / {middle:.0f} / {high:.0f} = {ours[yaw][name]:.0f}")
            else:
                cells.append("")
        print(f"{name:28}" + "".join(f"{text:>19}" for text in cells))
    average, outside = check(ours, corpus)
    print(f"\non average {average:.1f} outside the range, and furthest at:")
    print("\n".join(f"  {text}" for _, text in outside[:12]) or "  nothing")
    alike = nearest(ours, corpus)
    print("most like: " + ", ".join(f"{face} ({apart:.0f})" for apart, face in alike[:4]))
    faces = [(design, style)]
    if args.tune:
        better = tune(design, style, corpus)
        if design.face is None:
            tuned = design, style.but(face=better)
        else:
            changed = style.but(face={**vars(design.face), **better}).face
            tuned = design.but(face=changed), style
        after = drawn(*tuned)
        faces.append(tuned)
        inside = ", ".join(f"{name}={value:g}" for name, value in better.items())
        print(f"\nface=Face({inside})")
        print(f"brings that down to {check(after, corpus)[0]:.1f}. Look at it before you keep it.")
    if args.output:
        sheets = [args.sheets / f"{face}.json" for _, face in alike] if args.sheets else []
        draw(faces, next((sheet for sheet in sheets if sheet.exists()), None), args.output)
        print(f"picture in {args.output}")


if __name__ == "__main__":
    main()
