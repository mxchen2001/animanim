"""Search the proportions of a face for the ones that look most natural, at every angle.

    python tools/search_faces.py -o found.json --picture found.png
    python tools/search_faces.py --check

Each eye shape gets its own search, as each suits a different character. For one eye shape, some
hundred faces with random proportions are built and measured at every angle. The measures change
smoothly with the proportions, so curves through them can stand in for the faces, which makes it
possible to score every point of a fine grid. The best of the grid are then built and measured for
real, and the ones that differ most from each other are kept.

A face scores 100 if every measure lies where most of the faces in ``anime_faces.json`` have it.
From the front the drawings count for most, as the models have smaller eyes that are further apart.
Some measures compare parts with each other, such as the gap between the eyes with their width,
because a face can have every part in range and still look odd.

``--check`` scores the presets of the library instead. A score only finds what is unusual, so look
at the picture before you keep a face.
"""

import argparse
import itertools
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import check_anime
import numpy as np
import skia

from animanim import FACES, Character, Config, Design, Scene, styles
from animanim.sculpt import EAR, IRIS, LASH, SKIN, WHITE, Sheet, head_mesh
from animanim.style import Face

ANGLES = (0, 15, 25, 35, 45, 65, 90)
#: What the search may change, and the values on the grid.
GRID = {
    "eye_height": (0.7, 0.85, 1.0, 1.15, 1.3),
    "eye_width": (0.95, 1.1, 1.25),
    "eye_spacing": (0.8, 0.88, 0.96, 1.04),
    "iris": (0.65, 0.75, 0.85, 0.95),
    "iris_out": (0.0, 0.05, 0.1),
    "iris_tall": (1.0, 1.15, 1.3),
    "chin": (0.8, 0.9, 1.0, 1.1),
    "jaw": (0.92, 1.0, 1.08),
    "cheeks": (0.0, 0.5, 1.0, 1.5),
    "width": (0.9, 0.96, 1.02),
    "mouth": (0.8, 1.1, 1.4),
    "eye_level": (-0.08, -0.03, 0.02),
    "nose_level": (0.0, 0.08),
    "nose_tip": (0.4, 0.7),
}
#: The face of the finished frame that the library aims for, which counts like ten drawings.
AIM = {
    "yaw": 0, "eye": 417, "lids": (325, 510), "near": (195, 485), "far": (842, 1115),
    "iris": (262, 452), "brow": 85, "nose": 672, "mouth": 812, "chin": 1122,
    "lips": (535, 800), "sides": (130, 1180, 215, 1085),
}  # fmt: skip
#: Measures that stay the same as the head turns, so they count once, from the front.
STEADY = ("nose height", "mouth height", "eye height", "brow above eye", "eye height / width",
          "eye to mouth", "near eye width")  # fmt: skip
SHAPES = ("round", "wide", "almond", "upturned", "droopy", "narrow")
#: The narrowest range that counts. The models are too alike to say more than this.
SLACK = 8
DETAIL = 80  # Pixels in a unit of the picture that is measured.


def landmarks(hero: Character, yaw: float, style) -> dict:
    """The landmarks of a sculpted head without hair, as the corpus has them."""
    hero.turn_to(yaw)
    hero.face, hero.detail = hero.design.proportions(style), 0
    hero._build_solids()
    hero.solid = head_mesh(hero.design.head)
    hero._sculpt_face()
    mesh, p = hero.solid, hero._screen
    sheet = Sheet(*(p[:, :2].min(0) - 0.05), *(p[:, :2].max(0) + 0.05), DETAIL)
    faces = mesh.faces[mesh.labels != LASH]
    won = sheet.draw(p, faces)
    kinds = np.full(len(won), -1)
    kinds[won] = mesh.labels[mesh.labels != LASH][sheet.hit[won]]
    kinds = sheet.grid(kinds)
    columns = sheet.left + (np.arange(kinds.shape[1]) + 0.5) / DETAIL
    levels = sheet.top - (np.arange(kinds.shape[0]) + 0.5) / DETAIL

    def at(name):
        first, last = mesh.marks[name]
        return p[first:last]

    # The right eye of the figure is on the left of the picture, and near when it turns right.
    view, open_ = {"yaw": yaw}, np.isin(kinds, (WHITE, IRIS))
    split = hero.view.project(0.0, -0.2, 1.05)[0]
    for name, side in (("near", 0), ("far", 1)):
        own = open_ & ((columns < split) if side == 0 else (columns > split))
        if own.sum() < 0.01 * DETAIL**2:
            continue
        rows, across = np.flatnonzero(own.any(1)), np.flatnonzero(own.any(0))
        view[name] = columns[across[0]], columns[across[-1]]
        if name == "near":
            view["lids"] = -levels[rows[0]], -levels[rows[-1]]
            view["eye"] = sum(view["lids"]) / 2
            middle, w, h, flat = hero._iris_place(side)
            (x, y, _), (ux, *_) = hero.view.project(*middle), hero.view.project(*flat)
            view["iris"] = x - abs(ux) * w, x + abs(ux) * w
            view["iris tall"] = -y - h, -y + h
            view["brow"] = -at("brow 0")[:, 1].mean() - 0.1 - 0.12 * (hero._eye_tall - 1)
    skin = np.unique(mesh.faces[mesh.labels == SKIN])
    line = skin[(np.abs(hero._space[skin, 0]) < 0.03) & (hero._space[skin, 2] > 0.4)]
    chin = p[line[p[line, 1].argmin()]]
    mouth, nose = at("mouth"), at("nose")
    view |= {
        "chin": -chin[1], "chin_x": chin[0], "nose": -nose[-1, 1], "mouth": -mouth[5, 1],
        "mid": (nose[-1, 0], mouth[5, 0]), "lips": (mouth[:, 0].min(), mouth[:, 0].max()),
    }  # fmt: skip

    def edge(level):
        row = kinds[np.abs(levels + level).argmin()]
        across = np.flatnonzero((row >= 0) & (row != EAR))
        return columns[across[0]], columns[across[-1]]

    if yaw:
        view["edge"] = edge(view["eye"])[1]
        view["tip"] = max(
            edge(y)[1]
            for y in np.linspace(view["eye"] * 0.8 + view["nose"] * 0.2, view["nose"], 12)
        )
    else:
        view["sides"] = *edge(view["eye"]), *edge(view["mouth"])
    return view


def measures(view: dict) -> dict[str, float]:
    """The proportions of a view, and how its parts compare with each other."""
    found, eye = check_anime.measures(view), view["near"][1] - view["near"][0]
    if "lids" in view:
        found["eye height / width"] = 100 * (view["lids"][1] - view["lids"][0]) / eye
        size = (view["chin"] - view["eye"]) / 100
        found["eye to mouth"] = (view["mouth"] - view["lids"][1]) / size
        if "iris tall" in view:
            tall = np.ptp(view["lids"]) / 100
            found["iris under the upper lid"] = (view["lids"][0] - view["iris tall"][0]) / tall
            found["iris under the lower lid"] = (view["iris tall"][1] - view["lids"][1]) / tall
    if view["yaw"]:
        found = {name: value for name, value in found.items() if name not in STEADY}
    if view["yaw"] == 0:
        found["gap / eye width"] = 100 * (view["far"][0] - view["near"][1]) / eye
        if "iris" in view:
            found["white by the nose"] = 100 * (view["near"][1] - view["iris"][1]) / eye
            found["white outside"] = 100 * (view["iris"][0] - view["near"][0]) / eye
        if "lips" in view:
            gap = view["far"][0] - view["near"][1]
            found["mouth / gap"] = 100 * (view["lips"][1] - view["lips"][0]) / gap
    return found


def goals() -> dict[tuple[int, str], tuple[float, float, float]]:
    """For each angle and measure, where most faces of the corpus lie, and a weight."""
    table = defaultdict(list)
    for face in check_anime.load():
        for view in map(check_anime.facing_right, face["views"]):
            yaw = min(ANGLES, key=lambda angle: abs(angle - view["yaw"]))
            if abs(yaw - view["yaw"]) <= check_anime.NEAR:
                often = 3 if face["kind"] == "drawing" else 1
                for name, value in measures(view).items():
                    if "ear" not in name.split():  # Those have their own shapes.
                        table[yaw, name] += [value] * often
    out = {}
    for name, value in measures(AIM).items():
        table[0, name] += [value] * 30
    for key, values in table.items():
        if len(values) >= 6:
            low, high = np.percentile(values, (20, 80))
            # The front and the half turned face are what a viewer sees most.
            out[key] = low, high, 2.0 if key[0] in (0, 25, 35) else 1.0
    # A picture doesn't show how far an iris goes on under the lids. With white above or below it,
    # the face stares.
    out[0, "iris under the upper lid"] = 6, 22, 4.0
    out[0, "iris under the lower lid"] = 0, 8, 4.0
    return out


def score(found: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Scores from 0 to 100 for rows of measures. Missing measures don't count."""
    low, high, weight = wanted.T
    off = np.maximum(np.maximum(low - found, found - high), 0) / np.maximum(high - low, SLACK)
    known = ~np.isnan(found) * weight
    return 100 * np.exp(-(np.nan_to_num(np.minimum(off, 3)) ** 2 * known).sum(-1) / known.sum(-1))


def measured(design: Design, style, keys) -> np.ndarray:
    """All the measures of a face, in the order of ``keys``."""
    hero, found = Character(design.but(hair_style="none")), {}
    for yaw in ANGLES:
        for name, value in measures(landmarks(hero, yaw, style)).items():
            found[yaw, name] = value
    return np.array([found.get(key, np.nan) for key in keys])


def _face(values) -> Face:
    return Face(**dict(zip(GRID, map(float, values), strict=True)))


def _terms(x: np.ndarray) -> np.ndarray:
    """A row of 1, every number, and every product of two numbers, for each row."""
    one, two = np.triu_indices(x.shape[1])
    return np.concatenate([np.ones((len(x), 1)), x, x[:, one] * x[:, two]], axis=1)


def search(job) -> dict:
    """The best faces for a head and an eye shape: ``(head, shape, samples, keep)``."""
    head, shape, samples, keep = job
    wanted, style = goals(), styles.MODERN
    keys = list(wanted)
    wanted = np.array([wanted[key] for key in keys])
    base = Design(head=head, eye_shape=shape)
    low, high = np.array([(min(v), max(v)) for v in GRID.values()]).T
    rng = np.random.default_rng(1)
    x = rng.uniform(-1, 1, (samples, len(GRID)))

    def build(rows):
        return np.stack([measured(base.but(face=_face(row)), style, keys) for row in rows])

    y = build(low + (x + 1) / 2 * (high - low))
    use = ~np.isnan(y).any(0)
    y, wanted_used = y[:, use], wanted[use]
    test = samples // 8
    curves = np.linalg.lstsq(_terms(x[test:]), y[test:], rcond=None)[0]
    guess = score(_terms(x[:test]) @ curves, wanted_used)
    error = float(np.abs(guess - score(y[:test], wanted_used)).mean())
    # Every point of the grid, one part of it at a time.
    axes = [2 * (np.array(v) - a) / (b - a) - 1
            for v, a, b in zip(GRID.values(), low, high, strict=True)]  # fmt: skip
    count, best = int(np.prod([len(axis) for axis in axes])), []
    inner = np.stack(np.meshgrid(*axes[5:], indexing="ij"), -1).reshape(-1, len(axes) - 5)
    for first in itertools.product(*axes[:5]):
        rows = np.concatenate([np.broadcast_to(first, (len(inner), 5)), inner], axis=1)
        points = score((_terms(rows) @ curves).astype(np.float32), wanted_used)
        top = np.argpartition(-points, 12)[:12]
        best += zip(points[top].tolist(), rows[top].tolist(), strict=True)
    best.sort(key=lambda item: -item[0])
    # Keep faces that differ from each other, and measure those for real.
    chosen = []
    for _, row in best:
        row = np.array(row)
        if all(np.abs(row - other).mean() > 0.22 for other in chosen):
            chosen.append(row)
        if len(chosen) == keep * 3:
            break
    real = low + (np.array(chosen) + 1) / 2 * (high - low)
    points = score(build(real), wanted)
    order = np.argsort(-points)[:keep]
    return {
        "head": head, "eye_shape": shape, "searched": count, "error": round(error, 2),
        "found": [
            {"score": round(float(points[i]), 1),
             "face": {name: round(float(v), 3) for name, v in zip(GRID, real[i], strict=True)}}
            for i in order
        ],
    }  # fmt: skip


def explain(design: Design, style, worst: int = 6) -> tuple[float, list[str]]:
    """The score of a face, and what costs it the most."""
    wanted = goals()
    keys, limits = list(wanted), np.array(list(wanted.values()))
    found = measured(design, style, keys)
    low, high, weight = limits.T
    off = np.maximum(np.maximum(low - found, found - high), 0) / np.maximum(high - low, SLACK)
    cost = np.nan_to_num(np.minimum(off, 3) ** 2 * weight)
    order = [i for i in np.argsort(-cost)[:worst] if cost[i] > 0.05]
    return float(score(found, limits)), [
        f"{keys[i][1]} at {keys[i][0]}°: {found[i]:.0f}, usually {low[i]:.0f} to {high[i]:.0f}"
        for i in order
    ]


def picture(rows, path: Path, cell: int = 340, angles=(0, 20, 40, 60, 90)):
    """Each ``(text, design, style)`` at some angles, in a row of its own."""
    label = 26
    surface = skia.Surface(cell * len(angles), (cell + label) * len(rows))
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorWHITE)
    font, ink = skia.Font(skia.Typeface("sans"), 17), skia.Paint(AntiAlias=True)
    for row, (text, design, style) in enumerate(rows):
        canvas.drawString(text, 8, row * (cell + label) + 19, font, ink)
        for column, yaw in enumerate(angles):
            scene = Scene(Config(cell, cell))
            scene.style, scene.background = style, "#e9e6ea"
            scale = 2.05 / design.proportions(style).head
            scene.add(Character(design).turn_to(yaw).scale(scale).place(0, 0.1))
            image = skia.Image.fromarray(scene.snapshot(), colorType=skia.kRGBA_8888_ColorType)
            canvas.drawImage(image, column * cell, row * (cell + label) + label)
    surface.makeImageSnapshot().save(str(path), skia.kPNG)


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--check", action="store_true", help="score the presets instead")
    parser.add_argument("--heads", nargs="+", default=("soft", "sharp"))
    parser.add_argument("--shapes", nargs="+", default=SHAPES)
    parser.add_argument("--samples", type=int, default=400, help="faces to build for each search")
    parser.add_argument("--keep", type=int, default=4, help="faces to keep from each search")
    parser.add_argument("-o", "--output", type=Path, help="save what was found, as JSON")
    parser.add_argument("--picture", type=Path, help="save a picture of the best faces")
    args = parser.parse_args()
    if args.check:
        for name in FACES:
            points, costs = explain(Design(face=name), styles.MODERN)
            print(f"{name:10} {points:5.1f}   {'; '.join(costs[:2])}")
        return
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    jobs = [(head, shape, args.samples, args.keep) for shape in args.shapes for head in args.heads]
    results = []
    with ProcessPoolExecutor() as pool:
        for result in pool.map(search, jobs):
            results.append(result)
            best = result["found"][0]
            print(f"{result['head']:6} {result['eye_shape']:9} {best['score']:5.1f}  "
                  f"{result['searched']:,} searched, off by {result['error']} on average",
                  flush=True)  # fmt: skip
    if args.output:
        args.output.write_text(json.dumps(results, indent=1) + "\n")
    if args.picture:
        picture([
            (f"{one['head']} {one['eye_shape']}: {best['score']}",
             Design(head=one["head"], eye_shape=one["eye_shape"], face=Face(**best["face"])),
             styles.MODERN)
            for one in results for best in one["found"][:1]
        ], args.picture)  # fmt: skip


if __name__ == "__main__":
    main()
