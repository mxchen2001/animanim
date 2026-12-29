"""Draw prompts that describe anime pictures, and score each drawing against its picture.

    python tools/compare_prompts.py --pictures FOLDER -o round.json --sheet round.png

``prompt_references.json`` holds a prompt for each picture. The prompts only say what a person would
write down, so the score shows how far words alone get, and where the library draws something else.
The pictures themselves aren't in the repository. ``anime_drawings.json`` has their sources, and
``--pictures`` takes a folder with the part of each that its ``crop`` names, as ``NAME.png``.

A drawing is laid over its picture so that the eyes and the chin meet, and gets four scores from 0
to 100:

- **proportions**: the same measures as in ``search_faces.py``
- **colours**: of the hair at the top and at the ends, the eyes, the skin and the background
- **shapes**: how well the bare skin and the whole figure cover those of the picture
- **lines**: where lines run and in which direction, in a grid over the head

Scores say little on their own, so each drawing is also compared with every other picture. If the
score means something, a drawing is most like the picture that its own prompt describes.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import check_anime
import numpy as np
import search_faces
import skia

from animanim import Config, Scene
from animanim.prompt import Prompt

HERE = Path(__file__).parent
SIZE = 256  # The width of the pictures that are compared, in pixels.
WEIGHTS = {"proportions": 0.25, "colours": 0.3, "shapes": 0.25, "lines": 0.2}
#: The landmarks of a picture that isn't in ``anime_drawings.json``: a finished frame of our own.
OWN = {
    "rooftop": {
        "yaw": 0, "top": -38, "chin": 765, "chin_x": 484, "near": [287, 409], "far": [560, 675],
        "lids": [429, 507], "eye": 467, "iris": [315, 395], "brow": 327, "nose": 575,
        "mouth": 634, "mid": [488, 485], "lips": [430, 542], "sides": [259, 703, 295, 663],
    }
}  # fmt: skip


def views() -> dict[str, dict]:
    drawings = json.loads((HERE / "anime_drawings.json").read_text())
    return {face["name"]: face["views"][0] for face in drawings} | OWN


def load(path: Path, size: int = SIZE) -> np.ndarray:
    image = skia.Image.open(str(path)).resize(
        size, size, skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
    )
    image = image.convert(alphaType=skia.kUnpremul_AlphaType, colorType=skia.kRGBA_8888_ColorType)
    return np.array(image)[..., :3]


def draw(prompt: Prompt, view: dict, size: int = 512) -> tuple[np.ndarray, dict]:
    """The drawing of a prompt with its eyes and chin where the picture has them, and what it
    measures there, in thousandths of its width like the landmarks of the picture."""
    hero = prompt.character()
    own = search_faces.landmarks(prompt.character(), prompt.yaw, prompt.style)
    head = hero.design.proportions(prompt.style).head

    def middle(v):
        return (v["near"][0] + v["far"][1]) / 2 if "far" in v else v["near"][1]

    scale = (view["chin"] - view["eye"]) / (own["chin"] - own["eye"])
    left, down = middle(view) - middle(own) * scale, view["eye"] - own["eye"] * scale
    scene = Scene(Config(size, size))
    scene.style = prompt.style
    scene.background = prompt.backdrop if prompt.backdrop is not None else "#e4e6ee"
    scene.add(*prompt.surroundings())
    face = hero.design.proportions(prompt.style)
    x, y = (left - 500) * 0.008, (500 - down) * 0.008
    big = scale * 0.008 / head
    hero.scale(big).place(x, y - face.neck_length * big)
    scene.add(hero)
    placed = {}
    for name, value in own.items():
        across = name in ("near", "far", "iris", "mid", "lips", "sides", "edge", "tip", "chin_x")
        if name == "yaw":
            placed[name] = value
        else:
            placed[name] = (np.array(value) * scale + (left if across else down)).tolist()
    return np.asarray(scene.snapshot())[..., :3].copy(), placed


def lab(rgb: np.ndarray) -> np.ndarray:
    c = rgb / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    matrix = [[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]
    xyz = c @ np.array(matrix).T / (0.9505, 1.0, 1.089)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack(
        [116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1
    )


class Look:
    """What the scores need to know about a picture."""

    def __init__(self, rgb: np.ndarray, view: dict):
        self.lab, self.view, unit = lab(rgb), view, SIZE / 1000
        eye, chin = view["eye"], view["chin"]
        # The corners that aren't hair. Of those, the plainest shows the background best.
        size = chin - eye
        crown = self.lab[int((eye - size) * unit) - 4 :, int(view["iris"][0] * unit) :][:9, :9]
        crown = np.median(crown, (0, 1))
        corners = [self.lab[:12, :12].reshape(-1, 3), self.lab[:12, -12:].reshape(-1, 3)]
        away = [np.linalg.norm(np.median(part, 0) - crown) > 15 for part in corners]
        spread = [part.std(0).max() + 100 * (not a) for part, a in zip(corners, away, strict=True)]
        edge = corners[int(np.argmin(spread))]
        #: The figure, if the background is plain enough to tell them apart.
        self.figure = None
        if min(spread) < 2:
            self.figure = np.linalg.norm(self.lab - np.median(edge, 0), axis=2) > 7
        middle = (view["near"][0] + view["far"][1]) / 2 if "far" in view else view["near"][1]

        def patch(x0, x1, y0, y1):
            """The colours in a box around the face, whose unit is the height from eyes to chin."""
            left, right = sorted(int((middle + x * size) * unit) for x in (x0, x1))
            top, low = int((eye + y0 * size) * unit), int((eye + y1 * size) * unit)
            box = slice(max(top, 0), max(low, 1)), slice(max(left, 0), max(right, 1))
            part = self.lab[box].reshape(-1, 3)
            if self.figure is not None:
                part = part[self.figure[box].ravel()]
            return part if len(part) > 12 else None

        def usual(*parts):
            parts = [part for part in parts if part is not None]
            return np.median(np.concatenate(parts), axis=0) if parts else None

        iris, lids = view["iris"], view["lids"]
        tall = lids[1] - lids[0]
        rows = slice(int((lids[0] + 0.35 * tall) * unit), int((lids[1] - 0.05 * tall) * unit) + 1)
        columns = slice(int(iris[0] * unit) + 1, int(iris[1] * unit))
        self.colours = {
            "hair at the top": usual(patch(-0.55, 0.55, -1.15, -0.85)),
            "hair at the ends": usual(patch(-1.2, -0.95, 0.35, 0.8), patch(0.95, 1.2, 0.35, 0.8)),
            "skin": usual(patch(-0.15, 0.15, 0.1, 0.3), patch(-0.35, 0.35, 0.45, 0.55)),
            "eyes": usual(self.lab[rows, columns].reshape(-1, 3)),
        }
        self.colours["background"] = np.median(edge, 0)
        # The skin, near the face only, as a background may have the same colour.
        y, x = (np.mgrid[:SIZE, :SIZE] + 0.5) / unit
        near = (np.abs(x - middle) < 1.15 * size) & (y > eye - 0.9 * size) & (y < chin)
        self.near = near
        self.skin = near & (np.linalg.norm(self.lab - self.colours["skin"], axis=2) < 24)
        self.lines = [self._lines(cells, middle, eye, size) for cells in (8, 14)]
        self.measures = search_faces.measures(check_anime.facing_right(view))

    def _lines(self, cells: int, middle, eye, size) -> np.ndarray:
        """How much edge there is in each cell over the head, in eight directions."""
        light = self.lab[..., 0]
        dy, dx = np.gradient(light)
        strong = np.hypot(dx, dy)
        way = ((np.arctan2(dy, dx) % np.pi) / np.pi * 8).astype(int) % 8
        y, x = (np.mgrid[:SIZE, :SIZE] + 0.5) / (SIZE / 1000)
        column = np.floor((x - middle + 1.3 * size) / (2.6 * size) * cells).astype(int)
        row = np.floor((y - eye + 1.4 * size) / (2.5 * size) * cells).astype(int)
        on = (column >= 0) & (column < cells) & (row >= 0) & (row < cells)
        place = (row * cells + column)[on] * 8 + way[on]
        out = np.bincount(place, strong[on], cells * cells * 8).reshape(-1, 8)
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 40)


def compare(one: Look, other: Look) -> tuple[dict[str, float], list[tuple[float, str]]]:
    """The scores of a drawing against a picture, and what differs, with what it costs."""
    notes = []
    shared = one.measures.keys() & other.measures.keys()
    shared -= {"ear top", "ear bottom", "ear from edge", "iris under the upper lid",
               "iris under the lower lid"}  # fmt: skip
    gaps = {name: one.measures[name] - other.measures[name] for name in sorted(shared)}
    off = np.mean([min(abs(gap), 40) for gap in gaps.values()])
    scores = {"proportions": 100 * np.exp(-off / 18)}
    notes += [(abs(gap) / 40, f"{name}: {one.measures[name]:.0f}, not {other.measures[name]:.0f}")
              for name, gap in gaps.items()]  # fmt: skip
    total = weight = 0.0
    for name, heavy in zip(one.colours, (2, 1.5, 1, 1.5, 0.5), strict=True):
        a, b = one.colours[name], other.colours[name]
        if a is None or b is None:
            continue
        gap = float(np.linalg.norm(a - b))
        total, weight = total + heavy * np.exp(-gap / 32), weight + heavy
        notes.append((gap / 50, f"colour of the {name}: {gap:.0f} apart, lightness "
                                f"{a[0]:.0f}, not {b[0]:.0f}"))  # fmt: skip
    scores["colours"] = 100 * total / weight

    def overlap(a, b):
        return (a & b).sum() / max((a | b).sum(), 1)

    shapes = [overlap(one.skin, other.skin)]
    notes.append((1 - shapes[0], f"bare skin covers {shapes[0]:.0%}"))
    if one.figure is not None and other.figure is not None:
        shapes.append(overlap(one.figure, other.figure))
        notes.append((1 - shapes[1], f"the outline covers {shapes[1]:.0%}"))
    scores["shapes"] = 100 * float(np.mean(shapes))
    scores["lines"] = 100 * float(np.mean([
        (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())
        for a, b in zip(one.lines, other.lines, strict=True)
    ]))  # fmt: skip
    scores["total"] = sum(scores[name] * share for name, share in WEIGHTS.items())
    return scores, sorted(notes, reverse=True)


def shrink(rgb: np.ndarray, size: int = SIZE) -> np.ndarray:
    step = len(rgb) // size
    return rgb.reshape(size, step, size, step, 3).mean((1, 3))


def _one(job) -> tuple:
    text, view = job
    prompt = Prompt(text)
    picture, placed = draw(prompt, view)
    return picture, placed, prompt.unknown


def sheet(rows, path: Path, cell: int = 300, across: int = 3):
    """Each picture with its drawing beside it, and the score."""
    label = 24
    high = -(-len(rows) // across)
    surface = skia.Surface((2 * cell + 16) * across, (cell + label) * high)
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorWHITE)
    font, ink = skia.Font(skia.Typeface("sans"), 16), skia.Paint(AntiAlias=True)
    smooth = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
    for i, (text, *pictures) in enumerate(rows):
        x, y = i % across * (2 * cell + 16), i // across * (cell + label)
        canvas.drawString(text, x + 4, y + 17, font, ink)
        for k, rgb in enumerate(pictures):
            pixels = np.dstack([rgb, np.full(rgb.shape[:2], 255)]).astype(np.uint8)
            image = skia.Image.fromarray(
                np.ascontiguousarray(pixels), colorType=skia.kRGBA_8888_ColorType
            )
            box = skia.Rect.MakeXYWH(x + k * cell, y + label, cell, cell)
            canvas.drawImageRect(image, box, smooth)
    surface.makeImageSnapshot().save(str(path), skia.kPNG)


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--pictures", type=Path, required=True, help="folder with the pictures")
    parser.add_argument("--only", nargs="+", help="names of pictures to compare")
    parser.add_argument("-o", "--output", type=Path, help="save the scores, as JSON")
    parser.add_argument("--sheet", type=Path, help="save the pictures side by side")
    args = parser.parse_args()
    marks = views()
    items = [
        item
        for item in json.loads((HERE / "prompt_references.json").read_text())["references"]
        if (args.pictures / f"{item['name']}.png").exists()
        and (not args.only or item["name"] in args.only)
    ]
    names = [item["name"] for item in items]
    pictures = [load(args.pictures / f"{name}.png", 512) for name in names]
    theirs = [
        Look(shrink(picture), marks[name]) for name, picture in zip(names, pictures, strict=True)
    ]
    with ProcessPoolExecutor() as pool:
        drawn = list(pool.map(_one, [(item["prompt"], marks[item["name"]]) for item in items]))
    ours = [Look(shrink(picture), placed) for picture, placed, _ in drawn]
    results, right, rows = [], 0, []
    for i, name in enumerate(names):
        scores, notes = compare(ours[i], theirs[i])
        totals = [compare(ours[i], other)[0]["total"] for other in theirs]
        rank = 1 + int(sum(total > scores["total"] for total in totals))
        right += int(rank == 1)
        results.append({
            "name": name, **{key: round(float(value), 1) for key, value in scores.items()},
            "rank": rank, "unknown": drawn[i][2], "differs": [text for _, text in notes[:6]],
        })  # fmt: skip
        rows.append((f"{name}: {scores['total']:.0f}", pictures[i], drawn[i][0]))
        print(f"{name:15}" + "".join(f"{key[:6]} {scores[key]:5.1f}  " for key in scores)
              + f"rank {rank}  {'; '.join(results[-1]['differs'][:3])}")  # fmt: skip
        if drawn[i][2]:
            print(f"{'':15}words without a meaning: {', '.join(drawn[i][2])}")
    average = {
        key: round(float(np.mean([r[key] for r in results])), 1) for key in [*WEIGHTS, "total"]
    }
    print("average        " + "".join(f"{key[:6]} {value:5.1f}  " for key, value in average.items())
          + f"{right} of {len(names)} are most like their own picture")  # fmt: skip
    if args.output:
        out = {"average": average, "own_picture_first": right, "results": results}
        args.output.write_text(json.dumps(out, indent=1) + "\n")
    if args.sheet:
        sheet(rows, args.sheet)


if __name__ == "__main__":
    main()
