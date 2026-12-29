"""Check a drawn face against a human one at every angle, to catch what would look uncanny.

    python tools/check_anatomy.py --character examples/turnaround.py:KAITO --style cinematic

Anime departs from real faces on purpose, in the size of the eyes above all, so this doesn't ask
for a match. It checks what has to stay true for a head to read as one solid, turned head: where
the nose, mouth and ears sit, how far they move as it turns, how the far eye narrows, how the eye
looks from the side, that nothing cuts into an iris, and that the edge of the cheek is as smooth as
a real one. Lengths are in percent of the height from the eyes to the chin. The larger the eyes of a
style, the more room it gets.

The human face is ``human_face.json``, the canonical face mesh of MediaPipe (Apache License 2.0).
It has no ears, so those follow https://pmc.ncbi.nlm.nih.gov/articles/PMC5550313: the top is level
with the crease of the upper eyelid, and the lobe with the base of the nose. Drawn ears are longer.
"""

import argparse
import json
import math
import runpy
import sys
from functools import cache
from pathlib import Path

import numpy as np
import skia

sys.path.insert(0, str(Path(__file__).parent))
from compare_face import FLAT, as_drawn, measure

from animanim import Character, Config, Scene, styles

ANGLES = (0, 15, 25, 35, 45, 55, 65, 75, 90)
#: Points of the mesh: the corners of the eyes, the base of the nose, the mouth, the chin, and
#: the crease of an eyelid.
OUTER, INNER, BASE, MOUTH, CHIN, CREASE = (33, 263), (133, 362), 2, 13, 152, 27
CORNERS = 61, 291  # Of the mouth.
#: Heights at which the edge of the face is read, in percent from the eyes down to the chin.
LEVELS = np.linspace(0, 95, 60)
#: How far each measure may be from the human one in a natural style, in percent.
LIMITS = {
    "nose height": 10,
    "mouth height": 10,
    "nose from edge": 15,
    "mouth from edge": 15,
    "mouth width": 20,
    "nose sticks out": 8,
    "dents": 0.5,
    "far eye / near eye": 22,
    "ear top": 21,
    "ear bottom": 12,
}


@cache
def load() -> tuple[np.ndarray, np.ndarray]:
    data = json.loads(Path(__file__).with_name("human_face.json").read_text())
    return np.array(data["points"]), np.array(data["triangles"])


def turned(points: np.ndarray, yaw: float) -> np.ndarray:
    a = math.radians(yaw)
    x, y, z = points.T
    return np.stack([x * math.cos(a) + z * math.sin(a), y, z * math.cos(a) - x * math.sin(a)], 1)


def dents(edge: np.ndarray) -> float:
    """How deep the edge of the cheek, mouth and chin dips behind a straight line laid on it."""
    edge, deepest = edge[LEVELS >= 45], 0.0
    for i in range(len(edge) - 2):
        for j in range(i + 2, len(edge)):
            line = np.linspace(edge[i], edge[j], j - i + 1)
            deepest = max(deepest, float((line - edge[i : j + 1]).max()))
    return deepest


@cache
def human(yaw: float) -> dict[str, float]:
    """The measures of the human face, turned by ``yaw`` degrees to its left."""
    points, triangles = load()
    points = turned(points, yaw)
    eye = points[[*OUTER, *INNER], 1].mean()
    size = (eye - points[CHIN, 1]) / 100
    levels = eye - LEVELS * size
    a, b = (np.concatenate([triangles[:, i] for i in order]) for order in ((0, 1, 2), (1, 2, 0)))
    (xa, ya), (xb, yb) = points[a, :2].T, points[b, :2].T
    share = (levels[:, None] - ya) / np.where(np.abs(yb - ya) < 1e-9, 1e-9, yb - ya)
    edge = np.where((share >= 0) & (share <= 1), xa + (xb - xa) * share, -np.inf).max(axis=1)
    near, far = (abs(points[OUTER[i], 0] - points[INNER[i], 0]) for i in (0, 1))
    tip = edge[(levels < eye - 15 * size) & (levels > eye - 45 * size)].max()
    return {
        "nose height": (eye - points[BASE, 1]) / size,
        "mouth height": (eye - points[MOUTH, 1]) / size,
        "nose from edge": (edge[0] - points[BASE, 0]) / size,
        "mouth from edge": (edge[0] - points[MOUTH, 0]) / size,
        "mouth width": np.ptp(points[[*CORNERS, MOUTH], 0]) / size,
        "nose sticks out": (tip - edge[0]) / size,
        "far eye / near eye": 100 * far / near,
        "ear top": (eye - points[CREASE, 1]) / size,
        "ear bottom": (eye - points[BASE, 1]) / size,
        "dents": dents(edge / size),
    }


def drawn(hero: Character, yaw: float) -> dict[str, float]:
    """The same measures of a drawing that has been prepared at that angle."""
    marks = measure(hero, yaw)
    eye = marks["eye"]
    size = (eye - marks["chin"]) / 100
    edge = hero._edge(eye - LEVELS * size)
    nose = hero._on_head([(0, hero._lower(-0.56) + hero.face.nose_level)], part="nose")[0][0]
    mouth = hero._on_head([(0, hero._lower(-0.82))], part="mouth")[0][0]
    near, far = (marks[name][1] - marks[name][0] for name in ("near", "far"))
    return {
        "nose height": (eye - marks["nose"]) / size,
        "mouth height": (eye - marks["mouth"]) / size,
        "nose from edge": (edge[0] - nose) / size,
        "mouth from edge": (edge[0] - mouth) / size,
        "mouth width": np.ptp([x for x, _ in hero._marks["mouth"]] or [0]) / size,
        "nose sticks out": (edge[10:29].max() - edge[0]) / size,
        "far eye / near eye": 100 * far / near,
        "ear top": (eye - marks["ear"][2]) / size,
        "ear bottom": (eye - marks["ear"][3]) / size,
        "dents": dents(edge / size),
    }


def clipped_eyes(hero: Character) -> str:
    """What cuts into the eyes: the hair, or the edge of the face."""
    front = 1 if hero.view.sin >= 0 else -1
    locks = [lock.to_skia() for lock in hero._marks["hair"]]
    for iris in hero._marks["iris"].values():
        if any(lock.contains(x, y) for lock in locks for x, y in iris):
            return "hair covers an iris"
        if hero.sculpted:
            middle = np.mean(iris, axis=0)
            within = [middle + (np.array(p) - middle) * 0.85 for p in iris]
            (face,) = hero._marks["face"]
            if not all(face.to_skia().contains(x, y) for x, y in within):
                return "an iris crosses the edge of the face"
            continue
        x, y = np.array(iris).T
        if (x * front > hero._edge(y)).any():
            return "an iris crosses the edge of the face"
    return ""


def check(design, style, angles=ANGLES) -> tuple[dict, list[str]]:
    """Every measure at every angle as ``(human, drawn)``, and what lies too far apart."""
    room = 1 if style.face.nostrils else max(2 * style.face.eye_height, 1.5)
    table, problems = {}, []
    design = as_drawn(design)
    hero = Character(design)
    hero.prepare(style)
    start = human(0), drawn(hero, 0)
    for yaw in angles:
        hero = Character(design).turn_to(yaw)
        hero.prepare(style)
        real, ours = dict(human(yaw)), drawn(hero, yaw)
        for name in ("nose from edge", "mouth from edge", "mouth width"):  # Next to the front view.
            real[name], ours[name] = (
                100 * now[name] / then[name] for now, then in zip((real, ours), start, strict=True)
            )
        for name, limit in LIMITS.items():
            if name.startswith("far eye") and yaw > 60 or name.endswith("edge") and yaw > 80:
                continue  # Hidden behind the nose, or on the edge itself.
            table.setdefault(name, {})[yaw] = real[name], ours[name]
            apart = ours[name] - real[name]
            if (apart if name == "dents" else abs(apart)) > limit * room:
                problems.append(f"{name} at {yaw}°: {ours[name]:.1f}, human {real[name]:.1f}")
        if hero._marks["nose"] and max(x for x, _ in hero._marks["nose"]) > hero._edge(
            hero._marks["nose"][0][1]
        ):
            problems.append(f"part of the nose lies outside the face at {yaw}°")
        if covered := clipped_eyes(hero):
            problems.append(f"{covered} at {yaw}°")
        if yaw > 80:  # The lids meet at the back, and the iris is at the front of the eyeball.
            back, front = measure(hero, yaw)["near"]
            where = (front - np.mean(hero._marks["iris"][-1], axis=0)[0]) / (front - back)
            if where > 0.35:
                problems.append(f"the iris is {where:.0%} of the way back at {yaw}°, not in front")
    return table, problems


def draw_human(canvas, yaw: float, x: float, y: float, size: float):
    """The human face with its eyes at ``y`` and its chin ``size`` pixels lower."""
    points, triangles = load()
    points = turned(points, yaw)
    eye = points[[*OUTER, *INNER], 1].mean()
    points = (points - (0, eye, 0)) * size / (eye - points[CHIN, 1])
    corners = points[triangles]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    for i in np.argsort(corners[:, :, 2].mean(axis=1)):
        if normal[i, 2] > 0:
            light = 0.35 + 0.65 * max(normal[i] @ (0.3, 0.4, 0.86), 0)
            color = skia.Color4f(light, light * 0.85, light * 0.75, 1)
            path = skia.Path()
            path.addPoly([skia.Point(x + px, y - py) for px, py, _ in corners[i].tolist()], True)
            canvas.drawPath(path, skia.Paint(Color4f=color, AntiAlias=True))
            edge = skia.Paint(Color4f=color, AntiAlias=True, Style=skia.Paint.kStroke_Style)
            canvas.drawPath(path, edge)


def draw(design, style, angles, output: Path, cell: int = 480):
    """The human face above the drawing at each angle, at one size."""
    design = as_drawn(design)
    surface = skia.Surface(cell * len(angles), cell * 2)
    canvas, size, level = surface.getCanvas(), cell * 0.4, cell * 0.42
    canvas.clear(skia.ColorWHITE)
    for i, yaw in enumerate(angles):
        draw_human(canvas, yaw, (i + 0.5) * cell, level, size)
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
        canvas.drawImage(picture, i * cell, cell)
    surface.makeImageSnapshot().save(str(output), skia.kPNG)


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--character", required=True, help="a Design, as path/to/file.py:NAME")
    parser.add_argument("--hair", help="draw it with another hair style")
    parser.add_argument("--style", default="cinematic")
    parser.add_argument("-o", "--output", type=Path, default=Path("anatomy.png"))
    args = parser.parse_args()

    path, _, name = args.character.rpartition(":")
    design = runpy.run_path(path)[name]
    if args.hair:
        design = design.but(hair_style=args.hair)
    style = getattr(styles, args.style.upper().replace("-", "_"))
    table, problems = check(design, style)
    print(f"{'human / drawn':20}" + "".join(f"{yaw:>9}°" for yaw in ANGLES))
    for name, row in table.items():
        cells = (f"{row[yaw][0]:.0f} / {row[yaw][1]:.0f}" if yaw in row else "" for yaw in ANGLES)
        print(f"{name:20}" + "".join(f"{text:>10}" for text in cells))
    draw(design, style, ANGLES, args.output)
    print("\n" + ("\n".join(problems) or "Nothing out of place") + f"\nin {args.output}")
    sys.exit(bool(problems))


if __name__ == "__main__":
    main()
