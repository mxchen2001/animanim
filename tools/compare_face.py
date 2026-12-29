"""Measure a drawn face against a reference drawing, and lay one over the other.

    python tools/compare_face.py reference.json --character examples/turnaround.py:KAITO

The JSON file names a picture with one reference head per cell, side by side, and gives the
landmarks read off each head in pixels from the corner of its cell::

    {"image": "heads.png", "cell": [300, 370], "views": [
        {"yaw": -90, "top": 27, "chin": 317, "chin_x": 70, "near": [60, 97], "eye": 187,
         "nose": 231, "mouth": 266, "ear": [183, 220, 183, 237], "edge": 44, "tip": 20,
         "hair": [5, 290]}]}

``near`` and ``far`` are the two sides of each eye, ``ear`` is left, right, top and bottom,
``edge`` is the edge of the face at the height of the eyes, and ``tip`` is the end of the nose.
Leave out what the reference doesn't show. The table gives the differences in percent of the height
of the head, from the top of the hair to the chin. The picture shows the reference, the drawing,
and the two together.
"""

import argparse
import json
import runpy
from pathlib import Path

import numpy as np
import skia

from animanim import Character, Config, Design, Scene, styles

FLAT = {"texture": 0, "grain": 0, "bloom": 0, "vignette": 0}


def as_drawn(design: Design) -> Design:
    """The design with the drawn head. These tools measure the curves that it is made of."""
    own = None if isinstance(design.face, str) else design.face
    return design.but(head="drawn", face=own)


def measure(hero: Character, yaw: float, jaw: float | None = None) -> dict:
    """The landmarks of the drawing, in the units of its head, with y upwards."""
    outline = np.array(hero._outline())
    # A bald head ends at the skull.
    hair = np.array(hero.cap.outline(hero.view)) if hero.hair_style.shell else outline
    front = 1 if yaw >= 0 else -1
    low = outline[outline[:, 1] < outline[:, 1].min() + 0.02]
    found = {
        "top": hair[:, 1].max(),
        "chin": outline[:, 1].min(),
        "chin_x": low[:, 0].mean(),
        "hair": (hair[:, 0].min(), hair[:, 0].max()),
    }
    for side, name in ((front, "far"), (-front, "near")):
        _, (x, y), wide, *_ = hero._eyes[side]
        reach = hero.face.eye_width * wide
        found[name] = sorted((x - side * 0.23 * reach, x + side * 0.25 * reach))
        found["eye"] = y
    left, top, right, bottom = hero._ear(-front).children[0].path.bounds()
    found["ear"] = (left, right, max(top, bottom), min(top, bottom))
    level = outline[(abs(outline[:, 1] - found["eye"]) < 0.1) & (outline[:, 0] * front > 0)]
    found["edge"] = front * (level[:, 0] * front).min()
    nose = outline[(outline[:, 1] < -0.2) & (outline[:, 1] > -0.8)]
    found["tip"] = nose[(nose[:, 0] * front).argmax(), 0]
    height = hero._lower(-0.53) + hero.face.nose_level + hero._cheat("lift")
    found["nose"] = hero._on_head([(0, height)], part="nose")[0][1]
    found["mouth"] = hero._on_head([(0, hero._lower(-0.82))], part="mouth")[0][1]
    return found


def anchor(view: dict, marks: dict, yaw: float) -> float:
    """Where the two drawings are lined up: between the eyes, or at the front of the face."""
    if yaw == 0:
        return float(np.mean([*marks["near"], *marks["far"]]))
    return marks["tip"] if "tip" in view else marks["edge"]


def compare(view: dict, drawn: dict, yaw: float) -> dict[str, float]:
    """The drawing less the reference, in percent of the height of the head."""
    tables = []
    for marks in (view, drawn):
        size, middle = marks["chin"] - marks["top"], anchor(view, marks, yaw)

        def across(x, size=size, middle=middle):
            return 100 * (x - middle) / abs(size)

        def down(y, size=size, top=marks["top"]):
            return 100 * (y - top) / size

        table = {}
        for name in view.keys() & drawn.keys() - {"top", "chin"}:
            value = marks[name]
            if name in ("near", "far"):
                table[f"{name} eye x"] = across(sum(value) / 2)
                table[f"{name} eye width"] = across(value[1]) - across(value[0])
            elif name == "ear":
                table["ear x"] = across((value[0] + value[1]) / 2)
                table["ear width"] = across(value[1]) - across(value[0])
                table["ear top"], table["ear bottom"] = down(value[2]), down(value[3])
            elif name == "hair":
                table["hair left"], table["hair right"] = across(value[0]), across(value[1])
            elif name in ("eye", "nose", "mouth"):
                table[f"{name} y"] = down(value)
            else:
                table[name.removesuffix("_x") + " x"] = across(value)
        tables.append(table)
    theirs, ours = tables
    return {name: ours[name] - theirs[name] for name in sorted(theirs)}


def draw(hero: Character, view: dict, drawn: dict, yaw: float, cell, style) -> skia.Image:
    """The drawing at the size and place of the reference in its cell."""
    width, height = cell
    head = hero.face.head
    unit = (view["chin"] - view["top"]) / (drawn["top"] - drawn["chin"]) * 2
    scene = Scene(Config(width * 2, height * 2))
    scene.style, scene.background = style, "white"
    pixel = height * 2 / 8
    scale = unit / (pixel * head)
    slide = hero._slide("head")[0]
    x = (anchor(view, view, yaw) * 2 - width) / pixel
    x -= (anchor(view, drawn, yaw) + slide) * head * scale
    y = (height - view["top"] * 2) / pixel - (drawn["top"] * head + 0.03) * scale
    scene.add(Character(hero.design).turn_to(yaw).scale(scale).place(x, y))
    return skia.Image.fromarray(scene.snapshot(), colorType=skia.kRGBA_8888_ColorType)


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("reference", type=Path, help="JSON file with the landmarks")
    parser.add_argument("--character", required=True, help="a Design, as path/to/file.py:NAME")
    parser.add_argument("--hair", help="draw it with another hair style")
    parser.add_argument("--style", default="cinematic")
    parser.add_argument("-o", "--output", type=Path, default=Path("comparison.png"))
    args = parser.parse_args()

    path, _, name = args.character.rpartition(":")
    design = as_drawn(runpy.run_path(path)[name])
    if args.hair:
        design = design.but(hair_style=args.hair)
    style = getattr(styles, args.style.upper().replace("-", "_")).but(finish=FLAT)
    data = json.loads(args.reference.read_text())
    cell, views = data["cell"], data["views"]
    heads = skia.Image.open(str(args.reference.parent / data["image"]))
    size = skia.Rect.MakeWH(cell[0] * 2, cell[1] * 2)
    surface = skia.Surface(cell[0] * 2 * len(views), cell[1] * 6)
    smooth = skia.SamplingOptions(skia.FilterMode.kLinear)

    columns = []
    for i, view in enumerate(views):
        yaw = view["yaw"]
        marks = {key: value for key, value in view.items() if key != "yaw"}
        hero = Character(design).turn_to(yaw)
        hero.prepare(style)
        drawn = measure(hero, yaw)
        columns.append(compare(marks, drawn, yaw))
        picture = draw(hero, marks, drawn, yaw, cell, style)
        source = skia.Rect.MakeXYWH(i * cell[0], 0, *cell)
        with surface as canvas:
            for row, layers in enumerate(((heads,), (picture,), (heads, picture))):
                place = size.makeOffset(i * cell[0] * 2, row * cell[1] * 2)
                for layer in layers:
                    paint = skia.Paint(Alphaf=0.5 if layer is not layers[0] else 1)
                    canvas.drawImageRect(
                        layer, source if layer is heads else size, place, smooth, paint
                    )
    surface.makeImageSnapshot().save(str(args.output), skia.kPNG)

    print(f"{'percent of the head':20}" + "".join(f"{view['yaw']:>7}°" for view in views))
    for name in sorted({name for column in columns for name in column}):
        values = (f"{c[name]:+.1f}" if name in c else "" for c in columns)
        print(f"{name:20}" + "".join(f"{value:>8}" for value in values))
    everything = [abs(value) for column in columns for value in column.values()]
    print(f"\naverage {np.mean(everything):.1f}, largest {max(everything):.1f}, in {args.output}")


if __name__ == "__main__":
    main()
