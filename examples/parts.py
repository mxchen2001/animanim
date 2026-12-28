"""The parts of a head, and how they combine.

animanim examples/parts.py Parts -s     hair, eyes, brows, heads, ears, mouths and fringes
animanim examples/parts.py Bald -s      a head without hair at 16 angles
animanim examples/parts.py Swap         one head that changes its parts as it turns
"""

from animanim import *

BASE = Design(hair="#6a5aa0", eyes="#4a86c5", skin="#f6d3c4", hair_style="none", ahoge=False,
              outfit="shirt", scarf="#8c2f39", top="#ece8ee")  # fmt: skip

ROWS = [
    [{"hair_style": name} for name in ("long", "loose", "short", "messy", "tied", "buns", "cat")],
    [{"eye_shape": name} for name in EYES],
    [{"brow_shape": name} for name in BROWS],
    [{"head": "sharp"}, {"head": "drawn"}]
    + [{"ear_shape": name} for name in ("pointed", "none")]
    + [{"mouth_shape": "full"}, {"hair_style": "tied", "fringe": "short"}]
    + [{"hair_style": "long", "fringe": "none", "eye_shape": "upturned", "ear_shape": "pointed"}],
]


class Parts(Scene):
    background = "#dfe4ee"
    style = styles.MODERN.but(finish={"vignette": 0, "grain": 0})
    yaw = 20

    def construct(self):
        for row, looks in enumerate(ROWS):
            for column, look in enumerate(looks):
                x, y = -6.0 + 2.0 * column, 3.0 - 1.96 * row
                cell = Shape(Path.rect(1.98, 1.64), clip=True).place(x, y)
                head = Character(BASE.but(**look)).turn_to(self.yaw)
                cell.attach(head.scale(0.5).place(0, 0))
                kind = next(iter(look)).removesuffix("_style").removesuffix("_shape")
                name = f"{kind}: " + " + ".join(look.values()) if len(look) < 3 else "all mixed"
                label = Text(name, size=0.2, fill="#3b4256")
                self.add(cell, label.place(x, y - 0.95))


class PartsCinematic(Parts):
    style = styles.CINEMATIC.but(finish={"vignette": 0, "grain": 0})
    yaw = -35


class Bald(Scene):
    background = "#dfe4ee"
    style = styles.CINEMATIC.but(finish={"vignette": 0, "grain": 0})

    def construct(self):
        for i in range(16):
            row, column = divmod(i, 8)
            cell = Shape(Path.rect(1.74, 3.3), clip=True)
            cell.place(-6.16 + 1.76 * column, 1.95 - 3.75 * row)
            cell.attach(Character(BASE).turn_to(i * 22.5).scale(0.74).place(0, 0.45))
            label = Text(f"{i * 22.5:g}°", size=0.26, fill="#3b4256")
            self.add(cell, label.place(-6.16 + 1.76 * column, 0.02 - 3.75 * row))


class BaldModern(Bald):
    style = styles.MODERN.but(finish={"vignette": 0, "grain": 0})


class Swap(Scene):
    background = "#dfe4ee"
    style = "modern"

    def construct(self):
        hero = Character(BASE).scale(1.5).place(0, -0.4)
        self.add(hero)
        looks = (
            {"hair_style": "none"},
            {"hair_style": "short", "eye_shape": "almond", "head": "sharp"},
            {"hair_style": "tied", "eye_shape": "droopy", "brow_shape": "straight"},
            {"hair_style": "buns", "eye_shape": "wide", "brow_shape": "thick", "head": "soft"},
            {"hair_style": "long", "eye_shape": "upturned", "ear_shape": "pointed"},
        )
        for i, look in enumerate(looks):
            hero.change(**look)
            self.play(hero.animate(run_time=1.2, rate_func=smooth).turn_to(-60 if i % 2 else 60))
            self.wait(0.2)
