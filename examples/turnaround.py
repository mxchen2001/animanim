"""One character from every side.

animanim examples/turnaround.py Sheet -s     16 angles in one picture
animanim examples/turnaround.py Spin -q m    a full turn, then a conversation in profile
"""

from animanim import *

MIO = Design(hair="#3a4a4c", eyes="#c98a3a", skin="#f6d3c4", outfit="shirt", scarf="#8c2f39",
             top="#ece8ee", hair_style="loose", ahoge=False, shoulders=0.84,
             lids=0.84)  # fmt: skip
KAITO = Design(hair="#8a5a3c", eyes="#5b87a8", skin="#f2caa6", outfit="shirt", scarf="#23272f",
               top="#eceae0", hair_style="messy", ahoge=False, shoulders=1.02, iris=0.7,
               lids=0.84, head="sharp")  # fmt: skip


class Sheet(Scene):
    """Sixteen angles, 22.5 degrees apart."""

    background = "#b9c4d6"
    style = styles.CINEMATIC.but(finish={"vignette": 0, "grain": 0.05})
    design = MIO

    def construct(self):
        for i in range(16):
            row, column = divmod(i, 8)
            # Each bust is cut off below the collar, inside its own cell.
            cell = Shape(Path.rect(1.74, 3.3), clip=True)
            cell.place(-6.16 + 1.76 * column, 1.95 - 3.75 * row)
            cell.attach(Character(self.design).turn_to(i * 22.5).scale(0.74).place(0, 0.45))
            label = Text(f"{i * 22.5:g}°", size=0.26, fill="#3b4256")
            self.add(cell, label.place(-6.16 + 1.76 * column, 0.02 - 3.75 * row))


class SheetKaito(Sheet):
    design = KAITO


class SheetTied(Sheet):
    design = MIO.but(hair_style="tied")


class Spin(Scene):
    style = "cinematic"

    def construct(self):
        self.add(
            Sky(),
            City(base=-4.6, height=5.4, seed=5, fill="#6f86ad"),
            City(base=-5.2, height=3.4, seed=9, fill="#4a5c80", z=-82, parallax=0.4),
        )
        mio = Character(MIO).idle(wind=0.3, seed=1).place(-2.4, 0)
        kaito = Character(KAITO).idle(wind=0.3, seed=2).place(2.4, 0.15)
        self.add(mio, kaito)
        self.wait(0.3)
        self.play(
            mio.animate(run_time=4, rate_func=smooth).turn_to(360),
            kaito.animate(run_time=4, rate_func=smooth).turn_to(-360),
        )
        mio.turn_to(0), kaito.turn_to(0)
        self.play(mio.animate.turn_to(75), kaito.animate.turn_to(-75), run_time=0.7)
        self.play(Talk(kaito, "Did you hear that?"))
        self.play(
            mio.animate.express("surprised").turn_to(150, pitch=15),
            kaito.animate.express("determined").turn_to(-40, pitch=20),
            run_time=0.8,
        )
        self.wait(0.8)
