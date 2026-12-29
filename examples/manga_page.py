"""A manga page and an animated shot, both drawn with the ``"inked"`` head.

animanim examples/manga_page.py Page -q h --still
animanim examples/manga_page.py Meeting -q m --studio meeting   # every stage of the production
"""

from animanim import *

MIO = Design(head="inked", hair="#26323a", eyes="#c98a3a", skin="#f6d3c4", outfit="shirt",
             scarf="#8c2f39", top="#ece8ee", hair_style="tied", shoulders=0.84)  # fmt: skip
KAITO = Design(head="inked", hair="#8a5a3c", eyes="#5b87a8", skin="#f2caa6", outfit="shirt",
               scarf="#23272f", top="#eceae0", hair_style="messy", shoulders=1.02,
               iris=0.9)  # fmt: skip


def panel(corners, *cels):
    """A frame with straight, slanted edges, and what is seen through it."""
    return Group(
        Polygon(corners, *cels, fill="white", clip=True),
        Polygon(corners, stroke="#000000", stroke_width=0.07, inked=False),
    )


def balloon(words, at, size, mouth):
    """A speech balloon, with its tail towards a mouth."""
    (x, y), (w, h) = at, size
    tail = [Corner(x - 0.16, y - h * 0.42), Corner(*mouth), Corner(x + 0.2, y - h * 0.4)]
    line = {"fill": "white", "stroke": "#000000", "stroke_width": 0.045}
    return Group(
        Ellipse(w, h, **line).move_to(at),
        Curve(tail, **line),
        Ellipse(w - 0.05, h - 0.05, fill="white").move_to(at),
        Text(words, 0.3, bold=True, fill="#000000").move_to(at),
        z=5,
    )


class Page(Scene):
    style = "manga"
    background = "#ffffff"

    def construct(self):
        mio = Character(MIO).turn_to(26).express("worried", mouth_open=0.2, mouth_width=0.7)
        far = Character(KAITO).turn_to(-28).express("neutral").scale(0.62)
        shout = Character(KAITO).turn_to(-18).express("angry", mouth_open=1.2, mouth_width=1.15)
        eyes = Character(MIO).turn_to(12).express("surprised", mouth_open=0)
        self.add(
            panel([(-6.9, 3.8), (-0.9, 3.8), (-1.7, -3.8), (-6.9, -3.8)],
                  mio.scale(2.05).place(-4.1, 0.1)),
            panel([(-0.65, 3.8), (6.9, 3.8), (6.9, 0.75), (-0.97, 0.35)],
                  Alley(seed=3, fill="#85868c").scale(0.62).place(3.1, 2.3), far.place(3.5, 1.75)),
            panel([(-1.0, 0.1), (3.1, 0.31), (2.5, -3.8), (-1.42, -3.8)],
                  FocusLines((0.8, -1.7), 1.5, 170, tint="#000000", seed=2, z=-1),
                  shout.scale(1.15).place(0.75, -1.75)),
            panel([(3.35, 0.32), (6.9, 0.5), (6.9, -3.8), (2.75, -3.8)],
                  eyes.scale(2.3).place(5.0, -1.4)),
            balloon("Kaito?", (-2.35, 3.0), (1.7, 0.95), (-3.0, 2.05)),
            balloon("Run!", (2.2, -0.42), (1.15, 0.72), (1.75, -1.0)),
        )  # fmt: skip


class Meeting(Scene):
    """Two friends meet over the city."""

    style = "theatrical"

    def construct(self):
        mio = Character(MIO).idle(wind=0.4, seed=1).turn_to(24).scale(1.25).place(-2.8, -0.5)
        kaito = Character(KAITO).idle(wind=0.4, seed=2).turn_to(-20).scale(1.3).place(2.8, -0.3)
        self.add(Sky(), Cloud(4.5, seed=3).place(-4.6, 1.9).drift(0.1),
                 City(base=-4.6, height=5.4, seed=5), mio, kaito)  # fmt: skip
        self.play(Talk(kaito, "You came."), self.camera.animate(run_time=1.6).zoom_to(1.06))
        self.play(mio.animate(run_time=0.5).express("happy"), Blink(kaito))
        self.wait(0.6)
