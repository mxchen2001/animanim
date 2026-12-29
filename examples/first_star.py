"""A child and her grandmother see the first star of the evening.

animanim examples/first_star.py FirstStar -q m

The two wear heads of the collection in ``HEADS``: "child" and "elder".
"""

import numpy as np

from animanim import *

MIO = Design(face="child", hair="#6b4636", eyes="#4f9a5a", hair_style="bob", ahoge=False,
             collar="#2f4a63", scarf="#e0a03c")  # fmt: skip
GRAN = Design(face="elder", hair="#d5d3dc", eyes="#6f7fa3", skin="#f3d8c8", fringe="parted",
              hair_style="tied", ahoge=False, outfit="shirt", top="#8d86a8",
              scarf="#5b4a6e")  # fmt: skip
DUSK = Light("#ffc07a", angle=165, width=0.02, ambient="#b79aa6", amount=0.6, spill=0.2)


def star(size: float) -> Group:
    """A star with four rays and a soft glow."""
    turn = np.arange(16) * np.pi / 8
    reach = size * np.tile([1.0, 0.16, 0.2, 0.16], 4)
    rays = Polygon(np.stack([np.sin(turn) * reach, np.cos(turn) * reach], axis=1), fill="#fffdf2")
    glow = [Circle(size * r, fill="#fff1cf") for r in (1.1, 0.75, 0.45)]
    for circle in glow:
        circle.opacity = 0.1
    return Group(*glow, rays)


class FirstStar(Scene):
    style = "theatrical"
    background = "#2b2a55"

    def construct(self):
        self.together()
        self.grandmother()
        self.wish()

    def dusk(self, light=(-5.6, -0.4)):
        self.add(
            Sky(("#1f2c58", "#4e5a90", "#c98078", "#ffc07a"), horizon=-1.8),
            EveningClouds(sun=light, seed=6, colors=("#4b4668", "#76587c", "#d38673", "#ffcb84"))
            .drift(),
            Town(seed=9, fill="#3b3b58", light="#ffb468", haze="#c98a80",
                 towers=((-5.4, -0.6, 120, 9), (6.2, -0.3, 78, 20))),
            Railing(),
        )  # fmt: skip

    def say(self, who, line, *others, run_time=None):
        subtitle = Subtitle(line)
        self.add(subtitle)
        self.play(Talk(who, line, run_time=run_time), *others)
        self.wait(0.35)
        self.remove(subtitle)

    def together(self):
        self.dusk()
        first = star(0.34).place(0.2, 2.5)
        first.z = -70
        mio = Character(MIO).idle(wind=0.3, seed=2).scale(0.92).place(-2.2, -1.1).lit(DUSK)
        gran = Character(GRAN).idle(wind=0.2, seed=5).scale(1.05).place(2.3, -0.1).lit(DUSK)
        mio.turn_to(28, 8).set(gaze_y=0.2)
        gran.turn_to(-20).express("neutral", smile=0.3, eye_open=0.9)
        self.add(mio, gran)
        self.camera.zoom_to(1.02).place(0, 0.1)
        self.play(
            self.camera.animate(run_time=2.0).zoom_to(1.1),
            Sequence(Wait(0.7), FadeIn(first, scale=0.2, run_time=0.5)),
            Sequence(
                Wait(1.0),
                mio.animate(run_time=0.3).express("surprised", gaze_x=0.4, gaze_y=0.7),
                Blink(mio),
            ),
        )
        self.say(
            mio, "Grandma, look! A star!",
            Sequence(
                mio.animate(run_time=0.4).express("happy", eye_open=1.1),
                mio.animate(run_time=0.6).turn_to(42, 4),
            ),
            Sequence(Wait(0.8), gran.animate(run_time=0.8).turn_to(-34, 6).set(gaze_y=0.5)),
        )  # fmt: skip

    def grandmother(self):
        self.clear()
        self.dusk((-7, -0.4))
        gran = Character(GRAN).idle(wind=0.2, seed=5).scale(1.6).place(0.7, -0.35).lit(DUSK)
        gran.turn_to(-30, 7).express("neutral", smile=0.4, gaze_x=-0.2, gaze_y=0.5)
        self.add(gran)
        self.camera.zoom_to(1).place(0, 0)
        push = self.camera.animate(run_time=1.4).zoom_to(1.05)
        self.play(
            push,
            Sequence(
                Wait(0.4),
                Together(
                    gran.animate(run_time=0.8).turn_to(-22, -5).express("happy", gaze_y=-0.4),
                    Blink(gran, run_time=0.4),
                ),
            ),
        )
        self.say(gran, "Then make a wish.", run_time=1.1)

    def wish(self):
        self.clear()
        self.dusk((-5, 0))
        first = star(0.3).place(3.9, 2.4)
        first.z = -70
        mio = Character(MIO).idle(wind=0.35, seed=3).scale(1.6).place(-0.8, -0.5).lit(DUSK)
        mio.turn_to(24, 6).express("happy", gaze_x=0.3, gaze_y=0.5)
        self.add(first, mio)
        self.camera.zoom_to(1.08).place(0, 0)
        self.play(
            self.camera.animate(run_time=3.4).zoom_to(1).place(0.3, 0.15),
            Sequence(
                Wait(0.4),
                mio.animate(run_time=0.35).set(blink=1, pitch=-6, smile=0.6),
                Wait(1.2),
                mio.animate(run_time=0.35).set(blink=0, pitch=7),
                mio.animate(run_time=0.4).express("joy").set(tilt=-0.06),
            ),
            Sequence(
                Wait(2.0),
                first.animate(run_time=0.35, rate_func=ease_out).scale(1.7),
                first.animate(run_time=0.5).scale(1 / 1.7),
            ),
        )
        self.wait(0.8)
