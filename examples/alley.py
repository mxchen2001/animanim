"""One shot in a back alley, in the wide shape of a film: worn walls, dim light, a raised fist.

animanim examples/alley.py Alleyway -q m
animanim examples/alley.py Alleyway --studio alley    # The stages of its production
"""

from animanim import *

REN = Design(hair="#6b3a34", eyes="#d08a2c", skin="#f6d3c8", top="#bfc9d4", scarf="#33456b",
             outfit="polo", hair_style="knot", ahoge=False, lids=0.84, head="inked")  # fmt: skip

#: The dim of the alley falls on everything, and the sky draws a thin edge from the left.
DIM = Light("#b8b2c6", angle=170, width=0.016, strength=0.75, ambient="#7a7079", amount=1)


class Alleyway(Scene):
    style = "cinematic-shade"
    aspect = 2.42

    def construct(self):
        wall = AlleyWall(seed=1)
        wall.blur = 0.012
        ren = Character(REN).idle(wind=0.12, seed=3).lit(DIM).scale(2.4).place(0.05, 2.75)
        ren.turn_to(-8, 0).express("neutral", eye_open=0.72, smile=-0.4, gaze_x=0.5, gaze_y=-0.3)
        ren.set(turn=-0.35, tilt=0.02, arms=0.55)
        fist = Hand("relaxed", skin=REN.skin, z=5).set(turn=60, bow=-20)
        fist.scale(3.8).rotate(-0.5).place(-3.9, -8.6)
        fist.light = DIM
        self.add(wall, ren, fist)
        self.camera.zoom_to(0.98)
        self.wait(1)
        self.play(  # They notice something, and the hand comes up.
            ren.animate(run_time=0.7, rate_func=ease_out).set(
                turn=-0.95, tilt=0.07, pitch=2, arms=0.72, eye_open=0.82, iris_size=0.88,
                gaze_x=0, gaze_y=-0.1, brow_height=0.1).place(0.05, 2.85),
            fist.animate(run_time=0.7, rate_func=ease_out).hold("fist", turn=28, bow=-48)
            .place(-3.5, -4.9).rotate(0.2),
            Blink(ren),
        )  # fmt: skip
        self.wait(0.4)
        self.play(
            Talk(ren, "Did you hear that?"),
            self.camera.animate(run_time=2.2).zoom_to(1.01),
        )
        self.play(ren.animate(run_time=0.3).set(mouth_open=0.3, mouth_width=0.85, smile=-0.5))
        self.wait(1)
