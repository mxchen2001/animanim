"""One shot that is planned here and finished by an AI video model.

animanim examples/ai_finish.py Rooftop -q m --guides media/rooftop

The folder then holds the shot, its guides, a sheet of the character, a prompt and ``shot.json``.
"""

from animanim import *

YUI = Design(hair="#4a5fa8", eyes="#e09a3c", hair_style="long", ahoge=False, collar="#27324f",
             scarf="#c8434f", eye_shape="almond")  # fmt: skip


class Rooftop(Scene):
    """At dusk a girl looks out over the city, hears someone, turns around and smiles."""

    background = "#2b2a55"

    def construct(self):
        self.add(
            Sky(("#39407e", "#c9728c", "#ffc27a"), horizon=-2.2),
            Sun(0.75, tint="#ffe2a0").place(-4.6, -0.7),
            Cloud(6.5, seed=3, tint="#f2a7a0", shade="#8d5a90", rim="#ffdcae", light=-119)
            .place(-3.4, 1.5)
            .drift(0.1),
            Cloud(4.6, seed=8, tint="#e79aa3", shade="#7d5490", rim="#ffd3a6", light=-163)
            .place(4.8, 2.2)
            .drift(0.07),
            Cloud(3.4, seed=12, tint="#f7b295", shade="#b06a8c", rim="#ffe6b8", light=-175)
            .place(4.4, -0.5)
            .drift(0.05),
            City(
                base=-4.6,
                height=4.2,
                seed=5,
                fill="#5b4a80",
                windows="#ffd98a",
                haze="#ee9a98",
                light="#ffc48c",
            ),
            Railing(light="#ffbf8a"),
        )
        yui = Character(YUI).idle(wind=1.1, seed=4).turn_to(-62).place(0.9, -0.5)
        yui.lit(Light("#ffd9a0", angle=165, width=0.032, ambient="#f0a08c", amount=0.3))
        self.add(yui)
        self.camera.zoom_to(1.12).place(0.2, 0)
        push = self.camera.animate(run_time=4, rate_func=smooth).zoom_to(1.42).place(0.8, -0.1)
        act = Sequence(
            Wait(0.7),
            yui.animate(run_time=0.3).set(gaze_x=0.6),
            Together(yui.animate(run_time=0.9).turn_to(8), Blink(yui, run_time=0.4)),
            yui.animate(run_time=0.3).express("surprised", mouth_open=0.12, eye_open=1.05),
            Wait(0.3),
            yui.animate(run_time=0.5).express("happy", blush=0.7),
            Talk(yui, "You came.", run_time=0.8),
        )
        self.play(push, act)
