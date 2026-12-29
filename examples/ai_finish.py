"""One shot that is planned here and finished by an AI video model.

animanim examples/ai_finish.py Rooftop -q m --guides media/rooftop

The folder then holds the shot, its guides, a sheet of the character, a prompt and ``shot.json``.
"""

from animanim import *

YUI = Design(hair="#39437c", eyes="#d99a3a", hair_style="straight", ahoge=False, collar="#22283f",
             scarf="#c8434f", face="gentle")  # fmt: skip


class Rooftop(Scene):
    """At dusk a girl looks out over the city, hears someone, turns around and smiles."""

    style = "theatrical"
    background = "#2b2a55"

    def construct(self):
        self.add(
            Sky(("#2c3f70", "#67709a", "#dd946f", "#ffc266"), horizon=-1.5),
            Sun(0.72, tint="#ffb956", z=-88).place(-4.7, -0.1),
            EveningClouds(
                sun=(-4.7, -0.1), seed=3, colors=("#4b4668", "#7d5d78", "#dd8c66", "#ffcb84")
            ).drift(),
            Town(
                seed=5,
                fill="#41415c",
                light="#ffa860",
                haze="#e09c7c",
                towers=((-5.2, -0.2, 120, 9), (5.7, 0.05, 78, 20), (-6.9, -1.9, 44, 13)),
            ),
            Railing(),
        )
        yui = Character(YUI).idle(wind=0.7, seed=4).turn_to(-62).place(0.9, -0.5)
        yui.lit(
            Light("#ffc07a", angle=165, width=0.022, ambient="#c4969a", amount=0.62, spill=0.24)
        )
        self.add(yui)
        self.camera.zoom_to(1.12).place(0.2, 0)
        push = self.camera.animate(run_time=4, rate_func=smooth).zoom_to(1.42).place(0.8, -0.1)
        act = Sequence(
            Wait(0.7),
            yui.animate(run_time=0.3).set(gaze_x=0.6),
            Together(yui.animate(run_time=0.9).turn_to(8), Blink(yui, run_time=0.4)),
            yui.animate(run_time=0.3).express("surprised", mouth_open=0.12, eye_open=1.05),
            Wait(0.3),
            yui.animate(run_time=0.5).express("happy", blush=0.5),
            Talk(yui, "You came.", run_time=0.8),
        )
        self.play(push, act)
