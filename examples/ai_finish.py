"""One shot that is planned here and finished by an AI video model.

animanim examples/ai_finish.py Rooftop -q m --guides media/rooftop

The folder then holds the shot, its guides, a sheet of the character, a prompt and ``shot.json``.
"""

from animanim import *

YUI = Design(hair="#4a5fa8", eyes="#e09a3c", hair_style="long", ahoge=False, collar="#27324f",
             scarf="#c8434f", eye_shape="almond")  # fmt: skip


class Railing(Group):
    """A fence along the edge of a roof."""

    def __init__(self, top: float = -1.5, fill="#3a3558", **kwargs):
        super().__init__(**{"z": -40, "parallax": 0.75, **kwargs})
        edge = {"stroke": "ink", "stroke_width": 0.02, "inked": "scenery"}
        for x in range(-12, 13):
            self.attach(Rect(0.09, 5, fill=fill, **edge).place(x * 0.9, top - 2.5))
        self.attach(Rect(26, 0.2, fill=fill, **edge).place(0, top))


class Rooftop(Scene):
    """At dusk a girl looks out over the city, hears someone, turns around and smiles."""

    background = "#2b2a55"

    def construct(self):
        self.add(
            Sky(("#39407e", "#c9728c", "#ffc27a"), horizon=-2.2),
            Sun(0.75, tint="#ffe2a0").place(-4.6, -0.7),
            Cloud(6.5, seed=3, tint="#f2a7a0", shade="#a8648f").place(-3.4, 1.5).drift(0.1),
            Cloud(4.6, seed=8, tint="#e79aa3", shade="#8f5a8c").place(4.8, 2.2).drift(0.07),
            City(base=-4.6, height=4.2, seed=5, fill="#5b4a80", windows="#ffd98a"),
            Railing(),
        )
        yui = Character(YUI).idle(wind=1.1, seed=4).turn_to(-62).place(0.9, -0.5)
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
