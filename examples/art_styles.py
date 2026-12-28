"""One shot in every built-in art style.

animanim examples/art_styles.py StyleReel -q m    # a video that cuts from style to style
animanim examples/art_styles.py OneShot --style manga
"""

from hello_anime import HANA, REN

from animanim import *


def fill_set(scene):
    """Two friends on a hill. Nothing here mentions a style."""
    hana = Character(HANA).idle(wind=0.5, seed=1).express("happy").look(0.35).place(-2.4, -0.3)
    ren = Character(REN).idle(wind=0.5, seed=2).look(-0.4).place(2.4, -0.3)
    scene.add(
        Sky(),
        Cloud(6, seed=3).place(-4.2, 0.9).drift(0.12),
        Cloud(4.4, seed=8).place(3.6, 1.6).drift(0.08),
        City(base=-4.4, height=3.1, fill="#8fb0dc", windows="#cfe4fb"),
        Hills(height=-2.9, seed=4, fill="#7fbf95"),
        Petals(seed=2),
        hana,
        ren,
    )
    return hana, ren


class OneShot(Scene):
    def construct(self):
        hana, ren = fill_set(self)
        self.play(Talk(ren, "Which style is this?"))
        self.play(hana.animate.express("joy"), ren.animate.express("happy"), run_time=0.4)
        self.wait(1)


class StyleReel(Scene):
    def construct(self):
        hana, ren = fill_set(self)
        self.camera.zoom_to(1.05)
        for name, style in styles.STYLES.items():
            self.style = style
            label = Subtitle(name)
            self.add(label)
            self.play(
                Talk(ren, "Look at us now!", run_time=1.1),
                Sequence(
                    Wait(0.5), hana.animate(run_time=0.3).express("joy").set(tilt=0.05), Wait(0.9)
                ),
            )
            self.remove(label)
            hana.express("happy").set(tilt=0)
