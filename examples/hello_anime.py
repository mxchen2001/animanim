"""A short scene that uses most of the library. Render it with::

animanim examples/hello_anime.py HelloAnime -q m
"""

from animanim import *

HANA = Design(face="gentle")
REN = Design(face="cool", hair="#d9803f", eyes="#3fa06a", hair_style="short", collar="#7a2f3f",
             scarf="#f0c34a")  # fmt: skip


class HelloAnime(Scene):
    def construct(self):
        self.spring_morning()
        self.challenge()
        self.together()

    def backdrop(self):
        self.add(
            Sky(),
            Sun().place(6.0, 3.0),
            Cloud(6, seed=3).place(-4.2, 0.5).drift(0.12),
            Cloud(4.4, seed=8).place(3.4, 1.0).drift(0.08),
            City(base=-4.4, height=3.1, fill="#8fb0dc", windows="#cfe4fb"),
            Hills(height=-2.9, seed=4, fill="#7fbf95"),
        )

    def say(self, who, line, *others):
        """Speak a line with its subtitle."""
        subtitle = Subtitle(line)
        self.add(subtitle)
        self.play(Talk(who, line), *others)
        self.wait(0.5)
        self.remove(subtitle)

    def spring_morning(self):
        self.backdrop()
        self.add(Petals(seed=2))
        self.camera.place(-1.5, 1.6)
        title = Text("animanim", size=1.5, bold=True, fill="#f2638c", z=80)
        title.set_stroke("white", 0.06)
        title.move_to((-1.5, 1.6))
        self.play(Draw(title, run_time=1.4), self.camera.animate(run_time=1.4).shift((0.4, -0.3)))
        self.wait(0.4)

        hana = Character(HANA).idle(wind=0.5).look(0.7, 0.2).place(0, -0.2)
        self.play(
            FadeOut(title, shift=UP * 0.5, run_time=0.5),
            FadeIn(hana, shift=UP * 0.8, run_time=0.9),
            self.camera.animate(run_time=1.6).place(0, 0),
        )
        self.play(hana.animate.look(0, 0), Blink(hana), run_time=0.6)
        self.play(hana.animate(run_time=0.4).express("happy"))
        self.say(hana, "Hello, world!", self.camera.animate(run_time=1.4).zoom_to(1.12))
        self.play(hana.animate(run_time=0.3).express("joy").set(tilt=0.1))
        self.wait(0.8)

    def challenge(self):
        self.clear()
        self.background = "#1d1740"
        self.camera.zoom_to(1.5).place(0, 0)
        ren = Character(REN).express("angry").set(nod=-0.3).idle(wind=1.4, seed=5)
        self.add(SpeedLines(tint="#6a5cc8"), ren)
        self.play(
            Flash(),
            Shake(self.camera, 0.35),
            self.camera.animate(run_time=1.2, rate_func=ease_out).zoom_to(1.9),
        )
        self.play(ren.animate(run_time=0.25, rate_func=snap).express("determined").set(nod=0.1))
        self.say(ren, "I won't lose!", self.camera.animate.zoom_to(2.05))

    def together(self):
        self.clear()
        self.backdrop()
        self.add(Petals(seed=6))
        self.camera.zoom_to(1).place(0, 0)
        hana = Character(HANA).idle(wind=0.4, seed=1).look(0.6).place(-2.6, -0.4)
        ren = Character(REN).idle(wind=0.4, seed=2).look(-0.6).place(7.5, -0.4)
        self.add(hana, ren)
        self.play(ren.animate(run_time=0.8, rate_func=ease_out).place(2.6, -0.4))
        surprise = FocusLines(center=(-2.6, 0), radius=3.4)
        self.add(surprise)
        self.play(
            hana.animate.express("surprised"),
            Sequence(
                hana.animate(run_time=0.12).scale((0.95, 1.06)),
                hana.animate(run_time=0.3, rate_func=bounce).scale((1 / 0.95, 1 / 1.06)),
            ),
            run_time=0.4,
        )
        self.wait(0.4)
        self.remove(surprise)
        self.play(
            Together(
                hana.animate.express("joy").set(turn=0.3, tilt=-0.08),
                ren.animate.express("happy").set(turn=-0.3, tilt=0.06),
                lag=0.25,
            ),
            self.camera.animate(run_time=1.5).zoom_to(1.08),
        )
        self.wait(1)
