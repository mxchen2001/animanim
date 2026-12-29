"""The cinematic preset and its lighting set-ups. Two original characters, six shots.

animanim examples/cinematic.py Drama -q m
"""

from animanim import *

MIO = Design(hair="#3a4a4c", eyes="#c98a3a", skin="#f6d3c4", outfit="shirt", scarf="#8c2f39",
             top="#ece8ee", hair_style="tied", ahoge=False, shoulders=0.84,
             lids=0.84, head="drawn")  # fmt: skip
KAITO = Design(hair="#8a5a3c", eyes="#5b87a8", skin="#f2caa6", outfit="shirt", scarf="#23272f",
               top="#eceae0", hair_style="messy", ahoge=False, shoulders=1.02, iris=0.7,
               lids=0.84, head="drawn")  # fmt: skip


def street(scene):
    scene.add(
        Sky(),
        Cloud(4.5, seed=3).place(-4.6, 1.7).drift(0.1),
        Cloud(3.4, seed=8).place(4.4, 2.5).drift(0.07),
        City(base=-4.6, height=5.4, seed=5, fill="#6f86ad"),
        City(base=-5.2, height=3.4, seed=9, fill="#4a5c80", z=-82, parallax=0.4),
    )


class Drama(Scene):
    style = "cinematic"

    def construct(self):
        for shot in (
            self.meeting,
            self.shadow,
            self.chorus,
            self.surface,
            self.alley,
            self.morning,
        ):
            self.clear()
            self.camera.place(0, 0).zoom_to(1)
            shot()

    def meeting(self):
        street(self)
        mio = Character(MIO).idle(wind=0.3, seed=1).look(0.5).place(-2.3, 0)
        kaito = Character(KAITO).idle(wind=0.3, seed=2).look(-0.5).place(2.3, 0.15)
        self.add(mio, kaito)
        self.play(Talk(kaito, "You came back."), self.camera.animate(run_time=1.6).zoom_to(1.08))
        self.play(mio.animate(run_time=0.4).set(smile=0.7, blush=1, gaze_y=-0.2))
        self.wait(0.5)

    def shadow(self):
        self.camera.zoom_to(1.7).place(0, -0.1)
        street(self)
        kaito = Character(KAITO).idle(wind=0.2, seed=4).set(cast=0.15)
        self.add(kaito)
        self.play(kaito.animate(run_time=1.2).express("angry").set(cast=0.6, nod=-0.3))
        self.wait(0.6)

    def chorus(self):
        """One character in full colour. The rest are reduced to red."""
        self.style = styles.CINEMATIC.but(scenery=styles.CINEMATIC_RED.scenery)
        street(self)
        red = {"style": "cinematic-red"}
        self.add(
            Character(KAITO, **red).look(0.5, 0.2).express("angry").scale(1.5).place(-4.4, 0.6),
            Character(MIO, **red).look(-0.5).express("sad").scale(1.5).place(4.4, 0.6),
            Character(MIO, z=5).idle(wind=0.8).express("determined").place(0, -0.7),
        )
        self.play(self.camera.animate(run_time=1.8, rate_func=ease_out).zoom_to(1.12))

    def surface(self):
        self.style = "cinematic-blue"
        street(self)
        self.add(Character(KAITO).idle(wind=1.2, seed=3).look(-0.6, 0.6).set(cast=0.45))
        self.play(self.camera.animate(run_time=1.8).zoom_to(1.15).shift((0, 0.3)))

    def alley(self):
        """The dark of the alley falls on her too, through the ``ambient`` of her light."""
        self.style = "cinematic"
        dark = Light("#dfe8ee", angle=15, width=0.014, strength=0.7, ambient="#2c2a3a", amount=0.68)
        mio = Character(MIO).idle(wind=0.2, seed=5).lit(dark).look(-0.5).scale(1.5)
        self.add(Alley(seed=3), mio.place(0.4, -0.2))
        self.camera.zoom_to(1.2)
        self.play(Talk(mio, "Who is there?"), self.camera.animate(run_time=1.8).zoom_to(1.4))

    def morning(self):
        self.style = "cinematic-pale"
        street(self)
        mio = Character(MIO).idle(wind=0.6, seed=6).look(0.2, 0.1)
        self.add(mio)
        self.camera.zoom_to(1.35)
        self.play(mio.animate(run_time=0.8).set(smile=0.8, blush=0.9), Blink(mio))
        self.wait(1)
