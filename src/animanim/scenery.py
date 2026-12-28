"""Backgrounds and weather."""

from __future__ import annotations

import math
import random

import numpy as np

from .cel import Cel, Group, Shape
from .color import Gradient, mix_color
from .config import FRAME_HEIGHT
from .geometry import Corner, Path

#: The line around scenery, for the styles that draw one.
_EDGE = {"stroke": "ink", "stroke_width": 0.03, "inked": "scenery"}

_WIDE = 40.0  # Wide enough for any frame, camera move or zoom out.


class Sky(Shape):
    """A gradient behind everything. ``colors`` run from the top of the frame to ``horizon``."""

    scenery = True

    def __init__(self, colors=("#3f7fd4", "#8cc4f0", "#e8f6ff"), horizon: float = -2.5, **kwargs):
        kwargs = {"z": -100, "parallax": 0, **kwargs}
        fill = Gradient(colors, (0, FRAME_HEIGHT / 2), (0, horizon))
        super().__init__(Path.rect(_WIDE, 20), fill=fill, **kwargs)


class Sun(Group):
    """A disc with a soft glow."""

    scenery = True

    def __init__(self, radius: float = 0.6, tint="#fff3cf", **kwargs):
        kwargs = {"z": -95, "parallax": 0.05, "blend": "screen", **kwargs}
        reach = radius * 6
        clear = np.array([0, 0, 0, 0])
        glow = Gradient([mix_color(tint, "white", 0.2), mix_color(tint, clear, 0.72), clear],
                        (0, 0), (reach, 0), stops=[0, 0.25, 1], radial=True)  # fmt: skip
        super().__init__(
            Shape(Path.ellipse(2 * reach, 2 * reach), fill=glow),
            Shape(Path.ellipse(2 * radius, 2 * radius), fill="white", **_EDGE),
            **kwargs,
        )


class Cloud(Group):
    """A heaped summer cloud with a flat base and one tone of shade."""

    scenery = True

    def __init__(self, width: float = 5, seed: int = 0, tint="white", shade="#b9cdec", **kwargs):
        super().__init__(**{"z": -90, "parallax": 0.15, **kwargs})
        rng = random.Random(seed)
        count = 9
        puffs = []
        for i in range(count):
            u = 2 * i / (count - 1) - 1
            size = width * (0.09 + 0.13 * (1 - u * u)) * rng.uniform(0.8, 1.2)
            puffs.append((u * width * 0.42, size * rng.uniform(0.3, 0.9), size))
        for i in range(4):
            size = width * rng.uniform(0.1, 0.15)
            puffs.append((width * (0.14 * i - 0.21), width * rng.uniform(0.2, 0.3), size))
        circles = [Path.ellipse(2 * r, 2 * r, (x, y)) for x, y, r in puffs]
        body = Path([c.curves[0] for c in circles], [True] * len(circles))
        lift = width * 0.055
        lit = [Path.ellipse(1.96 * r, 1.8 * r, (x - r * 0.1, y + lift)) for x, y, r in puffs]
        light = Path([c.curves[0] for c in lit], [True] * len(lit))
        # The mask is a wide box, so the clouds are cut to a flat base.
        sky = Path.rect(width * 1.4, width)
        sky = Path([sky.curves[0] + (0, width * 0.5 - width * 0.03)], [True])
        heap = Shape(body, Shape(light, fill=tint, inked=False), fill=shade, clip=True)
        # The edge is behind the cloud, so only its outer side shows and the puffs stay joined.
        edge = Shape(body, **{**_EDGE, "stroke_width": 0.06})
        self.attach(Shape(sky, edge, heap, clip=True))

    def drift(self, speed: float = 0.1) -> Cloud:
        """Slide sideways at ``speed`` units a second."""
        self.add_updater(lambda cloud, dt: cloud.shift((speed * dt, 0)))
        return self


class Hills(Shape):
    """A rolling ridge that fills the frame below it."""

    scenery = True

    def __init__(self, height: float = -2, roughness: float = 0.5, seed: int = 0, fill="#6fae8a",
                 **kwargs):  # fmt: skip
        kwargs = {"z": -80, "parallax": 0.3, **kwargs}
        rng = random.Random(seed)
        waves = [(rng.uniform(0.25, 0.5), rng.uniform(0, 6)), (rng.uniform(0.7, 1.2), 1.7)]
        ridge = []
        for x in np.linspace(-_WIDE / 2, _WIDE / 2, 60):
            y = sum(math.sin(x * f + p) * roughness / (i + 1) for i, (f, p) in enumerate(waves))
            ridge.append((x, height + y))
        ends = [Corner(_WIDE / 2, -12), Corner(-_WIDE / 2, -12)]
        points = [Corner(*ridge[0]), *ridge[1:-1], Corner(*ridge[-1]), *ends]
        super().__init__(Path.smooth(points, closed=True), fill=fill, **{**_EDGE, **kwargs})


class City(Group):
    """A row of buildings with lit windows."""

    scenery = True

    def __init__(self, base: float = -4.5, height: float = 3, seed: int = 0, fill="#5d6f9e",
                 windows="#ffe9a8", **kwargs):  # fmt: skip
        super().__init__(**{"z": -85, "parallax": 0.25, **kwargs})
        rng = random.Random(seed)
        blocks, lights = [], []
        x = -_WIDE / 2
        while x < _WIDE / 2:
            w, h = rng.uniform(0.7, 1.5), height * rng.uniform(0.45, 1)
            blocks.append(Path.rect(w, h + 6).curves[0] + (x + w / 2, base + h / 2 - 3))
            for row in range(int(h / 0.32) - 1):
                for column in range(int((w - 0.2) / 0.24)):
                    if rng.random() < 0.3:
                        at = (x + 0.22 + column * 0.24, base + h - 0.3 - row * 0.32)
                        lights.append(Path.rect(0.1, 0.15).curves[0] + at)
            x += w + rng.choice([0, 0, 0.15])
        self.attach(
            Shape(Path(blocks, [True] * len(blocks)), fill=fill, **_EDGE),
            Shape(Path(lights, [True] * len(lights)), fill=windows),
        )


class Petals(Cel):
    """Cherry blossom petals blowing across the frame."""

    def __init__(self, count: int = 40, wind: float = -0.9, seed: int = 0, tint="#ffc4d6",
                 size: float = 0.13, **kwargs):  # fmt: skip
        super().__init__(**{"z": 50, "parallax": 0.0, **kwargs})
        rng = random.Random(seed)
        petal = Path.smooth([Corner(0, -1), (0.62, -0.1), (0.42, 0.75), Corner(0, 0.6),
                             (-0.42, 0.75), (-0.62, -0.1)], closed=True)  # fmt: skip
        self.wind = wind
        self.time = 0.0
        self.flights = []
        for _ in range(count):
            near = rng.uniform(0.6, 1.5)
            flight = {
                "x": rng.uniform(-10, 10), "y": rng.uniform(-5.5, 5.5), "near": near,
                "fall": rng.uniform(0.5, 0.9), "phase": rng.uniform(0, 6),
                "spin": rng.uniform(1, 3),
            }  # fmt: skip
            fill = mix_color(tint, "white", rng.uniform(0, 0.45))
            self.flights.append(flight)
            edge = {**_EDGE, "stroke_width": 0.022 / (size * near)}
            self.attach(Shape(petal, fill=fill, **edge).scale(size * near))
        self._size = size
        self._fly()
        self.add_updater(Petals._advance)

    def _advance(self, dt: float) -> None:
        self.time += dt
        self._fly()

    def _fly(self) -> None:
        for petal, f in zip(self.children, self.flights, strict=True):
            t = self.time
            sway = math.sin(t * 1.6 + f["phase"])
            x = f["x"] + self.wind * f["near"] * t + sway * 0.3
            y = f["y"] - f["fall"] * f["near"] * t
            # Wrap around just outside the frame, so the supply never runs out.
            petal.pos = np.array([(x + 10) % 20 - 10, (y + 5.5) % 11 - 5.5])
            petal.rotation = f["phase"] + f["spin"] * t
            flip = 0.35 + 0.65 * abs(math.cos(t * f["spin"] * 0.8 + f["phase"]))
            petal.scaling = np.array([flip, 1]) * self._size * f["near"]
