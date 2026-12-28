"""Backgrounds and weather."""

from __future__ import annotations

import math
import random

import numpy as np

from .cel import Cel, Circle, Group, Light, Rect, Shape
from .color import Gradient, color, mix_color
from .config import FRAME_HEIGHT
from .geometry import Corner, Path

#: The line around scenery, for the styles that draw one.
_EDGE = {"stroke": "ink", "stroke_width": 0.03, "inked": "scenery"}

_WIDE = 40.0  # Wide enough for any frame, camera move or zoom out.


def _bubbles(circles, size: float, dx: float, dy: float) -> Path:
    """Circles as one path, resized and moved."""
    curves = [Path.ellipse(2 * r * size, 2 * r * size, (x + dx, y + dy)).curves[0]
              for x, y, r in circles]  # fmt: skip
    return Path(curves, [True] * len(curves))


def _crescent(x: float, y: float, r: float, turn: float, half: float) -> Path:
    """A sliver of a circle, broadest in the direction ``turn`` and reaching ``half`` around."""
    out, back = [], []
    for t in np.linspace(-1, 1, 9):
        a, deep = turn + half * t, r * (1 - 0.3 * (1 - t * t))
        out.append((x + r * math.cos(a), y + r * math.sin(a)))
        back.append((x + deep * math.cos(a), y + deep * math.sin(a)))
    return Path.smooth([Corner(*out[0]), *out[1:-1], Corner(*out[-1]), *back[1:-1][::-1]], True)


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
    """A heaped cloud with a flat base.

    It is lit from above, or from the side that ``light`` points to in degrees, where 0 is the
    right and 90 is above. ``rim`` colours the edge that faces the light.
    """

    scenery = True

    def __init__(self, width: float = 5, seed: int = 0, tint="white", shade="#b9cdec",
                 rim=None, light: float = 96, **kwargs):  # fmt: skip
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
        # Small puffs break up the outline, and heap up inside the cloud.
        small = []
        for x, y, r in puffs:
            for _ in range(5):
                a = rng.uniform(-0.3, math.pi + 0.3)
                size = r * rng.uniform(0.2, 0.42)
                small.append((x + r * 0.86 * math.cos(a), y + r * 0.86 * math.sin(a), size))
        lx, ly = math.cos(math.radians(light)), math.sin(math.radians(light))
        body = _bubbles(puffs + small, 1, 0, 0)
        middle = mix_color(shade, tint, 0.5)
        lift = width * 0.055
        lit = _bubbles(puffs, 0.94, lx * lift, ly * lift)
        layers = [Shape(lit, fill=middle, inked=False),
                  Shape(_bubbles(puffs + small, 0.86, lx * lift * 1.7, ly * lift * 1.7),
                        fill=tint, inked=False, clip=True)]  # fmt: skip
        # Soft hollows on the dark side of the heaps, as crescents.
        for x, y, r in sorted(puffs, key=lambda p: -p[1])[1:]:
            if rng.random() < 0.75:
                turn = math.radians(light + 180 + rng.uniform(-25, 25))
                hollow = _crescent(x, y, r * rng.uniform(0.5, 0.8), turn, rng.uniform(0.9, 1.4))
                layers[1].attach(Shape(hollow, fill=mix_color(tint, middle, 0.7), inked=False))
        # The mask is a wide box, so the clouds are cut to a flat base.
        sky = Path.rect(width * 1.5, width)
        sky = Path([sky.curves[0] + (0, width * 0.5 - width * 0.03)], [True])
        heap = Shape(body, *layers, fill=shade, clip=True)
        if rim is not None:
            heap.light = Light(rim, light, width * 0.012, 0.9)
        # The edge is behind the cloud, so only its outer side shows and the puffs stay joined.
        edge = Shape(body, **{**_EDGE, "stroke_width": 0.06})
        self.attach(Shape(sky, edge, heap, clip=True))
        # Thin streaks drift off the base.
        for _ in range(4):
            x, long = rng.uniform(-0.5, 0.5) * width, width * rng.uniform(0.12, 0.3)
            y, thick = -width * rng.uniform(0.05, 0.12), width * rng.uniform(0.006, 0.014)
            streak = Path.smooth([Corner(x - long, y), (x, y + thick), Corner(x + long, y),
                                  (x, y - thick)], closed=True)  # fmt: skip
            self.attach(Shape(streak, fill=rng.choice([shade, middle]), inked=False))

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
    """Rows of buildings with lit windows, paler with distance.

    ``haze`` is the colour that the distance fades to. ``light`` colours the walls and roofs that
    face a low sun, on the left if ``sun`` is negative and on the right if it is positive.
    """

    scenery = True

    def __init__(self, base: float = -4.5, height: float = 3, seed: int = 0, fill="#5d6f9e",
                 windows="#ffe9a8", haze=None, light=None, sun: float = -1, **kwargs):  # fmt: skip
        super().__init__(**{"z": -85, "parallax": 0.25, **kwargs})
        haze = mix_color(fill, "white", 0.55) if haze is None else haze
        for row, (far, tall) in enumerate(((0.72, 1.12), (0.4, 1.02), (0.0, 1.0))):
            rng = random.Random(seed + 101 * (2 - row))
            tone = mix_color(fill, haze, far)
            self._row(rng, base, height * tall, tone, mix_color(windows, haze, far * 0.8),
                      None if light is None else mix_color(light, haze, far), sun,
                      1 - 0.3 * far, row == 2)  # fmt: skip
            # Mist lies between the rows.
            if row < 2:
                clear = color(haze) * (1, 1, 1, 0)
                mist = Gradient([color(haze) * (1, 1, 1, 0.75), clear], (0, base - 0.4),
                                (0, base + height * 0.75))  # fmt: skip
                self.attach(Shape(Path.rect(_WIDE, 24), fill=mist))

    def _row(self, rng, base, height, fill, windows, light, sun, scale, near):
        dark = mix_color(fill, "#1a1838", 0.22)
        blocks, sides, lit, panes, unlit, tops = [], [], [], [], [], []
        x = -_WIDE / 2

        def box(into, left, low, wide, tall):
            into.append(Path.rect(wide, tall).curves[0] + (left + wide / 2, low + tall / 2))

        while x < _WIDE / 2:
            w, h = rng.uniform(0.7, 1.5) * scale, height * rng.uniform(0.45, 1)
            top = base + h
            box(blocks, x, top - h - 6, w, h + 6)
            # The side away from the sun is dark.
            side = w * rng.uniform(0.18, 0.3)
            box(sides, x + w - side if sun < 0 else x, top - h - 6, side, h + 6)
            if light is not None:
                box(lit, x if sun < 0 else x + w - 0.045, top - h - 6, 0.045, h + 6)
                box(lit, x, top - 0.035, w, 0.035)
            # Roofs carry tanks, stairs and aerials.
            kind = rng.random()
            if kind < 0.45:
                wide = w * rng.uniform(0.25, 0.5)
                box(
                    blocks, x + rng.uniform(0.05, 0.4) * w, top - 0.02, wide, rng.uniform(0.1, 0.24)
                )
            if kind > 0.35:
                at, tall = x + rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.55) * scale
                box(tops, at, top, 0.022, tall)
                for k in range(rng.randint(0, 2)):
                    box(tops, at - 0.06, top + tall * (0.6 + 0.25 * k), 0.14, 0.018)
            # Windows sit in even rows, and some floors have a balcony along them.
            step_x, step_y = 0.24 * scale, 0.32 * scale
            across = int((w - 0.16) / step_x)
            inset = (w - across * step_x) / 2
            for floor in range(int(h / step_y) + 3):
                y = top - 0.3 * scale - floor * step_y
                if near and rng.random() < 0.22:
                    box(tops, x, y - 0.075, w, 0.03)
                for column in range(across):
                    into = panes if rng.random() < 0.26 else unlit
                    left = x + inset + column * step_x + step_x * 0.22
                    box(into, left, y - 0.05, 0.1 * scale + 0.02, 0.15 * scale)
            x += w + rng.choice([0, 0, 0.15])

        def joined(curves, **look):
            return Shape(Path(curves, [True] * len(curves)), **look)

        self.attach(joined(tops, fill=dark), joined(blocks, fill=fill, **_EDGE))
        self.attach(joined(sides, fill=mix_color(fill, dark, 0.6), role="shade"))
        self.attach(joined(unlit, fill=mix_color(fill, dark, 0.75)), joined(panes, fill=windows))
        if lit:
            self.attach(joined(lit, fill=light, role="light"))


class Railing(Group):
    """A fence along the edge of a roof or a balcony, with posts, bars and a handrail.

    ``light`` colours the edges that catch a low sun.
    """

    scenery = True

    def __init__(self, top: float = -1.5, fill="#3a3558", light=None, gap: float = 0.9, **kwargs):
        super().__init__(**{"z": -40, "parallax": 0.75, **kwargs})
        edge = {**_EDGE, "stroke_width": 0.02}
        dark, pale = mix_color(fill, "#0d0b20", 0.45), light or mix_color(fill, "white", 0.3)
        rng, count = random.Random(3), int(13 / gap)
        for i in range(-count * 2, count * 2 + 1):
            post = i % 4 == 0
            wide, x = (0.13 if post else 0.06), i * gap / 2
            self.attach(Rect(wide, 6, fill=fill, **edge).place(x, top - 3))
            self.attach(Rect(wide * 0.4, 6, fill=dark, role="shade").place(x + wide * 0.3, top - 3))
            self.attach(Rect(0.014, 6, fill=pale, role="light").place(x - wide * 0.42, top - 3))
            if post:  # A foot plate with bolts, just under the handrail.
                self.attach(Rect(0.24, 0.1, fill=fill, **edge).place(x, top - 0.14))
                for side in (-0.08, 0.08):
                    self.attach(Circle(0.018, fill=dark, stroke=None).place(x + side, top - 0.14))
        self.attach(Rect(_WIDE, 0.18, fill=fill, **edge).place(0, top))
        self.attach(Rect(_WIDE, 0.07, fill=dark, role="shade").place(0, top - 0.055))
        self.attach(Rect(_WIDE, 0.028, fill=pale, role="light").place(0, top + 0.07))
        for _ in range(46):  # Chips in the paint.
            x, long = rng.uniform(-13, 13), rng.uniform(0.02, 0.09)
            chip = Path.ellipse(long, 0.016, (x, top + rng.uniform(-0.02, 0.05)))
            self.attach(Shape(chip, fill=dark))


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
