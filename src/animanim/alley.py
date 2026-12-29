"""A narrow alley between buildings, in three dimensions."""

from __future__ import annotations

import random

import numpy as np

from .cel import Shape
from .color import Gradient, color, mix_color
from .geometry import Path
from .space import Box, Space, plate, plates

_EYES = 1.55  # How high the viewer's eyes are above the ground, in metres.


class Alley(Space):
    """A back alley that runs away from the viewer to a bright street.

    ``fill`` is the colour of the walls, and ``light`` that of the street at the end, which also
    falls on the ground and along the edges of things. ``width`` and ``length`` are in metres.
    ``seed`` places the pipes, windows, air conditioners and boxes.
    """

    def __init__(self, horizon: float = -0.6, seed: int = 0, fill="#54555a", light="#fbfdf6",
                 rust="#6e4a3c", width: float = 5.0, length: float = 46, **kwargs):  # fmt: skip
        sky = Path.rect(40, 24)
        super().__init__(horizon=horizon, backdrop=Shape(sky, fill=light), **kwargs)
        self.fill, self.glow, self.rust = color(fill), color(light), color(rust)
        self.length = length
        rng = random.Random(seed)
        half = width / 2
        ground = Box(-60, -_EYES - 1, 0.5, 120, 1, length + 60, self._ground(rng, half))
        ground.near = length + 99  # Everything stands on it, so it is drawn first.
        self.build(ground)
        self.build(Box(-30, -_EYES, length + 14, 60, 34, 6, self._street(rng)))
        for side in (-1, 1):
            near = 0.5
            while near < length:
                deep = rng.uniform(5, 9)
                back = rng.uniform(0, 0.35)
                x = side * (half + back) - (12 if side < 0 else 0)
                high = rng.uniform(9, 16)
                self.build(Box(x, -_EYES, near, 12, high, deep, self._wall(rng, near, side)))
                self._fit_out(rng, side, half + back, near, deep)
                near += deep + rng.choice([0, 0, 0.5])
        self.look(np.zeros(2), 1.0)

    def _tone(self, tone, far: float, amount: float = 0.42):
        """A colour at a distance: the light at the end of the alley fades in."""
        return mix_color(tone, self.glow, amount * min(far / self.length, 1) ** 2)

    def _ground(self, rng, half: float):
        def dress(name, w, h):
            if name != "top":
                return ()
            wet = Gradient([mix_color(self.fill, "#0b0b12", 0.5), self._tone(self.fill, 99, 0.75)],
                           (0, 0), (0, self.length))  # fmt: skip
            slabs, shine = [], []
            for i in range(int(self.length / 1.6)):
                slabs.append((60 - half, i * 1.6, 2 * half, 0.03 + i * 0.002))
            for _ in range(90):
                far = self.length * rng.random() ** 1.4
                long = rng.uniform(0.2, 1.4)
                shine.append((60 + rng.uniform(-0.9, 0.7) * half, far, long, 0.03 + far * 0.006))
            return [
                plate(0, 0, w, h, fill=wet),
                plates(slabs, fill=mix_color(self.fill, "#0b0b12", 0.6)),
                plates(shine, fill=self.glow * (1, 1, 1, 0.14)),
            ]

        return dress

    def _street(self, rng):
        """The sunlit building across the street."""
        pale = mix_color(self.glow, self.fill, 0.12)

        def dress(name, w, h):
            if name != "front":
                return ()
            panes = [(x * 2.6 + 0.5, y * 3.1 + 1, 1.5, 1.7) for x in range(23) for y in range(10)]
            rails = [(0, y * 3.1 + 0.2, w, 0.5) for y in range(1, 11)]
            return [
                plate(0, 0, w, h, fill=self.glow),
                plates(rails, fill=pale),
                plates(panes, fill=mix_color(self.glow, "#7f93a0", 0.4)),
            ]

        return dress

    def _wall(self, rng, far: float, side: int):
        tone = mix_color(self.fill, rng.choice(["#1c2026", "#57504a", "#30363f"]), 0.4)
        ink = {"stroke": "ink", "stroke_width": 0.014, "inked": "scenery"}
        dark = mix_color(tone, "#0a0a12", 0.55)

        def dress(name, w, h):
            if name == "front":
                return [plate(0, 0, w, h, fill=self._tone(dark, far), **ink)]
            if name != ("right" if side < 0 else "left"):
                return ()
            near, end = self._tone(tone, far), self._tone(tone, far + w)
            shades = [near, end] if side < 0 else [end, near]
            stains, joints, chips = [], [], []
            for _ in range(int(w * 1.6)):
                long = rng.uniform(0.6, 3.6)
                at = rng.uniform(0, w - 0.3), rng.uniform(1, h - long)
                stains.append((*at, rng.uniform(0.05, 0.3), long))
                chips.append((rng.uniform(0, w - 0.4), rng.uniform(0.1, 4), rng.uniform(0.05, 0.3),
                              rng.uniform(0.04, 0.2)))  # fmt: skip
            for level in np.arange(rng.uniform(2.2, 3), h, 2.9):
                joints.append((0, level, w, 0.05))
            grime = Gradient([dark, dark * (1, 1, 1, 0)], (0, 0), (0, 2.4))
            return [
                plate(0, 0, w, h, fill=Gradient(shades, (0, 0), (w, 0)), **ink),
                plates(stains, fill=dark * (1, 1, 1, 0.3)),
                plate(0, 0, w, 2.4, fill=grime),
                plates(joints, fill=dark * (1, 1, 1, 0.6)),
                plates(chips, fill=self._tone("#8b8a86", far) * (1, 1, 1, 0.16)),
            ]

        return dress

    def _solid(self, tone, far: float, side: int, marks=None):
        """A thing on a wall. The side towards the street catches its light."""
        ink = {"stroke": "ink", "stroke_width": 0.014, "inked": "scenery"}
        tone = self._tone(color(tone), far)

        def dress(name, w, h):
            shade = {"front": 0.35, "top": 0.0, "bottom": 0.7}.get(name, 0.12)
            cels = [plate(0, 0, w, h, fill=mix_color(tone, "#0a0a12", shade), **ink)]
            if name in ("left", "right"):  # The far edge is nearest to the light.
                at = w * 0.86 if name == "right" else 0
                cels.append(plate(at, 0, w * 0.14, h, fill=mix_color(tone, self.glow, 0.35),
                                  role="light"))  # fmt: skip
            return cels + (marks(name, w, h) if marks else [])

        return dress

    def _fit_out(self, rng, side: int, wall: float, near: float, deep: float) -> None:
        """Pipes, windows, air conditioners and boxes along one building."""
        dark = mix_color(self.fill, "#0a0a12", 0.6)

        def put(low, far, out, high, long, tone, marks=None, off=0.0):
            x = side * (wall - off) - (0 if side < 0 else out)
            thing = Box(x, low - _EYES, far, out, high, long, self._solid(tone, far, side, marks))
            thing.near = near - 0.01 * (1 - (far - near) / deep)  # In front of its own wall.
            self.build(thing)

        def rusty(name, w, h):
            spots = [(0, rng.uniform(0, h * 0.9), w, rng.uniform(0.04, 0.25)) for _ in range(5)]
            return [plates(spots, fill=self.rust * (1, 1, 1, 0.6))]

        def louvres(name, w, h):
            if name == "top":
                return []
            rows = [(w * 0.1, h * k, w * 0.8, h * 0.035) for k in np.arange(0.12, 0.9, 0.09)]
            return [plates(rows, fill=dark * (1, 1, 1, 0.75))]

        def pane(name, w, h):
            if name in ("top", "front"):
                return []
            bars = [(w * k, 0, w * 0.03, h) for k in np.arange(0.06, 1, 0.13)]
            return [
                plate(w * 0.05, h * 0.06, w * 0.9, h * 0.88, fill=self._tone("#20303a", near)),
                plates(bars, fill=dark),
            ]

        pipe = mix_color(self.fill, "#8d8f92", 0.4)
        for _ in range(rng.randint(1, 2)):  # From the roof to the ground.
            put(0, near + rng.uniform(0.3, deep - 0.5), 0.16, 9, 0.16, pipe, rusty, off=0.04)
        for level in sorted(rng.sample([0.55, 0.8, 2.5, 3.0, 3.6], rng.randint(1, 3))):
            put(level, near, 0.12, 0.12, deep, mix_color(pipe, self.rust, 0.35))
        if rng.random() < 0.75:
            long = rng.uniform(1.4, 2.4)
            put(1.5, near + rng.uniform(0.6, deep - long), 0.1, 1.3, long, self.rust, pane)
        for level in (0.05, 2.7):
            if rng.random() < 0.55:
                at = near + rng.uniform(0.4, deep - 1.4)
                put(level, at, 0.42, 0.75, 0.95, mix_color(self.fill, "#a5a6a2", 0.5), louvres)
        if rng.random() < 0.5:
            at = near + rng.uniform(1, deep - 1.2)
            put(0, at, rng.uniform(0.5, 0.8), rng.uniform(0.5, 0.9), 0.9, "#6a645c", rusty)
