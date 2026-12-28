"""Anime shorthand: speed lines, focus lines, camera shake and flashes."""

from __future__ import annotations

import math
import random

import numpy as np

from .animation import Animation
from .camera import Camera
from .cel import Cel, Shape
from .geometry import Path
from .rates import linear


class _Redrawn(Shape):
    """Lines drawn afresh every few frames, so they flicker as if each frame were inked by hand."""

    def __init__(self, tint, seed: int, **kwargs):
        super().__init__(Path(), fill=tint, **kwargs)
        self.rng = random.Random(seed)
        self.redraw()
        self.add_updater(lambda lines, dt: lines.redraw(), on=None)

    def redraw(self) -> None:
        wedges = self.wedges()
        self.path = Path([Path.polyline(w, closed=True).curves[0] for w in wedges],
                         [True] * len(wedges))  # fmt: skip

    def wedges(self) -> list:
        raise NotImplementedError


class FocusLines(_Redrawn):
    """Lines converging on ``center``, for shock or intensity."""

    def __init__(self, center=(0, 0), radius: float = 3.2, count: int = 90, tint="white",
                 seed: int = 0, **kwargs):  # fmt: skip
        self.focus, self.radius, self.count = np.asarray(center, dtype=float), radius, count
        super().__init__(tint, seed, **{"z": 60, "parallax": 0, **kwargs})

    def wedges(self):
        out = []
        for i in range(self.count):
            angle = 2 * math.pi * (i + self.rng.uniform(-0.5, 0.5)) / self.count
            spread = self.rng.uniform(0.003, 0.016)
            near = self.radius * self.rng.uniform(0.85, 1.6)
            # Wider than tall, to match the frame.
            tip = self.focus + near * np.array([math.cos(angle) * 1.45, math.sin(angle)])
            ends = [self.focus + 18 * np.array([math.cos(a), math.sin(a)])
                    for a in (angle - spread, angle + spread)]  # fmt: skip
            out.append([tip, *ends])
        return out


class SpeedLines(_Redrawn):
    """Streaks along ``angle``, for a character moving fast."""

    def __init__(self, angle: float = 0, count: int = 60, tint="white", seed: int = 0, **kwargs):
        self.count = count
        super().__init__(tint, seed, **{"z": -50, "parallax": 0, **kwargs})
        self.rotation = angle

    def wedges(self):
        out = []
        for _ in range(self.count):
            x, y = self.rng.uniform(-12, 6), self.rng.uniform(-9, 9)
            length, half = self.rng.uniform(3, 12), self.rng.uniform(0.01, 0.06)
            out.append([(x, y), (x + length * 0.3, y + half), (x + length, y),
                        (x + length * 0.3, y - half)])  # fmt: skip
        return out


class Shake(Animation):
    """Jolt the camera. It settles by the end and does not disturb other camera moves."""

    def __init__(self, camera: Camera, strength: float = 0.25, *, run_time: float = 0.6,
                 seed: int = 0, **kwargs):  # fmt: skip
        super().__init__(camera, run_time=run_time, **{"rate_func": linear, "on": 1, **kwargs})
        self.strength = strength
        self.rng = random.Random(seed)

    def interpolate(self, alpha):
        angle = self.rng.uniform(0, 2 * math.pi)
        reach = self.strength * (1 - alpha) ** 2
        self.cel.shake = reach * np.array([math.cos(angle), math.sin(angle)])


class Flash(Animation):
    """Fill the screen with a colour that fades away, for an impact or a cut."""

    remover = True

    def __init__(self, tint="white", *, run_time: float = 0.4, **kwargs):
        sheet: Cel = Shape(Path.rect(40, 20), fill=tint, z=900, parallax=0)
        super().__init__(sheet, run_time=run_time, **{"rate_func": linear, "on": 1, **kwargs})

    def interpolate(self, alpha):
        self.cel.opacity = (1 - alpha) ** 1.5
