"""The pen: strokes that swell and thin like those of a nib, and shadows built from them."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cel import Group, Shape
from .drawing import uneven
from .geometry import Path, sample_curves


@dataclass(frozen=True)
class Nib:
    """How hard a pen is pressed along a stroke.

    The line starts and ends as thin as ``tip``. It grows over the share ``start`` of its length
    and dies away over the share ``end``. ``peak`` is where it is heaviest, and ``low`` how thin it
    gets away from there, next to 1 at the peak.
    """

    start: float = 0.25
    end: float = 0.35
    peak: float = 0.45
    low: float = 0.6
    tip: float = 0.0

    def __call__(self, s):
        s = np.asarray(s, dtype=float)
        away = np.where(s < self.peak, (self.peak - s) / max(self.peak, 1e-6),
                        (s - self.peak) / max(1 - self.peak, 1e-6))  # fmt: skip
        body = self.low + (1 - self.low) * (1 + np.cos(np.pi * np.clip(away, 0, 1))) / 2
        rise = np.clip(s / max(self.start, 1e-6), 0, 1)
        fall = np.clip((1 - s) / max(self.end, 1e-6), 0, 1)
        ends = np.minimum(rise**0.75, fall**0.85)
        return body * (self.tip + (1 - self.tip) * ends)


#: The outer edge of a figure: heavy, and hardly thinner where the pen lands.
CONTOUR = Nib(0.12, 0.14, 0.5, 0.72, 0.25)
#: A line that lands firmly and is flicked away, for hair and folds.
FLICK = Nib(0.1, 0.85, 0.2, 0.7)
#: A line that comes from nothing and goes to nothing.
SWEEP = Nib(0.45, 0.5, 0.5, 0.6)


def pen(points, width: float, nib: Nib = SWEEP, stroke="#1a1420", **kwargs) -> Shape:
    """A pen stroke through points. ``points`` can also be a :class:`~animanim.geometry.Path`."""
    path = points if isinstance(points, Path) else Path.smooth(points)
    line = Shape(path, stroke=stroke, stroke_width=width, **kwargs)
    line.taper = nib
    return line


def hatching(area: Path, angle: float, gap: float, width: float, stroke="#1a1420",
             fade: float = 0.0, seed: int = 0) -> Group:  # fmt: skip
    """Fill a closed area with parallel pen strokes.

    ``angle`` is their direction in degrees, and ``gap`` how far apart they are. Each lands on one
    edge and is flicked towards the other. With ``fade`` the ends are uneven and stop short of
    that edge by up to this share of their length.
    """
    turn = np.radians(angle)
    along, across = np.array([np.cos(turn), np.sin(turn)]), np.array([-np.sin(turn), np.cos(turn)])
    rings = [sample_curves(c, 10)[0] for c in area.curves if len(c)]
    lines = Group()
    if not rings:
        return lines
    flat = [np.stack([r @ along, r @ across], axis=1) for r in rings]
    low = min(r[:, 1].min() for r in flat)
    high = max(r[:, 1].max() for r in flat)
    for i, level in enumerate(np.arange(np.floor(low / gap), high / gap + 1) * gap):
        cuts = []
        for ring in flat:
            a, b = ring, np.roll(ring, -1, axis=0)
            hit = (a[:, 1] <= level) != (b[:, 1] <= level)
            t = (level - a[hit, 1]) / (b[hit, 1] - a[hit, 1])
            cuts += (a[hit, 0] + (b[hit, 0] - a[hit, 0]) * t).tolist()
        cuts.sort()
        for start, end in zip(cuts[::2], cuts[1::2], strict=False):
            end = start + (end - start) * (1 - fade * uneven(i * 3.7 + seed))
            if end - start < gap * 0.8:
                continue
            bow = across * (end - start) * 0.03
            p, q = start * along + level * across, end * along + level * across
            lines.attach(pen([p, (p + q) / 2 + bow, q], width, FLICK, stroke))
    return lines
