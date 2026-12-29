"""Small helpers for lists of points, shared by the parts of a character."""

from __future__ import annotations

import math

from .geometry import Corner, Path
from .solid import View

C = Corner


def mix_points(a, b, t: float) -> list:
    return [p + (q - p) * t for p, q in zip(a, b, strict=True)]


def width_of(path: Path) -> float:
    left, _, right, _ = path.bounds()
    return right - left


def to_side(points, side: int) -> list:
    """Points drawn for the right of the screen, mirrored when ``side`` is -1."""
    return [C(p[0] * side, p[1]) if isinstance(p, C) else (p[0] * side, p[1]) for p in points]


def moved_by(points, x: float, y: float) -> list:
    return [C(p[0] + x, p[1] + y) if isinstance(p, C) else (p[0] + x, p[1] + y) for p in points]


def mirrored(half) -> list:
    """Close a half outline that runs down from the centre line at the top to the bottom."""
    inner = half[1:-1] if half[-1][0] == 0 else half[1:]
    return [*half, *reversed(to_side(inner, -1))]


def circle_points(x: float, y: float, rx: float, ry: float, count: int = 8) -> list:
    angles = [2 * math.pi * i / count for i in range(count)]
    return [(x + rx * math.cos(a), y + ry * math.sin(a)) for a in angles]


def ragged_hem(count: int, low: float, high: float) -> list:
    """Pointed ends all the way round. Their widths and lengths are uneven, so that they look
    like locks of hair that were cut by hand."""
    out, step = [], 2 * math.pi / count
    for i in range(count):
        near, far = uneven(i), uneven(i + 40)
        tip, notch = (i + 0.2 + 0.35 * near) * step, (i + 0.75 + 0.2 * far) * step
        end = low + (high - low) * 0.5 * far
        # The edges of a lock bow outwards on one side and inwards on the other.
        out += [C(tip, end), (tip + (notch - tip) * 0.7, end + (high - end) * 0.4),
                C(notch, high - (high - low) * 0.25 * near)]  # fmt: skip
    return out


def uneven(i: float) -> float:
    """A number from 0 to 1 that looks random, and is the same for every frame."""
    return math.sin(i * 12.9898 + 4.1) * 43758.5453 % 1


def cut_ends(tube) -> list:
    """The outline of a limb that ends in a straight cut."""
    half = len(tube) // 2
    return [C(*p) if i in (half - 1, half) else p for i, p in enumerate(tube)]


def tube_outline(rows, view: View) -> list:
    """The outline of an upright limb, from rows of height, centre, half width, and depth."""
    left, right = [], []
    for y, x, half, z, deep in rows:
        middle, reach = x * view.cos + z * view.sin, math.hypot(half * view.cos, deep * view.sin)
        left.append((middle - reach, y))
        right.append((middle + reach, y))
    return [*right, *reversed(left)]
