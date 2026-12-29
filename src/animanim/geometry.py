"""Bezier outlines. Every curve is cubic, so any outline can morph into any other."""

from __future__ import annotations

from collections.abc import Iterable
from typing import NamedTuple

import numpy as np
import skia

KAPPA = 0.5522847498


class Corner(NamedTuple):
    """A point that :meth:`Path.smooth` turns sharply at, such as the tip of a lock of hair."""

    x: float
    y: float


class Path:
    """One or more subpaths, each an ``(n, 4, 2)`` array of joined cubic curves."""

    def __init__(self, curves: Iterable[np.ndarray] = (), closed: Iterable[bool] = ()):
        self.curves = [np.asarray(c, dtype=float).reshape(-1, 4, 2) for c in curves]
        self.closed = list(closed)
        if len(self.curves) != len(self.closed):
            raise ValueError("each subpath needs a closed flag")

    # Constructors

    @classmethod
    def smooth(cls, points, closed: bool = False) -> Path:
        """A curve through ``points`` that is smooth except where a point is a :class:`Corner`."""
        sharp = np.array([isinstance(p, Corner) for p in points])
        pts = np.array([tuple(p) for p in points], dtype=float)
        if len(pts) < 2:
            raise ValueError("a curve needs at least 2 points")
        if closed:
            pts, sharp = np.vstack([pts, pts[:1]]), np.append(sharp, sharp[0])
        delta = np.diff(pts, axis=0)
        length = np.maximum(np.linalg.norm(delta, axis=1), 1e-9)[:, None]
        direction = delta / length
        # The velocity at each point, weighted by chord length so uneven spacing does not overshoot.
        before, after = np.roll(direction, 1, 0), direction
        len_before, len_after = np.roll(length, 1, 0), length
        velocity = (before * len_after + after * len_before) / (len_before + len_after)
        # Keep round shapes round, but let a hairpin bend tighten.
        speed = np.linalg.norm(velocity, axis=1)[:, None]
        velocity = velocity / np.maximum(speed, 0.5)
        velocity = np.vstack([velocity, velocity[:1]])
        if not closed:
            sharp[0] = sharp[-1] = True
        v0, v1 = velocity[:-1].copy(), velocity[1:].copy()
        s0, s1 = sharp[:-1, None], sharp[1:, None]
        end0, end1 = 1.5 * direction - 0.5 * v1, 1.5 * direction - 0.5 * v0
        both = s0 & s1
        v0, v1 = (
            np.where(both, direction, np.where(s0, end0, v0)),
            np.where(both, direction, np.where(s1, end1, v1)),
        )
        a, b = pts[:-1], pts[1:]
        curves = np.stack([a, a + v0 * length / 3, b - v1 * length / 3, b], axis=1)
        return cls([curves], [closed])

    @classmethod
    def polyline(cls, points, closed: bool = False) -> Path:
        return cls.smooth([Corner(*p) for p in points], closed)

    @classmethod
    def ellipse(cls, width: float, height: float, center=(0, 0)) -> Path:
        k = KAPPA
        unit = np.array(
            [
                [(1, 0), (1, k), (k, 1), (0, 1)],
                [(0, 1), (-k, 1), (-1, k), (-1, 0)],
                [(-1, 0), (-1, -k), (-k, -1), (0, -1)],
                [(0, -1), (k, -1), (1, -k), (1, 0)],
            ]
        )
        return cls([unit * (width / 2, height / 2) + np.asarray(center, dtype=float)], [True])

    @classmethod
    def rect(cls, width: float, height: float, radius: float = 0) -> Path:
        w, h = width / 2, height / 2
        r = min(radius, w, h)
        if r <= 0:
            return cls.polyline([(-w, -h), (w, -h), (w, h), (-w, h)], closed=True)
        k = r * (1 - KAPPA)
        curves = []
        corners = [((w, -h), (1, 0), (0, 1)), ((w, h), (0, 1), (-1, 0))]
        corners += [((-w, h), (-1, 0), (0, -1)), ((-w, -h), (0, -1), (1, 0))]
        last = np.array([-w + r, -h])
        for point, arriving, leaving in np.array(corners, dtype=float):
            a, b = point - arriving * r, point + leaving * r
            curves.append([last, last + (a - last) / 3, a - (a - last) / 3, a])
            curves.append([a, point - arriving * k, point + leaving * k, b])
            last = b
        return cls([curves], [True])

    @classmethod
    def from_skia(cls, path: skia.Path) -> Path:
        curves, closed, current = [], [], []

        def flush(is_closed):
            if current:
                curves.append(np.array(current))
                closed.append(is_closed)
                current.clear()

        for verb, raw in path:
            p = [np.array([q.x(), q.y()]) for q in raw]
            if verb == skia.Path.kMove_Verb:
                flush(False)
            elif verb == skia.Path.kLine_Verb:
                a, b = p
                current.append([a, a + (b - a) / 3, b - (b - a) / 3, b])
            elif verb == skia.Path.kQuad_Verb:
                a, c, b = p
                current.append([a, a + (c - a) * 2 / 3, b + (c - b) * 2 / 3, b])
            elif verb == skia.Path.kCubic_Verb:
                current.append(p)
            elif verb == skia.Path.kClose_Verb:
                flush(True)
            elif verb == skia.Path.kConic_Verb:
                raise ValueError("conic curves are not supported")
        flush(False)
        return cls(curves, closed)

    # Queries

    def __bool__(self) -> bool:
        return any(len(c) for c in self.curves)

    def bounds(self) -> tuple[float, float, float, float] | None:
        """``(left, bottom, right, top)`` of the outline, or ``None`` when it is empty."""
        if not self:
            return None
        points = np.vstack([sample_curves(c, 12)[0] for c in self.curves if len(c)])
        return (*points.min(axis=0), *points.max(axis=0))

    def to_skia(self) -> skia.Path:
        builder = skia.PathBuilder()
        for curves, closed in zip(self.curves, self.closed, strict=True):
            if not len(curves):
                continue
            values = curves.tolist()
            builder.moveTo(*values[0][0])
            for _, b, c, d in values:
                builder.cubicTo(*b, *c, *d)
            if closed:
                builder.close()
        return builder.detach()

    def ribbon(self, width: float, taper, end: float = 1) -> skia.Path:
        """The outline drawn as an ink line whose width swells and thins like a pen stroke.

        ``taper`` is a name from ``TAPERS``, or a function from the position along the line to a
        width, both from 0 to 1.
        """
        profile = TAPERS[taper] if isinstance(taper, str) else taper
        builder = skia.PathBuilder()
        for curves in self.curves:
            # Long curves take more points, so that no facets show.
            longest = np.linalg.norm(np.diff(curves, axis=1), axis=2).sum(1).max()
            points, tangents = sample_curves(curves, int(np.clip(longest / 0.03, 10, 80)))
            along = np.append(0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
            along /= max(along[-1], 1e-9)
            half = width / 2 * profile(along)[:, None]
            keep = along <= end + 1e-9
            if keep.sum() < 2:
                continue
            normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)
            points, tangents, normals, half = (v[keep] for v in (points, tangents, normals, half))
            outline = np.vstack(
                [
                    points + normals * half,
                    points[-1] + half[-1] * _cap(normals[-1], tangents[-1]),
                    (points - normals * half)[::-1],
                    points[0] + half[0] * _cap(-normals[0], -tangents[0]),
                ]
            ).tolist()
            builder.moveTo(*outline[0])
            for point in outline[1:]:
                builder.lineTo(*point)
            builder.close()
        return builder.detach()

    # Morphing

    def blend(self, other: Path, t: float) -> Path:
        """Interpolate towards ``other``. Both must come from :func:`align`."""
        return Path(
            [a + (b - a) * t for a, b in zip(self.curves, other.curves, strict=True)],
            [a and b for a, b in zip(self.closed, other.closed, strict=True)],
        )


def _cap(side: np.ndarray, forward: np.ndarray) -> np.ndarray:
    """Half a unit circle from ``side`` round the end of a line to the other side."""
    angle = np.linspace(0, np.pi, 8)[:, None]
    return np.cos(angle) * side + np.sin(angle) * forward


TAPERS = {
    "both": lambda s: np.clip(np.sin(np.pi * s), 0, 1) ** 0.7,
    "start": lambda s: s**0.7,
    "end": lambda s: np.clip(1 - s, 0, 1) ** 0.7,
    "tips": lambda s: np.clip(np.minimum(s, 1 - s) * 9, 0.12, 1) ** 0.6,
    "lock": lambda s: np.interp(s, [0, 0.45, 0.8, 1], [0, 0.6, 1, 0.4]),
    "pen": lambda s: 0.5 + 0.5 * np.clip(np.minimum(s, 1 - s) * 5, 0, 1) ** 0.7,
}


def pressure_profile(amount: float):
    """A line that swells three times along its length and is never thinner than ``1 - amount``."""
    return lambda s: 1 - amount * (0.5 + 0.5 * np.cos(6 * np.pi * s + 0.6))


def sample_curves(curves: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Points and unit tangents at ``count`` steps along each of the joined curves."""
    t = np.linspace(0, 1, count + 1)[None, :, None]
    a, b, c, d = (curves[:, i, None, :] for i in range(4))
    u = 1 - t
    points = u**3 * a + 3 * u**2 * t * b + 3 * u * t**2 * c + t**3 * d
    tangents = u**2 * (b - a) + 2 * u * t * (c - b) + t**2 * (d - c)
    tangents = np.where(np.abs(tangents).sum(-1, keepdims=True) < 1e-9, d - a, tangents)
    # Neighbouring curves share a point, so keep it only once.
    points = np.vstack([points[:, :-1].reshape(-1, 2), points[-1, -1:]])
    tangents = np.vstack([tangents[:, :-1].reshape(-1, 2), tangents[-1, -1:]])
    return points, tangents / np.maximum(np.linalg.norm(tangents, axis=1), 1e-9)[:, None]


def subdivide(curves: np.ndarray, count: int) -> np.ndarray:
    """Split joined curves into exactly ``count`` curves without changing their shape."""
    pieces = np.full(len(curves), count // len(curves))
    pieces[: count % len(curves)] += 1
    out = []
    for curve, n in zip(curves, pieces, strict=True):
        rest = curve
        for k in range(n, 1, -1):
            first, rest = _split(rest, 1 / k)
            out.append(first)
        out.append(rest)
    return np.array(out)


def _split(curve: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
    a, b, c, d = curve
    ab, bc, cd = a + (b - a) * t, b + (c - b) * t, c + (d - c) * t
    abc, bcd = ab + (bc - ab) * t, bc + (cd - bc) * t
    mid = abc + (bcd - abc) * t
    return np.array([a, ab, abc, mid]), np.array([mid, bcd, cd, d])


def align(a: Path, b: Path) -> tuple[Path, Path]:
    """Copies of both paths with matching subpaths and curves, ready to blend."""
    a, b = _pad(a, b), _pad(b, a)
    left, right = [], []
    for ca, cb in zip(a.curves, b.curves, strict=True):
        n = max(len(ca), len(cb))
        left.append(subdivide(ca, n))
        right.append(subdivide(cb, n))
    return Path(left, a.closed), Path(right, b.closed)


def _pad(path: Path, other: Path) -> Path:
    """Add subpaths collapsed to a point, so ``path`` has as many subpaths as ``other``."""
    curves = [c for c in path.curves if len(c)]
    closed = [f for c, f in zip(path.curves, path.closed, strict=True) if len(c)]
    wanted = [(c, f) for c, f in zip(other.curves, other.closed, strict=True) if len(c)]
    for curve, flag in wanted[len(curves) :]:
        center = curves[-1][0, 0] if curves else curve[:, 0].mean(axis=0)
        curves.append(np.tile(center, (1, 4, 1)))
        closed.append(flag)
    return Path(curves, closed)
