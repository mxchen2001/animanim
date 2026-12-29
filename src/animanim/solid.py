"""Rounded solids, for drawings that can be seen from any side.

A :class:`Solid` is drawn as three curves: half of its outline from the front, and its front and
back edges from the side. Points on its surface are named by a height and by an angle around the
vertical axis, where 0 faces forwards and positive angles go to the right of the screen. A
:class:`View` turns the solid and flattens it onto the screen.
"""

from __future__ import annotations

import math

import numpy as np
import skia

from .geometry import Corner, Path, sample_curves

TAU = 2 * math.pi


class View:
    """The direction a solid faces: ``yaw`` to the right of the screen, then ``pitch`` upwards."""

    def __init__(self, yaw: float = 0, pitch: float = 0):
        self.sin, self.cos = math.sin(yaw), math.cos(yaw)
        self.up, self.level = math.sin(pitch), math.cos(pitch)

    def project(self, x, y, z) -> tuple:
        """Where a point lands: across, up, and how near it is to the viewer."""
        rise = y * self.level + z * self.up
        z = z * self.level - y * self.up
        return x * self.cos + z * self.sin, rise, z * self.cos - x * self.sin

    @property
    def center(self) -> float:
        """The angle around a solid that faces the viewer."""
        return math.atan2(-self.sin, self.cos * self.level)


class Solid:
    """A rounded shape given by curves from top to bottom.

    ``side`` holds ``(x, y)`` points of the right half of the front view. ``front`` and ``back``
    hold ``(z, y)`` points of the side view, where ``z`` points out of the face. ``relief`` can
    push the surface forwards at some places, as a function of the angle and the height.
    """

    def __init__(self, side, front, back, relief=None):
        self.top, self.bottom = side[0][1], side[-1][1]
        self._side, self._front, self._back = (_heights(c) for c in (side, front, back))
        self.relief = relief

    def ring(self, y) -> tuple:
        """At a height: half the width, the depth of its widest point, and the reach from there
        to the front and to the back."""
        width, front, back = (np.interp(y, *c) for c in (self._side, self._front, self._back))
        middle = np.maximum((front + back) / 2, 0)
        return np.maximum(width, 1e-4), middle, front - middle, middle - back

    def at(self, angle, y, lift: float = 0) -> tuple:
        """The point on the surface at an angle and a height, or ``lift`` above it."""
        width, middle, front, back = self.ring(y)
        sin, cos = np.sin(angle), np.cos(angle)
        z = middle + np.where(cos > 0, front, back) * cos
        if self.relief is not None:
            z = z + self.relief(angle, y)
        return (width + lift) * sin, y, z + lift * cos

    def angle(self, x, y):
        """The angle of the surface behind a point drawn on the front view."""
        return np.arcsin(np.clip(x / self.ring(y)[0], -1, 1))

    def visible(self, y, view: View) -> tuple:
        """The first and last angle that face the viewer at a height."""
        width, _, front, back = self.ring(y)
        across, along = view.cos * view.level, view.sin
        right = np.arctan2(width * across, np.where(along > 0, front, back) * along)
        left = np.arctan2(-width * across, np.where(along < 0, front, back) * -along)
        middle = view.center
        return middle - (middle - left) % TAU, middle + (right - middle) % TAU

    def wrap(self, points, view: View, lift: float = 0, back: bool = False,
             shift: float = 0, hide: bool = True, turn: float = 0) -> list:  # fmt: skip
        """Lay points drawn on the front view, or on the back view, around the solid.

        Points on the far side slide to the edge that hides them, unless ``hide`` is false.
        ``shift`` moves the points away from the front by an angle, and ``turn`` moves them all
        to the right.
        """
        xy = np.array([tuple(p) for p in points], dtype=float)
        angle = self.angle(xy[:, 0], xy[:, 1])
        angle = math.pi - angle if back else angle + np.sign(angle) * shift + turn
        if hide:
            angle = self._turned(angle, xy[:, 1], view)[0]
        x, y, _ = view.project(*self.at(angle, xy[:, 1], lift))
        return [
            Corner(*q) if isinstance(p, Corner) else q
            for p, q in zip(points, zip(x.tolist(), y.tolist(), strict=True), strict=True)
        ]

    def band(
        self, start: float, end: float, top: float, low: float, view: View, slope=(0, 0)
    ) -> list[list]:
        """The parts of a strip between two angles and two heights that face the viewer.

        ``slope`` is how far the top and the bottom of the strip drop at the front.
        """
        left, right = (float(v) for v in self.visible((top + low) / 2, view))
        parts = []
        for turn in (-TAU, 0, TAU):
            a, b = max(start + turn, left), min(end + turn, right)
            if b - a < 0.05:
                continue
            around = np.linspace(a, b, 9)
            upper, lower = (
                [Corner(*p) if i in (0, 8) else p
                 for i, p in enumerate(zip(*(v.tolist() for v in view.project(
                     *self.at(around, y - drop * (1 + np.cos(around)) / 2))[:2]), strict=True))]
                for y, drop in zip((top, low), slope, strict=True)
            )  # fmt: skip
            parts.append([*upper, *reversed(lower)])
        return parts

    def seen(self, points, view: View, back: bool = False, turn: float = 0) -> float:
        """The share of the points, from 0 to 1, that :meth:`wrap` would not have to move."""
        xy = np.array([tuple(p) for p in points], dtype=float)
        angle = self.angle(xy[:, 0], xy[:, 1])
        return float(
            self._turned(math.pi - angle if back else angle + turn, xy[:, 1], view)[1].mean()
        )

    def _turned(self, angle, y, view: View) -> tuple:
        left, right = self.visible(y, view)
        near = view.center + (angle - view.center + math.pi) % TAU - math.pi
        held = np.clip(near, left, right)
        return held, np.abs(held - near) < 1e-6

    def outline(self, view: View, rows: int = 44, columns: int = 72, spots: bool = False):
        """The edge of the solid from this view, as points for a closed curve.

        With ``spots``, also returns where each point is on the surface, as angles and heights.
        """
        # Heights are closer together at the ends, where the edge turns.
        spread = (1 - np.cos(np.linspace(0, math.pi, rows))) / 2
        heights = self.top + (self.bottom - self.top) * spread
        around = np.linspace(0, TAU, columns, endpoint=False)
        x, y, _ = view.project(*self.at(around[None, :], heights[:, None] + 0 * around))
        x0, x1, y0, y1 = (v.ravel() for v in (x[:-1], x[1:], y[:-1], y[1:]))
        high, low = y.max(), y.min()
        levels = (high + (low - high) * spread)[1:-1, None]
        crossing = (np.minimum(y0, y1) <= levels) & (np.maximum(y0, y1) > levels)
        flat = np.where(np.abs(y1 - y0) < 1e-9, 1, y1 - y0)
        at = x0 + (x1 - x0) * (levels - y0) / flat
        far_right, far_left = np.where(crossing, at, -np.inf), np.where(crossing, at, np.inf)
        right, left = far_right.max(axis=1), far_left.min(axis=1)
        levels = levels[:, 0]
        top, bottom = (float(x.ravel()[i]) for i in (y.argmax(), y.argmin()))
        points = [
            (top, high),
            *zip(right.tolist(), levels.tolist(), strict=True),
            (bottom, low),
            *zip(left[::-1].tolist(), levels[::-1].tolist(), strict=True),
        ]
        if not spots:
            return points
        order = [y.argmax(), *far_right.argmax(axis=1), y.argmin(), *far_left.argmin(axis=1)[::-1]]
        row, column = np.divmod(np.array(order), columns)
        return points, around[column], heights[row]

    def sheet(self, view: View, edge, hem, far: bool = False, lift: float = 0) -> list[list]:
        """The parts of a sheet around the back of the solid that face the viewer.

        ``edge`` gives the angle where the sheet starts on the right at each height, and it starts
        at the mirrored angle on the left. ``hem`` holds the ``(angle, y)`` points of its lower
        edge, for angles from 0 to a full turn. With ``far``, returns the parts that face away.
        """
        heights = np.linspace(self.top - 1e-3, self.bottom, 60)
        start = np.asarray(edge(heights))
        left, right = self.visible(heights, view)
        if far:
            left, right = right, left + TAU
        turn = [h[0] for h in hem]
        drop = [h[1] for h in hem]

        def floor(angle):
            return np.interp(np.asarray(angle) % TAU, turn, drop, period=TAU)

        parts = []
        for k in (-1, 0, 1, 2):
            lo, hi = np.maximum(left, start + k * TAU), np.minimum(right, (k + 1) * TAU - start)
            open_ = hi > lo + 1e-3
            down, rise = open_ & (heights >= floor(lo)), open_ & (heights >= floor(hi))
            if down.sum() < 2 or rise.sum() < 2:
                continue
            first, last = lo[down][-1], hi[rise][-1]
            run = _thin(lo[down], heights[down])
            if open_[-1]:  # This part reaches the hem. The others close where the face opens.
                run.append((first, float(floor(first)), True))
                for turns in (-1, 0, 1, 2, 3):
                    for tip in hem:
                        angle = tip[0] + turns * TAU
                        if first + 0.03 < angle < last - 0.03:
                            run.append((angle, tip[1], isinstance(tip, Corner)))
                run.append((last, float(floor(last)), True))
            else:
                run.append(((first + last) / 2, float(heights[down][-1]) - 0.06, True))
            run += _thin(hi[rise], heights[rise])[::-1]
            angle, y, sharp = (np.array(v) for v in zip(*run, strict=True))
            x, y, _ = view.project(*self.at(angle, y, lift))
            parts.append(
                [
                    Corner(*p) if corner else p
                    for *p, corner in zip(x.tolist(), y.tolist(), sharp, strict=True)
                ]
            )
        return parts


def _thin(angle, y) -> list:
    """Every third point of an edge, which is enough to draw it smoothly."""
    return [(a, h, False) for a, h in zip(angle[::3].tolist(), y[::3].tolist(), strict=True)]


def _heights(curve) -> tuple[np.ndarray, np.ndarray]:
    """A curve that runs downwards, as rising heights and the position at each."""
    points, _ = sample_curves(Path.smooth(curve).curves[0], 8)
    order = np.argsort(points[:, 1], kind="stable")
    return points[order, 1], points[order, 0]


def join(paths) -> Path:
    """One outline around several overlapping closed paths."""
    # Skia merges shapes reliably at the size of a drawing in pixels, not in scene units.
    scale = 256
    shapes = [Path([c * scale for c in p.curves], p.closed).to_skia() for p in paths]
    # A shape whose edge crosses itself can make a whole piece vanish, so clean each one first.
    shapes = [skia.Simplify(s) or s for s in shapes]
    whole = shapes[0]
    for shape in shapes[1:]:
        whole = skia.Op(whole, shape, skia.kUnion_PathOp) or whole
    merged = Path.from_skia(whole)
    return Path([c / scale for c in merged.curves], merged.closed)
