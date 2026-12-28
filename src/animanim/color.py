"""Colours and gradients. A colour is a float RGBA array with components from 0 to 1."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import skia

NAMED = {
    "white": "#ffffff",
    "black": "#000000",
    "ink": "#2b1d2e",
    "red": "#e5484d",
    "orange": "#f5894a",
    "yellow": "#ffd35c",
    "green": "#59b27a",
    "blue": "#4a86e0",
    "purple": "#8b63d1",
    "pink": "#f792b4",
    "gray": "#8a8794",
}


def color(value) -> np.ndarray:
    """Read a colour from a name, ``#rgb``, ``#rrggbb``, ``#rrggbbaa`` or 3 or 4 floats."""
    if isinstance(value, str):
        text = NAMED.get(value.lower(), value).lstrip("#")
        if len(text) == 3:
            text = "".join(c * 2 for c in text)
        try:
            parts = [int(text[i : i + 2], 16) / 255 for i in range(0, len(text), 2)]
        except ValueError:
            parts = []
        if len(text) not in (6, 8) or not parts:
            raise ValueError(f"unknown colour {value!r}")
    else:
        parts = [float(v) for v in value]
        if len(parts) not in (3, 4):
            raise ValueError(f"a colour needs 3 or 4 components, got {len(parts)}")
    return np.array(parts if len(parts) == 4 else [*parts, 1.0])


def mix_color(a, b, t: float) -> np.ndarray:
    a, b = color(a), color(b)
    return a + (b - a) * t


def to_skia(rgba: np.ndarray) -> int:
    r, g, b, a = (int(round(c * 255)) for c in np.clip(rgba, 0, 1))
    return skia.Color(r, g, b, a)


class Gradient:
    """A linear gradient from ``start`` to ``end``, or a radial one centred on ``start``.

    The points are in the local space of the shape that is filled. ``end`` sets the radius of a
    radial gradient.
    """

    def __init__(self, colors: Sequence, start, end, *, stops=None, radial: bool = False):
        if len(colors) < 2:
            raise ValueError("a gradient needs at least 2 colours")
        self.colors = np.array([color(c) for c in colors])
        self.stops = np.array(
            np.linspace(0, 1, len(colors)) if stops is None else stops, dtype=float
        )
        if len(self.stops) != len(self.colors):
            raise ValueError("a gradient needs one stop per colour")
        self.start = np.array(start, dtype=float)
        self.end = np.array(end, dtype=float)
        self.radial = radial

    def shader(self) -> skia.Shader:
        colors = [to_skia(c) for c in self.colors]
        stops = [float(s) for s in self.stops]
        if self.radial:
            radius = max(float(np.linalg.norm(self.end - self.start)), 1e-6)
            return skia.GradientShader.MakeRadial(skia.Point(*self.start), radius, colors, stops)
        points = [skia.Point(*self.start), skia.Point(*self.end)]
        return skia.GradientShader.MakeLinear(points, colors, stops)

    def blend(self, other: Gradient, t: float) -> Gradient:
        if len(self.colors) != len(other.colors) or self.radial != other.radial:
            raise ValueError("gradients must have the same type and number of colours to blend")
        return Gradient(
            self.colors + (other.colors - self.colors) * t,
            self.start + (other.start - self.start) * t,
            self.end + (other.end - self.end) * t,
            stops=self.stops + (other.stops - self.stops) * t,
            radial=self.radial,
        )

    def filled_with(self, rgba: np.ndarray) -> Gradient:
        """This gradient's layout with one flat colour, used to blend to and from flat fills."""
        return Gradient(
            [rgba] * len(self.colors), self.start, self.end, stops=self.stops, radial=self.radial
        )


def paint_value(value):
    """Normalise a fill or stroke: ``None``, a :class:`Gradient` or a colour."""
    return value if value is None or isinstance(value, Gradient) else color(value)
