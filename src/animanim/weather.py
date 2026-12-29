"""Worn surfaces for painted backgrounds: old plaster, peeling paint and rust.

Each is a picture made from smooth noise, so no two are alike and the same seed gives the same one.
"""

from __future__ import annotations

import numpy as np

from .cel import Image
from .color import color


def noise(rng, shape, cells) -> np.ndarray:
    """Smooth noise from 0 to 1. ``cells`` is how many blobs fit down and across."""
    (h, w), (rows, columns) = shape, (max(int(c), 1) for c in cells)
    grid = rng.random((rows + 2, columns + 2))

    def ease(count, size):
        at = np.linspace(0, count, size, endpoint=False)
        i = at.astype(int)
        t = at - i
        return i, t * t * (3 - 2 * t)

    (i, u), (j, v) = ease(rows, h), ease(columns, w)
    top = grid[i][:, j] * (1 - v) + grid[i][:, j + 1] * v
    low = grid[i + 1][:, j] * (1 - v) + grid[i + 1][:, j + 1] * v
    return top * (1 - u[:, None]) + low * u[:, None]


def rough(rng, shape, cells, layers: int = 4) -> np.ndarray:
    """Noise with ever finer detail, from about 0 to 1."""
    total, weight = np.zeros(shape), 0.0
    for k in range(layers):
        total += noise(rng, shape, (cells[0] * 2**k, cells[1] * 2**k)) / 1.7**k
        weight += 1 / 1.7**k
    return total / weight


def worn(width: float, height: float, paint, under, bare: float = 0.2, streaks: float = 0.3,
         seed: int = 0, detail: int = 150, light=None) -> Image:  # fmt: skip
    """A painted surface, measured in metres, whose paint has come off in patches.

    ``bare`` is the share where ``under`` shows, and ``streaks`` how dirty the rain has left it.
    ``light`` is a function from places across and up, both from 0 to 1, to a brightness.
    """
    rng = np.random.default_rng(seed)
    shape = max(int(height * detail), 8), max(int(width * detail), 8)
    base, below = color(paint)[:3], color(under)[:3]
    cells = max(height * 1.6, 1), max(width * 1.6, 1)
    tone = 0.6 + 0.8 * rough(rng, shape, cells)
    fine = 0.94 + 0.12 * noise(rng, shape, (shape[0] / 3, shape[1] / 3))
    picture = base * (tone * fine)[..., None]
    drips = rough(rng, shape, (max(height * 0.5, 1), max(width * 9, 2)), 3)
    drips = np.clip((drips - 0.5) * 3.2, 0, 1) * noise(rng, shape, cells)
    picture *= (1 - streaks * drips)[..., None]
    if bare > 0:
        peeled = rough(rng, shape, (max(height * 4, 1), max(width * 4, 1)), 6)
        limit = np.quantile(peeled, 1 - bare)
        soft = 0.012
        off = np.clip((peeled - limit) / soft, 0, 1)
        rim = np.clip((peeled - limit + 0.03) / soft, 0, 1) - off
        patch = below * (0.7 + 0.6 * rough(rng, shape, (cells[0] * 4, cells[1] * 4)))[..., None]
        picture = picture * (1 - off)[..., None] + patch * off[..., None]
        picture *= (1 - 0.35 * rim)[..., None]
    if light is not None:
        x = np.linspace(0, 1, shape[1])[None, :]
        y = np.linspace(1, 0, shape[0])[:, None]
        picture *= np.broadcast_to(light(x, y), shape)[..., None]
    rgba = np.dstack([np.clip(picture, 0, 1), np.ones(shape)])
    return Image((rgba * 255).astype(np.uint8), height).place(width / 2, height / 2)
