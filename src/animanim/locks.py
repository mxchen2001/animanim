"""Fine drawing on sculpted hair: the locks that strands fall into, and the lines along them.

Everything here is found once on the mesh and then moves with it, so a line stays on the same lock
while the head turns and the hair blows.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np

from .sculpt import hair_mesh, unit

#: Where strands grow from, on the top of the head.
CROWN = np.array([0.0, 0.95, -0.15])
#: How many points there are along a line.
STEPS = 14
#: Where lines run across a strand, from one edge (-1) to the other (1).
ACROSS = (-0.95, -0.45, 0.05, 0.5, 0.95)


class Lock(NamedTuple):
    """The lines along one strand of a hair mesh."""

    strand: int
    points: np.ndarray  # The points of the mesh that belong to it.
    weights: np.ndarray  # Lines by steps by those points.
    reach: float  # How low its tip hangs.

    def lines(self, moved: np.ndarray) -> np.ndarray:
        """The lines, from root to tip, once the points of the mesh have moved."""
        return self.weights @ moved[self.points]


@lru_cache(maxsize=16)
def locks(name: str) -> list[Lock]:
    """The strands of a hair mesh that are long enough to draw lines along."""
    mesh, out = hair_mesh(name), []
    for strand in range(1, len(mesh.middles)):  # Strand 0 is the scalp.
        own = np.flatnonzero(mesh.strands == strand)
        if len(own) < 20 or mesh.tufts[strand]:
            continue
        p = mesh.points[own]
        along = np.linalg.norm(p - CROWN, axis=1)
        low, high = along.min(), along.max()
        if high - low < 0.5:
            continue
        at = np.linspace(low + 0.04, high - 0.01, STEPS)
        near = np.exp(-(((along[None] - at[:, None]) / (high - low) * STEPS) ** 2)) + 1e-12
        near /= near.sum(1, keepdims=True)
        middle, normal = near @ p, near @ mesh.normals[own]
        # Sideways is across the strand and along its surface.
        side = unit(np.cross(np.gradient(middle, axis=0), normal))
        nearest = np.abs(along[:, None] - at[None]).argmin(1)
        off = ((p - middle[nearest]) * side[nearest]).sum(1)
        half = 1.7 * np.sqrt(near @ off**2)[:, None]
        if half.max() < 0.03:
            continue
        weights = []
        for u in ACROSS:
            fall = ((off[None] - u * half) / np.maximum(half * 0.4, 0.015)) ** 2
            w = near * np.exp(-np.minimum(fall, 60))
            weights.append(w / np.maximum(w.sum(1, keepdims=True), 1e-30))
        out.append(Lock(strand, own, np.stack(weights), float(mesh.lowest[strand])))
    return out
