"""Sculpted meshes, and how they become drawings.

A mesh is turned, and drawn into small pictures that hold numbers instead of colours: which
surface each pixel shows, how near it is and how it faces the light. The edges between areas of
those pictures are then traced into curves, so a sculpted head is made of the same shapes and ink
lines as everything else, and every art style can draw it.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path as FilePath

import numpy as np

from .geometry import Path
from .heads import HEADS, HeadShape
from .parts import pick

#: One unit of the numbers in the mesh files, which ``tools/pack_heads.py`` writes.
STEP = 1 / 6000
FOLDER = FilePath(__file__).parent / "meshes"
#: The surfaces of a face, in the order of the files.
SKIN, EAR, WHITE, IRIS, LASH, MOUTH, TONGUE, TEETH = range(8)


class Mesh:
    """Points in space joined by triangles. ``labels`` says what each triangle belongs to."""

    def __init__(self, points, normals, faces, labels, refine: int = 0):
        self.points, self.normals = points, unit(normals)
        self.faces, self.labels = faces.astype(np.int64), labels
        #: For each round of refining, the pairs of points that a new one goes between.
        self.halves: list[tuple] = []
        for _ in range(refine):
            self._refine()

    def _refine(self):
        """Cut each triangle in four."""
        f = self.faces
        edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        pairs, place = np.unique(edges, axis=0, return_inverse=True)
        ab, bc, ca = place.reshape(3, -1) + len(self.normals)
        a, b, c = f.T
        cut = ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))
        self.faces = np.concatenate([np.stack(t, axis=1) for t in cut])
        self.labels = np.tile(self.labels, 4)
        one, other = pairs.T
        self.normals = np.concatenate([self.normals, unit(self.normals[one] + self.normals[other])])
        self.halves.append((one, other))

    def rounded(self, points: np.ndarray) -> np.ndarray:
        """Add the points between, on a curve that bulges the way the surface does."""
        for one, other in self.halves:
            a, b, n, m = points[one], points[other], self.normals[one], self.normals[other]
            middle = (a + b) / 2
            on_a = middle - ((middle - a) * n).sum(1, keepdims=True) * n
            on_b = middle - ((middle - b) * m).sum(1, keepdims=True) * m
            points = np.concatenate([points, 0.25 * middle + 0.375 * (on_a + on_b)])
        return points


def _facing(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """The normal at each point, from the triangles around it. Points in one place share theirs."""
    a, b, c = (points[faces[:, i]] for i in range(3))
    flat = np.cross(b - a, c - a)
    _, place = np.unique(np.round(points / STEP / 3), axis=0, return_inverse=True)
    place = place.reshape(-1)
    total = np.stack(
        [
            np.bincount(place[faces].reshape(-1), np.repeat(flat[:, i], 3), place.max() + 1)
            for i in range(3)
        ],
        axis=1,
    )
    return unit(total)[place]


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class HeadMesh(Mesh):
    """A face without hair. ``morphs`` holds what each expression adds to some of the points."""

    def __init__(self, shape: HeadShape):
        data = np.load(FOLDER / f"head_{shape.base}.npz")
        self.base = shape.base
        #: Places on the face, as ranges of extra points that move with it.
        self.marks = json.loads(bytes(data["marks"]))
        #: The points of the ears.
        self.ears = np.unique(data["faces"][data["kinds"] == EAR]).astype(int)
        points, normals = self._sculpted(shape, data["points"] * STEP, data)
        super().__init__(points, normals, data["faces"], data["kinds"], refine=2)
        self.all_ears = np.unique(self.faces[self.labels == EAR])
        self.uv = data["uv"] / 65535.0
        for one, other in self.halves:
            self.uv = np.concatenate([self.uv, (self.uv[one] + self.uv[other]) / 2])
        self.morphs = {
            key[3:]: (data[key].astype(int), data[f"by {key[3:]}"] * STEP)
            for key in data.files
            if key.startswith("at ")
        }
        #: How solid the lashes are, for the two sheets that they are painted on.
        self.lashes = [data["lash 0"], data["lash 1"]]
        self._sheets(data)

    def _sculpted(self, shape: HeadShape, points: np.ndarray, data) -> tuple:
        """The points and normals of the base head, after it is pushed into another shape."""
        normals = data["normals"] / 127.0
        if shape == HeadShape(shape.base):
            return points, normals
        tip, lips = (points[slice(*self.marks[name])].mean(0) for name in ("nose", "mouth"))
        moved = shape.sculpt(points, tip, lips)
        for side in (0, 1):  # The irises are drawn at a place of their own.
            mark = self.marks[f"iris {side}"]
            mark[:3] = shape.sculpt(np.array([mark[:3]]), tip, lips)[0].tolist()
        faces = data["faces"].astype(int)
        turned = _facing(moved, faces) - _facing(points, faces)
        return moved, unit(normals + turned)

    def _sheets(self, data):
        """Which of the two sheets of lashes each triangle belongs to."""
        first, last = self.marks["lash"][1]
        coarse = data["faces"][:, 0].astype(int)
        second = (coarse >= first) & (coarse < last)
        self.sheet = np.tile(second.astype(int), 4 ** len(self.halves))


class HairMesh(Mesh):
    """Hair made of strands. ``labels`` holds the strand of each triangle."""

    def __init__(self, name: str):
        self.name = name
        data = np.load(FOLDER / f"hair_{name}.npz")
        faces = data["faces"].astype(np.int64)
        self.strands = data["strands"].astype(int)
        points = data["points"] * STEP
        super().__init__(points, data["normals"] / 127.0, faces, self.strands[faces[:, 0]])
        count = self.strands.max() + 1
        size = np.bincount(self.strands, minlength=count)
        self.middles = np.stack(
            [np.bincount(self.strands, points[:, i], count) / size for i in range(3)], axis=1
        )
        self.lowest = np.full(count, np.inf)
        self.highest = np.full(count, -np.inf)
        np.minimum.at(self.lowest, self.strands, points[:, 1])
        np.maximum.at(self.highest, self.strands, points[:, 1])
        low = points[:, 1] < (0.8 * self.lowest + 0.2 * self.highest)[self.strands]
        #: Small locks that stand up on top of the head.
        self.tufts = self.lowest > 1.3
        own = self.strands[low]
        size = np.maximum(np.bincount(own, minlength=count), 1)
        #: The middle of the lower end of each strand.
        self.hangs = np.stack(
            [np.bincount(own, points[low, i], count) / size for i in range(3)], axis=1
        )


@lru_cache(maxsize=32)
def head_mesh(head: str | HeadShape) -> HeadMesh:
    return HeadMesh(pick("head", head, HEADS))


@lru_cache(maxsize=16)
def hair_mesh(name: str) -> HairMesh:
    return HairMesh(name)


class Sheet:
    """A grid of pixels over a part of the plane, which meshes are drawn on."""

    def __init__(self, left: float, bottom: float, right: float, top: float, detail: float):
        self.left, self.top, self.detail = left, top, detail
        self.shape = int((top - bottom) * detail) + 2, int((right - left) * detail) + 2
        size = self.shape[0] * self.shape[1]
        self.depth = np.full(size, -np.inf)
        #: The triangle that each pixel shows, and the weights of its corners.
        self.hit = np.full(size, -1)
        self.weights = np.zeros((size, 3))

    def draw(self, points, faces, both_sides: bool = False, cut=None):
        """Draw triangles where they are nearer than what is there, and return where they won.

        ``points`` are on the screen, with ``z`` towards the viewer. ``cut`` takes triangles and
        weights, and says which pixels to keep.
        """
        high, wide = self.shape
        x = (points[:, 0] - self.left) * self.detail - 0.5
        y = (self.top - points[:, 1]) * self.detail - 0.5
        x, y, z = x[faces], y[faces], points[:, 2][faces]
        area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
        left = np.maximum(np.ceil(x.min(1)), 0).astype(int)
        right = np.minimum(np.floor(x.max(1)), wide - 1).astype(int)
        upper = np.maximum(np.ceil(y.min(1)), 0).astype(int)
        lower = np.minimum(np.floor(y.max(1)), high - 1).astype(int)
        shown = (left <= right) & (upper <= lower) & (np.abs(area) > 1e-9)
        if not both_sides:
            shown &= area < 0
        which = np.flatnonzero(shown)
        # Every row that each triangle crosses, and the pixels of the row that are inside.
        count = lower[which] - upper[which] + 1
        t, step = _runs(which, count)
        py = upper[t] + step
        dy, a = py - y[t, 0], area[t]
        # The weights of the corners, as a number at the first corner and a slope along the row.
        slope_b, slope_c = (y[t, 2] - y[t, 0]) / a, -(y[t, 1] - y[t, 0]) / a
        start_b, start_c = -(x[t, 2] - x[t, 0]) * dy / a, (x[t, 1] - x[t, 0]) * dy / a
        first, last = left[t] - x[t, 0], right[t] - x[t, 0]
        for start, slope in (
            (start_b, slope_b),
            (start_c, slope_c),
            (1 - start_b - start_c, -slope_b - slope_c),
        ):
            with np.errstate(divide="ignore", invalid="ignore"):
                end = -(start + 1e-6) / slope
            first = np.where(slope > 0, np.maximum(first, end), first)
            last = np.where(slope < 0, np.minimum(last, end), last)
            last = np.where((slope == 0) & (start < -1e-6), -np.inf, last)
        begin = np.ceil(first + x[t, 0] - 1e-9)
        count = np.maximum(np.floor(last + x[t, 0] + 1e-9) - begin + 1, 0).astype(int)
        row, step = _runs(np.arange(len(t)), count)
        px = begin[row].astype(int) + step
        t, dx = t[row], px - x[t[row], 0]
        b, c = start_b[row] + slope_b[row] * dx, start_c[row] + slope_c[row] * dx
        place = py[row] * wide + px
        near = z[t, 0] + b * (z[t, 1] - z[t, 0]) + c * (z[t, 2] - z[t, 0])
        won = near > self.depth[place]
        t, b, c, place, near = t[won], b[won], c[won], place[won], near[won]
        if cut is not None:
            keep = cut(t, np.stack([1 - b - c, b, c], axis=1))
            t, b, c, place, near = t[keep], b[keep], c[keep], place[keep], near[keep]
        np.maximum.at(self.depth, place, near)
        top = near == self.depth[place]
        t, b, c, place = t[top], b[top], c[top], place[top]
        self.hit[place] = t
        self.weights[place] = np.stack([1 - b - c, b, c], axis=1)
        won = np.zeros(high * wide, dtype=bool)
        won[place] = True
        return won

    def blend(self, values, faces, where) -> np.ndarray:
        """Values given at the points of a mesh, at each pixel of ``where``."""
        corners = values[faces[self.hit[where]]]
        weights = self.weights[where]
        if values.ndim == 1:
            return (corners * weights).sum(1)
        return (corners * weights[..., None]).sum(1)

    def at(self, grid, points) -> np.ndarray:
        """The values of a grid at points on the plane."""
        row = ((self.top - points[:, 1]) * self.detail).astype(int)
        column = ((points[:, 0] - self.left) * self.detail).astype(int)
        return grid[np.clip(row, 0, grid.shape[0] - 1), np.clip(column, 0, grid.shape[1] - 1)]

    def grid(self, values) -> np.ndarray:
        return values.reshape(self.shape)

    def _placed(self, nodes: np.ndarray) -> np.ndarray:
        """Corners between pixels, as rows and columns, on the plane."""
        return np.stack(
            [self.left + nodes[:, 1] / self.detail, self.top - nodes[:, 0] / self.detail], axis=1
        )

    def trace(self, mask, smooth: float = 2.0, least: int = 14, holes: bool = True) -> Path:
        """The outline of an area, as :meth:`loops` finds it."""
        return _joined(self.loops(mask, smooth, least, holes), True)

    def loops(self, mask, smooth: float = 2.0, least: int = 14, holes: int | bool = True) -> list:
        """Chains of points around an area. Areas and holes whose outline is under ``least``
        pixels long are left out. ``holes`` is a longer limit for holes, or false for none."""
        padded = np.pad(mask, 1)
        # Walk around the area with the inside on the same hand.
        steps = []
        for (dr, dc), (a, b), (c, d) in (
            ((-1, 0), (0, 0), (0, 1)),
            ((1, 0), (1, 1), (1, 0)),
            ((0, 1), (0, 1), (1, 1)),
            ((0, -1), (1, 0), (0, 0)),
        ):
            edge = (
                mask & ~padded[1 + dr : padded.shape[0] - 1 + dr, 1 + dc : padded.shape[1] - 1 + dc]
            )
            r, k = np.nonzero(edge)
            steps.append(np.stack([r + a, k + b, r + c, k + d], axis=1))
        steps = np.concatenate(steps)
        if not len(steps):
            return []
        wide = mask.shape[1] + 1
        start, end = steps[:, 0] * wide + steps[:, 1], steps[:, 2] * wide + steps[:, 3]
        after: dict[int, list[int]] = {}
        for i, s in enumerate(start.tolist()):
            after.setdefault(s, []).append(i)
        ends, seen, paths = end.tolist(), bytearray(len(steps)), []
        for first in range(len(steps)):
            if seen[first]:
                continue
            loop, i = [], first
            while not seen[i]:
                seen[i] = 1
                loop.append(i)
                following = [k for k in after[ends[i]] if not seen[k]]
                if not following:
                    break
                i = following[0]
            if len(loop) < least:
                continue
            if _around(steps[loop]) or (holes and len(loop) >= holes):
                paths.append(self._curve(steps[loop, :2].astype(float), True, smooth))
        return paths

    def lines(self, across, down, smooth: float = 2.0, least: int = 8) -> list[np.ndarray]:
        """Chains of points along marked edges between pixels.

        ``across[r, c]`` marks the edge between a pixel and the one to its right, and
        ``down[r, c]`` the edge to the one below it.
        """
        r, c = np.nonzero(across)
        k, m = np.nonzero(down)
        wide = self.shape[1] + 1
        start = np.concatenate([r * wide + c + 1, (k + 1) * wide + m])
        end = np.concatenate([(r + 1) * wide + c + 1, (k + 1) * wide + m + 1])
        beside: dict[int, list[int]] = {}
        for i, (a, b) in enumerate(zip(start.tolist(), end.tolist(), strict=True)):
            beside.setdefault(a, []).append(i)
            beside.setdefault(b, []).append(i)
        ends = list(zip(start.tolist(), end.tolist(), strict=True))
        seen, chains = bytearray(len(ends)), []
        # Begin where lines end or meet, and then take the loops that are left.
        starts = [n for n, edges in beside.items() if len(edges) != 2]
        for node in [*starts, *beside]:
            for first in beside[node]:
                if seen[first]:
                    continue
                chain, at, i = [node], node, first
                while True:
                    seen[i] = 1
                    at = ends[i][0] if ends[i][1] == at else ends[i][1]
                    chain.append(at)
                    onward = [e for e in beside[at] if not seen[e]]
                    if len(beside[at]) != 2 or not onward:
                        break
                    i = onward[0]
                if len(chain) > least:
                    nodes = np.array(chain)
                    nodes = np.stack([nodes // wide, nodes % wide], axis=1).astype(float)
                    closed = chain[0] == chain[-1]
                    chains.append(self._curve(nodes[:-1] if closed else nodes, closed, smooth))
                    if closed:
                        chains[-1] = np.concatenate([chains[-1], chains[-1][:1]])
        return chains

    def _curve(self, nodes: np.ndarray, closed: bool, smooth: float) -> np.ndarray:
        """Take the steps between pixels out of a chain of corners."""
        reach = int(smooth * 2.5) + 1
        weight = np.exp(-0.5 * (np.arange(-reach, reach + 1) / smooth) ** 2)
        weight /= weight.sum()
        if closed:
            around = np.take(nodes, np.arange(-reach, len(nodes) + reach), axis=0, mode="wrap")
        else:  # Mirrored through its ends, which then stay in place.
            n = len(nodes)
            before = 2 * nodes[0] - nodes[np.minimum(np.arange(reach, 0, -1), n - 1)]
            later = 2 * nodes[-1] - nodes[np.maximum(n - 1 - np.arange(1, reach + 1), 0)]
            around = np.concatenate([before, nodes, later])
        flat = np.stack([np.convolve(around[:, i], weight, "valid") for i in (0, 1)], axis=1)
        keep = np.arange(0, len(flat), 3)
        if not closed and keep[-1] != len(flat) - 1:
            keep = np.append(keep, len(flat) - 1)
        return self._placed(flat[keep])


def _runs(values: np.ndarray, count: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each value repeated, and the numbers from 0 that count the repeats."""
    step = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    return np.repeat(values, count), step


def _around(steps: np.ndarray) -> bool:
    """Whether steps go around the outside of an area, and not around a hole in it."""
    r, c, s, d = steps.T
    return float((r * d - s * c).sum()) < 0


def _joined(chains, closed: bool) -> Path:
    curves = [Path.smooth(c, closed).curves[0] for c in chains if len(c) > 2]
    return Path(curves, [closed] * len(curves))
