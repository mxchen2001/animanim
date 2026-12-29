"""Arms and hands: jointed in three dimensions, and drawn as pen strokes.

A limb is a line through its joints with a thickness at each. A :class:`Hand` is a palm with five
jointed fingers. It can be turned any way, each finger can be bent, and it takes on named poses.
"""

from __future__ import annotations

import numpy as np

from .cel import Shape
from .color import color, mix_color
from .geometry import Corner, Path
from .pen import CONTOUR, SWEEP, pen
from .rig import Rig

C = Corner


def limb(spine, thick, round_: bool = True, start: bool = False) -> list:
    """The outline of a limb on the screen, from points along its middle and half its thickness
    at each. It ends in a curve, or in a straight cut. ``start`` rounds the beginning too."""
    spine, thick = np.asarray(spine, dtype=float)[:, :2], np.asarray(thick, dtype=float)
    way = np.gradient(spine, axis=0)
    way /= np.maximum(np.linalg.norm(way, axis=1), 1e-6)[:, None]
    normal = np.stack([-way[:, 1], way[:, 0]], axis=1)
    left, right = spine + normal * thick[:, None], spine - normal * thick[:, None]

    def cap(at, along, across, r):
        turns = np.radians([60, 30, 0, -30, -60])
        return [tuple(at + r * (np.sin(np.pi / 2 - a) * along + np.sin(a) * across)) for a in turns]

    points = [tuple(p) for p in left]
    if round_:
        points += cap(spine[-1], way[-1], normal[-1], thick[-1])
    else:
        points[-1] = C(*points[-1])
    back = [tuple(p) for p in right[::-1]]
    if not round_:
        back[0] = C(*back[0])
    points += back
    if start:
        points += cap(spine[0], -way[0], -normal[0], thick[0])
    else:
        points[0], points[-1] = C(*points[0]), C(*points[-1])
    return points


# Each finger, from the index to the little one: where its knuckle is, how long its three bones
# are, how thick it is, and how far it leans outwards when the hand is spread.
_FINGERS = [
    ((-0.165, 0.5, 0.0), (0.235, 0.14, 0.11), 0.056, -0.16),
    ((-0.055, 0.53, 0.02), (0.26, 0.16, 0.115), 0.058, -0.03),
    ((0.058, 0.51, 0.015), (0.24, 0.15, 0.115), 0.055, 0.09),
    ((0.158, 0.455, -0.01), (0.19, 0.11, 0.1), 0.048, 0.24),
]  # fmt: skip

#: Named poses: how far each finger is bent at its three joints, in degrees, how the fingers are
#: spread, and how far the thumb is folded over the palm, from 0 to 1.
HANDS: dict[str, dict] = {
    "open": {"bends": ((4, 6, 4), (2, 5, 4), (4, 7, 4), (6, 9, 5)), "spread": 0.9, "thumb": 0.0},
    "relaxed": {"bends": ((22, 28, 14), (30, 34, 16), (38, 38, 18), (44, 40, 20)), "spread": 0.3,
                "thumb": 0.35},
    "grip": {"bends": ((48, 40, 22), (52, 44, 24), (56, 46, 24), (60, 46, 24)), "spread": 0.35,
             "thumb": 0.55},
    "fist": {"bends": ((78, 96, 50), (82, 98, 50), (86, 98, 50), (90, 98, 50)), "spread": 0.0,
             "thumb": 1.0},
    "point": {"bends": ((4, 6, 3), (80, 96, 50), (84, 98, 50), (88, 98, 50)), "spread": 0.0,
              "thumb": 1.0},
}  # fmt: skip


def _turn(axis: int, degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    a, b = [i for i in range(3) if i != axis]
    m = np.eye(3)
    m[a, a] = m[b, b] = c
    m[a, b], m[b, a] = -s, s
    return m


class Hand(Rig):
    """A hand with a forearm, seen from its back unless it is turned.

    Its origin is the wrist and it is about one unit long. ``side`` is 1 for a hand whose thumb is
    on the left when the back is seen with the fingers up. Animate it with ``set`` and ``hold``.
    """

    params = {
        "curl": 0,  # bends all the fingers further, from -1 to 1
        "turn": 0,  # turns the hand around the forearm, in degrees: 180 shows the palm
        "bow": 0,  # tips the fingers towards the viewer, in degrees
        "thumb": 0.35,
        "spread": 0.3,
        **{f"bend_{i}_{k}": 20 for i in range(4) for k in range(3)},
    }

    def __init__(self, pose: str = "relaxed", side: int = 1, skin="#ffe6d8", line="#3a2436",
                 forearm: float = 1.6, **kwargs):  # fmt: skip
        super().__init__(**kwargs)
        self.side, self.skin, self.line, self.forearm = side, color(skin), color(line), forearm
        self.hold(pose)

    def hold(self, name: str, **changes: float) -> Hand:
        """Take on a pose from ``HANDS``, with any parameters overridden."""
        if name not in HANDS:
            raise ValueError(f"unknown hand {name!r}. Known: {', '.join(HANDS)}")
        pose = HANDS[name]
        bends = {f"bend_{i}_{k}": b for i, row in enumerate(pose["bends"])
                 for k, b in enumerate(row)}  # fmt: skip
        return self.set(**{**bends, "spread": pose["spread"], "thumb": pose["thumb"], **changes})

    def _joints(self, i: int) -> np.ndarray:
        root, bones, _, lean = _FINGERS[i]
        at, points, bend = np.array(root, dtype=float), [np.array(root, dtype=float)], 0.0
        side = np.radians(lean * 57 * self.spread)
        for k, bone in enumerate(bones):
            bend += np.radians(getattr(self, f"bend_{i}_{k}") + 40 * self.curl)
            ahead = np.cos(bend) * bone
            at = at + (np.sin(side) * ahead, np.cos(side) * ahead, -np.sin(bend) * bone)
            points.append(at)
        return np.array(points)

    def _thumb_joints(self) -> np.ndarray:
        out = np.array([(-0.12, 0.08, -0.02), (-0.25, 0.24, -0.06), (-0.36, 0.4, -0.08),
                        (-0.4, 0.53, -0.08)])  # fmt: skip
        over = np.array([(-0.12, 0.08, -0.04), (-0.22, 0.25, -0.13), (-0.16, 0.4, -0.24),
                         (-0.02, 0.42, -0.27)])  # fmt: skip
        return out + (over - out) * self.thumb

    def pose(self, style):
        self.detach(*self.children)
        self.skin_shade = mix_color(self.skin, "#e58f94", 0.42)
        if style.shading.skin:
            self.skin_shade = self.skin * color(style.shading.skin)
        view = np.diag([self.side, 1, 1]) @ _turn(0, -self.bow) @ _turn(1, self.turn)

        def seen(points):
            return np.asarray(points, dtype=float) @ view.T

        parts = []  # How near each part is, its outline, and what is drawn on it.
        fingers = [(seen(self._joints(i)), _FINGERS[i][2]) for i in range(4)]
        fingers.append((seen(self._thumb_joints()), 0.062))
        palm = [(-0.15, 0.02), (-0.2, 0.2), (-0.222, 0.42), (-0.19, 0.54), (-0.06, 0.585),
                (0.06, 0.565), (0.17, 0.5), (0.212, 0.4), (0.2, 0.2), (0.15, 0.02)]  # fmt: skip
        flat = seen([(x, y, 0) for x, y in palm])
        thick = 0.07 * abs(view[2, 0]) + 0.015
        middle = flat[:, :2].mean(axis=0)
        flat[:, 0] += np.sign(flat[:, 0] - middle[0]) * thick
        parts.append(
            (float(flat[:, 2].mean()), Path.smooth(flat[:, :2].tolist(), closed=True), None)
        )
        arm = seen([(0, 0.12, 0), (0, 0.0, 0), (0, -0.2, 0), (0, -self.forearm, 0)])
        wide = [0.13, 0.135, 0.15, 0.15 + 0.07 * min(self.forearm, 1.6)]
        whole = [Path.smooth(limb(arm, wide, False), closed=True), parts[0][1]]
        for joints, r in fingers:
            t = np.linspace(0, 1, 4)
            radii = r * np.interp(t, [0, 0.6, 1], [1.14, 1.02, 0.74])
            runs, start = [], 0
            way = np.diff(joints[:, :2], axis=0)
            for k in range(1, 3):  # A finger that folds back over itself is drawn in two parts.
                a, b = way[k - 1], way[k]
                if a @ b < 0.25 * np.linalg.norm(a) * np.linalg.norm(b):
                    runs.append((start, k + 1))
                    start = k
            runs.append((start, 4))
            for a, b in runs:
                spine, rr = joints[a:b], radii[a:b]
                points = limb(*_finer(spine, rr), True, True)
                whole_, edge = Path.smooth(points, closed=True), None
                long = np.linalg.norm(np.diff(spine[:, :2], axis=0), axis=1).sum()
                if (
                    a == 0 and long > 1.6 * r
                ):  # It grows out of the palm, so its line stays open there.
                    edge = Path.smooth([points[-6], *points[1:-6]][1:])
                parts.append((float(spine[:, 2].mean()) + 0.02, whole_, edge))
        self._ink_parts(whole, parts)
        # The knuckles and the tendons, on the back of the hand.
        if view[2, 2] > 0.3:
            for i in range(4):
                (x, y, z), *_ = _FINGERS[i]
                bump = seen([(x - 0.035, y + 0.0, z), (x, y + 0.022, z), (x + 0.03, y - 0.004, z)])
                self.attach(pen(bump[:, :2].tolist(), 0.011, SWEEP, self.line))

    def _ink_parts(self, whole, parts):
        """Lines first and fills over them, from back to front, so that parts run together where
        they join, and one that lies over another keeps its edge."""
        level = parts[0][0]
        behind = sorted((p for p in parts[1:] if p[0] < level - 0.03), key=lambda p: p[0])
        level_with = [p for p in parts[1:] if level - 0.03 <= p[0] < level + 0.07]
        before = sorted((p for p in parts[1:] if p[0] >= level + 0.07), key=lambda p: p[0])
        line = {"stroke": self.line, "stroke_width": 0.034}

        def piece(path, edge):
            if edge is None:
                self.attach(Shape(path, **line), Shape(path, fill=self.skin))
            else:
                self.attach(Shape(path, fill=self.skin), pen(edge, 0.019, CONTOUR, self.line))

        for _, path, _ in behind:
            piece(path, None)
        joined = [*whole, *(p[1] for p in level_with)]
        self.attach(
            *(Shape(p, **line) for p in joined), *(Shape(p, fill=self.skin) for p in joined)
        )
        for _, path, edge in level_with:
            self.attach(pen(edge or path, 0.014, CONTOUR, self.line))
        self.attach(Shape(joined[1], fill=self.skin))
        for _, path, edge in before:
            piece(path, edge)


def _finer(spine, radii, count: int = 9):
    """Round off the joints of a limb."""
    t = np.linspace(0, 1, len(spine))
    s = np.linspace(0, 1, count)
    points = np.stack([np.interp(s, t, spine[:, i]) for i in range(2)], axis=1)
    if len(spine) > 2:
        for _ in range(2):
            points[1:-1] = (points[:-2] + 2 * points[1:-1] + points[2:]) / 4
    return points, np.interp(s, t, radii)
