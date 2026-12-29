"""Hair as an animator draws it: as separate locks, each with its own shape and pen strokes.

Every lock runs over a surface around the skull, from the crown to its tip. So the hair turns with
the head, and each lock keeps its place and its strokes from one drawing to the next.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from .cel import Group, Shape
from .drawing import uneven
from .geometry import Corner, Path
from .pen import FLICK, SWEEP, Nib, pen
from .solid import Solid

C = Corner


@dataclass(frozen=True)
class Lock:
    """One lock of hair. Angles are in degrees around the head: 0 is the front, 90 the side."""

    root: float  # the angle that it sets off at
    tip: float  # and the angle that it ends at
    low: float  # how far down it ends, in head units
    wide: float  # half its width
    begin: float = 0.25  # how far from the crown it starts
    flare: float = 0.0  # how far its tip stands out
    curl: float = 0.0  # how far its tip hooks to the side
    hook: float = 0.0  # how far its end swings back to the side in a curl, on the screen
    lift: float = 0.0  # how far it lies above the others
    layer: int = 0  # higher ones are drawn later


@dataclass(frozen=True)
class Cut:
    """A haircut: its locks, and how full it is."""

    locks: tuple[Lock, ...] = ()
    volume: float = 1.0
    hairline: float = 0.62  # how high the hair starts on the forehead
    tail: tuple = ()  # where hair is gathered: angle, height, then how far it hangs. 0 is a bun
    nape: float = -0.75  # how far down the hair covers the back of the head


def _both(*locks: Lock) -> list[Lock]:
    """The locks, and their mirror images with small differences, so that no hair is a mirror."""
    out = []
    for i, lock in enumerate(locks):
        a, b = uneven(i + 71) - 0.5, uneven(i + 93) - 0.5
        out += [lock, replace(lock, root=-lock.root + 5 * a, tip=-lock.tip + 6 * b,
                              low=lock.low + 0.1 * a, curl=-lock.curl,
                              hook=-lock.hook)]  # fmt: skip
    return out


def _around(count: int, start: float, low: float, wide: float, seed: int = 0, spread: float = 0.12,
            **look) -> list[Lock]:  # fmt: skip
    """Locks all the way round the back, from ``start`` on one side to the same on the other."""
    out = []
    for i in range(count):
        a, b, c = (uneven(seed + i * 1.7 + k * 31) - 0.5 for k in range(3))
        at = start + (360 - 2 * start) * (i + 0.5 + 0.35 * a) / count
        out.append(Lock(at, at + 14 * b, low + 2 * spread * c, wide * (1 + 0.5 * a),
                        curl=0.24 * b + look.get("curl", 0) * (1 if at < 180 else -1),
                        layer=look.get("layer", 0) + i % 2, flare=look.get("flare", 0) * (1 + c),
                        begin=look.get("begin", 0.3) + 0.12 * uneven(seed + i)))  # fmt: skip
    return out


# Fringes, from the side towards the middle, so that the middle is drawn last.
_SWEPT = [
    Lock(24, 66, -0.42, 0.17, 0.42, curl=0.05, layer=4), Lock(14, 44, -0.02, 0.17, 0.45, layer=5),
    Lock(-2, -62, -0.36, 0.18, 0.4, curl=-0.06, layer=4), Lock(0, -40, 0.02, 0.18, 0.42, layer=5),
    Lock(4, -20, 0.08, 0.17, 0.42, layer=6), Lock(12, 22, 0.12, 0.15, 0.45, layer=6),
    Lock(8, 2, -0.05, 0.12, 0.45, curl=0.05, lift=0.04, layer=7),
]  # fmt: skip
_CURTAIN = [
    Lock(6, 62, -0.7, 0.17, 0.36, curl=0.06, layer=4), Lock(6, 46, -0.3, 0.16, 0.36, layer=5),
    Lock(-4, -62, -0.75, 0.17, 0.36, curl=-0.06, layer=4),
    Lock(-4, -45, -0.25, 0.17, 0.36, layer=5),
    Lock(3, 27, 0.02, 0.13, 0.36, layer=6), Lock(-3, -22, 0.0, 0.12, 0.36, layer=6),
    Lock(0, -9, -0.62, 0.105, 0.36, curl=0.1, lift=0.07, layer=7),
    Lock(2, 5, -0.22, 0.05, 0.4, curl=0.08, lift=0.08, layer=8),
]  # fmt: skip
_STRAIGHT = [
    *_both(Lock(50, 60, -0.3, 0.16, 0.4, layer=4), Lock(38, 42, 0.02, 0.15, 0.4, layer=5),
           Lock(24, 26, 0.06, 0.14, 0.4, layer=6), Lock(10, 10, 0.03, 0.13, 0.4, layer=7)),
    Lock(0, -2, 0.1, 0.1, 0.4, layer=8),
]  # fmt: skip
_SHAGGY = [
    Lock(46, 66, -0.38, 0.15, 0.4, flare=0.04, layer=4),
    Lock(34, 50, -0.12, 0.15, 0.36, curl=0.04, layer=5),
    Lock(-44, -64, -0.4, 0.15, 0.4, flare=0.04, layer=4),
    Lock(-30, -46, -0.1, 0.15, 0.36, curl=-0.05, layer=5),
    Lock(20, 34, 0.0, 0.13, 0.34, layer=6), Lock(-14, -29, 0.02, 0.14, 0.34, layer=6),
    Lock(10, 17, -0.12, 0.13, 0.3, curl=-0.05, layer=7), Lock(-4, -13, -0.1, 0.12, 0.3, layer=7),
    Lock(3, 3, 0.0, 0.11, 0.3, curl=0.06, lift=0.04, layer=8),
]  # fmt: skip
#: One long lock falls across the face, between the eyes, and the others hang beside it.
_VEIL = [
    Lock(24, 64, -0.95, 0.19, 0.34, hook=-0.12, layer=4),
    Lock(20, 50, -0.34, 0.17, 0.36, curl=0.08, layer=5),
    Lock(-14, -58, -1.0, 0.18, 0.34, hook=0.14, layer=4),
    Lock(-12, -44, -0.3, 0.16, 0.36, curl=-0.08, layer=5),
    Lock(12, 30, 0.1, 0.14, 0.34, layer=6), Lock(-8, -30, 0.12, 0.13, 0.34, layer=6),
    Lock(-4, 22, -1.3, 0.05, 0.36, hook=0.6, lift=0.11, layer=7),
    Lock(-8, 20, -1.5, 0.16, 0.32, hook=0.46, lift=0.1, layer=8),
]  # fmt: skip
_BARE = [*_both(Lock(30, 70, -0.1, 0.15, 0.4, layer=4), Lock(20, 58, 0.3, 0.15, 0.45, layer=5))]
_SIDES = _both(Lock(70, 82, -1.15, 0.14, 0.4, curl=0.05, layer=3))
_CURLS = _both(Lock(66, 78, -1.3, 0.17, 0.36, hook=-0.2, layer=3),
               Lock(84, 90, -1.12, 0.15, 0.4, hook=0.2, layer=2),
               Lock(74, 70, -1.42, 0.06, 0.4, hook=-0.3, layer=4))  # fmt: skip
_SHORT_SIDES = _both(
    Lock(70, 78, -0.5, 0.14, 0.4, layer=3), Lock(86, 90, -0.38, 0.15, 0.4, layer=2)
)
_TOP = [
    *_both(Lock(60, 74, 0.35, 0.18, 0.24, flare=0.16, layer=4),
           Lock(105, 112, 0.4, 0.19, 0.24, flare=0.18, layer=3),
           Lock(150, 152, 0.45, 0.19, 0.24, flare=0.16, layer=3),
           Lock(35, 44, 0.75, 0.13, 0.2, flare=0.16, layer=3)),
]  # fmt: skip
_TUFTS = [
    Lock(30, 24, 1.16, 0.11, 0.16, flare=0.26, layer=3),
    Lock(-50, -58, 1.14, 0.12, 0.16, flare=0.3, layer=3),
    Lock(100, 96, 1.16, 0.12, 0.16, flare=0.28, layer=3),
    Lock(170, 164, 1.12, 0.12, 0.16, flare=0.3, layer=3),
    Lock(-120, -126, 1.12, 0.12, 0.16, flare=0.32, layer=3),
]  # fmt: skip

FRINGES = {
    "swept": _SWEPT, "parted": _CURTAIN, "straight": _STRAIGHT, "shaggy": _SHAGGY,
    "wispy": [replace(k, wide=k.wide * 0.75) for k in _SHAGGY], "none": _BARE, "veil": _VEIL,
}  # fmt: skip

_LONG = [*_around(17, 88, -3.1, 0.2, 3, 0.25), *_around(11, 95, -2.7, 0.18, 9, 0.3, layer=1)]
_BOB = [*_around(17, 84, -1.12, 0.2, 5, 0.1, curl=-0.08), *_around(11, 90, -0.95, 0.17, 2, layer=1)]
_CROP = [*_around(15, 92, -0.78, 0.18, 4, 0.12, flare=0.1), *_TOP]
_SPIKES = [
    *_around(15, 82, -0.85, 0.18, 6, 0.2, flare=0.3),
    *_around(12, 70, -0.2, 0.18, 8, 0.25, flare=0.34, layer=2, begin=0.22), *_TOP, *_TUFTS,
]  # fmt: skip

CUTS: dict[str, tuple[Cut, str]] = {
    "long": (Cut((*_LONG, *_SIDES)), "shaggy"),
    "loose": (Cut((*_around(19, 86, -1.75, 0.19, 3, 0.22), *_SIDES)), "swept"),
    "bob": (Cut((*_BOB, *_SIDES)), "straight"),
    "short": (Cut((*_CROP, *_SHORT_SIDES)), "swept"),
    "messy": (Cut((*_SPIKES, *_SHORT_SIDES), 1.02), "shaggy"),
    "fluffy": (Cut((*_SPIKES, *_SIDES), 1.07), "shaggy"),
    "cat": (Cut((*_BOB, *_SIDES)), "straight"),
    "tied": (Cut(tuple(_SIDES), 0.97, tail=((180, -0.35, 0.0),)), "parted"),
    "knot": (Cut(tuple(_CURLS), 1.0, tail=((172, -0.62, 0.0),)), "veil"),
    "ponytail": (Cut(tuple(_SIDES), 0.98, tail=((180, 0.55, 2.6),)), "shaggy"),
    "buns": (Cut(tuple(_SIDES), 0.98, tail=((128, 0.85, 0.0), (232, 0.85, 0.0))), "straight"),
}  # fmt: skip


@lru_cache(maxsize=32)
def _shell(volume: float, width: float) -> Solid:
    v = volume
    side = [(0, 1.475), (0.34, 1.43), (0.66, 1.28), (0.92, 1.03), (1.06, 0.62), (1.1, 0.2),
            (1.07, -0.3), (1.0, -0.8), (0.95, -1.5), (0.98, -4.6)]  # fmt: skip
    front = [(0, 1.475), (0.34, 1.42), (0.65, 1.25), (0.88, 1.0), (1.01, 0.64), (1.05, 0.25),
             (1.04, -0.3), (1.0, -0.9), (0.92, -1.6), (0.9, -4.6)]  # fmt: skip
    back = [(0, 1.475), (-0.4, 1.43), (-0.8, 1.26), (-1.14, 0.9), (-1.35, 0.4), (-1.36, -0.05),
            (-1.22, -0.5), (-1.02, -1.0), (-0.94, -1.6), (-0.98, -4.6)]  # fmt: skip

    def grow(curve, k=1.0):
        return [(x * k * v, y * v if y > 0 else y) for x, y in curve]

    return Solid(grow(side, width), grow(front), grow(back))


@lru_cache(maxsize=32)
def _run(volume: float, width: float) -> tuple[np.ndarray, np.ndarray]:
    """The way down from the crown: how far it is to each height."""
    solid = _shell(volume, width)
    y = np.concatenate([np.linspace(solid.top, 1.0, 60), np.linspace(0.98, -4.5, 160)])
    across = solid.ring(y)[0]
    return np.append(0, np.cumsum(np.hypot(np.diff(across), np.diff(y)))), y


class TressParts:
    """Draws the hair of a :class:`~animanim.character.Character` lock by lock."""

    def _pose_tresses(self) -> tuple[Group, Group]:
        """The hair behind the head, and the hair in front of it."""
        cut, locks = self._haircut()
        self._cut = cut
        self._shell_now = _shell(cut.volume, self.face.width)
        shell, (far, height) = (f(cut.volume, self.face.width) for f in (_shell, _run))
        drawn = [self._lay(lock, i, shell, far, height) for i, lock in enumerate(locks)]
        behind = [k for k in drawn if k["facing"] <= -0.12]
        before = [k for k in drawn if k["facing"] > -0.12]
        self._marks["hair"] += [_leaf(k) for k in before]
        back, front = Group(), Group()
        self._draw_locks(back, sorted(behind, key=lambda k: -k["facing"]))
        self._draw_locks(
            front,
            sorted(before, key=lambda k: (k["layer"], k["facing"])),
            self._crown() if locks else None,
        )
        return back, front

    def _haircut(self) -> tuple[Cut, list[Lock]]:
        name = self.design.hair_style if isinstance(self.design.hair_style, str) else "short"
        if name not in CUTS:
            return Cut(), []
        cut, fringe = CUTS[name]
        wanted = self.design.fringe
        if isinstance(wanted, str):
            fringe = wanted if wanted in FRINGES else CUTS[wanted][1] if wanted in CUTS else fringe
        return cut, [*cut.locks, *FRINGES[fringe]]

    def _lay(self, lock: Lock, index: int, shell: Solid, far, height) -> dict:
        """Lay a lock on the shell and flatten it onto the drawing."""
        t = np.linspace(0, 1, 15)
        end = float(np.interp(-lock.low, -height, far))
        y = np.interp(lock.begin + (end - lock.begin) * t, far, height)
        turn = np.radians(lock.root + (lock.tip - lock.root) * (3 * t**2 - 2 * t**3) ** 0.8)
        angle = turn + lock.curl * np.clip(t - 0.5, 0, 1) ** 2 * 3
        x, y, z = shell.at(angle, y, lock.lift * np.sin(np.pi * t) + 0.02 * (lock.layer % 3))
        out = lock.flare * t**2.5
        x, z, y = x + out * np.sin(angle), z + out * np.cos(angle), y + 0.35 * out
        px, py, _ = self.view.project(x, y, z)
        ahead = np.cos(angle - self.view.center) * self.view.level + self.view.up * 0.4 * (y > 0.6)
        drop = np.clip(0.7 - py, 0, None) / 3
        px = px + self.hair_sway * drop**1.5 * 0.8 * (0.8 + 0.4 * uneven(index))
        if lock.layer >= 4:
            px = self._beside_eyes(px, py, lock)
        slim = 1.0
        if lock.layer >= 4 and lock.hook and abs(lock.tip) < 27:
            px, slim = self._between_eyes(px, py, lock)
        if lock.hook:
            u = np.clip((t - 0.52) / 0.48, 0, 1)
            px = px + lock.hook * self.view.cos * (u**2 * 1.5 - 0.5 * np.sin(np.pi * u) ** 2)
            py = py + 0.3 * abs(lock.hook) * u**5
        spine = np.stack([px, py], axis=1)
        way = np.gradient(spine, axis=0)
        way /= np.maximum(np.linalg.norm(way, axis=1), 1e-6)[:, None]
        normal = np.stack([-way[:, 1], way[:, 0]], axis=1)
        full = np.interp(t, [0, 0.15, 0.4, 0.6, 0.8, 0.92, 1], [0.12, 0.8, 1, 0.9, 0.55, 0.24, 0])
        half = slim * lock.wide * full * np.clip(np.abs(ahead) * 0.6 + 0.5, 0.5, 1)
        return {
            "spine": spine, "normal": normal, "half": half, "facing": float(ahead[7:].mean()),
            "layer": lock.layer, "index": index, "run": lock.begin + (end - lock.begin) * t,
        }  # fmt: skip

    def _beside_eyes(self, px, py, lock: Lock):
        """Bend a lock to one side of each iris. A lock that covers one hides where they look."""
        t = np.linspace(0, 1, 15)
        full = np.interp(t, [0, 0.4, 0.8, 1], [0.5, 1, 0.55, 0.1]) * lock.wide
        for side, (_, (x, y), wide, *_) in self._eyes.items():
            if not self._eye_seen(side):
                continue
            size = 0.165 * self.face.iris * self.face.eye_width
            half, tall = size * wide + 0.07, 1.6 * size + 0.05
            beside = 1 if lock.tip > 27 * side else -1
            across = half * np.sqrt(np.clip(1.25 - ((py - y) / tall) ** 2, 0, 1)) + full
            crossed = np.abs(py - y) < tall * 1.1
            push = np.where(crossed, across - (px - x) * beside, 0).max(initial=0)
            deep = np.where(crossed, t, 0).max(initial=0)
            if push > 0 and deep > 0:
                px = px + beside * push * np.clip(t / deep, 0, 1) ** 1.6
        return px

    def _between_eyes(self, px, py, lock: Lock) -> tuple:
        """Fit a lock that falls across the face into the gap between the irises."""
        t, edges = np.linspace(0, 1, 15), {}
        for side, (_, (x, y), wide, *_) in self._eyes.items():
            if self._eye_seen(side):
                size = 0.165 * self.face.iris * self.face.eye_width * wide
                edges[1 if x > self._eyes[-side][1][0] else -1] = x, y, size
        if len(edges) < 2:
            return px, 1.0
        (x0, y0, r0), (x1, y1, r1) = edges[-1], edges[1]
        left, right, y = x0 + r0 + 0.03, x1 - r1 - 0.03, (y0 + y1) / 2
        at = float(np.interp(-y, -py, t))
        move = (left + right) / 2 - np.interp(at, t, px)
        ease = np.clip(t / max(at, 0.1), 0, 1) ** 1.4
        room = min(max(right - left, 0.02) / 2 / (0.97 * lock.wide), 1)
        slim = 1 - (1 - room) * np.exp(-(((t - at) / 0.22) ** 2))
        return px + move * ease, slim

    def _crown(self) -> Shape:
        """The top of the hair, which the locks grow out of."""
        shell = _shell(self._cut.volume, self.face.width)
        ring = [(1.01 * x, y + 0.035) for x, y in shell.outline(self.view)
                if y > 0.95 * self._cut.volume]  # fmt: skip
        ring = sorted(ring)
        return Group(pen(ring, 0.06, Nib(0.1, 0.1, 0.5, 0.8, 0.5), self.line),
                     Shape(Path.smooth(ring, closed=True), fill=self._tone(0)))  # fmt: skip

    def _draw_locks(self, group: Group, locks: list[dict], crown: Group | None = None):
        """Ink the edge of all the hair heavily first. The fills then cover its inner half, so
        only the outside keeps the heavy line, and thinner strokes part one lock from another."""
        paths = [_leaf(k) for k in locks]
        for k in locks:  # The heavy line starts below the crown, which has a line of its own.
            group.attach(Shape(_leaf(k, 0.03), fill=self.line, role="ink"))
        if crown is not None:
            group.attach(crown)
        for k, path in zip(locks, paths, strict=True):
            tone = self._tone(0.0 if k["facing"] > -0.12 else 0.55)
            leaf = Shape(path, fill=tone, clip=True)
            self._shade_lock(leaf, k)
            group.attach(leaf)
            self._ink_lock(group, k)

    def _shade_lock(self, leaf: Shape, k: dict):
        t = np.linspace(0, 1, 15)
        if k["facing"] > -0.12:
            dark = [C(*_at(k, 0.42, -1.2)), *(_at(k, s, 0.35 - 0.9 * (1 - s)) for s in t[7:13]),
                    C(*_at(k, 1, 0)), C(*_at(k, 0.8, -1.4))]  # fmt: skip
            leaf.attach(Shape(Path.smooth(dark, closed=True), fill=self._tone(1), role="shade"))
        # The shine is a ring around the head, which each lock carries a piece of.
        ring = 0.92 + 0.1 * (uneven(k["index"] + 5) - 0.5)
        if k["facing"] < 0.25 or k["run"][-1] < ring + 0.35 or k["run"][0] > ring - 0.12:
            return
        middle = float(np.interp(ring, k["run"], t))
        reach = 0.13 / (k["run"][-1] - k["run"][0])
        teeth = 3
        top, low = [], []
        for i in range(2 * teeth + 1):
            across, odd = -0.72 + 1.44 * i / (2 * teeth), i % 2
            size = reach * (0.55 + 0.8 * uneven(k["index"] * 7 + i))
            top.append(C(*_at(k, middle - (size if odd else size * 0.25), across)))
            low.append(C(*_at(k, middle + (size * 1.3 if odd else size * 0.3), across)))
        leaf.attach(Shape(Path.smooth([*top, *reversed(low)], closed=True), fill=self.hair_light,
                          role="light"))  # fmt: skip

    def _ink_lock(self, group: Group, k: dict):
        seed, glossy = k["index"] * 13, self._black_hair
        ink = self._hair_ink()
        long = k["run"][-1] - k["run"][0]
        for side in (-1, 1):  # Its edges, which are lost towards the crown.
            begin = 0.22 + 0.3 * uneven(seed + side) + (0.15 if glossy else 0)
            if glossy and side > 0:
                continue
            points = [_at(k, s, side * (0.93 if glossy else 1)) for s in np.linspace(begin, 1, 9)]
            nib = SWEEP if glossy else Nib(0.6, 0.12, 0.7, 0.55, 0.0)
            group.attach(pen(points, 0.016 if glossy else 0.032, nib, **ink))
        count = int(np.clip(round(k["half"].max() * 17), 1, 4)) if self.detail else 0
        for i in range(count):  # Strands along it, some from the crown and some from the tip.
            a, b = uneven(seed + i * 3 + 2), uneven(seed + i * 5 + 7)
            across = (i + 0.5 + 0.5 * (a - 0.5)) / count * 1.5 - 0.75
            size = min(0.25 + 0.4 * b, 1.1 / max(long, 0.5))
            begin = (0.06 + 0.2 * a) if i % 2 else (0.96 - size - 0.12 * a)
            points = [_at(k, begin + size * s, across) for s in np.linspace(0, 1, 6)]
            nib = FLICK if i % 2 else Nib(0.8, 0.2, 0.75, 0.6)
            group.attach(pen(points, 0.014 if glossy else 0.019, nib, **ink))


def _at(k: dict, t: float, across: float) -> tuple[float, float]:
    """A point on a lock: how far along it, and how far across, from -1 to 1."""
    rows = k.get("rows")
    if rows is None:
        half = k["half"][:, None]
        rows = k["rows"] = np.hstack([k["spine"], k["normal"] * half]).tolist()
    at = min(max(t, 0.0), 1.0) * (len(rows) - 1)
    i = min(int(at), len(rows) - 2)
    u = at - i
    x, y, nx, ny = (a + (b - a) * u for a, b in zip(rows[i], rows[i + 1], strict=True))
    return x + nx * across, y + ny * across


def _leaf(k: dict, more: float = 0.0) -> Path:
    """The outline of a lock, or of the heavy line around it, which runs out in a sharp tip."""
    ends = np.interp(np.linspace(0, 1, 15), [0, 0.24, 0.75, 1], [0, 1, 0.8, 0.2])
    reach = k["normal"] * (k["half"] + more * ends)[:, None]
    left, right = (k["spine"] + reach)[:-1], (k["spine"] - reach)[:-1]
    last = k["spine"][-1] - k["spine"][-2]
    tip = k["spine"][-1] + 1.6 * more * last / max(np.hypot(*last), 1e-6)
    return Path.smooth([C(*left[0]), *left[1:].tolist(), C(*tip),
                        *right[:0:-1].tolist(), C(*right[0])], closed=True)  # fmt: skip
