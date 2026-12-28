"""A city and a railing in three dimensions, and torn evening clouds."""

from __future__ import annotations

import math
import random
from functools import lru_cache

import numpy as np

from .cel import Image, Shape
from .color import Gradient, color, mix_color
from .geometry import Path
from .space import FOCUS, LENS, Box, Space, plate, plates

#: How far away the rows of buildings are, in metres.
_ROWS = (40, 62, 90, 126, 172, 230, 305, 400, 530, 720, 980)
_FLOOR = 3.3  # The height of a storey.


class Town(Space):
    """A city seen from a rooftop, in perspective: roofs below eye level, towers above it.

    ``fill`` is the colour of walls in the shade, ``light`` that of the sun, which is on the left
    if ``sun`` is negative and on the right if it is positive, and ``haze`` what the distance fades
    to. ``towers`` places buildings by hand, each as the middle of its roof on the screen (x and y)
    with its distance and width in metres. The rest are drawn from ``seed``, and ``height`` says how
    far they rise.
    """

    def __init__(self, horizon: float = -1.0, seed: int = 0, fill="#4d4a66", light="#ffb87a",
                 haze="#d99a92", windows="#ffd98c", sun: float = -1, height: float = 1.0,
                 towers=(), **kwargs):  # fmt: skip
        ground = Gradient([haze, mix_color(haze, fill, 0.8)], (0, horizon), (0, horizon - 3))
        floor = Path.rect(40, 12)
        floor = Path([floor.curves[0] + (0, horizon - 6)], [True])
        super().__init__(horizon=horizon, backdrop=Shape(floor, fill=ground), **kwargs)
        self.fill, self.sunlight, self.haze = color(fill), color(light), color(haze)
        self.windows, self.sun = color(windows), sun
        taken = []
        rng = random.Random(seed)
        for x, y, far, wide in towers:
            left, deep = x * far / LENS - wide / 2, wide * 0.8
            taken.append((left, left + wide, far, far + deep))
            self.build(self._building(rng, left, far, wide, deep, (y - horizon) * far / LENS))
        for row, far in enumerate(_ROWS):
            edge, x = 11.5 * far / LENS, -11.5 * far / LENS - rng.uniform(0, 12)
            while x < edge:
                wide, deep = rng.uniform(11, 25), rng.uniform(10, 17)
                near = far + rng.uniform(0, 5)
                roof = self._roof(rng, row, far) * height
                clear = all(x + wide < a - 2 or x > b + 2 or near + deep < c - 2 or near > d + 2
                            for a, b, c, d in taken)  # fmt: skip
                if clear:
                    self.build(self._building(rng, x, near, wide, deep, roof))
                x += wide + rng.choice([1.5, 3, 7])
        self.look(np.zeros(2), 1.0)

    @staticmethod
    def _roof(rng, row: int, far: float) -> float:
        """How high a roof is above eye level."""
        if row > 2 and rng.random() < 0.16:
            return far * rng.uniform(0.02, 0.06) + 3
        return rng.uniform(-15, -7) if row < 2 else rng.uniform(-11, 0.5) + 0.004 * far

    def _tone(self, name: str, far: float):
        """The colour of one side of a building, seen from this distance."""
        towards = {"left": -1, "right": 1}.get(name, 0) * self.sun
        if name == "top":
            tone = mix_color(self.fill, mix_color(self.haze, self.sunlight, 0.3), 0.42)
        elif towards > 0:
            tone = mix_color(self.fill, self.sunlight, 0.42)
        else:
            tone = mix_color(self.fill, "#14122a", 0.3 if towards < 0 else 0.0)
        return self._faded(tone, far)

    def _faded(self, tone, far: float, most: float = 0.9):
        return mix_color(tone, self.haze, most * (1 - math.exp(-max(far - 45, 0) / 240)))

    def _building(self, rng, x, far, wide, deep, roof) -> Box:
        low = min(-4.4 * far / LENS - 12, roof - 12)  # Below the frame, with room to move.
        tall = roof - low
        kind = rng.choice(("flats", "flats", "office", "plain"))
        hue = rng.choice(("#6a5560", "#4a5a70", "#5a5a66", "#4d4a66"))
        old, self.fill = self.fill, mix_color(self.fill, hue, 0.28)
        seeds = rng.random()

        def dress(name, w, h):
            if name == "bottom":
                return ()
            own = random.Random(f"{seeds}{name}")
            if name == "top":
                return self._top(own, w, h, far)
            return self._wall(own, name, w, h, far, kind)

        upon = self._clutter(rng, x, roof, far, wide, deep) if far < 420 else []
        box = Box(x, low, far, wide, tall, deep, dress, upon)
        self.fill = old
        return box

    def _edge(self, far: float) -> dict:
        return {"stroke": "ink", "stroke_width": 0.03 * far / LENS, "inked": "scenery"}

    def _wall(self, rng, name, w, h, far, kind) -> list:
        tone = self._tone(name, far)
        # Mist lies in the streets.
        mist = self._faded(mix_color(tone, self.haze, 0.55), far)
        fill = Gradient([tone, mist], (0, h), (0, max(h - 48, 0)))
        out = [plate(0, 0, w, h, fill=fill, **self._edge(far))]
        dark = mix_color(tone, "#15132b", 0.36)
        pale = mix_color(tone, self._faded(self.sunlight, far), 0.22)
        lit = self._faded(self.windows, far, 0.6)
        floors = min(int((h - 1.6) / _FLOOR), int(60 / _FLOOR))
        panes, glow, ledges, frames, shades = [], [], [], [], []
        step = {"flats": 3.6, "office": 1.9, "plain": 3.0}[kind]
        across = max(int((w - 1.4) / step), 1)
        inset = (w - across * step) / 2
        for floor in range(floors):
            y = h - 1.5 - (floor + 1) * _FLOOR
            if kind == "flats":  # A balcony along every floor, with its shadow.
                shades.append((inset * 0.6, y + 1.0, w - inset * 1.2, _FLOOR - 1.3))
                ledges.append((inset * 0.5, y, w - inset, 1.0))
            for column in range(across):
                left = inset + column * step
                if kind == "office":
                    box = (left + 0.12, y + 0.9, step - 0.24, 1.7)
                elif kind == "flats":
                    box = (left + 0.5, y + 1.0, step - 1.3, 1.75)
                    frames.append((left - 0.1, y, 0.2, _FLOOR))
                else:
                    box = (left + 0.75, y + 0.9, step - 1.5, 1.5)
                if rng.random() < (0.2 if name == "front" else 0.12):
                    glow.append(box)
                elif rng.random() < 0.9:
                    panes.append(box)
        soft = mix_color(tone, dark, 0.55)
        thin = {**self._edge(far), "stroke_width": 0.016 * far / LENS} if far < 260 else {}
        if shades:
            out.append(plates(shades, fill=soft))
        if panes:
            out.append(plates(panes, fill=dark, **thin))
        if glow:
            out.append(plates(glow, fill=lit, **thin))
            if far < 200:  # The cross bar of the window.
                bars = [(a + c * 0.47, b, c * 0.06, d) for a, b, c, d in glow]
                out.append(plates(bars, fill=mix_color(lit, tone, 0.6)))
        if frames:
            out.append(plates(frames, fill=mix_color(tone, pale, 0.4)))
        if ledges:
            out.append(plates(ledges, fill=mix_color(tone, pale, 0.5), **thin))
            tops = [(a, b + c2 - 0.12, w2, 0.12) for a, b, w2, c2 in ledges]
            out.append(plates(tops, fill=pale, role="light"))
        # Rain has streaked the walls, and the top of the wall has a rim.
        if far < 200:
            streaks = [(rng.uniform(0.2, w - 0.5), h - 1.1 - (long := rng.uniform(1, 7)),
                        rng.uniform(0.08, 0.3), long) for _ in range(7)]  # fmt: skip
            stain = color(dark) * (1, 1, 1, 0.28)
            out.append(plates(streaks, fill=stain))
        out.append(plate(0, h - 1.1, w, 1.1, fill=mix_color(tone, pale, 0.35)))
        out.append(plate(0, h - 1.2, w, 0.14, fill=dark, role="shade"))
        sun = self._faded(self.sunlight, far, 0.7)
        out.append(plate(0, h - 0.16, w, 0.16, fill=mix_color(tone, sun, 0.8), role="light"))
        if name == "front":  # The corner that faces the sun.
            at = 0 if self.sun < 0 else w - 0.22
            out.append(plate(at, 0, 0.22, h, fill=mix_color(tone, sun, 0.65), role="light"))
        return out

    def _top(self, rng, w, d, far) -> list:
        tone = self._tone("top", far)
        sun = self._faded(self.sunlight, far, 0.7)
        rim, wall = 0.5, mix_color(tone, sun, 0.35)
        out = [
            plate(0, 0, w, d, fill=wall, **self._edge(far)),
            plate(rim, rim, w - 2 * rim, d - 2 * rim, fill=mix_color(tone, "#15132b", 0.12)),
        ]
        # The wall around the roof throws a long shadow away from the sun.
        deep = mix_color(tone, "#15132b", 0.34)
        side = (rim, rim, 1.6, d - 2 * rim) if self.sun < 0 else (w - rim - 1.6, rim, 1.6,
                                                                  d - 2 * rim)  # fmt: skip
        out.append(plates([side, (rim, d - rim - 0.9, w - 2 * rim, 0.9)], fill=deep, role="shade"))
        if far < 200:
            seams = [(rim, rim + (d - 2 * rim) * k / 4, w - 2 * rim, 0.07) for k in (1, 2, 3)]
            out.append(plates(seams, fill=mix_color(tone, "#15132b", 0.24)))
        return out

    def _clutter(self, rng, x, roof, far, wide, deep) -> list:
        """What stands on a roof: a stair house, a tank, coolers and an aerial."""
        out = []

        def plain(name, w, h):
            if name == "bottom":
                return ()
            tone = self._tone(name, far)
            cels = [plate(0, 0, w, h, fill=tone, **self._edge(far))]
            if name != "top" and h > 2 and w > 1.4:
                hole = mix_color(tone, "#15132b", 0.4)
                cels.append(plate(w * 0.3, 0, 0.9, 1.9, fill=hole))
            if name != "top":
                sun = self._faded(self.sunlight, far, 0.7)
                bright = mix_color(tone, sun, 0.7)
                cels.append(plate(0, h - 0.13, w, 0.13, fill=bright, role="light"))
            return cels

        if rng.random() < 0.75:
            w, h, d = rng.uniform(3, 5.5), rng.uniform(2.4, 4), rng.uniform(3, 5)
            at = x + rng.uniform(0.1, 0.9) * (wide - w)
            tank = []
            if rng.random() < 0.5:
                tank = [Box(at + 0.6, roof + h, far + deep * 0.55 + 0.5, 1.6, 1.3, 1.6, plain)]
            out.append(Box(at, roof, far + deep * 0.55, w, h, d, plain, tank))
        for _ in range(rng.randint(1, 4)):
            w = rng.uniform(0.9, 1.8)
            at = x + rng.uniform(0.08, 0.92) * (wide - w)
            out.append(Box(at, roof, far + rng.uniform(1.2, deep * 0.45), w, 0.9, 0.8, plain))
        if rng.random() < 0.6:
            at, tall = x + rng.uniform(0.2, 0.8) * wide, rng.uniform(3, 7)
            thick = max(0.1, 0.0011 * far)
            ink = self._faded(mix_color(self.fill, "#15132b", 0.5), far)

            def mast(name, w, h):
                if name != "front":
                    return ()
                arms = [(-0.7, h * k, 1.4 + thick, thick) for k in (0.72, 0.84, 0.95)]
                return [plates([(0, 0, w, h), *arms], fill=ink)]

            out.append(Box(at, roof, far + deep * 0.5, thick, tall, thick, mast))
        return out


class Railing(Space):
    """A metal railing along the edge of a roof, in three dimensions.

    ``top`` is how high its handrail is on the screen, ``gap`` the distance between bars there, and
    ``light`` the colour that its upper and sunny edges catch. A larger ``near`` brings it towards
    the viewer: 1 is where the characters stand.
    """

    def __init__(self, top: float = -1.8, fill="#4a4550", light="#ffbf8a", gap: float = 1.3,
                 sun: float = -1, near: float = 0.75, horizon: float = -1.0, **kwargs):  # fmt: skip
        super().__init__(horizon=horizon, **{"z": -40, **kwargs})
        far = FOCUS / near
        unit = far / LENS  # Metres to a unit on the screen.
        high, thick = (top - horizon) * unit, 0.24 * unit
        rng = random.Random(5)
        fill, light = color(fill), color(light)
        dark, edge = mix_color(fill, "#0c0a1c", 0.5), {"stroke": "ink", "stroke_width": 0.02,
                                                       "inked": "scenery"}  # fmt: skip

        def dress(name, w, h):
            towards = {"left": -1, "right": 1}.get(name, 0) * sun
            if name == "top":
                return self._worn(rng, w, h, mix_color(fill, light, 0.5), fill, edge)
            if name == "front" and w > h:
                body = Gradient([mix_color(fill, light, 0.12), dark], (0, h), (0, 0))
                return [*self._worn(rng, w, h, body, dark, edge),
                        plate(0, h * 0.9, w, h * 0.1, fill=mix_color(fill, light, 0.8),
                              role="light")]  # fmt: skip
            tone = mix_color(fill, light, 0.75) if towards > 0 else mix_color(fill, dark, 0.7)
            if name == "front":
                tone = Gradient([mix_color(fill, dark, 0.5), mix_color(fill, dark, 0.15)],
                                (0, 0), (0, h))  # fmt: skip
                at = 0 if sun < 0 else w * 0.86
                return [
                    plate(0, 0, w, h, fill=tone, **edge),
                    plate(at, 0, w * 0.14, h, fill=mix_color(fill, light, 0.7), role="light"),
                ]
            return [plate(0, 0, w, h, fill=tone, **edge)]

        count, wide = int(13 / gap), 0.17 * unit
        for i in range(-count, count + 1):
            at = i * gap * unit - wide / 2
            self.build(Box(at, high - thick - 7, far + 0.05, wide, 7, wide, dress))
        self.build(Box(-13 * unit, high - thick, far, 26 * unit, thick, thick * 1.3, dress))
        self.look(np.zeros(2), 1.0)

    @staticmethod
    def _worn(rng, w, h, fill, dark, edge) -> list:
        """A side of the handrail, with rust and chips in its paint."""
        spots = []
        for _ in range(int(w * 5)):
            long = rng.uniform(0.02, 0.16)
            spots.append((rng.uniform(0, w - long), rng.uniform(0.1, 0.8) * h, long, h * 0.07))
        rust = mix_color(dark, "#8a4a35", 0.35) * (1, 1, 1, 0.6)
        return [plate(0, 0, w, h, fill=fill, **edge), plates(spots, fill=rust)]


class EveningClouds(Image):
    """Torn clouds that spread across the sky towards the horizon, lit from below by a low sun.

    ``sun`` is where the light comes from on the screen. ``cover`` is how much of the sky they hide,
    from 0 to 1. ``colors`` run from the shaded middle of a cloud to its brightest edge.
    """

    scenery = True

    def __init__(self, sun=(-4, -1), cover: float = 0.45, seed: int = 0, horizon: float = -1.0,
                 colors=("#5d4a70", "#96667f", "#e39a80", "#ffd9a0"), **kwargs):  # fmt: skip
        pixels = _paint_clouds(tuple(sun), cover, seed, horizon,
                               tuple(tuple(color(c)) for c in colors))  # fmt: skip
        super().__init__(pixels, height=11, **{"z": -90, "parallax": 0.04, **kwargs})

    def drift(self, speed: float = 0.05) -> EveningClouds:
        """Slide sideways at ``speed`` units a second."""
        self.add_updater(lambda cloud, dt: cloud.shift((speed * dt, 0)))
        return self


_TALL, _WIDTH = 11.0, 22.0  # The painted part of the sky, in units.


@lru_cache(maxsize=8)
def _paint_clouds(sun, cover, seed, horizon, colors) -> np.ndarray:
    rows, columns = 661, 1321  # The edges are cut at twice this size, further down.
    x = np.linspace(-_WIDTH / 2, _WIDTH / 2, columns)[None]
    y = np.linspace(_TALL / 2, -_TALL / 2, rows)[:, None]
    rise = np.maximum(y - horizon, 0.0) + 0.55
    rng = np.random.default_rng(seed)
    lattice = rng.random((256, 256))

    def noise(u, v, octaves):
        total, size = 0.0, 0.5
        for k in range(octaves):
            total = total + size * _smooth_noise(lattice, u * 2**k + 17.3 * k, v * 2**k + 9.1 * k)
            size *= 0.52
        return total

    def density(dx, dy, octaves=6):
        # The clouds are a ceiling, so they get smaller and flatter towards the horizon.
        up = rise + dy
        far = 5.2 / (up + 1.2)
        u, v = (x + dx) * far * 0.42, far * 4.4 + 0.12 * up
        bend = noise(u * 0.7 + 5, v * 0.7 + 3, 3) - 0.45
        return noise(u + bend * 0.9, v * 1.15 + bend * 0.5, octaves)

    body = density(0, 0)
    line = np.quantile(body, 1 - cover)
    deep = (body - line) / 0.16
    # Towards the sun the cloud thins out, and the light comes through there.
    away = np.hypot(sun[0] - x, sun[1] - y) + 1e-6
    reach = 0.2
    toward = density(reach * (sun[0] - x) / away, reach * (sun[1] - y) / away, 4)
    here = density(0, 0, 4)
    glow = np.exp(-((away / 7.5) ** 2))
    light = (here - toward) / 0.055 + 0.9 * glow + 0.55 - 0.85 * np.clip(deep, 0, 1.6)
    brush = noise(x * 2.4 + 40, y * 3.4 + 40, 3) - 0.45
    light = light + brush * 0.55
    deep, light, away, y = (_doubled(field) for field in (deep, light, away, y))
    out = np.zeros((*deep.shape, 4))
    out[...] = colors[0]
    for level, tone in zip((-0.15, 0.55, 1.15), colors[1:], strict=True):
        part = _step(light, level - 0.09, level + 0.09)[..., None]
        out = out * (1 - part) + np.array(tone) * part
    # Clouds near the horizon sink into the glow.
    out[..., 3] = _step(deep, 0.0, 0.16) * _step(y - horizon, -0.2, 1.1)
    out[..., 3] *= _step(away, 0.7, 1.5)  # The sun burns through.
    return (np.clip(out, 0, 1) * 255).round().astype(np.uint8)


def _doubled(field: np.ndarray) -> np.ndarray:
    """A field with a value put between every two."""
    for axis in range(2):
        if field.shape[axis] > 1:
            field = np.moveaxis(field, axis, 0)
            out = np.empty((2 * len(field) - 1, *field.shape[1:]))
            out[::2], out[1::2] = field, (field[1:] + field[:-1]) / 2
            field = np.moveaxis(out, 0, axis)
    return field


def _step(x, low, high):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def _smooth_noise(lattice, u, v):
    u, v = np.broadcast_arrays(u, v)
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b = u - i, v - j
    a, b = a * a * (3 - 2 * a), b * b * (3 - 2 * b)
    size = len(lattice)
    i0, j0, i1, j1 = i % size, j % size, (i + 1) % size, (j + 1) % size
    low = lattice[j0, i0] * (1 - a) + lattice[j0, i1] * a
    high = lattice[j1, i0] * (1 - a) + lattice[j1, i1] * a
    return low * (1 - b) + high * b
