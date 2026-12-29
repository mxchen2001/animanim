"""A narrow alley between buildings, in three dimensions."""

from __future__ import annotations

import random

import numpy as np

from .cel import Shape
from .color import Gradient, color, mix_color
from .geometry import Path
from .space import Box, Space, plate, plates
from .weather import worn

_EYES = 1.55  # How high the viewer's eyes are above the ground, in metres.


class Alley(Space):
    """A back alley that runs away from the viewer to a bright street.

    ``fill`` is the colour of the walls, and ``light`` that of the street at the end, which also
    falls on the ground and along the edges of things. ``width`` and ``length`` are in metres.
    ``seed`` places the pipes, windows, air conditioners and boxes.
    """

    def __init__(self, horizon: float = -0.6, seed: int = 0, fill="#54555a", light="#fbfdf6",
                 rust="#6e4a3c", width: float = 5.0, length: float = 46, **kwargs):  # fmt: skip
        sky = Path.rect(40, 24)
        super().__init__(horizon=horizon, backdrop=Shape(sky, fill=light), **kwargs)
        self.fill, self.glow, self.rust = color(fill), color(light), color(rust)
        self.length = length
        rng = random.Random(seed)
        half = width / 2
        ground = Box(-60, -_EYES - 1, 0.5, 120, 1, length + 60, self._ground(rng, half))
        ground.near = length + 99  # Everything stands on it, so it is drawn first.
        self.build(ground)
        self.build(Box(-30, -_EYES, length + 14, 60, 34, 6, self._street(rng)))
        for side in (-1, 1):
            near = 0.5
            while near < length:
                deep = rng.uniform(5, 9)
                back = rng.uniform(0, 0.35)
                x = side * (half + back) - (12 if side < 0 else 0)
                high = rng.uniform(9, 16)
                self.build(Box(x, -_EYES, near, 12, high, deep, self._wall(rng, near, side)))
                self._fit_out(rng, side, half + back, near, deep)
                near += deep + rng.choice([0, 0, 0.5])
        self.look(np.zeros(2), 1.0)

    def _tone(self, tone, far: float, amount: float = 0.42):
        """A colour at a distance: the light at the end of the alley fades in."""
        return mix_color(tone, self.glow, amount * min(far / self.length, 1) ** 2)

    def _ground(self, rng, half: float):
        def dress(name, w, h):
            if name != "top":
                return ()
            wet = Gradient([mix_color(self.fill, "#0b0b12", 0.5), self._tone(self.fill, 99, 0.75)],
                           (0, 0), (0, self.length))  # fmt: skip
            slabs, shine = [], []
            for i in range(int(self.length / 1.6)):
                slabs.append((60 - half, i * 1.6, 2 * half, 0.03 + i * 0.002))
            for _ in range(90):
                far = self.length * rng.random() ** 1.4
                long = rng.uniform(0.2, 1.4)
                shine.append((60 + rng.uniform(-0.9, 0.7) * half, far, long, 0.03 + far * 0.006))
            return [
                plate(0, 0, w, h, fill=wet),
                plates(slabs, fill=mix_color(self.fill, "#0b0b12", 0.6)),
                plates(shine, fill=self.glow * (1, 1, 1, 0.14)),
            ]

        return dress

    def _street(self, rng):
        """The sunlit building across the street."""
        pale = mix_color(self.glow, self.fill, 0.12)

        def dress(name, w, h):
            if name != "front":
                return ()
            panes = [(x * 2.6 + 0.5, y * 3.1 + 1, 1.5, 1.7) for x in range(23) for y in range(10)]
            rails = [(0, y * 3.1 + 0.2, w, 0.5) for y in range(1, 11)]
            return [
                plate(0, 0, w, h, fill=self.glow),
                plates(rails, fill=pale),
                plates(panes, fill=mix_color(self.glow, "#7f93a0", 0.4)),
            ]

        return dress

    def _wall(self, rng, far: float, side: int):
        tone = mix_color(self.fill, rng.choice(["#1c2026", "#57504a", "#30363f"]), 0.4)
        ink = {"stroke": "ink", "stroke_width": 0.014, "inked": "scenery"}
        dark = mix_color(tone, "#0a0a12", 0.55)

        def dress(name, w, h):
            if name == "front":
                return [plate(0, 0, w, h, fill=self._tone(dark, far), **ink)]
            if name != ("right" if side < 0 else "left"):
                return ()
            near, end = self._tone(tone, far), self._tone(tone, far + w)
            shades = [near, end] if side < 0 else [end, near]
            stains, joints, chips = [], [], []
            for _ in range(int(w * 1.6)):
                long = rng.uniform(0.6, 3.6)
                at = rng.uniform(0, w - 0.3), rng.uniform(1, h - long)
                stains.append((*at, rng.uniform(0.05, 0.3), long))
                chips.append((rng.uniform(0, w - 0.4), rng.uniform(0.1, 4), rng.uniform(0.05, 0.3),
                              rng.uniform(0.04, 0.2)))  # fmt: skip
            for level in np.arange(rng.uniform(2.2, 3), h, 2.9):
                joints.append((0, level, w, 0.05))
            grime = Gradient([dark, dark * (1, 1, 1, 0)], (0, 0), (0, 2.4))
            return [
                plate(0, 0, w, h, fill=Gradient(shades, (0, 0), (w, 0)), **ink),
                plates(stains, fill=dark * (1, 1, 1, 0.3)),
                plate(0, 0, w, 2.4, fill=grime),
                plates(joints, fill=dark * (1, 1, 1, 0.6)),
                plates(chips, fill=self._tone("#8b8a86", far) * (1, 1, 1, 0.16)),
            ]

        return dress

    def _solid(self, tone, far: float, side: int, marks=None):
        """A thing on a wall. The side towards the street catches its light."""
        ink = {"stroke": "ink", "stroke_width": 0.014, "inked": "scenery"}
        tone = self._tone(color(tone), far)

        def dress(name, w, h):
            shade = {"front": 0.35, "top": 0.0, "bottom": 0.7}.get(name, 0.12)
            cels = [plate(0, 0, w, h, fill=mix_color(tone, "#0a0a12", shade), **ink)]
            if name in ("left", "right"):  # The far edge is nearest to the light.
                at = w * 0.86 if name == "right" else 0
                cels.append(plate(at, 0, w * 0.14, h, fill=mix_color(tone, self.glow, 0.35),
                                  role="light"))  # fmt: skip
            return cels + (marks(name, w, h) if marks else [])

        return dress

    def _fit_out(self, rng, side: int, wall: float, near: float, deep: float) -> None:
        """Pipes, windows, air conditioners and boxes along one building."""
        dark = mix_color(self.fill, "#0a0a12", 0.6)

        def put(low, far, out, high, long, tone, marks=None, off=0.0):
            x = side * (wall - off) - (0 if side < 0 else out)
            thing = Box(x, low - _EYES, far, out, high, long, self._solid(tone, far, side, marks))
            thing.near = near - 0.01 * (1 - (far - near) / deep)  # In front of its own wall.
            self.build(thing)

        def rusty(name, w, h):
            spots = [(0, rng.uniform(0, h * 0.9), w, rng.uniform(0.04, 0.25)) for _ in range(5)]
            return [plates(spots, fill=self.rust * (1, 1, 1, 0.6))]

        def louvres(name, w, h):
            if name == "top":
                return []
            rows = [(w * 0.1, h * k, w * 0.8, h * 0.035) for k in np.arange(0.12, 0.9, 0.09)]
            return [plates(rows, fill=dark * (1, 1, 1, 0.75))]

        def pane(name, w, h):
            if name in ("top", "front"):
                return []
            bars = [(w * k, 0, w * 0.03, h) for k in np.arange(0.06, 1, 0.13)]
            return [
                plate(w * 0.05, h * 0.06, w * 0.9, h * 0.88, fill=self._tone("#20303a", near)),
                plates(bars, fill=dark),
            ]

        pipe = mix_color(self.fill, "#8d8f92", 0.4)
        for _ in range(rng.randint(1, 2)):  # From the roof to the ground.
            put(0, near + rng.uniform(0.3, deep - 0.5), 0.16, 9, 0.16, pipe, rusty, off=0.04)
        for level in sorted(rng.sample([0.55, 0.8, 2.5, 3.0, 3.6], rng.randint(1, 3))):
            put(level, near, 0.12, 0.12, deep, mix_color(pipe, self.rust, 0.35))
        if rng.random() < 0.75:
            long = rng.uniform(1.4, 2.4)
            put(1.5, near + rng.uniform(0.6, deep - long), 0.1, 1.3, long, self.rust, pane)
        for level in (0.05, 2.7):
            if rng.random() < 0.55:
                at = near + rng.uniform(0.4, deep - 1.4)
                put(level, at, 0.42, 0.75, 0.95, mix_color(self.fill, "#a5a6a2", 0.5), louvres)
        if rng.random() < 0.5:
            at = near + rng.uniform(1, deep - 1.2)
            put(0, at, rng.uniform(0.5, 0.8), rng.uniform(0.5, 0.9), 0.9, "#6a645c", rusty)


class AlleyWall(Space):
    """The wall of a back alley, close by on the left and running away to a bright street.

    It is dressed like a painted film background: worn plaster, rusty pipes, a window, a vent, a
    duct and an air conditioner. ``middle`` is where across the screen it runs to, and ``gap`` how
    far the wall is from the viewer, in metres. A camera that zooms in walks towards the wall, so
    keep the zoom under about 1.3. Setting its ``blur`` puts it out of focus.
    """

    def __init__(self, middle: float = 9.3, horizon: float = -1.7, gap: float = 2.3, seed: int = 0,
                 fill="#2f2f34", rust="#46322d", light="#f4f7f6", length: float = 40,
                 **kwargs):  # fmt: skip
        sky = Shape(Path.rect(60, 30), fill=light)
        super().__init__(horizon=horizon, middle=middle, backdrop=sky, **kwargs)
        self.fill, self.rust, self.glow = color(fill), color(rust), color(light)
        self.gap, self.length = gap, length
        self._rng = random.Random(seed)
        self._seed = seed * 1000
        self._lay_out()
        self.look(np.zeros(2), 1.0)

    def _next(self) -> int:
        self._seed += 1
        return self._seed

    def _far(self, tone, far: float, amount: float = 0.5):
        return mix_color(tone, self.glow, amount * min(far / self.length, 1) ** 1.6)

    def _put(self, near, low, long, high, out, tone, bare=0.25, under=None, round_=False,
             marks=None, off=0.0):  # fmt: skip
        """Fix a thing to the wall: how far away, how high, how long, tall and thick it is."""
        tone, under = self._far(color(tone), near), self._far(color(under or self.rust), near)
        detail = int(np.clip(700 / near, 40, 260))

        def dress(name, w, h):
            if name in ("left", "bottom") and not (name == "bottom" and low > 0):
                return ()
            shade = {"right": 1.0, "front": 0.52, "top": 1.15, "bottom": 0.4}[name]
            light = None
            if round_ and name in ("right", "front"):
                upright = high > long
                bend = 0.0 if name == "right" else 1.0

                def light(x, y):
                    u = x if upright else y
                    if not upright:
                        return shade * (0.42 + 0.95 * np.sin(np.pi * np.clip(u * 0.8 + 0.1, 0, 1)))
                    # Two flat sides stand for a round pipe, lit along the edge between them.
                    v = u if bend else 1 - u
                    return 0.4 + (0.95 if name == "right" else 0.45) * v**1.5
            else:

                def light(x, y):
                    return shade * (0.82 + 0.25 * y)

            cels = [worn(w, h, tone, under, bare, 0.35, self._next(), detail, light)]
            return cels + (marks(name, w, h) if marks else [])

        box = Box(-self.gap + off, low - _EYES, near, out, high, long, dress)
        box.near = near + (60 if out < 0 else 0)
        self.build(box)
        return box

    def _pipe(self, near, thick=0.09, tone="#5a5551", low=-0.2, high=7.0, bare=0.22, off=0.05):
        """An upright pipe with a clamp every metre and a half."""
        self._put(near, low, thick, high, thick, tone, bare, round_=True, off=off)
        for y in np.arange(low + 0.5 + self._rng.random(), min(low + high, 5.5), 1.5):
            self._put(near - 0.012, y, thick + 0.024, 0.03 + 0.2 * thick, thick + 0.03,
                      self.rust, 0.5, round_=True, off=off - 0.02)  # fmt: skip

    def _run(self, near, low, long, thick=0.07, tone="#4b4541", bare=0.4, off=0.05):
        """A pipe that runs along the wall."""
        self._put(near, low, long, thick, thick, tone, bare, round_=True, off=off)

    def _lay_out(self):
        rng = self._rng

        def ground(name, w, h):
            if name != "top":
                return ()
            tones = [mix_color(self.fill, "#0b0b12", 0.45), self._far(self.fill, 99, 0.6)]
            return [plate(0, 0, w, h, fill=Gradient(tones, (0, 4), (0, self.length)))]

        floor = Box(-40, -_EYES - 1, 0.5, 80, 1, self.length + 60, ground)
        floor.near = self.length + 99
        self.build(floor)
        self.build(self._street())
        near = 0.8
        while near < self.length:  # The wall itself, in stretches that step in and out a little.
            long = 6.0 if near < 1 else rng.uniform(4, 8)
            self._stretch(near, long, 0 if near < 1 else rng.uniform(-0.1, 0.12))
            near += long
        self._window(1.3, 2.1, 0.58, 1.3)
        self._put(1.74, 1.02, 0.2, 0.55, 0.16, "#77716b", 0.42)  # A junction box.
        for low, thick in ((1.43, 0.05), (1.27, 0.055), (1.1, 0.045)):
            self._run(1.96, low, 1.7, thick)
        self._pipe(2.22, 0.045)
        self._run(3.75, 1.95, 1.15, 0.045)
        self._put(4.9, 1.85, 0.24, 0.26, 0.14, "#5d5854", 0.35)
        self._vent(3.6, 2.6, 1.1, 1.2)
        self._run(4.7, 3.1, 2.7, 0.07)
        self._run(5.0, 1.6, 2.4, 0.05)
        self._run(5.0, 1.45, 2.4, 0.04)
        self._duct(7.0)
        self._cooler(7.2, -0.02, 1.5, 2.1)
        self._pipe(6.6, 0.09, self.rust, bare=0.1)
        self._put(5.9, 2.0, 0.3, 0.45, 0.16, self.rust, 0.2)
        for at in np.linspace(9.6, self.length - 2, 15):
            at += rng.uniform(-1.1, 1.1)
            thick = rng.uniform(0.05, 0.16)
            self._pipe(at, thick, rng.choice([self.rust, "#454240", "#5a5551"]), off=0.04)
            if rng.random() < 0.7:
                self._run(at + 0.3, rng.choice([0.8, 1.9, 2.8, 3.5]), 2.4, 0.09)
            if rng.random() < 0.6:
                low = rng.choice([0.0, 1.6, 2.6, 3.8])
                self._put(at + 0.8, low, 0.9, rng.uniform(0.5, 0.9), rng.uniform(0.3, 0.55),
                          rng.choice(["#525252", "#38373a", self.rust]), 0.2)  # fmt: skip
            if rng.random() < 0.4:
                self._window(at + 1.2, rng.choice([1.6, 4.0]), 1.0, 1.2)

    def _street(self) -> Box:
        """The sunlit house at the end, nearly white, with a balcony on every floor."""
        rng, shade = self._rng, mix_color(self.glow, "#8b9db4", 0.3)
        deep = mix_color(self.glow, "#6f8099", 0.5)

        def dress(name, w, h):
            if name != "front":
                return ()
            tall, niches, panes, rails, posts = 2.9, [], [], [], []
            for floor in range(int(h / tall)):
                y, x = floor * tall, rng.uniform(-3, 0)
                while x < w:
                    wide = rng.uniform(2.4, 4.6)
                    niches.append((x + 0.35, y + 1.1, wide - 0.5, 1.45))
                    at = x + rng.uniform(0.5, 0.45 * wide)
                    panes.append((at, y + 1.1, rng.uniform(0.7, 1.2), 1.2))
                    posts += [(x + 0.35 + k * 0.16, y + 0.95, 0.03, 0.35)
                              for k in range(int(wide / 0.16) - 2)]  # fmt: skip
                    x += wide
                rails.append((0, y + 1.28, w, 0.05))
            return [
                plate(0, 0, w, h, fill=self.glow),
                plates(niches, fill=shade),
                plates(panes, fill=deep),
                plates(posts, fill=self.glow),
                plates(rails, fill=self.glow),
            ]

        return Box(-30, -_EYES, self.length + 10, 63, 36, 4, dress)

    def _stretch(self, near: float, long: float, out: float):
        tone = mix_color(self.fill, self._rng.choice(["#24262b", "#352f2c", "#2b2b31"]), 0.5)

        def dress(name, w, h):
            if name == "front":
                return [plate(0, 0, w, h, fill=mix_color(self._far(tone, near), "#0a0a12", 0.5))]
            if name != "right":
                return ()
            seams = [(0, y, w, 0.02) for y in np.arange(1.45, h, 1.7)]
            detail = int(np.clip(520 / near, 40, 170))
            tone_, under = self._far(tone, near + long / 2), self._far("#5c5450", near)
            wall = worn(w, h, tone_, under, 0.02, 0.6, self._next(), detail,
                        lambda x, y: 0.62 + 0.3 * np.clip(y * 3, 0, 1) + 0.12 * x)  # fmt: skip
            return [wall, plates(seams, fill="#0a0a1266")]

        box = Box(-self.gap - 6 + out, -_EYES, near, 6, 26 if near > 6 else 8, long, dress)
        box.near = near + long + 0.5  # Everything on it is drawn over it.
        self.build(box)

    def _window(self, near: float, low: float, long: float, high: float):
        glass = self._far("#141826", near)

        def bars(name, w, h):
            if name != "right":
                return []
            edge = 0.07
            inner = plate(edge, edge, w - 2 * edge, h - 2 * edge, fill=glass)
            posts = [(w * k, edge, 0.02, h - 2 * edge) for k in (0.36, 0.66)]
            return [inner, plates(posts, fill="#0d0f18"),
                    plate(edge, h - 2.4 * edge, w - 2 * edge, 1.4 * edge,
                          fill="#05060c99")]  # fmt: skip

        self._put(near, low, long, high, 0.12, self.rust, 0.3, "#1c1614", marks=bars)

    def _vent(self, near: float, low: float, long: float, high: float):
        """A rusty cage around a fan, with a fine grille."""

        def grille(name, w, h):
            if name != "right":
                return []
            rows = [(0.06, y, w - 0.12, 0.012) for y in np.arange(0.08, h - 0.06, 0.034)]
            posts = [(x, 0.06, 0.012, h - 0.12) for x in np.arange(0.06, w - 0.04, 0.12)]
            return [plate(0.05, 0.05, w - 0.1, h - 0.1, fill="#17161ccc"),
                    plates(rows, fill=self._far("#5b4f4d", near)),
                    plates(posts, fill=self._far("#443936", near))]  # fmt: skip

        self._put(near, low, long, high, 0.42, "#54484a", 0.45, marks=grille)

    def _duct(self, near: float):
        """A wide round duct that comes down the wall and turns into it."""
        for k, (low, high, out) in enumerate(
            ((3.25, 6, 0.5), (3.1, 0.18, 0.44), (2.98, 0.14, 0.3))
        ):
            self._put(near + 0.04 * k, low, 0.62 - 0.08 * k, high, out, "#4c4d4a", 0.12,
                      round_=True)  # fmt: skip
        self._put(near - 0.02, 3.8, 0.66, 0.05, 0.53, "#3f3e3c", 0.3, round_=True)

    def _cooler(self, near: float, low: float, long: float, high: float):
        def marks(name, w, h):
            if name == "front":
                rows = [(0.08, y, w - 0.16, 0.03) for y in np.arange(0.12, h - 0.1, 0.065)]
                return [plates(rows, fill="#0d0e14")]
            if name != "right":
                return []
            rings = []
            for y in (0.27, 0.74):
                for r, tone in ((0.38, "#2a2b30"), (0.35, "#55565a"), (0.1, "#2a2b30")):
                    ring = Path.ellipse(2 * r, 2 * r, (w / 2, y * h))
                    rings.append(Shape(ring, fill=self._far(tone, near)))
            return rings

        self._put(near, low, long, high, 0.5, "#4a4a4b", 0.12, marks=marks)
