"""A ready-made anime character, drawn from the waist up and posed by numbers.

The head works like a Live2D model. Every feature is a set of points on a rounded head, and
``turn`` and ``nod`` move those points by how far forward they sit, so the face appears to turn.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

import numpy as np

from .cel import Cel, Group, Shape
from .color import Gradient, color, mix_color
from .geometry import Corner, Path
from .rig import Rig
from .style import Face

C = Corner


@dataclass(frozen=True)
class Design:
    """The look of a character. Colours take anything :func:`~animanim.color.color` accepts."""

    hair: str = "#5b4a8a"
    eyes: str = "#3f8fd6"
    skin: str = "#ffe6d8"
    top: str = "#f7f7fb"
    collar: str = "#34406e"
    scarf: str = "#e0475a"
    hair_style: str = "long"  # "long", "short", "messy" or "loose"
    outfit: str = "sailor"  # "sailor" or "shirt", with the scarf colour used for its tie
    ahoge: bool = True  # the lock that stands up on top of the head
    line: str = "#3a2436"
    #: Proportions for this character, instead of the ones in the art style.
    face: Face | None = None

    def __post_init__(self):
        if self.hair_style not in _BANGS:
            raise ValueError(
                f"unknown hair style {self.hair_style!r}, use one of {', '.join(_BANGS)}"
            )
        if self.outfit not in ("sailor", "shirt"):
            raise ValueError(f"unknown outfit {self.outfit!r}, use 'sailor' or 'shirt'")

    def but(self, **changes) -> Design:
        """The same design with some changes."""
        return replace(self, **changes)


EXPRESSIONS: dict[str, dict[str, float]] = {
    "neutral": {},
    "happy": {"smile": 1, "eye_open": 0.92, "brow_height": 0.25, "blush": 0.5},
    "joy": {"smile": 1, "eye_open": 0, "eye_smile": 1, "mouth_open": 0.75, "brow_height": 0.5,
            "blush": 0.8},
    "surprised": {"eye_open": 1.18, "iris_size": 0.78, "mouth_open": 0.55, "mouth_width": 0.55,
                  "brow_height": 1},
    "angry": {"smile": -0.8, "eye_open": 0.8, "brow_angle": 1, "brow_height": -0.5},
    "sad": {"smile": -0.7, "eye_open": 0.72, "brow_angle": -1, "gaze_y": -0.35},
    "determined": {"smile": 0.35, "eye_open": 0.84, "brow_angle": 0.7, "brow_height": -0.3},
    "shy": {"smile": 0.3, "eye_open": 0.7, "brow_angle": -0.6, "gaze_x": 0.6, "gaze_y": -0.4,
            "mouth_width": 0.6, "blush": 1},
}  # fmt: skip

#: The parameters that an expression controls, and so resets.
FACE = {
    "eye_open": 1, "eye_smile": 0, "iris_size": 1, "gaze_x": 0, "gaze_y": 0, "brow_angle": 0,
    "brow_height": 0, "smile": 0.25, "mouth_open": 0, "mouth_width": 1, "blush": 0.25,
}  # fmt: skip


class Character(Rig):
    """An anime character. Animate it with ``express``, ``look``, ``set`` and any cel method::

        self.play(hero.animate.express("happy").look(0.5, 0))
        self.play(Talk(hero, "Good morning!"))

    The origin is the middle of the face. The figure is about 6 units tall.
    """

    params = {
        **FACE,
        "turn": 0,  # -1 to 1, the head turning to the left or right of the screen
        "nod": 0,  # -1 to 1, looking down or up
        "tilt": 0,  # the head leaning, in radians
        "blink": 0,  # 1 closes the eyes whatever the expression is
        "talk": 0,  # how open the mouth is while speaking, on top of the expression
        "talk_width": 0,  # makes the speaking mouth narrower or wider
        "hair_sway": 0,  # the tips of the hair blown to the left or right
        "cast": 0,  # -1 to 1, a shadow falling across the figure from the left or right
        "breath": 0,  # 1 at the top of a breath
        "idle_blink": 0,  # used by ``idle``, so it does not disturb ``blink``
    }

    def __init__(self, design: Design | None = None, **kwargs):
        super().__init__(**kwargs)
        self.design = d = design or Design()
        self.face = d.face or Face()
        self.line = color(d.line)
        self.skin = color(d.skin)
        self.skin_shade = mix_color(d.skin, "#e58f94", 0.42)
        self.hair = color(d.hair)
        self.hair_shade = mix_color(d.hair, "#1c1440", 0.38)
        self.hair_light = mix_color(d.hair, "#ffffff", 0.42)
        self.body, self.back_hair, self.head = Group(), Group(), Group()
        self.head.set_pivot(0, -1.1)
        self.back_hair.set_pivot(0, -1.1)
        self.attach(self.back_hair, self.body, self.head)

    # Acting

    def express(self, name: str, **changes: float) -> Character:
        """Take on an expression from ``EXPRESSIONS``, with any parameters overridden."""
        if name not in EXPRESSIONS:
            raise ValueError(f"unknown expression {name!r}. Known: {', '.join(EXPRESSIONS)}")
        return self.set(**{**FACE, **EXPRESSIONS[name], **changes})

    def look(self, x: float = 0, y: float = 0) -> Character:
        """Face a direction, each axis from -1 to 1. The eyes lead and the head follows."""
        return self.set(turn=x * 0.8, nod=y * 0.7, gaze_x=x * 0.7, gaze_y=y * 0.6)

    def idle(self, wind: float = 0.3, seed: int = 0) -> Character:
        """Keep the character alive: breathing, blinking now and then, hair moving in the wind.

        The hair also lags behind when the character moves sideways.
        """
        rng = random.Random(seed)
        state = {
            "time": rng.uniform(0, 3), "blink_at": rng.uniform(1.5, 3),
            "x": float(self.pos[0]), "swing": 0.0, "speed": 0.0,
        }  # fmt: skip

        def live(hero: Character, dt: float) -> None:
            state["time"] += dt
            t = state["time"]
            hero.breath = 0.5 - 0.5 * math.cos(t * 1.9)
            # A spring pulls the hair back to rest, and moving the body drags it behind.
            step = float(hero.pos[0]) - state["x"]
            state["x"] += step
            state["speed"] += (-60 * state["swing"] - 7 * state["speed"]) * dt - step * 1.2
            state["swing"] += state["speed"] * dt
            breeze = wind * (0.55 * math.sin(t * 1.7) + 0.3 * math.sin(t * 2.9 + 1) + 0.35)
            hero.hair_sway = breeze + max(-1.5, min(1.5, state["swing"] * 4))
            since = t - state["blink_at"]
            hero.idle_blink = max(0.0, 1 - abs(since - 0.12) / 0.12) if since > 0 else 0.0
            if since > 0.3:
                state["blink_at"] = t + rng.uniform(1.8, 4.5)

        self.add_updater(live, on=2)
        return self

    # Drawing

    def pose(self, style):
        self.face = self.design.face or style.face
        self.head.scaling = self.back_hair.scaling = np.full(2, self.face.head)
        for part in (self.back_hair, self.body, self.head):
            part.detach(*part.children)
        self.back_hair.rotation = self.head.rotation = self.tilt
        self.body.pos = np.array([0, self.breath * 0.025])
        self.head.pos = self.back_hair.pos = np.array([0, self.breath * 0.035])
        self._pose_back_hair()
        self._pose_body()
        self._pose_head()
        for part in (self.back_hair, self.body, self.head):
            part.isolated = self.cast != 0
            if self.cast:
                part.attach(self._cast_shadow())

    def _cast_shadow(self) -> Shape:
        """One large shadow, whose edge follows the planes of the face."""
        side = 1 if self.cast > 0 else -1
        edge = 1.75 - 3.5 * min(abs(self.cast), 1)
        points = [C(edge + 0.3, 2.2), (edge + 0.12, 0.9), (edge - 0.06, 0.2), (edge + 0.1, -0.3),
                  C(edge - 0.1, -0.62), (edge + 0.12, -0.95), (edge + 0.3, -1.6), C(edge, -6),
                  C(9, -6), C(9, 2.2)]  # fmt: skip
        return Shape(Path.smooth(_side(points, side), closed=True), fill="black", role="cast", z=99)

    def _on_head(self, points, depth: float = 1.0) -> list:
        """Turn points drawn facing forwards by the head's angles, keeping corners sharp."""
        yaw, pitch = self.turn * 0.38, self.nod * 0.3
        out = []
        for p in points:
            x, y = p
            z = math.sqrt(max(1.5 - x * x, 0.05)) * depth
            x = x * math.cos(yaw) + z * math.sin(yaw)
            y = y * math.cos(pitch) + z * math.sin(pitch)
            out.append(Corner(x, y) if isinstance(p, Corner) else (x, y))
        return out

    def _lower(self, y: float) -> float:
        """Stretch the face below the eyes, for a longer or shorter chin."""
        return y if y > -0.1 else -0.1 + (y + 0.1) * self.face.chin

    def _blow(self, points, root: float, reach: float = 1.0) -> list:
        """Bend points sideways, more the further they hang below ``root``."""
        out = []
        for p in points:
            drop = max(root - p[1], 0) / 3
            x = p[0] + self.hair_sway * reach * drop**1.5 * 0.7
            y = p[1] + abs(self.hair_sway) * reach * drop**2 * 0.08
            out.append(Corner(x, y) if isinstance(p, Corner) else (x, y))
        return out

    def _ink(self, points, width: float, taper: str = "both", stroke=None) -> Shape:
        stroke = self.line if stroke is None else stroke
        return Shape(Path.smooth(points), stroke=stroke, stroke_width=width, taper=taper)

    def _pose_back_hair(self):
        shape = _BACK_HAIR[self.design.hair_style]
        points = self._blow(self._on_head(_mirrored(shape), -0.25), 0.2)
        inner = [(x * 0.8, y + 0.12) for x, y in points]
        shade = Shape(Path.smooth(inner, closed=True), fill=self.hair_shade, role="shade")
        self.back_hair.attach(
            Shape(
                Path.smooth(points, closed=True),
                shade,
                fill=mix_color(self.hair, self.hair_shade, 0.35),
                stroke=self.line,
                stroke_width=0.035,
                clip=True,
            )
        )

    def _pose_body(self):
        d, ink = self.design, 0.035
        shade = mix_color(d.top, "#8a86c4", 0.35)
        low = -2.05 if d.outfit == "shirt" else -2.35
        neck = Shape(
            Path.smooth([C(-0.3, -0.8), (-0.29, -1.35), C(-0.62, -1.75), C(0, low),
                         C(0.62, -1.75), (0.29, -1.35), C(0.3, -0.8)], closed=True),
            Shape(
                Path.smooth([C(-0.6, -0.8), C(-0.5, -1.38), (self.turn * 0.2, -1.62),
                             C(0.5, -1.28), C(0.6, -0.8)], closed=True),
                fill=self.skin_shade,
                role="shade",
            ),
            fill=self.skin, stroke=self.line, stroke_width=ink, clip=True,
        )  # fmt: skip
        # Sleeves go behind the torso.
        for side in (-1, 1):
            arm = [(1.02, -1.86), (1.42, -2.12), (1.62, -2.8), (1.72, -3.7), C(1.74, -5.2),
                   C(1.12, -5.2), (1.1, -3.6), C(1.0, -2.7)]  # fmt: skip
            fold = [C(1.0, -2.6), (1.24, -3.3), (1.3, -4.2), C(1.34, -5.3), C(0.9, -5.3)]
            self.body.attach(
                Shape(
                    Path.smooth(_side(arm, side), closed=True),
                    Shape(Path.smooth(_side(fold, side), closed=True), fill=shade, role="shade"),
                    fill=d.top,
                    stroke=self.line,
                    stroke_width=ink,
                    clip=True,
                )  # fmt: skip
            )
        torso = _mirrored([C(0, -1.7), C(0.5, -1.68), (0.92, -1.84), C(1.12, -2.05), (1.06, -2.9),
                           (0.93, -3.7), (0.98, -4.5), C(1.06, -5.2), C(0, -5.2)])  # fmt: skip
        flank = [C(1.1, -2.5), (0.86, -2.95), (0.72, -3.6), (0.76, -4.4), C(0.7, -5.3),
                 C(1.3, -5.3)]  # fmt: skip
        under_bow = [C(-0.5, -3.0), (-0.42, -3.3), (0, -3.42), (0.42, -3.3), C(0.5, -3.0)]
        bow_shadow = Shape(Path.smooth(under_bow, closed=True), fill=shade, role="shade")
        self.body.attach(
            Shape(
                Path.smooth(torso, closed=True),
                Shape(Path.smooth(flank, closed=True), fill=shade, role="shade"),
                *([] if d.outfit == "shirt" else [bow_shadow]),
                fill=d.top,
                clip=True,
            ),
            neck,
        )
        for side in (-1, 1):  # The line starts at the armpit, so the shoulder stays smooth.
            seam = [(1.1, -2.5), (1.05, -2.95), (0.93, -3.7), (0.98, -4.5), (1.06, -5.4)]
            self.body.attach(self._ink(_side(seam, side), ink * 1.2, "start"))
        if d.outfit == "shirt":
            self._pose_shirt(ink)
        else:
            self._pose_sailor(ink)

    def _pose_shirt(self, ink: float):
        """A collared shirt with a narrow tie, and a few folds."""
        d = self.design
        shade = mix_color(d.top, "#8a86c4", 0.35)
        blade = [C(-0.08, -2.2), C(0.08, -2.2), C(0.2, -4.4), C(0, -4.66), C(-0.2, -4.4)]
        knot = [C(-0.14, -1.94), C(0.14, -1.94), C(0.08, -2.24), C(-0.08, -2.24)]
        shadow = [C(-0.02, -2.2), C(0.2, -2.3), C(0.32, -4.4), C(0.1, -4.7)]
        line = {"stroke": self.line, "stroke_width": ink}
        self.body.attach(
            Shape(Path.smooth(shadow, closed=True), fill=shade, role="shade"),
            Shape(Path.smooth(blade, closed=True), fill=d.scarf, **line),
            Shape(Path.smooth(knot, closed=True), fill=d.scarf, **line),
        )
        for side in (-1, 1):
            flap = [C(0.3, -1.36), (0.46, -1.42), C(0.64, -1.62), C(0.6, -2.34), C(0.02, -1.98)]
            self.body.attach(Shape(Path.smooth(_side(flap, side), closed=True), fill=d.top, **line))
            for fold in ([(1.0, -2.62), (0.82, -2.72), (0.7, -2.9)], [(0.98, -2.9), (0.84, -3.06)],
                         [(1.66, -3.5), (1.5, -3.56), (1.38, -3.7)]):  # fmt: skip
                self.body.attach(self._ink(_side(fold, side), ink * 0.9, "end"))
        self.body.attach(self._ink([(0.34, -2.6), (0.36, -3.6), (0.34, -5.3)], ink * 0.8))

    def _pose_sailor(self, ink: float):
        """A sailor collar with a stripe, and a scarf tied at the front."""
        d = self.design
        for side in (-1, 1):
            collar = [C(0.36, -1.5), (0.72, -1.7), C(1.12, -1.98), (1.0, -2.3), C(0.88, -2.52),
                      (0.45, -2.62), C(0, -2.95), C(0.34, -2.1)]  # fmt: skip
            stripe = [C(1.02, -1.98), (0.9, -2.24), C(0.8, -2.4), (0.4, -2.5), C(0.05, -2.78)]
            self.body.attach(
                Shape(
                    Path.smooth(_side(collar, side), closed=True),
                    Shape(
                        Path.smooth(_side(stripe, side)),
                        stroke=d.top,
                        stroke_width=0.045,
                        inked=False,
                    ),
                    fill=d.collar,
                    stroke=self.line,
                    stroke_width=ink,
                    clip=True,
                )  # fmt: skip
            )
        scarf_shade = mix_color(d.scarf, "#4a1040", 0.35)
        flutter = self.hair_sway * 0.1
        for side in (-1, 1):
            tail = [C(0.02, -2.9), (0.26, -3.15), C(0.46 + flutter * side, -3.72),
                    C(0.24 + flutter * side, -3.66), C(0.1 + flutter * side, -3.8),
                    (0.06, -3.3)]  # fmt: skip
            wing = [C(0, -2.86), (0.3, -2.66), C(0.62, -2.72), (0.6, -2.98), C(0.5, -3.14),
                    (0.25, -3.06)]  # fmt: skip
            fold = [C(0, -2.9), (0.3, -2.92), C(0.5, -3.2), C(0.2, -3.2)]
            self.body.attach(
                Shape(Path.smooth(_side(tail, side), closed=True), fill=scarf_shade,
                      stroke=self.line, stroke_width=ink),
                Shape(Path.smooth(_side(wing, side), closed=True),
                      Shape(Path.smooth(_side(fold, side), closed=True), fill=scarf_shade,
                            role="shade"),
                      fill=d.scarf, stroke=self.line, stroke_width=ink, clip=True),
            )  # fmt: skip
        knot = Path.rect(0.26, 0.3, 0.09)
        self.body.attach(
            Shape(knot, fill=d.scarf, stroke=self.line, stroke_width=ink).place(0, -2.9)
        )

    def _pose_head(self):
        head, on = self.head, self._on_head
        for side in (-1, 1):
            ear = [(0.93, 0.12), (1.1, 0.14), (1.1, -0.14), (0.95, -0.34)]
            head.attach(
                Shape(Path.smooth(on(_side(ear, side), 0), closed=True), fill=self.skin,
                      stroke=self.line, stroke_width=0.03)
            )  # fmt: skip
        outline = [(0, 1.25), (0.72, 1.0), (1.0, 0.4), (0.97, -0.1), (0.88, -0.5),
                   (0.54, -0.93), (0.2, -1.17), (0, -1.22)]  # fmt: skip
        outline = [(x * (self.face.jaw if y < -0.05 else 1), self._lower(y)) for x, y in outline]
        face = Shape(
            Path.smooth(on(_mirrored(outline), 0.22), closed=True),
            fill=self.skin, stroke=self.line, stroke_width=0.035, clip=True,
        )  # fmt: skip
        bangs = [self._blow(on(lock, 0.75), 0.6, 0.8) for lock in _BANGS[self.design.hair_style]]
        for lock in bangs:  # The fringe casts a shadow on the forehead.
            fallen = [type(p)(x * 0.98, y - 0.11) if isinstance(p, C) else (x * 0.98, y - 0.11)
                      for p in lock for x, y in [p]]  # fmt: skip
            face.attach(Shape(Path.smooth(fallen, closed=True), fill=self.skin_shade, role="shade"))
        for side in (-1, 1):
            face.attach(self._blush(side).set_opacity(np.clip(self.blush, 0, 1) * 0.6))
        head.attach(face)
        self._pose_nose()
        self._pose_mouth()
        eyes = Group()
        head.attach(eyes)
        self._pose_front_hair(bangs)
        for side in (-1, 1):  # Lashes and brows show through the fringe, as is usual in anime.
            self._pose_eye(eyes, side)
            self._pose_brow(side)

    def _blush(self, side: int) -> Cel:
        on, y = self._on_head, self._lower(-0.58)
        if not self.face.blush_lines:
            cheek = Path.smooth(on(_circle(0.58 * side, y, 0.2, 0.09)), closed=True)
            return Shape(cheek, fill="#ff7d8c").set_blur(0.05)
        ticks = Group()
        for i in range(5):
            x = (0.42 + 0.065 * i) * side
            tick = self._ink(
                on([(x + 0.02, y + 0.07), (x - 0.02, y - 0.05)]), 0.024, stroke="#ee5f6e"
            )
            tick.inked = False
            ticks.attach(tick)
        return ticks

    def _pose_nose(self):
        size, y = self.face.nose, self._lower(-0.53)
        ink = mix_color(self.line, "red", 0.3)
        if self.face.nostrils:
            marks = [[(side * 0.04, -0.02), (side * 0.085, 0.012)] for side in (-1, 1)]
        else:
            marks = [[(0.0, 0.03), (0.03, -0.015), (0.012, -0.04)]]
        for mark in marks:
            points = self._on_head([(x * size, y + dy * size) for x, dy in mark], 1.12)
            self.head.attach(self._ink(points, 0.028 * min(size, 1), stroke=ink))

    def _pose_eye(self, eyes: Group, side: int):
        on, face = self._on_head, self.face
        cx, cy = 0.47 * face.eye_spacing, -0.21 + face.eye_level
        openness = max(self.eye_open, 0) * (1 - np.clip(self.blink, 0, 1))
        openness *= 1 - np.clip(self.idle_blink, 0, 1)
        # The lids meet on a line that sags, or arches when the eyes smile.
        bend = -0.07 + 0.2 * np.clip(self.eye_smile, 0, 1)
        across = [-0.23, -0.15, 0.0, 0.14, 0.25]
        # An angry lid drops at the inner corner, and a sad one at the outer corner.
        slant = 0.09 * np.clip(self.brow_angle, -1, 1)
        top = [-0.02 - slant * 0.4, 0.18 - slant, 0.29 - abs(slant) * 0.5, 0.24 + slant * 0.6,
               0.05 + slant * 0.3]  # fmt: skip
        bottom = [-0.1, -0.24, -0.29, -0.25, -0.1]
        shut = [-0.12, -0.12 + bend * 0.65, -0.12 + bend, -0.12 + bend * 0.7, -0.08]
        lid = [s + (t - s) * openness for s, t in zip(shut, top, strict=True)]
        low = [s + (b - s) * min(openness * 1.6, 1) for s, b in zip(shut, bottom, strict=True)]

        def line(heights):
            return on([((cx + x * face.eye_width) * side, cy + y * face.eye_height)
                       for x, y in zip(across, heights, strict=True)])  # fmt: skip

        upper, lower = line(lid), line(low)
        if openness > 0.06:
            ring = [C(*upper[0]), *upper[1:-1], C(*upper[-1]), *reversed(lower[1:-1])]
            white = Shape(Path.smooth(ring, closed=True), fill="#fffdfb", clip=True)
            self._pose_iris(white, side, cx, cy)
            shadow = [(x, y - 0.075 * face.eye_height) for x, y in upper]
            cast = [C(*p) for p in reversed([(x, y + 0.2) for x, y in upper])]
            white.attach(Shape(Path.smooth([C(*shadow[0]), *shadow[1:-1], C(*shadow[-1]), *cast],
                                           closed=True), fill="#5a4a7a59"))  # fmt: skip
            eyes.attach(white, self._ink(lower[1:], 0.026))
            crease = [(x, y + 0.04 + 0.09 * face.eye_height) for x, y in upper[1:]]
            eyes.attach(self._ink(crease, 0.02, stroke=mix_color(self.line, self.skin, 0.3)))
        # The upper lash is the heaviest line in the face, and flicks out at the corner.
        x, y = upper[-1]
        lift = 0.02 + 0.05 * min(openness, 1) - 0.05 * self.eye_smile
        flick = (x + 0.075 * side, y + lift)
        weight = (0.055 + 0.035 * min(openness, 1)) * face.lashes
        self.head.attach(Shape(self._lash(upper, flick, weight), fill=self.line, role="ink"))

    def _lash(self, upper, tip, weight) -> Path:
        """A crescent along the lid, thin at the inner corner and thick towards the outer one."""
        rise = [0, 0.6, 0.9, 1.0]
        above = [(x, y + weight * r) for (x, y), r in zip(upper[:-1], rise, strict=True)]
        return Path.smooth(
            [C(*upper[0]), *above[1:], C(*tip), C(upper[-1][0], upper[-1][1] - weight * 0.4),
             *reversed(upper[1:-1])],
            closed=True,
        )  # fmt: skip

    def _pose_iris(self, white: Shape, side: int, cx: float, cy: float):
        on, face, eyes = self._on_head, self.face, self.design.eyes
        size = self.iris_size * face.iris
        x = cx * side - 0.01 * side + self.gaze_x * 0.09
        y = cy + self.gaze_y * 0.09
        w, h = 0.165 * size * face.eye_width, 0.255 * size * face.eye_height

        def oval(dx, dy, rx, ry, **kwargs):
            return Shape(Path.smooth(on(_circle(x + dx, y + dy, rx, ry)), closed=True), **kwargs)

        (gx, gy) = on([(x, y)])[0]
        dark = mix_color(eyes, "#160d33", 0.62)
        glow = mix_color(eyes, "#f4ffff", 0.55)
        shine = Gradient([dark, eyes, glow], (gx, gy + h * 0.8), (gx, gy - h), stops=[0, 0.5, 1])
        white.attach(
            oval(0, 0, w, h, fill=shine, stroke=mix_color(eyes, "#120a28", 0.75),
                 stroke_width=0.026),
            oval(0, 0.01, w * 0.45, h * 0.45, fill=mix_color(eyes, "#0c0620", 0.82),
                 role="ink"),
            oval(0, -h * 0.66, w * 0.55, h * 0.17, fill=mix_color(glow, "white", 0.4)),
        )  # fmt: skip
        # Highlights stay on the same side of both eyes, because they share one light.
        if face.glint > 0:
            g = face.glint
            white.attach(
                oval(-w * 0.42, h * 0.42, w * 0.36 * g, h * 0.27 * g, fill="white", z=1),
                oval(w * 0.45, -h * 0.38, w * 0.17 * g, h * 0.13 * g, fill="white", z=1),
            )

    def _pose_brow(self, side: int):
        lift = self.brow_height * 0.1
        slope = self.brow_angle * 0.12
        points = [(0.22, 0.24 - slope), (0.46, 0.32 - slope * 0.1), (0.72, 0.24 + slope * 0.7)]
        spread = self.face.eye_spacing
        lift += self.face.eye_level + self.face.brow_level + 0.3 * (self.face.eye_height - 1)
        points = [(x * spread * side, y + lift) for x, y in points]
        ink = mix_color(self.hair_shade, self.line, 0.75)
        self.head.attach(self._ink(self._on_head(points), 0.055 * self.face.brows, stroke=ink))

    def _pose_mouth(self):
        on = self._on_head
        gape = max(self.mouth_open, 0) + max(self.talk, 0) * 0.75
        width = 0.2 * self.mouth_width * (1 + self.talk_width * max(self.talk, 0))
        width *= self.face.mouth
        y, curl = self._lower(-0.82), self.smile * 0.055 * self.face.mouth
        if gape < 0.06:
            points = [(-width, y + curl), (0, y - curl * 0.8), (width, y + curl)]
            self.head.attach(self._ink(on(points), 0.034))
            return
        gape = min(gape, 1.2)
        top = [C(-width, y + curl + 0.02), (0, y - curl * 0.1 + 0.03), C(width, y + curl + 0.02)]
        gape *= self.face.mouth
        drop = y - 0.25 * gape
        bottom = [
            (width * 0.68, drop + 0.07 * gape),
            (0, drop),
            (-width * 0.68, drop + 0.07 * gape),
        ]
        tongue = _circle(0, drop, width * 0.62, 0.11 * gape)
        teeth = [C(-width, y + 0.12), C(-width * 0.8, y - 0.005), (0, y - 0.022),
                 C(width * 0.8, y - 0.005), C(width, y + 0.12)]  # fmt: skip
        inside = Shape(
            Path.smooth(on([*top, *bottom]), closed=True),
            Shape(Path.smooth(on(tongue), closed=True), fill="#f0828a"),
            fill="#8c2f43", stroke=self.line, stroke_width=0.024, clip=True,
        )  # fmt: skip
        if gape > 0.35 and width > 0.12:
            inside.attach(Shape(Path.smooth(on(teeth), closed=True), fill="white"))
        self.head.attach(inside)

    def _pose_front_hair(self, bangs):
        on, style = self._on_head, self.design.hair_style
        ink = {"stroke": self.line, "stroke_width": 0.032}
        for side in (-1, 1):
            lock = self._blow(on(_side(_SIDE_LOCK[style], side), 0.35), 0.4)
            inner = [type(p)(p[0] + 0.13 * side, p[1]) if isinstance(p, C)
                     else (p[0] + 0.13 * side, p[1]) for p in lock]  # fmt: skip
            self.head.attach(
                Shape(Path.smooth(lock, closed=True),
                      Shape(Path.smooth(inner, closed=True), fill=self.hair_shade, role="shade"),
                      fill=self.hair, clip=True, **ink)
            )  # fmt: skip
        # The crown is one shape, so the locks join it without a seam.
        crown = Shape(
            Path.smooth(on(_mirrored(_CROWN[style]), 0.45), closed=True), fill=self.hair, **ink
        )
        self.head.attach(crown)
        for lock in bangs:
            self.head.attach(Shape(Path.smooth(lock, closed=True), fill=self.hair))
            # The lines fade out towards the roots, so the locks grow out of the crown.
            tip = next(i for i, p in enumerate(lock[1:], 1) if isinstance(p, C))
            for edge in (lock[: tip + 1], lock[: tip - 1 : -1]):
                self.head.attach(self._ink(edge, 0.042, "start"))
        # A band of light around the crown.
        for start, end in ((-0.78, -0.42), (-0.34, 0.1), (0.18, 0.4), (0.5, 0.8)):
            mid = (start + end) / 2

            def height(x):
                return 0.98 - 0.36 * x * x

            band = [C(start, height(start)), (mid, height(mid) + 0.055), C(end, height(end)),
                    (mid, height(mid) - 0.075)]  # fmt: skip
            band = Path.smooth(on(band, 0.7), closed=True)
            self.head.attach(Shape(band, fill=self.hair_light, role="light"))
        for strand in _STRANDS[style]:
            self.head.attach(self._ink(self._blow(on(strand, 0.5), 0.6), 0.024))
        if not self.design.ahoge:
            return
        ahoge = [C(-0.02, 1.36), (0.02, 1.66), C(0.36 + self.hair_sway * 0.12, 1.74),
                 (0.14, 1.6), C(0.1, 1.36)]  # fmt: skip
        self.head.attach(
            Shape(Path.smooth(on(ahoge, 0.1), closed=True), fill=self.hair, z=-1, **ink)
        )


def _side(points, side: int) -> list:
    """Points drawn for the right of the screen, mirrored when ``side`` is -1."""
    return [C(p[0] * side, p[1]) if isinstance(p, C) else (p[0] * side, p[1]) for p in points]


def _mirrored(half) -> list:
    """Close a half outline that runs down from the centre line at the top to the bottom."""
    inner = half[1:-1] if half[-1][0] == 0 else half[1:]
    return [*half, *reversed(_side(inner, -1))]


def _circle(x: float, y: float, rx: float, ry: float, count: int = 8) -> list:
    angles = [2 * math.pi * i / count for i in range(count)]
    return [(x + rx * math.cos(a), y + ry * math.sin(a)) for a in angles]


# Hair, drawn facing forwards. Half outlines run from the top to the bottom.

_CROWN = {
    "loose": [(0, 1.42), (0.62, 1.3), (1.04, 0.86), (1.16, 0.3), C(1.1, -0.1), (0.94, 0.3),
              (0.7, 0.72), (0, 0.8)],
    "messy": [(0, 1.44), C(0.16, 1.62), (0.34, 1.46), C(0.66, 1.42), (0.8, 1.2), C(1.2, 1.06),
              (1.02, 0.84), C(1.36, 0.56), (1.12, 0.46), C(1.36, 0.12), (1.1, 0.16),
              C(1.22, -0.24), (0.98, 0.2), (0.7, 0.72), (0, 0.8)],
    "long": [(0, 1.46), (0.62, 1.3), (1.06, 0.82), (1.17, 0.25), C(1.1, -0.1), (0.98, 0.3),
             (0.7, 0.72), (0, 0.8)],
    "short": [(0, 1.46), C(0.3, 1.5), (0.62, 1.32), C(0.96, 1.24), (1.08, 0.86), C(1.3, 0.62),
              (1.17, 0.3), C(1.2, -0.05), (0.98, 0.3), (0.7, 0.72), (0, 0.8)],
}  # fmt: skip

_BACK_HAIR = {
    "loose": [(0, 1.38), (0.8, 1.12), (1.12, 0.4), (1.12, -0.4), C(1.16, -1.1), (0.96, -0.86),
              C(0.84, -1.24), (0.4, -1.0), (0, -1.05)],
    "messy": [(0, 1.35), (0.8, 1.1), (1.08, 0.4), (1.06, -0.3), C(1.2, -0.72), (1.0, -0.6),
              C(1.0, -1.0), (0.82, -0.84), C(0.74, -1.2), (0.4, -1.0), (0, -1.05)],
    "long": [(0, 1.4), (0.8, 1.15), (1.18, 0.4), (1.24, -0.6), (1.34, -1.7), (1.5, -2.7),
             C(1.66, -3.5), (1.3, -3.2), C(1.12, -3.75), (0.9, -3.3), C(0.55, -3.7), (0.3, -3.3),
             (0, -3.4)],
    "short": [(0, 1.4), (0.8, 1.15), (1.16, 0.4), C(1.34, -0.3), (1.1, -0.42), C(1.18, -0.95),
              (0.85, -0.9), C(0.72, -1.3), (0.4, -1.1), (0, -1.2)],
}  # fmt: skip

_SIDE_LOCK = {
    "loose": [C(0.84, 0.7), (1.12, 0.3), (1.14, -0.4), (1.08, -0.9), C(0.94, -1.36), (0.96, -0.8),
              C(0.86, -1.02), (0.9, -0.4), (0.84, 0.1)],
    "messy": [C(0.84, 0.7), (1.1, 0.3), (1.08, -0.05), C(1.02, -0.5), (0.95, -0.2),
              C(0.88, -0.36), (0.86, 0.1)],
    "long": [C(0.86, 0.7), (1.12, 0.3), (1.14, -0.5), (1.1, -1.2), C(1.0, -1.9), (0.92, -1.3),
             (0.9, -0.5), (0.86, 0.1)],
    "short": [C(0.86, 0.7), (1.14, 0.3), (1.12, -0.15), C(0.96, -0.72), (0.93, -0.3),
              (0.88, 0.1)],
}  # fmt: skip

_BANGS = {
    "loose": [
        [C(-1.02, 0.75), (-1.08, 0.3), C(-1.0, -0.3), (-0.88, 0.15), C(-0.66, 0.9)],
        [C(1.02, 0.75), (1.08, 0.3), C(1.0, -0.4), (0.86, 0.15), C(0.6, 0.9)],
        [C(-0.84, 0.88), (-0.8, 0.5), C(-0.72, 0.14), (-0.44, 0.5), C(-0.2, 0.95)],
        [C(0.0, 1.0), (0.24, 0.72), (0.5, 0.42), C(0.8, 0.1), (0.8, 0.5), C(0.8, 0.88)],
        [C(-0.36, 0.96), (-0.3, 0.45), (-0.04, -0.05), (0.2, -0.5), C(0.24, -0.98), (0.34, -0.4),
         (0.16, 0.2), C(0.12, 0.96)],
    ],
    "messy": [
        [C(-1.0, 0.8), (-1.06, 0.4), C(-1.0, -0.08), (-0.86, 0.25), C(-0.72, 0.85)],
        [C(1.0, 0.8), (1.06, 0.4), C(1.02, -0.06), (0.88, 0.28), C(0.72, 0.85)],
        [C(-0.9, 0.85), (-0.88, 0.45), C(-0.74, 0.06), (-0.62, 0.4), C(-0.5, 0.9)],
        [C(0.9, 0.85), (0.86, 0.45), C(0.8, 0.02), (0.62, 0.36), C(0.5, 0.9)],
        [C(-0.7, 0.9), (-0.62, 0.5), C(-0.5, 0.0), (-0.36, 0.36), C(-0.26, 0.95)],
        [C(0.72, 0.9), (0.6, 0.5), C(0.44, 0.08), (0.38, 0.45), C(0.3, 0.95)],
        [C(-0.46, 0.95), (-0.32, 0.5), C(-0.14, -0.04), (-0.08, 0.36), C(0.02, 0.98)],
        [C(-0.12, 0.98), (0.02, 0.5), C(0.2, 0.02), (0.24, 0.4), C(0.36, 0.95)],
    ],
    "long": [
        [C(-1.02, 0.75), (-1.06, 0.3), C(-0.88, 0.01), (-0.74, 0.25), C(-0.5, 0.85)],
        [C(1.02, 0.75), (1.06, 0.3), C(0.88, 0.01), (0.74, 0.25), C(0.5, 0.85)],
        [C(-0.86, 0.85), (-0.72, 0.4), C(-0.46, 0.15), (-0.36, 0.4), C(-0.14, 0.9)],
        [C(0.86, 0.85), (0.74, 0.42), C(0.56, 0.17), (0.36, 0.38), C(0.1, 0.9)],
        [C(-0.42, 0.9), (-0.3, 0.42), C(-0.05, 0.11), (0.06, 0.4), C(0.18, 0.9)],
        [C(0.0, 0.9), (0.14, 0.46), C(0.3, 0.21), (0.34, 0.45), C(0.46, 0.9)],
    ],
    "short": [
        [C(-1.02, 0.75), (-1.08, 0.3), C(-0.96, -0.05), (-0.76, 0.2), C(-0.5, 0.85)],
        [C(1.02, 0.75), (1.08, 0.3), C(0.96, -0.05), (0.76, 0.25), C(0.5, 0.85)],
        [C(-0.9, 0.85), (-0.82, 0.4), C(-0.62, 0.09), (-0.42, 0.36), C(-0.2, 0.9)],
        [C(0.86, 0.85), (0.8, 0.45), C(0.66, 0.19), (0.4, 0.42), C(0.2, 0.9)],
        [C(-0.5, 0.9), (-0.42, 0.4), C(-0.2, 0.05), (0.1, 0.36), C(0.3, 0.9)],
        [C(0.0, 0.9), (0.14, 0.5), C(0.36, 0.27), (0.42, 0.5), C(0.5, 0.9)],
    ],
}  # fmt: skip

_STRANDS = {
    "loose": [[(-0.02, 1.38), (-0.14, 1.1), (-0.2, 0.8)], [(0.5, 1.2), (0.76, 0.9), (0.9, 0.5)]],
    "messy": [
        [(0.02, 1.36), (0.14, 1.26), (0.3, 1.24)],
        [(-0.04, 1.34), (-0.2, 1.24)],
        [(0.6, 0.98), (0.76, 0.78), (0.84, 0.54)],
    ],
    "long": [[(0.05, 1.4), (0.4, 1.2), (0.62, 0.86)], [(-0.05, 1.4), (-0.5, 1.15), (-0.74, 0.8)]],
    "short": [[(0.05, 1.4), (0.36, 1.2), (0.55, 0.9)], [(-0.05, 1.4), (-0.4, 1.2), (-0.6, 0.86)]],
}
