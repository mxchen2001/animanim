"""A ready-made anime character, drawn from the waist up and posed by numbers.

The head and hair are sculpted meshes, which are turned, lit and traced into cels. The body is made
of rounded solids: its outline comes from the solid, and the clothes are drawn once, from the front,
then laid on the surface. A head can be drawn in that second way too. All of it works at any angle.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

import numpy as np

from .body import BodyParts, body_frame
from .cel import Group, Light, Shape
from .color import Gradient, color, mix_color
from .drawing import moved_by, to_side, width_of
from .extras import ExtraParts
from .faces import FACES, FacePreset
from .genga import InkedParts, inked_face
from .geometry import Corner, Path
from .hair import HAIR, HairParts, HairStyle
from .head import HeadParts
from .heads import HEADS, HeadShape
from .parts import (
    BROWS,
    EARS,
    EYES,
    MOUTHS,
    NOSES,
    BrowShape,
    EarShape,
    EyeShape,
    MouthShape,
    pick,
)  # fmt: skip
from .polo import PoloParts
from .rig import Rig
from .sculpted import SculptedParts
from .solid import View
from .style import Face, Style

C = Corner


@dataclass(frozen=True)
class Design:
    """The look of a character. Colours take anything :func:`~animanim.color.color` accepts.

    Every part of the head is separate. Each takes the name of a built-in shape or a shape of your
    own, and any combination works, including no hair at all.
    """

    hair: str = "#5b4a8a"
    eyes: str = "#3f8fd6"
    skin: str = "#ffe6d8"
    top: str = "#f7f7fb"
    collar: str = "#34406e"
    scarf: str = "#e0475a"
    #: A sculpted head of the collection in ``HEADS``, such as "soft", "sharp", "fox" or "hero",
    #: or a ``HeadShape`` of your own. "drawn" is made of curves. ``None`` leaves it to the
    #: face.
    head: str | HeadShape | None = None
    #: "long", "short", "messy", "loose", "bob", "tied", "ponytail", "buns", "fluffy", "cat" or
    #: "none".
    hair_style: str | HairStyle = "long"
    #: The hair around the face, from another hair style. ``None`` keeps the one it comes with, and
    #: "none" leaves the forehead bare. "straight", "wispy", "shaggy", "swept" and "parted" are
    #: made for this.
    fringe: str | HairStyle | None = None
    #: "round", "wide", "almond", "narrow", "upturned", "droopy" or "sleepy". ``None`` leaves it to
    #: the face.
    eye_shape: str | EyeShape | None = None
    #: "soft", "straight", "arched", "angled", "thick", "short" or "none".
    brow_shape: str | BrowShape = "soft"
    #: "line", "dots" or "none". ``None`` leaves it to the art style.
    nose_shape: str | None = None
    #: "plain", "small", "wide" or "full".
    mouth_shape: str | MouthShape = "plain"
    #: "round", "small", "pointed" or "none".
    ear_shape: str | EarShape = "round"
    #: "sailor", "shirt" with a tie, or "polo" with short sleeves. ``scarf`` colours the scarf, the
    #: tie or the stripes. Only an inked character has the short sleeves.
    outfit: str = "sailor"
    ahoge: bool = True  # the lock that stands up on top of the head
    line: str = "#3a2436"
    iris: float = 1.0  # Small irises look hard or tired.
    lids: float = 1.0  # How far the eyes are open at rest.
    #: How broad the shoulders and chest are. About 0.93 is slight and 1.05 is broad.
    shoulders: float = 1.0
    #: "gentle", "bright", "playful", "kind", "calm", "cool", "mature" or "earnest": a head, eyes
    #: and proportions that suit each other, on top of the art style. A ``Face`` is used instead of
    #: the proportions of the style, and ``None`` keeps those as they are.
    face: str | Face | None = "gentle"
    #: The colour that the hair turns to at its ends.
    tips: str | None = None
    #: What is worn on the head, by its colour. ``None`` leaves each out.
    headband: str | None = None
    animal_ears: str | None = None
    glasses: str | None = None
    earrings: str | None = None

    def __post_init__(self):
        for name, table in _TABLES.items():
            if (value := getattr(self, name)) is not None:
                pick(name.replace("_", " "), value, table)
        pick("face", self.face, FACES)
        if self.outfit not in ("sailor", "shirt", "polo"):
            raise ValueError(f"unknown outfit {self.outfit!r}, use 'sailor', 'shirt' or 'polo'")

    def but(self, **changes) -> Design:
        """The same design with some changes."""
        return replace(self, **changes)

    def settled(self) -> Design:
        """The design with the head and eyes that its face brings, where it names no others."""
        face = pick("face", self.face, FACES)
        whole = isinstance(face, FacePreset)
        return replace(
            self,
            head=self.head or (face.head if whole else "soft"),
            eye_shape=self.eye_shape or (face.eye_shape if whole else "round"),
        )

    def proportions(self, style: Style) -> Face:
        """The proportions of the face in an art style."""
        face = pick("face", self.face, FACES)
        if isinstance(face, FacePreset):
            # A drawn head has its own proportions.
            if self.head == "inked":
                return inked_face(style.face)
            return style.face if self.head == "drawn" else face.on(style.face)
        return face or style.face


#: Where the names in a design are looked up.
_TABLES = {
    "head": HEADS,
    "hair_style": HAIR, "fringe": HAIR, "eye_shape": EYES, "brow_shape": BROWS,
    "nose_shape": NOSES, "mouth_shape": MOUTHS, "ear_shape": EARS,
}  # fmt: skip

EXPRESSIONS: dict[str, dict[str, float]] = {
    "neutral": {},
    "happy": {"smile": 1, "eye_open": 0.92, "brow_height": 0.25, "blush": 0.5},
    "joy": {"smile": 1, "eye_open": 0, "eye_smile": 1, "mouth_open": 0.75, "brow_height": 0.5,
            "blush": 0.8},
    "surprised": {"eye_open": 1.18, "iris_size": 0.78, "mouth_open": 0.55, "mouth_width": 0.55,
                  "brow_height": 1},
    "angry": {"smile": -0.8, "eye_open": 0.8, "brow_angle": 1, "brow_height": -0.5},
    "sad": {"smile": -0.7, "eye_open": 0.72, "brow_angle": -1, "gaze_y": -0.35},
    "worried": {"smile": -0.15, "brow_angle": -0.8, "brow_height": 0.15, "mouth_width": 0.8},
    "determined": {"smile": 0.35, "eye_open": 0.84, "brow_angle": 0.7, "brow_height": -0.3},
    "shy": {"smile": 0.3, "eye_open": 0.82, "brow_angle": -0.6, "gaze_x": 0.6, "gaze_y": -0.4,
            "mouth_width": 0.6, "blush": 1},
}  # fmt: skip

#: The parameters that an expression controls, and so resets.
FACE = {
    "eye_open": 1, "eye_smile": 0, "iris_size": 1, "gaze_x": 0, "gaze_y": 0, "brow_angle": 0,
    "brow_height": 0, "smile": 0.25, "mouth_open": 0, "mouth_width": 1, "blush": 0.25,
}  # fmt: skip


class Character(
    PoloParts, InkedParts, SculptedParts, ExtraParts, HeadParts, HairParts, BodyParts, Rig
):
    """An anime character. Animate it with ``express``, ``look``, ``set`` and any cel method::

        self.play(hero.animate.express("happy").look(0.5, 0))
        self.play(Talk(hero, "Good morning!"))

    The origin is the middle of the face. The figure is about 6 units tall.
    """

    params = {
        **FACE,
        "turn": 0,  # -1 to 1, the head turning to the left or right of the screen
        "nod": 0,  # -1 to 1, looking down or up
        "yaw": 0,  # the direction the whole figure faces, in degrees: 90 is right, 180 is away
        "pitch": 0,  # the head looking up, in degrees
        "tilt": 0,  # the head leaning, in radians
        "blink": 0,  # 1 closes the eyes whatever the expression is
        "talk": 0,  # how open the mouth is while speaking, on top of the expression
        "talk_width": 0,  # makes the speaking mouth narrower or wider
        "hair_sway": 0,  # the tips of the hair blown to the left or right
        "cast": 0,  # -1 to 1, a shadow falling across the figure from the left or right
        "arms": 0.3,  # how far short-sleeved arms are held away from the sides, up to 1
        "breath": 0,  # 1 at the top of a breath
        "idle_blink": 0,  # used by ``idle``, so it does not disturb ``blink``
    }

    def __init__(self, design: Design | None = None, **kwargs):
        super().__init__(**kwargs)
        self._dress(design or Design())
        self.body, self.back_hair, self.head = Group(), Group(), Group()
        self.head.set_pivot(0, -1.1)
        self.back_hair.set_pivot(0, -1.1)
        self.attach(self.back_hair, self.body, self.head)

    def _dress(self, design: Design):
        self._given, self.design = design, design.settled()
        d = self.design
        self.face = d.proportions(Style())
        self.line = color(d.line)
        self.skin = color(d.skin)
        self.hair = color(d.hair)
        self.hair_shade = mix_color(d.hair, "#1c1440", 0.38)
        self.hair_light = mix_color(d.hair, "#ffffff", 0.34)
        for name, table in _TABLES.items():
            if name != "head":
                setattr(self, name, pick(name, getattr(d, name), table))
        self.fringe = self.fringe or self.hair_style
        self._posed = None
        self.hair_depth = 0.0

    def change(self, **parts) -> Character:
        """Swap parts or colours of the design: ``hero.change(hair_style="short")``."""
        self._dress(self._given.but(**parts))
        return self

    # Acting

    def express(self, name: str, **changes: float) -> Character:
        """Take on an expression from ``EXPRESSIONS``, with any parameters overridden."""
        if name not in EXPRESSIONS:
            raise ValueError(f"unknown expression {name!r}. Known: {', '.join(EXPRESSIONS)}")
        return self.set(**{**FACE, **EXPRESSIONS[name], **changes})

    def look(self, x: float = 0, y: float = 0) -> Character:
        """Face a direction, each axis from -1 to 1. The eyes lead and the head follows."""
        return self.set(turn=x * 0.8, nod=y * 0.7, gaze_x=x * 0.7, gaze_y=y * 0.6)

    def turn_to(self, yaw: float, pitch: float = 0) -> Character:
        """Face any direction, in degrees. 0 is towards the viewer, 90 is the right of the screen
        and 180 is away. The body turns too. For a glance that leaves the body still, use
        ``look``."""
        return self.set(yaw=yaw, pitch=pitch)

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
            state["speed"] -= step * 1.2
            parts = max(1, math.ceil(dt * 12 - 0.01))  # Long steps would shake the spring loose.
            for _ in range(parts):
                pull = -60 * state["swing"] - 7 * state["speed"]
                state["speed"] += pull * dt / parts
                state["swing"] += state["speed"] * dt / parts
            breeze = wind * (0.55 * math.sin(t * 1.7) + 0.3 * math.sin(t * 2.9 + 1) + 0.35)
            hero.hair_sway = breeze + max(-1.5, min(1.5, state["swing"] * 4))
            since = t - state["blink_at"]
            hero.idle_blink = max(0.0, 1 - abs(since - 0.12) / 0.12) if since > 0 else 0.0
            if since > 0.3:
                state["blink_at"] = t + rng.uniform(1.8, 4.5)

        self.add_updater(live, on=2)
        return self

    def lit(self, light: Light | None) -> Character:
        """Light the figure from one side. The head, the hair behind it and the body each get
        their own bright edge."""
        for part in (self.back_hair, self.body, self.head):
            part.light = light
        return self

    # Drawing

    def pose(self, style):
        self.face, self.detail = self.design.proportions(style), style.detail
        self.fine_shine = style.shading.fine_shine
        # In a few flat colours, a gradient would turn into stripes.
        flat = style.shading.kind == "none" or style.palette.limit
        self.hair_depth = 0 if flat else style.shading.hair_depth
        self.nose_shape = self.design.nose_shape or ("dots" if self.face.nostrils else "line")
        self.skin_shade = mix_color(self.design.skin, "#e58f94", 0.42)
        if style.shading.skin:
            self.skin_shade = color(self.design.skin) * color(style.shading.skin)
        self._build_solids()
        self.frame = body_frame(self.face.build, self.design.shoulders)
        self.head.scaling = self.back_hair.scaling = np.full(2, self.face.head)
        for part in (self.back_hair, self.body, self.head):
            part.detach(*part.children)
        self.back_hair.rotation = self.head.rotation = self.tilt
        self.body.pos = np.array([0, self.breath * 0.025])
        ahead = self._ahead * self.face.head
        lower = self.solid_shape.drop if self.sculpted else 0
        self.head.pos = np.array([ahead, self.breath * 0.035 + self.face.neck_length - lower])
        self.back_hair.pos = self.head.pos.copy()
        self._under_hair, self._near_hair = None, Group()
        self._hair_low = -1.3 if self.hair_style.cropped else -1.8
        if self.sculpted:
            self._pose_sculpted()
        elif self.inked:
            self._pose_inked(style)
        elif self.hair_style.shell:
            self._pose_hair_shell()
        if self.inked:
            (self._pose_polo if self.design.outfit == "polo" else self._pose_inked_body)()
            self._pose_inked_head()
        else:
            self._pose_body()
        if not self.inked and not self.sculpted:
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
        return Shape(
            Path.smooth(to_side(points, side), closed=True), fill="black", role="cast", z=99
        )

    @property
    def sculpted(self) -> bool:
        """Whether the head is a mesh, and not made of curves."""
        return self.design.head not in ("drawn", "inked")

    @property
    def solid_shape(self) -> HeadShape:
        """The shape of the sculpted head."""
        return pick("head", self.design.head, HEADS)

    @property
    def inked(self) -> bool:
        """Whether the character is drawn stroke by stroke, like the key drawings of a studio."""
        return self.design.head == "inked"

    @property
    def _ahead(self) -> float:
        """How far the head is moved sideways on the neck at this angle."""
        return 0.0 if self.sculpted else self._slide("head")[0]

    def _tone(self, shade: float = 0.0):
        """The colour of the hair, from 0 in the light to 1 in the shade. It is a gradient if the
        ends of the hair have a colour of their own."""
        base = mix_color(self.hair, self.hair_shade, shade)
        if not self.design.tips:
            if not self.hair_depth:
                return base
            crown = mix_color(base, "#ffffff", 0.12 * self.hair_depth)
            ends = mix_color(base, "#1c1440", 0.24 * self.hair_depth)
            return Gradient([crown, base, ends], (0, 1.35), (0, -2.2), stops=[0, 0.4, 1])
        ends = mix_color(self.design.tips, "#1c1440", 0.38 * shade)
        return Gradient([base, ends], (0, 0.15), (0, max(self._hair_low, -1.8) + 0.25))

    def _build_solids(self):
        yaw = math.radians(self.yaw)
        self.view = View(yaw + self.turn * 0.5, math.radians(self.pitch) + self.nod * 0.36)
        self.stance = View(yaw)
        self._build_skull()
        if self.hair_style.shell and not self.sculpted:
            self._build_hair()

    def _in_space(self, points) -> list:
        """Project points given as ``(x, y, z)``."""
        x, y, _ = self.view.project(*np.array(points, dtype=float).T)
        return list(zip(x.tolist(), y.tolist(), strict=True))

    def _ink(self, points, width: float, taper: str = "both", stroke=None) -> Shape:
        stroke = self.line if stroke is None else stroke
        return Shape(Path.smooth(points), stroke=stroke, stroke_width=width, taper=taper)

    def _pose_head(self):
        head, on, view = self.head, self._on_head, self.view
        self._eyes = self._place_eyes()
        #: Where the nose, mouth, irises and fringe were drawn, for tools that measure the face.
        self._marks = {"nose": [], "mouth": [], "iris": {}, "hair": []}
        # The lock on the far side hangs behind the face.
        self._far_lock = 0 if abs(view.sin) < 0.3 else (1 if view.sin > 0 else -1)
        if self._far_lock and self.fringe.locks:
            self._pose_locks(far=True)
        elif self._far_lock and self.fringe.side_lock and view.cos > -0.3:
            lock = to_side(self.fringe.side_lock, self._far_lock)
            lock = self._side_lock(lock, self._far_lock, hide=False)
            if width_of(lock.path) > 0.34:  # Seen edge-on, it would only be a stray line.
                head.attach(lock)
        ears = {side: self._ear(side) for side in (-1, 1) if self.ear_shape.rim}
        near = [side for side in ears if side * view.sin < -0.12]
        if self._under_hair is not None:
            head.attach(self._under_hair)
        head.attach(*(ears[side] for side in ears if side not in near))
        face = Shape(
            Path.smooth(self._outline(), closed=True),
            fill=self.skin, clip=True,
        )  # fmt: skip
        head.attach(face, self._face_line())
        locks = self.fringe.bangs
        if self.fringe.locks:
            for _, kind, points, _ in self._drawn_locks():
                if kind in ("fringe", "lock"):
                    fallen = moved_by(points, 0, -0.11 * self.face.fringe_shadow)
                    face.attach(Shape(Path.smooth(fallen, closed=True), fill=self.skin_shade,
                                      role="shade"))  # fmt: skip
        for lock in locks:  # The fringe casts a shadow on the forehead.
            drop = 0.11 * self.face.fringe_shadow
            fallen = [type(p)(x * 0.98, y - drop) if isinstance(p, C) else (x * 0.98, y - drop)
                      for p in lock for x, y in [p]]  # fmt: skip
            if self.skull.seen(fallen, view) > 0.2:
                fallen = Path.smooth(self._blow(on(fallen), 0.6, 0.8), closed=True)
                face.attach(Shape(fallen, fill=self.skin_shade, role="shade"))
        for side in (-1, 1):
            cheek = [(0.4 * side, -0.5), (0.68 * side, -0.5)]
            if view.cos > -0.2 and self.skull.seen(cheek, view) > 0.4:
                face.attach(self._blush(side).set_opacity(np.clip(self.blush, 0, 1) * 0.6))
        # Tied hair is tucked behind the ear.
        over = self.hair_style.behind_ears
        if not over:
            head.attach(*(ears[side] for side in near))
        if self.skull.seen([(0, -0.5)], view):
            self._pose_nose()
        self._pose_mouth(face)
        sides = [side for side in (-1, 1) if self._eye_seen(side)]
        eyes = Group()
        head.attach(eyes)
        for side in sides:
            self._pose_eye(eyes, side)
        self._extras_under_hair()
        if self.hair_style.shell:
            self._pose_front_hair(locks)
        if over:
            head.attach(*(ears[side] for side in near))
        self._extras_over_hair(None)
        for side in sides:  # Brows show through the fringe, as is usual in anime.
            self._pose_brow(side)
