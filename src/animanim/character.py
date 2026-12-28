"""A ready-made anime character, drawn from the waist up and posed by numbers.

The head, hair and body are rounded solids. The outline comes from the solid, and every feature is
drawn once, from the front, then laid on the surface. So the same drawing works from any angle.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace
from functools import lru_cache, partial

import numpy as np

from .cel import Cel, Group, Shape
from .color import Gradient, color, mix_color
from .geometry import Corner, Path
from .rig import Rig
from .solid import Solid, View, join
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
    hair_style: str = "long"  # "long", "short", "messy", "loose" or "tied"
    outfit: str = "sailor"  # "sailor" or "shirt", with the scarf colour used for its tie
    ahoge: bool = True  # the lock that stands up on top of the head
    line: str = "#3a2436"
    iris: float = 1.0  # Small irises look hard or tired.
    lids: float = 1.0  # How far the eyes are open at rest.
    #: How broad the shoulders and chest are. About 0.93 is slight and 1.05 is broad.
    shoulders: float = 1.0
    #: Proportions for this character, instead of the ones in the art style.
    face: Face | None = None

    def __post_init__(self):
        if self.hair_style not in _STRANDS:
            raise ValueError(
                f"unknown hair style {self.hair_style!r}, use one of {', '.join(_STRANDS)}"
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
        "yaw": 0,  # the direction the whole figure faces, in degrees: 90 is right, 180 is away
        "pitch": 0,  # the head looking up, in degrees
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
        self.skin_shade = mix_color(self.design.skin, "#e58f94", 0.42)
        if style.shading.skin:
            self.skin_shade = color(self.design.skin) * color(style.shading.skin)
        self._build_solids()
        self.frame = _body(self.face.build, self.design.shoulders)
        self.head.scaling = self.back_hair.scaling = np.full(2, self.face.head)
        for part in (self.back_hair, self.body, self.head):
            part.detach(*part.children)
        self.back_hair.rotation = self.head.rotation = self.tilt
        self.body.pos = np.array([0, self.breath * 0.025])
        ahead = self._slide("head")[0] * self.face.head
        self.head.pos = np.array([ahead, self.breath * 0.035 + self.face.neck_length])
        self.back_hair.pos = self.head.pos.copy()
        self._pose_hair_shell()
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

    def _build_solids(self):
        yaw = math.radians(self.yaw)
        self.view = View(yaw + self.turn * 0.5, math.radians(self.pitch) + self.nod * 0.36)
        self.stance = View(yaw)
        low, jaw = self._lower, self.face.jaw
        side = [(0, 1.25), (0.72, 1.0), (1.0, 0.4), (0.95, -0.1), (0.85, -0.5), (0.53, -0.93),
                (0.2, -1.17), (0, -1.22)]  # fmt: skip
        front = [(0, 1.25), (0.62, 1.02), (0.9, 0.55), (0.94, 0.15), (0.89, -0.16), (0.88, -0.48),
                 (0.857, -0.56), (0.853, -0.66), (0.888, -0.75), (0.862, -0.81), (0.876, -0.87),
                 (0.825, -0.95), (0.84, -1.08), (0.77, -1.19), (0.58, -1.22)]  # fmt: skip
        # The lips only break the edge of the face near profile. Before that, the cheek hides them.
        calm = {
            -0.56: 0.882,
            -0.66: 0.88,
            -0.75: 0.88,
            -0.81: 0.872,
            -0.87: 0.862,
            -0.95: 0.848,
            -1.08: 0.82,
        }
        lips = self._cheat("lips")
        front = [(z + (calm.get(y, z) - z) * (1 - lips), y) for z, y in front]
        back = [(0, 1.25), (-0.72, 1.02), (-1.08, 0.5), (-1.05, 0.0), (-0.72, -0.48),
                (-0.3, -0.86), (0.0, -1.03), (0.3, -1.16), (0.58, -1.22)]  # fmt: skip
        drop = self.face.nose_level + self._cheat("lift")
        nose = ([low(y) + drop for y in (-0.65, -0.61, -0.54, -0.4, -0.22, 0.0)],
                [0, 0.1, 0.23, 0.13, 0.05, 0])  # fmt: skip
        reach = self._cheat("nose")
        eyes, cheeks = -0.16 + self.face.eye_level, low(-0.5)

        def relief(angle, y):
            """The nose, and the dip beside the eyes that shows when the head is half turned."""
            x = self.skull.ring(y)[0] * np.sin(angle)
            ahead = np.cos(angle) > 0
            bridge = (
                np.interp(y, *nose) * reach * min(self.face.nose, 1) * np.exp(-((x / 0.13) ** 2))
            )
            beside = np.exp(-(((np.abs(angle) - 0.75) / 0.35) ** 2))
            dip = 0.05 * np.exp(-(((y - eyes) / 0.17) ** 2))
            swell = 0.035 * np.exp(-(((y - cheeks) / 0.2) ** 2))
            return ahead * (bridge + beside * (swell - dip))

        self.skull = Solid(
            [(x * self.face.width * (jaw if y < -0.05 else 1), low(y)) for x, y in side],
            [(z, low(y)) for z, y in front],
            [(z, low(y)) for z, y in back],
            relief,
        )
        style = self.design.hair_style
        side, front, back = _SHELL[style]
        deep = self._cheat("back")
        self.shell = Solid(side, front, [(z * deep, y) for z, y in back])
        #: The hair that lies on the skull, which is tighter than the locks when it is tied back.
        self.cap = self.shell
        if style == "tied":
            side, front, back = _TIED
            self.cap = Solid(side, front, [(z * deep, y) for z, y in back])

    def _cheat(self, name: str) -> float:
        """How far the drawing departs from the solid head at this angle, to look right."""
        return float(np.interp(self._turned, _CHEATS["turned"], _CHEATS[name]))

    @property
    def _turned(self) -> float:
        """How far the head is turned away from the viewer, in degrees."""
        return math.degrees(math.atan2(abs(self.view.sin), self.view.cos))

    def _outline(self) -> list:
        """The edge of the face. A half turned chin is drawn nearer the neck than a solid's."""
        front, back = (1 if self.view.sin >= 0 else -1), 0.12 * self._cheat("chin")
        low = self._lower(-1.2)
        return [(x - front * back * min(max((y + 0.5) / (low + 0.5), 0), 1), y)
                for x, y in self.skull.outline(self.view, rows=88)]  # fmt: skip

    def _place_eyes(self) -> dict:
        """Where each eye goes, and how wide it is, at this angle.

        Eyes are flat drawings, because a solid would bend them out of shape. The far one stays
        inside the edge of the face, and the near one stays clear of the far one.
        """
        face, view, turned = self.face, self.view, self._turned
        front = 1 if view.sin >= 0 else -1
        outline = np.array(self._outline()) * (front, 1)
        inner, outer = 0.25 * face.eye_width, (0.25 * face.eye_width + 0.075 * min(face.lashes, 1))
        places, limit = {}, math.inf
        for side, name in ((front, "far eye"), (-front, "near eye")):
            cx, cy = 0.47 * face.eye_spacing * side, -0.21 + face.eye_level
            points = [(cx - 0.1, cy), (cx, cy), (cx + 0.1, cy)]
            (_, y0), (x, y), (_, y1) = self.skull.wrap(points, view, 0.02)
            dx, dy = self._slide(name)
            x, y = x + dx, y + dy
            y += 0.03 + 0.7 * self._cheat("lift")
            wide = float(np.interp(turned, _EYES["turned"], _EYES[name]))
            beside = (abs(outline[:, 1] - y) < 0.3 * face.eye_height) & (outline[:, 0] > 0)
            edge = outline[beside, 0].min(initial=2.0) - 0.03
            if side != front:  # The near eye may move forward once the far one is out of sight.
                edge += (min(limit, edge) - edge) * (1 - np.clip((turned - _LOST) / 15, 0, 1))
            end = x * front + (outer if side == front else inner) * wide
            x -= front * max(end - edge, 0) * min(turned / 15, 1)
            limit = x * front - inner * wide - 0.14
            tall = 1 - 0.3 * abs(view.up)
            places[side] = (cx, cy), (x, y), wide, tall, (y1 - y0) / 0.2
        return places

    def _on_eye(self, side: int, points) -> list:
        """Lay points drawn facing forwards on the flat drawing of an eye."""
        (cx, cy), (x, y), wide, tall, tilt = self._eyes[side]
        placed = [(x + (px - cx) * wide, y + (py - cy) * tall + (px - cx) * tilt)
                  for px, py in points]  # fmt: skip
        return [C(*q) if isinstance(p, C) else q for p, q in zip(points, placed, strict=True)]

    def _slide(self, part: str) -> tuple[float, float]:
        """How far a part of the face moves from its place on the solid head, at this angle."""
        turned = self._turned
        pitch = math.degrees(math.atan2(self.view.up, self.view.level))
        x = float(np.interp(turned, _SLIDES["turned"], _SLIDES[part]))
        y = float(np.interp(pitch, _LIFTS["pitch"], _LIFTS[part])) if part in _LIFTS else 0.0
        return x if self.view.sin > 0 else -x, y

    def _on_head(self, points, lift: float = 0, part: str | None = None) -> list:
        """Lay points drawn facing forwards on the head, keeping corners sharp."""
        placed = self.skull.wrap(points, self.view, lift)
        return _moved(placed, *self._slide(part)) if part else placed

    def _on_hair(self, points, lift: float = 0) -> list:
        return self.shell.wrap(points, self.view, lift)

    def _in_space(self, points) -> list:
        """Project points given as ``(x, y, z)``."""
        x, y, _ = self.view.project(*np.array(points, dtype=float).T)
        return list(zip(x.tolist(), y.tolist(), strict=True))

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

    def _pose_hair_shell(self):
        """The hair around the skull. ``back_hair`` is behind the body and ``head`` before it."""
        style, view = self.design.hair_style, self.view
        opening, hem = _OPENING[style], _hem(*_HEMS[style])
        ends = hem
        if style == "messy" and self._turned < 95:  # Its ends show as tufts along the outline.
            low = -0.2 if self._turned < _TUCKED else -0.96
            hem = _hem(23, low - 0.12, low + 0.08)
            ends = hem if self._turned > 60 else ends

        def edge(y):
            angle = np.interp(y, *opening)
            if style == "messy":  # From behind, the hair at the back covers most of the ear.
                behind = np.clip((self._turned - 95) / 35, 0, 1)
                angle = angle - behind * np.interp(y, [-1.1, -0.6, 0.1], [4, 22, 40]).clip(0, 40)
            # Long hair falls behind the arms, which shows when the figure is seen from the side.
            return np.radians(angle + 40 * view.sin**2 * np.clip((-1.0 - y) / 0.6, 0, 1))

        def sheet(far):
            parts = self.cap.sheet(view, edge, ends if far else hem, far)
            return [Path.smooth(self._blow(p, 0.2, 0.7), closed=True) for p in parts]

        ink = {"stroke": self.line, "stroke_width": 0.035}
        inside = mix_color(self.hair, self.hair_shade, 0.35)
        for path in sheet(far=True):
            shade = Path([c * (0.8, 1) + (0, 0.14) for c in path.curves], path.closed)
            self.back_hair.attach(
                Shape(path, Shape(shade, fill=self.hair_shade, role="shade"), fill=inside,
                      clip=True, **ink)
            )  # fmt: skip
        self._under_hair = None
        if view.cos > -0.3 and (
            style == "short" or style == "messy" and self._turned >= _TUCKED
        ):  # What shows between the ear and the outer hair.
            parts = self.cap.sheet(
                view,
                lambda y: edge(y) - 0.12 - 0.18 * np.clip((y + 1.0) / 0.5, 0, 1),
                _hem(15, -1.12, -0.86) if style == "messy" and self._turned > _TUCKED else hem,
                lift=-0.08,
            )
            under = [Path.smooth(p, closed=True) for p in parts]
            if under:
                fill = mix_color(self.hair, self.hair_shade, 0.6)
                self._under_hair = Shape(join(under), fill=fill, **ink)
        rim, away = self._rim(edge)
        near, self._spike_lines = [*sheet(far=False), *rim], []
        if style == "messy" and 100 < self._turned < 170:
            near.append(self._far_side(min((self._turned - 100) / 15, 1), 0.72))
        for spike in _SPIKES[style]:
            path, lines, nearness = self._spike(*spike)
            if nearness > 0:
                near.append(path)
                self._spike_lines += lines
            elif nearness > -0.15:
                away.append(path)
        if away:
            # Beside the ears and the far cheek, the hair behind the head shows.
            away += [
                Path.smooth(p, closed=True)
                for start, ends in (
                    (1.65, _hem(25, -0.6, -0.36)),
                    (2.2, [(0.0, -0.96), (3.0, -0.96)]),
                )
                for far in (True, False)
                for p in self.cap.sheet(view, lambda y, a=start: np.full_like(y, a), ends, far)
            ]
            if 10 < self._turned < _TUCKED:
                away.append(self._far_side(min((self._turned - 10) / 15, 1), 0.0))
            shade = np.interp(self._turned, [20, 75], [0.7, 0.2])
            dark = mix_color(self.hair, self.hair_shade, shade)
            self.back_hair.attach(Shape(join(away), fill=dark, **ink))
        # The top of the head is all hair, whichever way it leans.
        crown = view.level + 0.3 * abs(view.up)
        near.append(Path.smooth([p for p in self.cap.outline(view) if p[1] > crown], closed=True))
        self._hair_edge = whole = join(near)
        self.back_hair.attach(Shape(whole, fill=self.hair, **ink))
        self._near_hair = Shape(whole, fill=self.hair, **ink)
        if view.cos > 0.3:  # Facing the viewer, so the lower hair falls behind the shoulders.
            above = Path.rect(9, 6).curves[0] + (0, 3 - 1.7)
            self._near_hair = Shape(Path([above], [True]), self._near_hair, clip=True)
        if style == "tied":
            self._pose_tail()

    def _pose_tail(self):
        """A low bun, with a short tail below it."""
        view, ink = self.view, {"stroke": self.line, "stroke_width": 0.032}
        ((x, y),) = self._in_space([(0.0, -0.52, -1.32)])
        out = self._slide("bun")[0]  # Pushed out from behind the head, so that it shows.
        x += out
        locks = []
        for tip in _TAIL:
            ((tx, ty),) = self._in_space([tip])
            tx += self.hair_sway * 0.16 + out
            across, along = ty - y, tx - x
            size = math.hypot(across, along) or 1
            across, along = 0.13 * across / size, 0.13 * along / size
            bow = 0.3 * (tx - x)
            locks.append(Path.smooth([
                C(x - across, y + along), (x + bow - 1.2 * across, (y + ty) / 2 + 0.06),
                C(tx, ty), (x + bow + across, (y + ty) / 2 - 0.06), C(x + across, y - along),
            ], closed=True))  # fmt: skip
        tail = Group(Shape(join(locks), fill=self.hair, **ink))
        for lock in locks[::2]:
            tail.attach(Shape(lock, stroke=self.line, stroke_width=0.022))
        bun = Shape(Path.smooth(_circle(x, y, 0.32, 0.29), closed=True), fill=self.hair, clip=True,
                    **ink)  # fmt: skip
        lean = 1 if view.sin <= 0 else -1
        for wrap in _BUN:
            bun.attach(self._ink([(x + a * lean, y + b) for a, b in wrap], 0.026))
        tail.attach(bun)
        if view.cos > 0.25:
            self.back_hair.attach(tail)
        else:
            self._near_hair = Group(tail, self._near_hair) if view.cos > 0 else Group(
                self._near_hair, tail)  # fmt: skip

    def _spike(self, angle: float, y: float, size: float) -> tuple[Path, list, float]:
        """A tuft that sticks out of the hair, as its outline, the lines that show on it, and
        how near it is."""
        angle, view = math.radians(angle), self.view
        around = np.linspace(0, 2 * math.pi, 12, endpoint=False)
        reach = self.cap.ring(y)[0] + 0.05
        ring = self.cap.at(
            angle + 0.5 * size * np.cos(around) / reach, y + 0.62 * size * np.sin(around), -0.05
        )
        x, up, _ = view.project(*ring)
        # Tufts droop, and lean to one side. Only those on the crown stand up.
        lean = 0.5 * (_uneven(angle * 5) - 0.4) * size / reach
        px, py, pz = self.cap.at(angle + lean, y, size * 0.72)
        rise = 0.9 * size if y > 1.2 else -np.interp(y, [0.6, 1.0], [1.05, 0.3]) * size
        tx, ty, _ = (float(v) for v in view.project(px, py + rise, pz))
        facing = math.cos(angle - view.center)
        cx, cy = x.mean(), up.mean()
        # The two sides of a cone are where its base is widest across the direction it points.
        offset = (x - cx) * (ty - cy) - (up - cy) * (tx - cx)
        i, j = offset.argmax(), offset.argmin()
        a, b, tip = (float(x[i]), float(up[i])), (float(x[j]), float(up[j])), C(tx, ty)
        if a[1] < b[1]:
            a, b = b, a

        def side(p, bow):  # The upper side bows outwards and the lower one inwards, like a claw.
            mx, my = (p[0] + tx) / 2, (p[1] + ty) / 2
            return (mx + (mx - cx) * bow, my + (my - cy) * bow)

        over, under = side(a, 0.12), side(b, -0.3)
        path = Path.smooth([C(*a), over, tip, under, C(*b)], closed=True)
        lines = []
        if facing > 0.3 and y < 1.2 and _uneven(angle * 9) > 0.45:
            lines = [[tip, under, b]] if facing < 0.75 else [[tip, over, a]]
        return path, lines, facing

    def _rim(self, edge) -> tuple[list, list]:
        """Tufts along the outline of the hair, which stay on it however the head turns.

        Returns those in front of the head and those behind it.
        """
        view, near, away = self.view, [], []
        behind = np.clip((self._turned - 95) / 35, 0, 1)
        for k, (y, size, rise) in enumerate(_RIM.get(self.design.hair_style, ())):
            for side in (0, 1):
                out = 1 if side else -1
                size_ = size * (0.75 + 0.5 * _uneven(k * 3 + side * 17))
                level = y + 0.12 * (_uneven(k * 5 + side * 11) - 0.5)
                rows = np.array([level + 0.4 * size_, level, level - 0.2 * size_])
                around = np.array(self.cap.visible(rows, view)[side])
                angle = (around + math.pi) % (2 * math.pi) - math.pi
                front = True
                if level < -0.12:  # Where the face shows, they grow from the edge of the hair.
                    start = edge(rows)
                    held = abs(angle[1]) < start[1]
                    angle = np.where(angle > 0, 1, -1) * np.maximum(abs(angle), start)
                    front = not held or math.cos(angle[1] - view.center) > 0
                    if held and front:  # From the side, the hair behind the ear is smooth.
                        size_ *= behind
                    elif self._turned < _TUCKED:
                        front = False  # They come out from behind the ear.
                    if size_ < 0.05 or not front and self._turned >= _TUCKED:
                        continue
                (x0, x1, x2), (y0, y1, y2), _ = view.project(*self.cap.at(angle, rows, -0.02))
                tip = C(x1 + out * size_ * 0.5, y1 + (rise - 0.72) * size_)
                over = ((x0 + tip.x) / 2 + out * 0.05 * size_, (y0 + tip.y) / 2 + 0.05 * size_)
                under = ((x2 + tip.x) / 2, (y2 + tip.y) / 2 + 0.02 * size_)
                (near if front else away).append(Path.smooth(
                    [C(x0, y0), over, tip, under, C(x2, y2), C(x2 - out * 0.12, y2 + 0.14),
                     C(x0 - out * 0.09, y0)], closed=True))  # fmt: skip
        return near, away

    def _far_side(self, long: float, inner: float) -> Path:
        """Hair that hangs beside the far cheek, from the outline to a share of the way in."""
        front = 1 if self.view.sin > 0 else -1
        angle = self.cap.visible(-0.1, self.view)[1 if front > 0 else 0]
        x = float(self.view.project(*self.cap.at(angle, -0.1))[0])
        tips = [C(1, 0.55), C(0.98, -0.3), C(0.94, -0.1), C(0.87, -0.42), C(0.84, -0.14),
                C(max(0.75, inner), -0.5), C(inner, -0.2), C(inner, 0.55)]  # fmt: skip
        return Path.smooth([type(p)(p[0] * x, p[1] * (long if p[1] < 0 else 1))
                            if isinstance(p, C) else (p[0] * x, p[1] * long)
                            for p in tips], closed=True)  # fmt: skip

    def _neck(self) -> list:
        wide, rows = self.face.neck, self.frame["neck"]
        top = [(y, x, half * wide, z, deep * wide) for y, x, half, z, deep in rows[:-1]]
        y, x, half, z, deep = rows[-1]
        flare = min(wide, 1.15)
        return [*top, (y, x, half * flare, z, deep * flare)]

    def _pose_body(self):
        d, ink = self.design, 0.035
        shade = mix_color(d.top, "#8a86c4", 0.35)
        low = self.frame["flap"][-1][1] - 0.04 if d.outfit == "shirt" else -2.35
        view, bust = self.stance, self.frame["bust"]
        facing = view.cos > -0.05
        collar = [C(-0.2, -1.3), (-0.4, -1.5), C(-0.62, -1.75), C(0, low), C(0.62, -1.75),
                  (0.4, -1.5), C(0.2, -1.3)]  # fmt: skip
        if d.outfit != "shirt" and facing:
            # An open collar shows a slim neck running into the shoulders.
            t = (1 - self.face.build) * np.clip((view.cos - 0.5) / 0.3, 0, 1)
            open_top = {1.3: (0.1, -1.56), 1.5: (0.36, -1.64)}
            for i, (x, y) in enumerate(collar):
                if to := open_top.get(-y):
                    moved = x + (math.copysign(to[0], x) - x) * t, y + (to[1] - y) * t
                    collar[i] = C(*moved) if isinstance(collar[i], C) else moved
        throat = [Path.smooth(_cut(_tube(self._neck(), view)), closed=True)]
        if bust.seen(collar, view) > 0.2:
            throat.append(Path.smooth(bust.wrap(collar, view), closed=True))
        chin = self.skull.wrap([(0, self._lower(-1.1))], self.view)[0][0] + self._slide("head")[0]
        chin *= self.face.head
        up = self.face.neck_length
        under = [C(-0.9, -0.5), C(chin - 0.55, -1.32 + up), (chin, -1.62 + up * 1.2),
                 C(chin + 0.55, -1.24 + up), C(0.9, -0.5)]  # fmt: skip
        if self.face.open_jaw:  # A wedge beside the chin, instead of a band across the neck.
            t = np.clip(self._turned / 25, 0, 1) * self.face.open_jaw
            f, y = (1 if self.view.sin > 0 else -1), -1.22 * self.face.chin * self.face.head + up
            still = [(0.0, 0.1), (0.7, 0.75), (0.7, -0.05), (0.42, -0.07)]
            aside = [(0.15, 0.3), (-0.62, 0.26), (-0.4, 0.06), (-0.12, -0.24)]
            under = [C(chin + a + (b * f - a) * t, y + c + (d - c) * t)
                     for (a, c), (b, d) in zip(still, aside, strict=True)]  # fmt: skip
        neck = Shape(
            join(throat),
            Shape(Path.smooth(under, closed=True), fill=self.skin_shade, role="shade"),
            fill=self.skin, stroke=self.line, stroke_width=ink, clip=True,
        )  # fmt: skip
        full, arms = self.face.build, {}
        for side in (-1, 1):
            rows = [(y, x * side, half, z, deep) for y, x, half, z, deep in self.frame["arm"]]
            path = Path.smooth(_cut(_tube(rows, view)), closed=True)
            over = (0.2 + 0.32 * full) * side * (1 if facing else -1)
            fold = Path([c + (-over, -0.35) for c in path.curves], path.closed)
            arms[side] = path, Shape(fold, fill=shade, role="shade")
        # Sleeves go behind the torso, except one that is turned towards the viewer.
        near = None if abs(view.sin) < 0.35 else (-1 if view.sin > 0 else 1)
        torso = _tube(self.frame["torso"], view)
        trunk = Path.smooth(_cut(torso), closed=True)
        away = [arm for side, arm in arms.items() if side != near]
        body = Group(*(Shape(path, fold, fill=d.top, clip=True) for path, fold in away))
        flank = [C(1.1, -2.5), (0.86, -2.95), (0.72, -3.6), (0.76, -4.4), C(0.7, -5.3),
                 C(1.3, -5.3)]  # fmt: skip
        under_bow = [C(-0.5, -3.0), (-0.42, -3.3), (0, -3.42), (0.42, -3.3), C(0.5, -3.0)]
        shape = Shape(trunk, fill=d.top, clip=True)
        for points, wanted in ((flank, full < 0.5), (under_bow, d.outfit == "sailor")):
            if wanted and bust.seen(points, view) > 0.3:
                on_bust = Path.smooth(bust.wrap(points, view), closed=True)
                shape.attach(Shape(on_bust, fill=shade, role="shade"))
        # One line runs around the shoulders and sleeves, as if they were a single drawing.
        whole = join([trunk, *(path for path, _ in away)])
        body.attach(shape, Shape(whole, stroke=self.line, stroke_width=ink))
        self.body.attach(*((body, neck) if facing else (neck, body)))
        half = len(self.frame["torso"])
        if abs(view.sin) < 0.8:  # Between the sleeve and the chest.
            for side, edge in ((1, torso[:half]), (-1, torso[: half - 1 : -1])):
                if side != (near or 0) * (1 if view.cos > 0 else -1):
                    seam = [p for p in edge if p[1] < -2.05]
                    self.body.attach(self._ink(seam, ink * 1.1, "start"))
        if near is not None:
            path, fold = arms[near]
            line = {"stroke": self.line, "stroke_width": ink}
            self.body.attach(Shape(path, fold, fill=d.top, clip=True, **line))
        if self.face.neck_lines and d.outfit == "shirt":
            for side in (-1, 1):
                for (x0, y0), (x1, y1) in _TENDONS:
                    tick = [(x0 * side, y0), (x1 * side, y1)]
                    if bust.seen(tick, view) == 1 and facing:
                        self.body.attach(self._ink(bust.wrap(tick, view), 0.024))
        if d.outfit == "shirt":
            self._pose_shirt(ink)
        else:
            self._pose_sailor(ink)

    def _wear(self, points, back: bool = False, closed: bool = True) -> Path | None:
        """Lay part of the clothes on the body, or return ``None`` if it is out of sight."""
        bust, enough = self.frame["bust"], 0.9 if not closed else 0.45 if back else 0.3
        if bust.seen(points, self.stance, back) < enough:
            return None
        return Path.smooth(bust.wrap(points, self.stance, 0.02, back), closed=closed)

    def _pose_shirt(self, ink: float):
        """A collared shirt with a narrow tie, and a few folds."""
        d = self.design
        shade = mix_color(d.top, "#8a86c4", 0.35)
        ((top, low),) = self.frame["tie"]
        blade = [
            C(-0.08, low + 0.04),
            C(0.08, low + 0.04),
            C(0.2, -4.4),
            C(0, -4.66),
            C(-0.2, -4.4),
        ]
        knot = [C(-0.14, top), C(0.14, top), C(0.08, low), C(-0.08, low)]
        shadow = [C(-0.02, low + 0.04), C(0.2, low - 0.06), C(0.32, -4.4), C(0.1, -4.7)]
        line = {"stroke": self.line, "stroke_width": ink}
        parts = [(shadow, {"fill": shade, "role": "shade"}), (blade, {"fill": d.scarf, **line}),
                 (knot, {"fill": d.scarf, **line})]  # fmt: skip
        flap = [p if i == 1 else C(*p) for i, p in enumerate(self.frame["flap"])]
        parts += [(_side(flap, side), {"fill": d.top, **line}) for side in (-1, 1)]
        ((top, low),) = self.frame["band"]
        strip = 1.2, 2 * math.pi - 1.2, top, low, self.stance, self.frame["slope"][0]
        for points in self.frame["collar"].band(*strip):
            self.body.attach(Shape(Path.smooth(points, closed=True), fill=d.top, **line))
        for points, look in parts:
            if path := self._wear(points):
                self.body.attach(Shape(path, **look))
        natural = self.face.build > 0.5
        folds = [] if natural else [[(0.34, -2.6), (0.36, -3.6), (0.34, -5.3)]]
        if natural:  # A pocket, the shoulder seams, and creases at the armpits and the waist.
            folds += [[(0.5, -2.66), (0.74, -2.69), (0.98, -2.7)],
                      [(-0.62, -4.1), (-0.78, -4.45), (-0.98, -4.7)],
                      [(0.5, -4.3), (0.72, -4.6), (0.98, -4.78)],
                      [(0.3, -2.3), (0.42, -2.42), (0.6, -2.46)],
                      [(-0.32, -2.42), (-0.46, -2.5), (-0.62, -2.5)]]  # fmt: skip
            folds += [
                [(-1.25, -2.5), (-1.06, -2.62), (-0.92, -2.86)],
                [(1.26, -2.95), (1.08, -3.12)],
            ]
        for side in () if natural else (-1, 1):
            folds += [_side([(1.0, -2.62), (0.82, -2.72), (0.7, -2.9)], side),
                      _side([(0.98, -2.9), (0.84, -3.06)], side)]  # fmt: skip
        for fold in folds:
            if path := self._wear(fold, closed=False):
                self.body.attach(Shape(path, stroke=self.line, stroke_width=ink * 0.9, taper="end"))
        behind = [[(-0.9, -2.3), (0, -2.42), (0.9, -2.3)]]
        if natural:
            behind = [[(-1.15, -2.36), (0, -2.3), (1.15, -2.36)], [(0.0, -2.3), (0.0, -3.5)],
                      [(-0.7, -4.2), (-0.86, -4.55)], [(0.6, -4.4), (0.95, -4.75)]]  # fmt: skip
        for line in behind:
            path = self._wear(line, back=True, closed=False)
            if path is None:
                continue
            self.body.attach(Shape(path, stroke=self.line, stroke_width=ink * 0.8, taper="both"))

    def _pose_sailor(self, ink: float):
        """A sailor collar with a stripe, and a scarf tied at the front."""
        d = self.design
        line = {"stroke": self.line, "stroke_width": ink}

        def flap(points, stripe, back=False):
            path = self._wear(points, back)
            if path is None:
                return
            trim = Path.smooth(self.frame["bust"].wrap(stripe, self.stance, 0.02, back))
            trim = Shape(trim, stroke=d.top, stroke_width=0.045, inked=False)
            self.body.attach(Shape(path, trim, fill=d.collar, clip=True, **line))

        flap([C(-0.4, -1.36), (0, -1.42), C(0.4, -1.36), C(1.05, -1.92), C(0.98, -2.86),
              (0, -2.94), C(-0.98, -2.86), C(-1.05, -1.92)],
             [C(0.94, -1.8), C(0.86, -2.72), (0, -2.8), C(-0.86, -2.72), C(-0.94, -1.8)],
             back=True)  # fmt: skip
        for side in (-1, 1):
            collar = [C(0.36, -1.5), (0.72, -1.7), C(1.12, -1.98), (1.0, -2.3), C(0.88, -2.52),
                      (0.45, -2.62), C(0, -2.95), C(0.34, -2.1)]  # fmt: skip
            stripe = [C(1.02, -1.98), (0.9, -2.24), C(0.8, -2.4), (0.4, -2.5), C(0.05, -2.78)]
            flap(_side(collar, side), _side(stripe, side))
        scarf_shade = mix_color(d.scarf, "#4a1040", 0.35)
        flutter = self.hair_sway * 0.1
        for side in (-1, 1):
            tail = [C(0.02, -2.9), (0.26, -3.15), C(0.46 + flutter * side, -3.72),
                    C(0.24 + flutter * side, -3.66), C(0.1 + flutter * side, -3.8),
                    (0.06, -3.3)]  # fmt: skip
            wing = [C(0, -2.86), (0.3, -2.66), C(0.62, -2.72), (0.6, -2.98), C(0.5, -3.14),
                    (0.25, -3.06)]  # fmt: skip
            fold = [C(0, -2.9), (0.3, -2.92), C(0.5, -3.2), C(0.2, -3.2)]
            if path := self._wear(_side(tail, side)):
                self.body.attach(Shape(path, fill=scarf_shade, **line))
            if path := self._wear(_side(wing, side)):
                crease = Path.smooth(
                    self.frame["bust"].wrap(_side(fold, side), self.stance, 0.02), closed=True
                )
                self.body.attach(
                    Shape(path, Shape(crease, fill=scarf_shade, role="shade"), fill=d.scarf,
                          clip=True, **line)
                )  # fmt: skip
        knot = [C(-0.13, -2.75), C(0.13, -2.75), C(0.13, -3.05), C(-0.13, -3.05)]
        if path := self._wear(knot):
            self.body.attach(Shape(path, fill=d.scarf, **line))

    def _pose_head(self):
        head, on, view = self.head, self._on_head, self.view
        self._eyes = self._place_eyes()
        #: Where the nose, mouth, irises and fringe were drawn, for tools that measure the face.
        self._marks = {"nose": [], "mouth": [], "iris": {}, "hair": []}
        # The lock on the far side hangs behind the face.
        self._far_lock = 0 if abs(view.sin) < 0.3 else (1 if view.sin > 0 else -1)
        if self._far_lock and self.design.hair_style in _LOCKS:
            self._pose_locks(far=True)
        elif self._far_lock and view.cos > -0.3:
            lock = _side(_SIDE_LOCK[self.design.hair_style], self._far_lock)
            lock = self._side_lock(lock, self._far_lock, hide=False)
            if _across(lock.path) > 0.34:  # Seen edge-on, it would only be a stray line.
                head.attach(lock)
        ears = {side: self._ear(side) for side in (-1, 1)}
        near = [side for side in ears if side * view.sin < -0.12]
        if self._under_hair is not None:
            head.attach(self._under_hair)
        head.attach(*(ears[side] for side in ears if side not in near))
        face = Shape(
            Path.smooth(self._outline(), closed=True),
            fill=self.skin, clip=True,
        )  # fmt: skip
        head.attach(face, self._face_line())
        locks = _BANGS.get(self.design.hair_style, ())
        if self.design.hair_style in _LOCKS:
            for _, kind, points, _ in self._drawn_locks():
                if kind in ("fringe", "lock"):
                    fallen = _moved(points, 0, -0.11 * self.face.fringe_shadow)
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
            if self.skull.seen([(0.4 * side, -0.5), (0.68 * side, -0.5)], view) > 0.4:
                face.attach(self._blush(side).set_opacity(np.clip(self.blush, 0, 1) * 0.6))
        # Tied hair is tucked behind the ear.
        over = self.design.hair_style == "tied"
        if not over:
            head.attach(*(ears[side] for side in near))
        if view.cos < -0.2:  # From behind, the neck covers the jaw.
            top, middle, _ = self._neck()
            rows = [(-0.3, *top[1:]), middle, (-1.38, *middle[1:])]
            size, up = self.face.head, self.face.neck_length
            ahead = self._slide("head")[0]
            nape = [C(x / size - ahead, (y - up) / size) for x, y in _tube(rows, self.stance)]
            head.attach(
                Shape(Path.smooth(nape, closed=True), fill=self.skin),
                self._ink(nape[:3], 0.035, "start"),
                self._ink(nape[:2:-1], 0.035, "start"),
            )
        if self.skull.seen([(0, -0.5)], view):
            self._pose_nose()
        self._pose_mouth(face)
        sides = [side for side in (-1, 1) if self._eye_seen(side)]
        eyes = Group()
        head.attach(eyes)
        for side in sides:
            self._pose_eye(eyes, side)
        self._pose_front_hair(locks)
        if over:
            head.attach(*(ears[side] for side in near))
        for side in sides:  # Brows show through the fringe, as is usual in anime.
            self._pose_brow(side)

    def _face_line(self) -> Shape:
        """The line around the face. It can stop short of the ear when the head is turned."""
        outline = self._outline()
        open_jaw = self.face.open_jaw * np.clip((self._turned - 8) / 25, 0, 1)
        if not open_jaw or self.view.cos < -0.2:
            return Shape(Path.smooth(outline, closed=True), stroke=self.line, stroke_width=0.035)
        front, half = (1 if self.view.sin > 0 else -1), len(outline) // 2
        right, left = outline[: half + 1], outline[half:]  # Each runs from the crown or the chin.
        seen, jaw = (right, left) if front > 0 else (left[::-1], right[::-1])
        x, length = outline[half][0], 1.9 - 1.3 * open_jaw
        jaw = [p for p in jaw if p[1] < -0.1 and (x - p[0]) * front < length]
        line = Shape(Path.smooth(seen, closed=False), stroke=self.line, stroke_width=0.035)
        line.attach(self._ink([seen[-1], *jaw[1:]], 0.05, "end"))
        return line

    def _part(self, name: str, side: int) -> str:
        return f"{'far' if side * self.view.sin > 0 else 'near'} {name}"

    def _eye_seen(self, side: int) -> bool:
        if self.view.cos < -0.15:  # Past profile, only stray lashes would be left.
            return False
        x, half = 0.47 * self.face.eye_spacing, 0.22 * self.face.eye_width
        across = [(side * (x + half * k / 4), -0.2) for k in range(-4, 5)]
        if side * self.view.sin > 0:
            return self._turned < _LOST
        return self.skull.seen(across, self.view) > 0.5

    def _ear(self, side: int) -> Shape:
        """An ear, which is a flat drawing like the eyes."""
        view, turned = self.view, self._turned
        near = side * view.sin <= 0
        ((x, y),) = _moved(self._in_space([(0.88 * side, -0.22, -0.3)]), *self._slide("ear"))
        wide = float(np.interp(turned, _EAR["turned"], _EAR["width" if near else "far width"]))
        if near:  # On a short face it sits nearer the front, or the head looks stretched.
            front, level = (1 if view.sin >= 0 else -1), -0.21 + self.face.eye_level
            long = level - self._lower(-1.22)
            back = max(self._edge(level) - x * front - 1.38 * long, 0)
            _, (eye, _), narrow, *_ = self._eyes[side]  # It stays clear of the eye.
            clear = eye * front - 0.4 * self.face.eye_width * narrow - wide / 2 - x * front
            back = min(back, max(clear, 0))
            x += front * back * float(np.interp(turned, [40, 85, 95, 125], [0, 1, 1, 0]))
        # Its free edge points away from the face, and from behind it points away from the hair.
        out = side if turned < 130 else -side
        tall = 0.66 * (1 - 0.2 * abs(view.up))
        lean = 0.1 * math.cos(math.radians(turned))

        def on(points):
            placed = [(x + out * ((u - 0.5) * wide + (0.5 - v) * lean), y + (0.5 - v) * tall)
                      for u, v in points]  # fmt: skip
            return [C(*q) if isinstance(p, C) else q for p, q in zip(points, placed, strict=True)]

        rim = on(_EAR["rim"])
        ear = Shape(Path.smooth(rim, closed=True), fill=self.skin, clip=True)
        if turned < 118 and wide > 0.2:
            ear.attach(Shape(Path.smooth(on(_EAR["hollow"]), closed=True), fill=self.skin_shade,
                             role="shade"), self._ink(on(_EAR["hollow"])[:-2], 0.02),
                       self._ink(on(_EAR["fold"]), 0.02))  # fmt: skip
        # The front of the ear grows out of the cheek, so no line separates them.
        if self.design.hair_style == "tied" and near and turned > 12:  # Hair lies behind it.
            ear.attach(self._ink(on(_EAR["front"]), 0.02))
        return Group(ear, self._ink(rim, 0.034))

    def _blush(self, side: int) -> Cel:
        on, y = (
            partial(self._on_eye, side),
            self._lower(-0.5 if self.face.blush_lines else -0.58),
        )
        if not self.face.blush_lines:
            cheek = Path.smooth(on(_circle(0.58 * side, y, 0.2, 0.09)), closed=True)
            return Shape(cheek, fill="#ff7d8c").set_blur(0.05)
        ticks = Group()
        for i in range(5):
            x = (0.42 + 0.065 * i) * side
            tick = self._ink(
                on([(x + 0.02, y + 0.09), (x - 0.01, y - 0.08 + 0.03 * (i % 2))]),
                0.022,
                stroke="#ee5f6e",
            )
            tick.inked = False
            ticks.attach(tick)
        return ticks

    def _pose_nose(self):
        size, y = self.face.nose, self._lower(-0.53) + self.face.nose_level + self._cheat("lift")
        ink = mix_color(self.line, "red", 0.3)
        thin = 0.028 * min(size, 1)
        front, turned = (1 if self.view.sin > 0 else -1), self._turned
        edge = self._edge(y) - 0.05
        if self.face.nostrils:
            for side in (-1, 1):
                mark = [(side * 0.04 * size, y - 0.03 * size), (side * 0.085 * size, y)]
                placed = self._on_head(mark, part="nose")
                # The tip of the nose hides the far nostril.
                hidden = side == front and turned > 28
                over = max(max(x * front for x, _ in placed) - edge, 0)
                placed = _moved(placed, -front * over, 0)
                if self.skull.seen(mark, self.view) > 0.5 and not hidden:
                    self._marks["nose"] += placed
                    self.head.attach(self._ink(placed, thin, stroke=ink))
        # The line of the nose is flat like the eyes. It runs down the far side and turns under
        # the tip. In profile the edge of the face draws the nose.
        if (24 if self.face.nostrils else -1) < turned < 50:
            ((x, y),) = self._on_head([(0, y)], part="nose")
            if not self.face.nostrils:  # The tick stays clear of large eyes.
                y -= 0.07 * min(turned / 35, 1)
            long = np.clip((turned - 10) / 25, 0, 1) if self.face.nostrils else 0.0
            tip = min(x * front + (0.03 + 0.05 * long) * size, edge)
            lines = [[(tip - 0.03 * size, y + 0.04 * size), (tip, y + 0.005 * size),
                      (tip - 0.035 * size, y - 0.04 * size)]]  # fmt: skip
            if self.face.nostrils:  # Two straight strokes: the bridge, and the wing under it.
                lines = [
                    [(tip - 0.075 * size, y + 0.2 * size), (tip - 0.01, y + 0.07 * size)],
                    [(tip, y + 0.035 * size), (tip - 0.055 * size, y - 0.035 * size)],
                ]
                lines = lines[1:] if long < 0.5 else lines
            for line in lines:
                line = [(px * front, py) for px, py in line]
                self._marks["nose"] += line
                self.head.attach(self._ink(line, thin, stroke=ink))

    def _edge(self, y):
        """How far the face reaches, on the side it is turned to, at a height or several."""
        front = 1 if self.view.sin >= 0 else -1
        outline = self._outline()
        half = len(outline) // 2  # The right side runs down from the crown, and the left one up.
        side = outline[half::-1] if front > 0 else outline[half:]
        reach, heights = zip(*((x * front, py) for x, py in side), strict=True)
        return np.interp(y, heights, reach)

    def _aside(self, side: int) -> float:
        """How near an eye is to being seen from the side, from 0 to 1."""
        return float(np.clip((self._turned - 60) / 24, 0, 1)) if side * self.view.sin < 0 else 0.0

    def _pose_eye(self, eyes: Group, side: int):
        on, face = partial(self._on_eye, side), self.face
        cx, cy = 0.47 * face.eye_spacing, -0.21 + face.eye_level
        wide, narrow = face.eye_width, self._eyes[side][2]
        openness = max(self.eye_open, 0) * self.design.lids * (1 - np.clip(self.blink, 0, 1))
        openness *= 1 - np.clip(self.idle_blink, 0, 1)
        # The lids meet on a line that sags, or arches when the eyes smile.
        bend = -0.07 + 0.2 * np.clip(self.eye_smile, 0, 1)
        across = [-0.23, -0.15, 0.0, 0.14, 0.25]
        # An angry lid drops at the inner corner, and a sad one at the outer corner.
        slant = 0.09 * np.clip(self.brow_angle, -1, 1)
        top = [-0.02 - slant * 0.4, 0.18 - slant, 0.29 - abs(slant) * 0.5, 0.24 + slant * 0.6,
               0.05 + slant * 0.3]  # fmt: skip
        bottom = [-0.1, -0.24, -0.29, -0.25, -0.1]
        # From the side an eye is a wedge: the lids stand apart in front and meet at the back.
        aside = self._aside(side)
        across = _mix(across, [-0.17, -0.12, 0.0, 0.14, 0.25], aside)
        top = _mix(top, [0.23 - slant, 0.265 - slant, 0.25 - abs(slant) * 0.5, 0.14, 0.0], aside)
        bottom = _mix(bottom, [-0.25, -0.265, -0.24, -0.17, -0.06], aside)
        shut = [-0.12, -0.12 + bend * 0.65, -0.12 + bend, -0.12 + bend * 0.7, -0.08]
        lid = [s + (t - s) * openness for s, t in zip(shut, top, strict=True)]
        low = [s + (b - s) * min(openness * 1.6, 1) for s, b in zip(shut, bottom, strict=True)]

        def line(heights):
            return on([((cx + x * wide) * side, cy + y * face.eye_height)
                       for x, y in zip(across, heights, strict=True)])  # fmt: skip

        upper, lower = line(lid), line(low)
        if openness > 0.06:
            ring = [C(*upper[0]), *upper[1:-1], C(*upper[-1]), *reversed(lower[1:-1])]
            if aside:  # The eyeball bulges between them.
                (x0, y0), (x1, y1) = lower[0], upper[0]
                bulge = 0.045 * wide * narrow * aside * side
                ring += [C(x0, y0), ((x0 + x1) / 2 - bulge, (y0 + y1) / 2)]
            white = Shape(Path.smooth(ring, closed=True), fill="#fffdfb", clip=True)
            self._pose_iris(white, side, cx, cy, wide)
            shadow = [(x, y - 0.075 * face.eye_height) for x, y in upper]
            cast = [C(*p) for p in reversed([(x, y + 0.2) for x, y in upper])]
            white.attach(Shape(Path.smooth([C(*shadow[0]), *shadow[1:-1], C(*shadow[-1]), *cast],
                                           closed=True), fill="#5a4a7a59"))  # fmt: skip
            eyes.attach(white, self._ink(lower[1:], 0.026))
            if face.lower_lashes:
                for (x, y), lean in zip(lower[1:], (-0.01, 0.0, 0.015, 0.03), strict=True):
                    hair = [(x, y - 0.014), (x + lean * side * narrow, y - 0.042)]
                    eyes.attach(self._ink(hair, 0.014, "end"))
            crease = [(x, y + 0.04 + 0.09 * face.eye_height) for x, y in upper[1:]]
            eyes.attach(self._ink(crease, 0.02, stroke=mix_color(self.line, self.skin, 0.3)))
        # The upper lash is the heaviest line in the face, and flicks out at the corner.
        x, y = upper[-1]
        lift = 0.02 + 0.05 * min(openness, 1) - 0.05 * self.eye_smile
        flick = (x + 0.075 * side * narrow * min(face.lashes, 1), y + lift * min(face.lashes, 1))
        weight = (0.055 + 0.035 * min(openness, 1)) * face.lashes * (0.5 + 0.5 * narrow)
        eyes.attach(Shape(self._lash(upper, flick, weight), fill=self.line, role="ink"))

    def _lash(self, upper, tip, weight) -> Path:
        """A crescent along the lid, thin at the inner corner and thick towards the outer one."""
        rise = [0, 0.6, 0.9, 1.0]
        above = [(x, y + weight * r) for (x, y), r in zip(upper[:-1], rise, strict=True)]
        return Path.smooth(
            [C(*upper[0]), *above[1:], C(*tip), C(upper[-1][0], upper[-1][1] - weight * 0.4),
             *reversed(upper[1:-1])],
            closed=True,
        )  # fmt: skip

    def _pose_iris(self, white: Shape, side: int, cx: float, cy: float, wide: float):
        on = partial(self._on_eye, side)
        face, eyes = self.face, self.design.eyes
        size = self.iris_size * face.iris * self.design.iris
        aside = self._aside(side)
        x = cx * side - 0.01 * side + self.gaze_x * 0.09
        y = cy + self.gaze_y * 0.09
        w, h = 0.165 * size * wide * (1 - 0.4 * aside), 0.255 * size * face.eye_height
        # From the side it touches the front of the eyeball, and stays whole.
        front = (cx - 0.185 * wide + w + 0.013) * side
        x += (front + abs(self.gaze_x) * 0.03 * side - x) * aside

        def oval(dx, dy, rx, ry, **kwargs):
            return Shape(Path.smooth(on(_circle(x + dx, y + dy, rx, ry)), closed=True), **kwargs)

        (gx, gy) = on([(x, y)])[0]
        self._marks["iris"][side] = on(_circle(x, y, w, h))
        dark = mix_color(eyes, "#160d33", 0.62)
        glow = mix_color(eyes, "#f4ffff", 0.55)
        shine = Gradient([dark, eyes, glow], (gx, gy + h * 0.8), (gx, gy - h), stops=[0, 0.5, 1])
        if face.flat_iris:  # Round whatever the shape of the eye, so the lids cut across it.
            h = max(h, 0.155 * size)
            ring = mix_color(eyes, "#120a28", 0.8)
            upper = mix_color(eyes, "#1a1838", 0.45)
            disc = oval(0, 0, w, h, fill=eyes, stroke=ring, stroke_width=0.022, clip=True)
            disc.attach(oval(0, h * 0.95, w * 1.3, h * 0.95, fill=upper),
                        oval(0, 0, w * 0.26, h * 0.26, fill=ring, role="ink"))  # fmt: skip
            white.attach(disc)
            return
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
        arch = 0.24 + 0.08 * self.face.brow_arch
        points = [(0.22, 0.24 - slope), (0.46, arch - slope * 0.1), (0.72, 0.24 + slope * 0.7)]
        spread = self.face.eye_spacing
        lift += self.face.eye_level + self.face.brow_level + 0.3 * (self.face.eye_height - 1)
        points = [(x * spread * side, y + lift) for x, y in points]
        ink = mix_color(self.hair_shade, self.line, 0.75)
        self.head.attach(
            self._ink(
                self._on_eye(side, points),
                0.055 * self.face.brows,
                stroke=ink,
            )
        )

    def _pose_mouth(self, face: Shape):
        front, beside = (1 if self.view.sin > 0 else -1), np.clip((self._turned - 50) / 35, 0, 1)
        edge = self._edge(self._lower(-0.82))

        def on(points):
            """From the side, half of the mouth is seen, running back from the edge of the face."""
            placed = self._on_head(points, part="mouth")
            flat = [front * (edge - 0.34 * (width - x * front)) for x, _ in points]
            placed = [(x + (f - x) * beside, y) for (x, y), f in zip(placed, flat, strict=True)]
            return [C(*q) if isinstance(p, C) else q for p, q in zip(points, placed, strict=True)]

        gape = max(self.mouth_open, 0) + max(self.talk, 0) * 0.75
        width = 0.2 * self.mouth_width * (1 + self.talk_width * max(self.talk, 0))
        width *= self.face.mouth
        y, curl = self._lower(-0.82), self.smile * 0.055 * self.face.mouth * self.face.mouth_curve
        if self.skull.seen([(width * k / 4, y) for k in range(-4, 5)], self.view) < 0.2:
            return
        self._marks["mouth"] = on([(-width, y), (0, y), (width, y)])
        if gape < 0.06:
            points = [(-width, y + curl), (0, y - curl * 0.8), (width, y + curl)]
            face.attach(self._ink(on(points), 0.034))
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
        face.attach(inside)

    def _side_lock(self, lock, side: int, hide: bool = True) -> Shape:
        # From the side it hangs further back, so that it does not cover the eye.
        shift = 0.6 * abs(self.view.sin) if hide else 0
        if self.design.hair_style == "tied":
            shift *= 0.7
        lock, outer = (
            Path.smooth(
                self._blow(self.shell.wrap(lock, self.view, 0.02, shift=by, hide=hide), 0.4),
                closed=True,
            )
            for by in (shift, shift + 0.5)
        )
        shade = Shape(outer, fill=self.hair_shade, role="shade")
        return Shape(lock, shade, fill=self.hair, stroke=self.line, stroke_width=0.032, clip=True)

    def _hang(self, kind: str, points, side: int, far: bool) -> tuple[list, list]:
        """Lay a lock, given by angle and height, on the hair, and cut it at the edge of the head.

        Returns the points on the screen, and which of them are at the root. Both are empty when
        the lock is out of sight.
        """
        view, turned = self.view, self._turned
        if (far and turned > 78) or (kind == "strand" and turned > 105):
            return [], []
        yaw = math.degrees(math.atan2(view.sin, view.cos))
        angle, y = np.array([tuple(p) for p in points]).T
        angle = angle * side
        joined = (y > 0.8) | ((kind == "lock") & (np.abs(angle) > 46))
        if far:  # Behind the face, it fills the space from the cheek to the edge of the head.
            beside = side * np.interp(np.abs(angle), [37, 90], [42, 88]) - yaw
            angle += (beside - angle) * min(turned / 30, 1)
            y = 0.9 + (y - 0.9) * np.clip((78 - turned) / 18, 0, 1)
        elif kind == "side":
            angle += side * np.interp(turned, *_LOCK_TURNS["side"])
        else:
            if kind == "strand":
                swing = np.interp(yaw, *_LOCK_TURNS["strand"])
                angle += swing * np.clip((0.75 - y) / 1.9, 0, 1) ** 1.6
            part = _LOCK_TURNS["messy part" if kind == "fringe" else "part"]
            angle += np.interp(yaw, *part) * np.clip(
                1.15 - np.abs(angle) / (125 if kind == "fringe" else 85), 0, 1
            )
        if kind == "fringe" and turned > 95:  # It runs into the hair at the back.
            joined |= np.abs(angle) > np.interp(turned, [95, 130, 150], [140, 112, 84])
        angle = np.radians(angle)
        angle += 2 * math.pi * round((view.center - angle.mean()) / (2 * math.pi))
        left, right = self.shell.visible(y, view)
        bare = False
        if (
            kind == "fringe"
        ):  # Seen edge-on, the tips would crowd into a dark band, so they even out.
            low = y < 0.7
            level = np.convolve(np.where(low, y, 0.0), np.ones(13) / 13, "same")
            bare = self.design.hair_style == "short" and turned > 60  # No tufts cover its edge.
            flat = (1.0 if bare else 0.85) * np.clip(
                (0.55 - np.cos(angle - view.center)) / 0.35, 0, 1
            )
            y = np.where(low, y + (level - 0.24 - y) * flat, y)
            if not bare:
                joined |= flat > (0.6 if turned < 95 else 0.15)
        seen = (angle > left) & (angle < right)
        if not seen.any() or (kind == "lock" and turned > 75 and seen.mean() < 0.4):
            return [], []
        run, n = [], len(points)
        start = int(seen.argmax()) if seen[-1] or not seen[0] else 0
        for k in range(n):
            i = (start + k) % n
            if seen[i]:
                run.append((angle[i], y[i], isinstance(points[i], C), joined[i]))
            elif seen[i - 1]:  # Follow the edge of the head to where the lock comes back.
                back = next(m for m in range(1, n + 1) if seen[(i + m) % n])
                rows = np.linspace(y[i - 1], y[(i + back) % n], 6)
                hidden = kind == "fringe" and not bare
                edges = self.shell.visible(rows, view)[0 if angle[i] <= left[i] else 1]
                run += [(a, b, q in (0, 5), b > 0.8 or hidden) for q, (a, b) in
                        enumerate(zip(edges.tolist(), rows.tolist(), strict=True))]  # fmt: skip
        angle, y, sharp, root = (np.array(v) for v in zip(*run, strict=True))
        x, y, _ = view.project(*self.shell.at(angle, y, 0.02))
        placed = zip(x.tolist(), y.tolist(), sharp, strict=True)
        return self._blow([C(a, b) if c else (a, b) for a, b, c in placed], 0.6, 0.8), root.tolist()

    def _clear_eyes(self, kind: str, points, side: int = 1) -> list:
        """Move a lock of hair so that it frames the eyes instead of cutting across them."""
        front = 1 if self.view.sin >= 0 else -1
        face, xy = self.face, np.array([tuple(p) for p in points])
        x, y = xy[:, 0] * front, xy[:, 1]
        eyes = {}
        for eye in (-1, 1):
            _, (cx, cy), wide, tall, _ = self._eyes[eye]
            half, high = 0.25 * face.eye_width * wide, 0.29 * face.eye_height * tall
            lash = 0.075 * min(face.lashes, 1) * wide
            ends = sorted(
                (cx * front - eye * front * half, cx * front + eye * front * (half + lash))
            )
            eyes[eye] = *ends, cy, high
        near, far = eyes[-front], eyes[front]
        if self._eye_seen(-front) or self._eye_seen(front):
            level = near[2]
            along = np.linspace(0, len(x), 8 * len(x), endpoint=False)
            edge_x, edge_y = (np.interp(along, range(len(v) + 1), [*v, v[0]]) for v in (x, y))
            if kind == "side":  # The hair beside the face starts where the eye ends.
                left, right, _, high = eyes[side]
                out = 1 if side == front else -1
                end = right if out > 0 else -left
                beside = abs(edge_y - level) < high
                if beside.any():
                    inner, outer = (edge_x * out)[beside].min(), (x * out).max()
                    push = max(end + 0.02 - inner, 0)
                    share = np.clip((outer - x * out) / max(outer - inner, 0.1), 0, 1)
                    x = x + out * push * share * np.clip((0.85 - y) / 0.4, 0, 1)
            elif kind == "strand":  # A long strand hangs between the eyes.
                beside = abs(edge_y - level) < near[3] + 0.05
                if beside.any():
                    room = near[1] + 0.03, far[0] - 0.03 + max(self._turned - _LOST, 0) * 0.04
                    a, b = edge_x[beside].min(), edge_x[beside].max()
                    thin = min(max(room[1] - room[0], 0.1) / (b - a), 1)
                    middle, half = (a + b) / 2, (b - a) / 2 * thin
                    goal = min(max(middle, room[0] + half), max(room[1] - half, room[0] + half))
                    moved = goal + (x - middle) * thin
                    x = x + (moved - x) * np.clip((level + 0.9 - y) / 0.5, 0, 1)
            else:  # The fringe ends at the upper lid.
                for eye, (left, right, cy, high) in eyes.items():
                    if not self._eye_seen(eye):
                        continue
                    away = np.maximum(np.maximum(left - x, x - right), 0)
                    under = np.clip(1 - away / 0.12, 0, 1)
                    lid, reach = cy + high - 0.02, 0.4
                    lowest = y[under > 0].min(initial=lid)
                    if lowest < lid:
                        lifted = lid + reach - (lid + reach - y) * reach / (lid + reach - lowest)
                        y = y + (np.where(y < lid + reach, lifted, y) - y) * under
        placed = zip((x * front).tolist(), y.tolist(), strict=True)
        return [C(*q) if isinstance(p, C) else q for p, q in zip(points, placed, strict=True)]

    def _drawn_locks(self) -> list:
        """The locks around the face that are in sight: whether each is behind it, and what."""
        out = []
        for kind, points in _LOCKS[self.design.hair_style]:
            for side in (-1, 1) if kind == "side" else (1,):
                far = kind == "side" and side == self._far_lock
                placed, root = self._hang(kind, points, side, far)
                if not far and placed:
                    placed = self._clear_eyes(kind, placed, side)
                if len(placed) > 3 and _across(Path.smooth(placed, closed=True)) > 0.1:
                    out.append((far, kind, placed, root))
        return out

    def _pose_locks(self, far: bool):
        for behind, _, points, root in self._drawn_locks():
            if behind != far:
                continue
            fill = mix_color(self.hair, self.hair_shade, 0.5) if far else self.hair
            shape = Path.smooth(points, closed=True)
            if not far:
                self._marks["hair"].append(shape)
            self.head.attach(Shape(shape, fill=fill))
            run, edge = [], zip([*points, points[0]], [*root, root[0]], strict=True)
            for point, inside in edge:  # Lines along the edges, but not across the root.
                if not inside:
                    run.append(point)
                    continue
                if len(run) > 1:
                    self.head.attach(self._ink(run, 0.036))
                run = []
            if len(run) > 1:
                self.head.attach(self._ink(run, 0.036))

    def _fill_forehead(self):
        """In profile the strand stands off the forehead, so hair shows in the gap behind it."""
        front = 1 if self.view.sin > 0 else -1
        for _, kind, points, _ in self._drawn_locks() if self._turned > _LOST else ():
            if kind != "strand":
                continue
            xy = np.array([tuple(p) for p in [*points, points[0]]]) * (front, 1)
            rows, gap = np.linspace(0.9, -0.1, 41), []
            for y, edge in zip(rows, self._edge(rows), strict=True):
                (x0, y0), (x1, y1) = xy[:-1].T, xy[1:].T
                cut = (y0 > y) != (y1 > y)
                x = x0[cut] + (y - y0[cut]) * (x1 - x0)[cut] / (y1 - y0)[cut]
                if len(x) and x.min() > edge:
                    gap.append((edge - 0.005, x.min() + 0.02, y))
            if len(gap) > 2:
                ring = [(a, y) for a, _, y in gap] + [(b, y) for _, b, y in reversed(gap)]
                ring = Path.smooth([C(x * front, y) for x, y in ring], closed=True)
                self.head.attach(Shape(ring, fill=self.hair))

    def _pose_strokes(self):
        """Pen strokes that follow the hair up from the gaps between the locks."""
        for behind, kind, points, root in self._drawn_locks():
            for i in range(2, len(points) - 2):
                gap = isinstance(points[i], C) and points[i][1] > max(
                    points[i - 1][1], points[i + 1][1])  # fmt: skip
                if behind or not gap or any(root[i - 1 : i + 2]):
                    continue
                (x, y), (a, _), (b, _) = points[i], points[i - 1], points[i + 1]
                long = 0.18 + 0.3 * _uneven(i * 3)
                bend = 0.12 * (x - (a + b) / 2) - (0.03 if kind == "side" else 0.2) * x
                self.head.attach(self._ink([(x + bend, y + long), (x + bend * 0.3, y + long / 2),
                                            (x, y)], 0.03, "start"))  # fmt: skip

    def _pose_front_hair(self, locks):
        on, style, view = self._on_hair, self.design.hair_style, self.view
        ink = {"stroke": self.line, "stroke_width": 0.032}
        self.head.attach(self._near_hair)
        if style in _LOCKS:
            self._fill_forehead()
            self._pose_locks(far=False)
            self._pose_strokes()
            locks = ()
        for side in (-1, 1) if style not in _LOCKS else ():
            lock = _side(_SIDE_LOCK[style], side)
            if side != self._far_lock and self.shell.seen(lock, view) > 0.6:
                lock = self._side_lock(lock, side)
                self._marks["hair"].append(lock.path)
                self.head.attach(lock)
        for lock in locks:
            source = lock
            long = min(p[1] for p in lock) < -0.6
            middle = sum(p[0] for p in lock) / len(lock)
            # In profile the fringe swings towards the viewer, so that it still covers the brow.
            swing = -math.copysign(self._cheat("lock"), view.sin) * (1 if long else 0.75)
            if long and middle * view.sin < 0:  # A long lock hangs in front of the near eye.
                swing *= -0.35
            elif middle * view.sin < 0:  # Leave the ear free.
                swing *= min(max((1.0 - abs(middle)) / 0.35, 0), 1)
            if self.shell.seen(lock, view, turn=swing) < (0.3 if style == "messy" else 0.62):
                continue
            lock = self.shell.wrap(lock, view, 0.03, turn=swing)
            lock = self._clear_eyes("fringe", self._blow(lock, 0.6, 0.8))
            shape = Path.smooth(lock, closed=True)
            if _across(shape) < (0.06 if style == "messy" else 0.34):
                continue
            self._marks["hair"].append(shape)
            self.head.attach(Shape(shape, fill=self.hair))
            # The lines fade out towards the roots, so the locks grow out of the crown.
            tip = next(i for i, p in enumerate(lock[1:], 1) if isinstance(p, C))
            for k, edge in enumerate((lock[: tip + 1], lock[: tip - 1 : -1])):
                if style == "messy":  # Short hair is drawn as tips, with few lines above them.
                    (x0, y0), (x1, y1) = edge[0], edge[1]
                    up = 0.15 + 0.6 * _uneven(tip + 7 * k + 31 * locks.index(source))
                    edge = [(x1 + (x0 - x1) * up, y1 + (y0 - y1) * up), *edge[1:]]
                self.head.attach(self._ink(edge, 0.036, "start"))
        shine = Shape(self._hair_edge, clip=True)
        self.head.attach(shine)
        # A band of light around the crown. It belongs to the light, so it stays when hair turns.
        reach = max(p[0] for p in self.cap.outline(view, 12, 24)[:8]) / 1.17
        for start, end in ((-0.78, -0.42), (-0.34, 0.1), (0.18, 0.4), (0.5, 0.8)):
            mid = (start + end) / 2

            def height(x):
                return 0.98 - 0.36 * x * x + 0.5 * view.up * view.cos

            band = [C(start, height(start)), (mid, height(mid) + 0.055), C(end, height(end)),
                    (mid, height(mid) - 0.075)]  # fmt: skip
            band = [C(x * reach, y) if isinstance(p, C) else (x * reach, y)
                    for p in band for x, y in [p]]  # fmt: skip
            band = Path.smooth(band, closed=True)
            shine.attach(Shape(band, fill=self.hair_light, role="light"))
        for line in self._spike_lines:
            self.head.attach(self._ink(self._blow(line, 0.6), 0.03, "end"))
        for angle, top, low in _STREAKS.get(style, ()):
            angle += math.copysign(np.interp(self._turned, *_LOCK_TURNS["side"]), angle)
            a, y = math.radians(angle), np.linspace(top, low, 5)
            if math.cos(a - view.center) > 0.3:
                edges = []
                for wide in (0, 0.09):  # Widest in the middle, and pointed at both ends.
                    around = a + wide * np.sin(np.linspace(0, math.pi, 5))
                    px, py, _ = view.project(*self.shell.at(around, y, 0.02))
                    edges.append(list(zip(px.tolist(), py.tolist(), strict=True)))
                left, right = edges
                blade = [C(*left[0]), *left[1:-1], C(*left[-1]), *right[-2:0:-1]]
                blade = Path.smooth(self._blow(blade, 0.6, 0.8), closed=True)
                self.head.attach(Shape(blade, fill=self.hair_shade, role="shade"))
        for strand in _STRANDS[style]:
            if self.shell.seen(strand, view) > 0.6:
                self.head.attach(self._ink(self._blow(on(strand), 0.6), 0.024))
        for angle, top, low in _FALLS[style]:  # Strands down the sides and back.
            a, b = view.center, math.radians(angle)
            if math.cos(a - b) > 0.35:
                y = np.linspace(top, low, 5)
                around = b + 0.05 * np.sin(y * 2)
                if style == "tied":  # Pulled back to the ribbon.
                    around = np.linspace(b, math.pi + (b - math.pi) * 0.12, 5)
                elif style == "messy":  # Short strokes that sweep away from the middle.
                    sweep = 0.3 if math.sin(b - a) > 0 else -0.3
                    around = b + sweep * np.linspace(0, 1, 5) ** 1.5
                x, y, _ = view.project(*self.cap.at(around, y))
                fall = list(zip(x.tolist(), y.tolist(), strict=True))
                if view.cos <= 0 or low > -1.1:
                    self.head.attach(self._ink(self._blow(fall, 0.2, 0.7), 0.024))
        for wisp in _WISPS.get(style, ()):
            placed = self._in_space(wisp)
            wisp = [C(*p) if i in (0, 2, 4) else p for i, p in enumerate(placed)]
            self.head.attach(Shape(Path.smooth(wisp, closed=True), fill=self.hair, z=-1, **ink))
        if not self.design.ahoge:
            return
        tuft = [C(-0.02, 1.36), (0.02, 1.66), C(0.36, 1.74), (0.14, 1.6), C(0.1, 1.36)]
        # It curls forwards as well as sideways, so it shows from every angle.
        placed = self._in_space([(x, y, x * 0.6) for x, y in tuft])
        tuft = [C(x, y) if isinstance(p, C) else (x, y)
                for p, (x, y) in zip(tuft, placed, strict=True)]  # fmt: skip
        tuft[2] = C(tuft[2][0] + self.hair_sway * 0.12, tuft[2][1])
        self.head.attach(Shape(Path.smooth(tuft, closed=True), fill=self.hair, z=-1, **ink))


def _mix(a, b, t: float) -> list:
    return [p + (q - p) * t for p, q in zip(a, b, strict=True)]


def _across(path: Path) -> float:
    left, _, right, _ = path.bounds()
    return right - left


def _side(points, side: int) -> list:
    """Points drawn for the right of the screen, mirrored when ``side`` is -1."""
    return [C(p[0] * side, p[1]) if isinstance(p, C) else (p[0] * side, p[1]) for p in points]


def _moved(points, x: float, y: float) -> list:
    return [C(p[0] + x, p[1] + y) if isinstance(p, C) else (p[0] + x, p[1] + y) for p in points]


def _mirrored(half) -> list:
    """Close a half outline that runs down from the centre line at the top to the bottom."""
    inner = half[1:-1] if half[-1][0] == 0 else half[1:]
    return [*half, *reversed(_side(inner, -1))]


def _circle(x: float, y: float, rx: float, ry: float, count: int = 8) -> list:
    angles = [2 * math.pi * i / count for i in range(count)]
    return [(x + rx * math.cos(a), y + ry * math.sin(a)) for a in angles]


def _hem(count: int, low: float, high: float) -> list:
    """Pointed ends all the way round. Their widths and lengths are uneven, so that they look
    like locks of hair that were cut by hand."""
    out, step = [], 2 * math.pi / count
    for i in range(count):
        near, far = _uneven(i), _uneven(i + 40)
        tip, notch = (i + 0.2 + 0.35 * near) * step, (i + 0.75 + 0.2 * far) * step
        end = low + (high - low) * 0.5 * far
        # The edges of a lock bow outwards on one side and inwards on the other.
        out += [C(tip, end), (tip + (notch - tip) * 0.7, end + (high - end) * 0.4),
                C(notch, high - (high - low) * 0.25 * near)]  # fmt: skip
    return out


def _uneven(i: float) -> float:
    """A number from 0 to 1 that looks random, and is the same for every frame."""
    return math.sin(i * 12.9898 + 4.1) * 43758.5453 % 1


def _cut(tube) -> list:
    """The outline of a limb that ends in a straight cut."""
    half = len(tube) // 2
    return [C(*p) if i in (half - 1, half) else p for i, p in enumerate(tube)]


def _tube(rows, view: View) -> list:
    """The outline of an upright limb, from rows of height, centre, half width, and depth."""
    left, right = [], []
    for y, x, half, z, deep in rows:
        middle, reach = x * view.cos + z * view.sin, math.hypot(half * view.cos, deep * view.sin)
        left.append((middle - reach, y))
        right.append((middle + reach, y))
    return [*right, *reversed(left)]


# An illustrator does not draw a head as the solid it is. These numbers bend each angle, given in
# degrees away from the viewer, towards what is drawn by hand: the nose sharpens in
# profile, and the fringe swings round to cover the brow.
_CHEATS = {
    "turned": (0, 20, 45, 55, 70, 90),
    "nose": (0.8, 1.0, 1.25, 1.28, 1.12, 1.1),
    "lift": (0.0, 0.02, 0.05, 0.066, 0.09, 0.11),  # The nose and eyes sit higher from the side.
    "chin": (0.0, 0.6, 1.0, 0.72, 0.3, 0.0),
    "lips": (0.0, 0.0, 0.1, 0.35, 0.8, 1.0),
    "lock": (0.0, 0.0, 0.12, 0.24, 0.42, 0.62),
    "back": (1.0, 1.08, 1.12, 1.1, 1.06, 1.0),  # The back of the head is deeper at a half turn.
}

#: Up to this angle, the lower hair of a messy head comes out from behind the ear.
_TUCKED = 84
#: The angle at which the far eye is gone.
_LOST = 66
#: How wide each eye is drawn at each angle, next to its width from the front.
_EYES = {
    "turned": (0, 20, 45, 58, 66, 90, 110),
    "near eye": (1.0, 1.0, 1.0, 0.86, 0.82, 0.7, 0.4),
    "far eye": (1.0, 0.82, 0.52, 0.4, 0.24, 0.2, 0.2),
}

# How far parts of the face slide towards the side the head faces, in head units, at each angle.
# They were read off drawn turnarounds, which move them further than a real head would.
_SLIDES = {
    "turned": (0, 20, 35, 58, 90, 120, 150, 180),
    "head": (0, 0.08, 0.13, 0.12, 0, 0, 0, 0),
    "near eye": (0, -0.06, -0.12, -0.12, -0.17, -0.17, 0, 0),
    "far eye": (0, 0, 0.02, 0.06, 0, 0, 0, 0),
    "nose": (0, 0.0, -0.07, 0.0, 0, 0, 0, 0),
    "mouth": (0, -0.03, -0.07, -0.04, 0, 0, 0, 0),
    "ear": (0, -0.06, -0.12, -0.22, -0.38, -0.2, -0.02, 0),
    "bun": (0, -0.14, -0.3, -0.16, 0, 0, 0, 0),
}  # fmt: skip
# An ear: its width from each angle, and its lines in a box that runs from the face to the free
# edge and from the top down.
_EAR = {
    "turned": (0, 35, 58, 90, 116, 130, 150, 180),
    "width": (0.24, 0.36, 0.39, 0.45, 0.26, 0.14, 0.2, 0.26),
    "far width": (0.24, 0.14, 0.1, 0.1, 0.1, 0.12, 0.2, 0.26),
    "rim": [C(0.06, 0.4), (0.16, 0.14), (0.52, 0.0), (0.9, 0.13), (1.0, 0.4), (0.88, 0.7),
            (0.58, 0.95), (0.3, 1.0), C(0.06, 0.9)],
    "front": [(0.06, 0.4), (0.09, 0.52), (0.15, 0.6), (0.08, 0.7), (0.06, 0.9)],
    "hollow": [(0.3, 0.36), (0.56, 0.31), (0.76, 0.47), (0.64, 0.62), (0.5, 0.7), (0.42, 0.84),
               (0.3, 0.8), (0.4, 0.58)],
    "fold": [(0.26, 0.26), (0.5, 0.12), (0.76, 0.2), (0.84, 0.42)],
}  # fmt: skip
# How far they rise as the head tips up, which crowds them together as a drawing does.
_LIFTS = {
    "pitch": (-35, 0, 35),
    "near eye": (-0.07, 0, 0.05),
    "far eye": (-0.07, 0, 0.05),
    "nose": (-0.04, 0, 0.06),
    "mouth": (-0.01, 0, 0.04),
    "ear": (0.1, 0, -0.1),
}

# The body. Limbs are rows of height, centre and half width across, then centre and half depth.
# Each part is given twice: slim, for a large head, and full, with natural proportions. A style
# blends the two with ``Face.build``. The full body was measured in heads on drawn model sheets:
# the shoulders are about 1.45 heads wide, the chest 1.2 wide and 0.75 deep, and the collar
# starts level with the chin.
_SLIM = {
    "neck": [(-0.5, 0, 0.3, -0.12, 0.32), (-1.2, 0, 0.29, -0.2, 0.31),
             (-1.68, 0, 0.38, -0.2, 0.35)],
    "arm": [(-1.96, 1.05, 0.02, 0, 0.02), (-2.02, 1.09, 0.14, 0, 0.16),
            (-2.09, 1.14, 0.19, 0, 0.22), (-2.2, 1.195, 0.236, 0, 0.275),
            (-2.75, 1.31, 0.3, 0, 0.32), (-3.65, 1.4, 0.31, 0, 0.3), (-5.2, 1.43, 0.31, 0, 0.28)],
    "torso": [(-1.66, 0, 0.3, -0.15, 0.25), (-1.72, 0, 0.6, -0.12, 0.38),
              (-1.82, 0, 0.88, -0.08, 0.48), (-1.94, 0, 1.08, -0.06, 0.55),
              (-2.1, 0, 1.15, -0.05, 0.59), (-2.9, 0, 1.06, 0, 0.62), (-3.7, 0, 0.93, -0.02, 0.54),
              (-4.5, 0, 0.98, -0.04, 0.55), (-5.4, 0, 1.06, -0.04, 0.6)],
    # The surface that clothes are laid on, and the standing collar of a shirt.
    "bust": [[(0.42, -1.1), (0.46, -1.36), (0.86, -1.66), (1.18, -1.98), (1.2, -2.6), (1.14, -3.7),
              (1.2, -5.4)],
             [(0.1, -1.1), (0.16, -1.36), (0.32, -1.66), (0.5, -1.98), (0.62, -2.7), (0.54, -3.7),
              (0.58, -5.4)],
             [(-0.55, -1.1), (-0.58, -1.36), (-0.62, -1.66), (-0.66, -1.98), (-0.66, -2.7),
              (-0.58, -3.7), (-0.66, -5.4)]],
    "collar": [[(0.5, -1.2), (0.52, -1.42), (0.7, -1.85)], [(0.2, -1.2), (0.24, -1.42),
                (0.4, -1.85)],
               [(-0.7, -1.2), (-0.73, -1.42), (-0.76, -1.85)]],
    "band": [(-1.42, -1.84)],  # The top and bottom of the collar at the back.
    "slope": [(0.0, 0.0)],  # How far they drop towards the throat.
    "flap": [(0.42, -1.5), (0.52, -1.54), (0.66, -1.68), (0.74, -2.3), (0.02, -2.04)],
    "tie": [(-1.94, -2.24)],  # The top and bottom of the knot.
}  # fmt: skip
_FULL = {
    "neck": [(-0.2, 0, 0.3, -0.14, 0.32), (-1.2, 0, 0.29, -0.26, 0.31),
             (-1.5, 0, 0.34, -0.3, 0.36)],
    "arm": [(-1.7, 1.03, 0.07, -0.24, 0.1), (-1.82, 1.09, 0.22, -0.25, 0.28),
            (-1.96, 1.18, 0.29, -0.26, 0.37), (-2.2, 1.3, 0.34, -0.28, 0.43),
            (-2.75, 1.47, 0.37, -0.3, 0.46), (-3.65, 1.54, 0.34, -0.26, 0.41),
            (-5.4, 1.55, 0.31, -0.14, 0.35)],
    "torso": [(-1.4, 0, 0.5, -0.36, 0.42), (-1.5, 0, 0.78, -0.32, 0.55),
              (-1.61, 0, 1.04, -0.28, 0.66), (-1.76, 0, 1.24, -0.24, 0.76),
              (-2.0, 0, 1.38, -0.18, 0.84), (-2.9, 0, 1.36, -0.1, 0.9),
               (-3.8, 0, 1.24, -0.06, 0.79),
              (-4.6, 0, 1.18, -0.05, 0.71), (-5.4, 0, 1.22, -0.05, 0.72)],
    "bust": [[(0.5, -1.1), (0.55, -1.36), (1.02, -1.58), (1.46, -1.86), (1.5, -2.6), (1.34, -3.7),
              (1.26, -5.4)],
             [(0.12, -1.1), (0.18, -1.36), (0.38, -1.66), (0.6, -1.98), (0.8, -2.8), (0.74, -3.8),
              (0.67, -5.4)],
             [(-0.78, -1.1), (-0.82, -1.36), (-0.93, -1.66), (-1.02, -1.98), (-1.0, -2.8),
              (-0.85, -3.8), (-0.77, -5.4)]],
    "collar": [[(0.52, -1.1), (0.56, -1.42), (0.78, -1.7)], [(0.14, -1.1), (0.2, -1.42),
                (0.4, -1.7)],
               [(-0.76, -1.1), (-0.8, -1.42), (-0.9, -1.7)]],
    "band": [(-1.16, -1.55)],
    "slope": [(0.3, 0.12)],
    "flap": [(0.45, -1.33), (0.56, -1.39), (0.71, -1.54), (0.65, -2.04), (0.03, -1.8)],
    "tie": [(-1.74, -2.02)],
}  # fmt: skip
#: Pen strokes on the side of the neck.
_TENDONS = [((0.3, -1.22), (0.27, -1.34)), ((0.2, -1.5), (0.1, -1.68))]


@lru_cache(maxsize=64)
def _body(build: float, shoulders: float) -> dict:
    """The shape of the body for a style and a character."""

    def blend(a, b):
        return [tuple(p + (q - p) * build for p, q in zip(m, n, strict=True))
                for m, n in zip(a, b, strict=True)]  # fmt: skip

    def widen(y):  # The shoulders and chest change most, and the neck and waist stay.
        return 1 + (shoulders - 1) * float(np.interp(y, [-5.4, -3.6, -1.9, -1.4], [0.3, 1, 1, 0]))

    out = {}
    for name, slim in _SLIM.items():
        full = _FULL[name]
        if name in ("bust", "collar"):
            side, front, back = (blend(a, b) for a, b in zip(slim, full, strict=True))
            out[name] = Solid([(x * widen(y), y) for x, y in side], front, back)
        else:
            out[name] = blend(slim, full)
    out["torso"] = [(y, x, half * widen(y), z, d) for y, x, half, z, d in out["torso"]]
    broad = 1 + 0.75 * build * max(shoulders - 0.84, 0)
    out["neck"] = [(y, x, half * broad, z, d) for y, x, half, z, d in out["neck"]]
    slight = min(1.0, shoulders)  # Slighter characters have thinner arms too.
    out["arm"] = [(y, x * widen(y), half * slight, z, d) for y, x, half, z, d in out["arm"]]
    return out


# Hair, drawn facing forwards.

# The surface that hair lies on: half its outline from the front, then its front and back edges
# from the side.
_SHELL = {
    "long": ([(0, 1.46), (0.62, 1.3), (1.06, 0.82), (1.17, 0.25), (1.2, -0.6), (1.32, -1.7),
              (1.48, -2.7), (1.62, -3.9)],
             [(0, 1.46), (0.66, 1.26), (1.02, 0.8), (1.05, 0.3), (1.0, -0.2), (0.98, -1.9),
              (0.98, -3.9)],
             [(0, 1.46), (-0.78, 1.26), (-1.24, 0.7), (-1.3, 0.1), (-1.2, -0.6), (-1.12, -1.4),
              (-1.2, -2.5), (-1.36, -3.9)]),
    "bob": ([(0, 1.46), (0.55, 1.33), (0.94, 0.98), (1.13, 0.5), (1.17, 0.12), (1.15, -0.4),
             (1.0, -1.4)],
            [(0, 1.47), (0.58, 1.34), (0.99, 0.98), (1.15, 0.5), (1.12, 0.0), (1.0, -1.4)],
            [(0, 1.47), (-0.7, 1.35), (-1.24, 0.95), (-1.48, 0.35), (-1.38, -0.35), (-0.8, -1.4)]),
}  # fmt: skip
_SHELL["tied"] = _SHELL["loose"] = _SHELL["short"] = _SHELL["bob"]
_SHELL["messy"] = (  # Messy hair stands further off the head, and tapers to the nape.
    [(0, 1.46), (0.59, 1.33), (1.0, 0.98), (1.2, 0.5), (1.24, 0.1), (1.14, -0.4), (0.92, -0.8),
     (0.66, -1.4)],
    [(0, 1.47), (0.62, 1.34), (1.06, 0.98), (1.23, 0.5), (1.2, 0.0), (1.07, -1.4)],
    [(0, 1.47), (-0.78, 1.35), (-1.36, 0.95), (-1.6, 0.35), (-1.5, -0.2), (-1.16, -0.7),
     (-0.6, -1.4)],
)  # fmt: skip

#: The surface of hair that is tied back.
_TIED = ([(0, 1.46), (0.55, 1.33), (0.94, 0.98), (1.13, 0.5), (1.16, 0.12), (1.02, -0.2),
          (0.6, -0.72)],
         [(0, 1.47), (0.58, 1.34), (0.99, 0.98), (1.15, 0.5), (1.02, -0.1), (0.5, -0.72)],
         [(0, 1.47), (-0.7, 1.35), (-1.24, 0.95), (-1.46, 0.35), (-1.24, -0.28),
          (-0.6, -0.72)])  # fmt: skip
#: The ends of the locks below the bun, in space, and the lines on the bun.
_TAIL = [(-0.22, -1.3, -1.3), (0.26, -1.2, -1.36), (0.03, -1.56, -1.46), (-0.05, -1.12, -1.72)]
_BUN = [[(-0.3, 0.1), (-0.05, 0.16), (0.16, 0.02), (0.2, -0.24)],
        [(-0.32, -0.05), (-0.1, 0.0), (0.03, -0.12), (0.02, -0.29)],
        [(-0.1, 0.28), (0.14, 0.22), (0.29, 0.04)]]  # fmt: skip

# Where the hair opens around the face: the angle from the front, in degrees, at each height.
_COVERED = ([-4, -0.2, 0.2, 0.5, 0.72, 0.85], [84, 84, 80, 66, 32, -4])
_EARS_SHOW = (
    [-1.4, -0.6, -0.15, 0.05, 0.14, 0.22, 0.45, 0.72, 0.85],
    [140, 137, 130, 118, 92, 66, 52, 30, -4],
)
_OPENING = {
    "long": _COVERED,
    "loose": _COVERED,
    "messy": (
        [-1.4, -0.8, -0.5, -0.2, 0.0, 0.2, 0.45, 0.72, 0.85],
        [140, 139, 138, 137, 132, 112, 74, 34, 0],
    ),  # fmt: skip
    "short": _EARS_SHOW,
    "tied": ([-0.72, -0.3, 0.0, 0.1, 0.3, 0.72, 0.85], [130, 118, 103, 86, 62, 34, 0]),
}

# The lower edge of the hair: how many points, and the heights they reach down to and rise to.
_HEMS = {"tied": (8, -0.67, -0.655),
         "long": (13, -3.7, -3.25), "loose": (23, -1.42, -0.98),
         "messy": (19, -1.2, -0.84),
         "short": (12, -1.2, -0.85)}  # fmt: skip

# Tufts: the angle from the front in degrees, the height, and the size.
_SPIKES = {
    "long": [],
    "loose": [],
    "tied": [],
    "messy": [],
    "short": [
        *((a, 1.1, 0.16) for a in range(30, 360, 60)),
        *((a, 0.5, 0.18) for a in range(75, 290, 42)),
        *((a, -0.1, 0.18) for a in range(138, 230, 42)),
    ],
}

# Tufts along the outline of the hair on either side: the height, the size, and how far the tip
# rises from a droop.
_RIM = {
    "messy": [
        (0.98, 0.5, 0.5),
        (0.66, 0.44, 0.3),
        (0.42, 0.3, 0.1),
        (0.2, 0.42, 0.05),
        (0.0, 0.46, 0.0),
        (-0.16, 0.36, -0.05),
        (-0.36, 0.4, -0.05),
        (-0.56, 0.36, -0.1),
        (-0.74, 0.34, -0.15),
        (-0.9, 0.28, -0.25),
    ]
}

# Wisps that stand up at the crown, in space.
_WISPS = {
    "messy": [
        [(-0.2, 1.34, 0.1), (-0.26, 1.46, 0.2), (-0.5, 1.62, 0.36), (-0.2, 1.52, 0.12),
         (0.0, 1.36, 0.0)],
        [(-0.04, 1.38, 0.0), (0.14, 1.52, -0.06), (0.42, 1.65, -0.26), (0.25, 1.47, -0.2),
         (0.14, 1.36, -0.14)],
        [(0.14, 1.36, -0.1), (0.4, 1.43, -0.3), (0.66, 1.42, -0.62), (0.42, 1.35, -0.34),
         (0.3, 1.26, -0.2)],
        [(-0.2, 1.36, 0.1), (-0.44, 1.38, 0.3), (-0.62, 1.34, 0.56), (-0.4, 1.32, 0.3),
         (-0.24, 1.26, 0.14)],
    ]
}  # fmt: skip

# Long strands: the angle from the front in degrees, and the heights they run between.
_FALLS = {
    "long": [(a, 0.7, -2.6 - 0.3 * (a % 4)) for a in (132, 155, 178, 201, 228)],
    "loose": [(a, 0.9, -0.5) for a in (104, 132, 158, 186, 218, 256)],
    "messy": [
        (148, 0.3, -0.05),
        (154, 0.24, -0.12),
        (212, 0.12, -0.3),
        (218, 0.2, -0.2),
        (118, 0.62, 0.3),
        (126, 0.55, 0.2),
        (238, 0.6, 0.25),
        (186, -0.45, -0.75),
    ],  # fmt: skip
    "tied": [
        (a, y, -0.42)
        for a, y in (
            (126, 0.6),
            (142, 0.95),
            (160, 0.7),
            (176, 1.0),
            (204, 0.8),
            (220, 0.95),
            (236, 0.6),
        )
    ],
    "short": [(a, 0.8, 0.1) for a in (140, 180, 220)],
}

# Dark streaks on the side locks, which move with them.
_STREAKS = {"tied": [(66, 0.8, -0.3), (-84, 0.7, -0.35)]}
_STREAKS["loose"] = _STREAKS["tied"]

_SIDE_LOCK = {
    "long": [C(0.86, 0.7), (1.12, 0.3), (1.14, -0.5), (1.1, -1.2), C(1.0, -1.9), (0.92, -1.3),
             (0.9, -0.5), (0.86, 0.1)],
}  # fmt: skip


def _spiky(tips, top: float = 0.9) -> list:
    """Two sheets of hair that end in points and meet at a parting.

    ``tips`` holds the ``(angle, y)`` of each point, and the parting is in the widest gap.
    """
    wide = max(range(1, len(tips)), key=lambda i: tips[i][0] - tips[i - 1][0])
    parting = (tips[wide - 1][0] + tips[wide][0]) / 2
    sheets = []
    for part in (tips[:wide], tips[wide:]):
        first, last = part[0][0], part[-1][0]
        start, end = (first - 6, parting) if last < parting else (parting, last + 6)
        out = [C(start, top), C(start, 0.66 if start == parting else part[0][1] + 0.3)]
        for i, (angle, y) in enumerate(part):
            after = part[i + 1] if i + 1 < len(part) else (2 * end - angle, y)
            gap, sweep = (angle + after[0]) / 2, np.clip(angle / 30, -1, 1).item()
            # Two or three strands make a clump, with a deep gap between clumps.
            rise = 0.15 + 0.08 * _uneven(i) if (i + 1) % 3 else 0.34 + 0.2 * _uneven(i + 3)
            root = (gap - 7 * sweep, max(y, after[1]) + rise)
            if gap == parting:
                root = gap, 0.66
            # Both edges bow outwards, so that each strand is a curved blade.
            for (x, high), bow in ((out[-1], 1.6), (root, 1.0)):
                middle = angle + 0.45 * (x - angle) + bow * sweep, y + 0.4 * (high - y)
                out.append(middle)
                if bow > 1:
                    out.append(C(angle, y))
            out.append(C(*root))
        out += [C(end, top), *((a, top) for a in np.linspace(end, start, 7)[1:-1].tolist())]
        sheets.append(("fringe", out))
    return sheets


# Locks around the face, by angle from the front in degrees and by height. A ``side`` lock is drawn
# on both sides, a ``strand`` hangs loose in front of the face, and a ``lock`` joins the hair
# beside it.
_LOCKS = {
    "messy": _spiky([
        (-138, -0.42), (-130, -0.3), (-122, -0.4), (-112, -0.28), (-98, -0.4), (-89, -0.22),
        (-77, -0.44), (-70, -0.3), (-57, -0.28), (-52, -0.12), (-41, -0.12), (-36, 0.06),
        (-30, -0.02), (-20, -0.1), (-15, 0.06), (-3, -0.17), (14, -0.13), (22, 0.04),
        (32, -0.08), (36, 0.05), (42, -0.03), (53, -0.28), (59, -0.15), (69, -0.36),
        (77, -0.24), (89, -0.44), (97, -0.26), (112, -0.36), (121, -0.28), (130, -0.4),
        (138, -0.32),
    ]),
    "short": _spiky([
        (-114, -0.1), (-99, -0.26), (-83, -0.2), (-68, -0.42), (-54, -0.12), (-41, 0.02),
        (-26, 0.08), (-10, 0.0), (18, 0.1), (32, 0.0), (45, 0.08), (56, -0.12), (69, -0.42),
        (84, -0.2), (99, -0.26), (114, -0.1),
    ]),
    "tied": [
        ("lock", [C(-18, 0.95), C(-17, 0.62), (-24, 0.36), C(-41, 0.02), (-50, 0.12), C(-62, 0.3),
                    C(-62, 0.95), (-40, 0.95)]),
        ("lock", [C(0, 0.95), C(1, 0.66), (12, 0.4), (26, 0.2), C(42, 0.0), (50, 0.12), C(62, 0.3),
                    C(62, 0.95), (30, 0.95)]),
        ("strand", [C(-19, 0.95), (-17, 0.62), (-10, 0.2), (3, -0.4), (12, -0.8), C(16, -1.2),
                    (19, -0.75), (14, -0.2), (6, 0.3), C(1, 0.68), C(1, 0.95), (-9, 0.95)]),
        ("side", [C(41, 0.9), (39, 0.4), (37, -0.1), (39, -0.75), C(47, -1.42), (52, -0.95),
                  C(52, -0.42), (59, -0.95), C(62, -1.5), (69, -0.9), C(67, -0.3), (76, -0.75),
                  C(78, -1.3), (89, -0.75), (94, -0.2), C(98, 0.2), C(98, 0.9), (65, 0.9)]),
    ],
}  # fmt: skip
_LOCKS["loose"] = _LOCKS["tied"]
# How far the side locks move back as the head turns, where the end of the strand swings, and where
# the parting goes, in degrees.
_LOCK_TURNS = {
    "side": ([0, 35, 58, 90, 180], [0, 13, 20, 29, 29]),
    "strand": ([-120, -90, -58, -35, 0, 35, 58, 90, 120], [20, 18, -4, -14, 0, 6, -14, -40, -44]),
    "messy part": (
        [-120, -90, -58, -35, 0, 35, 58, 90, 120],
        [18, 52, 28, 12, 0, -24, -34, -54, -20],
    ),
    "part": ([-120, -90, -58, -35, 0, 35, 58, 90, 120], [40, 36, 23, 12, 0, -24, -31, -38, -42]),
}

_BANGS = {
    "long": [
        [C(-1.02, 0.75), (-1.06, 0.3), C(-0.88, 0.01), (-0.74, 0.25), C(-0.5, 0.85)],
        [C(1.02, 0.75), (1.06, 0.3), C(0.88, 0.01), (0.74, 0.25), C(0.5, 0.85)],
        [C(-0.86, 0.85), (-0.72, 0.4), C(-0.46, 0.15), (-0.36, 0.4), C(-0.14, 0.9)],
        [C(0.86, 0.85), (0.74, 0.42), C(0.56, 0.17), (0.36, 0.38), C(0.1, 0.9)],
        [C(-0.42, 0.9), (-0.3, 0.42), C(-0.05, 0.11), (0.06, 0.4), C(0.18, 0.9)],
        [C(0.0, 0.9), (0.14, 0.46), C(0.3, 0.21), (0.34, 0.45), C(0.46, 0.9)],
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

_STRANDS["tied"] = _STRANDS["loose"]
