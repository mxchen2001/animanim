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
    #: How broad the shoulders and chest are. About 0.93 is slight and 1.05 is broad.
    shoulders: float = 1.0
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
        self.head.pos = np.array([0, self.breath * 0.035 + self.face.neck_length])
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
        front = [(0, 1.25), (0.62, 1.02), (0.9, 0.55), (0.94, 0.15), (0.89, -0.16), (0.9, -0.5),
                 (0.87, -0.66), (0.9, -0.75), (0.865, -0.81), (0.88, -0.87), (0.815, -0.95),
                 (0.84, -1.08), (0.77, -1.19), (0.58, -1.22)]  # fmt: skip
        back = [(0, 1.25), (-0.72, 1.02), (-1.08, 0.5), (-1.05, 0.0), (-0.72, -0.48),
                (-0.3, -0.86), (0.0, -1.03), (0.3, -1.16), (0.58, -1.22)]  # fmt: skip
        drop = self.face.nose_level
        nose = ([low(y) + drop for y in (-0.66, -0.6, -0.52, -0.38, -0.2, 0.0)],
                [0, 0.07, 0.2, 0.13, 0.04, 0])  # fmt: skip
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
        self.shell = Solid(*_SHELL[style])
        #: The hair that lies on the skull, which is tighter than the locks when it is tied back.
        self.cap = Solid(*_TIED) if style == "tied" else self.shell

    def _cheat(self, name: str) -> float:
        """How far the drawing departs from the solid head at this angle, to look right."""
        return float(np.interp(self._turned, _CHEATS["turned"], _CHEATS[name]))

    @property
    def _turned(self) -> float:
        """How far the head is turned away from the viewer, in degrees."""
        return math.degrees(math.atan2(abs(self.view.sin), self.view.cos))

    def _held_eye(self, points, lift: float) -> list:
        """The far eye once it nears the edge of the face.

        A solid would crumple it. Here it keeps the shape it had when the head was turned less,
        gets narrower, and slides along just inside the edge.
        """
        side, face = (1 if self.view.sin > 0 else -1), self.face
        held = View(math.radians(_HELD) * side, math.asin(self.view.up))
        middle = (0.47 * face.eye_spacing * side, -0.21 + face.eye_level)
        (x, y), *_ = self.skull.wrap([middle], held, lift)
        edge = min((p[0] * side for p in self.skull.outline(self.view)
                    if abs(p[1] - y) < 0.12 and p[0] * side > 0), default=x * side)  # fmt: skip
        gone = min((self._turned - _HELD) / (_LOST - _HELD), 1)
        inside = x * side + (edge - 0.1 - x * side) * min(gone * 1.4, 1)
        slide = self._slide("face"), self._slide("far eye")
        dx, dy = (sum(v) for v in zip(*slide, strict=True))
        narrow = 1 - 0.45 * gone
        placed = self.skull.wrap(points, held, lift, hide=False)
        return [type(p)((p[0] - x) * narrow + inside * side + dx, p[1] + dy)
                if isinstance(p, C) else ((p[0] - x) * narrow + inside * side + dx, p[1] + dy)
                for p in placed]  # fmt: skip

    def _slide(self, part: str) -> tuple[float, float]:
        """How far a part of the face moves from its place on the solid head, at this angle."""
        turned = self._turned
        pitch = math.degrees(math.atan2(self.view.up, self.view.level))
        x = float(np.interp(turned, _SLIDES["turned"], _SLIDES[part]))
        y = float(np.interp(pitch, _LIFTS["pitch"], _LIFTS[part])) if part in _LIFTS else 0.0
        return x if self.view.sin > 0 else -x, y

    def _on_head(self, points, lift: float = 0, part: str | None = None) -> list:
        """Lay points drawn facing forwards on the head, keeping corners sharp."""
        if part == "far eye" and self._turned > _HELD:
            return self._held_eye(points, lift)
        placed = _moved(self.skull.wrap(points, self.view, lift), *self._slide("face"))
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

        def edge(y):
            angle = np.interp(y, *opening)
            # Long hair falls behind the arms, which shows when the figure is seen from the side.
            return np.radians(angle + 40 * view.sin**2 * np.clip((-1.0 - y) / 0.6, 0, 1))

        def sheet(far):
            parts = self.cap.sheet(view, edge, hem, far)
            return [Path.smooth(self._blow(p, 0.2, 0.7), closed=True) for p in parts]

        ink = {"stroke": self.line, "stroke_width": 0.035}
        inside = mix_color(self.hair, self.hair_shade, 0.35)
        for path in sheet(far=True):
            shade = Path([c * (0.8, 1) + (0, 0.14) for c in path.curves], path.closed)
            self.back_hair.attach(
                Shape(path, Shape(shade, fill=self.hair_shade, role="shade"), fill=inside,
                      clip=True, **ink)
            )  # fmt: skip
        near, away, self._spike_lines = sheet(far=False), [], []
        for spike in _SPIKES[style]:
            path, lines, nearness = self._spike(*spike)
            if nearness > 0:
                near.append(path)
                self._spike_lines += lines
            elif nearness > -0.15:
                away.append(path)
        if away:
            self.back_hair.attach(Shape(join(away), fill=self.hair_shade, **ink))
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
        """A short low ponytail and its ribbon."""
        d, view = self.design, self.view
        locks = []
        for tip in _TAIL:
            (x, y), (tx, ty) = self._in_space([(0.0, -0.46, -0.92), tip])
            tx += self.hair_sway * 0.16
            across, along = ty - y, tx - x
            size = math.hypot(across, along) or 1
            across, along = 0.12 * across / size, 0.12 * along / size
            bow = 0.35 * (tx - x)
            locks.append(Path.smooth([
                C(x - across, y + along), (x + bow - 1.2 * across, (y + ty) / 2 + 0.06),
                C(tx, ty), (x + bow + across, (y + ty) / 2 - 0.06), C(x + across, y - along),
            ], closed=True))  # fmt: skip
        ink = {"stroke": self.line, "stroke_width": 0.032}
        ((x, y),) = self._in_space([(0.0, -0.46, -0.94)])
        tail = Group(Shape(join(locks), fill=self.hair, **ink))
        for lock in locks[::2]:
            tail.attach(Shape(lock, stroke=self.line, stroke_width=0.022))
        ribbon = Shape(Path.smooth(_circle(x, y, 0.13, 0.1), closed=True), fill=d.scarf, **ink)
        tail.attach(ribbon)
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
        rise = 0.9 * size if y > 1.2 else -1.05 * size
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
        throat = [Path.smooth(_cut(_tube(self._neck(), view)), closed=True)]
        if bust.seen(collar, view) > 0.2:
            throat.append(Path.smooth(bust.wrap(collar, view), closed=True))
        chin = self.skull.wrap([(0, self._lower(-1.1))], self.view)[0][0] * self.face.head
        up = self.face.neck_length
        under = [C(-0.9, -0.5), C(chin - 0.55, -1.32 + up), (chin, -1.62 + up * 1.2),
                 C(chin + 0.55, -1.24 + up), C(0.9, -0.5)]  # fmt: skip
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
        # The lock on the far side hangs behind the face.
        self._far_lock = 0 if abs(view.sin) < 0.3 else (1 if view.sin > 0 else -1)
        if self._far_lock and view.cos > -0.3:
            lock = _side(_SIDE_LOCK[self.design.hair_style], self._far_lock)
            lock = self._side_lock(lock, self._far_lock, hide=False)
            if _across(lock.path) > 0.34:  # Seen edge-on, it would only be a stray line.
                head.attach(lock)
        ears = {side: self._ear(side) for side in (-1, 1)}
        near = [side for side in ears if side * view.sin < -0.12]
        head.attach(*(ears[side] for side in ears if side not in near))
        face = Shape(
            Path.smooth(_moved(self.skull.outline(view), *self._slide("face")), closed=True),
            fill=self.skin, stroke=self.line, stroke_width=0.035, clip=True,
        )  # fmt: skip
        head.attach(face)
        locks = _BANGS[self.design.hair_style]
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
        head.attach(*(ears[side] for side in near))
        if view.cos < -0.2:  # From behind, the neck covers the jaw.
            top, middle, _ = self._neck()
            rows = [(-0.3, *top[1:]), middle, (-1.38, *middle[1:])]
            size, up = self.face.head, self.face.neck_length
            nape = [C(x / size, (y - up) / size) for x, y in _tube(rows, self.stance)]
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
        self._pose_front_hair(locks)
        for side in sides:  # Lashes and brows show through the fringe, as is usual in anime.
            self._pose_eye(eyes, side)
            if self.skull.seen([(0.3 * side, 0.2), (0.45 * side, 0.2)], view) == 1:
                self._pose_brow(side)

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
        rim = [(0.93, 0.08, 0.06), (1.0, 0.16, -0.08), (1.08, 0.08, -0.23), (1.07, -0.12, -0.25),
               (0.99, -0.32, -0.14), (0.92, -0.42, 0.0), (0.91, -0.16, 0.06)]  # fmt: skip
        fold = [
            (0.98, 0.04, -0.02),
            (1.05, 0.05, -0.15),
            (1.04, -0.12, -0.17),
            (0.98, -0.26, -0.06),
        ]
        back = -0.3
        rim, fold = ([(x, y, z + back) for x, y, z in part] for part in (rim, fold))
        rim, fold = (self._in_space([(x * side, y, z) for x, y, z in p]) for p in (rim, fold))
        rim, fold = (_moved(part, *self._slide("ear")) for part in (rim, fold))
        ear = Shape(Path.smooth(rim, closed=True), fill=self.skin, stroke=self.line,
                    stroke_width=0.03, clip=True)  # fmt: skip
        if side * self.view.sin < -0.3:
            ear.attach(Shape(Path.smooth(fold, closed=True), fill=self.skin_shade, role="shade"),
                       self._ink(fold, 0.022))  # fmt: skip
        return ear

    def _blush(self, side: int) -> Cel:
        on, y = (
            partial(self._on_head, part=self._part("eye", side)),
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
        size, y = self.face.nose, self._lower(-0.53) + self.face.nose_level
        ink = mix_color(self.line, "red", 0.3)
        thin = 0.028 * min(size, 1)
        # The line along the nose is a short tick from the front, and grows as the head turns.
        turned = min(abs(self.view.sin) * 1.6, 1)
        bridge = [(0.0, y + (0.03 + 0.12 * turned) * size), (0.03 * (1 - turned), y + 0.015 * size),
                  (0.012 * (1 - turned), y - 0.05 * size)]  # fmt: skip
        if self.face.nostrils:
            for side in (-1, 1):
                mark = [(side * 0.04 * size, y - 0.03 * size), (side * 0.085 * size, y)]
                if self.skull.seen(mark, self.view) > 0.5:
                    self.head.attach(self._ink(self._on_head(mark, part="nose"), thin, stroke=ink))
        if not self.face.nostrils or 0.4 < abs(self.view.sin) < 0.75:
            self.head.attach(self._ink(self._on_head(bridge, part="nose"), thin, stroke=ink))

    def _pose_eye(self, eyes: Group, side: int):
        on, face = partial(self._on_head, part=self._part("eye", side)), self.face
        cx, cy = 0.47 * face.eye_spacing, -0.21 + face.eye_level
        far = side * self.view.sin > 0
        wide = face.eye_width * self._cheat("far" if far else "near")
        cx += 0 if far else self._cheat("back")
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
            return on([((cx + x * wide) * side, cy + y * face.eye_height)
                       for x, y in zip(across, heights, strict=True)])  # fmt: skip

        upper, lower = line(lid), line(low)
        if openness > 0.06:
            ring = [C(*upper[0]), *upper[1:-1], C(*upper[-1]), *reversed(lower[1:-1])]
            white = Shape(Path.smooth(ring, closed=True), fill="#fffdfb", clip=True)
            self._pose_iris(white, side, cx, cy, wide)
            shadow = [(x, y - 0.075 * face.eye_height) for x, y in upper]
            cast = [C(*p) for p in reversed([(x, y + 0.2) for x, y in upper])]
            white.attach(Shape(Path.smooth([C(*shadow[0]), *shadow[1:-1], C(*shadow[-1]), *cast],
                                           closed=True), fill="#5a4a7a59"))  # fmt: skip
            eyes.attach(white, self._ink(lower[1:], 0.026))
            if face.lower_lashes:
                for (x, y), lean in zip(lower[1:], (-0.01, 0.0, 0.015, 0.03), strict=True):
                    hair = [(x, y - 0.012), (x + lean * side, y - 0.05)]
                    eyes.attach(self._ink(hair, 0.018, "end"))
            crease = [(x, y + 0.04 + 0.09 * face.eye_height) for x, y in upper[1:]]
            eyes.attach(self._ink(crease, 0.02, stroke=mix_color(self.line, self.skin, 0.3)))
        # The upper lash is the heaviest line in the face, and flicks out at the corner.
        x, y = upper[-1]
        lift = 0.02 + 0.05 * min(openness, 1) - 0.05 * self.eye_smile
        flick = (x + 0.075 * side * min(face.lashes, 1), y + lift * min(face.lashes, 1))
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

    def _pose_iris(self, white: Shape, side: int, cx: float, cy: float, wide: float):
        on = partial(self._on_head, part=self._part("eye", side))
        face, eyes = self.face, self.design.eyes
        size = self.iris_size * face.iris
        x = cx * side - 0.01 * side + self.gaze_x * 0.09
        y = cy + self.gaze_y * 0.09
        w, h = 0.165 * size * wide, 0.255 * size * face.eye_height

        def oval(dx, dy, rx, ry, **kwargs):
            return Shape(Path.smooth(on(_circle(x + dx, y + dy, rx, ry)), closed=True), **kwargs)

        (gx, gy) = on([(x, y)])[0]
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
        points = [(0.22, 0.24 - slope), (0.46, 0.32 - slope * 0.1), (0.72, 0.24 + slope * 0.7)]
        spread = self.face.eye_spacing
        lift += self.face.eye_level + self.face.brow_level + 0.3 * (self.face.eye_height - 1)
        points = [(x * spread * side, y + lift) for x, y in points]
        ink = mix_color(self.hair_shade, self.line, 0.75)
        self.head.attach(
            self._ink(
                self._on_head(points, part=self._part("brow", side)),
                0.055 * self.face.brows,
                stroke=ink,
            )
        )

    def _pose_mouth(self, face: Shape):
        on = partial(self._on_head, part="mouth")
        gape = max(self.mouth_open, 0) + max(self.talk, 0) * 0.75
        width = 0.2 * self.mouth_width * (1 + self.talk_width * max(self.talk, 0))
        width *= self.face.mouth
        y, curl = self._lower(-0.82), self.smile * 0.055 * self.face.mouth * self.face.mouth_curve
        if self.skull.seen([(width * k / 4, y) for k in range(-4, 5)], self.view) < 0.2:
            return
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
        shift = 0.35 * abs(self.view.sin) if hide else 0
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

    def _pose_temple(self, edge, side: int):
        """The hair between the fringe and the ear, which shows when the head turns."""
        angle, y = np.array([p[:2] for p in edge]).T
        angle = np.radians(angle) * side
        if np.cos(angle - self.view.center).mean() < 0.1 or self.view.cos < -0.4:
            return
        x, y, _ = self.view.project(*self.shell.at(angle, y, 0.01))
        placed = zip(x.tolist(), y.tolist(), strict=True)
        points = [C(*p) if isinstance(q, C) else p for p, q in zip(placed, edge, strict=True)]
        points = self._blow(points, 0.4, 0.8)
        self.head.attach(Shape(Path.smooth(points, closed=True), fill=self.hair))
        self.head.attach(self._ink(points[1:-1], 0.032))

    def _pose_front_hair(self, locks):
        on, style, view = self._on_hair, self.design.hair_style, self.view
        ink = {"stroke": self.line, "stroke_width": 0.032}
        self.head.attach(self._near_hair)
        for side in (-1, 1):
            if style in _TEMPLES and side != self._far_lock:
                self._pose_temple(_TEMPLES[style], side)
            lock = _side(_SIDE_LOCK[style], side)
            if side != self._far_lock and self.shell.seen(lock, view) > 0.6:
                self.head.attach(self._side_lock(lock, side))
        for lock in locks:
            source = lock
            long = min(p[1] for p in lock) < -0.6
            middle = sum(p[0] for p in lock) / len(lock)
            # In profile the fringe swings towards the viewer, so that it still covers the brow.
            swing = -math.copysign(self._cheat("lock"), view.sin) * (1 if long else 0.75)
            if middle * view.sin < 0:  # Leave the ear free.
                swing *= min(max((1.0 - abs(middle)) / 0.35, 0), 1)
            if self.shell.seen(lock, view, turn=swing) < (0.3 if style == "messy" else 0.62):
                continue
            lock = self.shell.wrap(lock, view, 0.03, turn=swing)
            lock = self._blow(lock, 0.6, 0.8)
            shape = Path.smooth(lock, closed=True)
            if _across(shape) < (0.06 if style == "messy" else 0.34):
                continue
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


def _tuft_ring(count, y, size, start=0, end=360) -> list:
    """Tufts at uneven places around the head, as angle, height and size."""
    step = (end - start) / count
    return [(start + (i + 0.7 * _uneven(i + y * 7)) * step, y + 0.2 * (_uneven(i + y * 3) - 0.5),
             size * (0.7 + 0.6 * _uneven(i + y * 11))) for i in range(count)]  # fmt: skip


def _fringe(tips, root: float = 0.92, width: float = 0.17) -> list:
    """Narrow pointed locks, from the ``(x, y, size)`` of each tip."""
    locks = []
    for i, (x, y, size) in enumerate(tips):
        top, half = x * 0.84 - 0.08, width * size
        a, b = max(top - half, -1.0), min(top + half, 1.0)
        middle = y + (root - y) * (0.3 + 0.2 * _uneven(i + 20))
        locks.append([C(a, root), (x - half * 0.75, middle), C(x, y), (x + half * 0.5, middle),
                      C(b, root)])  # fmt: skip
    return locks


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
# degrees away from the viewer, towards what is drawn by hand: the nose sharpens in profile, the
# far eye keeps its width for longer, and the near eye narrows and moves back from the nose.
_CHEATS = {
    "turned": (0, 20, 45, 70, 90),
    "nose": (0.8, 1.0, 1.05, 1.1, 1.1),
    "near": (1.0, 1.0, 1.0, 0.92, 0.75),
    "far": (1.0, 1.02, 1.15, 1.25, 1.25),
    "lock": (0.0, 0.0, 0.12, 0.42, 0.62),
    "back": (0.0, 0.0, 0.02, 0.02, 0.0),
}

#: The far eye keeps its drawing from the first angle on, and is gone at the second.
_HELD, _LOST = 38, 66

# How far parts of the face slide towards the side the head faces, in head units, at each angle.
# They were read off drawn turnarounds, which move them further than a real head would.
_SLIDES = {
    "turned": (0, 20, 35, 58, 90, 120, 150, 180),
    "face": (0, 0.08, 0.13, 0.12, 0, 0, 0, 0),
    "near eye": (0, 0, 0, 0.01, 0.05, 0, 0, 0),
    "far eye": (0, -0.03, -0.07, -0.06, 0, 0, 0, 0),
    "near brow": (0, 0, 0.02, 0.02, 0, 0, 0, 0),
    "far brow": (0, -0.03, -0.06, -0.05, 0, 0, 0, 0),
    "nose": (0, 0.03, 0.06, 0.02, 0, 0, 0, 0),
    "mouth": (0, 0, -0.02, 0, 0, 0, 0, 0),
    "ear": (0, 0, -0.02, -0.14, -0.26, -0.18, -0.06, 0),
}  # fmt: skip
# How far they rise as the head tips up, which crowds them together as a drawing does.
_LIFTS = {
    "pitch": (-35, 0, 35),
    "near eye": (-0.07, 0, 0.05),
    "far eye": (-0.07, 0, 0.05),
    "near brow": (-0.09, 0, 0.03),
    "far brow": (-0.09, 0, 0.03),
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
    "neck": [(-0.5, 0, 0.3, -0.16, 0.32), (-1.2, 0, 0.29, -0.26, 0.31),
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
    "bob": ([(0, 1.46), (0.55, 1.33), (0.94, 0.98), (1.13, 0.5), (1.16, 0.12), (1.17, -0.4),
             (1.12, -1.4)],
            [(0, 1.47), (0.52, 1.34), (0.9, 0.98), (1.06, 0.5), (1.03, 0.0), (0.98, -1.4)],
            [(0, 1.47), (-0.6, 1.35), (-1.08, 0.95), (-1.3, 0.35), (-1.2, -0.35), (-0.72, -1.4)]),
}  # fmt: skip
_SHELL["tied"] = _SHELL["loose"] = _SHELL["messy"] = _SHELL["short"] = _SHELL["bob"]

#: The surface of hair that is tied back.
_TIED = ([(0, 1.46), (0.55, 1.33), (0.94, 0.98), (1.13, 0.5), (1.16, 0.12), (1.02, -0.2),
          (0.6, -0.72)],
         [(0, 1.47), (0.52, 1.34), (0.9, 0.98), (1.06, 0.5), (0.95, -0.1), (0.5, -0.72)],
         [(0, 1.47), (-0.6, 1.35), (-1.06, 0.95), (-1.27, 0.35), (-1.1, -0.28),
          (-0.6, -0.72)])  # fmt: skip
#: The ends of the locks in a ponytail, in space.
_TAIL = [(-0.26, -1.22, -1.2), (0.3, -1.12, -1.22), (0.02, -1.42, -1.3), (-0.08, -1.2, -1.5)]

# Where the hair opens around the face: the angle from the front, in degrees, at each height.
_COVERED = ([-4, -0.2, 0.2, 0.5, 0.72, 0.85], [84, 84, 80, 66, 32, -4])
_EARS_SHOW = (
    [-1.4, -0.6, -0.15, 0.05, 0.14, 0.22, 0.45, 0.72, 0.85],
    [140, 137, 130, 118, 92, 66, 52, 30, -4],
)
_OPENING = {
    "long": _COVERED,
    "loose": _COVERED,
    "messy": _EARS_SHOW,
    "short": _EARS_SHOW,
    "tied": _EARS_SHOW,
}

# The lower edge of the hair: how many points, and the heights they reach down to and rise to.
_HEMS = {"tied": (30, -0.72, -0.6),
         "long": (13, -3.7, -3.25), "loose": (23, -1.42, -0.98),
         "messy": (27, -1.16, -0.74),
         "short": (12, -1.2, -0.85)}  # fmt: skip

# Tufts: the angle from the front in degrees, the height, and the size.
_SPIKES = {
    "long": [],
    "loose": [],
    "tied": [],
    "messy": [
        *_tuft_ring(9, 1.02, 0.25),
        *_tuft_ring(9, 0.78, 0.29),
        *_tuft_ring(8, 0.5, 0.29, 72, 288),
        *_tuft_ring(7, 0.15, 0.32, 130, 230),
        *_tuft_ring(7, -0.2, 0.3, 134, 226),
        *_tuft_ring(6, -0.5, 0.26, 134, 226),
    ],
    "short": [
        *((a, 1.1, 0.16) for a in range(30, 360, 60)),
        *((a, 0.5, 0.18) for a in range(75, 290, 42)),
        *((a, -0.1, 0.18) for a in range(138, 230, 42)),
    ],
}

# Wisps that stand up at the crown, in space.
_WISPS = {
    "messy": [
        [(-0.02, 1.34, 0.0), (0.02, 1.48, 0.02), (0.2, 1.58, 0.1), (0.1, 1.46, 0.04),
         (0.14, 1.34, 0)],
        [(0.1, 1.34, -0.1), (0.24, 1.46, -0.1), (0.46, 1.45, -0.16), (0.3, 1.4, -0.1),
         (0.26, 1.3, -0.1)],
        [(-0.05, 1.34, 0.05), (-0.16, 1.44, 0.1), (-0.36, 1.45, 0.22), (-0.22, 1.38, 0.12),
         (-0.2, 1.3, 0.05)],
        [(0.0, 1.34, -0.2), (0.0, 1.46, -0.3), (-0.12, 1.46, -0.5), (-0.02, 1.38, -0.34),
         (0.06, 1.3, -0.2)],
    ]
}  # fmt: skip

# Long strands: the angle from the front in degrees, and the heights they run between.
_FALLS = {
    "long": [(a, 0.7, -2.6 - 0.3 * (a % 4)) for a in (132, 155, 178, 201, 228)],
    "loose": [(a, 0.9, -0.5) for a in (104, 132, 158, 186, 218, 256)],
    "messy": [],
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

_SIDE_LOCK = {
    "loose": [C(0.76, 0.75), (1.1, 0.35), (1.14, -0.4), (1.1, -1.0), C(1.0, -1.56), (0.99, -1.1),
              C(0.93, -1.3), (0.92, -0.9), C(0.84, -1.12), (0.84, -0.6), (0.78, -0.1),
              (0.76, 0.3)],
    "messy": [C(0.84, 0.7), (1.1, 0.3), (1.08, -0.05), C(1.02, -0.5), (0.95, -0.2),
              C(0.88, -0.36), (0.86, 0.1)],
    "long": [C(0.86, 0.7), (1.12, 0.3), (1.14, -0.5), (1.1, -1.2), C(1.0, -1.9), (0.92, -1.3),
             (0.9, -0.5), (0.86, 0.1)],
    "short": [C(0.86, 0.7), (1.14, 0.3), (1.12, -0.15), C(0.96, -0.72), (0.93, -0.3),
              (0.88, 0.1)],
}  # fmt: skip

# The lower edge of the hair before the ear: angles from the front in degrees, and heights.
_TEMPLES = {
    "messy": [C(52, 0.55), C(56, 0.1), (60, -0.12), C(66, -0.36), (69, -0.12), C(73, -0.05),
              (79, -0.22), C(86, -0.42), (87, -0.16), C(91, 0.0), (97, -0.1), C(104, -0.2),
              (107, 0.02), C(116, 0.2), C(116, 0.55)],
    "short": [C(52, 0.55), C(56, 0.1), (66, -0.1), C(74, -0.3), (78, -0.08), C(82, 0.0), (90, -0.1),
              C(98, -0.28), (102, 0.0), C(116, 0.2), C(116, 0.55)],
    "tied": [C(52, 0.6), C(56, -0.1), (60, -0.5), C(64, -1.0), (67, -0.5), C(70, -0.32),
             (74, -0.5), C(79, -0.72), (81, -0.3), C(84, -0.08), (89, -0.12), C(95, -0.3),
             (98, 0.0), C(112, 0.24), C(112, 0.6)],
}  # fmt: skip

_BANGS = {
    "loose": [
        [C(-1.02, 0.75), (-1.08, 0.3), C(-1.0, -0.3), (-0.88, 0.15), C(-0.66, 0.9)],
        [C(1.02, 0.75), (1.08, 0.3), C(1.0, -0.4), (0.86, 0.15), C(0.6, 0.9)],
        [C(-0.84, 0.88), (-0.8, 0.5), C(-0.72, 0.14), (-0.44, 0.5), C(-0.2, 0.95)],
        [C(0.0, 0.92), (0.2, 0.64), (0.48, 0.38), C(0.8, 0.1), (0.8, 0.5), C(0.8, 0.88)],
        [C(-0.36, 0.96), (-0.3, 0.45), (-0.04, -0.05), (0.2, -0.5), C(0.24, -0.98), (0.34, -0.4),
         (0.16, 0.2), C(0.12, 0.96)],
    ],
    "messy": _fringe([
        (-1.04, -0.4, 1), (1.04, -0.34, 1), (-0.97, -0.12, 0.9), (0.96, -0.16, 1),
        (-0.86, -0.32, 0.9), (0.84, -0.02, 1.1), (-0.7, 0.06, 1.2), (0.74, -0.2, 0.8),
        (-0.6, -0.12, 0.7), (0.52, 0.12, 1.3), (-0.42, 0.16, 1.2), (0.36, -0.06, 0.9),
        (-0.3, -0.16, 0.9), (0.14, 0.2, 1.2), (-0.1, 0.1, 1.0), (0.05, -0.08, 0.7),
    ]),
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

# Hair that is tied back keeps the same locks around the face.
_BANGS["tied"], _STRANDS["tied"] = _BANGS["loose"], _STRANDS["loose"]
# The locks beside the face are narrower, so that the ears show.
_SIDE_LOCK["tied"] = [
    *(C(0.72, 0.78), (0.98, 0.4), (1.03, -0.3), (1.0, -0.9), C(0.93, -1.5), (0.91, -1.0)),
    *(C(0.85, -1.22), (0.84, -0.7), C(0.78, -0.92), (0.79, -0.3), (0.74, 0.3)),
]
