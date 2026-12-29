"""Key drawings: a character drawn stroke by stroke, the way a key animator or manga artist does.

The solid head and body only say where things are. Everything that is seen is a pen stroke laid
over them, with the weight that a pen would give it: heavy around the figure and under the chin,
thin inside the face, and flicked at the ends. Shadows can be built from strokes too.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import numpy as np

from .cel import Group, Shape
from .color import color, mix_color
from .drawing import circle_points, cut_ends, to_side, tube_outline, uneven
from .geometry import Corner, Path, sample_curves
from .pen import CONTOUR, FLICK, SWEEP, Nib, hatching, pen
from .style import Face
from .tresses import TressParts

C = Corner


def inked_face(face: Face) -> Face:
    """The proportions of an inked character: a long face, calm eyes and a full body."""
    big = float(np.clip((face.head - 1) / 0.5, 0, 1))  # A super-deformed style keeps its size.
    if big:
        return replace(face, open_jaw=0.35, neck_length=-0.32)
    return replace(
        face, head=0.88, build=1.0, width=0.95, chin=1.13, jaw=0.92, neck=1.32, neck_length=0.16,
        neck_lines=True, open_jaw=0.35, eye_width=1.02, eye_spacing=0.97, eye_height=0.56,
        iris=0.8, brow_level=0.0, brow_arch=0.4, nose_level=-0.05, nostrils=True,
        blush_lines=True, mouth=0.9, mouth_curve=0.6, lashes=1.0, fringe_shadow=0.6,
    )  # fmt: skip


class InkedParts(TressParts):
    """Draws the head, hair and clothes of a character with a pen."""

    _edge_now: tuple | None = None

    def _outline(self) -> list:
        """The edge of the face, which many parts ask for, so it is kept for the whole drawing."""
        if not self.inked:
            return super()._outline()
        key = (self.view.sin, self.view.cos, self.view.up, self.face)
        if self._edge_now is None or self._edge_now[0] != key:
            self._edge_now = key, super()._outline()
        return self._edge_now[1]

    def _pose_inked(self, style):
        self.hatch = style.line.hatching
        level = float(color(self.design.hair)[:3] @ (0.3, 0.59, 0.11))
        self._black_hair = bool(self.hatch) and level < 0.36
        self.hair_gloss = color("white")
        self.hair = color(self.design.hair)
        self.hair_shade = mix_color(self.design.hair, "#1c1440", 0.38)
        self.hair_light = mix_color(self.design.hair, "#ffffff", 0.34)
        if self.hatch:  # On paper, hair is solid black, a grey tone, or left white.
            tone, dark = ("#9c9c9c", "#7c7c7c") if level < 0.5 else ("#ffffff", "#8e8e8e")
            if self._black_hair:
                tone = dark = "#000000"
            self.hair, self.hair_light, self.hair_depth = color(tone), color("white"), 0
            self.hair_shade = color(dark)
        self._eyes = self._place_eyes()
        self._marks = {"nose": [], "mouth": [], "iris": {}, "hair": []}
        behind, self._front_locks = self._pose_tresses()
        if self._cut.locks:
            self.back_hair.attach(*self._gathered(False), behind, self._scalp(False))

    def _scalp(self, front: bool) -> Group:
        """The hair that lies on the skull, under the locks."""
        out = Group()
        tone = self._tone(0.3)
        if not front:
            # Over the forehead it stays behind the face, and at the back it is the edge.
            points, angle, high = self._shell_now.outline(self.view, spots=True)
            away = np.abs((angle + np.pi) % (2 * np.pi) - np.pi)
            ring = [p for p, a, y in zip(points, away, high, strict=True)
                    if y > 0.75 or (y > -0.2 and a > 1.35)]  # fmt: skip
            lowest = sorted(range(len(ring)), key=lambda i: ring[i][1])[:2]
            ring = [C(*p) if i in lowest else p for i, p in enumerate(ring)]
            path = Path.smooth(ring, closed=True)
            return Group(self._edge_of(path), Shape(path, fill=tone))
        line = self._cut.hairline

        def edge(y):
            return np.interp(y, [-0.9, -0.3, 0.1, line - 0.12, line, line + 0.02],
                             [1.9, 1.75, 1.25, 0.95, 0.5, 0.0])  # fmt: skip

        hem = [C(a, self._lower(self._cut.nape) + 0.1 * abs(np.cos(a / 2)) + 0.07 * (i % 2))
               for i, a in enumerate(np.linspace(0, 6.283, 27))]  # fmt: skip
        for part in self.skull.sheet(self.view, edge, hem, lift=0.03):
            out.attach(Shape(Path.smooth(part, closed=True), fill=tone))
        for angle, y, _ in self._cut.tail:
            out.attach(self._combed(np.radians(angle), y))
        return out

    def _combed(self, angle: float, y: float) -> Group:
        """Strokes along hair that is pulled back, from its edge to where it is tied."""
        out, shell = Group(), self._shell_now
        ink = self._hair_ink()
        for i in range(62):
            above, turn = i >= 34, angle - 2.3 + 4.6 * (i + 0.6 * uneven(i + 3)) / 34
            if above:  # From the crown down, and not from the edge of the hair up.
                turn = angle - 1.3 + 2.6 * (i - 34 + 0.6 * uneven(i + 3)) / 28
            away = abs(turn - angle)
            start = np.interp(away, [0, 0.7, 1.5, 2.3], [-0.72, -0.62, 0.2, 0.95])
            start = 1.15 if above else start
            first, last = 0.02 + 0.35 * uneven(i + 40), 0.72 + 0.2 * uneven(i + 60)
            t = np.linspace(first, last, 7)
            a, h = turn + (angle - turn) * t**1.3, start + (y - start) * t
            rise = 0.35 * np.sin(np.pi * t) * np.clip(away - 0.6, 0, 1)
            px, py, _ = self.view.project(*shell.at(a, np.minimum(h + rise, 1.3), -0.02))
            seen = np.cos(a - self.view.center) > 0.1
            if seen.sum() > 3:
                run = np.stack([px, py], axis=1)[seen].tolist()
                out.attach(pen(run, 0.018, SWEEP, **ink))
        return out

    def _hair_ink(self) -> dict:
        if self._black_hair:
            return {"stroke": self.hair_gloss, "inked": False}
        return {"stroke": self.line}

    def _pose_inked_head(self):
        head, view = self.head, self.view
        ears = {side: self._ear(side) for side in (-1, 1) if self.ear_shape.rim}
        near = [side for side in ears if side * view.sin < -0.12]
        head.attach(*(ears[side] for side in ears if side not in near))
        edge = Path.smooth(self._outline(), closed=True)
        face = Shape(edge, fill=self.skin, clip=True)
        head.attach(face)
        lines = self._face_line()
        for line in lines.children:
            line.stroke_width = 0.052
            line.taper = CONTOUR if line.taper is None else Nib(0.5, 0.2, 0.8, 0.5)
        if self._cut.locks:
            self._fringe_shadow(face)
        head.attach(lines)
        for side in (-1, 1):
            cheek = [(0.4 * side, -0.5), (0.68 * side, -0.5)]
            if view.cos > -0.2 and self.skull.seen(cheek, view) > 0.4 and self.blush > 0.3:
                face.attach(self._blush(side).set_opacity(np.clip(self.blush, 0, 1) * 0.8))
        if self.skull.seen([(0, -0.5)], view):
            self._pose_nose()
        self._pose_mouth(face)
        sides = [side for side in (-1, 1) if self._eye_seen(side)]
        for side in sides:
            head.attach(self._ink_eye(side))
        if self._cut.locks:
            head.attach(self._scalp(True))
        head.attach(*(ears[side] for side in near))
        self._extras_under_hair()
        head.attach(self._front_locks, *self._gathered(True))
        for side in sides:
            self._ink_brow(side)
        self._extras_over_hair(None)
        for part in ears.values():
            _ink_edges(part)

    def _fringe_shadow(self, face: Shape):
        """What the locks at the front throw on the face, moved down and away from the light."""
        fallen = Group()
        for leaf in self._front_locks.children:
            if isinstance(leaf, Shape) and leaf.clip:
                path = Path([c + (0.03, -0.09) for c in leaf.path.curves], leaf.path.closed)
                fallen.attach(Shape(path, fill=self.skin_shade, role="shade"))
        face.attach(fallen)

    def _gathered(self, front: bool) -> list[Group]:
        """Buns and tails, where hair is tied."""
        out = []
        for angle, y, long in self._cut.tail:
            a = np.radians(angle)
            x0, z0 = 1.12 * np.sin(a), 1.32 * np.cos(a)
            ahead = z0 * self.view.cos - x0 * self.view.sin
            if (ahead > 0) != front:
                continue
            ((x, y),) = self._in_space([(x0, y, z0)])
            out.append(self._bun(x, y) if not long else self._tail(x, y, long))
        return out

    def _bun(self, x: float, y: float) -> Group:
        ring = circle_points(x, y, 0.4, 0.37, 12)
        ring = [(px * (1 + 0.02 * uneven(i)), py) for i, (px, py) in enumerate(ring)]
        bun = Group(Shape(Path.smooth(ring, closed=True), fill=self._tone(0.2), stroke=self.line,
                          stroke_width=0.045))  # fmt: skip
        ink = self._hair_ink()
        for i in range(7):  # Strands wind around it.
            lean = -0.3 + 0.1 * i
            points = [(x - 0.36 + 0.05 * i, y - 0.12 + lean * 0.5), (x + lean * 0.3, y + lean),
                      (x + 0.3, y + 0.1 + lean * 0.6)]  # fmt: skip
            bun.attach(pen(points, 0.02, SWEEP, **ink))
        return bun

    def _tail(self, x: float, y: float, long: float) -> Group:
        locks, out = [], Group()
        t = np.linspace(0, 1, 15)
        side = -1 if self.view.sin >= 0 else 1
        away = side * (0.25 + 0.55 * abs(self.view.sin))
        for i in range(7):
            u = (i - 3) / 3
            px = x + away * np.sin(t * 1.7) + u * 0.3 * np.sin(np.pi * t**0.7) ** 0.8
            px = px + self.hair_sway * t**1.6 * 0.7
            py = (
                y
                + 0.22 * np.sin(np.pi * np.clip(t * 3, 0, 1))
                - long * (0.86 + 0.14 * uneven(i)) * t
            )
            spine = np.stack([px, py], axis=1)
            way = np.gradient(spine, axis=0)
            way /= np.linalg.norm(way, axis=1)[:, None]
            half = 0.2 * (t + 0.12) ** 0.5 * (1 - t) ** 0.6 / 0.62
            locks.append({"spine": spine, "normal": np.stack([-way[:, 1], way[:, 0]], axis=1),
                          "half": half, "facing": 0.2, "layer": 0, "index": 200 + i,
                          "run": 0.3 + long * t})  # fmt: skip
        self._draw_locks(out, [locks[i] for i in (0, 6, 1, 5, 2, 4, 3)])
        return out

    # The body

    def _pose_inked_body(self):
        """The neck, shoulders and arms, then the clothes."""
        d, view, body = self.design, self.stance, self.body
        self.frame = frame = {**self.frame, "arm": _arm(self.frame, d.shoulders)}
        shade = mix_color(d.top, "#8a86c4", 0.35)
        facing = view.cos > -0.05
        near = None if abs(view.sin) < 0.3 else (-1 if view.sin > 0 else 1)
        arms = {}
        for side in (-1, 1):
            rows = [(y, x * side, half, z, deep) for y, x, half, z, deep in frame["arm"]]
            arms[side] = Path.smooth(cut_ends(tube_outline(rows, view)), closed=True)
        trunk = Path.smooth(cut_ends(tube_outline(frame["torso"], view)), closed=True)
        whole = [arms[side] for side in arms if side != near] + [trunk]
        cloth = Group(*(self._edge_of(p) for p in whole))  # Heavy lines under all the fills.
        for i, path in enumerate(whole):
            part = Shape(path, fill=d.top, clip=True)
            self._shade_cloth(part, path, shade, arm=i < len(whole) - 1)
            cloth.attach(part)
        neck = self._ink_neck()
        body.attach(*((cloth, neck) if facing else (neck, cloth)))
        for side in arms:
            if side != near:
                self._armpit(side, facing)
        if near is not None:
            path = arms[near]
            part = Shape(path, fill=d.top, clip=True)
            self._shade_cloth(part, path, shade, arm=True)
            body.attach(part)
            for run, out in _down_arm(path, -near if facing else near):
                nib = Nib(0.12, 0.05, 0.6, 0.7) if out else Nib(0.5, 0.05, 0.8, 0.5)
                body.attach(pen(run, 0.055, nib, self.line))
        if d.outfit == "shirt":
            self._ink_shirt(shade)
        else:
            start = len(body.children)
            self._pose_sailor(0.035)
            clothes = Group(*body.children[start:])
            body.attach(clothes)
            _ink_edges(clothes)
        self._ink_sleeves(arms, near)

    def _edge_of(self, path: Path) -> Shape:
        return Shape(path, stroke=self.line, stroke_width=0.088)

    def _shade_cloth(self, part: Shape, path: Path, shade, arm: bool):
        """The side of a limb or the chest that is turned from the light, which is on the left."""
        left, _, right, _ = path.bounds()
        move = (0.7 if arm else 0.84) * (right - left)
        dark = Path([c + (move, -0.2) for c in path.curves], path.closed)
        if not self.hatch:
            part.attach(Shape(dark, fill=shade, role="shade"))
        else:
            part.attach(hatching(dark, 24, 0.07, 0.02, self.line, fade=0.7, seed=3))

    def _ink_neck(self) -> Group:
        view = self.stance
        rows = self._neck()
        rows = [(rows[0][0] + 0.2, *rows[0][1:]), *rows]
        tube = Path.smooth(cut_ends(tube_outline(rows, view)), closed=True)
        out = Group(self._edge_of(tube))
        pit = self.frame["flap"][-1][1] - 0.06
        chest = [C(-0.3, -1.3), (-0.5, -1.5), C(-0.68, -1.75), C(0, pit),
                 C(0.68, -1.75), (0.5, -1.5), C(0.3, -1.3)]  # fmt: skip
        if view.cos > 0.1:
            chest = self.frame["bust"].wrap(chest, view)
            out.attach(Shape(Path.smooth(chest, closed=True), fill=self.skin))
        size, up = self.face.head, self.face.neck_length
        front = 1 if self.view.sin >= 0 else -1
        lean = 0.1 * front * min(self._turned / 40, 1)
        under = Path.smooth([((x + self._ahead / 1) * size - lean + 0.05, y * size + up - 0.34)
                             for x, y in self._outline()], closed=True)  # fmt: skip
        skin = Shape(tube, fill=self.skin, clip=True)
        if view.cos > -0.2:
            if not self.hatch:
                skin.attach(Shape(under, fill=self.skin_shade, role="shade"))
            else:
                skin.attach(hatching(under, 58, 0.05, 0.022, self.line, seed=1))
        out.attach(skin)
        if view.cos > 0.2:
            for side in (-1, 1):  # The tendons, and the pit between the collarbones.
                cord = [(0.3 * side, -1.3), (0.2 * side, -1.5), (0.07 * side, -1.72)]
                bone = [(0.1 * side, -1.78), (0.24 * side, -1.74), (0.38 * side, -1.62)]
                for line, width in ((cord, 0.026), (bone, 0.03)):
                    if self.frame["bust"].seen(line, view) > 0.9:
                        out.attach(pen(self.frame["bust"].wrap(line, view), width, SWEEP,
                                       self.line))  # fmt: skip
        return out

    def _on_cloth(self, points, width: float, nib: Nib = FLICK, back: bool = False):
        """A pen stroke on the clothes, if it is in sight."""
        if self.frame["bust"].seen(points, self.stance, back) < 0.95:
            return
        placed = self.frame["bust"].wrap(points, self.stance, 0.02, back)
        self.body.attach(pen(placed, width, nib, self.line))

    def _armpit(self, side: int, facing: bool):
        """The line between a sleeve and the chest, and the folds that run out of it."""
        s = side * self.design.shoulders
        for points, width in (
            ([(1.22 * s, -4.6), (1.16 * s, -3.6), (1.1 * s, -2.95), (1.0 * s, -2.62)], 0.05),
            ([(1.12 * s, -2.98), (0.98 * s, -2.78), (0.8 * s, -2.7)], 0.034),
            ([(1.13 * s, -3.1), (0.95 * s, -3.02), (0.76 * s, -3.08)], 0.03),
            ([(1.14 * s, -3.3), (1.0 * s, -3.36), (0.88 * s, -3.5)], 0.024),
        ):
            self._on_cloth(points, width, back=not facing)

    def _ink_sleeves(self, arms: dict, near: int | None):
        """Creases across the sleeves, which bunch up at the elbow."""
        for side, path in arms.items():
            left, _, right, _ = path.bounds()
            seen = 0.35 if side == near else 0.0
            if near is not None and side != near and abs(self.stance.sin) > 0.6:
                continue
            middle, half = (left + right) / 2, (right - left) / 2
            out = side if self.stance.cos > 0 else -side
            for y, a, b, drop, width in _CREASES:
                if a < 0 and y > -3.2 and side != near:  # The folds of the armpit are there.
                    continue
                x0, x1 = middle + out * half * a * 0.9, middle + out * half * b * 0.9
                points = [(x0, y), ((x0 + x1) / 2, y + drop * 0.7), (x1, y + drop)]
                self.body.attach(pen(points, width, FLICK, self.line))
            if seen:  # The seam where the sleeve is sewn on.
                seam = [(middle - half * 0.75, -2.45), (middle - half * 0.2, -1.98),
                        (middle + half * 0.45, -1.86)]  # fmt: skip
                if self.stance.sin > 0:
                    seam = [(2 * middle - x, y) for x, y in seam]
                self.body.attach(pen(seam, 0.022, SWEEP, self.line))

    def _ink_shirt(self, shade):
        """A collared shirt with a tie, its seams, and the folds that hang from the collar."""
        d, view, wear = self.design, self.stance, self._wear
        ((top, low),) = self.frame["tie"]
        line = {"stroke": self.line, "stroke_width": 0.038}
        blade = [C(-0.075, low + 0.04), C(0.075, low + 0.04), (0.13, -3.2), C(0.2, -4.4),
                 C(0, -4.66), C(-0.2, -4.4), (-0.12, -3.2)]  # fmt: skip
        knot = [C(-0.14, top), C(0.14, top), C(0.08, low), C(-0.08, low)]
        shadow = [C(0.0, low), C(0.17, low - 0.1), (0.25, -3.3), C(0.3, -4.4), C(0.1, -4.7)]
        flap = [p if i == 1 else C(*p) for i, p in enumerate(self.frame["flap"])]
        clothes = Group()
        ((high, base),) = self.frame["band"]
        strip = 1.2, 2 * np.pi - 1.2, high, base, view, self.frame["slope"][0]
        for points in self.frame["collar"].band(*strip):
            clothes.attach(Shape(Path.smooth(points, closed=True), fill=d.top, **line))
        placket = [[(0.2, low - 0.2), (0.21, -3.4), (0.22, -5.3)]]
        for points in placket:
            self._on_cloth(points, 0.022, SWEEP)
        for i in range(3):
            y = -2.75 - 0.85 * i
            spot = [(0.27, y), (0.31, y + 0.035), (0.35, y), (0.31, y - 0.035)]
            if (path := wear(spot)) and self.frame["bust"].seen(spot, view) == 1:
                clothes.attach(Shape(path, fill=d.top, stroke=self.line, stroke_width=0.016))
        tie = {"fill": d.scarf, **line}
        for points, look in ((shadow, {"fill": shade, "role": "shade"}), (blade, tie), (knot, tie)):
            if path := wear(points):
                clothes.attach(Shape(path, **look))
        for side in (-1, 1):
            fallen = [type(p)(p[0] * 1.02, p[1] - 0.1) if isinstance(p, C) else (p[0], p[1] - 0.1)
                      for p in flap]  # fmt: skip
            if path := wear([C(*p) if isinstance(p, C) else p for p in to_side(fallen, side)]):
                if not self.hatch:
                    clothes.attach(Shape(path, fill=shade, role="shade"))
                else:
                    clothes.attach(hatching(path, 38, 0.055, 0.02, self.line, seed=5))
            if path := wear(to_side(flap, side)):
                clothes.attach(Shape(path, fill=d.top, **line))
        self.body.attach(clothes)
        _ink_edges(clothes)
        for points, width in _FOLDS:
            self._on_cloth(points, width)
        for points, width in _BACK_FOLDS:
            self._on_cloth(points, width, back=True)

    # The face

    def _ink_eye(self, side: int) -> Group:
        """An eye: the lid as a heavy, spiked shape, the crease over it, and the iris."""
        on, face, shape = partial(self._on_eye, side), self.face, self.eye_shape
        cx, cy = 0.47 * face.eye_spacing, -0.21 + face.eye_level
        wide, narrow, aside = face.eye_width, self._eyes[side][2], self._aside(side)
        shut = np.clip(self.blink, 0, 1), np.clip(self.idle_blink, 0, 1)
        openness = 0.95 * max(self.eye_open, 0) * self.design.lids * (1 - shut[0]) * (1 - shut[1])
        slant = 0.1 * np.clip(self.brow_angle, -1, 1)
        across = np.array([-0.235, -0.17, -0.04, 0.11, 0.255])
        top = np.array(shape.upper) + slant * np.array([-0.5, -1.0, -0.4, 0.4, 0.3])
        low = np.array(shape.lower, dtype=float)
        if aside:
            across += (np.array([-0.18, -0.13, -0.01, 0.13, 0.25]) - across) * aside
            top += (np.array([0.2, 0.25, 0.23, 0.13, 0.0]) - top) * aside
            low += (np.array([-0.24, -0.26, -0.23, -0.16, -0.06]) - low) * aside
        bend = -0.09 + 0.24 * np.clip(self.eye_smile, 0, 1)
        closed = np.array([-0.12, -0.12 + bend * 0.7, -0.12 + bend, -0.12 + bend * 0.6, -0.1])
        lid = closed + (top - closed) * openness
        floor = closed + (low - closed) * min(openness * 1.5, 1)

        def row(heights, lift=0.0):
            up = cy + lift
            return on([((cx + x * wide) * side, up + y * face.eye_height + x * shape.tilt * wide)
                       for x, y in zip(across, heights, strict=True)])  # fmt: skip

        upper, lower = row(lid), row(floor)
        eye = Group()
        if openness > 0.08:
            ring = [C(*upper[0]), *upper[1:-1], C(*upper[-1]), *reversed(lower[1:-1])]
            if aside:
                (x0, y0), (x1, y1) = lower[0], upper[0]
                bulge = 0.045 * wide * narrow * aside * side
                ring += [C(x0, y0), ((x0 + x1) / 2 - bulge, (y0 + y1) / 2)]
            white = Shape(Path.smooth(ring, closed=True), fill="#fffdfb", clip=True)
            self._pose_iris(white, side, cx, cy, wide)
            cast = [C(*p) for p in reversed(row(lid, 0.25))]
            shadow = row(lid, -0.05 * face.eye_height)
            ring = [C(*shadow[0]), *shadow[1:-1], C(*shadow[-1]), *cast]
            white.attach(Shape(Path.smooth(ring, closed=True), fill="#5a4a7a59", role="shade"))
            lid_x, lid_y = np.array(sorted(tuple(p) for p in upper)).T
            self._marks["iris"][side] = [  # The part that the upper lid leaves in sight.
                (x, min(y, float(np.interp(x, lid_x, lid_y)) - 0.02))
                for x, y in self._marks["iris"][side]
            ]
            eye.attach(white)
            # The lower lid is hardly drawn: only its outer half, and a touch at the inner corner.
            under = Path.smooth(lower)
            eye.attach(pen(_part(under, 0.38, 0.97), 0.027, Nib(0.6, 0.15, 0.75, 0.6),
                           self.line))  # fmt: skip
            for i, at in enumerate((0.62, 0.75, 0.87)):
                ((x, y),) = _part(under, at, at, 1)
                eye.attach(pen([(x, y), (x + (0.008 + 0.016 * i) * side * narrow, y - 0.05)],
                               0.017, FLICK, self.line))  # fmt: skip
            crease = row(lid + 0.0, 0.062 + 0.05 * face.eye_height)
            eye.attach(pen(_part(Path.smooth(crease), 0.18, 0.92), 0.021, SWEEP, self.line))
        eye.attach(*self._ink_lashes(side, upper, openness, narrow))
        return eye

    def _ink_lashes(self, side: int, upper, openness: float, narrow: float) -> list[Shape]:
        """The upper lid: thin at the nose, heavy outside, with a few lashes flicked off it."""
        lid = Path.smooth(upper)
        points = np.array(_part(lid, 0, 1, 13))
        s = np.linspace(0, 1, 13)
        open_ = min(openness, 1)
        weight = (0.05 + 0.035 * open_) * self.face.lashes * (0.55 + 0.45 * narrow)
        thick = weight * (0.28 + 0.72 * np.clip(s / 0.7, 0, 1) ** 1.3)
        above = points + np.stack([0.12 * thick * side, thick], axis=1)
        x, y = points[-1]
        lift = 0.035 * open_ - 0.03 * self.eye_smile
        tip = (x + 0.1 * side * narrow, y + lift - 0.012)
        heel = (x - 0.004 * side * narrow, y - 0.012)
        whole = [C(*points[0]), *above[1:-1:2].tolist(), C(*tip), C(*heel),
                 *points[-2:0:-2].tolist()]  # fmt: skip
        out = [Shape(Path.smooth(whole, closed=True), fill=self.line, role="ink")]
        for at, long in ((0.62, 0.055), (0.77, 0.075), (0.9, 0.09)):
            i = int(at * 12)
            x, y = above[i] - (0, thick[i] * 0.4)
            lean = side * narrow * (0.35 + 0.75 * at)
            flick = [(x, y), (x + 0.6 * long * lean, y + 0.4 * long + 0.01),
                     (x + 1.25 * long * lean, y + long * (0.35 + 0.65 * open_))]  # fmt: skip
            out.append(pen(flick, 0.032 * self.face.lashes, FLICK, self.line))
        return out

    def _paint_iris(self, white, side, on, x, y, w, h):
        """A ring that is heavy above, a black pupil, and strokes that run out from it."""
        if not self.inked:
            super()._paint_iris(white, side, on, x, y, w, h)
            return
        h, y = max(h, 1.12 * w), y + 0.035 * self.face.eye_height
        eyes, dark = self.design.eyes, mix_color(self.design.eyes, "#120a28", 0.82)
        self._marks["iris"][side] = on(circle_points(x, y, w, h))

        def oval(dx, dy, rx, ry, **look):
            ring = on(circle_points(x + dx, y + dy, rx, ry))
            return Shape(Path.smooth(ring, closed=True), **look)

        disc = oval(0, 0, w, h, fill=eyes, stroke=dark, stroke_width=0.03, clip=True)
        disc.attach(oval(0, h * 0.86, w * 1.25, h * 0.8, fill=mix_color(eyes, "#1a1838", 0.55),
                         role="ink" if self.hatch else "color"))  # fmt: skip
        disc.attach(oval(0, -h * 0.62, w * 0.62, h * 0.3, fill=mix_color(eyes, "#f4ffff", 0.45),
                         role="light"))  # fmt: skip
        for i in range(11):
            a = np.radians(195 + 15 * i + 5 * uneven(i))
            near, far = 0.45, 0.74 + 0.16 * uneven(i + 9)
            ray = on([(x + w * r * np.cos(a), y + h * r * np.sin(a)) for r in (near, far)])
            disc.attach(pen(ray, 0.014, FLICK, dark))
        disc.attach(oval(0, 0, w * 0.4, h * 0.42, fill=dark, role="ink"))
        white.attach(disc)
        if self.face.glint > 0:
            for at in ((-w * 0.38, h * 0.36, w * 0.3, h * 0.24),
                       (w * 0.42, -h * 0.4, w * 0.13, h * 0.1)):  # fmt: skip
                white.attach(oval(*at, fill="white", z=1))

    def _ink_brow(self, side: int):
        """A brow made of a tapered shape and a few hairs."""
        shape = self.brow_shape
        if not shape.weight:
            return
        lift, slope = self.brow_height * 0.1, self.brow_angle * 0.12
        arch = self.face.brow_arch if shape.arch is None else shape.arch
        (x0, y0), (x1, y1), (x2, y2) = shape.points
        y1 += (y0 + y2) / 2 + 0.08 * arch
        lift += self.face.eye_level + self.face.brow_level + 0.3 * (self.face.eye_height - 1)
        points = [(x0, y0 - slope), (x1, y1 - slope * 0.1), (x2, y2 + slope * 0.7)]
        points = [(x * self.face.eye_spacing * side, y + lift) for x, y in points]
        on, ink = partial(self._on_eye, side), mix_color(self.hair_shade, self.line, 0.75)
        weight = 0.06 * self.face.brows * shape.weight
        self.head.attach(pen(on(points), weight, Nib(0.18, 0.75, 0.25, 0.7, 0.1), ink))
        line = np.array(_part(Path.smooth(points), 0.02, 0.6, 5))
        for i, (x, y) in enumerate(line):
            hair = [(x, y - 0.018), (x + 0.055 * side, y + 0.035 + 0.006 * (i % 2))]
            self.head.attach(pen(on(hair), 0.017, FLICK, ink))


def _part(path: Path, begin: float, end: float, count: int = 9) -> list:
    """Points along a part of an open line, from 0 to 1."""
    points, _ = sample_curves(path.curves[0], 12)
    far = np.append(0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
    at = np.linspace(begin, end, count) * far[-1]
    return list(zip(*(np.interp(at, far, points[:, i]).tolist() for i in (0, 1)), strict=True))


def _ink_edges(cel):
    """Redraw plain outlines as separate pen strokes that meet at the corners."""
    for child in list(cel.children):
        _ink_edges(child)
        if isinstance(child, Shape) and child.stroke is not None and child.inked:
            if child.taper is not None:
                continue
            strokes = _strokes(child.path)
            line = pen(strokes, child.stroke_width * 1.4, CONTOUR, child.stroke, z=child.z)
            child.stroke = None
            at = cel.children.index(child)
            cel.attach(line)
            cel.children.remove(line)
            cel.children.insert(at + 1, line)


def _strokes(path: Path, sharp: float = 38) -> Path:
    """Cut outlines where they turn sharply."""
    out = []
    for curves, closed in zip(path.curves, path.closed, strict=True):
        if not len(curves):
            continue
        if closed and np.abs(curves[-1, 3] - curves[0, 0]).max() > 1e-6:
            a, d = curves[-1, 3], curves[0, 0]
            curves = np.concatenate([curves, [[a, a + (d - a) / 3, d - (d - a) / 3, d]]])
        ends, starts = curves[:, 3] - curves[:, 2], np.roll(curves[:, 1] - curves[:, 0], -1, axis=0)
        turn = np.abs(np.angle((starts @ (1, 1j)) * np.conj(ends @ (1, 1j)), deg=True))
        cuts = [i + 1 for i in np.flatnonzero(turn > sharp) if closed or i + 1 < len(curves)]
        if closed and cuts:
            curves = np.roll(curves, -cuts[0], axis=0)
            cuts = [c - cuts[0] for c in cuts[1:]]
        out += [run for run in np.split(curves, cuts) if len(run)]
    return Path(out, [False] * len(out))


def _arm(frame: dict, shoulders: float) -> list:
    """The arms, hanging closer to the body than those of the other heads."""
    if abs(frame["arm"][-1][1]) < 1.44 * min(shoulders, 1):  # A slim figure keeps its own.
        return frame["arm"]
    size, thin = 1 + (shoulders - 1) * 1.05, min(1.0, 0.25 + 0.75 * shoulders)
    return [(y, x * size, half * thin, z, deep) for y, x, half, z, deep in _ARM]


def _down_arm(path: Path, inner: int) -> list:
    """The two edges of a sleeve from top to bottom, and which of them is the outer one.

    The inner one, on the ``inner`` side of the screen, only starts under the armpit.
    """
    points, _ = sample_curves(path.curves[0], 8)
    middle = (points[:, 0].min() + points[:, 0].max()) / 2
    out = []
    for side in (-1, 1):
        level = -2.55 if side == inner else -1.72
        run = points[((points[:, 0] - middle) * side > 0) & (points[:, 1] < level)]
        run = run[np.argsort(-run[:, 1])]
        if len(run) > 3:
            out.append((run[:: max(len(run) // 10, 1)].tolist(), side != inner))
    return out


_ARM = [
    (-1.66, 0.98, 0.1, -0.24, 0.12), (-1.76, 1.08, 0.22, -0.25, 0.27),
    (-1.95, 1.18, 0.3, -0.26, 0.37), (-2.3, 1.28, 0.345, -0.28, 0.42),
    (-2.85, 1.35, 0.35, -0.3, 0.42), (-3.6, 1.38, 0.315, -0.26, 0.37),
    (-4.3, 1.4, 0.3, -0.18, 0.34), (-5.4, 1.4, 0.28, -0.08, 0.31),
]  # fmt: skip

#: Creases on a sleeve: height, where they start and end across it (1 is outside), drop, width.
_CREASES = [
    (-2.75, -0.95, 0.1, -0.16, 0.03), (-3.0, -0.95, -0.2, -0.2, 0.024),
    (-3.62, 1.0, 0.05, -0.1, 0.032), (-3.74, -0.95, 0.35, -0.14, 0.034),
    (-3.95, 1.0, -0.1, -0.02, 0.028), (-4.05, -0.95, 0.0, 0.1, 0.026),
    (-4.3, 1.0, 0.3, 0.08, 0.024),
]  # fmt: skip

#: Folds of a shirt, drawn on the front view.
_FOLDS = [
    ([(0.86, -1.72), (0.98, -1.86), (1.04, -2.1)], 0.024),
    ([(-0.86, -1.72), (-0.99, -1.88), (-1.02, -2.16)], 0.024),
    ([(-0.36, -2.3), (-0.44, -2.75), (-0.42, -3.2)], 0.028),
    ([(0.5, -2.35), (0.6, -2.7), (0.62, -3.05)], 0.024),
    ([(-1.0, -4.5), (-0.7, -4.28), (-0.4, -4.24)], 0.036),
    ([(-1.0, -4.75), (-0.72, -4.62), (-0.5, -4.66)], 0.028),
    ([(1.02, -4.36), (0.76, -4.2), (0.5, -4.22)], 0.034),
    ([(1.02, -4.6), (0.84, -4.56), (0.7, -4.66)], 0.026),
    ([(-0.62, -3.3), (-0.58, -3.7), (-0.46, -4.05)], 0.022),
]  # fmt: skip
_BACK_FOLDS = [
    ([(-0.95, -2.2), (0.0, -2.12), (0.95, -2.2)], 0.024),
    ([(0.02, -2.14), (0.0, -3.0), (0.03, -4.0)], 0.022),
    ([(-0.9, -4.5), (-0.6, -4.3), (-0.3, -4.36)], 0.034),
    ([(0.95, -4.4), (0.66, -4.2), (0.4, -4.24)], 0.034),
    ([(-0.55, -2.3), (-0.62, -2.8), (-0.56, -3.3)], 0.024),
]  # fmt: skip
