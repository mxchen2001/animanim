"""The bare head: the skull, the jaw, the ears and the features of the face.

It is complete without hair. The skull and jaw are solid, so they turn without distortion. The eyes
and ears are flat drawings placed on it, because a solid would bend them out of shape.
"""

from __future__ import annotations

import math
from functools import partial

import numpy as np

from .cel import Cel, Group, Shape
from .color import Gradient, mix_color
from .drawing import circle_points, mix_points, moved_by, tube_outline
from .geometry import Corner, Path
from .solid import Solid

C = Corner


class HeadParts:
    """Draws the bare head of a :class:`~animanim.character.Character`."""

    def _cheat(self, name: str) -> float:
        """How far the drawing departs from the solid head at this angle, to look right."""
        return float(np.interp(self._turned, _CHEATS["turned"], _CHEATS[name]))

    @property
    def _turned(self) -> float:
        """How far the head is turned away from the viewer, in degrees."""
        return math.degrees(math.atan2(abs(self.view.sin), self.view.cos))

    def _lower(self, y: float) -> float:
        """Stretch the face below the eyes, for a longer or shorter chin."""
        return y if y > -0.1 else -0.1 + (y + 0.1) * self.face.chin

    def _build_skull(self):
        low, jaw = self._lower, self.face.jaw
        side = [(0, 1.25), (0.24, 1.23), (0.5, 1.15), (0.75, 0.98), (0.93, 0.7), (1.0, 0.36),
                (0.97, 0.0), (0.93, -0.24), (0.85, -0.5), (0.53, -0.93), (0.2, -1.17),
                (0, -1.22)]  # fmt: skip
        front = [(0, 1.25), (0.22, 1.225), (0.45, 1.14), (0.68, 0.96), (0.86, 0.66),
                 (0.92, 0.4), (0.94, 0.15), (0.89, -0.16), (0.88, -0.48),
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
        back = [(0, 1.25), (-0.28, 1.23), (-0.6, 1.13), (-0.92, 0.9), (-1.16, 0.55),
                (-1.24, 0.16), (-1.17, -0.2), (-0.98, -0.5), (-0.7, -0.74), (-0.3, -0.94),
                (0.0, -1.05), (0.3, -1.16), (0.58, -1.22)]  # fmt: skip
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

    @property
    def _eye_height(self) -> float:
        """How high the upper lid is, next to that of a round eye in the default style."""
        shape = self.eye_shape
        # Eyes that open wide show more of the iris.
        lid = -0.12 + (max(shape.upper) + 0.12) * max(self.eye_open, 1) * self.design.lids
        iris = 0.255 * self.iris_size * self.face.iris * self.design.iris * shape.iris
        return self.face.eye_height * max(shape.height, (min(lid, iris) + 0.02) / 0.29)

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
            beside = (abs(outline[:, 1] - y) < 0.3 * self._eye_height) & (outline[:, 0] > 0)
            edge = outline[beside, 0].min(initial=2.0) - 0.03
            if side != front:  # The near eye may move forward once the far one is out of sight.
                edge += (min(limit, edge) - edge) * (1 - np.clip((turned - _LOST) / 15, 0, 1))
            end = x * front + (outer if side == front else inner) * wide
            x -= front * max(end - edge, 0) * min(turned / 15, 1)
            limit = x * front - inner * wide - 0.14
            tall = 1 - 0.3 * abs(view.up)
            places[side] = (cx, cy), (x, y), wide, tall, 0.5 * (y1 - y0) / 0.2
        return places

    def _on_eye(self, side: int, points) -> list:
        """Lay points drawn facing forwards on the flat drawing of an eye."""
        (cx, cy), (x, y), wide, tall, tilt = self._eyes[side]
        placed = [(x + (px - cx) * wide, y + (py - cy) * tall + (px - cx) * tilt)
                  for px, py in points]  # fmt: skip
        return [C(*q) if isinstance(p, C) else q for p, q in zip(points, placed, strict=True)]

    def _eye_seen(self, side: int) -> bool:
        if self.view.cos < -0.15:  # Past profile, only stray lashes would be left.
            return False
        x, half = 0.47 * self.face.eye_spacing, 0.22 * self.face.eye_width
        across = [(side * (x + half * k / 4), -0.2) for k in range(-4, 5)]
        if side * self.view.sin > 0:
            return self._turned < _LOST
        return self.skull.seen(across, self.view) > 0.5

    def _aside(self, side: int) -> float:
        """How near an eye is to being seen from the side, from 0 to 1."""
        return float(np.clip((self._turned - 60) / 24, 0, 1)) if side * self.view.sin < 0 else 0.0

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
        return moved_by(placed, *self._slide(part)) if part else placed

    def _outline(self) -> list:
        """The edge of the face. A half turned chin is drawn nearer the neck than a solid's."""
        front, back = (1 if self.view.sin >= 0 else -1), 0.12 * self._cheat("chin")
        low = self._lower(-1.2)
        # From behind, the collar hides a chin that is held low.
        collar = self.frame["band"][0][0] - 0.02 - self.face.neck_length
        floor = -9 if self.view.cos > -0.3 else collar / self.face.head
        return [(x - front * back * min(max((y + 0.5) / (low + 0.5), 0), 1), max(y, floor))
                for x, y in self.skull.outline(self.view, rows=88)]  # fmt: skip

    def _face_line(self) -> Group:
        """The line around the skull, which opens where the neck joins it, and the jaw.

        The jaw is a line on the skull from below the ear to the chin. From the front it is the
        edge of the face. When the head turns, it shows inside the edge, and a style can stop it
        short of the ear with ``open_jaw``.
        """
        _, angle, height = self.skull.outline(self.view, rows=88, spots=True)
        points = self._outline()
        behind = np.abs((angle + math.pi) % math.tau - math.pi) > 0.12 + np.interp(
            height, [self._lower(y) for y in _JAW["height"]], _JAW["angle"]
        )
        # Behind the jaw, the skull runs into the neck without a line.
        neck = Path.smooth(self._nape(), closed=True).to_skia()
        if self.view.cos < -0.8:  # From behind, the neck is in front of the jaw.
            behind[:] = True
        joined = behind & np.array([neck.contains(*p) for p in points])
        lines, run, n = Group(), [], len(points)
        if not joined.any():
            whole = Path.smooth(points, closed=True)
            return Group(Shape(whole, stroke=self.line, stroke_width=0.035))
        start = int(np.argmax(joined & ~np.roll(joined, -1)))
        for k in range(1, n + 1):
            i = (start + k) % n
            if not joined[i]:
                run.append(points[i])
                continue
            if len(run) > 2:
                lines.attach(Shape(Path.smooth(run), stroke=self.line, stroke_width=0.035))
            run = []
        for side in (-1, 1):
            jaw = self._jaw(side)
            if self.view.cos < -0.8:
                jaw = [p for p in jaw if not neck.contains(*p)]
            if len(jaw) > 3:
                lines.attach(self._ink(jaw, 0.042, "start"))
        return lines

    def _nape(self) -> list:
        """The neck as the head sees it, which turns and leans on its own."""
        rows = [(-0.3, *self._neck()[0][1:]), *self._neck()[1:]]
        size, up, ahead = self.face.head, self.face.neck_length, self._slide("head")[0]
        return [(x / size - ahead, (y - up) / size) for x, y in tube_outline(rows, self.stance)]

    def _jaw(self, side: int) -> list:
        """The line of the jaw on one side, from the ear to the chin, where it is in sight."""
        height = np.linspace(-0.42 - 0.6 * self.face.open_jaw, -1.215, 9)
        angle = side * np.interp(height, _JAW["height"], _JAW["angle"])
        height = np.array([self._lower(y) for y in height])
        left, right = self.skull.visible(height, self.view)
        near = self.view.center + (angle - self.view.center + math.pi) % math.tau - math.pi
        seen = (near > left + 0.05) & (near < right - 0.05)
        x, y, _ = self.view.project(*self.skull.at(angle, height))
        return [(a, b) for a, b, ok in zip(x.tolist(), y.tolist(), seen, strict=True) if ok]

    def _edge(self, y):
        """How far the face reaches, on the side it is turned to, at a height or several."""
        front = 1 if self.view.sin >= 0 else -1
        outline = self._outline()
        half = len(outline) // 2  # The right side runs down from the crown, and the left one up.
        side = outline[half::-1] if front > 0 else outline[half:]
        reach, heights = zip(*((x * front, py) for x, py in side), strict=True)
        return np.interp(y, heights, reach)

    def _part(self, name: str, side: int) -> str:
        return f"{'far' if side * self.view.sin > 0 else 'near'} {name}"

    def _ear(self, side: int) -> Shape:
        """An ear, which is a flat drawing like the eyes."""
        view, turned, shape = self.view, self._turned, self.ear_shape
        near = side * view.sin <= 0
        ((x, y),) = moved_by(self._in_space([(0.9 * side, -0.22, -0.3)]), *self._slide("ear"))
        wide = (
            float(np.interp(turned, _EAR["turned"], _EAR["width" if near else "far width"]))
            * shape.size
        )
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
        if turned < 60 or turned > 120:  # Its other edge is tucked against the skull.
            beyond = 1 if x > 0 else -1
            low = min(px * beyond for px, py in self._outline()
                      if px * beyond > 0 and y - 0.2 < py < y + 0.1)  # fmt: skip
            x -= beyond * max(x * beyond - wide / 2 - low + 0.03, 0)
        tall = 0.66 * shape.size * (1 - 0.2 * abs(view.up))
        lean = 0.1 * math.cos(math.radians(turned))

        def on(points):
            placed = [(x + out * ((u - 0.5) * wide + (0.5 - v) * lean), y + (0.5 - v) * tall)
                      for u, v in points]  # fmt: skip
            return [C(*q) if isinstance(p, C) else q for p, q in zip(points, placed, strict=True)]

        rim = on(shape.rim)
        ear = Shape(Path.smooth(rim, closed=True), fill=self.skin, clip=True)
        if turned < 118 and wide > 0.2:
            ear.attach(Shape(Path.smooth(on(shape.hollow), closed=True), fill=self.skin_shade,
                             role="shade"), self._ink(on(shape.hollow)[:-2], 0.02),
                       self._ink(on(shape.fold), 0.02))  # fmt: skip
        # The front of the ear grows out of the cheek, so no line separates them.
        if self.hair_style.behind_ears and near and turned > 12:  # Hair lies behind it.
            ear.attach(self._ink(on(shape.front), 0.02))
        return Group(ear, self._ink(rim, 0.034))

    def _blush(self, side: int) -> Cel:
        on, y = (
            partial(self._on_eye, side),
            self._lower(-0.5 if self.face.blush_lines else -0.58),
        )
        if not self.face.blush_lines:
            cheek = Path.smooth(on(circle_points(0.58 * side, y, 0.2, 0.09)), closed=True)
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
        kind = self.nose_shape
        if kind == "none":
            return
        dots = kind == "dots"
        size, y = self.face.nose, self._lower(-0.53) + self.face.nose_level + self._cheat("lift")
        ink = mix_color(self.line, "red", 0.3)
        thin = 0.028 * min(size, 1)
        front, turned = (1 if self.view.sin > 0 else -1), self._turned
        edge = self._edge(y) - 0.05
        if dots:
            for side in (-1, 1):
                mark = [(side * 0.04 * size, y - 0.03 * size), (side * 0.085 * size, y)]
                placed = self._on_head(mark, part="nose")
                # The tip of the nose hides the far nostril.
                hidden = side == front and turned > 28
                over = max(max(x * front for x, _ in placed) - edge, 0)
                placed = moved_by(placed, -front * over, 0)
                if self.skull.seen(mark, self.view) > 0.5 and not hidden:
                    self._marks["nose"] += placed
                    self.head.attach(self._ink(placed, thin, stroke=ink))
        # The line of the nose is flat like the eyes. It runs down the far side and turns under
        # the tip. In profile the edge of the face draws the nose.
        if (24 if dots else -1) < turned < (50 if dots else 40):
            ((x, y),) = self._on_head([(0, y)], part="nose")
            if not dots:  # The tick stays clear of large eyes.
                y -= 0.07 * min(turned / 35, 1)
            long = np.clip((turned - 10) / 25, 0, 1) if dots else 0.0
            tip = min(x * front + (0.03 + 0.05 * long) * size, edge)
            lines = [[(tip - 0.03 * size, y + 0.04 * size), (tip, y + 0.005 * size),
                      (tip - 0.035 * size, y - 0.04 * size)]]  # fmt: skip
            if dots:  # Two straight strokes: the bridge, and the wing under it.
                lines = [
                    [(tip - 0.075 * size, y + 0.2 * size), (tip - 0.01, y + 0.07 * size)],
                    [(tip, y + 0.035 * size), (tip - 0.055 * size, y - 0.035 * size)],
                ]
                lines = lines[1:] if long < 0.5 else lines
            for line in lines:
                over = max(max(px - float(self._edge(py)) for px, py in line) + 0.03, 0)
                line = [((px - over) * front, py) for px, py in line]
                self._marks["nose"] += line
                self.head.attach(self._ink(line, thin, stroke=ink))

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
        shape = self.eye_shape
        press = (-0.4, -1, 0, 0.6, 0.3)
        top = [y + slant * p for y, p in zip(shape.upper, press, strict=True)]
        top[2] -= abs(slant) * 0.5
        bottom = shape.lower
        # From the side an eye is a wedge: the lids stand apart in front and meet at the back.
        aside = self._aside(side)
        across = mix_points(across, [-0.17, -0.12, 0.0, 0.14, 0.25], aside)
        up, down = shape.upper[2] / 0.29, shape.lower[2] / -0.29
        wedge = [0.23 - slant, 0.265 - slant, 0.25 - abs(slant) * 0.5, 0.14, 0.0]
        top = mix_points(top, [y * up for y in wedge], aside)
        wedge = [-0.25, -0.265, -0.24, -0.17, -0.06]
        bottom = mix_points(bottom, [y * down for y in wedge], aside)
        shut = [-0.12, -0.12 + bend * 0.65, -0.12 + bend, -0.12 + bend * 0.7, -0.08]
        lid = [s + (t - s) * openness for s, t in zip(shut, top, strict=True)]
        low = [s + (b - s) * min(openness * 1.6, 1) for s, b in zip(shut, bottom, strict=True)]

        def line(heights):
            return on([((cx + x * wide) * side, cy + y * face.eye_height + x * shape.tilt * wide)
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
            lid_x, lid_y = np.array(sorted(tuple(p) for p in upper)).T
            self._marks["iris"][side] = [  # The part that the upper lid leaves in sight.
                (x, min(y, float(np.interp(x, lid_x, lid_y)) - 0.02))
                for x, y in self._marks["iris"][side]
            ]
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
        weight = (0.055 + 0.035 * min(openness, 1)) * (0.5 + 0.5 * narrow)
        weight *= face.lashes * shape.lash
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
        face = self.face
        size = self.iris_size * face.iris * self.design.iris * self.eye_shape.iris
        aside = self._aside(side)
        x = cx * side - 0.01 * side + self.gaze_x * 0.09
        y = cy + self.gaze_y * 0.09
        w, h = 0.165 * size * wide * (1 - 0.4 * aside), 0.255 * size * face.eye_height
        # From the side it touches the front of the eyeball, and stays whole.
        front = (cx - 0.185 * wide + w + 0.013) * side
        x += (front + abs(self.gaze_x) * 0.03 * side - x) * aside

        self._paint_iris(white, side, on, x, y, w, h)

    def _paint_iris(self, white: Shape, side: int, on, x, y, w: float, h: float):
        """Draw an iris of ``w`` by ``h`` at a point that ``on`` lays on the eye."""
        face, eyes = self.face, self.design.eyes

        def oval(dx, dy, rx, ry, **kwargs):
            ring = on(circle_points(x + dx, y + dy, rx, ry))
            return Shape(Path.smooth(ring, closed=True), **kwargs)

        (gx, gy) = on([(x, y)])[0]
        self._marks["iris"][side] = on(circle_points(x, y, w, h))
        dark = mix_color(eyes, "#120a2c", 0.74)
        deep = mix_color(eyes, "#160d33", 0.3)
        glow = mix_color(eyes, "#f4ffff", 0.42)
        shine = Gradient([dark, deep, eyes, glow], (gx, gy + h * 0.6), (gx, gy - h),
                         stops=[0, 0.42, 0.72, 1])  # fmt: skip
        if face.flat_iris:  # Round whatever the shape of the eye, so the lids cut across it.
            h = max(h, 0.94 * w)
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
            oval(0, 0.01, w * 0.5, h * 0.52, fill=mix_color(eyes, "#0c0620", 0.82),
                 role="ink"),
            oval(0, -h * 0.7, w * 0.5, h * 0.13, fill=mix_color(glow, "white", 0.35)),
        )  # fmt: skip
        # Highlights stay on the same side of both eyes, because they share one light.
        if face.glint > 0:
            g = face.glint
            white.attach(
                oval(-w * 0.42, h * 0.42, w * 0.36 * g, h * 0.27 * g, fill="white", z=1),
                oval(w * 0.45, -h * 0.38, w * 0.17 * g, h * 0.13 * g, fill="white", z=1),
            )

    def _pose_brow(self, side: int):
        shape = self.brow_shape
        if not shape.weight:
            return
        lift = self.brow_height * 0.1
        slope = self.brow_angle * 0.12
        arch = self.face.brow_arch if shape.arch is None else shape.arch
        (x0, y0), (x1, y1), (x2, y2) = shape.points
        y1 = (y0 + y2) / 2 + 0.08 * arch + y1
        points = [(x0, y0 - slope), (x1, y1 - slope * 0.1), (x2, y2 + slope * 0.7)]
        spread = self.face.eye_spacing
        lift += self.face.eye_level + self.face.brow_level + 0.3 * (self.face.eye_height - 1)
        points = [(x * spread * side, y + lift) for x, y in points]
        ink = mix_color(self.hair_shade, self.line, 0.75)
        self.head.attach(
            self._ink(
                self._on_eye(side, points),
                0.055 * self.face.brows * shape.weight,
                shape.taper,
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
        shape = self.mouth_shape
        width *= self.face.mouth * shape.width
        y, curl = self._lower(-0.82), self.smile * 0.055 * self.face.mouth * self.face.mouth_curve
        if self.skull.seen([(width * k / 4, y) for k in range(-4, 5)], self.view) < 0.2:
            return
        self._marks["mouth"] = on([(-width, y), (0, y), (width, y)])
        if gape < 0.06:
            points = [(-width, y + curl), (0, y - curl * 0.8), (width, y + curl)]
            face.attach(self._ink(on(points), 0.034 * shape.weight))
            if shape.lip:  # The shadow under the lower lip makes the mouth fuller.
                low = y - 0.09 * shape.lip - curl * 0.8
                lip = [(-0.45 * width, low + 0.012), (0, low - 0.008), (0.45 * width, low + 0.012)]
                face.attach(self._ink(on(lip), 0.026))
            return
        gape = min(gape, 1.7)
        top = [C(-width, y + curl + 0.02), (0, y - curl * 0.1 + 0.03), C(width, y + curl + 0.02)]
        gape *= self.face.mouth
        drop = y - 0.25 * gape
        # A shout pulls the jaw down, so the sides of the mouth get steeper.
        low, rise = 0.68 + 0.14 * max(gape - 1, 0), 0.07 * gape
        bottom = [(width * low, drop + rise), (0, drop), (-width * low, drop + rise)]
        tongue = circle_points(0, drop, width * 0.62, 0.11 * gape)
        teeth = [C(-width, y + 0.12), C(-width * 0.8, y - 0.005), (0, y - 0.022),
                 C(width * 0.8, y - 0.005), C(width, y + 0.12)]  # fmt: skip
        # An inked mouth is darker, so that it reads as a hole and not as a colour.
        hole, soft = ("#6a2737", "#a8545f") if self.inked else ("#8c2f43", "#f0828a")
        inside = Shape(
            Path.smooth(on([*top, *bottom]), closed=True),
            Shape(Path.smooth(on(tongue), closed=True), fill=soft),
            fill=hole, stroke=self.line, stroke_width=0.024, clip=True,
        )  # fmt: skip
        if gape > (0.1 if self.inked else 0.35) and width > 0.12:
            inside.attach(Shape(Path.smooth(on(teeth), closed=True), fill="white"))
        if gape > 1:
            teeth = [C(-width * 0.6, drop - 0.1), C(-width * 0.6, drop + 0.05), (0, drop + 0.028),
                     C(width * 0.6, drop + 0.05), C(width * 0.6, drop - 0.1)]  # fmt: skip
            inside.attach(Shape(Path.smooth(on(teeth), closed=True), fill="white"))
        face.attach(inside)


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

# The jaw on the skull: its angle from the front at each height, from the chin up, in radians.
_JAW = {"height": (-1.22, -0.95, -0.7, -0.42), "angle": (1.57, 1.6, 1.78, 1.9)}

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
    "ear": (0, -0.02, -0.06, -0.12, -0.2, -0.12, -0.02, 0),
    "bun": (0, -0.14, -0.3, -0.16, 0, 0, 0, 0),
}  # fmt: skip

# An ear: its width from each angle.
_EAR = {
    "turned": (0, 35, 58, 90, 116, 130, 150, 180),
    "width": (0.24, 0.36, 0.39, 0.45, 0.26, 0.14, 0.2, 0.26),
    "far width": (0.24, 0.14, 0.1, 0.1, 0.1, 0.12, 0.2, 0.26),
}

# How far they rise as the head tips up, which crowds them together as a drawing does.
_LIFTS = {
    "pitch": (-35, 0, 35),
    "near eye": (-0.07, 0, 0.05),
    "far eye": (-0.07, 0, 0.05),
    "nose": (-0.04, 0, 0.06),
    "mouth": (-0.01, 0, 0.04),
    "ear": (0.1, 0, -0.1),
}
