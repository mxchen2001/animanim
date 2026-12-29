"""What a character wears on the head: a headband, animal ears, glasses and earrings.

Each is placed in space, so it turns with the head, and each goes with any hair, face or art style.
"""

from __future__ import annotations

import numpy as np

from .cel import Shape
from .color import mix_color
from .geometry import Corner, Path
from .ink import longest_run


class ExtraParts:
    """Draws the extras of a :class:`~animanim.character.Character`, from its design."""

    def _place(self, points) -> np.ndarray:
        """Points given as ``(x, y, z)`` for the standard head, where they are in the drawing."""
        p = np.array(points, dtype=float)
        x, y, z = self.view.project(p[:, 0] * self.face.width, p[:, 1], p[:, 2])
        return np.stack([x, y, z], axis=1)

    def _extras_under_hair(self):
        """What the hair falls over."""
        # Tied hair on a drawn head leaves the ears bare, and those are drawn later.
        if self.design.earrings and (self.sculpted or not self.hair_style.behind_ears):
            self._draw_earrings()
        if self.design.glasses:
            self._draw_glasses()

    def _extras_over_hair(self, hair: Path | None):
        """What sits on the hair. ``hair`` is its outline, which a headband doesn't leave."""
        if self.design.earrings and not self.sculpted and self.hair_style.behind_ears:
            self._draw_earrings()
        if self.design.headband:
            self._draw_headband(hair)
        if self.design.animal_ears:
            for side in (-1, 1):
                self._draw_animal_ear(side)

    def _draw_headband(self, hair: Path | None):
        """A band from behind one ear over the crown to the other."""
        size = 1.14 if self.hair_style.shell else 1.02
        middle, over = np.array([0.0, -0.02, -0.12]), np.array([0.0, 0.8, 0.98])
        across = np.array([0.0, 0.78, -0.63]) * 0.075
        angles = np.radians(np.linspace(-100, 100, 41))
        rows = []
        for edge in (1, -1):
            lift = size - 0.01 * edge
            p = middle + edge * across + np.stack([
                lift * np.sin(angles), over[1] * lift * np.cos(angles),
                over[2] * lift * np.cos(angles),
            ], axis=1)  # fmt: skip
            rows.append(self._place(p))
        out = np.stack([np.sin(angles), 0.8 * np.cos(angles), 0.6 * np.cos(angles)], axis=1)
        begin, end = longest_run(self._place(out)[:, 2] > -0.1)
        if self.view.cos < -0.8 or end - begin < 3:  # From behind, only its ends would show.
            return
        upper, lower = (row[begin:end, :2] for row in rows)

        def strip(top, low):
            """The part of the band between two shares of its width."""
            a, b = upper + (lower - upper) * top, upper + (lower - upper) * low
            return Path.smooth([Corner(*a[0]), *a[1:-1].tolist(), Corner(*a[-1]),
                                Corner(*b[-1]), *b[-2:0:-1].tolist(), Corner(*b[0])],
                               closed=True)  # fmt: skip

        fill = self.design.headband
        band = Shape(strip(0, 1), fill=fill, stroke=self.line, stroke_width=0.032, clip=True)
        shade = mix_color(fill, "#4a3a78", 0.3)
        band.attach(Shape(strip(0.62, 1), fill=shade, role="shade"))
        self.head.attach(Shape(hair, band, clip=True) if hair is not None else band)

    def _draw_animal_ear(self, side: int):
        """An upright, pointed ear like that of a cat. The hair hides where it starts."""
        root = [(0.38, 1.18, 0.12), (1.04, 0.62, 0.0)]
        tip = (1.14, 1.68, 0.02)
        inner, outer, top = self._place([(side * x, y, z) for x, y, z in (*root, tip)])[:, :2]
        ahead = self._place([(0, 0, 0), (0.35 * side, 0, 1)])
        open_ = ahead[1, 2] - ahead[0, 2]  # Above 0 if the hollow of the ear is in sight.
        if np.linalg.norm(inner - outer) < 0.2:  # Seen from its edge, it still has a depth.
            outer = outer + (0.22 * np.sign(self.view.sin or 1), 0)
        bulge = 0.09 * side * (1 if self.view.cos > 0 else -1)

        def leaf(a, b, tip):
            left, right = (a + tip) / 2, (b + tip) / 2
            return [Corner(*a), (left[0] - 0.5 * bulge, left[1] + 0.05), Corner(*tip),
                    (right[0] + bulge, right[1]), Corner(*b)]  # fmt: skip

        points = leaf(inner, outer, top)
        fill = self.design.animal_ears
        ear = Shape(Path.smooth(points, closed=True), fill=fill, clip=True)
        if open_ > 0:
            middle = (inner + outer) / 2
            a, b, c = (p + (middle - p) * share for p, share in
                       ((inner, 0.32), (outer, 0.24), (top, 0.2)))  # fmt: skip
            hollow = Shape(Path.smooth(leaf(a, b, c), closed=True), fill="#f3b8b4", clip=True)
            dark = Path.smooth(leaf(a, a + (b - a) * 0.4, c), closed=True)
            hollow.attach(Shape(dark, fill="#d98d92", role="shade"))
            ear.attach(hollow)
        else:
            back = Path.smooth(leaf(inner + (outer - inner) * 0.55, outer, top), closed=True)
            ear.attach(Shape(back, fill=mix_color(fill, "#1c1440", 0.25), role="shade"))
        edge = Shape(Path.smooth(points), stroke=self.line, stroke_width=0.036, taper="pen")
        if self._place([(side * 0.6, 1.0, 0.0)])[0, 2] < -0.35:  # On the far side of the head.
            self.back_hair.attach(ear, edge)
        else:
            self.head.attach(ear, edge)

    def _eye_middle(self, side: int) -> np.ndarray:
        """Where an eye is in space, whichever way the head is drawn."""
        if self.sculpted:
            return self._iris_place(1 if side > 0 else 0)[0]
        return np.array([side * 0.4, -0.12, 0.72])

    def _draw_glasses(self):
        stroke = {"stroke": self.design.glasses, "stroke_width": 0.034}
        rims = []
        for side in (-1, 1):
            middle = self._eye_middle(side) * (1 / self.face.width, 1, 1) + (0, -0.02, 0.14)
            facing = self._place([(0, 0, 0), (0.3 * side, 0, 1)])
            wide = np.array([1.0, 0.0, -0.22 * side])
            high = np.array([0.0, 1.0, 0.0])
            nose, ear = (middle + wide * side * x + high * 0.06 for x in (-0.29, 0.33))
            arm = self._place([ear, (side * 1.0, ear[1] + 0.02, 0.35), (side * 1.02, -0.1, -0.1)])
            if arm[2, 2] > -0.25 and self.view.cos > -0.2:
                self.head.attach(Shape(Path.smooth(arm[:, :2].tolist()), **stroke))
            if facing[1, 2] - facing[0, 2] < 0.12:
                continue
            corners = [(-0.29, 0.17), (0.33, 0.19), (0.3, -0.2), (-0.23, -0.22)]
            points = []
            for (x0, y0), (x1, y1) in zip(corners, corners[1:] + corners[:1], strict=True):
                for t in (0.2, 0.5, 0.8):  # Rounded at the corners, straight between them.
                    x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
                    points.append(middle + wide * side * x + high * y)
            lens = Path.smooth(self._place(points)[:, :2].tolist(), closed=True)
            rims.append(Shape(lens, fill="#ffffff22", **stroke))
            bridge = [nose, (0.0, nose[1] + 0.03, nose[2] + 0.04)]
            rims.append(Shape(Path.smooth(self._place(bridge)[:, :2].tolist()), **stroke))
        self.head.attach(*rims)

    def _draw_earrings(self):
        for side in (-1, 1):
            spot = self._place([(side * 0.93, -0.52, -0.02)])[0]
            # The ear on the far side is out of sight.
            if side * self.view.sin > 0.15 or not self.ear_shape.rim:
                continue
            x, y = spot[:2]
            path = Path.ellipse(0.15, 0.15, (x, y - 0.06))
            bead = Shape(path, fill=self.design.earrings, stroke=self.line, stroke_width=0.024)
            glint = Path.ellipse(0.045, 0.045, (x - 0.022, y - 0.035))
            self.head.attach(bead, Shape(glint, fill="#ffffffcc"))
