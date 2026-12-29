"""A shirt with short sleeves, a soft collar and stripes, and the bare arms that come out of it."""

from __future__ import annotations

import numpy as np

from .cel import Group, Shape
from .color import mix_color
from .drawing import cut_ends, to_side, tube_outline
from .geometry import Corner, Path
from .hands import limb
from .pen import FLICK, SWEEP, Nib, pen

C = Corner


class PoloParts:
    """Draws the body of an inked character in a polo shirt."""

    def _pose_polo(self):
        d, view, bust = self.design, self.stance, self.frame["bust"]
        body, facing = self.body, view.cos > -0.05
        shade = mix_color(d.top, "#8a86c4", 0.35)
        near = None if abs(view.sin) < 0.3 else (-1 if view.sin > 0 else 1)
        trunk = Path.smooth(cut_ends(tube_outline(self.frame["torso"], view)), closed=True)
        sleeves = {side: self._short_sleeve(side) for side in (-1, 1)}
        away = [side for side in sleeves if side != near]
        for side in away:
            body.attach(sleeves[side]["skin"])
        whole = [trunk, *(sleeves[side]["path"] for side in away)]
        cloth = Group(*(self._edge_of(p) for p in whole))
        for i, path in enumerate(whole):
            part = Shape(path, fill=d.top, clip=True)
            if i == 0:
                self._shade_cloth(part, path, shade, arm=False)
            else:
                part.attach(sleeves[away[i - 1]]["stripe"])
            cloth.attach(part)
        neck = self._ink_neck()
        body.attach(*((cloth, neck) if facing else (neck, cloth)))
        for side in away:
            body.attach(*sleeves[side]["marks"])
        if near is not None:  # In front of the chest, and open where it joins the shoulder.
            arm = sleeves[near]
            part = Shape(arm["path"], arm["stripe"], fill=d.top, clip=True)
            edge = pen(arm["edge"], 0.05, Nib(0.2, 0.2, 0.5, 0.8), self.line)
            body.attach(arm["skin"], part, edge, *arm["marks"][1:])
        self._polo_collar(shade)
        for points, width in _FOLDS:
            if bust.seen(points, view) > 0.95:
                self._on_cloth(points, width)
        for points, width in _BACK_FOLDS:
            self._on_cloth(points, width, back=True)

    def _short_sleeve(self, side: int) -> dict:
        """One sleeve with its stripe and folds, and the arm in it. The arm swings out from the
        shoulder by the parameter ``arms``."""
        d, wide = self.design, self.design.shoulders
        out = np.radians(8 + 50 * np.clip(self.arms, 0, 1))
        way = np.array([np.sin(out), -np.cos(out), 0.12])
        start = np.array([1.06 * wide, -1.95, -0.24])

        def on(far, across=0.0):  # A place along the arm, and across it: 1 is the outer side.
            at = start + way * far
            x, y, _ = self.stance.project(at[0] * side, at[1], at[2])
            return float(x + across * normal[0]), float(y + across * normal[1])

        dx, dy, _ = self.stance.project(way[0] * side, way[1], way[2])
        normal = np.array([-dy, dx]) / np.hypot(dx, dy) * side * (1 if self.stance.cos > 0 else -1)

        x, y, _ = self.stance.project(0.6 * wide * side, -2.02, -0.24)
        spine = [(float(x), float(y)), on(0.0), on(0.27), on(0.57), on(0.88)]
        thick = np.array([0.2, 0.33, 0.39, 0.42, 0.455]) * min(wide * 1.08, 1.1)
        flat = limb(spine, thick, round_=False, start=True)
        count = len(spine)
        hem = [flat[count - 1], on(0.93), flat[count]]
        flat = [*flat[:count], hem[1], *flat[count:]]
        path = Path.smooth(flat, closed=True)
        arm = [on(0.5), on(1.0), on(1.75), on(2.9), on(3.6)]
        radii = np.array([0.27, 0.285, 0.25, 0.235, 0.18]) * min(wide * 1.08, 1.1)
        skin = Path.smooth(limb(arm, radii, round_=False), closed=True)
        bare = Shape(skin, fill=self.skin, clip=True)
        under = Path([c - np.array([way[0] * side * self.stance.cos, way[1]]) * -0.16
                      for c in path.curves], path.closed)  # fmt: skip
        bare.attach(Shape(under, fill=self.skin_shade, role="shade"))
        marks = []
        reach = float(thick[-1])
        line = [on(0.73, -1.2 * reach), on(0.79), on(0.73, 1.2 * reach)]
        stripe = Shape(Path.smooth(line), stroke=d.scarf, stroke_width=0.065, inked=False)
        inner = [on(f, -0.92 * r) for f, r in zip((0.4, 0.55, 0.72, 0.87), (0.39, 0.41, 0.44, 0.46),
                                                  strict=True)]  # fmt: skip
        inner += [on(0.915, -0.5 * reach), on(0.93, 0)]
        marks.append(pen(inner, 0.04, Nib(0.5, 0.4, 0.6, 0.5), self.line))
        for points, width in _SLEEVE_FOLDS:
            marks.append(pen([on(far, a * reach) for far, a in points], width, FLICK, self.line))
        return {
            "path": path,
            "skin": Group(self._edge_of(skin), bare),
            "stripe": stripe,
            "edge": flat[1 : 2 * count],
            "marks": marks,
        }

    def _polo_collar(self, shade):
        d, view = self.design, self.stance
        clothes, line = Group(), {"stroke": self.line, "stroke_width": 0.03}
        ((high, base),) = self.frame["band"]
        strip = 1.0, 2 * np.pi - 1.0, high + 0.1, base - 0.04, view, self.frame["slope"][0]
        for points in self.frame["collar"].band(*strip):
            clothes.attach(Shape(Path.smooth(points, closed=True), fill=d.top, **line))
        pit = self.frame["flap"][-1][1] - 0.05
        placket = [C(-0.13, pit + 0.06), C(-0.02, pit - 0.02), C(0.14, pit + 0.1), C(0.14, -5.3),
                   C(-0.13, -5.3)]  # fmt: skip
        if path := self._wear(placket):
            clothes.attach(Shape(path, fill=d.top, stroke=self.line, stroke_width=0.018))
        for i in range(4):
            y = pit - 0.2 - 0.3 * i
            ring = [(0.048 * np.cos(a), y + 0.05 * np.sin(a)) for a in np.arange(6) * np.pi / 3]
            if self.frame["bust"].seen(ring, view) == 1 and (path := self._wear(ring)):
                clothes.attach(Shape(path, fill=d.top, stroke=self.line, stroke_width=0.014))
        for side in (-1, 1):
            fallen = [type(p)(p[0] * 1.03, p[1] - 0.09) if isinstance(p, C) else
                      (p[0] * 1.03, p[1] - 0.09) for p in _COLLAR]  # fmt: skip
            if path := self._wear(to_side(fallen, side)):
                clothes.attach(Shape(path, fill=shade, role="shade"))
            if path := self._wear(to_side(_COLLAR, side)):
                part = Shape(path, fill=d.top, clip=True, **line)
                stripe = self.frame["bust"].wrap(to_side(_STRIPE, side), view, 0.02)
                part.attach(Shape(Path.smooth(stripe), stroke=d.scarf, stroke_width=0.05,
                                  inked=False))  # fmt: skip
                clothes.attach(part)
        self.body.attach(clothes)
        for side in (-1, 1):  # The seam of the shoulder.
            seam = [(0.66 * side, -1.72), (0.84 * side, -1.78), (0.98 * side, -1.9)]
            if self.frame["bust"].seen(seam, view) > 0.95:
                self.body.attach(pen(self.frame["bust"].wrap(seam, view, 0.02), 0.012, SWEEP,
                                     self.line))  # fmt: skip


#: A half of the collar, from the neck to its point, and the stripe along its edge.
_COLLAR = [C(0.36, -1.2), (0.5, -1.34), C(0.72, -1.48), (0.84, -1.86), C(0.86, -2.26),
           (0.5, -2.1), C(0.12, -1.93), (0.24, -1.6)]  # fmt: skip
_STRIPE = [(0.66, -1.36), (0.77, -1.84), (0.785, -2.4)]

#: Folds of the cloth on the front view, and on the sleeves by how far along and across.
_FOLDS = [
    ([(0.42, -2.66), (0.72, -2.52), (1.0, -2.5)], 0.02),
    ([(0.5, -2.5), (0.62, -2.42), (0.7, -2.42)], 0.014),
    ([(-0.3, -2.62), (-0.42, -2.6), (-0.55, -2.63)], 0.016),
    ([(-0.9, -2.95), (-0.7, -2.8), (-0.52, -2.78)], 0.022),
    ([(0.62, -2.98), (0.82, -3.05), (1.02, -2.98)], 0.024),
    ([(1.0, -4.5), (0.72, -4.3), (0.46, -4.28)], 0.03),
    ([(-1.0, -4.6), (-0.72, -4.4), (-0.44, -4.42)], 0.03),
]
_BACK_FOLDS = [
    ([(-0.95, -2.2), (0.0, -2.12), (0.95, -2.2)], 0.02),
    ([(-0.9, -4.5), (-0.6, -4.3), (-0.3, -4.36)], 0.028),
    ([(0.95, -4.4), (0.66, -4.2), (0.4, -4.24)], 0.028),
]
_SLEEVE_FOLDS = [
    ([(0.8, -0.84), (0.6, -0.7), (0.38, -0.5), (0.2, -0.42)], 0.026),
    ([(0.66, -0.3), (0.5, -0.1), (0.36, 0.02)], 0.018),
]
