"""The neck, shoulders and clothes."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .cel import Group, Shape
from .color import mix_color
from .drawing import cut_ends, to_side, tube_outline
from .geometry import Corner, Path
from .solid import Solid, join

C = Corner


class BodyParts:
    """Draws the body of a :class:`~animanim.character.Character`."""

    def _neck(self) -> list:
        wide, rows = self.face.neck, self.frame["neck"]
        top = [(y, x, half * wide, z, deep * wide) for y, x, half, z, deep in rows[:-1]]
        y, x, half, z, deep = rows[-1]
        flare = min(wide, 1.15)
        return [*top, (y, x, half * flare, z, deep * flare)]

    def _pose_body(self):
        d, ink = self.design, 0.035
        shade = mix_color(d.top, "#8a86c4", 0.35)
        low = self.frame["flap"][-1][1] - 0.04 if d.outfit != "sailor" else -2.35
        view, bust = self.stance, self.frame["bust"]
        facing = view.cos > -0.05
        collar = [C(-0.2, -1.3), (-0.4, -1.5), C(-0.62, -1.75), C(0, low), C(0.62, -1.75),
                  (0.4, -1.5), C(0.2, -1.3)]  # fmt: skip
        if d.outfit == "sailor" and facing:
            # An open collar shows a slim neck running into the shoulders.
            t = (1 - self.face.build) * np.clip((view.cos - 0.5) / 0.3, 0, 1)
            open_top = {1.3: (0.1, -1.56), 1.5: (0.36, -1.64)}
            for i, (x, y) in enumerate(collar):
                if to := open_top.get(-y):
                    moved = x + (math.copysign(to[0], x) - x) * t, y + (to[1] - y) * t
                    collar[i] = C(*moved) if isinstance(collar[i], C) else moved
        neck = self._neck()
        if self.sculpted:  # It reaches up into the skull.
            neck = [(neck[0][0] + 0.3, *neck[0][1:]), *neck]
        throat = [Path.smooth(cut_ends(tube_outline(neck, view)), closed=True)]
        if bust.seen(collar, view) > 0.2:
            throat.append(Path.smooth(bust.wrap(collar, view), closed=True))
        chin = self.skull.wrap([(0, self._lower(-1.1))], self.view)[0][0] + self._ahead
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
            Shape(Path.smooth(under, closed=True), fill=self.skin_shade, role="shade")
            if view.cos > -0.2
            else Group(),
            fill=self.skin, stroke=self.line, stroke_width=ink, clip=True,
        )  # fmt: skip
        full, arms = self.face.build, {}
        for side in (-1, 1):
            rows = [(y, x * side, half, z, deep) for y, x, half, z, deep in self.frame["arm"]]
            path = Path.smooth(cut_ends(tube_outline(rows, view)), closed=True)
            over = (0.2 + 0.32 * full) * side * (1 if facing else -1)
            fold = Path([c + (-over, -0.35) for c in path.curves], path.closed)
            arms[side] = path, Shape(fold, fill=shade, role="shade")
        # Sleeves go behind the torso, except one that is turned towards the viewer.
        near = None if abs(view.sin) < 0.35 else (-1 if view.sin > 0 else 1)
        torso = tube_outline(self.frame["torso"], view)
        trunk = Path.smooth(cut_ends(torso), closed=True)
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
        if self.face.neck_lines and d.outfit != "sailor":
            for side in (-1, 1):
                for (x0, y0), (x1, y1) in _TENDONS:
                    tick = [(x0 * side, y0), (x1 * side, y1)]
                    if bust.seen(tick, view) == 1 and facing:
                        self.body.attach(self._ink(bust.wrap(tick, view), 0.024))
        if d.outfit != "sailor":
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
        parts += [(to_side(flap, side), {"fill": d.top, **line}) for side in (-1, 1)]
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
            folds += [to_side([(1.0, -2.62), (0.82, -2.72), (0.7, -2.9)], side),
                      to_side([(0.98, -2.9), (0.84, -3.06)], side)]  # fmt: skip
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

    def _pose_folds(self, ink: float):
        """Collarbones, and the creases that cloth falls into from the shoulders and armpits."""
        shade = mix_color(self.design.top, "#8a86c4", 0.35)
        for side in (-1, 1):
            bone = to_side([(0.08, -1.8), (0.2, -1.74), (0.34, -1.66)], side)
            if path := self._wear(bone, closed=False):
                look = {"stroke": mix_color(self.skin_shade, self.line, 0.25), "taper": "both"}
                self.body.attach(Shape(path, stroke_width=0.024, inked=False, role="shade", **look))
            broad = [
                [C(1.02, -2.72), (0.84, -2.98), C(0.6, -3.5), (0.8, -3.2)],
                [C(1.0, -3.2), (0.86, -3.5), C(0.72, -4.1), (0.9, -3.7)],
                [C(0.3, -3.5), (0.34, -4.0), C(0.46, -4.8), (0.26, -4.1)],
            ]
            for fold in broad:
                if path := self._wear(to_side(fold, side)):
                    self.body.attach(Shape(path, fill=shade, role="shade"))
            for fold in (
                [(1.0, -2.66), (0.82, -2.86), (0.68, -3.2)],
                [(0.98, -3.0), (0.84, -3.24)],
            ):
                if path := self._wear(to_side(fold, side), closed=False):
                    look = {"stroke": self.line, "stroke_width": ink * 0.7, "taper": "end"}
                    self.body.attach(Shape(path, **look))

    def _pose_sailor(self, ink: float):
        """A sailor collar with a stripe, and a scarf tied at the front."""
        d = self.design
        if self.detail:
            self._pose_folds(ink)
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
            flap(to_side(collar, side), to_side(stripe, side))
        if self.detail:  # The edge of the collar throws a thin shadow, and has a seam.
            for side in (-1, 1):
                seam = [C(0.42, -1.62), (0.4, -2.0), C(0.07, -2.66)]
                if path := self._wear(to_side(seam, side), closed=False):
                    tone = mix_color(d.collar, "white", 0.16)
                    look = {"stroke": tone, "stroke_width": 0.018, "inked": False}
                    self.body.attach(Shape(path, **look))
        scarf_shade = mix_color(d.scarf, "#4a1040", 0.35)
        flutter = self.hair_sway * 0.1
        for side in (-1, 1):
            tail = [C(0.02, -2.9), (0.26, -3.15), C(0.46 + flutter * side, -3.72),
                    C(0.24 + flutter * side, -3.66), C(0.1 + flutter * side, -3.8),
                    (0.06, -3.3)]  # fmt: skip
            wing = [C(0, -2.86), (0.3, -2.66), C(0.62, -2.72), (0.6, -2.98), C(0.5, -3.14),
                    (0.25, -3.06)]  # fmt: skip
            fold = [C(0, -2.9), (0.3, -2.92), C(0.5, -3.2), C(0.2, -3.2)]
            if path := self._wear(to_side(tail, side)):
                self.body.attach(Shape(path, fill=scarf_shade, **line))
            if path := self._wear(to_side(wing, side)):
                crease = Path.smooth(
                    self.frame["bust"].wrap(to_side(fold, side), self.stance, 0.02), closed=True
                )
                self.body.attach(
                    Shape(path, Shape(crease, fill=scarf_shade, role="shade"), fill=d.scarf,
                          clip=True, **line)
                )  # fmt: skip
        knot = [C(-0.13, -2.75), C(0.13, -2.75), C(0.13, -3.05), C(-0.13, -3.05)]
        if path := self._wear(knot):
            self.body.attach(Shape(path, fill=d.scarf, **line))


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
def body_frame(build: float, shoulders: float) -> dict:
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
