"""The sculpted head: a mesh that is turned, lit and traced into cels.

It follows the way 3D characters are drawn in anime games and concerts. The face is lit as if it
were a smooth egg, so that shadows fall in large clean shapes. Hair casts a shadow on the face by
being moved along the light. Lines are drawn where one surface passes in front of another, as pen
strokes (see :mod:`~animanim.ink`). The irises, lashes, brows, nose and mouth are drawn on the face,
in the style of the scene.
"""

from __future__ import annotations

import numpy as np
import skia

from .body import tube_outline
from .cel import Group, Shape
from .color import mix_color
from .drawing import circle_points
from .geometry import Corner, Path
from .ink import SPACING, longest_run, outline, strokes, tidy
from .locks import ACROSS, locks
from .parts import BROWS, EYES
from .sculpt import (
    EAR,
    IRIS,
    LASH,
    MOUTH,
    SKIN,
    TEETH,
    TONGUE,
    WHITE,
    Sheet,
    hair_mesh,
    head_mesh,
    unit,
)  # fmt: skip

#: Where the light comes from: the upper left, in front of the picture.
LIGHT = unit(np.array([-0.45, 0.55, 0.75]))
#: How many pixels a unit is traced at. A head is about two and a half units tall.
DETAIL = 150
#: One surface must be this far in front of another for a line between them.
STEP_FACE, STEP_HAIR = 0.13, 0.05
#: Where the hair begins on the skull: heights, and how far forward it grows at each.
HAIRLINE = (
    [-1.15, -1.0, -0.55, 0.0, 0.25, 0.5, 0.62, 0.72],
    [-9.0, -0.5, -0.35, -0.12, 0.3, 0.6, 0.8, 9.0],
)
#: The number of the hair on the skull, next to those of the strands.
SCALP = 10_000
#: The smooth shape that a head is lit as: its middle, and its size next to its width.
EGG = np.array([0.0, 0.05, -0.1]), np.array([1.0, 1.25, 1.0])


def _near(value, low, high, soft):
    """1 between two numbers, falling to 0 over a distance on either side."""
    return np.clip((value - low) / soft + 1, 0, 1) * np.clip((high - value) / soft + 1, 0, 1)


class SculptedParts:
    """Draws the sculpted head of a :class:`~animanim.character.Character`."""

    def _pose_sculpted(self):
        self._marks = {"nose": [], "mouth": [], "iris": {}, "hair": []}
        self.solid = head_mesh(self.design.head)
        self._sculpt_face()
        hair = self._sculpt_hair()
        self._draw_far_hair(hair)
        self._draw_face(hair)
        self._extras_under_hair()
        self._draw_near_hair(hair)
        self._extras_over_hair(self._near_outline)
        self._draw_brows()

    # The mesh

    def _expression(self) -> dict[str, float]:
        """How much of each shape in the mesh makes up the expression."""
        clip = np.clip
        opened = max(self.eye_open, 0) * self.design.lids
        opened *= (1 - clip(self.blink, 0, 1)) * (1 - clip(self.idle_blink, 0, 1))
        shut, smiling = clip(1 - opened, 0, 1), clip(self.eye_smile, 0, 1)
        gape = min(max(self.mouth_open, 0) + max(self.talk, 0) * 0.75, 1.2)
        wide = self.mouth_width * (1 + self.talk_width * max(self.talk, 0))
        round_ = clip((1 - wide) / 0.45, 0, 1)
        glad, bent = clip(self.smile, 0, 1), self.face.mouth_curve
        angry, sad = clip(self.brow_angle, 0, 1), clip(-self.brow_angle, 0, 1)
        return {
            "EYE_Close": shut * (1 - smiling), "EYE_Joy": shut * smiling,
            "EYE_Surprised": clip((opened - 1) / 0.2, 0, 1),
            "EYE_Angry": 0.7 * angry * (1 - shut), "EYE_Sorrow": 0.7 * sad * (1 - shut),
            "BRW_Angry": angry, "BRW_Sorrow": sad,
            "BRW_Surprised": clip(self.brow_height, 0, 1),
            "MTH_O": gape * round_,
            "MTH_Joy": gape * (1 - round_) * glad, "MTH_A": gape * (1 - round_) * (1 - glad),
            "MTH_Up": glad * bent * (1 - min(gape, 1)),
            "MTH_Down": clip(-self.smile, 0, 1) * bent,
        }  # fmt: skip

    def _sculpt_face(self):
        mesh, face = self.solid, self.face
        q = mesh.points.copy()
        first, last = mesh.marks["mouth"]
        under = q[first:last, 1].mean() - 0.06
        for name, amount in self._expression().items():
            if amount > 0.001 and name in mesh.morphs:
                at, by = mesh.morphs[name]
                if name in ("MTH_Up", "MTH_Down"):
                    # A closed mouth leaves the chin where it is. The mesh would flatten it.
                    amount = amount * np.clip((q[at, 1:2] - under) / 0.06 + 1, 0, 1)
                q[at] += by * amount
        mouth = q[first:last].mean(0)
        by_nose = np.exp(-(((q[:, 1] + 0.55) / 0.2) ** 2 + (q[:, 0] / 0.2) ** 2))
        # The lips stay shut below it.
        q[:, 1] += face.nose_level * by_nose * np.clip((q[:, 1] - mouth[1] - 0.03) / 0.09, 0, 1)
        first, _ = mesh.marks["nose"]
        tip = q[first + 1 : first + 3].mean(0)
        by_nose = np.exp(-((q[:, 0] / 0.13) ** 2) - ((q[:, 1] - tip[1]) / 0.13) ** 2)
        q[:, 2] += 0.16 * (face.nose_tip - 1) * by_nose * (q[:, 2] > 0.4)
        by_mouth = np.exp(-(((q[:, 0]) / 0.32) ** 4 + ((q[:, 1] - mouth[1]) / 0.3) ** 4))
        wide = self.mouth_shape.width * face.mouth * 1.25
        # An open mouth that doesn't smile is narrower, or it would be a slit.
        gape = np.clip(3 * (max(self.mouth_open, 0) + 0.75 * max(self.talk, 0)), 0, 1)
        broad = 0.5 if self.solid.base == "sharp" else 0.3  # The sharp head opens it wider.
        wide *= 1 - broad * gape * (1 - np.clip(self.smile, 0, 1))
        q[:, 0] *= 1 + (wide - 1) * by_mouth * (q[:, 2] > 0.4)
        # The corners of a smile go up further than the mesh takes them.
        curl = np.clip(self.smile, -1, 1) * face.mouth_curve * 0.05
        curl *= 1 - 0.7 * min(max(self.mouth_open, 0) + max(self.talk, 0), 1)
        curl = curl * np.exp(-(((q[:, 1] - mouth[1]) / 0.1) ** 4))
        q[:, 1] += curl * (np.minimum((q[:, 0] / 0.16) ** 2, 1.4) - 0.3) * by_mouth
        for side in (0, 1):
            self._shape_eye(q, side)
        self._shape_ears(q)
        # Full cheeks bulge out beside the mouth, and the front of the face stays as it is.
        x, y = np.abs(q[:, 0]), q[:, 1]
        round_ = np.exp(-(((y + 0.78) / 0.26) ** 2)) * np.clip((x - 0.12) / 0.3, 0, 1)
        q[:, 0] += np.sign(q[:, 0]) * 0.1 * face.cheeks * round_ * (q[:, 2] > -0.2)
        low, jaw = np.clip((-0.05 - q[:, 1]) / 0.25, 0, 1), face.jaw
        q[:, 0] *= face.width * (1 + (jaw - 1) * low)
        q[:, 1] = self._chin(q[:, 1])
        self._space = mesh.rounded(q)
        self._screen = np.stack(self.view.project(*self._space.T), axis=1)
        normals = np.stack(self.view.project(*mesh.normals.T), axis=1)
        smooth = unit((self._space - EGG[0]) / EGG[1])
        smooth = np.stack(self.view.project(*smooth.T), axis=1)
        self._facing = normals[:, 2]
        self._lit = unit(0.25 * normals + 0.75 * smooth) @ LIGHT
        # Ears are lit from their own side at every angle, so that their hollows show.
        ears = mesh.all_ears
        out = np.where(self._space[ears, 0] > 0, 0.75, -0.75)
        beside = np.stack([out, np.full(len(ears), 0.55), np.full(len(ears), -0.45)], axis=1)
        self._lit[ears] = (mesh.normals[ears] * beside).sum(1)

    @property
    def _eye_tall(self) -> float:
        """How tall the eyes are. Sculpted eyes are narrowed less than drawn ones."""
        tall = self.face.eye_height
        return tall**0.55 if tall < 1 else tall

    def _chin(self, y):
        """Move heights for a longer or shorter chin. What is below the chin moves along."""
        y = np.asarray(y, dtype=float)
        longer = 1.12 * (self.face.chin - 1)
        t = np.clip((-0.42 - y) / 0.8, 0, 1)
        return y - longer * t * (0.5 + 0.5 * t)

    def _shape_eye(self, q: np.ndarray, side: int):
        """Push the face around an eye into the shape that the design and the style ask for."""
        face, shape, plain = self.face, self.eye_shape, EYES["round"]
        cx, cy = self.solid.marks[f"iris {side}"][:2]
        out = 1 if side else -1
        x, y = (q[:, 0] - cx) * out, q[:, 1] - cy
        near = np.exp(-((x / 0.4) ** 6) - (y / 0.42) ** 6) * (q[:, 2] > 0.3)
        first, last = self.solid.marks[f"brow {side}"]
        near[first:last] = 0
        across = np.array([-0.23, -0.15, 0.0, 0.14, 0.25]) * 1.3
        above, below = (
            np.interp(x, across, np.subtract(one, other))
            for one, other in ((shape.upper, plain.upper), (shape.lower, plain.lower))
        )
        lid = above * np.clip(y / 0.2, 0, 1) + below * np.clip(-y / 0.2, 0, 1)
        tall, wide = 1.2 * self._eye_tall, 1.12 * face.eye_width
        moved_x = x * wide + 0.45 * (face.eye_spacing - 1)
        moved_y = (y + lid) * tall + x * shape.tilt * 0.8 + face.eye_level
        q[:, 0] += (moved_x - x) * near * out
        q[:, 1] += (moved_y - y) * near

    def _shape_ears(self, q: np.ndarray):
        shape, ears = self.ear_shape, self.solid.ears
        p = q[ears]
        out = np.where(p[:, 0] > 0, 1.0, -1.0)
        root = np.array([0.86, -0.42, -0.02])
        size = 0.84 * shape.size
        away = (p * np.stack([out, np.ones(len(p)), np.ones(len(p))], axis=1) - root) * size
        if shape.reach:  # Draw the top out into a point.
            up = np.clip((away[:, 1] - 0.05) / 0.3, 0, 1) ** 1.6
            away += up[:, None] * np.array([0.3, 0.42, -0.42]) * shape.reach
        q[ears] = (away + root) * np.stack([out, np.ones(len(p)), np.ones(len(p))], axis=1)

    def _mark(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """A row of places on the face: where they are on the screen, and which are in sight."""
        first, last = self.solid.marks[name]
        p = self._screen[first:last]
        return p[:, :2], (self._facing[first:last] > 0.08) & self._in_front(p)

    def _in_front(self, p: np.ndarray, slack: float = 0.05) -> np.ndarray:
        sheet = self._sheet
        row = np.clip(((sheet.top - p[:, 1]) * sheet.detail).astype(int), 0, sheet.shape[0] - 1)
        column = ((p[:, 0] - sheet.left) * sheet.detail).astype(int)
        column = np.clip(column, 0, sheet.shape[1] - 1)
        return p[:, 2] > sheet.depth[row * sheet.shape[1] + column] - slack

    # Hair

    def _sculpt_hair(self) -> list[dict]:
        """The strands of hair, in place: those in front of the body, and those behind it."""
        style, fringe = self.hair_style, self.fringe
        pieces = []
        if style.mesh:
            own = hair_mesh(style.mesh)
            keep = ~own.tufts if not self.design.ahoge else np.ones(len(own.tufts), bool)
            if style.without:
                keep &= ~np.isin(np.arange(len(keep)), style.without)
            if fringe.mesh != style.mesh:
                front = _is_fringe(own)
                if fringe.mesh:
                    other = hair_mesh(fringe.mesh)
                    clips = np.isin(np.arange(len(other.tufts)), fringe.without)
                    chosen = _is_fringe(other) & ~clips
                    # Short hair keeps its own locks at the sides, not long ones.
                    if other.lowest[chosen].min() < own.lowest[keep].min() - 0.15:
                        chosen &= other.lowest > -0.5
                        front &= own.lowest > -0.5
                    pieces.append((other, chosen))
                keep &= ~front
            pieces.append((own, keep))
        self._hair_low = min((float(m.lowest[k].min()) for m, k in pieces if k.any()), default=-1)
        out = []
        for mesh, keep in pieces:
            q = mesh.points.copy()
            q[:, 0] *= self.face.width
            q[:, 1] = self._chin(q[:, 1])
            x, y, z = self.view.project(*q.T)
            drop = np.maximum(0.6 - y, 0) / 3
            x, y = self._clear_irises(mesh, x, y, z)
            x = x + self.hair_sway * drop**1.5 * 0.7
            y = y + abs(self.hair_sway) * drop**2 * 0.08
            hangs = self.view.project(*mesh.hangs.T)[2]
            neck = self.view.project(0.0, -1.2, -0.25)[2]
            behind = (hangs < neck - 0.1) & (mesh.lowest < -0.9)
            normals = np.stack(self.view.project(*mesh.normals.T), axis=1)
            smooth = unit((q - EGG[0]) / EGG[1])
            smooth = np.stack(self.view.project(*smooth.T), axis=1)
            normal = unit(0.05 * normals + 0.95 * smooth)
            shown = keep[mesh.labels]
            # The scalp is one piece all round, so only its part behind the neck goes there.
            corners = mesh.faces
            nape = (z[corners].mean(1) < neck + 0.3 * max(self.view.cos, 0)) & (
                mesh.points[corners, 1].mean(1) < -0.5
            )
            behind = behind[mesh.labels] | (nape & (mesh.labels == 0))
            points = np.stack([x, y, z], axis=1)
            out.append(
                {
                    "points": points, "mesh": mesh,
                    "locks": [(lock, lock.lines(points)) for lock in locks(mesh.name)], 
                    "lit": normal @ LIGHT,
                    "rise": normal[:, 1], "near": shown & ~behind,
                    "far": shown & behind,
                }
            )  # fmt: skip
        return out

    def _iris_place(self, side: int):
        """The middle of an iris in space, half its width and height, and the plane it is on."""
        face = self.face
        cx, cy, cz, wide, tall, bend = self.solid.marks[f"iris {side}"]
        out = 1 if side else -1
        cx += out * (0.45 * (face.eye_spacing - 1) + 0.42 * face.eye_width * face.iris_out)
        cx *= face.width
        size = self.iris_size * face.iris * self.design.iris * self.eye_shape.iris
        w, h = (
            wide * size * 1.12 * face.eye_width,
            tall * size * 1.16 * self._eye_tall * face.iris_tall,
        )
        # The iris lies on the curve of the eye, so it narrows as the head turns.
        flat = np.array([1.0, 0.0, -out * bend / wide * 0.75])
        return np.array([cx, cy + face.eye_level, cz]), w, h, flat / np.linalg.norm(flat)

    def _clear_irises(self, mesh, x, y, z):
        """Move hair that would hang in front of an iris. The tips of the fringe go up to the lid,
        and longer strands go aside."""
        tips = mesh.lowest[mesh.strands] > -0.62
        for side in (0, 1):
            out = 1 if side else -1
            middle, w, h, flat = self._iris_place(side)
            ex, ey, ez = self.view.project(*middle)
            along, _, _ = self.view.project(*flat)
            if self.view.project(out * 0.35, 0.0, 1.0)[2] < 0:
                continue
            w = abs(along) * w + 0.09 * abs(self.gaze_x) + 0.07
            front = z > ez - 0.12
            lid = ey + 0.27 * self._eye_tall * max(self.eye_shape.height, 0.8) + 0.03
            deep = np.maximum(lid + 0.5 - y, 0)
            over = tips & front
            up = lid + 0.5 - 0.5 * (1 - np.exp(-deep / 0.5)) - y
            y = y + np.where(over & (deep > 0), up, 0) * _near(x, ex - w - 0.05, ex + w + 0.05, 0.1)
            # Aside is towards the ear, or the edge of the face where the ear is out of sight.
            aside = out if out * self.view.sin >= 0 else np.sign(
                self.view.project(out * 1.0, -0.2, 0.0)[0] - ex)  # fmt: skip
            along = (x - ex) * aside
            level = _near(y, ey - h - 0.05, lid, 0.4)
            move = ~tips & front & (along > -w - 0.1) & (along < w + 0.35)
            pushed = np.where(along < w, w + 0.1 * (along + w), w * 1.2 + (along - w) * 0.9)
            x = x + np.where(move, np.maximum(pushed - along, 0) * level, 0) * aside
        return x, y

    def _hair_sheet(self, hair, which: str, under=None) -> tuple:
        """Draw strands, and return the sheet with the strand, light and rise of each pixel."""
        sheet = Sheet(*self._frame(hair), DETAIL)
        if under is not None:
            sheet.depth[:] = under.depth
        size = len(sheet.depth)
        strand = np.zeros(size, dtype=int)
        lit, rise, first = np.zeros(size), np.zeros(size), 1
        for piece in hair:
            mesh = piece["mesh"]
            faces, labels = mesh.faces[piece[which]], mesh.labels[piece[which]]
            if len(faces):
                won = sheet.draw(piece["points"], faces, both_sides=True)
                strand[won] = labels[sheet.hit[won]] + first
                lit[won] = sheet.blend(piece["lit"], faces, won)
                rise[won] = sheet.blend(piece["rise"], faces, won)
            first += len(mesh.middles)
        strand, lit, rise = (sheet.grid(v) for v in (strand, lit, rise))
        # Strands seen from their edge would only be stray lines.
        strand[~_solid(strand > 0, 3)] = 0
        return sheet, strand, lit, rise

    def _frame(self, hair) -> tuple[float, float, float, float]:
        """The part of the picture that the head and hair cover."""
        points = [self._screen, *(piece["points"] for piece in hair)]
        low = np.min([p[:, :2].min(0) for p in points], axis=0)
        high = np.max([p[:, :2].max(0) for p in points], axis=0)
        return *(low - 0.05), *(high + 0.05)

    def _hair_lines(self, sheet: Sheet, strand, edge: Path) -> Group:
        """The outline of the hair, and lines where one strand is in front of another."""
        shown = strand > 0
        edges = _jumps(sheet.grid(sheet.depth), shown, STEP_HAIR, strand)
        # Strands that run along the outline would double it.
        rim = _grown(~shown, int(0.055 * DETAIL))
        chains = []
        for chain in tidy(sheet.lines(*edges, smooth=3, least=6), 0.3):
            away = ~sheet.at(rim, chain)
            begin, end = longest_run(away)
            if (end - begin) * SPACING < 0.25:
                continue
            # A line may still reach the outline, but not run along it.
            begin, end = max(begin - 6, 0), min(end + 6, len(chain))
            chains.append(chain[begin:end])
        out = Group(Shape(edge, stroke=self.line, stroke_width=0.04, taper="pen"))
        for chain in chains:
            ends = sheet.at(rim, chain[[0, -1]])
            taper = "both" if ends[0] == ends[1] else "end" if ends[0] else "start"
            runs = [c for c in strokes(chain, False, 0.025, sharp=80) if _span(c) > 0.12]
            if not runs:
                continue
            taper = "both" if len(runs) > 1 else taper
            width = 0.03 * np.clip(len(chain) * SPACING / 0.7, 0.55, 1)
            path = Path(runs, [False] * len(runs))
            out.attach(Shape(path, stroke=self.line, stroke_width=width, taper=taper))
        return out

    def _fringe_locks(self) -> list[np.ndarray]:
        """The pointed locks of the fringe, as outlines that run down one side and up the other."""
        style = self.fringe
        if not self.detail or not style.points or not self.hair_style.mesh:
            return []
        out, size = [], self.face.width
        sway = self.hair_sway * 0.05
        short = style is not self.hair_style and self._hair_low > -1.6
        for root, tip, low, wide, *cut in style.points:
            if short and low < -0.5:  # Short hair has no long locks beside the face.
                continue
            t = np.linspace(0, 1, 9)
            y = 0.9 + (low - 0.9) * t
            half = wide / 2 * (1 - t**2.2) * (0.8 + 0.5 * t)
            if cut:  # The last point is the middle of a straight cut.
                t[-2], t[-1] = 1.0, 1.0
                y = 0.9 + (low - 0.9) * t
                half = wide / 2 * np.append(0.84 + 0.26 * t[:-1] - 0.16 * t[:-1] ** 6, 0)
                y[-1] -= 0.012
            middle = root + (tip - root) * t**1.4
            down, up = (self._on_forehead(middle + s * half, y, size) for s in (-1, 1))
            front = self.view.project(*_forehead(middle[-4], y[-4], size))[2]
            if front < -0.1:
                continue
            for edge in (down, up):
                edge[:, 0] += sway * t**2
            if cut:  # No two locks are cut at quite the same angle.
                slant = 0.05 * (_chance(int(100 + root)) - 0.5)
                down[-2, 1] += slant
                up[-2, 1] -= slant
            clear = self._beside_irises if low < -0.5 else self._over_irises
            out.append(clear(np.concatenate([down, up[-2::-1]])))
        return out

    def _on_forehead(self, angle, y, size) -> np.ndarray:
        x, y, _ = self.view.project(*_forehead(angle, self._chin(y), size))
        return np.stack([x, y], axis=1)

    def _beside_irises(self, p: np.ndarray) -> np.ndarray:
        """Move a lock that hangs past the eyes away from the irises, towards its own side."""
        for side in (0, 1):
            middle, w, h, flat = self._iris_place(side)
            ex, ey, ez = self.view.project(*middle)
            if ez < -0.3:
                continue
            w = abs(self.view.project(*flat)[0]) * w + 0.09 * abs(self.gaze_x) + 0.1
            if self._turned > 30 and (side > 0) == (self.view.sin > 0):
                w += 0.12
            level = _near(p[:, 1], ey - h - 0.1, ey + h + 0.1, 0.5)
            hang = p[level > 0.99] if (level > 0.99).any() else p
            away = np.sign(hang[:, 0].mean() - ex) or 1.0
            short = w - (away * (hang[:, 0] - ex)).min()
            if short > 0:
                p[:, 0] += away * short * level
        return p

    def _over_irises(self, p: np.ndarray) -> np.ndarray:
        """Shorten a lock that would hang in front of an iris."""
        top = p[:, 1].max()
        for side in (0, 1):
            middle, w, _, flat = self._iris_place(side)
            ex, ey, ez = self.view.project(*middle)
            if ez < -0.3:
                continue
            w = abs(self.view.project(*flat)[0]) * w + 0.09 * abs(self.gaze_x) + 0.09
            if self._turned > 30 and (side > 0) == (self.view.sin > 0):
                w += 0.12  # The far iris is drawn further in, to stay whole.
            lid = ey + 0.27 * self._eye_tall * max(self.eye_shape.height, 0.8) + 0.04
            beside = np.abs(p[:, 0] - ex) < w
            if beside.any() and (low := p[beside, 1].min()) < lid:
                p[:, 1] = top - (top - p[:, 1]) * (top - lid) / (top - low)
        return p

    def _draw_fringe(self, locks, dark: Path):
        """Lay the locks over the hair, the middle ones last."""
        for p in sorted(locks, key=lambda p: -abs(p[len(p) // 2, 0])):
            tip = len(p) // 2
            cut = abs(p[tip, 1] - (p[tip - 1, 1] + p[tip + 1, 1]) / 2) < 0.014
            sharp = {0, tip, len(p) - 1} | ({tip - 1, tip + 1} if cut else set())
            corners = [Corner(*q) if i in sharp else tuple(q)
                       for i, q in enumerate(p)]  # fmt: skip
            path = Path.smooth(corners, closed=True)
            self._marks["hair"].append(path)
            shape = Shape(path, fill=self._tone(), clip=True)
            shape.attach(Shape(dark, fill=self._tone(1), role="shade"))
            # A darker side sets each lock apart from the next.
            t = np.linspace(0, 1, tip + 1)[:, None]
            inner = p[: tip + 1] + (p[tip:][::-1] - p[: tip + 1]) * 0.42 * np.clip(
                3 * t - 0.6, 0, 1
            )
            side = [Corner(*p[3]), *p[4:tip], Corner(*p[tip]), *inner[4:tip][::-1]]
            tone = self._tone(0.6)
            shape.attach(Shape(Path.smooth(side, closed=True), fill=tone, role="shade"))
            self.head.attach(shape)
            for edge, start in ((p[: tip + 1], 2), (p[tip:][::-1], 4)):
                line = edge[start:]
                if cut:
                    line = [*line[:-2], Corner(*line[-2]), line[-1]]
                line = Path.smooth(line)
                self.head.attach(Shape(line, stroke=self.line, stroke_width=0.036, taper="lock"))

    def _fringe_labels(self, hair) -> list[int]:
        """The numbers on the sheet of the strands that end on the forehead."""
        out, first = [], 1
        for piece in hair:
            mesh = piece["mesh"]
            short = _is_fringe(mesh) & (mesh.lowest > -0.4)
            out += (np.flatnonzero(short) + first).tolist()
            first += len(mesh.middles)
        return out

    def _hair_strokes(self, sheet: Sheet, strand, hair, which: str) -> tuple[list, list]:
        """Lines along the locks: thin ink lines, and broader ones in the colour of the shade."""
        rim, first = _grown(strand == 0, int(0.05 * DETAIL)), 1
        ink, tone = [], []
        for piece in hair:
            for lock, lines in piece["locks"]:
                for k, line in enumerate(lines):
                    vary = _chance(7 * lock.strand + k)
                    if abs(ACROSS[k]) > 0.9 or vary > 0.85:
                        continue
                    on = (sheet.at(strand, line) == lock.strand + first) & ~sheet.at(rim, line)
                    begin, end = longest_run(on)
                    if end - begin < 4:
                        continue
                    # Each line covers its own part of the lock.
                    part = end - begin
                    begin += int(part * 0.45 * _chance(3 * lock.strand + k))
                    end -= int(part * 0.3 * _chance(5 * lock.strand + k))
                    if end - begin < 4:
                        continue
                    way = np.diff(line[begin:end, :2], axis=0)
                    if np.linalg.norm(way.sum(0)) < 0.93 * np.linalg.norm(way, axis=1).sum():
                        continue  # Hair that curls up at its root would leave a squiggle.
                    (ink if vary < 0.38 else tone).append(Path.smooth(line[begin:end, :2]))
            first += len(piece["mesh"].middles)
        return ink, tone

    def _attach_strokes(self, shape: Shape, sheet: Sheet, strand, hair, which: str):
        if not self.detail:
            return
        ink, tone = self._hair_strokes(sheet, strand, hair, which)
        dark = self._tone(0.6)
        for path in tone:
            look = {"stroke": dark, "stroke_width": 0.05 * self.detail, "taper": "both"}
            shape.attach(Shape(path, role="shade", inked=False, **look))
        for path in ink:
            look = {"stroke": self.line, "stroke_width": 0.017 * self.detail, "taper": "both"}
            shape.attach(Shape(path, **look))

    def _loose_hairs(self, hair) -> list[Shape]:
        """Single hairs that stand a little off the outline, on long and loose hair."""
        if not self.detail or self.hair_style.cropped or self.hair_style.ragged:
            return []
        out = []
        for piece in hair:
            shown = np.unique(piece["mesh"].labels[piece["near"] | piece["far"]])
            for lock, lines in piece["locks"]:
                chance = _chance(11 * lock.strand + 5)
                if chance > 0.5 or lock.reach > -1.0 or lock.strand not in shown:
                    continue
                line = lines[2][:, :2].copy()
                way = 1 if line[-1, 0] > 0 else -1
                t = np.linspace(0, 1, len(line))
                line[:, 0] += way * (0.02 + 0.08 * chance) * np.sin(np.pi * t**0.8) ** 1.5
                line[:, 0] += way * 0.05 * chance * t**3
                look = {"stroke": self._tone(), "stroke_width": 0.022, "taper": "both"}
                out.append(Shape(Path.smooth(line), inked=False, **look))
        return out

    def _draw_far_hair(self, hair):
        if not any(piece["far"].any() for piece in hair):
            return
        sheet, strand, lit, _ = self._hair_sheet(hair, "far")
        behind = self._tone(0.3)
        path, edge = outline(sheet.loops(_even(strand > 0), 1.5, 60), 0.02)
        shape = Shape(path, fill=behind, clip=True)
        # What hangs behind the neck is in shadow.
        dark = Path.smooth([(-0.75, 0), (0.95, 0), (1.05, -1.6), (0.6, -3.2), (-0.6, -1.9)], True)
        shape.attach(Shape(dark, fill=self._tone(0.75), role="shade"))
        self._attach_strokes(shape, sheet, strand, hair, "far")
        self.back_hair.attach(*self._loose_hairs(hair))
        self.back_hair.attach(shape, self._hair_lines(sheet, strand, edge))

    def _draw_near_hair(self, hair):
        self._near_outline = None
        if not hair:
            return
        sheet, strand, lit, rise = self._near_sheet
        shown = strand > 0
        if not shown.any():
            return
        path, edge = outline(sheet.loops(_even(shown, 3, self._notch), 1.5, 140, 280), 0.02)
        self._marks["hair"].append(path)
        self._near_outline = path
        shape = Shape(path, fill=self._tone(), clip=True)
        dark = _even(shown & (lit < 0.05), 6)
        shape.attach(Shape(_flat(sheet, dark, 90), fill=self._tone(1), role="shade"))
        self._attach_strokes(shape, sheet, strand, hair, "near")
        self.head.attach(shape, self._hair_lines(sheet, strand, edge))
        self._draw_fringe(self._locks, _flat(sheet, dark, 90))
        shine = self._fine_shine() if self.fine_shine else self._shine()
        shine = Shape(shine, fill=self.hair_light, role="light")
        self.head.attach(Shape(path, shine, clip=True))
        tufts = any(
            piece["mesh"].tufts[np.unique(piece["mesh"].labels[piece["near"]])].any()
            for piece in hair
        )
        if self.design.ahoge and not tufts:
            self._pose_ahoge(0.06)

    @property
    def _notch(self) -> int:
        """Notches in the hair narrower than twice this are filled. Spiky hair keeps its own."""
        return 3 if self.hair_style.cropped or self.hair_style.ragged else 6

    def _shine(self) -> Path:
        """The light on the crown, as an illustrator draws it: a band with a few long teeth.

        It faces the viewer at every angle, so it stays in place as the head turns.
        """
        x0, y0, _ = self.view.project(0.0, 0.72, -0.05)
        half = 1.12 * self.face.width
        # Each hairstyle gets its own teeth.
        vary = sum(map(ord, self.hair_style.mesh)) % 7
        bands = []
        for start, end, teeth in ((-66, -44, 4), (-37, 34, 13), (41, 60, 4)):

            def on(degrees, drop):
                a = np.radians(degrees)
                # The teeth follow the hair, which spreads out from the crown.
                return x0 + half * np.sin(a) * (1 + 0.25 * drop), y0 + 0.36 * np.cos(a) - 0.1 - drop

            step, upper, lower = (end - start) / teeth, [], []
            for k in range(teeth):
                rise, long = (_chance(13 * vary + 5 * k + start + n) for n in (0, 2))
                # The band is thinner at its ends.
                size = 0.35 + 0.65 * np.sin(np.pi * (k + 0.5) / teeth)
                upper += [on(start + step * k, 0.03), Corner(*on(start + step * (k + 0.4),
                          -0.09 * rise * size))]  # fmt: skip
                tip = on(start + step * (k + 0.55), 0.07 + 0.24 * long * size)
                lower += [Corner(*on(start + step * (k + 0.05), 0.07)), Corner(*tip)]
            points = [Corner(*on(start - 1, 0.06)), *upper, Corner(*on(end + 1, 0.06)),
                      *lower[::-1]]  # fmt: skip
            bands.append(Path.smooth(points, closed=True).curves[0])
        return Path(bands, [True] * len(bands))

    def _fine_shine(self) -> Path:
        """The light on the crown as many thin strokes, one for each strand it falls on."""
        x0, y0, _ = self.view.project(0.0, 0.72, -0.05)
        half, strokes = 1.1 * self.face.width, []
        for k, a in enumerate(np.linspace(-66, 62, 44)):
            fade = np.cos(np.radians(a * 1.15))
            chance = _chance(7 * k + 3)
            if chance < 0.3 or abs(np.sin(a * 0.11 + 1)) < 0.25:  # The band has gaps in it.
                continue
            a = np.radians(a + 2 * chance)
            top = 0.05 * _chance(3 * k + 1)
            drop = np.linspace(top, top + (0.1 + 0.24 * chance) * (0.5 + 0.5 * fade), 5)
            x = x0 + half * np.sin(a) * (1 + 0.25 * drop)
            y = y0 + 0.36 * np.cos(a) - 0.06 - drop
            wide = (0.008 + 0.014 * _chance(5 * k)) * np.array([0, 0.8, 1, 0.6, 0])
            points = [Corner(x[0], y[0]), *zip(x[1:4] + wide[1:4], y[1:4], strict=True),
                      Corner(x[4], y[4]),
                      *zip((x - wide)[3:0:-1], y[3:0:-1], strict=True)]  # fmt: skip
            strokes.append(Path.smooth(points, closed=True).curves[0])
        return Path(strokes, [True] * len(strokes))

    # The face

    def _draw_face(self, hair):
        mesh, faces = self.solid, self.solid.faces
        sheet = self._sheet = Sheet(*self._frame(hair), DETAIL)
        lash = mesh.labels == LASH
        kinds = np.full(len(sheet.depth), -1)
        solid = ~lash if self.ear_shape.rim else ~lash & (mesh.labels != EAR)
        if self.view.cos < -0.2:  # The mouth is hollow, and must not be seen from behind.
            solid &= ~np.isin(mesh.labels, (MOUTH, TONGUE, TEETH, WHITE, IRIS))
        plain = np.flatnonzero(solid)
        won = sheet.draw(self._screen, faces[plain])
        kinds[won] = mesh.labels[plain[sheet.hit[won]]]
        lit = np.zeros(len(kinds))
        lit[won] = sheet.blend(self._lit, faces[plain], won)
        deep, high = np.zeros(len(kinds)), np.zeros(len(kinds))
        high[won], deep[won] = sheet.blend(self._space[:, 1:], faces[plain], won).T
        nape = self._nape_area(sheet)
        self._draw_far_jaw(sheet, kinds, nape, sheet.grid(high))
        bare = kinds >= 0
        self._draw_lashes(sheet, kinds)
        depth, kinds = sheet.grid(sheet.depth), sheet.grid(kinds)
        # The mesh is open below the skull and behind the ears.
        whole = _filled(
            sheet,
            sheet.trace(_grown((kinds >= 0) | (nape & (self.view.cos < 0)), 1), 0.8, holes=False),
        )
        gaps = ~_grown(~whole, 1) & (kinds < 0)
        gaps &= ~nape | (self.view.cos > 0)
        kinds[gaps], depth[gaps] = SKIN, -9
        bare = sheet.grid(bare) | gaps
        lit, deep, high = sheet.grid(lit), sheet.grid(deep), sheet.grid(high)
        self._near_sheet = near = self._hair_sheet(hair, "near", under=sheet)
        if self.hair_style.mesh:  # Hair grows on the skull too, and shows between the strands.
            rows, reach = HAIRLINE
            line = np.interp(high, self._chin(rows), reach)
            bare_scalp = (near[1] == 0) & (kinds == SKIN) & (deep < line) & ~gaps
            for values, own in zip(near[1:], (SCALP, lit, high / 1.5), strict=True):
                values[bare_scalp] = np.broadcast_to(own, values.shape)[bare_scalp]
        self._locks = self._fringe_locks()
        if self._locks:  # The drawn locks take the place of the ends of the fringe.
            tips = [lock[len(lock) // 2, 0] for lock in self._locks]
            across = near[0].left + np.arange(near[0].shape[1]) / DETAIL
            ends = (across > min(tips) + 0.08) & (across < max(tips) - 0.08)
            ends = ends & (kinds == SKIN) & (high < self._chin(0.56)) & (deep > 0.35)
            near[1][ends & np.isin(near[1], self._fringe_labels(hair))] = 0
        head = kinds >= 0
        hair_shown = near[1] > 0
        if hair_shown.any():  # Hair that passes behind the face, so that no gap shows.
            under = _even(hair_shown, 3, self._notch) & ~_grown(~hair_shown, 2) | (
                _grown(hair_shown, 4) & head
            )
            self.head.attach(Shape(sheet.trace(under, least=140), fill=self._tone()))
        skin = Shape(sheet.trace(bare), fill=self.skin, clip=True)
        self._marks["face"] = [skin.path]
        shade = lit < np.where(kinds == EAR, 0.3, -0.2)
        over = hair_shown & head
        for lock in self._locks:
            over |= _filled(sheet, Path.smooth(lock, closed=True)) & head
        fall = self.face.fringe_shadow * 0.12
        down, aside = int(fall * DETAIL), int(fall * 0.35 * DETAIL)
        if over.any() and down:
            shade |= _moved(over, down, aside)
        shade &= np.isin(kinds, (SKIN, EAR, LASH, WHITE, IRIS))
        skin.attach(Shape(_flat(sheet, _even(shade), 40), fill=self.skin_shade, role="shade"))
        self._draw_blush(skin)
        self._draw_nose(skin)
        self._draw_mouth(skin, sheet, kinds)
        self.head.attach(skin, self._face_lines(sheet, bare, kinds, depth, deep, nape))
        eyes = Group()
        self.head.attach(eyes)
        for side in (0, 1):
            self._draw_eye(eyes, sheet, kinds, side)

    def _draw_lashes(self, sheet: Sheet, kinds):
        """Lashes are painted on sheets, whose clear parts are cut away."""
        mesh, weight = self.solid, self.face.lashes * self.eye_shape.lash
        chosen = mesh.labels == LASH
        if weight < 0.7:  # Light lashes are only the line of the lid.
            thin = np.argmax([mesh.uv[mesh.faces[chosen & (mesh.sheet == s)]][..., 1].max()
                              for s in (0, 1)])  # fmt: skip
            chosen &= mesh.sheet == thin
        which = np.flatnonzero(chosen)
        limit = float(np.interp(weight, [0.4, 1.0, 1.3], [190, 110, 60]))

        def solid(t, w):
            at = (mesh.uv[mesh.faces[which[t]]] * w[..., None]).sum(1)
            on = mesh.sheet[which[t]]
            alpha = np.zeros(len(t))
            for i, picture in enumerate(mesh.lashes):
                high, wide = picture.shape
                row = np.clip((at[:, 1] * high).astype(int), 0, high - 1)
                column = np.clip((at[:, 0] * wide).astype(int), 0, wide - 1)
                alpha = np.where(on == i, picture[row, column], alpha)
            return alpha > limit

        raised = self._screen + (0, 0, 0.012)
        won = sheet.draw(raised, mesh.faces[which], both_sides=True, cut=solid)
        kinds[won] = LASH

    def _nape_area(self, sheet: Sheet) -> np.ndarray:
        """Where the neck is, and a little above it."""
        rows = [(-0.3, *self._neck()[0][1:]), *self._neck()[1:]]
        if self.view.cos < 0:
            rows = self._neck()
        size, up, ahead = self.face.head, self.face.neck_length, self._ahead
        nape = [(x / size - ahead, (y - up) / size) for x, y in tube_outline(rows, self.stance)]
        area = _filled(sheet, Path.smooth(nape, closed=True))
        # From behind, the neck and its lines are in front of the jaw.
        return _grown(area, 2) if self.view.cos < 0 else area

    def _draw_far_jaw(self, sheet: Sheet, kinds, nape, high):
        """The inside of the far cheek and jaw, which shows below the skull from behind."""
        if self.view.cos > 0.1:
            return
        skin = self.solid.faces[self.solid.labels == SKIN][:, ::-1]
        empty = kinds < 0
        won = sheet.draw(self._screen - (0, 0, 3), skin) & empty
        kinds[won] = SKIN
        # The neck is in front of it.
        kinds[(nape & (sheet.grid(won) | (high < self._chin(-1.0)))).ravel()] = -1

    def _face_lines(self, sheet: Sheet, head, kinds, depth, deep, nape) -> Group:
        """Lines at the edge of the head, and where a part of it is in front of another."""
        # The skull runs into the neck without a line behind the jaw.
        hidden = nape & (deep < -0.1)
        inner = np.isin(kinds, (WHITE, IRIS, LASH, MOUTH, TONGUE, TEETH))
        step = np.where(_grown(kinds == EAR, 3), 0.05, STEP_FACE)
        edges = []
        for axis in (1, 0):
            (a, b), (g, h) = _pairs(head, axis), _pairs(hidden, axis)
            edges.append((a != b) & ~(g | h))
        jumps = _jumps(depth, head & ~_grown(inner, 1) & (depth > -8), step)
        if self._turned < 52 and self._marks["nose"]:  # Its own stroke draws the nose.
            x, y = self._marks["nose"][2]
            across = np.abs(sheet.left + np.arange(sheet.shape[1]) / DETAIL - x) < 0.16
            level = np.abs(sheet.top - np.arange(sheet.shape[0]) / DETAIL - y) < 0.2
            by_nose = level[:, None] & across
            jumps = [e & ~by_nose[: e.shape[0], : e.shape[1]] for e in jumps]
        out = Group()
        for lines, least, loose, taper in (
            (edges, 0.16, 0.012, "pen"),
            (jumps, 0.08, 0.02, "tips"),
        ):
            found = []
            for chain in tidy(sheet.lines(*lines, smooth=3, least=6), least):
                found += strokes(chain, False, loose)
            path = Path(found, [False] * len(found))
            out.attach(Shape(path, stroke=self.line, stroke_width=0.038, taper=taper))
        return out

    def _draw_eye(self, eyes: Group, sheet: Sheet, kinds, side: int):
        columns = sheet.left + (np.arange(sheet.shape[1]) + 0.5) / sheet.detail
        out = 1 if side else -1
        (cx, cy, cz), w, h, flat = self._iris_place(side)
        open_ = np.isin(kinds, (WHITE, IRIS))
        across, _, _ = self.view.project(np.array([cx - 0.35, cx + 0.35]), 0.0, cz)
        reach = np.sort(across) + (-0.12, 0.12)
        others, _, _ = self.view.project(np.array([-cx]), 0.0, cz)
        here, _, _ = self.view.project(np.array([cx]), 0.0, cz)
        nearest = np.abs(columns - here) <= np.abs(columns - others)
        near = (columns > reach[0]) & (columns < reach[1]) & nearest
        open_ = open_ & near
        far = out * self.view.sin > 0
        if far and self._turned > 50 and np.ptp(across) < 0.28:  # It is behind the nose.
            return
        shape = self._expression()
        shut = shape["EYE_Close"] + shape["EYE_Joy"]
        lash = (kinds == LASH) & near
        if shut > 0.8 and lash.any(axis=0).sum() > 12:
            eyes.attach(self._closed_eye(sheet, lash, out))
            return
        if open_.sum() < 260:  # Out of sight but for a sliver.
            lashes = sheet.loops(_even((kinds == LASH) & near, 2), 1.2, 40)
            eyes.attach(Shape(outline(lashes, 0.008)[0], fill=self.line, role="ink"))
            if open_.sum() < 30:
                return
        white = Shape(sheet.trace(open_, 1.5), fill="#fffdfb", clip=True)
        if open_.sum() >= 260:
            lashes = self._lash_shapes(sheet, open_, out)
        else:
            lashes = []
        (ox, oy, _), (ux, uy, _), (vx, vy, _) = (
            self.view.project(*v) for v in ((cx, cy, cz), flat, (0.0, 1.0, 0.0))
        )

        # The far iris stays whole at the edge of the face, and gets narrow there.
        front = 1 if self.view.sin > 0 else -1
        if self._turned > 30 and out == front:
            size = open_.sum(axis=1)
            ends = [np.flatnonzero(row)[[0, -1]] for row in open_[size > 0.6 * size.max()]]
            ends = np.sort(columns[np.array(ends)] * front, axis=1)
            low, high = ends[:, 0].min(), ends[:, 1].min()  # Inside the face in every row.
            room = (high - low) / max(2 * abs(ux) * w, 1e-6)
            if room < 0.45:  # Only a sliver is left, which would be a stray mark.
                eyes.attach(white, *lashes)
                return
            ux, uy = ux * min(room, 1), uy * min(room, 1)
            ox -= front * np.clip(ox * front - high + abs(ux) * w, 0, 0.2)

        def on(points):
            return [type(p)(ox + p[0] * ux + p[1] * vx, oy + p[0] * uy + p[1] * vy)
                    if hasattr(p, "x") else (ox + p[0] * ux + p[1] * vx, oy + p[0] * uy + p[1] * vy)
                    for p in points]  # fmt: skip

        # In a blink the iris comes down with the lid, so that the eye doesn't seem to roll up.
        blink = np.clip(max(self.blink, self.idle_blink), 0, 1)
        x, y = self.gaze_x * 0.1, self.gaze_y * 0.08 * (1 - blink) - 0.1 * blink
        self._marks["iris"][out] = on(circle_points(x, y, w, h))
        self._paint_iris(white, out, on, x, y, w, h)
        lid = open_ & ~_moved(open_, int(0.07 * self.face.eye_height**0.5 * DETAIL), 0)
        white.attach(Shape(sheet.trace(lid, 1.5), fill="#5a4a7a59"))
        eyes.attach(white, *lashes)

    def _closed_eye(self, sheet: Sheet, lash, out: int) -> Shape:
        """A closed eye as one curved stroke of ink, thickest in the outer half."""
        weight = self.face.lashes * self.eye_shape.lash
        used = np.flatnonzero(lash.sum(axis=0) > 1)
        columns = used if out > 0 else used[::-1]  # From the nose outwards.
        x = sheet.left + (columns + 0.5) / sheet.detail
        rows = np.arange(len(lash))[:, None]
        middle = (lash[:, columns] * rows).sum(axis=0) / lash[:, columns].sum(axis=0)
        t, s = np.linspace(0, 1, len(x)), np.linspace(0, 1, 9)
        y = np.polyval(np.polyfit(t, sheet.top - middle / sheet.detail, 3), s)
        px = np.interp(s, t, x)
        thick = 0.03 * (0.6 + 0.4 * weight)
        thick = thick * np.interp(s, [0, 0.3, 0.7, 0.92, 1], [0.15, 0.75, 1, 0.6, 0])
        above = list(zip(px.tolist(), (y + thick).tolist(), strict=True))
        below = list(zip(px.tolist(), (y - thick).tolist(), strict=True))[-2:0:-1]
        ends = [Corner(*above[0])], [Corner(*above[-1])]
        path = Path.smooth([*ends[0], *above[1:-1], *ends[1], *below], closed=True)
        return Shape(path, fill=self.line, role="ink")

    def _lash_shapes(self, sheet: Sheet, open_, out: int) -> list[Shape]:
        """The upper lashes as one swelling stroke of ink with a flick at its outer end, and a
        thin line under the outer half of the eye."""
        weight = self.face.lashes * self.eye_shape.lash
        used = np.flatnonzero(open_.sum(axis=0) > 1)
        columns = used if out > 0 else used[::-1]  # From the nose outwards.
        x = sheet.left + (columns + 0.5) / sheet.detail
        top = sheet.top - open_[:, columns].argmax(axis=0) / sheet.detail
        low = sheet.top - (len(open_) - open_[::-1, columns].argmax(axis=0)) / sheet.detail
        t = np.linspace(0, 1, len(x))
        # The lids as simple curves, without the bumps of the mesh.
        upper, lower = (np.polyfit(t, y, min(4, len(t) - 1)) for y in (top, low))
        across = abs(x[-1] - x[0])
        turned = np.clip(across / 0.42, 0, 1)
        s = np.linspace(0, 1, 9)
        px = np.interp(s, t, x)
        lid = np.polyval(upper, s) - 0.012
        # Thin at the nose, thickest past the middle.
        thick = 0.1 * weight * np.interp(s, [0, 0.15, 0.6, 1], [0.12, 0.5, 1, 0.85])
        flick = out * 0.13 * turned**2 * min(weight, 1.1)
        end, height = px[-1], lid[-1]
        points = [Corner(px[0] - out * 0.03 * turned, lid[0] - 0.01)]
        points += list(zip(px[1:].tolist(), (lid + thick)[1:].tolist(), strict=True))
        points.append(Corner(end + flick, height + 0.035 * weight))
        points.append(Corner(end + 0.45 * flick, height + 0.005))
        if weight > 0.7:
            points.append(Corner(end + 0.75 * flick, height - 0.065 * weight))
        points.append(Corner(end - 0.1 * flick, height - 0.03))
        points += list(zip(px[-2:0:-1].tolist(), lid[-2:0:-1].tolist(), strict=True))
        path = Path.smooth(points, closed=True)
        s = np.linspace(0.42, 0.97, 6)
        under = np.stack([np.interp(s, t, x), np.polyval(lower, s) - 0.004], axis=1)
        width = 0.02 * np.clip(weight, 0.7, 1.2)
        return [
            Shape(path, fill=self.line, role="ink"),
            self._ink(under.tolist(), width, "both"),
        ]

    def _draw_blush(self, skin: Shape):
        amount = np.clip(self.blush, 0, 1) * 0.6
        centers, seen = self._mark("cheeks")
        first = self.solid.marks["cheeks"][0]
        for i in (0, 1):
            if not seen[i] or not amount:
                continue
            (x, y), narrow = centers[i], max(float(self._facing[first + i]), 0.2)
            if self.face.blush_lines:
                ticks = Group()
                for k in range(-2, 3):
                    tx = x + 0.065 * k * narrow
                    tick = self._ink([(tx + 0.015, y + 0.08), (tx - 0.015, y - 0.07)], 0.02,
                                     stroke="#ee5f6e")  # fmt: skip
                    tick.inked = False
                    ticks.attach(tick)
                skin.attach(ticks.set_opacity(amount))
                continue
            spot = Path.smooth(circle_points(x, y, 0.2 * narrow, 0.09), closed=True)
            skin.attach(Shape(spot, fill="#ff7d8c").set_blur(0.05).set_opacity(amount))

    def _draw_nose(self, skin: Shape):
        points, seen = self._mark("nose")
        if self.nose_shape == "none" or not seen.all() or self._turned > 52:
            return
        self._marks["nose"] = points.tolist()
        ink, size = mix_color(self.line, "red", 0.3), min(self.face.nose, 1.3)
        front = 1 if self.view.sin > 0 else -1
        if self.nose_shape == "dots":
            x, y = points[-1]
            narrow = max(self.view.cos, 0.3)
            for side in (-1, 1):
                if side == front and self._turned > 25:
                    continue
                dot = [(x + side * 0.035 * narrow, y - 0.02), (x + side * 0.08 * narrow, y)]
                skin.attach(self._ink(dot, 0.022, stroke=ink))
            return
        line = points[1:]
        if self._turned > 15:  # The tip in outline: down the far side of the bridge, and under it.
            line = np.array([points[0], points[1], points[2], points[3], points[4]])
            line[0] += 0.6 * (points[0] - points[1])
        skin.attach(self._ink(line.tolist(), 0.022 * size, stroke=ink))
        if self.detail:  # The light on the bridge of the nose, on the side of the light.
            x, y = points[0]
            spark = Path.ellipse(0.022, 0.05, (x - 0.03, y + 0.035))
            skin.attach(Shape(spark, fill="#fffaf4", role="light"))

    def _draw_mouth(self, skin: Shape, sheet: Sheet, kinds):
        shape = self.mouth_shape
        inside = np.isin(kinds, (MOUTH, TONGUE, TEETH))
        points, seen = self._mark("mouth")
        self._marks["mouth"] = points[[0, len(points) // 2, -1]].tolist()
        if inside.sum() > 60 and max(self.mouth_open, self.talk) > 0:
            gap = Shape(sheet.trace(inside, 1.5), fill="#8c2f43", stroke=self.line,
                        stroke_width=0.024, clip=True)  # fmt: skip
            left, low, right, top = gap.path.bounds()
            x, wide, tall = (left + right) / 2, right - left, top - low
            tongue = circle_points(x, low, 0.34 * wide, 0.42 * tall)
            gap.attach(Shape(Path.smooth(tongue, closed=True), fill="#f0828a"))
            if wide > 1.3 * tall and tall > 0.1:
                upper = inside & ~_moved(inside, int(0.17 * tall * DETAIL), 0)
                gap.attach(Shape(sheet.trace(upper, 1.5, 8), fill="#fffdfb"))
            skin.attach(gap)
            if self.detail:
                self._draw_lip(skin, x, low - 0.055, wide * 0.4)
            return
        run = points[seen]
        if len(run) > 2:
            skin.attach(self._ink(run.tolist(), 0.032 * shape.weight))
            if self.detail and not shape.lip:
                x, y = run[len(run) // 2]
                self._draw_lip(skin, x, y - 0.085, np.ptp(run[:, 0]) * 0.32)
            if shape.lip:
                low = run[len(run) // 4 : -(len(run) // 4) or None] - (0, 0.09 * shape.lip)
                skin.attach(self._ink(low.tolist(), 0.024))

    def _draw_lip(self, skin: Shape, x: float, y: float, wide: float):
        """The soft shadow under the lower lip."""
        curve = Path.smooth([(x - wide / 2, y + 0.006), (x, y - 0.006), (x + wide / 2, y + 0.006)])
        look = {"stroke": self.skin_shade, "stroke_width": 0.03, "taper": "both"}
        skin.attach(Shape(curve, role="shade", inked=False, **look))

    def _draw_brows(self):
        shape, plain, face = self.brow_shape, BROWS["soft"], self.face
        if not shape.weight:
            return
        ink = mix_color(self.hair_shade, self.line, 0.75)
        for side in (0, 1):
            points, seen = self._mark(f"brow {side}")
            if seen.mean() < 0.4:
                continue
            half = len(points) // 2
            top, low = points[:half], points[half:]
            seen = seen[:half]
            if not side:  # From the nose outwards.
                top, low, seen = top[::-1], low[::-1], seen[::-1]
            middle, thick = (top + low) / 2, np.abs(top - low)[:, 1]
            # Place the brow of the design along the one on the mesh.
            (x0, y0), (x1, y1), (x2, y2) = shape.points
            t = np.interp(np.linspace(x0, x2, 11), [0.22, 0.72], [0, 1])
            at = t * (half - 1)
            index = np.arange(half)
            line = np.stack([np.interp(at, index, middle[:, i]) for i in (0, 1)], axis=1)
            arch = face.brow_arch if shape.arch is None else shape.arch
            p0, _, p2 = plain.points
            lifts = y0 - p0[1], y1 + (arch - 1) * 0.2 * (x2 - x0) ** 2, y2 - p2[1]
            rise = np.polyval(np.polyfit([0, 0.5, 1], lifts, 2), np.linspace(0, 1, 11))
            line[:, 1] += rise + face.brow_level + min(self.brow_height, 0) * 0.08
            line[:, 1] += 0.1 + 0.12 * (self._eye_tall - 1)
            keep = np.interp(at, index, seen.astype(float)) > 0.5
            if keep.sum() < 3:
                continue
            width = 0.05 * face.brows * shape.weight * (0.7 + 0.3 * float(thick.max() > 0.05))
            self.head.attach(self._ink(line[keep].tolist(), width, shape.taper, stroke=ink))


def _is_fringe(mesh) -> np.ndarray:
    """The strands that hang in front of the face."""
    x, _, z = mesh.middles.T
    return (z > 0.45) & (np.abs(x) < 0.8)


def _chance(seed: int) -> float:
    """A number from 0 to 1 that is always the same for a seed."""
    return (np.sin(seed * 12.9898 + 4.1) * 43758.5453) % 1.0


def _forehead(angle, y, size: float) -> tuple:
    """A place on the hair over the forehead, by its angle from the front in degrees."""
    a, bulge = np.radians(angle), np.sqrt(1 - np.clip((y - 0.1) / 1.7, -1, 1) ** 2)
    return 1.0 * size * np.sin(a) * bulge, y, 1.1 * np.cos(a) * bulge


def _pairs(values: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Each pixel, and the one beside it (``axis`` 1) or below it (0)."""
    return (values[:, :-1], values[:, 1:]) if axis else (values[:-1], values[1:])


def _jumps(depth, area, least, parts=None) -> list[np.ndarray]:
    """The edges between pixels of ``area`` where one surface ends in front of another."""
    inside = ~_grown(~area, 2)
    depth, out = np.where(np.isfinite(depth), depth, 0), []
    for axis in (1, 0):
        step = np.diff(depth, axis=axis)
        before, after = np.zeros_like(step), np.zeros_like(step)
        _pairs(before, axis)[1][:] = _pairs(step, axis)[0]
        _pairs(after, axis)[0][:] = _pairs(step, axis)[1]
        # A steep slope is not a step.
        slope = np.minimum(np.abs(before), np.abs(after))
        slope = np.maximum(slope, 0.5 * np.maximum(np.abs(before), np.abs(after)))
        a, b = _pairs(inside, axis)
        enough = _pairs(np.broadcast_to(least, depth.shape), axis)[0]
        edge = a & b & (np.abs(step) > enough + slope)
        if parts is not None:
            edge &= np.not_equal(*_pairs(parts, axis))
        out.append(edge)
    return out


def _solid(mask: np.ndarray, reach: int) -> np.ndarray:
    """An area without its parts that are thinner than about twice ``reach``."""
    kept = ~_grown(~mask, reach)
    return _grown(kept, reach * 4) & mask


def _span(curves: np.ndarray) -> float:
    """About how long joined curves are."""
    return float(np.linalg.norm(curves[:, 3] - curves[:, 0], axis=1).sum())


def _even(mask: np.ndarray, reach: int = 3, fill: int | None = None) -> np.ndarray:
    """An area without the slivers that are narrower than about twice ``reach``, and without
    notches narrower than twice ``fill``, which is the same if it is left out."""
    fill = fill or reach
    full = ~_grown(~_grown(mask, fill), fill)
    return _grown(~_grown(~full, reach), reach)


def _flat(sheet: Sheet, mask: np.ndarray, least: int) -> Path:
    """An area as a simple shape with few points, like one cut out of paper."""
    return outline(sheet.loops(mask, 2.5, least), 0.03)[0]


def _moved(mask: np.ndarray, down: int, aside: int) -> np.ndarray:
    out = np.zeros_like(mask)
    high, wide = mask.shape
    out[down:, aside:] = mask[: high - down, : wide - aside]
    return out


def _grown(mask: np.ndarray, reach: int) -> np.ndarray:
    out = mask.copy()
    for _ in range(reach):
        grown = out.copy()
        grown[1:] |= out[:-1]
        grown[:-1] |= out[1:]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        out = grown
    return out


def _filled(sheet: Sheet, path: Path) -> np.ndarray:
    """The pixels of a sheet that are inside a path."""
    high, wide = sheet.shape
    surface = skia.Surface(wide, high)
    canvas = surface.getCanvas()
    canvas.scale(sheet.detail, -sheet.detail)
    canvas.translate(-sheet.left, -sheet.top)
    canvas.drawPath(path.to_skia(), skia.Paint(Color=skia.ColorWHITE))
    return surface.toarray()[..., 0] > 127
