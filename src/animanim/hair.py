"""Hair, which is worn on the bare head and can be left off or swapped.

A :class:`HairStyle` is plain data. The back and the fringe are separate, so any fringe can go with
any back.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .cel import Group, Shape
from .drawing import circle_points, ragged_hem, to_side, uneven, width_of
from .geometry import Corner, Path
from .head import _LOST
from .solid import Solid, join

C = Corner


@dataclass(frozen=True)
class HairStyle:
    """The data for one hair style. Start from one in :data:`HAIR` and change it with ``but``."""

    #: The surface the hair lies on: half its outline from the front, then its front and back edges
    #: from the side. An empty one is a bald head.
    shell: tuple = ()
    #: A tighter surface for hair that is tied back.
    cap: tuple = ()
    #: Where the hair opens around the face: heights, and the angle from the front at each.
    opening: tuple = ()
    #: The lower edge: how many points, and the heights they reach down to and rise to.
    hem: tuple = ()
    spikes: tuple = ()  # tufts: angle, height and size
    rim: tuple = ()  # tufts along the outline: height, size and rise
    wisps: tuple = ()  # wisps that stand up at the crown, in space
    falls: tuple = ()  # long strands at the back: angle, top and bottom
    strands: tuple = ()  # pen strokes on the crown
    ragged: bool = False  # the ends show as tufts along the outline
    cropped: bool = False  # cut short, so the nape shows below it
    bun: bool = False
    behind_ears: bool = False
    # The fringe
    locks: tuple = ()  # locks around the face, by angle and height
    bangs: tuple = ()  # locks drawn on the front view
    side_lock: tuple = ()
    streaks: tuple = ()  # dark streaks on the side locks
    # The sculpted hair
    mesh: str = ""  # a file in ``meshes``, which sculpted heads wear instead of all the above
    without: tuple = ()  # strands of it to leave out
    #: The pointed locks that its fringe ends in, each as the angles of its root and tip from the
    #: front, the height it reaches down to, and its width in degrees. A fifth value, ``"cut"``,
    #: ends it in a straight cut instead of a point. One that reaches below the eyes hangs beside
    #: them. Empty keeps the mesh's own.
    points: tuple = ()

    def but(self, **changes) -> HairStyle:
        """The same style with some changes."""
        return replace(self, **changes)


class HairParts:
    """Draws the hair of a :class:`~animanim.character.Character`."""

    def _build_hair(self):
        """The surfaces that the hair lies on."""
        hair, deep = self.hair_style, self._cheat("back")

        def solid(side, front, back):
            return Solid(side, front, [(z * deep, y) for z, y in back])

        self.shell = solid(*hair.shell)
        #: The hair that lies on the skull, which is tighter than the locks when it is tied back.
        self.cap = solid(*hair.cap) if hair.cap else self.shell

    def _on_hair(self, points, lift: float = 0) -> list:
        return self.shell.wrap(points, self.view, lift)

    def _blow(self, points, root: float, reach: float = 1.0) -> list:
        """Bend points sideways, more the further they hang below ``root``."""
        out = []
        for p in points:
            drop = max(root - p[1], 0) / 3
            x = p[0] + self.hair_sway * reach * drop**1.5 * 0.7
            y = p[1] + abs(self.hair_sway) * reach * drop**2 * 0.08
            out.append(Corner(x, y) if isinstance(p, Corner) else (x, y))
        return out

    def _pose_hair_shell(self):
        """The hair around the skull. ``back_hair`` is behind the body and ``head`` before it."""
        style, view = self.hair_style, self.view
        opening, hem = style.opening, ragged_hem(*style.hem)
        ends = hem
        if style.ragged and self._turned < 95:  # Its ends show as tufts along the outline.
            low = -0.2 if self._turned < _TUCKED else -0.96
            hem = ragged_hem(23, low - 0.12, low + 0.08)
            ends = hem if self._turned > 60 else ends

        def edge(y):
            angle = np.interp(y, *opening)
            if style.ragged:  # From behind, the hair at the back covers most of the ear.
                behind = np.clip((self._turned - 95) / 35, 0, 1)
                angle = angle - behind * np.interp(y, [-1.1, -0.6, 0.1], [4, 22, 40]).clip(0, 40)
            # Long hair falls behind the arms, which shows when the figure is seen from the side.
            return np.radians(angle + 40 * view.sin**2 * np.clip((-1.0 - y) / 0.6, 0, 1))

        def sheet(far):
            parts = self.cap.sheet(view, edge, ends if far else hem, far)
            return [Path.smooth(self._blow(p, 0.2, 0.7), closed=True) for p in parts]

        ink = {"stroke": self.line, "stroke_width": 0.035}
        inside = self._tone(0.35)
        for path in sheet(far=True):
            shade = Path([c * (0.8, 1) + (0, 0.14) for c in path.curves], path.closed)
            self.back_hair.attach(
                Shape(path, Shape(shade, fill=self._tone(1), role="shade"), fill=inside,
                      clip=True, **ink)
            )  # fmt: skip
        self._under_hair = None
        if view.cos > -0.3 and (
            style.cropped or style.ragged and self._turned >= _TUCKED
        ):  # What shows between the ear and the outer hair.
            parts = self.cap.sheet(
                view,
                lambda y: edge(y) - 0.12 - 0.18 * np.clip((y + 1.0) / 0.5, 0, 1),
                ragged_hem(15, -1.12, -0.86) if style.ragged and self._turned > _TUCKED else hem,
                lift=-0.08,
            )
            under = [Path.smooth(p, closed=True) for p in parts]
            if under:
                fill = self._tone(0.6)
                self._under_hair = Shape(join(under), fill=fill, **ink)
        rim, away = self._rim(edge)
        near, self._spike_lines = [*sheet(far=False), *rim], []
        if style.ragged and 100 < self._turned < 170:
            near.append(self._far_side(min((self._turned - 100) / 15, 1), 0.72))
        for spike in style.spikes:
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
                    (1.65, ragged_hem(25, -0.6, -0.36)),
                    (2.2, [(0.0, -0.96), (3.0, -0.96)]),
                )
                for far in (True, False)
                for p in self.cap.sheet(view, lambda y, a=start: np.full_like(y, a), ends, far)
            ]
            if 10 < self._turned < _TUCKED:
                away.append(self._far_side(min((self._turned - 10) / 15, 1), 0.0))
            shade = np.interp(self._turned, [20, 75], [0.7, 0.2])
            dark = self._tone(shade)
            self.back_hair.attach(Shape(join(away), fill=dark, **ink))
        # The top of the head is all hair, whichever way it leans.
        crown = view.level + 0.3 * abs(view.up)
        near.append(Path.smooth([p for p in self.cap.outline(view) if p[1] > crown], closed=True))
        self._hair_edge = whole = join(near)
        self.back_hair.attach(Shape(whole, fill=self._tone(), **ink))
        self._near_hair = Shape(whole, fill=self._tone(), **ink)
        if view.cos > 0.3:  # Facing the viewer, so the lower hair falls behind the shoulders.
            above = Path.rect(9, 6).curves[0] + (0, 3 - 1.7)
            self._near_hair = Shape(Path([above], [True]), self._near_hair, clip=True)
        if style.bun:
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
        tail = Group(Shape(join(locks), fill=self._tone(), **ink))
        for lock in locks[::2]:
            tail.attach(Shape(lock, stroke=self.line, stroke_width=0.022))
        ball = Path.smooth(circle_points(x, y, 0.32, 0.29), closed=True)
        bun = Shape(ball, fill=self._tone(), clip=True, **ink)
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
        lean = 0.5 * (uneven(angle * 5) - 0.4) * size / reach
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
        if facing > 0.3 and y < 1.2 and uneven(angle * 9) > 0.45:
            lines = [[tip, under, b]] if facing < 0.75 else [[tip, over, a]]
        return path, lines, facing

    def _rim(self, edge) -> tuple[list, list]:
        """Tufts along the outline of the hair, which stay on it however the head turns.

        Returns those in front of the head and those behind it.
        """
        view, near, away = self.view, [], []
        behind = np.clip((self._turned - 95) / 35, 0, 1)
        for k, (y, size, rise) in enumerate(self.hair_style.rim):
            for side in (0, 1):
                out = 1 if side else -1
                size_ = size * (0.75 + 0.5 * uneven(k * 3 + side * 17))
                level = y + 0.12 * (uneven(k * 5 + side * 11) - 0.5)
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

    def _side_lock(self, lock, side: int, hide: bool = True) -> Shape:
        # From the side it hangs further back, so that it does not cover the eye.
        shift = 0.6 * abs(self.view.sin) if hide else 0
        lock, outer = (
            Path.smooth(
                self._blow(self.shell.wrap(lock, self.view, 0.02, shift=by, hide=hide), 0.4),
                closed=True,
            )
            for by in (shift, shift + 0.5)
        )
        shade = Shape(outer, fill=self._tone(1), role="shade")
        return Shape(
            lock, shade, fill=self._tone(), stroke=self.line, stroke_width=0.032, clip=True
        )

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
            back = np.interp(turned, [95, 130, 150], [140, 112, 84])
            if not self.hair_style.rim:  # No tufts cover its edge, so it is drawn up to there.
                back = np.maximum(back, np.interp(y, *self.hair_style.opening) + 4)
            joined |= np.abs(angle) > back
        angle = np.radians(angle)
        angle += 2 * math.pi * round((view.center - angle.mean()) / (2 * math.pi))
        left, right = self.shell.visible(y, view)
        bare = False
        if (
            kind == "fringe"
        ):  # Seen edge-on, the tips would crowd into a dark band, so they even out.
            low = y < 0.7
            level = np.convolve(np.where(low, y, 0.0), np.ones(13) / 13, "same")
            bare = not self.hair_style.rim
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
            half, high = 0.25 * face.eye_width * wide, 0.29 * self._eye_height * tall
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
        for kind, points in self.fringe.locks:
            for side in (-1, 1) if kind == "side" else (1,):
                far = kind == "side" and side == self._far_lock
                placed, root = self._hang(kind, points, side, far)
                if not far and placed:
                    placed = self._clear_eyes(kind, placed, side)
                if len(placed) > 3 and width_of(Path.smooth(placed, closed=True)) > 0.1:
                    out.append((far, kind, placed, root))
        return out

    def _pose_locks(self, far: bool):
        for behind, _, points, root in self._drawn_locks():
            if behind != far:
                continue
            fill = self._tone(0.5) if far else self._tone()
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

    def _outline_locks(self):
        """Draw the edge of the hair again where the locks around the face cover it."""
        locks = [lock.to_skia() for lock in self._marks["hair"]]
        rows = np.linspace(1.1, -1.6, 82)
        for side in (0, 1):
            x, y, _ = self.view.project(
                *self.shell.at(self.shell.visible(rows, self.view)[side], rows, 0.02)
            )
            inward = -0.01 if side else 0.01
            run = []
            for px, py in [*self._blow(list(zip(x.tolist(), y.tolist(), strict=True)), 0.6, 0.8),
                           (99.0, 99.0)]:  # fmt: skip
                if any(lock.contains(px + inward, py) for lock in locks):
                    run.append((px, py))
                    continue
                if len(run) > 2:
                    self.head.attach(self._ink(run, 0.036))
                run = []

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
                self.head.attach(Shape(ring, fill=self._tone()))

    def _pose_strokes(self):
        """Pen strokes that follow the hair up from the gaps between the locks."""
        for behind, kind, points, root in self._drawn_locks():
            for i in range(2, len(points) - 2):
                gap = isinstance(points[i], C) and points[i][1] > max(
                    points[i - 1][1], points[i + 1][1])  # fmt: skip
                if behind or not gap or any(root[i - 1 : i + 2]):
                    continue
                (x, y), (a, _), (b, _) = points[i], points[i - 1], points[i + 1]
                long = 0.18 + 0.3 * uneven(i * 3)
                bend = 0.12 * (x - (a + b) / 2) - (0.03 if kind == "side" else 0.2) * x
                self.head.attach(self._ink([(x + bend, y + long), (x + bend * 0.3, y + long / 2),
                                            (x, y)], 0.03, "start"))  # fmt: skip

    def _pose_front_hair(self, locks):
        on, style, view = self._on_hair, self.hair_style, self.view
        front = self.fringe
        ink = {"stroke": self.line, "stroke_width": 0.032}
        self.head.attach(self._near_hair)
        if front.locks:
            self._fill_forehead()
            self._pose_locks(far=False)
            if not style.rim:  # Tufts cover it otherwise.
                self._outline_locks()
            self._pose_strokes()
            locks = ()
        for side in (-1, 1) if front.side_lock and not front.locks else ():
            lock = to_side(front.side_lock, side)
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
            if self.shell.seen(lock, view, turn=swing) < (0.3 if style.ragged else 0.62):
                continue
            lock = self.shell.wrap(lock, view, 0.03, turn=swing)
            lock = self._clear_eyes("fringe", self._blow(lock, 0.6, 0.8))
            shape = Path.smooth(lock, closed=True)
            if width_of(shape) < (0.06 if style.ragged else 0.34):
                continue
            self._marks["hair"].append(shape)
            self.head.attach(Shape(shape, fill=self._tone()))
            # The lines fade out towards the roots, so the locks grow out of the crown.
            tip = next(i for i, p in enumerate(lock[1:], 1) if isinstance(p, C))
            for k, edge in enumerate((lock[: tip + 1], lock[: tip - 1 : -1])):
                if style.ragged:  # Short hair is drawn as tips, with few lines above them.
                    (x0, y0), (x1, y1) = edge[0], edge[1]
                    up = 0.15 + 0.6 * uneven(tip + 7 * k + 31 * locks.index(source))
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
        for angle, top, low in front.streaks:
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
                self.head.attach(Shape(blade, fill=self._tone(1), role="shade"))
        for strand in style.strands:
            if self.shell.seen(strand, view) > 0.6:
                self.head.attach(self._ink(self._blow(on(strand), 0.6), 0.024))
        for angle, top, low in style.falls:  # Strands down the sides and back.
            a, b = view.center, math.radians(angle)
            if math.cos(a - b) > 0.35:
                y = np.linspace(top, low, 5)
                around = b + 0.05 * np.sin(y * 2)
                if style.bun:  # Pulled back to the ribbon.
                    around = np.linspace(b, math.pi + (b - math.pi) * 0.12, 5)
                elif style.ragged:  # Short strokes that sweep away from the middle.
                    sweep = 0.3 if math.sin(b - a) > 0 else -0.3
                    around = b + sweep * np.linspace(0, 1, 5) ** 1.5
                x, y, _ = view.project(*self.cap.at(around, y))
                fall = list(zip(x.tolist(), y.tolist(), strict=True))
                if view.cos <= 0 or low > -1.1:
                    self.head.attach(self._ink(self._blow(fall, 0.2, 0.7), 0.024))
        for wisp in style.wisps:
            placed = self._in_space(wisp)
            wisp = [C(*p) if i in (0, 2, 4) else p for i, p in enumerate(placed)]
            self.head.attach(Shape(Path.smooth(wisp, closed=True), fill=self._tone(), z=-1, **ink))
        if self.design.ahoge:
            self._pose_ahoge()

    def _pose_ahoge(self, up: float = 0.0):
        """The lock that stands up on top of the head."""
        tuft = [C(-0.02, 1.36), (0.02, 1.66), C(0.36, 1.74), (0.14, 1.6), C(0.1, 1.36)]
        # It curls forwards as well as sideways, so it shows from every angle.
        # It is never seen from its edge, where it would be a stray line.
        wide = self.view.cos + 0.6 * self.view.sin
        wide = math.copysign(max(abs(wide), 0.5), wide)
        placed = [(x * wide, self._in_space([(x, y + up, x * 0.6)])[0][1]) for x, y in tuft]
        tuft = [C(x, y) if isinstance(p, C) else (x, y)
                for p, (x, y) in zip(tuft, placed, strict=True)]  # fmt: skip
        tuft[2] = C(tuft[2][0] + self.hair_sway * 0.12, tuft[2][1])
        tuft = Path.smooth(tuft, closed=True)
        self.head.attach(Shape(tuft, fill=self._tone(), stroke=self.line, stroke_width=0.038, z=-1))


#: Up to this angle, the lower hair of a messy head comes out from behind the ear.
_TUCKED = 84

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
_STREAKS = {
    "tied": [(66, 0.8, -0.3), (-84, 0.7, -0.35), (-34, 0.92, 0.3), (28, 0.98, 0.42)],
    "messy": [(-27, 0.72, 0.2), (18, 0.8, 0.24), (46, 0.66, 0.02), (-52, 0.6, -0.05),
              (74, 0.5, -0.2), (-82, 0.55, -0.16), (100, 0.4, -0.2), (-106, 0.4, -0.2)],
}  # fmt: skip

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
            rise = 0.15 + 0.08 * uneven(i) if (i + 1) % 3 else 0.34 + 0.2 * uneven(i + 3)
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
    "tied": [
        [(0.08, 1.42), (0.34, 1.24), (0.5, 0.96)],
        [(-0.1, 1.42), (-0.42, 1.22), (-0.62, 0.86)],
        [(0.3, 1.38), (0.7, 1.08), (0.86, 0.7)],
    ],
    "loose": [[(-0.02, 1.38), (-0.14, 1.1), (-0.2, 0.8)], [(0.5, 1.2), (0.76, 0.9), (0.9, 0.5)]],
    "messy": [
        [(0.02, 1.36), (0.14, 1.26), (0.3, 1.24)],
        [(-0.04, 1.34), (-0.2, 1.24)],
        [(0.6, 0.98), (0.76, 0.78), (0.84, 0.54)],
        [(-0.42, 1.12), (-0.6, 0.94), (-0.7, 0.72)],
        [(0.3, 1.14), (0.42, 0.98), (0.46, 0.8)],
        [(-0.12, 1.14), (-0.24, 0.98), (-0.3, 0.8)],
    ],
    "long": [[(0.05, 1.4), (0.4, 1.2), (0.62, 0.86)], [(-0.05, 1.4), (-0.5, 1.15), (-0.74, 0.8)]],
    "short": [[(0.05, 1.4), (0.36, 1.2), (0.55, 0.9)], [(-0.05, 1.4), (-0.4, 1.2), (-0.6, 0.86)]],
}


#: The sculpted hair of each style.
_MESHES = {
    "long": "long", "short": "short", "messy": "messy", "loose": "bob", "tied": "ponytail",
    "knot": "ponytail", "cat": "fluffy",
}  # fmt: skip
#: Hair clips in the models, which look like stray locks in the colour of the hair.
_CLIPS = {"long": (47, 48), "loose": (41, 42, 43), "bob": (41, 42, 43), "fluffy": (53, 65)}

_FRINGES = {
    "straight": (
        (-50, -61, -1.5, 15), (52, 63, -1.35, 15), (-44, -53, -0.95, 9), (45, 55, -1.05, 8),
        (-36, -45, 0.0, 14), (39, 47, -0.04, 13), (-27, -34, 0.13, 15, "cut"),
        (29, 36, 0.12, 14, "cut"), (-15, -20, 0.09, 13, "cut"), (18, 23, 0.14, 13, "cut"),
        (-7, -9, -0.03, 11), (9, 13, 0.04, 11), (1, 3, -0.06, 11),
    ),
    "long": (
        (-44, -60, -0.1, 24), (46, 62, -0.16, 24), (-30, -40, 0.12, 27), (33, 45, 0.08, 25),
        (-17, -26, 0.2, 23), (21, 29, 0.17, 25), (-6, -10, 0.02, 24), (9, 9, -0.06, 20),
    ),
    "loose": (
        (-42, -60, -0.02, 25), (48, 62, -0.24, 23), (-26, -46, 0.1, 28), (36, 51, 0.02, 24),
        (-10, -29, 0.16, 28), (24, 38, 0.16, 24), (4, -11, 0.06, 26), (15, 19, 0.04, 22),
    ),
    "tied": (
        (-44, -59, -0.08, 23), (46, 60, -0.1, 23), (-32, -42, 0.16, 24), (34, 44, 0.14, 24),
        (-20, -27, 0.2, 22), (22, 29, 0.2, 22), (-9, -13, 0.08, 21), (11, 15, 0.04, 21),
        (1, 0, -0.04, 19),
    ),
    # Fringes only: many thin locks, uneven locks that cross, locks brushed to one side from a
    # parting, and locks that fall to both sides of one.
    "wispy": (
        (-48, -60, -0.2, 17), (49, 62, -0.16, 17), (-41, -50, 0.0, 15), (42, 53, -0.05, 15),
        (-33, -42, 0.1, 15), (35, 43, 0.12, 15), (-27, -32, -0.02, 14), (28, 34, 0.0, 14),
        (-20, -26, 0.14, 14), (21, 25, 0.08, 14), (-14, -15, 0.03, 13), (15, 18, 0.13, 13),
        (-7, -10, 0.1, 13), (9, 9, 0.0, 13), (1, 1, 0.06, 13),
    ),
    "shaggy": (
        (-46, -62, -0.3, 21), (47, 64, -0.24, 21), (-38, -43, 0.02, 19), (40, 48, -0.06, 19),
        (-31, -45, 0.12, 18), (30, 38, 0.1, 19), (-22, -21, 0.0, 18), (23, 33, 0.18, 17),
        (-14, -27, 0.16, 18), (15, 14, 0.02, 18), (-6, -3, 0.08, 17), (6, 18, 0.12, 17),
        (0, -9, -0.06, 16),
    ),
    "swept": (
        (-44, -64, -0.42, 21), (44, 60, -0.34, 21), (-32, -56, -0.1, 23), (36, 52, -0.02, 20),
        (-20, -46, 0.02, 23), (30, 43, 0.12, 19), (-8, -35, 0.08, 23), (3, -23, 0.06, 22),
        (12, -10, 0.1, 21), (24, 33, 0.24, 17), (19, 5, 0.18, 17),
    ),
    "parted": (
        (-42, -62, -0.5, 20), (44, 63, -0.46, 20), (-30, -57, -0.16, 22), (33, 58, -0.12, 22),
        (-18, -50, 0.02, 24), (21, 51, 0.04, 24), (-10, -42, 0.14, 23), (13, 43, 0.16, 23),
        (-3, -31, 0.27, 21), (6, 32, 0.29, 21),
    ),
}  # fmt: skip


def _styles() -> dict[str, HairStyle]:
    traits = {
        "long": {},
        "short": {"cropped": True},
        "messy": {"ragged": True},
        "loose": {},
        "tied": {"cap": _TIED, "bun": True, "behind_ears": True},
    }
    drawn = {
        name: HairStyle(
            shell=_SHELL.get(name, _SHELL["bob"]),
            opening=_OPENING[name],
            hem=_HEMS[name],
            spikes=tuple(_SPIKES.get(name, ())),
            rim=tuple(_RIM.get(name, ())),
            wisps=tuple(_WISPS.get(name, ())),
            falls=tuple(_FALLS[name]),
            strands=tuple(_STRANDS.get(name, _STRANDS["loose"])),
            locks=tuple(_LOCKS.get(name, ())),
            bangs=tuple(_BANGS.get(name, ())),
            side_lock=tuple(_SIDE_LOCK.get(name, ())),
            streaks=tuple(_STREAKS.get(name, ())),
            mesh=_MESHES[name],
            without=_CLIPS.get(name, ()),
            points=_FRINGES.get(name, ()),
            **changes,
        )
        for name, changes in traits.items()
    }
    # A drawn head wears the nearest style that has been drawn.
    more = {
        "bob": drawn["loose"], "ponytail": drawn["tied"], "buns": drawn["tied"],
        "knot": drawn["tied"], "fluffy": drawn["loose"], "cat": drawn["loose"].but(points=()),
    }  # fmt: skip
    fringes = {
        name: drawn["long"].but(points=_FRINGES[name])
        for name in ("straight", "wispy", "shaggy", "swept", "parted")
    }
    fringes["veil"] = fringes["parted"]
    more = {
        name: style.but(mesh=_MESHES.get(name, name), without=_CLIPS.get(name, ()))
        for name, style in more.items()
    }
    return {"none": HairStyle()} | drawn | more | fringes


#: The built-in hair styles, by name.
HAIR = _styles()
