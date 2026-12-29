"""Backgrounds built in three dimensions and drawn in perspective.

A :class:`Space` holds boxes that stand in front of the camera, measured in metres. Eye level is at
height 0, and distances run away from the viewer. When the camera of the scene slides or zooms, the
eye moves through the space, so near things pass in front of far ones and their sides turn into
view. Verticals stay upright, as in a background that is painted for a film.
"""

from __future__ import annotations

import numpy as np
import skia

from .cel import Cel, Group, Shape, skia_matrix
from .config import FRAME_HEIGHT
from .geometry import Path

#: How far away the main plane is, where characters stand.
FOCUS = 12.0
#: The width of the view: a thing as far away as this many metres is drawn at one unit a metre.
LENS = 14.0
#: Nothing nearer to the eye than this is drawn.
_NEAREST = 0.6


class _Takes(dict):
    """Recordings of a face, by brush. A copy of the face starts without any."""

    def __deepcopy__(self, memo):
        return _Takes()


class Face(Group):
    """One flat side of a box. Its children are drawn in metres, with the origin at the lower left
    corner as seen from outside."""

    def __init__(self, name: str, origin, along, up, size, *children: Cel):
        super().__init__(*children)
        self.name, self.size = name, size
        self.frame = np.array([along, up, origin], dtype=float).T
        self.normal = -np.cross(along, up)  # Outwards, as distances run away from us.
        self.warp = np.eye(3)
        self.seen = True
        self._part = None  # What is in front of the eye, if the face runs past it.
        self._takes = _Takes()

    def matrix(self):
        return self.warp

    def render(self, canvas, brush):
        # A face never changes, only the way it is seen, so its drawing is recorded once. Patterns
        # keep their size on the screen, and lines that boil are redrawn, so those are not.
        style = brush.style
        if style.shading.kind in ("hatch", "dots") or style.line.boil:
            super().render(canvas, brush)
            return
        if brush.key not in self._takes:
            recorder = skia.PictureRecorder()
            w, h = self.size
            self.draw_children(recorder.beginRecording(skia.Rect.MakeLTRB(-9, -9, w + 9, h + 9)),
                               brush)  # fmt: skip
            self._takes[brush.key] = recorder.finishRecordingAsPicture()
        canvas.save()
        canvas.concat(skia_matrix(self.warp))
        if self._part is not None:
            canvas.clipRect(self._part, True)
        canvas.drawPicture(self._takes[brush.key])
        canvas.restore()

    def aim(self, lens: np.ndarray, eye: np.ndarray) -> None:
        """Work out where the face is on the screen, and whether it can be seen."""
        frame = self.frame.copy()
        frame[:, 2] -= eye
        ends, self._part = [0.0, 0.0, *self.size], None
        for i, run in enumerate(frame[2, :2]):  # Cut off what is beside or behind the eye.
            if run and min(frame[2, 2], frame[2, 2] + run * self.size[i]) <= _NEAREST:
                cut = np.clip((_NEAREST + 0.01 - frame[2, 2]) / run, 0, self.size[i])
                ends[i if run > 0 else i + 2] = float(cut)
                self._part = skia.Rect.MakeLTRB(*ends)
        left, low, right, high = ends
        corners = [(left, low, 1), (right, low, 1), (right, high, 1), (left, high, 1)]
        corners = frame @ np.array(corners).T
        facing = corners[:, 0] @ self.normal < 0
        self.seen = bool(facing and corners[2].min() > _NEAREST)
        self.warp = lens @ frame
        if self.seen:  # Leave out what is beside the widest frame. Aerials reach a little further.
            x, y, z = lens @ corners
            x, y, room = x / z, y / z, LENS / z.min()
            self.seen = bool(x.min() < 11 + room and x.max() > -11 - room
                             and y.max() > -FRAME_HEIGHT and y.min() < FRAME_HEIGHT)  # fmt: skip


class Box(Group):
    """A box in a space, standing on ``low`` with its near side at ``near``.

    ``dress(name, width, height)`` returns the cels that cover each side: ``"front"``, ``"left"``,
    ``"right"``, ``"top"`` and ``"bottom"``. ``upon`` holds smaller boxes that stand on top.
    """

    def __init__(self, x: float, low: float, near: float, width: float, height: float,
                 depth: float, dress, upon=()):  # fmt: skip
        super().__init__()
        self.near, self.x, self.upon = near, x + width / 2, list(upon)
        far, high, right = near + depth, low + height, x + width
        self.low, self.high = low, high
        sides = (
            ("left", (x, low, far), (0, 0, -1), (0, 1, 0), (depth, height)),
            ("right", (right, low, near), (0, 0, 1), (0, 1, 0), (depth, height)),
            ("top", (x, high, near), (1, 0, 0), (0, 0, 1), (width, depth)),
            ("bottom", (x, low, far), (1, 0, 0), (0, 0, -1), (width, depth)),
            ("front", (x, low, near), (1, 0, 0), (0, 1, 0), (width, height)),
        )
        for name, origin, along, up, size in sides:
            self.attach(Face(name, origin, along, up, size, *dress(name, *size)))
        self._above = False

    def boxes(self):
        yield self
        for box in self.upon:
            yield from box.boxes()

    def aim(self, lens, eye) -> None:
        self._above = eye[1] > self.high
        for face in self.children:
            face.aim(lens, eye)
        for box in self.upon:
            box.aim(lens, eye)

    def draw(self, canvas, brush):
        brush = brush.at(FOCUS / self.near)
        if not self._above:  # What stands on a roof above us is behind its edge.
            self._draw_upon(canvas, brush)
        for face in self.children:
            if face.seen:
                face.render(canvas, brush)
        if self._above:
            self._draw_upon(canvas, brush)

    def _draw_upon(self, canvas, brush):
        for box in sorted(self.upon, key=lambda b: -b.near):
            box.render(canvas, brush)


class Space(Cel):
    """Boxes in perspective, far ones first. ``horizon`` is the height of eye level on the screen
    while the camera is at rest, and ``middle`` is where across the screen the distance runs to.

    Add it to the scene itself, not to a group, because it follows the camera on its own.
    """

    scenery = True

    def __init__(self, *boxes: Box, horizon: float = -1.0, backdrop: Cel | None = None,
                 middle: float = 0.0, **kwargs):  # fmt: skip
        super().__init__(**{"z": -85, **kwargs, "parallax": 0})
        self.horizon, self.middle = horizon, middle
        if backdrop is not None:
            self.attach(backdrop)
        self.backdrop = backdrop
        self.boxes: list[Box] = []
        self.build(*boxes)
        self.look(np.zeros(2), 1.0)

    def build(self, *boxes: Box) -> Space:
        """Add boxes."""
        self.boxes += boxes
        self.attach(*boxes)
        return self

    def screen(self, x: float, y: float, distance: float) -> tuple[float, float]:
        """Where a point is on the screen while the camera is at rest."""
        return self.middle + LENS * x / distance, self.horizon + LENS * y / distance

    def follow(self, camera) -> None:
        self.look(camera.pos + camera.shake, camera.zoom, camera.rotation)

    def look(self, at, zoom: float, roll: float = 0.0) -> None:
        """Move the eye to where the camera of the scene is.

        A zoom is a step forward, towards the middle of the frame, that enlarges the main plane by
        as much as the zoom does.
        """
        unit, step = FOCUS / LENS, FOCUS * (1 - 1 / zoom)
        eye = np.array(
            [
                at[0] * unit - step * self.middle / LENS,
                at[1] * unit - step * self.horizon / LENS,
                step,
            ]
        )
        lens = np.array([[LENS, 0, self.middle], [0, LENS, self.horizon], [0, 0, 1.0]])
        c, s = np.cos(roll), np.sin(roll)
        lens = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ lens
        for box in self.boxes:
            box.aim(lens, eye)
        self._eye = eye

    def local_bounds(self):
        return [(-7.2, -FRAME_HEIGHT / 2, 7.2, FRAME_HEIGHT / 2)]

    def _bounded_children(self):
        return []

    def draw_children(self, canvas, brush):
        if self.backdrop is not None:
            self.backdrop.render(canvas, brush)
        # Of boxes that are equally far, those to the side are behind the ones in the middle.
        for box in sorted(self.boxes, key=lambda b: (-b.near, -abs(b.x - self._eye[0]))):
            box.render(canvas, brush)


def plate(left: float, low: float, width: float, height: float, **look) -> Shape:
    """A rectangle on a face, by its lower left corner."""
    return plates([(left, low, width, height)], **look)


def plates(boxes, **look) -> Shape:
    """Many rectangles on a face as one shape, each as left, low, width and height."""
    left, low, wide, tall = np.array(boxes, dtype=float).reshape(-1, 4).T
    corners = np.stack([left, low, left + wide, low, left + wide, low + tall, left, low + tall], 1)
    corners = corners.reshape(-1, 4, 1, 2)
    t = np.linspace(0, 1, 4)[:, None]
    curves = corners * (1 - t) + np.roll(corners, -1, axis=1) * t
    return Shape(Path(curves, [True] * len(curves)), **look)
