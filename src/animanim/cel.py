"""Cels: everything that can be drawn.

The name comes from the clear sheets that anime was painted on. A cel plays the role that a
Mobject plays in manim. Cels form a tree, and each one has its own transform relative to its
parent, so turning a head carries the eyes and hair along with it.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path as FilePath

import numpy as np
import skia

from .brush import Brush
from .color import color, mix_color, paint_value, to_skia
from .config import FRAME_HEIGHT
from .geometry import TAPERS, Path
from .style import Style, find_style

ORIGIN = np.array([0.0, 0.0])
UP = np.array([0.0, 1.0])
DOWN = np.array([0.0, -1.0])
LEFT = np.array([-1.0, 0.0])
RIGHT = np.array([1.0, 0.0])
DEGREES = math.pi / 180

BLEND_MODES = {
    "normal": skia.BlendMode.kSrcOver,
    "screen": skia.BlendMode.kScreen,
    "multiply": skia.BlendMode.kMultiply,
    "add": skia.BlendMode.kPlus,
}


@dataclass(frozen=True)
class Light:
    """Light that falls on a cel from one side, such as a low sun behind it.

    ``tint`` colours a bright edge on the side that ``angle`` points to, in degrees: 0 is the right
    of the screen and 90 is above. ``ambient`` washes over the whole cel, so that it belongs to
    the scene.
    """

    tint: str = "#ffe2b0"
    angle: float = 90
    width: float = 0.05
    strength: float = 0.9
    ambient: str | None = None
    amount: float = 0.35
    #: How far a soft glow of the same colour spreads in from the bright edge.
    spill: float = 0.0


@dataclass
class Updater:
    function: Callable
    on: int | None
    frames: int = 0


class Cel:
    """A drawable node with a transform, an opacity and children.

    ``tracked`` names the attributes that ``.animate`` interpolates. A subclass adds its own.
    """

    #: Whether the style's palette for scenery applies to this cel and the cels below it.
    scenery = False

    tracked: tuple[str, ...] = ("pos", "rotation", "scaling", "skew", "opacity", "blur")

    def __init__(
        self,
        *children: Cel,
        z: float = 0,
        parallax: float = 1,
        blend: str = "normal",
        style: Style | str | None = None,
    ):
        if blend not in BLEND_MODES:
            raise ValueError(f"unknown blend mode {blend!r}, use one of {sorted(BLEND_MODES)}")
        self.parent: Cel | None = None
        self.children: list[Cel] = []
        self.pos = np.zeros(2)
        self.rotation = 0.0
        self.scaling = np.ones(2)
        self.skew = 0.0
        self.pivot = np.zeros(2)
        self.opacity = 1.0
        self.blur = 0.0
        self.z = z
        #: How much a top-level cel follows the camera: 1 for the main plane, less for the
        #: distance, more for the foreground, and 0 to stay fixed to the screen.
        self.parallax = parallax
        self.blend = blend
        #: An art style for this cel and the cels below it, instead of the scene's.
        self.style = None if style is None else find_style(style)
        #: Flatten this cel before it meets what is behind it, so that a ``"cast"`` shadow inside
        #: it darkens only this cel.
        self.isolated = False
        #: Light from one side, as a :class:`Light`.
        self.light: Light | None = None
        self.updaters: list[Updater] = []
        self.attach(*children)

    # Tree

    def attach(self, *children: Cel) -> Cel:
        """Add children, which then move with this cel."""
        for child in children:
            if child is self or child in self.ancestors():
                raise ValueError("a cel cannot contain itself")
            if child.parent is not None:
                child.parent.detach(child)
            child.parent = self
            self.children.append(child)
        return self

    def detach(self, *children: Cel) -> Cel:
        for child in children:
            self.children.remove(child)
            child.parent = None
        return self

    def ancestors(self) -> Iterator[Cel]:
        node = self.parent
        while node is not None:
            yield node
            node = node.parent

    @property
    def root(self) -> Cel:
        return next(reversed([self, *self.ancestors()]))

    def family(self) -> Iterator[Cel]:
        """This cel and everything below it."""
        yield self
        for child in self.children:
            yield from child.family()

    def copy(self) -> Cel:
        """A deep copy that is not attached to anything."""
        duplicate = self._copy_in_place()
        duplicate.parent = None
        return duplicate

    def _copy_in_place(self) -> Cel:
        """A copy that still knows its parent, so scene positions work, without being its child."""
        return copy.deepcopy(self, {id(self.parent): self.parent})

    # Transform

    def matrix(self) -> np.ndarray:
        """The 3x3 matrix from this cel's space to its parent's."""
        c, s = math.cos(self.rotation), math.sin(self.rotation)
        linear = np.array([[c, -s], [s, c]]) @ [[1, self.skew], [0, 1]] @ np.diag(self.scaling)
        out = np.eye(3)
        out[:2, :2] = linear
        out[:2, 2] = self.pos + self.pivot - linear @ self.pivot
        return out

    def world_matrix(self) -> np.ndarray:
        out = self.matrix()
        for node in self.ancestors():
            out = node.matrix() @ out
        return out

    def to_world(self, point) -> np.ndarray:
        """Where a point in this cel's space is in the scene."""
        return (self.world_matrix() @ [*point, 1])[:2]

    def _to_parent(self, world_point) -> np.ndarray:
        if self.parent is None:
            return np.array(world_point, dtype=float)
        return (np.linalg.inv(self.parent.world_matrix()) @ [*world_point, 1])[:2]

    def shift(self, offset) -> Cel:
        """Move by ``offset`` in the parent's space."""
        self.pos = self.pos + np.asarray(offset, dtype=float)
        return self

    def place(self, x: float, y: float) -> Cel:
        """Put this cel's own origin at a point in its parent's space."""
        self.pos = np.array([x, y], dtype=float)
        return self

    def move_to(self, target) -> Cel:
        """Centre this cel on a scene point or on another cel."""
        point = target.center if isinstance(target, Cel) else target
        return self.shift(self._to_parent(point) - self._to_parent(self.center))

    def next_to(self, other: Cel, direction=RIGHT, gap: float = 0.25) -> Cel:
        """Put this cel beside ``other`` in the scene."""
        direction = np.asarray(direction, dtype=float)
        gap_vector = np.sign(direction) * gap
        reach = (_half_size(other) + _half_size(self)) * np.sign(direction)
        return self.move_to(other.center + reach + gap_vector)

    def rotate(self, angle: float) -> Cel:
        """Turn anticlockwise around ``pivot``, in radians."""
        self.rotation += angle
        return self

    def scale(self, factor) -> Cel:
        """Scale around ``pivot`` by one number, or by an ``(x, y)`` pair to squash and stretch."""
        self.scaling = self.scaling * np.asarray(factor, dtype=float)
        return self

    def set_opacity(self, opacity: float) -> Cel:
        self.opacity = float(opacity)
        return self

    def set_blur(self, blur: float) -> Cel:
        """Blur by a radius in scene units."""
        self.blur = float(blur)
        return self

    def set_pivot(self, x: float, y: float) -> Cel:
        """Choose the local point to turn and scale around, without moving the cel."""
        before = self.matrix()[:2, 2]
        self.pivot = np.array([x, y], dtype=float)
        self.pos = self.pos + before - self.matrix()[:2, 2]
        return self

    # Bounds

    def local_bounds(self) -> list[tuple[float, float, float, float]]:
        """The boxes of what this cel itself draws, not counting its children."""
        return []

    def bounds(self) -> tuple[float, float, float, float]:
        """``(left, bottom, right, top)`` in the scene. An empty cel is a point."""
        corners = []
        self._collect_corners(self.world_matrix(), corners)
        if not corners:
            return (*self.to_world(self.pivot),) * 2
        points = np.vstack(corners)
        return (*points.min(axis=0), *points.max(axis=0))

    def _collect_corners(self, matrix, corners) -> None:
        self.prepare(self._own_style())
        for left, bottom, right, top in self.local_bounds():
            box = np.array([(left, bottom, 1), (right, bottom, 1), (right, top, 1), (left, top, 1)])
            corners.append((box @ matrix.T)[:, :2])
        for child in self._bounded_children():
            child._collect_corners(matrix @ child.matrix(), corners)

    def _bounded_children(self) -> list[Cel]:
        return self.children

    def _own_style(self) -> Style:
        """The style set on this cel or the nearest one above it. The scene's is not known here."""
        styles = (node.style for node in [self, *self.ancestors()] if node.style is not None)
        return next(styles, Style())

    @property
    def center(self) -> np.ndarray:
        left, bottom, right, top = self.bounds()
        return np.array([(left + right) / 2, (bottom + top) / 2])

    # Updaters

    def add_updater(self, function: Callable[[Cel, float], object], on: int | None = 1) -> Cel:
        """Call ``function(cel, dt)`` every ``on`` frames while the scene plays or waits.

        With ``on=None``, it runs as often as the style changes its drawings.

        An updater should change only this cel and the cels below it. The scene treats cels
        without updaters or animations as still, and draws them once.
        """
        if on is not None and on < 1:
            raise ValueError("on must be at least 1")
        self.updaters.append(Updater(function, on))
        return self

    def clear_updaters(self) -> Cel:
        self.updaters.clear()
        return self

    def update(self, dt: float, on: int = 2) -> bool:
        """Advance the updaters in this tree by one frame. True when one of them ran.

        ``on`` is how long the scene holds its drawings.
        """
        ran = False
        for updater in list(self.updaters):
            hold = updater.on or on
            if updater.frames % hold == 0:
                updater.function(self, dt * hold)
                ran = True
            updater.frames += 1
        for child in list(self.children):
            ran = child.update(dt, on) or ran
        return ran

    # Animation

    @property
    def animate(self):
        """Turn method calls into an animation: ``cel.animate.shift(UP).scale(2)``."""
        from .animation import AnimateBuilder

        return AnimateBuilder(self)

    # Drawing

    def follow(self, camera) -> None:
        """Take in where the camera is. A scene calls this on its cels before it draws them."""

    def prepare(self, style: Style) -> None:
        """Rebuild anything derived from other attributes. Called before measuring or drawing."""

    def render(self, canvas: skia.Canvas, brush: Brush) -> None:
        """Draw this cel and its children in the parent's space."""
        if self.opacity <= 0:
            return
        brush = brush.using(self.style)
        if self.scenery:
            brush = brush.for_scenery()
        self.prepare(brush.style)
        canvas.save()
        canvas.concat(skia_matrix(self.matrix()))
        blend, light = brush.blend(self.blend), self.light
        if light and light.ambient is None and not brush.shows("light"):
            light = None
        if light or self.isolated or self.opacity < 1 or self.blur > 0 or blend != "normal":
            paint = skia.Paint(Alphaf=min(self.opacity, 1), BlendMode=BLEND_MODES[blend])
            if self.blur > 0:
                paint.setImageFilter(skia.ImageFilters.Blur(self.blur, self.blur))
            canvas.saveLayer(None, paint)
            self.draw(canvas, brush)
            if light:
                self._draw_light(canvas, brush, light)
            canvas.restore()
        else:
            self.draw(canvas, brush)
        canvas.restore()

    def _draw_light(self, canvas: skia.Canvas, brush: Brush, light: Light) -> None:
        """Tint what has been drawn of this cel, and brighten the edges that face the light."""
        palette = brush.style.palette
        if light.ambient is not None:
            wash = mix_color("white", light.ambient, light.amount)
            canvas.drawColor(to_skia(palette.paint(wash)), skia.BlendMode.kModulate)
        if not brush.shows("light"):  # A style without highlights has no bright edges either.
            return
        # The edge is the shape of the cel, less the same shape moved away from the light.
        a = math.radians(light.angle)
        for wide, strength, soft in ((light.spill, light.strength * 0.26, light.spill * 0.45),
                                     (light.width, light.strength, 0)):  # fmt: skip
            if wide <= 0 or strength <= 0:
                continue
            over = skia.Paint(BlendMode=skia.BlendMode.kSrcATop, Alphaf=min(strength, 1))
            canvas.saveLayer(None, over)
            canvas.drawColor(to_skia(palette.paint(color(light.tint))))
            cut = skia.Paint(BlendMode=skia.BlendMode.kDstOut)
            if soft:
                cut.setImageFilter(skia.ImageFilters.Blur(soft, soft))
            canvas.saveLayer(None, cut)
            canvas.translate(-wide * math.cos(a), -wide * math.sin(a))
            self.draw(canvas, brush)
            canvas.restore()
            canvas.restore()

    def draw(self, canvas: skia.Canvas, brush: Brush) -> None:
        """Draw in local space. A subclass draws itself, then calls ``draw_children``."""
        self.draw_children(canvas, brush)

    def draw_children(self, canvas: skia.Canvas, brush: Brush) -> None:
        for child in sorted(self.children, key=lambda c: c.z):
            child.render(canvas, brush)


class Group(Cel):
    """Several cels that move as one."""


class Shape(Cel):
    """An outline with a fill and an ink line.

    ``taper`` thins the line like a pen stroke at ``"start"``, ``"end"`` or ``"both"``, or only at
    its very ``"tips"``. With ``clip=True`` the children only show inside the outline, which is
    how cel shading works: paint the shadow as a child and it can never spill over the edge.

    ``role`` tells the art style what the shape is for: a plain ``"color"``, a ``"shade"``, a
    ``"light"``, ``"ink"`` for a filled area that belongs to the line work, such as eyelashes, or
    ``"cast"`` for a shadow that darkens everything drawn before it in an ``isolated`` cel.
    ``inked`` does the same for the line. ``True`` is an outline, ``"scenery"`` is an outline that
    shows only in styles that ink their backgrounds, and ``False`` is part of the design, such as a
    stripe on a collar.
    """

    tracked = (*Cel.tracked, "path", "fill", "stroke", "stroke_width", "drawn")

    def __init__(
        self,
        path: Path,
        *children: Cel,
        fill=None,
        stroke=None,
        stroke_width: float = 0.04,
        taper: str | None = None,
        clip: bool = False,
        role: str = "color",
        inked: bool | str = True,
        **kwargs,
    ):
        if role not in ("color", "shade", "light", "ink", "cast"):
            raise ValueError(f"unknown role {role!r}, use color, shade, light, ink or cast")
        if inked not in (True, False, "scenery"):
            raise ValueError(f"unknown value {inked!r} for inked, use True, False or 'scenery'")
        if taper not in (None, *TAPERS):
            raise ValueError(f"unknown taper {taper!r}, use one of {', '.join(TAPERS)}")
        super().__init__(*children, **kwargs)
        self.path = path
        self.fill = paint_value(fill)
        self.stroke = paint_value(stroke)
        self.stroke_width = stroke_width
        self.taper = taper
        self.clip = clip
        self.role = role
        self.inked = inked
        #: How much of the line is drawn, from 0 to 1.
        self.drawn = 1.0

    def set_fill(self, fill) -> Shape:
        self.fill = paint_value(fill)
        return self

    def set_stroke(self, stroke, width: float | None = None) -> Shape:
        self.stroke = paint_value(stroke)
        if width is not None:
            self.stroke_width = width
        return self

    def local_bounds(self):
        box = self.path.bounds()
        return [] if box is None else [box]

    def _bounded_children(self):
        return [] if self.clip else self.children

    def draw(self, canvas, brush):
        if not brush.shows(self.role):
            return
        outline = brush.bend(self.path).to_skia()
        if self.fill is not None:
            brush.draw_fill(canvas, outline, self.fill, self.role)
        if self.clip and self.children:
            canvas.save()
            canvas.clipPath(outline, True)
            self.draw_children(canvas, brush)
            canvas.restore()
        if self.stroke is not None and self.stroke_width > 0 and self.drawn > 0:
            brush.draw_line(canvas, self)
        if not self.clip:
            self.draw_children(canvas, brush)


class Circle(Shape):
    def __init__(self, radius: float = 1, *children: Cel, **kwargs):
        super().__init__(Path.ellipse(2 * radius, 2 * radius), *children, **kwargs)


class Ellipse(Shape):
    def __init__(self, width: float = 2, height: float = 1, *children: Cel, **kwargs):
        super().__init__(Path.ellipse(width, height), *children, **kwargs)


class Rect(Shape):
    def __init__(
        self, width: float = 2, height: float = 1, *children: Cel, radius: float = 0, **kwargs
    ):
        super().__init__(Path.rect(width, height, radius), *children, **kwargs)


class Polygon(Shape):
    def __init__(self, points, *children: Cel, **kwargs):
        super().__init__(Path.polyline(points, closed=True), *children, **kwargs)


class Curve(Shape):
    """A line through ``points``, smooth except at each :class:`~animanim.geometry.Corner`."""

    def __init__(self, points, *children: Cel, closed: bool = False, **kwargs):
        super().__init__(Path.smooth(points, closed), *children, **kwargs)


class Image(Cel):
    """A picture, such as a painted background, centred on this cel's origin.

    It comes from a file, or from an array of RGBA pixels.
    """

    def __init__(self, file: str | FilePath | np.ndarray, height: float = FRAME_HEIGHT, **kwargs):
        super().__init__(**kwargs)
        if isinstance(file, np.ndarray):
            pixels = np.ascontiguousarray(file, dtype=np.uint8)
            self.image = skia.Image.fromarray(pixels, colorType=skia.kRGBA_8888_ColorType)
        elif not FilePath(file).is_file():
            raise FileNotFoundError(f"no such image: {file}")
        else:
            self.image = skia.Image.open(str(file))
        self._graded: dict = {}
        self.height = height

    def __deepcopy__(self, memo):
        # A Skia image cannot be copied and never changes, so copies share it.
        memo[id(self.image)] = self.image
        memo[id(self._graded)] = self._graded
        duplicate = self.__class__.__new__(self.__class__)
        memo[id(self)] = duplicate
        duplicate.__dict__.update(copy.deepcopy(self.__dict__, memo))
        return duplicate

    def graded(self, palette) -> skia.Image:
        """The picture in a style's colours."""
        if palette not in self._graded:
            pixels = self.image.toarray(colorType=skia.kRGBA_8888_ColorType) / 255.0
            pixels = (palette.apply(pixels) * 255).round().astype(np.uint8)
            graded = skia.Image.fromarray(pixels, colorType=skia.kRGBA_8888_ColorType)
            self._graded[palette] = graded
        return self._graded[palette]

    def local_bounds(self):
        w, h = self.height * self.image.width() / self.image.height() / 2, self.height / 2
        return [(-w, -h, w, h)]

    def draw(self, canvas, brush):
        left, bottom, right, top = self.local_bounds()[0]
        canvas.save()
        canvas.scale(1, -1)  # Image rows run downwards.
        target = skia.Rect.MakeLTRB(left, bottom, right, top)
        brush.draw_image(canvas, self.graded, target)
        canvas.restore()
        self.draw_children(canvas, brush)


def _half_size(cel: Cel) -> np.ndarray:
    left, bottom, right, top = cel.bounds()
    return np.array([(right - left) / 2, (top - bottom) / 2])


def skia_matrix(m: np.ndarray) -> skia.Matrix:
    return skia.Matrix.MakeAll(*(float(v) for v in m.flatten()))
