"""Art styles as data.

A :class:`Style` says how a scene is drawn, and says nothing about what is in it. The same scene
can be rendered as a modern broadcast, a black and white manga or a watercolour by changing one
value. Every part is plain data, so a style can be saved to a file, shared and edited.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from pathlib import Path

import numpy as np

from .color import Gradient, color

SHADES = ("cel", "soft", "hatch", "dots", "none")


@dataclass(frozen=True)
class Line:
    """The ink. ``width`` multiplies the width each shape asks for."""

    width: float = 1.0
    #: One colour for all ink, or ``None`` to keep the colour of each line.
    color: str | None = None
    #: From 0 to 1, how far a line takes on a darker version of the colour that it encloses.
    match_fill: float = 0.0
    opacity: float = 1.0
    #: Draw lines around filled shapes. Lines that stand alone, such as a mouth, always show.
    outlines: bool = True
    #: Also draw lines around scenery, which is painted without them in most styles.
    scenery: bool = False
    #: From 0 to 1, how much the width varies along a line, as with a flexible nib.
    pressure: float = 0.0
    #: How far lines stray from the true shape, in scene units.
    wobble: float = 0.0
    #: Redraw the wobble every this many frames, so the lines "boil". 0 keeps it still.
    boil: int = 0
    #: From 0 to 1, how often outlines break, as when a pen lifts off the paper.
    gaps: float = 0.0
    #: How many times each line is gone over. More than one looks like a pencil sketch.
    strokes: int = 1
    #: From 0 to 1, how much of the shading is drawn with pen strokes, on an ``"inked"`` head.
    hatching: float = 0.0


@dataclass(frozen=True)
class Shading:
    """How shadows and highlights are filled."""

    #: ``"cel"`` for hard edges, ``"soft"`` for blurred ones, ``"hatch"`` for pen strokes,
    #: ``"dots"`` for screentone, or ``"none"``.
    kind: str = "cel"
    strength: float = 1.0
    #: The blur of ``"soft"``, in scene units.
    softness: float = 0.08
    #: The distance between hatching lines or dots, in scene units.
    pitch: float = 0.07
    highlights: bool = True
    #: Draw the bright edges of a :class:`~animanim.cel.Light`. ``None`` does so with highlights.
    rim: bool | None = None
    #: Draw the shine on hair as many thin strokes instead of one bold band.
    fine_shine: bool = False
    #: How far the hair gets lighter at the crown and darker towards its ends, from 0 to 1.
    hair_depth: float = 0.5
    #: What a cast shadow, such as ``Character.cast``, multiplies the colours under it by.
    cast: str = "#c4a3ad"
    #: What the shadows on skin multiply its colour by. By default they are a warm pink.
    skin: str | None = None

    def __post_init__(self):
        if self.kind not in SHADES:
            raise ValueError(f"unknown shading {self.kind!r}, use one of {', '.join(SHADES)}")


@dataclass(frozen=True)
class Palette:
    """What happens to every colour before it is painted. Steps run in the order listed."""

    saturation: float = 1.0
    contrast: float = 1.0
    brightness: float = 0.0
    #: Replace colours by their lightness along this ramp, from the darkest to the lightest.
    ramp: tuple[str, ...] = ()
    tint: str | None = None
    tint_amount: float = 0.0
    #: Snap each colour to the nearest of these.
    limit: tuple[str, ...] = ()

    def __post_init__(self):
        # Lists arrive from JSON. Tuples keep the style hashable.
        object.__setattr__(self, "ramp", tuple(self.ramp))
        object.__setattr__(self, "limit", tuple(self.limit))
        if len(self.ramp) == 1:
            raise ValueError("a ramp needs at least 2 colours")

    def apply(self, rgba: np.ndarray) -> np.ndarray:
        """Grade an array of colours whose last axis is RGBA. Alpha is left alone."""
        if self == _UNCHANGED:
            return rgba
        rgb = np.clip(rgba[..., :3], 0, 1)
        grey = (rgb @ _LUMA)[..., None]
        rgb = grey + (rgb - grey) * self.saturation
        rgb = np.clip((rgb - 0.5) * self.contrast + 0.5 + self.brightness, 0, 1)
        if self.ramp:
            stops = np.array([color(c)[:3] for c in self.ramp])
            at = np.linspace(0, 1, len(stops))
            level = rgb @ _LUMA
            rgb = np.stack([np.interp(level, at, stops[:, i]) for i in range(3)], axis=-1)
        if self.tint is not None:
            rgb = rgb + (color(self.tint)[:3] - rgb) * self.tint_amount
        if self.limit:
            choices = np.array([color(c)[:3] for c in self.limit])
            lab = _oklab(rgb)[..., None, :] - _oklab(choices)
            rgb = choices[(lab**2).sum(axis=-1).argmin(axis=-1)]
        return np.concatenate([rgb, rgba[..., 3:]], axis=-1)

    def paint(self, value):
        """Grade a fill or stroke: ``None``, a colour or a gradient."""
        if value is None or self == _UNCHANGED:
            return value
        if isinstance(value, Gradient) and self.limit:
            return self._banded(value)
        if isinstance(value, Gradient):
            return Gradient(
                self.apply(value.colors),
                value.start,
                value.end,
                stops=value.stops,
                radial=value.radial,
            )
        return self.apply(value)

    def _banded(self, value: Gradient) -> Gradient:
        """A gradient in a limited palette becomes flat bands."""
        edges = np.linspace(0, 1, 49)
        middles = (edges[:-1] + edges[1:]) / 2
        sampled = np.stack(
            [np.interp(middles, value.stops, value.colors[:, i]) for i in range(4)], axis=1
        )
        bands = np.repeat(self.apply(sampled), 2, axis=0)
        stops = np.stack([edges[:-1], edges[1:]], axis=1).ravel()
        return Gradient(bands, value.start, value.end, stops=stops, radial=value.radial)


@dataclass(frozen=True)
class Finish:
    """The surface of the finished frame. Every amount runs from 0 to 1."""

    #: The colour and roughness of the paper, which show through everything.
    paper: str | None = None
    texture: float = 0.0
    #: Uneven pigment, as in a watercolour wash.
    wash: float = 0.0
    grain: float = 0.0
    #: Light bleeding out of bright areas, as it does on film.
    bloom: float = 0.0
    vignette: float = 0.0
    #: Turn greys into black dots this far apart, in scene units. 0 turns it off.
    halftone: float = 0.0


@dataclass(frozen=True)
class Face:
    """The proportions of a character. Each number multiplies the standard one."""

    head: float = 1.0
    #: How wide the skull is, under the hair.
    width: float = 1.0
    chin: float = 1.0
    jaw: float = 1.0
    #: How full the cheeks are beside the mouth. 0 runs straight from the ear to the chin.
    cheeks: float = 0.0
    #: How far the line of the jaw stops short of the ear when the head turns, from 0 to 1.
    open_jaw: float = 0.0
    #: The body: 0 is slim, for a large head, and 1 has natural proportions.
    build: float = 0.0
    #: The thickness of the neck, and how far it raises the head, in head units.
    neck: float = 1.0
    neck_length: float = 0.0
    #: Draw short pen strokes for the tendons of the neck.
    neck_lines: bool = False
    eye_width: float = 1.0
    eye_height: float = 1.0
    eye_spacing: float = 1.0
    #: Moves the eyes up or down, in head units.
    eye_level: float = 0.0
    iris: float = 1.0
    #: How tall the irises are for their width. Tall ones reach under the upper lid.
    iris_tall: float = 1.0
    #: Moves the irises away from the nose, as a part of the width of an eye. Eyes that look cross
    #: need more, and eyes that look past the viewer less.
    iris_out: float = 0.0
    #: The size of the white glints in the eyes. 0 removes them.
    glint: float = 1.0
    #: Draw the iris as a flat disc with a dark ring instead of a glowing one.
    flat_iris: bool = False
    lashes: float = 1.0
    #: Draw short lashes under the eyes.
    lower_lashes: bool = False
    brows: float = 1.0
    #: Moves the brows up or down, in head units.
    brow_level: float = 0.0
    #: How far the brows arch. 0 draws them straight, which looks calm.
    brow_arch: float = 1.0
    nose: float = 1.0
    #: Moves the nose up or down, in head units.
    nose_level: float = 0.0
    #: How far the tip of the nose stands out, which shows from the side.
    nose_tip: float = 1.0
    #: Draw the nose as two nostrils instead of one stroke.
    nostrils: bool = False
    #: Draw blushes as pen strokes instead of a soft glow.
    blush_lines: bool = False
    mouth: float = 1.0
    #: How far a smile or a frown bends the mouth.
    mouth_curve: float = 1.0
    #: The depth of the shadow that the fringe casts on the forehead.
    fringe_shadow: float = 1.0


@dataclass(frozen=True)
class Style:
    """A complete art style. Start from a preset in :mod:`animanim.styles` and change it::

    faded = styles.RETRO.but(line={"width": 0.5}, on=3)
    """

    line: Line = field(default_factory=Line)
    shading: Shading = field(default_factory=Shading)
    palette: Palette = field(default_factory=Palette)
    #: A different palette for scenery, to set characters apart from it. ``None`` shares one.
    scenery: Palette | None = None
    finish: Finish = field(default_factory=Finish)
    face: Face = field(default_factory=Face)
    #: How many frames each drawing is held for. A scene or an animation can override it.
    on: int = 2
    #: How strongly the fine drawing shows: the strands in hair, folds in cloth and the texture of
    #: scenery. 0 leaves it out, for a plain graphic look.
    detail: float = 1.0

    def __post_init__(self):
        if isinstance(self.scenery, dict):
            object.__setattr__(self, "scenery", _changed(Palette(), self.scenery))
        if self.on < 1 or self.line.boil < 0 or self.line.strokes < 1:
            raise ValueError("on and line.strokes must be at least 1, and line.boil at least 0")

    def but(self, **changes) -> Style:
        """A copy with changes. Give a part as a dict to change only some of its values."""
        return _changed(self, changes)

    def to_dict(self) -> dict:
        """The style as plain data."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Style:
        """Read a style. Anything left out comes from the preset named by ``"base"``."""
        data = dict(data)
        base = data.pop("base", None)
        return (find_style(base) if base else cls()).but(**data)

    def save(self, file: str | Path) -> Path:
        """Write the style to a JSON file."""
        file = Path(file)
        file.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return file

    @classmethod
    def load(cls, file: str | Path) -> Style:
        """Read a style from a JSON file."""
        return cls.from_dict(json.loads(Path(file).read_text(encoding="utf-8")))


def find_style(value: Style | str) -> Style:
    """Turn a style, or the name of a preset, into a style."""
    if isinstance(value, Style):
        return value
    from .styles import STYLES

    if value not in STYLES:
        raise ValueError(f"unknown style {value!r}. Known: {', '.join(STYLES)}")
    return STYLES[value]


def _changed(part, changes: dict):
    known = {f.name for f in fields(part)}
    unknown = set(changes) - known
    if unknown:
        raise ValueError(
            f"{type(part).__name__} has no {', '.join(sorted(unknown))}. "
            f"It has: {', '.join(f.name for f in fields(part))}"
        )
    values = {}
    for name, value in changes.items():
        current = getattr(part, name)
        nested = is_dataclass(current) and isinstance(value, dict)
        values[name] = _changed(current, value) if nested else value
    return replace(part, **values)


def _oklab(rgb: np.ndarray) -> np.ndarray:
    """A colour space in which distance matches how different two colours look."""
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return np.cbrt(linear @ _TO_CONE.T) @ _TO_LAB.T


_LUMA = np.array([0.299, 0.587, 0.114])
_TO_CONE = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
_TO_LAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)
_UNCHANGED = Palette()
