"""Text, drawn as outlines so it can be written on, filled or morphed like any shape."""

from __future__ import annotations

import skia

from .cel import Group, Shape
from .config import FRAME_HEIGHT
from .geometry import Path

_UNITS = 256  # Outlines are taken at this font size, then scaled down.


class Text(Shape):
    """One or more centred lines of text. ``size`` is the font size in scene units.

    Characters that ``font`` does not have, such as Japanese, use another installed font.
    """

    def __init__(self, text: str, size: float = 0.6, font: str = "", bold: bool = False, **kwargs):
        kwargs = {"fill": "white", "inked": False, **kwargs}
        super().__init__(text_path(text, size, font, bold), **kwargs)
        self.text = text


class Subtitle(Group):
    """White text with a dark edge at the bottom of the screen, which ignores the camera.

    It also ignores the scene's art style, so it stays readable. Pass ``style`` to change that.
    """

    def __init__(self, text: str, size: float = 0.42, **kwargs):
        kwargs = {"z": 1000, "parallax": 0, "style": "modern", **kwargs}
        letters = Text(text, size, bold=True)
        # The edge sits behind the letters so it does not eat into them.
        edge = Shape(letters.path, stroke="ink", stroke_width=size * 0.22)
        super().__init__(edge, letters, **kwargs)
        self.text = text
        self.move_to((0, -FRAME_HEIGHT / 2 + 0.75))


def text_path(text: str, size: float, font: str, bold: bool) -> Path:
    style = skia.FontStyle.Bold() if bold else skia.FontStyle.Normal()
    manager = skia.FontMgr()
    base = skia.Typeface(font, style)
    curves, closed = [], []
    lines = text.split("\n")
    for row, line in enumerate(lines):
        glyphs, x = [], 0.0
        for char in line:
            face = base
            if not face.unicharToGlyph(ord(char)):
                face = manager.matchFamilyStyleCharacter(font, style, [], ord(char))
                if face is None:
                    raise ValueError(f"no installed font has the character {char!r}")
            skia_font = skia.Font(face, _UNITS)
            glyph = skia_font.unicharToGlyph(ord(char))
            outline = skia_font.getPath(glyph)
            if outline is not None and not outline.isEmpty():
                glyphs.append((Path.from_skia(outline), x))
            x += skia_font.getWidths([glyph])[0]
        baseline = ((len(lines) - 1) / 2 - row) * 1.3 * size - size * 0.35
        for outline, left in glyphs:
            for curve, is_closed in zip(outline.curves, outline.closed, strict=True):
                moved = (curve + (left - x / 2, 0)) * (size / _UNITS, -size / _UNITS)
                curves.append(moved + (0, baseline))
                closed.append(is_closed)
    return Path(curves, closed)
