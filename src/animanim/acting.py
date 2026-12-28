"""Animations for characters."""

from __future__ import annotations

import unicodedata

from .animation import Animation
from .character import Character
from .rates import linear

#: How far the mouth opens and how much wider it gets for each vowel.
VISEMES = {"a": (1.0, 0.0), "e": (0.6, 0.2), "i": (0.35, 0.45), "o": (0.8, -0.3), "u": (0.4, -0.5)}
_PAUSES = ".,!?;:…、。！？—\n"
_VOWEL_NAMES = ("A", "I", "U", "E", "O")


def mouth_shapes(text: str) -> list[str]:
    """The vowels to mouth for a line, with ``""`` where the mouth closes.

    Works for text in the Latin alphabet and for kana. Other scripts give one ``a`` a character.
    """
    shapes: list[str] = []
    previous = ""
    for char in unicodedata.normalize("NFKD", text.lower()):
        if unicodedata.combining(char):
            continue
        name = unicodedata.name(char, "")
        if "HIRAGANA LETTER" in name or "KATAKANA LETTER" in name:
            last = name[-1]
            shapes.append(last.lower() if last in _VOWEL_NAMES else "")
        elif char in _PAUSES:
            shapes += ["", ""]
        elif char.isascii() or "LATIN" in name:
            vowel = "i" if char == "y" and previous.isalpha() else char
            if vowel in VISEMES and not (previous in VISEMES and shapes):
                shapes.append(vowel)
            elif char == " " and shapes and shapes[-1]:
                shapes.append("")
        elif char.isalpha():
            shapes.append("a")
        previous = char
    while shapes and not shapes[-1]:
        shapes.pop()
    return shapes or ["a"]


class Talk(Animation):
    """Move a character's mouth to a line of text. The expression carries on underneath."""

    def __init__(self, cel: Character, text: str, *, run_time: float | None = None, **kwargs):
        self.shapes = mouth_shapes(text)
        run_time = len(self.shapes) * 0.14 + 0.1 if run_time is None else run_time
        super().__init__(cel, run_time=run_time, **{"rate_func": linear, "on": 2, **kwargs})

    def interpolate(self, alpha):
        position = alpha * len(self.shapes)
        index = int(position)
        shape = self.shapes[index] if index < len(self.shapes) else ""
        opening, width = VISEMES.get(shape, (0.0, 0.0))
        # Open quickly and close more slowly within each syllable.
        phase = position - index
        self.cel.talk = opening * min(phase / 0.3, 1, (1.25 - phase) / 0.7)
        self.cel.talk_width = width


class Blink(Animation):
    """Close and open a character's eyes."""

    def __init__(self, cel: Character, *, run_time: float = 0.3, **kwargs):
        super().__init__(cel, run_time=run_time, **{"rate_func": linear, "on": 1, **kwargs})

    def interpolate(self, alpha):
        # Eyes shut faster than they open.
        self.cel.blink = min(alpha / 0.3, 1, (1 - alpha) / 0.5)
