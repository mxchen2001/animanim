"""Whole faces that look natural from every side, for a :class:`~animanim.character.Design`.

They started as the best results of ``tools/search_faces.py``, which looks for proportions that are
like those of drawn anime faces at seven angles, and were then adjusted by eye. Use one by name, and
change any part of it::

    Design(face="cool")
    Design(face="cool", eye_shape="narrow")
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .parts import Part
from .style import Face

#: The proportions that a preset sets. The others stay with the art style.
_SCALES = ("eye_height", "eye_width", "eye_spacing", "iris", "iris_tall", "chin", "jaw", "width",
           "mouth", "nose_tip")  # fmt: skip
_SHIFTS = ("iris_out", "cheeks", "eye_level", "nose_level")


@dataclass(frozen=True)
class FacePreset(Part):
    """A head, an eye shape, and proportions that suit each other."""

    head: str
    eye_shape: str
    proportions: Face

    def on(self, face: Face) -> Face:
        """The proportions of an art style, changed to those of this preset.

        A style with small, realistic eyes has proportions that only work together, so it keeps
        them.
        """
        amount = float(np.clip((face.eye_height - 0.4) / 0.35, 0, 1))
        own = self.proportions
        changes = {name: getattr(face, name) * getattr(own, name) ** amount for name in _SCALES}
        changes |= {name: getattr(face, name) + getattr(own, name) * amount for name in _SHIFTS}
        return replace(face, **changes)


FACES = {
    # Calm round eyes, the face characters get by default.
    "gentle": FacePreset("soft", "round", Face(
        eye_height=1.15, eye_width=1.1, eye_spacing=1.04, iris=0.75, iris_tall=1.1,
        cheeks=0.4, width=0.96, mouth=1.1, nose_level=0.08, nose_tip=0.7,
    )),
    # The largest eyes, for lively and young characters.
    "bright": FacePreset("soft", "round", Face(
        eye_height=1.22, eye_width=1.08, eye_spacing=0.96, eye_level=0.03, iris=0.76,
        iris_tall=1.1, chin=0.95, jaw=0.92, cheeks=0.4, width=1.02, nose_tip=0.7,
    )),
    # Large eyes that tilt up at the ends.
    "playful": FacePreset("soft", "upturned", Face(
        eye_width=1.1, eye_spacing=1.04, iris=0.85, cheeks=0.8, width=0.96, mouth=1.1,
        nose_level=0.08, nose_tip=0.4,
    )),
    # Soft eyes that slope down at the ends.
    "kind": FacePreset("soft", "droopy", Face(
        eye_width=1.1, eye_spacing=1.04, eye_level=0.03, iris=0.8, iris_tall=1.1,
        iris_out=0.05, chin=1.1, cheeks=0.8, width=0.96, mouth=1.1, nose_tip=0.7,
    )),
    # Longer eyes and a slim face.
    "calm": FacePreset("soft", "almond", Face(
        eye_width=1.1, eye_spacing=1.04, eye_level=-0.05, iris=0.85, iris_out=0.05, chin=1.1,
        cheeks=0.4, width=0.96, mouth=1.1, nose_tip=0.7,
    )),
    # A sharp nose and narrow eyes that tilt up.
    "cool": FacePreset("sharp", "upturned", Face(
        eye_height=0.85, eye_width=0.95, eye_spacing=0.96, eye_level=0.03, iris=0.95,
        chin=0.9, jaw=0.92, cheeks=0.8, width=0.96, mouth=1.1, nose_level=0.08, nose_tip=0.7,
    )),
    # A longer, slimmer face with smaller eyes, for adults.
    "mature": FacePreset("sharp", "almond", Face(
        eye_height=0.85, eye_width=0.88, eye_spacing=0.96, eye_level=-0.03, iris=0.95,
        iris_tall=0.75, chin=1.04, cheeks=0.6, width=0.99, mouth=1.1, nose_level=0.08,
        nose_tip=0.8,
    )),
    # A sharp nose with open, round eyes.
    "earnest": FacePreset("sharp", "round", Face(
        eye_height=1.15, eye_width=0.95, eye_spacing=0.96, eye_level=-0.05, iris=0.88,
        jaw=0.92, cheeks=0.4, width=1.02, mouth=1.1, nose_level=0.08, nose_tip=0.7,
    )),
    # The faces below each wear a head of the collection in ``heads.py`` with the same name.
    # Children.
    "toddler": FacePreset("toddler", "wide", Face(
        eye_height=1.12, eye_width=1.12, eye_spacing=1.04, eye_level=-0.05, iris=0.8,
        iris_tall=1.05, mouth=0.7, nose_level=0.06, nose_tip=0.6,
    )),
    "child": FacePreset("child", "round", Face(
        eye_height=1.2, eye_width=1.12, eye_spacing=1.03, eye_level=-0.03, iris=0.78,
        iris_tall=1.08, mouth=0.8, nose_level=0.06, nose_tip=0.6,
    )),
    "scamp": FacePreset("scamp", "upturned", Face(
        eye_height=1.18, eye_width=1.05, eye_spacing=1.0, iris=0.9, mouth=1.15, nose_level=0.05,
        nose_tip=0.7,
    )),
    # Soft faces.
    "button": FacePreset("button", "wide", Face(
        eye_height=1.02, eye_width=1.06, eye_spacing=1.02, iris=0.8, iris_tall=1.05, width=0.97,
        mouth=0.8, nose_level=0.08, nose_tip=0.7,
    )),
    "moon": FacePreset("moon", "droopy", Face(
        eye_height=1.05, eye_width=1.06, eye_spacing=1.04, iris=0.82, iris_tall=1.05, mouth=1.0,
        nose_level=0.08, nose_tip=0.7,
    )),
    "heart": FacePreset("heart", "round", Face(
        eye_height=1.12, eye_width=1.12, eye_spacing=1.02, iris=0.76, iris_tall=1.1, width=0.96,
        mouth=0.9, nose_level=0.08, nose_tip=0.7,
    )),
    "oval": FacePreset("oval", "almond", Face(
        eye_height=1.05, eye_width=1.05, iris=0.88, width=0.95, nose_level=0.06, nose_tip=0.8,
    )),
    "petal": FacePreset("petal", "upturned", Face(
        eye_height=1.0, eye_width=1.08, eye_spacing=1.02, iris=0.86, width=0.96, mouth=0.85,
        nose_level=0.06, nose_tip=0.7,
    )),
    "matron": FacePreset("matron", "droopy", Face(
        eye_height=0.8, eye_width=0.95, iris=0.86, width=0.98, mouth=1.1, nose_level=0.03,
        nose_tip=0.8,
    )),
    # Slim and pointed faces.
    "fox": FacePreset("fox", "upturned", Face(
        eye_height=0.78, eye_width=1.02, eye_spacing=0.98, iris=0.86, width=0.95, mouth=1.15,
        nose_level=0.05, nose_tip=0.7,
    )),
    "elegant": FacePreset("elegant", "almond", Face(
        eye_height=0.82, eye_width=1.0, eye_spacing=0.98, iris=0.88, width=0.94, mouth=0.85,
        nose_level=0.03, nose_tip=0.8,
    )),
    "graceful": FacePreset("graceful", "almond", Face(
        eye_height=0.9, eye_width=0.95, eye_spacing=0.96, iris=0.8, width=0.96, nose_level=0.05,
        nose_tip=0.8,
    )),
    "scholar": FacePreset("scholar", "narrow", Face(
        eye_height=1.05, eye_width=0.86, eye_spacing=0.94, iris=0.8, width=0.96, mouth=0.9,
        nose_tip=0.8,
    )),
    "schemer": FacePreset("schemer", "narrow", Face(
        eye_height=0.9, eye_width=0.9, eye_spacing=0.92, iris=0.74, width=0.94, mouth=1.4,
        nose_tip=0.8,
    )),
    # Strong faces.
    "athlete": FacePreset("athlete", "round", Face(
        eye_height=0.88, eye_width=0.94, eye_spacing=0.98, iris=0.85, width=0.98, mouth=1.2,
        nose_level=0.05, nose_tip=0.8,
    )),
    "hero": FacePreset("hero", "upturned", Face(
        eye_height=0.82, eye_width=0.9, eye_spacing=0.95, iris=0.86, mouth=1.15, nose_level=0.03,
        nose_tip=0.8,
    )),
    "stoic": FacePreset("stoic", "narrow", Face(
        eye_height=1.0, eye_width=0.85, eye_spacing=0.93, iris=0.8, mouth=1.05, nose_tip=0.9,
    )),
    "rugged": FacePreset("rugged", "narrow", Face(
        eye_height=0.98, eye_width=0.82, eye_spacing=0.92, iris=0.8, width=1.02, mouth=1.25,
        nose_tip=0.9,
    )),
    "bruiser": FacePreset("bruiser", "narrow", Face(
        eye_height=0.88, eye_width=0.72, eye_spacing=0.86, iris=0.72, width=1.05, mouth=1.4,
        nose_tip=1.0,
    )),
    # Old and worn faces.
    "gaunt": FacePreset("gaunt", "sleepy", Face(
        eye_height=0.8, eye_width=0.9, eye_spacing=0.96, iris=0.64, width=0.97, nose_tip=0.9,
    )),
    "eagle": FacePreset("eagle", "narrow", Face(
        eye_height=0.92, eye_width=0.85, eye_spacing=0.92, iris=0.78, width=0.98, mouth=1.1,
        nose_tip=0.9,
    )),
    "elder": FacePreset("elder", "droopy", Face(
        eye_height=0.55, eye_width=0.82, eye_spacing=0.97, iris=0.78, iris_tall=0.85, width=0.98,
        nose_tip=0.9,
    )),
}  # fmt: skip
