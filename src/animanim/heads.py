"""A collection of sculpted heads, for a :class:`~animanim.character.Design`.

Each one is the same soft or sharp head after a sculptor has pushed and pulled it: a wider jaw, a
longer nose, fuller cheeks. All of them keep the same points, so every expression, hair style and
art style works on every head. Use one by name, change one, or sculpt your own::

    Design(head="fox")
    Design(head=HEADS["fox"].but(nose_out=0.4))
    Design(head=HeadShape(jaw=0.6, cheeks=-0.3))
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .parts import Part


def _bump(value, middle, size):
    return np.exp(-(((value - middle) / size) ** 2))


def _ramp(value, start, end):
    """0 before a place and 1 after another, with a smooth way between."""
    t = np.clip((value - start) / (end - start), 0, 1)
    return t * t * (3 - 2 * t)


#: Half the width of the face at heights from the chin to the crown.
_OUTLINE = (
    [-1.3, -1.22, -1.1, -0.95, -0.8, -0.65, -0.5, -0.35, -0.05, 0.5, 1.4],
    [0.12, 0.17, 0.32, 0.53, 0.67, 0.75, 0.81, 0.86, 0.95, 0.98, 0.6],
)


def _taut(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """A string pulled over a curve from above, which bridges its dents."""
    hull: list[int] = []
    for i in range(len(x)):
        while len(hull) > 1:
            a, b = hull[-2:]
            if (y[b] - y[a]) * (x[i] - x[a]) > (y[i] - y[a]) * (x[b] - x[a]):
                break
            hull.pop()
        hull.append(i)
    return np.interp(x, x[hull], y[hull])


@dataclass(frozen=True)
class HeadShape(Part):
    """How a head differs from the one it starts from. Every number is 0 for no change, and most
    look natural from -1 to 1."""

    #: The mesh that it starts from: "soft" or "sharp".
    base: str = "soft"
    #: The length of the face below the eyes.
    length: float = 0.0
    #: The width at the temples, at the cheekbones, and at the corners of the jaw.
    temples: float = 0.0
    cheekbones: float = 0.0
    jaw: float = 0.0
    #: Corners low on the jaw, for a square face.
    corners: float = 0.0
    #: The width of the chin, and how far it comes forward.
    chin: float = 0.0
    chin_out: float = 0.0
    #: Full cheeks, or hollow ones when negative.
    cheeks: float = 0.0
    #: How far the forehead bulges, or slopes back when negative.
    forehead: float = 0.0
    #: How far the brow stands out over the eyes, and how deep the eyes lie.
    brow: float = 0.0
    deep: float = 0.0
    #: The nose: its length, how far it stands out, its height between the eyes, a hump on the way
    #: down, and how far the tip turns up.
    nose_length: float = 0.0
    nose_out: float = 0.0
    bridge: float = 0.0
    hump: float = 0.0
    nose_up: float = 0.0
    #: How far the lips come forward, and how high the mouth is.
    lips: float = 0.0
    mouth: float = 0.0

    @property
    def drop(self) -> float:
        """How far a short face sits lower, so that its neck is no longer than others."""
        return max(-self.length, 0) * 0.22

    def sculpt(self, points: np.ndarray, tip: np.ndarray, lips: np.ndarray) -> np.ndarray:
        """Move points of the base head. ``tip`` and ``lips`` are the middle of its nose and mouth.

        The crown and the back of the head stay, so that hair still fits.
        """
        q = np.array(points, dtype=float)
        x, y, z = q.T.copy()
        side, front = np.abs(x), _ramp(z, 0.1, 0.7)
        half = _ramp(z, -0.75, -0.1)  # The nape stays on the neck.
        half = half * (1 - 0.5 * _ramp(z, 0.5, 1.0))  # The outline moves more than the front.

        # The outline from the front, as half its width at each height.
        at = np.linspace(-1.3, 1.4, 109)
        wide = np.interp(at, *_OUTLINE)
        new = wide + 0.07 * self.temples * _bump(at, 0.35, 0.35)
        new += 0.09 * self.cheekbones * _bump(at, -0.42, 0.22)
        new += 0.15 * self.jaw * _bump(at, -0.86, 0.26)
        new += 0.16 * self.corners * _bump(at, -1.04, 0.17)
        new += 0.12 * self.chin * _bump(at, -1.22, 0.15)
        new += 0.09 * self.cheeks * _bump(at, -0.74, 0.24)
        new = np.maximum(new, 0.4 * wide)
        # A chin that is narrowed stays rounded, with no dents on the way down to it.
        low = at <= -0.35
        for sign, line in ((1, new.copy()), (-1, wide)):
            new[low] += sign * 0.8 * (_taut(at[low], line[low]) - line[low])
        q[:, 0] *= 1 + half * (np.interp(y, at, new / wide) - 1)

        # The front of the face, seen from the side.
        plump = _bump(y, -0.66, 0.3) * _bump(side, 0.45, 0.3)
        q[:, 2] += 0.05 * self.cheeks * plump * front
        q[:, 2] += 0.14 * self.chin_out * _bump(y, -1.14, 0.17) * _bump(x, 0, 0.45) * front
        q[:, 2] += 0.12 * self.forehead * _bump(y, 0.62, 0.42) * front
        q[:, 2] += 0.08 * self.brow * _bump(y, 0.06, 0.13) * _bump(side, 0.3, 0.45) * front
        q[:, 2] -= 0.07 * self.deep * _bump(y, -0.2, 0.22) * _bump(side, 0.44, 0.3) * front

        # The nose, and then the lips.
        ridge = _bump(x, 0, 0.13) * front
        at_tip = ridge * _bump(y, tip[1], 0.15)
        q[:, 2] += 0.17 * self.nose_out * at_tip
        q[:, 2] += 0.1 * self.bridge * ridge * _bump(y, -0.2, 0.22)
        q[:, 2] += 0.1 * self.hump * ridge * _bump(y, (tip[1] - 0.2) / 2 - 0.05, 0.13)
        q[:, 1] += (0.09 * self.nose_up - 0.055 * self.nose_length) * at_tip
        by_lips = _bump(y, lips[1], 0.13) * _bump(x, 0, 0.28) * front
        q[:, 2] += 0.07 * self.lips * by_lips
        q[:, 1] += 0.08 * self.mouth * by_lips

        # A longer face moves everything below the eyes down, and most of all the chin.
        t = np.clip((-0.42 - y) / 0.8, 0, 1)
        q[:, 1] -= 0.22 * self.length * t * (0.5 + 0.5 * t)
        return q


#: The sculpted heads by name, and the two that are drawn from curves.
HEADS: dict[str, HeadShape | None] = {
    "soft": HeadShape(),
    "sharp": HeadShape("sharp"),
    # Children: short, round faces with a high forehead and very little nose.
    "toddler": HeadShape(length=-1.0, jaw=0.5, chin=0.5, cheeks=1.3, forehead=0.8, nose_out=-0.8,
                         bridge=-0.9, nose_up=0.6, chin_out=-0.5, mouth=0.3),
    "child": HeadShape(length=-0.65, jaw=0.2, cheeks=0.8, forehead=0.6, nose_out=-0.55,
                       bridge=-0.6, nose_up=0.5, chin_out=-0.3),
    "scamp": HeadShape("sharp", length=-0.55, jaw=0.35, chin=0.4, cheeks=0.5, forehead=0.4,
                       nose_out=-0.5, bridge=-0.5, nose_up=0.8),
    # Soft faces.
    "button": HeadShape(length=-0.35, cheekbones=0.3, chin=-0.3, cheeks=0.35, nose_out=-0.35,
                        bridge=-0.5, nose_up=1.0),
    "moon": HeadShape(length=-0.25, jaw=0.75, corners=0.2, chin=0.5, cheeks=0.8, nose_out=-0.2),
    "heart": HeadShape(length=-0.1, temples=0.6, cheekbones=0.9, jaw=-0.35, corners=-0.4,
                       chin=-0.6),
    "oval": HeadShape(length=0.35, jaw=0.2, chin=0.2, bridge=0.2, nose_length=0.2),
    "petal": HeadShape(length=0.1, jaw=-0.55, corners=-0.5, chin=-0.5, cheekbones=0.2,
                       nose_out=0.15, nose_up=0.4, lips=0.4),
    "matron": HeadShape(length=0.25, jaw=0.7, corners=0.4, chin=0.4, cheeks=0.45, bridge=0.3,
                        nose_length=0.4, lips=0.6),
    # Slim and pointed faces.
    "fox": HeadShape("sharp", length=0.15, cheekbones=0.9, jaw=-0.6, corners=-0.7, chin=-0.7,
                     cheeks=-0.4, nose_out=0.25, nose_up=0.6, deep=0.2),
    "elegant": HeadShape(length=0.65, jaw=-0.3, corners=-0.2, cheekbones=0.3, chin=-0.2,
                         cheeks=-0.3, bridge=0.7, nose_out=0.35, nose_length=0.4, lips=0.5),
    "graceful": HeadShape("sharp", length=0.45, jaw=-0.25, chin=-0.2, cheeks=-0.2, bridge=0.5,
                          nose_length=0.2),
    "scholar": HeadShape("sharp", length=0.75, temples=0.3, jaw=-0.45, corners=-0.2, cheeks=-0.5,
                         bridge=0.8, hump=0.3, nose_length=0.7, nose_out=0.3),
    "schemer": HeadShape("sharp", length=1.0, cheekbones=0.8, jaw=-0.7, corners=-0.8, chin=-0.9,
                         chin_out=0.8, cheeks=-0.8, hump=0.4, nose_out=0.8, nose_length=0.6,
                         brow=0.4),
    # Strong faces.
    "athlete": HeadShape(length=0.25, jaw=0.5, corners=0.6, chin=0.35, cheekbones=0.3,
                         cheeks=-0.2, chin_out=0.3, bridge=0.3),
    "hero": HeadShape("sharp", length=0.4, jaw=0.4, corners=0.6, chin=0.4, chin_out=0.4,
                      brow=0.5, bridge=0.4),
    "stoic": HeadShape("sharp", length=0.85, temples=0.2, jaw=0.35, corners=0.95, chin=0.7,
                       cheeks=-0.3, brow=0.6, bridge=0.7, nose_length=0.5, deep=0.4),
    "rugged": HeadShape("sharp", length=0.6, cheekbones=0.6, jaw=0.95, corners=1.1, chin=1.0,
                        chin_out=0.7, brow=1.0, hump=0.6, nose_out=0.3, nose_length=0.4,
                        deep=0.5),
    "bruiser": HeadShape("sharp", length=0.3, temples=-0.3, cheekbones=0.5, jaw=1.5, corners=1.5,
                         chin=1.3, chin_out=1.0, forehead=-0.6, brow=1.2, nose_out=-0.1,
                         nose_length=0.3, deep=0.6, cheeks=0.3),
    # Old and worn faces.
    "gaunt": HeadShape("sharp", length=0.7, cheekbones=1.1, jaw=-0.2, corners=0.3, cheeks=-1.2,
                       brow=0.6, bridge=0.4, nose_out=0.3, nose_length=0.4, deep=0.3),
    "eagle": HeadShape("sharp", length=0.55, cheekbones=0.5, corners=0.4, chin_out=0.4,
                       forehead=-0.4, brow=0.7, bridge=1.0, hump=1.2, nose_out=0.7,
                       nose_length=0.9, cheeks=-0.5),
    "elder": HeadShape(length=0.4, cheekbones=0.6, jaw=0.4, corners=0.3, chin=0.3, chin_out=0.7,
                       cheeks=-0.5, hump=0.7, nose_out=0.6, nose_length=1.0, brow=0.4, deep=0.5,
                       lips=-0.6),
    "drawn": None,
    "inked": None,
}  # fmt: skip
