"""The features of a face, as plain data that can be swapped one at a time.

Each kind of part has a table of built-in shapes. A :class:`~animanim.character.Design` takes a
name from the table or a shape of your own::

    Design(eye_shape="almond", ear_shape="pointed", hair_style="none")
    Design(eye_shape=EYES["round"].but(tilt=0.2))
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .geometry import Corner

C = Corner


class Part:
    """A part of a face that can be copied with changes."""

    def but(self, **changes):
        """The same shape with some changes."""
        return replace(self, **changes)


@dataclass(frozen=True)
class EyeShape(Part):
    """The lids of an open eye, at five places from the inner corner to the outer one.

    Heights are measured from the middle of the eye, where 0.29 is the lid of a round eye. The
    style and the expression scale them.
    """

    upper: tuple = (-0.02, 0.18, 0.29, 0.24, 0.05)
    lower: tuple = (-0.1, -0.24, -0.29, -0.25, -0.1)
    #: Raises the outer corner, or lowers it when negative.
    tilt: float = 0.0
    #: The size of the iris and the weight of the upper lash.
    iris: float = 1.0
    lash: float = 1.0

    @property
    def height(self) -> float:
        """How high the upper lid is, next to that of a round eye."""
        return max(self.upper) / 0.29


@dataclass(frozen=True)
class BrowShape(Part):
    """A brow: its inner end, middle and outer end. The middle is given as a height above the
    line between the ends."""

    points: tuple = ((0.22, 0.24), (0.46, 0.0), (0.72, 0.24))
    #: How far it arches. ``None`` leaves that to the art style.
    arch: float | None = None
    #: Its thickness. 0 draws no brows.
    weight: float = 1.0
    #: Which ends are thin: "both", "start" or "end".
    taper: str = "both"


@dataclass(frozen=True)
class MouthShape(Part):
    """How wide the mouth is, how heavy its line is, and how full the lower lip is."""

    width: float = 1.0
    weight: float = 1.0
    lip: float = 0.0


@dataclass(frozen=True)
class EarShape(Part):
    """An ear, drawn in a box that runs from the face to the free edge and from the top down.

    An empty ``rim`` draws no ears.
    """

    rim: tuple = (C(0.06, 0.4), (0.16, 0.14), (0.52, 0.0), (0.9, 0.13), (1.0, 0.4), (0.88, 0.7),
                  (0.58, 0.95), (0.3, 1.0), C(0.06, 0.9))  # fmt: skip
    front: tuple = ((0.06, 0.4), (0.09, 0.52), (0.15, 0.6), (0.08, 0.7), (0.06, 0.9))
    hollow: tuple = ((0.3, 0.36), (0.56, 0.31), (0.76, 0.47), (0.64, 0.62), (0.5, 0.7),
                     (0.42, 0.84), (0.3, 0.8), (0.4, 0.58))  # fmt: skip
    fold: tuple = ((0.26, 0.26), (0.5, 0.12), (0.76, 0.2), (0.84, 0.42))
    size: float = 1.0
    #: How far a sculpted ear is drawn out into a point.
    reach: float = 0.0


EYES = {
    "round": EyeShape(),
    "wide": EyeShape((0.02, 0.24, 0.34, 0.29, 0.1), (-0.13, -0.28, -0.34, -0.3, -0.13), iris=0.96),
    "almond": EyeShape((-0.02, 0.18, 0.24, 0.19, 0.0), (-0.09, -0.2, -0.24, -0.19, -0.05),
                       tilt=0.08, iris=0.84),
    "narrow": EyeShape((-0.03, 0.13, 0.17, 0.14, 0.0), (-0.09, -0.17, -0.19, -0.15, -0.05),
                       tilt=0.06, iris=0.74, lash=0.9),
    "upturned": EyeShape((-0.02, 0.21, 0.27, 0.23, 0.06), (-0.1, -0.23, -0.27, -0.22, -0.06),
                         tilt=0.2, iris=0.88, lash=1.1),
    "droopy": EyeShape((0.0, 0.19, 0.26, 0.2, 0.0), (-0.09, -0.22, -0.28, -0.26, -0.13),
                       tilt=-0.2, iris=0.96),
    "sleepy": EyeShape((0.0, 0.1, 0.12, 0.11, 0.03), (-0.1, -0.23, -0.27, -0.23, -0.09),
                       tilt=-0.04, lash=1.15),
}  # fmt: skip

BROWS = {
    "soft": BrowShape(),
    "straight": BrowShape(arch=0.1),
    "arched": BrowShape(((0.22, 0.22), (0.5, 0.03), (0.74, 0.22)), arch=1.3),
    "angled": BrowShape(((0.2, 0.18), (0.54, 0.02), (0.76, 0.32)), arch=0.5),
    "thick": BrowShape(arch=0.5, weight=2.2, taper="end"),
    "short": BrowShape(((0.28, 0.26), (0.4, 0.0), (0.52, 0.26)), arch=0.4, weight=1.8),
    "none": BrowShape(weight=0),
}

#: The heads: two sculpted ones, with a soft or a sharp face, and one that is drawn from curves.
HEADS = ("soft", "sharp", "drawn", "inked")

#: The kinds of nose: one small stroke, two nostrils with a bridge at half turn, or nothing. From
#: the side, the edge of the face draws the nose.
NOSES = ("line", "dots", "none")

MOUTHS = {
    "plain": MouthShape(),
    "small": MouthShape(width=0.62),
    "wide": MouthShape(width=1.4),
    "full": MouthShape(width=0.9, weight=1.2, lip=1.0),
}

EARS = {
    "round": EarShape(),
    "small": EarShape(size=0.8),
    "pointed": EarShape(
        rim=(C(0.06, 0.4), (0.24, 0.12), (0.66, -0.12), C(1.42, -0.52), (1.16, 0.12), (0.94, 0.62),
             (0.6, 0.94), (0.3, 1.0), C(0.06, 0.9)),
        hollow=((0.3, 0.36), (0.6, 0.18), (0.94, -0.06), (0.8, 0.42), (0.56, 0.7), (0.42, 0.84),
                (0.3, 0.8), (0.4, 0.58)),
        fold=((0.26, 0.26), (0.56, 0.06), (0.9, -0.14)),
        reach=1.0,
    ),
    "none": EarShape(rim=()),
}  # fmt: skip


def pick(kind: str, value, table):
    """A part by name, or the part itself."""
    if not isinstance(value, str):
        return value
    if value not in table:
        raise ValueError(f"unknown {kind} {value!r}, use one of {', '.join(table)}")
    return table[value] if isinstance(table, dict) else value
