import sys
from dataclasses import fields
from pathlib import Path as File

import numpy as np
import pytest

from animanim import (
    BROWS,
    EARS,
    EYES,
    HAIR,
    HEADS,
    MOUTHS,
    NOSES,
    Character,
    Config,
    Design,
    Scene,
    styles,
)  # fmt: skip

sys.path.insert(0, str(File(__file__).parent.parent / "tools"))
import check_anatomy

PARTS = {
    "head": HEADS,
    "hair_style": HAIR, "fringe": HAIR, "eye_shape": EYES, "brow_shape": BROWS,
    "nose_shape": NOSES, "mouth_shape": MOUTHS, "ear_shape": EARS,
}  # fmt: skip
FLAT = {"texture": 0, "grain": 0, "bloom": 0, "vignette": 0}


def picture(yaw=20, style=styles.MODERN, **look):
    scene = Scene(Config(120, 120))
    scene.style, scene.background = style.but(finish=FLAT), "#00ff00"
    scene.add(Character(Design(**look)).turn_to(yaw).scale(2.4).place(0, -0.5))
    return np.asarray(scene.snapshot())[..., :3].astype(int)


@pytest.mark.parametrize("part", PARTS)
def test_every_shape_of_a_part_looks_different(part):
    look = {"ahoge": False, "hair_style": "tied" if part == "fringe" else "none"}
    names = list(PARTS[part])
    if PARTS[part] is HAIR:  # Some names are for the same sculpted hair.
        names = {(h.mesh, part != "fringe" and h.without): name for name, h in HAIR.items()}
        names = list(names.values())
    seen = {picture(**{**look, part: name}).tobytes() for name in names}
    assert len(seen) == len(names)


@pytest.mark.parametrize("name", ["modern", "retro", "chibi", "cinematic"])
def test_a_bald_head_is_whole_from_every_side(name):
    style = styles.MODERN.but(face=styles.STYLES[name].face)  # Without its light on the background.
    for yaw in range(-180, 180, 30):
        frame = picture(yaw, style, hair_style="none")
        empty = (frame[..., 1] > 200) & (frame[..., 0] < 90) & (frame[..., 2] < 90)
        assert not empty[40:70].all(axis=1).any()
        for row in empty[:70]:
            (drawn,) = np.nonzero(~row)
            # A pixel or two may show in the notch above each ear.
            if len(drawn):
                middle = (drawn[0] + drawn[-1]) // 2
                assert row[drawn[0] : middle].sum() <= 2 and row[middle : drawn[-1]].sum() <= 2


DRAWN_HAIR = ("none", "long", "short", "messy", "loose", "tied")


# Every eye shape on each kind of head, and every other sculpted head with one of them.
KINDS = ("soft", "sharp", "drawn", "inked")
EYES_ON_HEADS = [(eyes, head) for eyes in EYES for head in KINDS]
EYES_ON_HEADS += [("round", head) for head in HEADS if head not in KINDS]


@pytest.mark.parametrize(("eyes", "head"), EYES_ON_HEADS)
def test_no_eye_shape_is_cut_by_hair_or_the_face(eyes, head):
    looks = [(hair, None) for hair in DRAWN_HAIR] + [("tied", "short"), ("long", "messy")]
    if head != "drawn":
        looks = [("long", None), ("buns", None), ("tied", "short")]
    for hair, fringe in looks:
        for yaw in (-90, -64, 0, 24, 72) if head == "drawn" else (-90, 0, 24):
            for mood in ("neutral", "surprised"):
                hero = Character(Design(head=head, hair_style=hair, fringe=fringe, eye_shape=eyes))
                hero.turn_to(yaw).express(mood).prepare(styles.MODERN)
                assert not check_anatomy.clipped_eyes(hero), (hair, fringe, yaw, mood)


def test_parts_can_be_swapped_on_a_character():
    hero = Character(Design(hair_style="long"))
    scene = Scene(Config(120, 120))
    scene.add(hero)
    before = np.asarray(scene.snapshot())
    assert hero.change(hair_style="none", eye_shape=EYES["droopy"].but(iris=0.8)) is hero
    after = np.asarray(scene.snapshot())
    assert (before != after).any()
    assert hero.design.hair_style == "none"


def test_unknown_parts_are_explained():
    for part in PARTS:
        with pytest.raises(ValueError, match="unknown .*nonsense"):
            Design(**{part: "nonsense"})
    assert set(PARTS) < {f.name for f in fields(Design)}
