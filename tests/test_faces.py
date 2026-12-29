import sys
from pathlib import Path

import numpy as np
import pytest

from animanim import EYES, FACES, Character, Design, Face, styles

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
import search_faces


def posed(style=styles.MODERN, yaw=0, **look):
    hero = Character(Design(hair_style="none", **look)).turn_to(yaw)
    hero.prepare(style)
    return hero


#: The faces that were searched for. The others are less usual on purpose, such as a bruiser.
SEARCHED = ("gentle", "bright", "playful", "kind", "calm", "cool", "mature", "earnest")


@pytest.mark.parametrize("name", SEARCHED)
def test_every_face_scores_well_at_every_angle(name):
    points, costs = search_faces.explain(Design(face=name), styles.MODERN)
    # Most of the drawings are of young characters, so the face of an adult is less usual.
    assert points > (84 if name == "mature" else 90), costs


def test_the_score_finds_what_looks_strange():
    crossed = FACES["gentle"].proportions
    crossed = Face(**{**vars(crossed), "iris": 1.0, "iris_out": -0.05})
    points, costs = search_faces.explain(Design(face=crossed), styles.MODERN)
    assert points < 80 and any("iris" in text or "white" in text for text in costs)


def test_a_face_brings_its_head_and_eyes_unless_the_design_names_others():
    assert posed(face="cool").design.head == "sharp"
    assert posed(face="cool").eye_shape == EYES["upturned"]
    assert posed(face="cool", eye_shape="wide", head="soft").eye_shape == EYES["wide"]
    assert posed(face=None).eye_shape == EYES["round"]


def test_changing_the_face_of_a_character_changes_all_of_it():
    hero = Character(Design(face="gentle")).change(face="cool")
    assert hero.design.head == "sharp" and hero.eye_shape == EYES["upturned"]


def test_faces_add_to_the_art_style():
    plain, retro = posed(), posed(styles.RETRO)
    assert retro.face.chin == pytest.approx(plain.face.chin * styles.RETRO.face.chin)
    assert retro.face.lashes == styles.RETRO.face.lashes


def test_a_style_with_realistic_eyes_keeps_its_proportions():
    assert posed(styles.CINEMATIC).face == styles.CINEMATIC.face


def test_own_proportions_and_drawn_heads_leave_the_faces_out():
    own = Face(chin=1.2)
    assert posed(face=own).face == own
    assert posed(styles.RETRO, head="drawn").face == styles.RETRO.face


def test_an_unknown_face_is_reported():
    with pytest.raises(ValueError, match="gentle"):
        Design(face="grumpy")


@pytest.mark.parametrize("head", ["soft", "sharp"])
def test_a_shut_mouth_stays_a_line_when_the_nose_moves_up(head):
    for up in (0.0, 0.1):
        face = Face(nose_level=up)
        marks = posed(face=face, head=head)._marks["mouth"]
        assert np.ptp([y for _, y in marks]) < 0.03


def test_a_talking_mouth_is_no_slit():
    hero = Character(Design(face="cool", hair_style="none"))
    hero.prepare(styles.MODERN)
    shut = np.ptp([x for x, _ in hero._marks["mouth"]])
    hero.set(talk=0.5).prepare(styles.MODERN)
    assert np.ptp([x for x, _ in hero._marks["mouth"]]) < shut * 0.75
