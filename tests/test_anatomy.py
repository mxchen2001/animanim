import sys
from pathlib import Path

import numpy as np
import pytest

from animanim import Character, Config, Design, Scene, styles

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
import check_anatomy


@pytest.mark.parametrize("name", sorted(styles.STYLES))
def test_faces_turn_like_human_faces(name):
    _, problems = check_anatomy.check(Design(hair_style="tied"), styles.STYLES[name])
    assert not problems


def test_the_check_finds_a_misplaced_nose():
    style = styles.CINEMATIC
    odd = style.but(face={"nose_level": -0.4})
    _, problems = check_anatomy.check(Design(), odd, angles=(0,))
    assert any(problem.startswith("nose height") for problem in problems)


def test_the_iris_is_at_the_front_of_an_eye_seen_from_the_side():
    hero = Character(Design(head="drawn")).turn_to(90)
    hero.prepare(styles.CINEMATIC)
    back, front = check_anatomy.measure(hero, 90)["near"]
    assert sum(x for x, _ in hero._marks["iris"][-1]) / len(
        hero._marks["iris"][-1]
    ) > back + 0.65 * (front - back)


@pytest.mark.parametrize("hair", ["long", "short", "messy", "loose", "tied"])
@pytest.mark.parametrize("name", ["modern", "retro", "chibi", "cinematic"])
@pytest.mark.parametrize("head", ["soft", "drawn"])
def test_nothing_cuts_into_the_eyes(hair, name, head):
    clipped = {}
    for yaw in (-90, -76, -58, -40, -20, 0, 28, 50, 64, 84):
        hero = Character(Design(head=head, hair_style=hair)).turn_to(yaw)
        hero.prepare(styles.STYLES[name])
        if found := check_anatomy.clipped_eyes(hero):
            clipped[yaw] = found
    assert not clipped


@pytest.mark.parametrize("name", ["cinematic", "modern", "chibi"])
@pytest.mark.parametrize("hair", ["tied", "loose"])
def test_no_background_shows_between_the_strand_and_the_forehead(name, hair):
    for yaw in (-96, -90, -84):
        scene = Scene(Config(240, 240))
        scene.style = getattr(styles, name.upper()).but(
            finish={"texture": 0, "grain": 0, "bloom": 0, "vignette": 0}
        )
        scene.background = "#00ff00"
        hero = Character(Design(hair_style=hair, ahoge=False)).turn_to(yaw).scale(2.4)
        scene.add(hero.place(0, -0.5))
        frame = np.asarray(scene.snapshot())[..., :3].astype(int)
        empty = (frame[..., 1] > 200) & (frame[..., 0] < 90) & (frame[..., 2] < 90)
        for row in empty[90:125]:  # The forehead.
            (drawn,) = np.nonzero(~row)
            assert not len(drawn) or not row[drawn[0] : drawn[-1]].any()
