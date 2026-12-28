import sys
from pathlib import Path

import pytest

from animanim import Character, Design, styles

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
    hero = Character().turn_to(90)
    hero.prepare(styles.CINEMATIC)
    back, front = check_anatomy.measure(hero, 90)["near"]
    assert hero._marks["iris"][-1][0] > back + 0.65 * (front - back)
