import json
import sys
from pathlib import Path

import pytest

from animanim import Design, styles

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
import check_anatomy
import check_anime


@pytest.fixture(scope="module")
def corpus():
    return check_anime.ranges(check_anime.load())


def test_every_face_says_where_it_came_from():
    for face in check_anime.load():
        assert face["credit"] and face["licence"] and face["source"].startswith("https://")


def test_the_drawings_in_the_corpus_are_up_to_date():
    drawings = json.loads(check_anime.CORPUS.with_name("anime_drawings.json").read_text())
    built = {face["name"]: face for face in check_anime.load() if face["kind"] == "drawing"}
    assert built == {face["name"]: {"kind": "drawing", **face} for face in drawings}


def test_landmarks_are_in_order():
    for face in check_anime.load():
        for view in face["views"]:
            order = [view[k] for k in ("top", "eye", "nose", "mouth", "chin") if k in view]
            assert order == sorted(order) and len(order) >= 4
            assert view["near"][0] < view["near"][1]
            assert "far" not in view or view["near"][1] < view["far"][0] < view["far"][1]


def test_a_mirrored_view_measures_the_same():
    face = next(face for face in check_anime.load() if face["name"] == "vivi")
    view = next(view for view in face["views"] if view["yaw"] == 45)
    left = dict(check_anime.facing_right(dict(view, yaw=-45)), yaw=-45)
    assert check_anime.measures(check_anime.facing_right(left)) == check_anime.measures(view)


def test_the_check_finds_eyes_that_are_too_wide_apart(corpus):
    odd = styles.MODERN.but(face={"eye_spacing": 1.4})
    _, outside = check_anime.check(check_anime.drawn(Design(), odd, angles=(0,)), corpus)
    assert any(text.startswith("gap between eyes at 0°") for _, text in outside)


def test_tuning_brings_a_face_into_range_and_keeps_it_human(corpus):
    design, style = Design(hair_style="tied"), styles.MODERN
    better = style.but(face=check_anime.tune(design, style, corpus))
    before, _ = check_anime.check(check_anime.drawn(design, style), corpus)
    after, _ = check_anime.check(check_anime.drawn(design, better), corpus)
    assert after < before * 0.7
    assert not check_anatomy.check(design, better)[1]
