import numpy as np
import pytest

from animanim import EXPRESSIONS, Blink, Character, Config, Design, Scene, Talk, styles
from animanim.acting import mouth_shapes

DRAWN = Design(head="drawn")


@pytest.mark.parametrize("style", ["long", "short", "messy", "loose", "tied"])
def test_every_expression_draws_differently(config, style):
    pictures = []
    for name in EXPRESSIONS:
        scene = Scene(config)
        scene.add(Character(Design(hair_style=style)).express(name).scale(2))
        pictures.append(scene.snapshot().tobytes())
    assert len(set(pictures)) == len(EXPRESSIONS)


def test_acting_at_the_same_time(scene):
    hero = Character()
    talking = []
    hero.add_updater(lambda h, dt: talking.append((h.talk, h.blink)))
    scene.play(hero.animate.express("happy").look(0.5), Talk(hero, "banana"), Blink(hero))
    assert max(t for t, _ in talking) > 0.8 and max(b for _, b in talking) > 0.8
    assert hero.talk == 0 and hero.blink == 0
    assert hero.smile == 1 and hero.turn == pytest.approx(0.4)


def test_express_resets_the_face_but_not_the_pose():
    hero = Character().look(1, 0).set(tilt=0.2).express("joy").express("neutral")
    assert hero.eye_open == 1 and hero.mouth_open == 0
    assert hero.turn == pytest.approx(0.8) and hero.tilt == 0.2


def test_idle_is_repeatable_and_blinks(config):
    def run():
        scene, hero = Scene(config), Character().idle(seed=3)
        scene.add(hero)
        poses = []
        hero.add_updater(lambda h, dt: poses.append((h.idle_blink, h.hair_sway, h.breath)))
        scene.wait(6)
        return np.array(poses)

    first = run()
    np.testing.assert_array_equal(first, run())
    assert first[:, 0].max() > 0.5
    assert np.ptp(first[:, 1]) > 0.1


def test_hair_drags_behind_movement(scene):
    hero = Character().idle(wind=0)
    sways = []
    hero.add_updater(lambda h, dt: sways.append(h.hair_sway))
    scene.play(hero.animate.shift((4, 0)))
    assert min(sways) < -0.1


def test_hair_calms_down_at_a_low_frame_rate():
    scene, hero = Scene(Config(64, 36, 3)), Character().idle(wind=0)
    scene.add(hero)
    scene.play(hero.animate(run_time=0.5).shift((1, 0)))
    scene.wait(4)
    assert abs(hero.hair_sway) < 0.02


def test_mouth_shapes():
    assert mouth_shapes("Hello") == ["e", "o"]
    assert mouth_shapes("beautiful day") == ["e", "i", "u", "", "a"]
    assert mouth_shapes("こんにちは") == ["o", "", "i", "i", "a"]
    assert mouth_shapes("...") == ["a"]


def test_unknown_names_are_explained():
    with pytest.raises(ValueError, match="Known: neutral"):
        Character().express("hungry")
    with pytest.raises(ValueError, match="has no parameter wink"):
        Character().set(wink=1)
    with pytest.raises(ValueError, match="unknown hair style"):
        Design(hair_style="mohawk")


def test_outfits(config):
    looks = set()
    for outfit in ("sailor", "shirt"):
        scene = Scene(config)
        scene.add(Character(Design(outfit=outfit)))
        looks.add(scene.snapshot().tobytes())
    assert len(looks) == 2
    with pytest.raises(ValueError, match="unknown outfit"):
        Design(outfit="armour")


def test_cast_shadow_darkens_one_side_of_the_character_only(config):
    def shot(cast):
        scene = Scene(config)
        scene.background = "white"
        scene.add(Character().set(cast=cast))
        return scene.snapshot()[..., :3].astype(int)

    lit, right, left = shot(0), shot(0.5), shot(-0.5)
    middle = lit.shape[1] // 2
    darker = lit.sum(axis=2) - right.sum(axis=2)
    assert darker[:, middle + 4 :].sum() > 1000
    assert abs(darker[:, : middle - 12]).max() < 40  # Only rounding, out of 765.
    assert (lit - left)[:, : middle - 4].sum() > 1000
    assert (right[:, -5:] == 255).all()  # Nothing falls on the background.


ANGLES = [i * 22.5 for i in range(16)]


@pytest.mark.parametrize("style", ["long", "short", "messy", "loose", "tied"])
def test_every_angle_has_its_own_drawing(config, style):
    looks = set()
    for yaw in ANGLES:
        scene = Scene(config)
        scene.add(Character(Design(hair_style=style)).turn_to(yaw).express("surprised"))
        looks.add(scene.snapshot().tobytes())
    assert len(looks) == 16


def test_a_full_turn_ends_where_it_began(config):
    def shot(yaw, pitch=0):
        scene = Scene(config)
        scene.add(Character().turn_to(yaw, pitch))
        return scene.snapshot().astype(int)

    assert abs(shot(0) - shot(360)).max() <= 2
    # Facing left mirrors facing right, except the hair, the eye highlights and the top lock.
    outline = [
        np.ptp(np.nonzero((shot(yaw) != shot(yaw)[0, 0]).any(axis=(0, 2)))) for yaw in (90, 270)
    ]
    assert abs(outline[0] - outline[1]) <= 3


@pytest.mark.parametrize("pitch", [-35, 35])
def test_looking_up_and_down_from_every_side(config, pitch):
    scene = Scene(config)
    hero = Character()
    scene.add(hero)
    for yaw in ANGLES:
        hero.turn_to(yaw, pitch)
        assert scene.snapshot().any()


def test_the_face_is_hidden_from_behind():
    hero = Character(DRAWN).turn_to(180)
    hero.prepare(styles.MODERN)
    assert not hero._eye_seen(-1) and not hero._eye_seen(1)
    hero.turn_to(90)
    hero.prepare(styles.MODERN)
    assert hero._eye_seen(-1) and not hero._eye_seen(1)


def test_the_drawing_bends_the_head_to_suit_the_angle():
    hero = Character(DRAWN)
    hero.prepare(styles.CINEMATIC)
    assert hero._cheat("lift") == 0 and hero._cheat("chin") == 0
    hero.turn_to(-90).prepare(styles.CINEMATIC)
    assert hero._cheat("lift") != 0 and hero._cheat("nose") > 1


def test_a_longer_neck_raises_the_head_only():
    hero = Character()
    hero.prepare(styles.MODERN)
    head, body = hero.head.pos[1], hero.body.pos[1]
    hero.prepare(styles.MODERN.but(face={"neck_length": 0.3}))
    assert hero.head.pos[1] == pytest.approx(head + 0.3) and hero.body.pos[1] == body


def test_no_hair_goes_missing_in_profile(config):
    """Merging the outlines once dropped the side of the hair at these angles only."""

    def shot(yaw):
        scene = Scene(config)
        scene.add(Character().turn_to(yaw))
        return scene.snapshot().astype(int)

    for yaw in (267, 268):
        moved = (abs(shot(yaw) - shot(yaw + 2)).max(axis=2) > 60).mean()
        assert moved < 0.04


def test_parts_of_the_face_slide_with_the_camera():
    hero = Character(DRAWN).turn_to(35)
    hero.prepare(styles.CINEMATIC)
    right = hero._slide("head")[0]
    hero.turn_to(-35).prepare(styles.CINEMATIC)
    assert right > 0 and hero._slide("head")[0] == -right
    hero.turn_to(0).prepare(styles.CINEMATIC)
    assert hero._slide("ear") == (0, 0)


@pytest.mark.parametrize("yaw", [30, 38, 39, 50, 60])
def test_the_far_eye_stays_on_the_face(yaw):
    hero = Character(DRAWN).turn_to(yaw)
    hero.prepare(styles.CINEMATIC)
    assert hero._eye_seen(1)
    far = [hero._on_eye(1, [(x, -0.21)])[0] for x in (0.25, 0.68)]
    near = hero._on_eye(-1, [(-0.25, -0.21)])[0]
    edge = max(p[0] for p in hero._outline() if abs(p[1] - far[1][1]) < 0.1)
    assert near[0] < far[0][0] < far[1][0] < edge


def test_build_and_shoulders_shape_the_body():
    def width(face, **design):
        hero = Character(Design(**design))
        hero.prepare(styles.MODERN.but(face=face))
        return max(x + half for _, x, half, *_ in hero.frame["arm"])

    assert width({"build": 1}) > width({}) + 0.1
    assert width({"build": 1}, shoulders=0.9) < width({"build": 1})


def _box(points):
    return [min(p[0] for p in points), max(p[0] for p in points)]


@pytest.mark.parametrize("yaw", [*range(-75, 80, 15), 38, -52])
def test_the_eyes_never_touch_each_other_or_the_edge_of_the_face(yaw):
    hero = Character(DRAWN).turn_to(yaw)
    hero.prepare(styles.CINEMATIC)
    spans = []
    for side in (-1, 1):
        if hero._eyes.get(side):
            (cx, _), (x, y), wide, tall, tilt = hero._eyes[side]
            spans.append((x - 0.19 * wide, x + 0.19 * wide, y))
    edge = hero._outline()
    for low, high, y in spans:
        left, right = _box([p for p in edge if abs(p[1] - y) < 0.12])
        assert left < low and high < right
    if len(spans) == 2:
        assert spans[0][1] < spans[1][0]


def test_the_ears_mirror_each_other_from_the_front():
    hero = Character(DRAWN.but(hair_style="tied"))
    hero.prepare(styles.CINEMATIC)
    left, right = (hero._ear(side).children[0].path.bounds() for side in (-1, 1))
    assert left[0] == pytest.approx(-right[2]) and left[1] == pytest.approx(right[1])


@pytest.mark.parametrize("style", ["messy", "tied", "loose"])
def test_no_lock_crosses_the_back_of_the_head(style):
    """A lock that wrapped round the back once drew a line from one side to the other."""
    hero = Character(DRAWN.but(hair_style=style)).turn_to(180)
    hero.prepare(styles.CINEMATIC)
    for _, _, points, _ in hero._drawn_locks():
        low, high = _box(points)
        assert high - low < 1


@pytest.mark.parametrize("yaw", [0, 60, 90, 135, 180])
def test_messy_hair_keeps_a_ragged_outline_from_every_side(yaw):
    hero = Character(DRAWN.but(hair_style="messy")).turn_to(yaw)
    hero.prepare(styles.CINEMATIC)
    smooth = _box(hero.cap.outline(hero.view))
    left, _, right, _ = hero._hair_edge.bounds()
    assert left < smooth[0] - 0.05 and right > smooth[1] + 0.05
