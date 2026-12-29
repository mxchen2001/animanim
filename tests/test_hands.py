import numpy as np
import pytest

from animanim import HANDS, Character, Config, Design, Hand, Light, Scene, styles
from animanim.weather import worn

CLEAN = {"texture": 0, "grain": 0, "bloom": 0, "vignette": 0}
REN = Design(head="inked", outfit="polo", hair_style="knot", top="#ffffff", scarf="#0000ff")


def picture(*cels, style=styles.CINEMATIC_SHADE, size=(240, 136)):
    scene = Scene(Config(*size))
    scene.style, scene.background = style.but(finish=CLEAN), "#00ff00"
    scene.add(*cels)
    return scene.snapshot()[..., :3].astype(int)


def inside(frame):
    return np.abs(frame - (0, 255, 0)).max(axis=-1) > 90


@pytest.mark.parametrize("name", HANDS)
@pytest.mark.parametrize("side", [-1, 1])
def test_a_hand_can_be_seen_from_every_side(name, side):
    for turn in range(0, 360, 60):
        for bow in (-50, 0, 50):
            hand = Hand(name, side=side, forearm=0.3).set(turn=turn, bow=bow).scale(3).place(0, -1)
            assert 0.015 < inside(picture(hand)).mean() < 0.4


def test_a_fist_is_shorter_than_an_open_hand():
    def top(name):
        frame = inside(picture(Hand(name, forearm=0.3).scale(3).place(0, -1)))
        return np.flatnonzero(frame.any(axis=1))[0]

    assert top("fist") > top("open") + 12
    with pytest.raises(ValueError, match="unknown hand"):
        Hand("claw")


def test_the_other_hand_is_a_mirror_image():
    one, two = (inside(picture(Hand("open", side=s).scale(3).place(0, -1))) for s in (-1, 1))
    assert (one != two[:, ::-1]).mean() < 0.02


@pytest.mark.parametrize("yaw", [0, -40, 60, 90, 180, -140])
def test_short_sleeves_have_a_stripe_and_an_arm_from_every_side(yaw):
    frame = picture(Character(REN).turn_to(yaw).place(0, 2), style=styles.MODERN)
    stripe = (frame[..., 2] > 150) & (frame[..., 0] < 90) & (frame[..., 1] < 90)
    assert stripe.sum() > 8


def test_arms_can_be_held_away_from_the_sides():
    def width(arms):
        return inside(picture(Character(REN).set(arms=arms).place(0, 2)))[95].sum()

    assert width(0) + 10 < width(0.5)


@pytest.mark.parametrize("head", ["soft", "drawn", "inked"])
def test_every_head_can_wear_the_polo_and_the_new_hair(head):
    assert picture(Character(REN.but(head=head, fringe="veil"))).std() > 5


@pytest.mark.parametrize("yaw", [-30, -12, 0, 12, 30])
def test_the_lock_across_the_face_leaves_the_irises_free(yaw):
    hero = Character(REN.but(eyes="#ff0000", hair="#222222")).turn_to(yaw).scale(2.4)
    bare = Character(REN.but(eyes="#ff0000", hair_style="none")).turn_to(yaw).scale(2.4)

    def red(who):
        frame = picture(who, size=(480, 272))
        return ((frame[..., 0] > 100) & (frame[..., 1:].max(axis=-1) < 70)).sum()

    assert red(hero) > 0.8 * red(bare) > 20


def test_a_style_can_have_bright_edges_without_other_highlights():
    light = Light("#ffffff", angle=180, width=0.1, strength=1, ambient="#404040", amount=1)
    edge = styles.CINEMATIC_SHADE
    frames = [picture(Character(REN).lit(light), style=s)
              for s in (edge, edge.but(shading={"rim": False}))]  # fmt: skip
    white = [(f.min(axis=-1) > 170).sum() for f in frames]
    assert white[0] > 40 and white[1] == 0


def test_a_worn_surface_is_the_same_for_the_same_seed():
    one, same, other = (
        picture(worn(8, 6, "#404048", "#c08060", seed=s).shift((-4, -3))) for s in (1, 1, 2)
    )
    assert (one == same).all() and (one != other).any()


def test_a_scene_can_have_the_shape_of_a_film():
    class Wide(Scene):
        aspect = 2.4

    config = Wide(Config(480, 270)).config
    assert (config.pixel_width, config.pixel_height) == (480, 200)
