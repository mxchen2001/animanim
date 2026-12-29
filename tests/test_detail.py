import numpy as np
import pytest

from animanim import (
    HAIR,
    Character,
    Circle,
    City,
    Cloud,
    Config,
    Design,
    EveningClouds,
    Light,
    Railing,
    Rect,
    Scene,
    Town,
    styles,
)
from animanim.locks import ACROSS, STEPS, locks
from animanim.sculpt import hair_mesh

CLEAN = {"texture": 0, "grain": 0, "bloom": 0, "vignette": 0}
FRINGED = [name for name, hair in HAIR.items() if hair.mesh and hair.points]


def picture(*cels, detail=1.0, background="#00ff00", size=(240, 180)):
    scene = Scene(Config(*size))
    scene.style, scene.background = styles.MODERN.but(finish=CLEAN, detail=detail), background
    scene.add(*cels)
    return np.asarray(scene.snapshot())[..., :3].astype(int)


def covers(outline, point):
    """Whether a point is inside a closed outline."""
    (x, y), (px, py), (qx, qy) = point, outline.T, np.roll(outline, 1, axis=0).T
    crossed = (py > y) != (qy > y)
    at = px + (y - py) * (qx - px) / np.where(crossed, qy - py, 1)
    return (crossed & (x < at)).sum() % 2 == 1


@pytest.mark.parametrize("name", sorted({h.mesh for h in HAIR.values() if h.mesh}))
def test_the_lines_along_a_lock_follow_the_mesh(name):
    points, found = hair_mesh(name).points, locks(name)
    assert found
    for lock in found:
        lines = lock.lines(points)
        assert lines.shape == (len(ACROSS), STEPS, 3) and np.isfinite(lines).all()
        assert np.allclose(lock.lines(points + (0.5, -0.2, 0.1)), lines + (0.5, -0.2, 0.1))


@pytest.mark.parametrize("name", FRINGED)
@pytest.mark.parametrize("yaw", [-64, -45, 0, 30, 64])
def test_no_lock_of_the_fringe_reaches_an_iris(name, yaw):
    who = Character(Design(hair_style=name, ahoge=False)).turn_to(yaw)
    picture(who)
    assert len(who._locks) >= 3 and who._marks["iris"]
    for iris in who._marks["iris"].values():
        assert not any(covers(lock, point) for lock in who._locks for point in iris)


def test_detail_adds_fine_drawing_and_can_be_turned_off():
    def dark(detail):
        who = Character(Design(hair_style="long", ahoge=False)).scale(1.6).place(0, -0.5)
        return picture(who, detail=detail)

    full, none = dark(1.0), dark(0)
    assert (np.abs(full - none).max(axis=-1) > 30).mean() > 0.01
    assert styles.POSTER.detail == 0


def test_light_falls_on_the_side_it_comes_from():
    def lit(**look):
        box = Rect(6, 5, fill="#404040", stroke=None)
        box.light = Light("#ffffff", width=0.4, **look)
        return picture(box)[90]

    plain = picture(Rect(6, 5, fill="#404040", stroke=None))[90]
    inside = np.flatnonzero(plain[:, 1] < 200)
    left, right, middle = inside[3], inside[-4], inside[len(inside) // 2]
    row = lit(angle=180)
    assert row[left, 0] > 180 and abs(row[right] - plain[right]).max() < 5
    row = lit(angle=0)
    assert row[right, 0] > 180 and abs(row[left] - plain[left]).max() < 5
    assert (lit(ambient="#ff0000", amount=1)[middle] - plain[middle])[1:].max() < -30
    outside = np.r_[: inside[0] - 1, inside[-1] + 2 : len(row)]
    assert (row[outside] == plain[outside]).all()


def test_light_can_spill_softly_past_its_edge():
    def row(spill):
        box = Rect(6, 5, fill="#404040", stroke=None)
        box.light = Light("#ffffff", angle=180, width=0.05, spill=spill)
        return picture(box)[90, :, 0]

    plain, soft = row(0), row(0.6)
    gain = (soft - plain)[56:184]  # Inside the box, from the lit side.
    assert gain[4] > 15 and gain[4] > gain[14] >= 0 and abs(gain[-20:]).max() < 5


def test_a_character_can_be_lit_and_unlit():
    def who():
        return Character(Design(head="drawn")).scale(1.2)

    plain, lit = picture(who()), picture(who().lit(Light("#ffd080", angle=170)))
    changed = np.abs(lit - plain).max(axis=-1) > 30
    assert 0.002 < changed.mean() < 0.2
    assert (picture(who().lit(Light()).lit(None)) == plain).all()


def test_scenery_catches_a_low_sun():
    def yellow(cel):
        p = picture(cel)
        return (p[..., 0] > 190) & (p[..., 1] > 190) & (p[..., 2] < 90)

    grey = {"fill": "#5d6f9e"}
    assert yellow(City(seed=2, windows="#5d6f9e", light="#ffff00", **grey)).any()
    assert not yellow(City(seed=2, windows="#5d6f9e", **grey)).any()
    rim = yellow(Cloud(8, seed=1, rim="#ffff00", light=180, parallax=1, z=0))
    assert rim.any() and np.flatnonzero(rim.any(axis=0)).mean() < 120


def test_scenery_is_the_same_every_time():
    for make in (
        lambda: City(seed=4),
        lambda: Cloud(seed=4),
        Railing,
        lambda: Town(seed=4),
        EveningClouds,
    ):
        assert (picture(make()) == picture(make())).all()


def test_a_style_without_highlights_still_takes_the_dark_around_a_figure():
    def drawn(light):
        scene = Scene(Config(160, 90))
        scene.style = styles.CINEMATIC.but(finish={"grain": 0, "vignette": 0, "bloom": 0})
        disc = Circle(2, fill="#c08060", stroke=None)
        disc.light = light
        scene.add(disc)
        return np.asarray(scene.snapshot())[45, 80, :3].astype(int)

    plain = drawn(None)
    assert (drawn(Light("#ffffff", ambient="#202030", amount=0.6)) < plain - 20).all()
    assert (drawn(Light("#ffffff")) == plain).all()
