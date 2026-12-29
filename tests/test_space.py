import numpy as np
import pytest

from animanim import Alley, AlleyWall, Box, Config, Group, Railing, Rect, Scene, Space, Town, styles
from animanim.guides import GuideVideo
from animanim.space import FOCUS, LENS, plate

CLEAN = {"texture": 0, "grain": 0, "bloom": 0, "vignette": 0}
SIDES = {"front": "#ff0000", "left": "#00ff00", "right": "#0000ff", "top": "#ffff00",
         "bottom": "#00ffff"}  # fmt: skip


def painted(name, w, h):
    return [plate(0, 0, w, h, fill=SIDES[name])]


def picture(*cels, at=(0, 0), zoom=1.0, style=styles.MODERN):
    scene = Scene(Config(240, 136))
    scene.style, scene.background = style.but(finish=CLEAN), "#000000"
    scene.add(*cels)
    scene.camera.zoom_to(zoom).place(*at)
    return np.asarray(scene.snapshot())[..., :3].astype(int)


def seen(frame):
    out = set()
    for name, tint in SIDES.items():
        rgb = [int(tint[i : i + 2], 16) for i in (1, 3, 5)]
        if (np.abs(frame - rgb).max(axis=-1) < 30).sum() > 8:
            out.add(name)
    return out


@pytest.mark.parametrize(
    ("x", "low", "sides"),
    [
        (-2, -2, {"front"}),
        (-14, -2, {"front", "right"}),
        (10, -2, {"front", "left"}),
        (-2, -8, {"front", "top"}),
        (-2, 4, {"front", "bottom"}),
    ],
)
def test_only_the_sides_that_face_the_eye_show(x, low, sides):
    space = Space(Box(x, low, 30, 4, 4, 8, painted), horizon=0)
    assert seen(picture(space)) == sides


def test_a_step_to_the_side_turns_a_wall_into_view():
    space = Space(Box(-2, -2, 30, 4, 4, 8, painted), horizon=0)
    assert seen(picture(space, at=(4, 0))) == {"front", "right"}
    assert seen(picture(space, at=(-4, 0))) == {"front", "left"}


def test_a_wall_that_runs_past_the_eye_stays_in_view():
    wall = Space(Box(1, -3, 2, 4, 6, 30, painted), horizon=0)
    before, after = picture(wall), picture(wall, zoom=1.6)  # The eye is now beside the wall.
    assert seen(before) == {"front", "left"}
    assert seen(after) == {"left"}
    assert (after[68, 225] == (0, 255, 0)).all()


@pytest.mark.parametrize("zoom", [1, 1.4, 2])
def test_an_alley_has_walls_on_both_sides_and_a_bright_end(zoom):
    frame = picture(Alley(seed=3), zoom=zoom).mean(axis=-1)
    middle = frame[20:50, 112:128].mean()
    for side in (frame[:, :12], frame[:, -12:]):
        assert 8 < side.mean() < middle - 60


def test_an_alley_wall_runs_from_a_dark_side_to_a_bright_street():
    scene = Scene(Config(400, 166))
    scene.style = styles.CINEMATIC_SHADE.but(finish=CLEAN)
    scene.add(AlleyWall(seed=1))
    frame = scene.snapshot()[..., :3].mean(axis=-1)
    assert frame[:, :300].mean() < 60 and frame[:100, -12:].mean() > 170


def test_the_distance_can_run_to_one_side():
    thing = Box(-1, -1, 60, 2, 2, 0.1, painted)
    frame = picture(Space(thing, horizon=0, middle=4))
    assert abs(np.flatnonzero(frame[68, :, 0] > 128).mean() - (120 + 4 * 17)) < 1.5


def test_an_alley_is_the_same_for_the_same_seed():
    one, same, other = (picture(Alley(seed=i)) for i in (1, 1, 2))
    assert (one == same).all()
    assert (one != other).any()


@pytest.mark.parametrize(("at", "zoom"), [((0, 0), 1), ((1.5, -0.7), 1), ((-0.8, 0.5), 1.5)])
def test_a_box_on_the_main_plane_moves_with_the_cels_there(at, zoom):
    unit = FOCUS / LENS
    box = Box(unit, -unit, FOCUS, 2 * unit, 2 * unit, 0.01, painted)
    flat = Rect(2, 2, fill="#ff0000", stroke=None).place(2, 0)
    one, two = picture(Space(box, horizon=0), at=at, zoom=zoom), picture(flat, at=at, zoom=zoom)
    assert (np.abs(one - two).max(axis=-1) > 60).mean() < 0.004


def test_near_things_move_more_than_far_ones():
    def shift(far):
        def left(at):
            frame = picture(Space(Box(-1, -9, far, 2, 18, 0.1, painted), horizon=0), at=at)
            return np.flatnonzero(frame[68, :, 0] > 128)[0]

        return left((0, 0)) - left((2, 0))

    assert shift(16) > 2 * shift(60) > 0


def test_the_near_box_hides_the_far_one():
    near = Box(-2, -2, 20, 4, 4, 1, lambda n, w, h: [plate(0, 0, w, h, fill="#ffffff")])
    far = Box(-2, -2, 40, 4, 4, 1, painted)
    assert (picture(Space(near, far, horizon=0))[68, 120] > 240).all()


def test_the_depth_guide_gets_the_distance_of_each_box(tmp_path):
    scene = Scene(Config(240, 136))
    boxes = [Box(x, -2, far, 3, 6, 1, painted) for x, far in ((-6, 16), (0, 30), (12, 90))]
    space = Space(*boxes, horizon=0)
    scene.add(space)
    guide = GuideVideo("depth", tmp_path / "depth.mp4", scene.config)
    guide.draw(scene, 0)
    guide.writer.abort()
    levels = []
    for box in boxes:
        x, y = space.screen(box.x, 0, box.near)
        levels.append(int(guide.pixels[round(68 - y * 17), round(120 + x * 17), 0]))
    assert levels[0] > levels[1] > levels[2] > 20


@pytest.mark.parametrize("name", styles.STYLES)
def test_a_town_works_in_every_style(name):
    town = Town(seed=2, fill="#b4bcd6", light="#ffffff", haze="#dfe6f4")
    lower = picture(town, Railing(), style=styles.STYLES[name])[70:]
    edges = np.abs(np.diff(lower, axis=1)).max(axis=-1) > 3  # The red set-up is nearly black.
    assert edges.mean() > 0.05


def test_a_tower_stands_where_it_is_put():
    town = Town(seed=1, towers=((3, 1.5, 100, 14),))
    tower = town.boxes[0]
    assert np.allclose(town.screen(tower.x, tower.high, tower.near), (3, 1.5))


def test_a_space_can_be_copied_and_measured():
    town = Town(seed=1)
    frame = picture(town)
    twin = town.copy()
    assert (picture(twin) == frame).all()
    left, _, right, _ = Group(twin).bounds()
    assert right - left > 14
