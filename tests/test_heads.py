import numpy as np
import pytest

from animanim import FACES, HEADS, Character, Design, HeadShape, styles
from animanim.sculpt import SKIN, head_mesh

SCULPTED = [name for name, shape in HEADS.items() if shape]
MADE = [name for name in SCULPTED if name not in ("soft", "sharp")]


def outline(name):
    """Half the width of the lower face at each height, from the chin up."""
    mesh = head_mesh(name)
    skin = mesh.points[np.unique(mesh.faces[(mesh.labels == SKIN)] % len(mesh.points))]
    low, high = skin[:, 1].min(), -0.4
    at = np.linspace(low + 0.05, high, 12)
    return np.array([abs(skin[abs(skin[:, 1] - y) < 0.08][:, 0]).max() for y in at])


def test_there_are_many_heads_and_they_differ():
    assert len(SCULPTED) >= 24
    shapes = [head_mesh(name).points for name in MADE]
    for i, one in enumerate(shapes):
        for j, other in enumerate(shapes[:i]):
            if one.shape == other.shape:
                far = np.linalg.norm(one - other, axis=1).max()
                assert far > 0.07, (MADE[i], MADE[j])


def test_a_head_without_changes_is_the_mesh_itself():
    plain = head_mesh("soft")
    near = head_mesh(HeadShape(jaw=1e-9))
    assert np.allclose(plain.points, near.points, atol=1e-6)
    assert np.allclose(plain.normals, near.normals, atol=1e-6)


@pytest.mark.parametrize("name", MADE)
def test_every_head_keeps_its_two_sides_alike_and_its_crown(name):
    mesh, base = head_mesh(name), head_mesh(HEADS[name].base)
    top = base.points[:, 1] > 1.2
    assert np.abs(mesh.points[top] - base.points[top]).max() < 0.08
    left, right = (mesh.marks[f"iris {side}"] for side in (0, 1))
    assert left[0] == pytest.approx(-right[0], abs=0.03)
    assert left[1:3] == pytest.approx(right[1:3], abs=0.01)
    assert np.allclose(np.linalg.norm(mesh.normals, axis=1), 1, atol=1e-6)


@pytest.mark.parametrize("name", MADE)
def test_every_chin_is_free_of_dents(name):
    wide = outline(name)
    assert (np.diff(wide) > -0.12).all(), wide.round(2)


def test_the_numbers_do_what_they_say():
    base = head_mesh("soft")
    square, long, beak = (
        head_mesh(HeadShape(**k)) for k in ({"jaw": 1}, {"length": 1}, {"nose_out": 1})
    )
    jaw = (abs(base.points[:, 1] + 0.86) < 0.1) & (base.points[:, 0] > 0.5)
    assert (square.points[jaw, 0] > base.points[jaw, 0] + 0.03).all()
    assert long.points[:, 1].min() < base.points[:, 1].min() - 0.1
    assert beak.points[:, 2].max() > base.points[:, 2].max() + 0.08


def test_a_design_takes_a_head_of_your_own():
    own = HEADS["fox"].but(length=0.5)
    hero = Character(Design(head=own, hair_style="none"))
    hero.prepare(styles.MODERN)
    assert hero.sculpted and hero.solid.base == "sharp"
    with pytest.raises(ValueError, match="unknown head"):
        Design(head="potato")


@pytest.mark.parametrize("name", MADE)
def test_every_head_has_a_face_of_the_same_name(name):
    assert FACES[name].head == name
    assert Design(face=name).settled().head == name


def test_a_short_face_sits_lower_on_its_neck():
    def height(name):
        hero = Character(Design(head=name))
        hero.prepare(styles.MODERN)
        return hero.head.pos[1]

    assert height("child") < height("soft") == height("stoic")


def test_eyes_do_not_roll_up_in_a_blink_and_close_to_a_thin_line():
    def eye(**pose):
        hero = Character(Design(face="child", hair_style="none")).turn_to(10)
        hero.set(gaze_y=0.7, **pose).prepare(styles.MODERN)
        return hero

    def level(hero):
        return np.mean([y for _, y in hero._marks["iris"][-1]])

    assert level(eye(blink=0.5)) < level(eye()) - 0.05
    closed = []
    draw = Character._closed_eye
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Character, "_closed_eye", lambda *a: closed.append(draw(*a)) or closed[-1])
        eye(blink=1)
        eye(eye_open=0, eye_smile=1)
    assert len(closed) == 4
    for shape in closed:
        x0, y0, x1, y1 = shape.path.bounds()
        assert x1 - x0 > 0.3 and y1 - y0 < 0.16
