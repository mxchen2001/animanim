import numpy as np
import pytest

from animanim import Circle, Corner, Group, Path, Rect
from animanim.geometry import align, sample_curves, subdivide


def test_smooth_passes_through_every_point():
    points = [(0, 0), (1, 2), (3, 1), (4, 4)]
    curves = Path.smooth(points).curves[0]
    np.testing.assert_allclose([*curves[:, 0], curves[-1, 3]], points)


def test_smooth_is_smooth_except_at_corners():
    curves = Path.smooth([(0, 0), (1, 1), (2, 0), Corner(3, 1), (4, 0)]).curves[0]

    def bend(i):
        arriving, leaving = curves[i - 1, 3] - curves[i - 1, 2], curves[i, 1] - curves[i, 0]
        return arriving @ leaving / (np.linalg.norm(arriving) * np.linalg.norm(leaving))

    assert bend(1) == pytest.approx(1) and bend(2) == pytest.approx(1)
    assert bend(3) < 0.9


def test_smooth_circle_is_round():
    angles = np.linspace(0, 2 * np.pi, 9)[:-1]
    path = Path.smooth(np.stack([np.cos(angles), np.sin(angles)], axis=1), closed=True)
    radii = np.linalg.norm(sample_curves(path.curves[0], 20)[0], axis=1)
    assert radii == pytest.approx(1, abs=0.01)


def test_subdivide_keeps_the_shape():
    curves = Path.ellipse(4, 2).curves[0]
    points = sample_curves(subdivide(curves, 11), 5)[0]
    np.testing.assert_allclose((points[:, 0] / 2) ** 2 + points[:, 1] ** 2, 1, atol=2e-3)


def test_align_handles_different_shapes():
    two = Path([Path.ellipse(1, 1).curves[0], Path.rect(1, 1).curves[0]], [True, True])
    a, b = align(Path.rect(1, 1, 0.2), two)
    half = a.blend(b, 0.5)
    assert len(half.curves) == 2
    assert half.bounds() is not None


def test_bounds_follow_transforms_and_nesting():
    box = Rect(2, 1).shift((1, 0))
    group = Group(box).scale(2).shift((0, 3))
    np.testing.assert_allclose(group.bounds(), (0, 2, 4, 4), atol=1e-6)
    np.testing.assert_allclose(box.center, (2, 3), atol=1e-6)


def test_placing_works_across_different_parents():
    ball = Circle(0.5)
    Group(ball).scale(3).rotate(0.7).shift((2, -1))
    ball.move_to((-1, 1))
    np.testing.assert_allclose(ball.center, (-1, 1), atol=1e-6)
    box = Rect(2, 2).next_to(ball, gap=0.5)
    assert box.bounds()[0] == pytest.approx(ball.bounds()[2] + 0.5)


def test_pivot_change_does_not_move_the_cel():
    box = Rect(2, 1).rotate(0.4).shift((1, 1))
    before = box.bounds()
    np.testing.assert_allclose(box.set_pivot(1, 0.5).bounds(), before, atol=1e-6)
