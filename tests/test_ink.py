import numpy as np
import pytest

from animanim.geometry import sample_curves
from animanim.ink import outline, strokes, tidy


def line(*points, count=60):
    points = np.array(points, dtype=float)
    at = np.linspace(0, len(points) - 1, count)
    return np.stack([np.interp(at, range(len(points)), points[:, i]) for i in (0, 1)], axis=1)


def test_a_square_becomes_four_strokes_that_meet_at_its_corners():
    square = line((0, 0), (1, 0), (1, 1), (0, 1), (0, 0), count=400)[:-1]
    found = strokes(square, True, 0.01)
    assert len(found) == 4
    corners = np.array([c[0, 0] for c in found])
    assert np.abs(corners - corners.round()).max() < 0.02


def test_a_bumpy_circle_is_one_smooth_stroke_near_it():
    a = np.linspace(0, 2 * np.pi, 500, endpoint=False)
    r = 1 + 0.004 * np.sin(40 * a)
    found = strokes(np.stack([r * np.cos(a), r * np.sin(a)], axis=1), True, 0.02)
    assert len(found) == 1 and len(found[0]) < 12
    points, _ = sample_curves(found[0], 20)
    assert np.abs(np.hypot(*points.T) - 1).max() < 0.03
    assert np.allclose(found[0][0, 0], found[0][-1, 3])


def test_an_outline_has_one_area_and_its_strokes():
    square = line((0, 0), (1, 0), (1, 1), (0, 1), (0, 0), count=400)[:-1]
    area, lines = outline([square], 0.01)
    assert area.closed == [True] and lines.closed == [False] * 4


def test_dashes_in_a_row_are_joined():
    dashes = [line((x, 0), (x + 0.3, 0.02)) for x in (0, 0.4, 0.8)]
    joined = tidy([d if i % 2 else d[::-1] for i, d in enumerate(dashes)], 0.5)
    assert len(joined) == 1
    assert np.ptp(joined[0][:, 0]) == pytest.approx(1.1, abs=0.02)


def test_short_and_doubled_lines_are_left_out():
    lines = [line((0, 0), (2, 0)), line((0.2, 0.02), (1.5, 0.02)), line((0, 1), (0.1, 1))]
    assert len(tidy(lines, 0.3)) == 1


def test_lines_that_cross_or_turn_away_are_not_joined():
    assert len(tidy([line((0, 0), (1, 0)), line((1.05, 0), (1.05, 1))], 0.3)) == 2
