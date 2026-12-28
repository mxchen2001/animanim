import math

import numpy as np
import pytest

from animanim.geometry import Corner, Path
from animanim.solid import Solid, View, join

# A ball of radius 1 that is twice as deep at the front.
RIM = [(math.sin(a), math.cos(a)) for a in np.linspace(0, math.pi, 13)]
EGG = Solid(RIM, [(2 * x, y) for x, y in RIM], [(-x, y) for x, y in RIM])


@pytest.mark.parametrize("yaw, left, right", [(0, -1, 1), (90, -1, 2), (180, -1, 1), (-90, -2, 1)])
def test_outline_follows_the_side_facing_us(yaw, left, right):
    xs = [x for x, _ in EGG.outline(View(math.radians(yaw)))]
    # The middle of the deep half moves forwards, so its widest point sits a little inside.
    assert min(xs) == pytest.approx(left, abs=0.03) and max(xs) == pytest.approx(right, abs=0.03)


def test_points_from_the_front_are_unchanged_when_facing_forwards():
    points = [(0.3, 0.2), Corner(-0.5, -0.4)]
    wrapped = EGG.wrap(points, View())
    np.testing.assert_allclose(wrapped, points, atol=1e-3)
    assert isinstance(wrapped[1], Corner)


def test_points_out_of_sight_stop_at_the_edge():
    view = View(math.radians(90))
    ((near, _), (far, _)) = EGG.wrap([(-0.5, 0), (0.5, 0)], view)
    assert EGG.seen([(-0.5, 0)], view) == 1 and EGG.seen([(0.5, 0)], view) == 0
    assert far == pytest.approx(max(x for x, _ in EGG.outline(view)), abs=0.03)
    assert near < far


def test_join_covers_both_shapes():
    both = join([Path.rect(2, 1), Path([Path.rect(2, 1).curves[0] + (1.5, 0)], [True])])
    assert len(both.curves) == 1
    np.testing.assert_allclose(both.bounds(), (-1, -0.5, 2.5, 0.5), atol=1e-2)
