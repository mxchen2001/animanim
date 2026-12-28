import numpy as np
import pytest

from animanim import (
    LEFT,
    RIGHT,
    UP,
    Animation,
    Circle,
    Draw,
    FadeIn,
    FadeOut,
    Gradient,
    Group,
    Morph,
    PopIn,
    Rect,
    Sequence,
    Text,
    Together,
    Wait,
    color,
    linear,
)


class Record(Animation):
    """Keeps every alpha it is given."""

    def setup(self):
        self.alphas = []

    def interpolate(self, alpha):
        self.alphas.append(alpha)


def test_animate_reaches_its_target_and_adds_the_cel(scene):
    ball = Circle()
    scene.play(ball.animate.shift(RIGHT * 2).set_fill("red"))
    np.testing.assert_allclose(ball.pos, (2, 0))
    np.testing.assert_allclose(ball.fill, color("red"))
    assert scene.cels == [ball]
    assert scene.time == 1


def test_animations_of_different_attributes_do_not_clash(scene):
    ball = Circle()
    scene.play(ball.animate.shift(RIGHT), ball.animate.rotate(1), FadeIn(ball))
    np.testing.assert_allclose(ball.pos, (1, 0))
    assert ball.rotation == 1 and ball.opacity == 1


def test_animating_a_child_keeps_its_group(scene):
    ball = Circle()
    group = Group(ball, Rect())
    scene.play(ball.animate.move_to((3, 3)), group.animate.set_opacity(0.5))
    assert scene.cels == [group]
    assert ball.parent is group
    np.testing.assert_allclose(ball.center, (3, 3), atol=1e-6)


def test_drawings_are_held_on_twos(scene):
    record = Record(Circle(), rate_func=linear)
    scene.play(record, run_time=0.25)
    # Six frames, so three drawings, after the pose at the start.
    assert sorted(set(record.alphas)) == pytest.approx([0, 1 / 3, 2 / 3, 1])
    smoother = Record(Circle(), rate_func=linear, on=1)
    scene.play(smoother, run_time=0.25)
    assert len(set(smoother.alphas)) == 7


def test_animations_end_exactly_when_the_length_does_not_divide_evenly(scene):
    short, long = Record(Circle(), run_time=0.3, on=3), Record(Circle(), run_time=0.7)
    scene.play(short, long)
    assert short.alphas[-1] == long.alphas[-1] == 1
    assert scene.frame == round(0.7 * 24)


def test_sequence_starts_each_animation_from_the_state_it_finds(scene):
    ball = Circle()
    scene.play(
        Sequence(ball.animate.shift(RIGHT), Wait(0.5), ball.animate.shift(RIGHT).scale(2), lag=0.1)
    )
    np.testing.assert_allclose(ball.pos, (2, 0))
    assert scene.time == pytest.approx(2.7, abs=1 / 24)


def test_later_animations_stay_hidden_until_their_turn(scene):
    first, second = Circle(), Rect()
    seen = []
    first.add_updater(lambda cel, dt: seen.append(second in scene.cels))
    scene.play(Together(FadeIn(first), FadeIn(second), lag=0.5))
    assert not seen[2] and seen[-1]


def test_together_can_be_retimed(scene):
    ball = Circle()
    scene.play(Sequence(ball.animate.shift(UP), ball.animate.shift(UP)), run_time=0.5)
    assert scene.time == 0.5
    np.testing.assert_allclose(ball.pos, (0, 2))


def test_fade_out_removes_the_cel_and_leaves_it_reusable(scene):
    ball = Circle()
    scene.add(ball)
    scene.play(FadeOut(ball, shift=LEFT, scale=0.5))
    assert scene.cels == []
    assert ball.opacity == 1
    np.testing.assert_allclose(ball.pos, (0, 0))


def test_draw_restores_the_original_style(scene):
    word = Text("Hi", fill="red")
    scene.play(Draw(word))
    np.testing.assert_allclose(word.fill, color("red"))
    assert word.stroke is None and word.drawn == 1


def test_morph_swaps_in_the_target(scene):
    ball, box = Circle(fill="red"), Rect(fill=None, stroke="blue")
    scene.play(Morph(ball, box))
    assert scene.cels == [box]
    np.testing.assert_allclose(ball.fill, color("red"))


def test_fill_can_change_between_colour_gradient_and_nothing(scene):
    ball = Circle(fill="red")
    sunset = Gradient(["orange", "purple"], (0, 1), (0, -1))
    scene.play(ball.animate.set_fill(sunset))
    scene.play(ball.animate.set_fill(None))
    assert ball.fill is None


def test_pop_in_starts_from_nothing(scene):
    ball = Circle()
    pop = PopIn(ball)
    pop.begin(scene)
    assert not ball.scaling.any()
    pop.finish()
    np.testing.assert_allclose(ball.scaling, 1)


def test_mistakes_have_clear_errors(scene):
    ball = Circle()
    with pytest.raises(AttributeError, match="no method 'shfit'"):
        ball.animate.shfit(RIGHT)
    with pytest.raises(TypeError, match="expected an animation"):
        scene.play(ball)
    with pytest.raises(TypeError, match="does not take speed"):
        scene.play(ball.animate.shift(UP), speed=2)
    with pytest.raises(ValueError, match="cannot add or remove"):
        scene.play(ball.animate.attach(Circle()))
    with pytest.raises(ValueError, match="cannot contain itself"):
        ball.attach(ball)
