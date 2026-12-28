import av
import numpy as np
import pytest

from animanim import (
    RIGHT,
    Camera,
    Circle,
    Config,
    Flash,
    FocusLines,
    Image,
    Petals,
    Rect,
    Scene,
    Shake,
    Shape,
    Sky,
    Subtitle,
    Text,
)
from animanim.cli import main


def pixel(picture, x, y):
    return tuple(int(v) for v in picture[y, x, :3])


def test_origin_is_the_centre_and_y_points_up(scene):
    scene.background = "black"
    scene.add(Rect(1, 1, fill="#ff0000").place(0, 3))
    picture = scene.snapshot()
    assert pixel(picture, 80, 11) == (255, 0, 0)
    assert pixel(picture, 80, 45) == (0, 0, 0)


def test_z_order_and_clipping(scene):
    scene.background = "black"
    shadow = Rect(20, 20, fill="#0000ff")
    scene.add(Circle(1, z=1, fill="#ff0000"), Circle(2, shadow, fill="#00ff00", clip=True))
    picture = scene.snapshot()
    assert pixel(picture, 80, 45) == (255, 0, 0)
    assert pixel(picture, 80 + 17, 45) == (0, 0, 255)
    assert pixel(picture, 80 + 30, 45) == (0, 0, 0)


def test_parallax(config):
    camera = Camera(config).place(2, 0)
    camera.zoom_to(2)
    near, far, fixed = (camera.view(p) @ [2, 0, 1] for p in (1, 0.5, 0))
    assert near[0] == pytest.approx(80)
    assert near[0] < far[0] < fixed[0]
    assert fixed[0] == pytest.approx(80 + 2 * config.pixels_per_unit)


def test_shake_settles_and_leaves_a_pan_alone(scene):
    scene.play(Shake(scene.camera), scene.camera.animate.shift(RIGHT))
    np.testing.assert_allclose(scene.camera.pos, (1, 0))
    np.testing.assert_allclose(scene.camera.shake, 0)
    assert scene.cels == []


def test_flash_cleans_up(scene):
    scene.play(Flash())
    assert scene.cels == []


class Moving(Scene):
    background = "black"

    def construct(self):
        self.add(Sky(["#202020", "#404040"]), Circle(0.5, z=5, fill="#00ff00").place(-3, 0))
        self.play(Rect(1, 1, fill="#ff0000").animate.shift(RIGHT * 4), run_time=0.5)
        self.wait(0.5)


def test_render_writes_a_playable_video(config):
    path = Moving(config).render()
    assert path.is_relative_to(config.media_dir)
    assert [p.name for p in path.parent.iterdir()] == ["Moving.mp4"]
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        assert stream.average_rate == 24
        frames = [f.to_ndarray(format="rgb24") for f in video.decode(stream)]
    assert len(frames) == 24
    assert frames[0].shape == (90, 160, 3)
    red = [np.argwhere((f[..., 0] > 200) & (f[..., 1] < 80))[:, 1].mean() for f in frames]
    assert red[0] < 85 and red[-1] == pytest.approx(80 + 4 * 11.25, abs=1)


def test_reusing_still_cels_gives_the_same_picture_as_drawing_everything(config):
    reused = []

    class Checked(Moving):
        def _draw(self, moving, frame):
            reused.append(self._still is not None)
            super()._draw(moving, frame)
            fast, still = self._pixels.copy(), self._still
            self._still = None
            super()._draw({id(cel) for cel in self.cels}, frame)
            np.testing.assert_array_equal(self._pixels, fast)
            self._still = still

    Checked(config).render()
    assert sum(reused) > 3


def test_failed_render_leaves_no_file(config):
    class Broken(Scene):
        def construct(self):
            self.wait(0.1)
            raise RuntimeError("oops")

    with pytest.raises(RuntimeError, match="oops"):
        Broken(config).render()
    assert not list(config.media_dir.rglob("*.mp4"))


def test_effects_and_text_draw_something(config):
    for cel in (FocusLines(), Petals(), Subtitle("Hello"), Text("two\nlines")):
        scene = Scene(config)
        blank = scene.snapshot()
        scene.add(cel)
        assert (scene.snapshot() != blank).any(), type(cel).__name__


def test_text_is_centred_and_wide_enough():
    left, _, right, _ = Text("animanim", size=1).bounds()
    assert left == pytest.approx(-right, abs=0.15)
    assert 3 < right - left < 8


def test_image_can_be_shown_and_animated(scene, config):
    path = Moving(config).render_still()
    picture = Image(path, height=4)
    scene.play(picture.animate.shift(RIGHT))
    left, bottom, right, top = picture.bounds()
    assert top - bottom == pytest.approx(4)
    assert (left + right) / 2 == pytest.approx(1)
    with pytest.raises(FileNotFoundError):
        Image("missing.png")


def test_config_and_colour_checks():
    with pytest.raises(ValueError, match="even"):
        Config(101, 100)
    with pytest.raises(ValueError, match="unknown colour 'blurple'"):
        Rect(fill="blurple")
    with pytest.raises(ValueError, match="unknown taper"):
        Shape(Rect().path, taper="middle")


def test_command_line(tmp_path, capsys):
    source = tmp_path / "film.py"
    source.write_text(
        "from animanim import *\n"
        "class One(Scene):\n"
        "    def construct(self):\n"
        "        self.play(FadeIn(Circle(fill='red')), run_time=0.2)\n"
    )
    out = tmp_path / "one.png"
    assert main([str(source), "One", "-q", "l", "-s", "-o", str(out)]) == 0
    assert out.stat().st_size > 0
    assert str(out) in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main([str(source), "Two"])
    assert "Found: One" in capsys.readouterr().err
