import json

import numpy as np
import pytest

from animanim import (
    Character,
    Circle,
    Config,
    Design,
    Face,
    Gradient,
    Image,
    Palette,
    Rect,
    Scene,
    Shape,
    Sky,
    Style,
    Subtitle,
    color,
    styles,
)
from animanim.cli import main

NAMES = list(styles.STYLES)


def picture(config, style, *cels, frame=0):
    scene = Scene(config)
    scene.background, scene.style, scene.frame = "white", style, frame
    scene.add(*cels)
    return scene.snapshot()


def test_every_preset_looks_different(config):
    looks = {picture(config, name, Sky(), Character()).tobytes() for name in NAMES}
    assert len(looks) == len(NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_presets_survive_a_file(name, tmp_path):
    style = styles.STYLES[name]
    assert Style.load(style.save(tmp_path / "style.json")) == style


def test_a_file_can_change_a_preset(tmp_path):
    file = tmp_path / "mine.json"
    file.write_text(json.dumps({"base": "retro", "line": {"width": 0.5}, "on": 3}))
    mine = Style.load(file)
    assert mine.line.width == 0.5 and mine.on == 3
    assert mine.line.color == styles.RETRO.line.color and mine.finish == styles.RETRO.finish


def test_mistakes_in_a_style_are_explained():
    with pytest.raises(ValueError, match="Known: modern, retro"):
        Circle(style="cubism")
    with pytest.raises(ValueError, match="Line has no thickness"):
        styles.MANGA.but(line={"thickness": 2})
    with pytest.raises(ValueError, match="unknown shading"):
        Style().but(shading={"kind": "fuzzy"})


def test_palette():
    red = color("#c03020")
    grey = Palette(saturation=0).apply(red)
    assert np.ptp(grey[:3]) < 1e-9 and grey[3] == 1
    limited = Palette(limit=("#ff0000", "#0000ff"))
    np.testing.assert_allclose(limited.apply(red), color("#ff0000"))
    bands = limited.paint(Gradient(["red", "blue"], (0, 0), (1, 0)))
    assert len(np.unique(bands.colors, axis=0)) == 2
    assert Palette().apply(red) is red


def test_manga_is_black_and_white(config):
    look = picture(config, "manga", Sky(), Character())
    assert np.ptp(look[..., :3].astype(int), axis=-1).max() == 0


def test_shading_kinds_and_roles(config):
    def draw(kind):
        shadow = Rect(6, 3, fill="#888888", role="shade").shift((0, -1.5))
        style = Style().but(shading={"kind": kind})
        return picture(config, style, Circle(3, shadow, fill="#ffcccc", clip=True))

    kinds = ("cel", "soft", "hatch", "dots", "none")
    assert len({draw(kind).tobytes() for kind in kinds}) == len(kinds)
    assert tuple(draw("none")[60, 80, :3]) == (255, 204, 204)


def test_outlines_and_scenery_lines(config):
    box = Rect(4, 4, fill="#ff0000", stroke="#0000ff", stroke_width=0.5)
    hill = Rect(4, 4, fill="#ff0000", stroke="#0000ff", stroke_width=0.5, inked="scenery")

    def has_blue(cel, **line):
        look = picture(config, Style().but(line=line), cel)
        return bool(((look[..., 2] > 200) & (look[..., 0] < 50)).any())

    assert has_blue(box) and not has_blue(box, outlines=False)
    assert not has_blue(hill) and has_blue(hill, scenery=True)


def test_one_cel_can_have_its_own_style(config):
    ball, box = Circle(fill="#ff0000").shift((-3, 0)), Rect(2, 2, fill="#ff0000").shift((3, 0))
    ball.style = styles.MANGA
    look = picture(config, "modern", ball, box)
    left, right = look[45, 80 - 34], look[45, 80 + 34]
    assert left[0] == left[1] and right[0] == 255 and right[1] == 0


def test_subtitles_stay_readable_in_any_style(config):
    plain = Style().but(palette={"brightness": -1})
    assert picture(config, plain, Subtitle("Hello")).max(axis=-1)[70:, :].max() == 255


def test_face_proportions_come_from_the_design_first():
    hero = Character(Design(hair_style="short"), style="chibi")
    normal = Character(Design(hair_style="short", face=Face()), style="chibi")
    assert np.ptp([hero.bounds()[1], normal.bounds()[1]]) < 0.01
    assert hero.bounds()[3] > normal.bounds()[3] + 0.5


def test_boiling_lines_move_while_nothing_else_does(config):
    style = styles.SKETCH.but(line={"boil": 4})
    first, held, redrawn = (
        picture(config, style, Circle(stroke="ink"), frame=f).tobytes() for f in (0, 3, 4)
    )
    assert first == held != redrawn


@pytest.mark.parametrize("name", ["sketch", "retro"])
def test_a_still_wait_keeps_boiling_and_grain_alive(config, name):
    drawn = []

    class Still(Scene):
        style = name

        def construct(self):
            self.add(Circle(fill="red", stroke="ink"))
            self.wait(0.5)

        def _draw(self, moving, frame):
            super()._draw(moving, frame)
            drawn.append(self._pixels.tobytes())

    Still(config).render()
    assert len(drawn) == len(set(drawn)) == 12 // (4 if name == "sketch" else 2)


def test_style_sets_the_timing_unless_the_scene_does(config):
    scene = Scene(config)
    scene.style = "sketch"
    assert scene.drawing_hold == 4
    scene.on = 1
    assert scene.drawing_hold == 1


def test_style_can_change_between_plays(config):
    looks = []

    class Reel(Scene):
        def construct(self):
            ball = Circle(fill="red")
            for self.style in ("modern", "manga"):
                self.play(ball.animate.shift((0.1, 0)), run_time=0.1)
                looks.append(self._pixels.copy())

    Reel(config).render()
    assert looks[0][45, 80, 0] > looks[0][45, 80, 1]
    assert looks[1][45, 80, 0] == looks[1][45, 80, 1]


def test_pictures_are_graded_too(config, tmp_path):
    file = tmp_path / "red.png"
    source = Scene(Config(160, 90))
    source.background = "#ff0000"
    source.construct = lambda: None
    source.render_still(file)
    pixel = picture(config, Style().but(palette={"saturation": 0}), Image(file))[45, 80]
    assert pixel[0] == pixel[1] == pixel[2]


def test_unknown_roles_are_explained():
    with pytest.raises(ValueError, match="unknown role"):
        Shape(Rect().path, role="glitter")
    with pytest.raises(ValueError, match="for inked"):
        Shape(Rect().path, inked="maybe")


def test_style_from_the_command_line(tmp_path, capsys):
    source = tmp_path / "film.py"
    source.write_text(
        "from animanim import *\n"
        "class One(Scene):\n"
        "    def construct(self):\n"
        "        self.add(Circle(fill='red'))\n"
    )
    mine = styles.POSTER.save(tmp_path / "mine.json")
    outputs = []
    for style in ("manga", str(mine)):
        out = tmp_path / f"{len(outputs)}.png"
        main([str(source), "-q", "l", "-s", "--style", style, "-o", str(out)])
        outputs.append(out.read_bytes())
    assert outputs[0] != outputs[1]
    with pytest.raises(SystemExit):
        main([str(source), "--style", "cubism"])
    assert "unknown style 'cubism'" in capsys.readouterr().err


def test_scenery_can_have_its_own_palette(config):
    style = Style().but(scenery={"ramp": ("#000000", "#ff0000")})
    assert style.scenery == Palette(ramp=("#000000", "#ff0000"))
    assert Style.from_dict(style.to_dict()) == style
    disc = Rect(4, 4, fill="#80c0ff", stroke=None)
    sky = picture(config, style, Sky(), disc)
    assert sky[2, 2, 1] < 10 and sky[2, 2, 0] > 20  # The sky is red.
    np.testing.assert_allclose(sky[45, 80, :3], (0x80, 0xC0, 0xFF), atol=2)


def test_gaps_break_outlines(config):
    disc = Circle(3, fill=None, stroke="black", stroke_width=0.1)
    whole = picture(config, Style(), disc)
    broken = picture(config, Style().but(line={"gaps": 1}), disc)
    assert broken[..., 0].astype(int).sum() > whole[..., 0].astype(int).sum()
