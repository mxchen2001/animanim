import csv

import numpy as np
import pytest

from animanim import (
    STAGES,
    Character,
    City,
    Config,
    Design,
    Scene,
    Sky,
    produce,
    styles,
)
from animanim.cli import main
from animanim.geometry import Path
from animanim.pen import CONTOUR, FLICK, hatching
from animanim.tresses import CUTS, FRINGES

SMALL = Config(240, 136, fps=6)
INKED = Design(head="inked", hair="#222222", outfit="shirt")


class Shot(Scene):
    def construct(self):
        hero = Character(INKED)
        self.add(Sky(), City(), hero)
        self.play(hero.animate(run_time=0.5).turn_to(30))
        self.wait(0.5)


def picture(style="ink", stage="final", **pose):
    scene = Scene(SMALL)
    scene.style, scene.background, scene.stage = style, "#ffffff", stage
    scene.add(Character(INKED).set(**pose))
    return scene.snapshot()[..., :3].astype(int)


def test_a_pen_line_is_thin_at_its_ends():
    at = np.linspace(0, 1, 11)
    assert FLICK(at)[-1] == 0 and FLICK(at)[2] > 0.8
    assert 0 < CONTOUR(at)[0] < 0.5 < CONTOUR(at)[5]


def test_hatching_stays_inside_its_area():
    area = Path.ellipse(2, 1)
    lines = hatching(area, 40, 0.1, 0.02, fade=0.4).children
    assert len(lines) > 10
    points = np.concatenate([line.path.curves[0][:, [0, 3]].reshape(-1, 2) for line in lines])
    assert ((points[:, 0] / 1) ** 2 + (points[:, 1] / 0.5) ** 2 < 1.02).all()


def test_ink_is_only_black_and_white():
    frame = picture()
    grey = ((frame > 60) & (frame < 195)).any(axis=-1).mean()
    assert grey < 0.16  # The soft edges of the lines.
    assert (frame.mean(axis=-1) < 40).mean() > 0.015  # The hair is solid black.


@pytest.mark.parametrize("name", styles.STYLES)
def test_an_inked_character_works_in_every_style(name):
    assert picture(name).std() > 5


@pytest.mark.parametrize("hair", CUTS)
def test_every_haircut_covers_the_crown(hair):
    for yaw in (0, 60, 180):
        hero = Character(INKED.but(hair_style=hair)).turn_to(yaw)
        scene = Scene(SMALL)
        scene.style, scene.background = "ink", "#ffffff"
        scene.add(hero)
        frame = scene.snapshot()[..., :3].mean(axis=-1)
        top = int(np.argmax(frame[:, 120] < 200))
        assert 40 < top < 70 and frame[top + 1 : top + 4, 120].max() < 90


def test_every_fringe_of_another_head_can_be_inked():
    for fringe in [*FRINGES, "bob", "long"]:
        assert Character(INKED.but(fringe=fringe))._haircut()[1]


def test_a_drawing_changes_little_when_the_head_turns_a_little():
    for yaw in (-60, -20, 0, 35):
        one, two = picture(yaw=yaw), picture(yaw=yaw + 1)
        assert (np.abs(one - two).max(axis=-1) > 128).mean() < 0.03


def test_the_stages_differ_and_only_the_key_drawing_marks_shadows():
    frames = {stage: picture("modern", stage) for stage in STAGES}
    for a, b in zip(STAGES, STAGES[1:], strict=False):
        assert np.abs(frames[a] - frames[b]).mean() > 1
    red = frames["genga"][..., 0] - frames["genga"][..., 2]
    assert red.max() > 60 and red.min() < -25


def test_an_unknown_stage_is_refused():
    with pytest.raises(ValueError, match="unknown stage"):
        picture(stage="cel")


def test_a_production_has_every_stage_and_a_timing_sheet(tmp_path):
    files = produce(Shot, tmp_path, SMALL)
    assert [*files] == [*STAGES, "timing"]
    assert all(path.stat().st_size for path in files.values())
    with files["timing"].open() as file:
        rows = list(csv.DictReader(file))
    drawings = [int(row["character 1"]) for row in rows]
    assert len(rows) == 6 and drawings == sorted(drawings) and drawings[-1] == drawings[-3] > 1


def test_the_command_line_shows_a_stage(tmp_path):
    file = tmp_path / "shot.py"
    file.write_text("from animanim import *\nclass One(Scene):\n    def construct(self):\n"
                    "        self.add(Circle(1, fill='red'))\n")  # fmt: skip
    out = tmp_path / "one.png"
    assert main([str(file), "-q", "l", "-s", "--stage", "genga", "-o", str(out)]) == 0
    assert out.stat().st_size
    assert main([str(file), "-q", "l", "-s", "--studio", str(tmp_path / "all")]) == 0
    assert len(list((tmp_path / "all").glob("*.png"))) == len(STAGES)
