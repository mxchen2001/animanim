import json

import av
import numpy as np
import pytest

from animanim import Character, Circle, Config, Design, Gradient, Image, Rect, Scene, Wait
from animanim.cli import main
from animanim.guides import GUIDES, GuideVideo, export, prompt, sheet

SMALL = Config(320, 180, fps=12)


class Shot(Scene):
    background = "#4060a0"

    def construct(self):
        self.add(Rect(30, 2, fill="#808080", z=-50).place(0, -3))
        who = Character(Design(head="drawn")).scale(0.7)
        self.add(who)
        self.play(who.animate(run_time=0.5).turn_to(30).shift((1, 0)), Wait(0.5))
        self.wait(0.25)


def frames(path):
    with av.open(str(path)) as video:
        return np.stack([f.to_ndarray(format="rgb24") for f in video.decode(video=0)]).astype(int)


def picture(scene, kind, tmp_path):
    guide = GuideVideo(kind, tmp_path / "guide.mp4", scene.config)
    guide.draw(scene, 0)
    guide.writer.abort()
    return guide.pixels[..., :3].astype(int)


def test_the_guides_line_up_with_the_shot(tmp_path):
    files = export(Shot, tmp_path, SMALL)
    videos = {kind: frames(files[kind]) for kind in ("color", *GUIDES)}
    assert {len(v) for v in videos.values()} == {9}
    paper = videos["color"][0, 5, 5]
    for color_, depth in zip(videos["color"], videos["depth"], strict=True):
        drawn = np.abs(color_ - paper).max(axis=-1) > 40
        assert (drawn != (depth.max(axis=-1) > 40)).mean() < 0.03
    assert np.ptp(videos["lines"], axis=-1).max() < 12  # No colour.


def test_the_notes_say_where_everyone_is(tmp_path):
    files = export(Shot, tmp_path, SMALL)
    shot = json.loads(files["shot"].read_text())
    first, last = shot["frames"][0]["characters"][0], shot["frames"][-1]["characters"][0]
    assert len(shot["frames"]) == 9 and shot["seconds"] == 0.75
    assert last["yaw"] == 30 and first["yaw"] < 30
    assert last["at"] == [160 + round(180 / 8), 90]
    assert shot["characters"][0]["head"] == "drawn"
    assert files["character-1"].is_file()


def test_the_prompt_comes_from_the_scene_and_the_design():
    class Quiet(Shot):
        """A girl waits
        for the rain."""

    text = prompt(Quiet, [Design(hair="#4a5fa8", hair_style="long")])
    assert "A girl waits for the rain." in text
    assert "long #4a5fa8 hair" in text
    assert "None" not in text


def test_depth_is_lighter_for_what_is_nearer(tmp_path):
    scene = Scene(SMALL)
    scene.add(Rect(4, 9, fill="red", z=-80).place(-4, 0), Rect(4, 9, fill="red", z=10).place(4, 0))
    row = picture(scene, "depth", tmp_path)[90, :, 0]
    assert 0 == row[160] < row[70] < row[250]


def test_a_glow_does_not_hide_what_is_behind_it(tmp_path):
    glow = Gradient(["#ffffffff", "#ffffff00"], (0, 0), (2, 0), radial=True)
    scene = Scene(SMALL)
    scene.add(Circle(2, fill=glow, stroke=None))
    assert picture(scene, "depth", tmp_path).max() == 0


def test_light_that_is_added_does_not_change_the_depth(tmp_path):
    tones = []
    for blend in ("normal", "add"):
        scene = Scene(SMALL)
        scene.add(Rect(30, 9, fill="red", z=-60), Circle(2, fill="white", z=-50, blend=blend))
        tones.append(picture(scene, "depth", tmp_path)[90, 160, 0])
    assert tones[0] == tones[1]


def test_a_picture_is_one_tone(tmp_path):
    file = sheet(Design(head="drawn"), tmp_path / "sheet.png")
    scene = Scene(SMALL)
    scene.add(Image(file, height=4))
    assert set(np.unique(picture(scene, "depth", tmp_path)[60:120, 100:220])) == {128}
    assert picture(scene, "lines", tmp_path).min() == 255


def test_a_scene_that_fails_leaves_no_half_made_guides(tmp_path):
    class Broken(Shot):
        def construct(self):
            super().construct()
            raise RuntimeError("stop")

    with pytest.raises(RuntimeError):
        export(Broken, tmp_path, SMALL)
    assert not list(tmp_path.glob("*.mp4"))


def test_guides_from_the_command_line(tmp_path, capsys):
    source = tmp_path / "shot.py"
    source.write_text(
        "from animanim import *\n"
        "class Dot(Scene):\n"
        "    def construct(self):\n"
        "        self.add(Circle(1))\n"
        "        self.wait(0.2)\n"
    )
    assert main([str(source), "-q", "l", "--guides", str(tmp_path / "out")]) == 0
    names = {p.name for p in (tmp_path / "out").iterdir()}
    assert names == {"color.mp4", "flat.mp4", "lines.mp4", "depth.mp4", "shot.json", "prompt.txt"}
    assert "depth.mp4" in capsys.readouterr().out
