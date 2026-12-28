import json
import sys
from pathlib import Path

import numpy as np
import pytest

from animanim import Character, Config, Design, Prompt, Scene, styles
from animanim.cli import main

TOOLS = Path(__file__).parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import compare_prompts  # noqa: E402

SMALL = Config(160, 160)


def drawn(design, yaw=0, style=styles.MODERN):
    scene = Scene(SMALL)
    scene.style, scene.background = style, "#ffffff"
    scene.add(Character(design).turn_to(yaw).scale(2).place(0, -0.2))
    return np.asarray(scene.snapshot())[..., :3].astype(int)


def test_a_description_becomes_a_design():
    prompt = Prompt("A shy girl with short messy red hair, blunt bangs and round green eyes")
    assert (prompt.design.hair_style, prompt.design.fringe) == ("messy", "straight")
    assert prompt.design.eye_shape == "round"
    assert prompt.expression == "shy"
    assert not prompt.unknown


def test_a_colour_belongs_to_the_thing_after_it():
    prompt = Prompt("silver hair with red tips, a gold headband and blue eyes, white background")
    colors = [prompt.design.hair, prompt.design.tips, prompt.design.headband, prompt.design.eyes]
    assert len(set(colors)) == 4
    assert prompt.backdrop == "#ffffff"
    dark, plain = Prompt("dark red hair").design.hair, Prompt("red hair").design.hair
    assert int(dark[1:3], 16) < int(plain[1:3], 16)


def test_two_colours_of_one_thing_are_mixed():
    red, orange = Prompt("red hair").design.hair, Prompt("orange hair").design.hair
    both = Prompt("red and orange hair").design.hair
    assert int(red[3:5], 16) < int(both[3:5], 16) < int(orange[3:5], 16)


def test_ears_take_the_colour_of_the_hair_unless_they_have_their_own():
    assert Prompt("cat ears, pink hair").design.animal_ears == Prompt("pink hair").design.hair
    assert (
        Prompt("black cat ears, pink hair").design.animal_ears == Prompt("black hair").design.hair
    )
    assert Prompt("pink hair").design.animal_ears is None


@pytest.mark.parametrize(
    ("words", "yaw"),
    [("facing front", 0), ("turned left", -30), ("40 degrees to the right", 40), ("profile", 90)],
)
def test_words_turn_the_character(words, yaw):
    assert Prompt(f"a girl, {words}").yaw == yaw


def test_words_without_a_meaning_are_listed():
    assert Prompt("a girl with a flumph and blue eyes").unknown == ["flumph"]


def test_the_same_prompt_gives_the_same_picture():
    text = "a happy girl with long blue hair, at dusk on a rooftop, theatrical"
    first, second = (np.asarray(Prompt(text).scene(SMALL).snapshot()) for _ in range(2))
    assert (first == second).all()


@pytest.mark.parametrize("place", ["at night in a city", "in a meadow in spring", "at sunset"])
def test_places_bring_scenery(place):
    prompt = Prompt(f"a girl {place}")
    assert prompt.surroundings() and not prompt.unknown


def test_the_command_line_draws_a_prompt(tmp_path, capsys):
    out = tmp_path / "girl.png"
    assert main(["--prompt", "a girl with a flumph", "-s", "-q", "l", "-o", str(out)]) == 0
    assert out.exists() and "flumph" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main([])


@pytest.mark.parametrize("head", ["soft", "drawn"])
@pytest.mark.parametrize("yaw", [0, 40])
@pytest.mark.parametrize("extra", ["headband", "animal_ears", "glasses", "earrings", "tips"])
def test_extras_show(extra, yaw, head):
    # Short hair leaves the ears bare on a sculpted head, and tied hair on a drawn one.
    hair = "tied" if head == "drawn" else "short"
    plain = Design(head=head, hair_style=hair, ahoge=False)
    changed = np.abs(drawn(plain, yaw) - drawn(plain.but(**{extra: "#20c040"}), yaw)).max(axis=2)
    assert (changed > 30).sum() > (3 if extra == "earrings" else 60)


def test_a_headband_and_glasses_are_out_of_sight_from_behind():
    plain = Design(ahoge=False)
    worn = plain.but(headband="#20c040", glasses="#20c040")
    assert np.abs(drawn(plain, 180) - drawn(worn, 180)).max() == 0


def test_short_hair_with_another_fringe_has_no_long_locks():
    """They used to hang beside the neck, and single hairs of the other style around them."""
    short = drawn(Design(hair_style="short", ahoge=False))
    other = drawn(Design(hair_style="short", fringe="straight", ahoge=False))
    beside = (slice(105, 140), np.r_[0:50, 110:160])
    assert (np.abs(short - other).max(axis=2)[beside] > 40).sum() < 12


def test_the_score_knows_a_picture_from_another():
    marks = compare_prompts.views()
    looks = []
    for text, name in (("long black hair, red eyes", "lucy"), ("silver bob, blue eyes", "icecat")):
        picture, placed = compare_prompts.draw(Prompt(text), marks[name], 256)
        looks.append(compare_prompts.Look(picture, placed))
    same, other = (compare_prompts.compare(looks[0], look)[0]["total"] for look in looks)
    assert same == pytest.approx(100) and other < 70


def test_every_reference_has_a_prompt_that_is_understood():
    items = json.loads((TOOLS / "prompt_references.json").read_text())["references"]
    assert {item["name"] for item in items} <= compare_prompts.views().keys()
    for item in items:
        assert len(Prompt(item["prompt"]).unknown) <= 2, item["name"]
