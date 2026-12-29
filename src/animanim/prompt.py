"""Turn a description in plain words into a character and a scene.

::

    animanim --prompt "a shy girl with long silver hair and red eyes, at dusk, looking left"

    look = Prompt("a boy with short messy blond hair, smiling")
    hero = look.character()

The words are looked up in the tables below, with no AI model involved, so the same prompt always
gives the same picture. ``Prompt.unknown`` lists the words that mean nothing to it.
"""

from __future__ import annotations

import re

from .cel import Light
from .character import Character, Design
from .color import mix_color
from .config import Config
from .faces import FACES
from .scene import Scene
from .scenery import City, Cloud, Hills, Petals, Sky, Sun
from .style import Style, find_style
from .styles import STYLES
from .town import EveningClouds, Railing, Town

#: Colours, as anime uses them. Hair, eyes and skin have their own shades of some.
COLORS = {
    "black": "#26262e", "white": "#f4f4f8", "gray": "#9a9ca6", "silver": "#c3c6d0",
    "red": "#c8323c", "crimson": "#a81f35", "scarlet": "#e03a30", "pink": "#f08ba8",
    "rose": "#e0607c", "magenta": "#b8408c", "coral": "#f27e72", "salmon": "#f0907c",
    "peach": "#f6c0a0", "orange": "#ea8a30", "amber": "#e09a28", "gold": "#e2b03c",
    "yellow": "#f2cc48", "cream": "#f6ecd4", "beige": "#dcc8a8", "brown": "#7c5238",
    "chestnut": "#8a4f32", "auburn": "#94402c", "olive": "#8a8a3c", "lime": "#b4cc40",
    "green": "#4a9a58", "emerald": "#2c9a6c", "mint": "#98dcc0", "teal": "#2c8c90",
    "turquoise": "#48c0c4", "cyan": "#50c4e4", "blue": "#3c70cc", "navy": "#26305c",
    "indigo": "#3a3a80", "violet": "#6c4cb8", "purple": "#7c4498", "lavender": "#b8a4e0",
    "lilac": "#c8a8dc",
}  # fmt: skip
_OWN = {
    "hair": {"black": "#30303a", "silver": "#dcdde2", "blond": "#f2cc80", "blonde": "#f2cc80",
             "golden": "#f2cc80", "yellow": "#f8ce74", "brown": "#7c5234", "red": "#b03a30",
             "white": "#f0f0f4", "blue": "#3a4c94", "navy": "#2b2e4a", "orange": "#e0893c",
             "coral": "#fa7f7c", "peach": "#fccaa8", "purple": "#b0407a"},
    "eyes": {"black": "#34343e", "brown": "#8a5634", "blue": "#3a78d0", "red": "#d03c34",
             "gold": "#e0a020", "green": "#48a050", "indigo": "#26265c", "peach": "#f0b080"},
    "skin": {"pale": "#fff3ec", "fair": "#ffece0", "light": "#ffeadc", "cream": "#fff6e8",
             "rosy": "#ffe6dc", "warm": "#f8cfb8", "tan": "#f2c8a6", "tanned": "#f2c8a6",
             "brown": "#a8714e", "dark": "#7c4e36", "white": "#fff6f0", "gray": "#dccfc8"},
    "background": {"white": "#ffffff", "black": "#101014", "gold": "#e8c038", "blue": "#7cb8f0"},
}  # fmt: skip
#: Words that change the colour after them: what to mix in, and how much.
SHADES = {"dark": ("#120a24", 0.4), "deep": ("#120a24", 0.25), "light": ("#ffffff", 0.35),
          "pale": ("#ffffff", 0.5), "bright": ("#ffffff", 0.12),
          "dusty": ("#8c8890", 0.35)}  # fmt: skip

#: Words about each thing, and what they set. A longer phrase wins over the words in it.
HAIR_WORDS = {
    "long": {"hair_style": "long"}, "straight": {"hair_style": "straight"},
    "long straight": {"hair_style": "straight"}, "short": {"hair_style": "short"},
    "messy": {"hair_style": "messy"}, "short messy": {"hair_style": "messy"},
    "bob": {"hair_style": "loose"}, "bobbed": {"hair_style": "loose"},
    "shoulder length": {"hair_style": "loose"}, "fluffy": {"hair_style": "fluffy"},
    "ponytail": {"hair_style": "tied"}, "tied": {"hair_style": "tied"},
    "wavy": {"hair_style": "long"}, "buns": {"hair_style": "buns"},
}  # fmt: skip
FRINGE_WORDS = {
    "blunt": {"fringe": "straight"}, "straight": {"fringe": "straight"},
    "pointed": {"fringe": "long"}, "messy": {"fringe": "shaggy"}, "spiky": {"fringe": "wispy"},
    "no": {"fringe": "none"}, "wispy": {"fringe": "wispy"}, "parted": {"fringe": "parted"},
    "side swept": {"fringe": "swept"}, "swept": {"fringe": "swept"},
}  # fmt: skip
EYE_WORDS = {name: {"eye_shape": name} for name in
             ("round", "wide", "almond", "narrow", "upturned", "droopy", "sleepy")}  # fmt: skip
EYE_WORDS |= {
    "half closed": {"lids": 0.8}, "sharp": {"eye_shape": "upturned"},
    "large": {"face": "gentle"}, "big": {"face": "gentle"}, "huge": {"face": "bright"},
}  # fmt: skip
BROW_WORDS = {name: {"brow_shape": name} for name in
              ("soft", "straight", "arched", "angled", "thick", "short", "none")}  # fmt: skip
BROW_WORDS |= {"bold": {"brow_shape": "thick"}, "no": {"brow_shape": "none"}}
FACE_WORDS = {name: {"face": name} for name in FACES}
#: Words that count wherever they stand.
PLAIN_WORDS = {
    "man": {"face": "mature"}, "woman": {"face": "mature"}, "adult": {"face": "mature"},
    "ahoge": {"ahoge": True}, "elf": {"ear_shape": "pointed"}, "bald": {"hair_style": "none"},
    "suit": {"outfit": "shirt"}, "tie": {"outfit": "shirt"},
}  # fmt: skip

EXPRESSION_WORDS = {
    "smile": "happy", "smiling": "happy", "happy": "happy", "smiles": "happy", "grin": "happy",
    "cheerful": "happy", "joking": "happy",
    "laughing": "joy", "joyful": "joy", "surprised": "surprised", "shocked": "surprised",
    "angry": "angry", "frowning": "angry", "sad": "sad", "crying": "sad",
    "worried": "worried", "nervous": "worried",
    "determined": "determined", "confident": "neutral", "shy": "shy", "embarrassed": "shy",
    "neutral": "neutral",
}  # fmt: skip
#: Settings of the character on top of the expression.
POSE_WORDS = {
    "blushing": {"blush": 1.0}, "blush": {"blush": 1.0},
    "mouth open": {"mouth_open": 0.6, "mouth_width": 0.75},
    "open mouth": {"mouth_open": 0.6, "mouth_width": 0.75}, "winking": {"blink": 0.0},
    "small smile": {"smile": 0.6}, "gentle smile": {"smile": 0.8}, "no smile": {"smile": 0.0},
    "small mouth": {"mouth_width": 0.6}, "faint smile": {"smile": 0.35},
    "head tilted": {"tilt": 0.12},
}  # fmt: skip
TURNS = {
    "facing front": 0, "front view": 0, "facing us": 0, "facing left": -60, "facing right": 60,
    "looking left": -35, "looking right": 35, "turned left": -30, "turned right": 30,
    "three quarter view": 35, "three-quarter view": 35, "side view": 90, "profile": 90,
    "from behind": 180, "slightly left": -15, "slightly right": 15,
}  # fmt: skip
PITCHES = {"looking up": 18, "looking down": -18, "from below": 15, "from above": -15}
STYLE_WORDS = {name: name for name in STYLES} | {
    "painted": "watercolor", "film": "theatrical", "movie": "theatrical", "ink": "manga",
    "1990s": "retro", "90s": "retro", "1980s": "retro", "80s": "retro",
}  # fmt: skip
PLACES = ("dusk", "sunset", "evening", "rooftop", "city", "meadow", "park", "spring", "sky",
          "day", "night")  # fmt: skip
#: Words that carry no meaning of their own here.
_QUIET = set(
    """a an the and with in of on at to is her his their she he they girl boy woman man
    person child character young wearing wears has have who hair eyes eyed haired fringe bangs brows
    eyebrows skin background view anime style portrait very plain color colored expression face
    looking facing turned slightly top shirt collar scarf bow ribbon tie blouse dress sweater
    uniform sailor behind her small""".split()
)


ANIMALS = {"cat", "fox", "wolf", "animal"}
#: "And" starts a new clause after one of these.
_THINGS = ("hair|eyes|skin|bangs|fringe|brows|eyebrows|top|collar|scarf|bow|ribbon|tie|shirt|tips|"
           "ends|background|glasses|ears|headband|earrings")  # fmt: skip


def _phrases(text: str, table) -> list:
    """What a table says about the phrases in a text, the longest first."""
    found, left = [], f" {text} "
    for phrase in sorted(table, key=lambda key: (-len(key.split()), key)):
        spot = left.find(f" {phrase} ")
        if spot >= 0:
            found.append((spot, table[phrase], phrase))
            left = left.replace(f" {phrase} ", " " + "_ " * len(phrase.split()))
    return found


def _hex(value) -> str:
    return "#" + "".join(f"{round(float(c) * 255):02x}" for c in value[:3])


class Prompt:
    """What a description says: the design of the character, the pose, the style and the place."""

    def __init__(self, text: str):
        self.text = text
        clean = re.sub(r"[^\w\s,.\-;]", " ", text.lower().replace("grey", "gray"))
        clean = re.sub(r"\b(three)-(quarter)\b", r"\1 \2", clean)
        clean = re.sub(r"(\w)-(haired|eyed|skinned)\b", r"\1 \2", clean).replace("-", " ")
        #: The words that were understood. The rest ends up in ``unknown``.
        self._known: set[str] = set()
        # A clause describes one thing, so a colour belongs to the noun in its own clause.
        # "And" starts another clause between two things, but not between two colours of one.
        parted = re.sub(rf"\b({_THINGS}) +and\b", r"\1,", clean)
        clauses = re.split(r"[,.;]|\bwith\b", parted)
        self.clauses = [" ".join(clause.split()) for clause in clauses if clause.strip()]
        whole = " ".join(clean.replace(",", " ").replace(".", " ").replace(";", " ").split())
        self.changes: dict = {}
        self.pose: dict[str, float] = {}
        self.expression = "neutral"
        self.yaw = self.pitch = 0.0
        self.backdrop: str | None = None
        for clause in self.clauses:
            self._read(clause)
        for _, change, phrase in _phrases(whole, PLAIN_WORDS):
            self._set(change, phrase)
        for _, name, phrase in _phrases(whole, EXPRESSION_WORDS):
            self.expression = name
            self._know(phrase)
        for _, change, phrase in _phrases(whole, POSE_WORDS):
            self.pose |= change
            self._know(phrase)
        for _, yaw, phrase in _phrases(whole, TURNS):
            self.yaw = float(yaw)
            self._know(phrase)
        if turn := re.search(r"(\d+) degrees? (?:to the )?(left|right)", whole):
            self.yaw = float(turn[1]) * (1 if turn[2] == "right" else -1)
            self._know(turn[0] + " degrees")
        for _, pitch, phrase in _phrases(whole, PITCHES):
            self.pitch = float(pitch)
            self._know(phrase)
        styles = _phrases(whole, STYLE_WORDS)
        self.style: Style = find_style(styles[0][1] if styles else "modern")
        for _, _, phrase in styles:
            self._know(phrase)
        self.places = [word for word in PLACES if f" {word} " in f" {whole} "]
        self._know(" ".join(self.places))
        self.dusk = self.backdrop is None and bool({"dusk", "sunset", "evening"} & {*self.places})
        if self.dusk:  # The sun is behind the character, so the side that we see is in the shade.
            own = self.style.palette
            shade = {"brightness": own.brightness - 0.13, "tint": "#7a4a5c", "tint_amount": 0.2}
            self.style = self.style.but(palette=shade, scenery=self.style.scenery or own)
        words = set(re.findall(r"[a-z]+", whole))
        #: Words that changed nothing.
        self.unknown = sorted(words - self._known - _QUIET)
        self.design = Design(ahoge=False).but(**self.changes)
        if self.changes.get("animal_ears", "") is None:
            self.design = self.design.but(animal_ears=self.design.hair)

    def _know(self, phrase: str):
        self._known |= set(phrase.split())

    def _set(self, change: dict, phrase: str):
        self.changes |= change
        self._know(phrase)

    def _color(self, clause: str, kind: str = "") -> str | None:
        """The colour that a clause names, for a kind of thing."""
        table, words = COLORS | _OWN.get(kind, {}), clause.split()
        found = []
        for i, word in enumerate(words):
            if word not in table:
                continue
            self._know(word)
            value = table[word]
            if i and words[i - 1] in SHADES:
                self._know(words[i - 1])
                into, amount = SHADES[words[i - 1]]
                if kind == "hair" and into == "#ffffff":  # Fair hair is golden, not gray.
                    into, amount = "#ffdc98", amount * 1.5
                value = _hex(mix_color(value, into, amount))
            found.append(value)
        if len(found) > 1 and " and " in clause:  # "Red and orange" is a colour between them.
            return _hex(mix_color(found[0], found[1], 0.5))
        return found[0] if found else None

    def _read(self, clause: str):
        words = set(clause.split())

        def about(kind, field, table, *nouns):
            if not words & set(nouns):
                return False
            for _, change, phrase in _phrases(clause, table):
                self._set(change, phrase)
            if field and (found := self._color(clause, kind)) is not None:
                self.changes[field] = found
            return True

        for field, color, *nouns in (
            ("tips", "#e86a9a", "tips", "ends"), ("headband", "#f4f4f8", "headband", "hairband"),
            ("glasses", "#33333c", "glasses", "spectacles"), ("earrings", "#f2ead8", "earrings"),
            ("animal_ears", None, "ears"),
        ):  # fmt: skip
            if field == "animal_ears" and not words & ANIMALS:
                continue
            if about("hair" if field in ("tips", "animal_ears") else "", field, {}, *nouns):
                # Ears without a colour take that of the hair, which may be named later.
                self.changes.setdefault(field, color)
                self._know(" ".join((*nouns, *(ANIMALS if field == "animal_ears" else ()))))
                return
        if about("hair", None, FRINGE_WORDS, "bangs", "fringe"):
            return
        if about("skin", "skin", {}, "skin", "skinned"):
            return
        if about("", None, BROW_WORDS, "brows", "eyebrows"):
            return
        if "background" in words:
            self.backdrop = self._color(clause, "background")
            return
        if about("eyes", "eyes", EYE_WORDS, "eyes", "eyed"):
            return
        if about("hair", "hair", HAIR_WORDS, "hair", "haired", "ponytail", "bob"):
            return
        if about("", None, FACE_WORDS, "face"):
            return
        for field, *nouns in (
            ("collar", "collar"),
            ("scarf", "scarf", "bow", "ribbon", "tie"),
            ("top", "top", "shirt", "blouse", "dress", "sweater", "uniform"),
        ):
            if about("", field, {}, *nouns):
                self._know(" ".join(nouns))
                return

    def character(self) -> Character:
        """The character in its pose, at the origin."""
        hero = Character(self.design).turn_to(self.yaw, self.pitch)
        if self.dusk:
            hero.lit(Light())
        return hero.express(self.expression, **self.pose)

    def surroundings(self) -> list:
        """The scenery behind the character."""
        places = set(self.places)
        if self.backdrop is not None or not places:
            return []
        if places & {"dusk", "sunset", "evening"}:
            sky = Sky(("#2c3f70", "#67709a", "#dd946f", "#ffc266"), horizon=-1.5)
            out = [sky, Sun(0.72, tint="#ffb956", z=-88).place(-4.7, -0.1),
                   EveningClouds(sun=(-4.7, -0.1), seed=3)]  # fmt: skip
            if places & {"rooftop", "city"}:
                out.append(Town(seed=5, fill="#41415c", light="#ffa860", haze="#e09c7c"))
        elif "night" in places:
            out = [Sky(("#0c1230", "#1e2a58", "#3c4a84"))]
            if places & {"rooftop", "city"}:
                out.append(City(base=-4.4, height=3.1, fill="#28305a", windows="#ffd98a"))
        else:
            out = [Sky(), Sun().place(6.0, 3.0), Cloud(6, seed=3).place(-4.2, 0.5),
                   Cloud(4.4, seed=8).place(3.4, 1.0)]  # fmt: skip
            if places & {"city", "rooftop"}:
                out.append(City(base=-4.4, height=3.1, fill="#8fb0dc", windows="#cfe4fb"))
            if places & {"meadow", "park", "spring"}:
                out.append(Hills(height=-2.9, seed=4, fill="#7fbf95"))
            if "spring" in places:
                out.append(Petals(seed=2))
        if "rooftop" in places:
            out.append(Railing())
        return out

    def scene_class(self) -> type[Scene]:
        """A scene with the character in front of the scenery, breathing and blinking."""
        prompt = self

        class Prompted(Scene):
            style = prompt.style
            background = prompt.backdrop if prompt.backdrop is not None else "#e4e6ee"

            def construct(self):
                self.add(*prompt.surroundings(), prompt.character().idle().place(0, -0.4))
                self.camera.zoom_to(1.2)
                self.wait(3)

        return Prompted

    def scene(self, config: Config | None = None) -> Scene:
        """The scene, ready to render."""
        return self.scene_class()(config or Config())
