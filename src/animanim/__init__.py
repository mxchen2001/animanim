"""animanim: animate anime with code, the way manim animates math."""

from . import rates, styles
from .acting import Blink, Talk
from .alley import Alley, AlleyWall
from .animation import (
    Animation,
    Change,
    Draw,
    FadeIn,
    FadeOut,
    Morph,
    PopIn,
    Sequence,
    Together,
    Wait,
)
from .camera import Camera
from .cel import (
    DEGREES,
    DOWN,
    LEFT,
    ORIGIN,
    RIGHT,
    UP,
    Cel,
    Circle,
    Curve,
    Ellipse,
    Group,
    Image,
    Light,
    Polygon,
    Rect,
    Shape,
)
from .character import EXPRESSIONS, Character, Design
from .color import Gradient, color, mix_color
from .config import FRAME_HEIGHT, Config
from .effects import Flash, FocusLines, Shake, SpeedLines
from .faces import FACES, FacePreset
from .geometry import Corner, Path
from .hair import HAIR, HairStyle
from .hands import HANDS, Hand
from .heads import HEADS, HeadShape
from .parts import (
    BROWS,
    EARS,
    EYES,
    MOUTHS,
    NOSES,
    BrowShape,
    EarShape,
    EyeShape,
    MouthShape,
)
from .prompt import Prompt
from .rates import (
    anticipate,
    bounce,
    ease_in,
    ease_out,
    linear,
    overshoot,
    smooth,
    snap,
    there_and_back,
)
from .rig import Rig
from .scene import Scene
from .scenery import City, Cloud, Hills, Petals, Sky, Sun
from .solid import Solid, View
from .space import Box, Space
from .studio import STAGES, produce
from .style import Face, Finish, Line, Palette, Shading, Style
from .text import Subtitle, Text
from .town import EveningClouds, Railing, Town

__version__ = "0.1.0"

__all__ = [
    "STAGES",
    "produce",
    "Alley",
    "AlleyWall",
    "BROWS",
    "EARS",
    "EYES",
    "FACES",
    "HAIR",
    "HEADS",
    "HeadShape",
    "MOUTHS",
    "NOSES",
    "BrowShape",
    "EarShape",
    "EyeShape",
    "FacePreset",
    "HANDS",
    "HairStyle",
    "Hand",
    "MouthShape",
    "Style",
    "Shading",
    "Palette",
    "Line",
    "Finish",
    "Face",
    "DEGREES",
    "DOWN",
    "EXPRESSIONS",
    "FRAME_HEIGHT",
    "LEFT",
    "ORIGIN",
    "RIGHT",
    "UP",
    "View",
    "Animation",
    "Blink",
    "Box",
    "Camera",
    "Cel",
    "Change",
    "Character",
    "Circle",
    "City",
    "Cloud",
    "Config",
    "Corner",
    "Curve",
    "Design",
    "Draw",
    "Ellipse",
    "EveningClouds",
    "FadeIn",
    "FadeOut",
    "Flash",
    "FocusLines",
    "Gradient",
    "Group",
    "Hills",
    "Image",
    "Light",
    "Morph",
    "Path",
    "Petals",
    "Polygon",
    "PopIn",
    "Prompt",
    "Railing",
    "Rect",
    "Rig",
    "Scene",
    "Sequence",
    "Shake",
    "Shape",
    "Sky",
    "Solid",
    "Space",
    "SpeedLines",
    "Subtitle",
    "Sun",
    "Talk",
    "Text",
    "Together",
    "Town",
    "Wait",
    "anticipate",
    "bounce",
    "color",
    "ease_in",
    "ease_out",
    "linear",
    "mix_color",
    "overshoot",
    "rates",
    "smooth",
    "snap",
    "styles",
    "there_and_back",
]
