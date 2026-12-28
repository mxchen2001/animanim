"""animanim: animate anime with code, the way manim animates math."""

from . import rates, styles
from .acting import Blink, Talk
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
    Polygon,
    Rect,
    Shape,
)
from .character import EXPRESSIONS, Character, Design
from .color import Gradient, color, mix_color
from .config import FRAME_HEIGHT, Config
from .effects import Flash, FocusLines, Shake, SpeedLines
from .geometry import Corner, Path
from .hair import HAIR, HairStyle
from .parts import BROWS, EARS, EYES, MOUTHS, NOSES, BrowShape, EarShape, EyeShape, MouthShape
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
from .style import Face, Finish, Line, Palette, Shading, Style
from .text import Subtitle, Text

__version__ = "0.1.0"

__all__ = [
    "BROWS",
    "EARS",
    "EYES",
    "HAIR",
    "MOUTHS",
    "NOSES",
    "BrowShape",
    "EarShape",
    "EyeShape",
    "HairStyle",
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
    "FadeIn",
    "FadeOut",
    "Flash",
    "FocusLines",
    "Gradient",
    "Group",
    "Hills",
    "Image",
    "Morph",
    "Path",
    "Petals",
    "Polygon",
    "PopIn",
    "Rect",
    "Rig",
    "Scene",
    "Sequence",
    "Shake",
    "Shape",
    "Sky",
    "Solid",
    "SpeedLines",
    "Subtitle",
    "Sun",
    "Talk",
    "Text",
    "Together",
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
