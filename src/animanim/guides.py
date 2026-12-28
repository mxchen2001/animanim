"""Guides: a scene rendered as instructions for something else that will draw the final picture.

An AI video model can draw more detail than this library, but it does not remember who is in a
scene, where they stand or when they move. A scene does. :func:`export` writes the same scene
several times over, frame for frame:

- ``color``: the scene as it normally looks.
- ``flat``: flat colours, without shadows, light, grain or other finish.
- ``lines``: only the ink lines, black on white.
- ``depth``: how near each cel is, from black (far) to white (near).

With them come a sheet of every character, a prompt, and ``shot.json``, which says where each
character and the camera are at every frame.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import skia

from .brush import Brush, fill_paint
from .cel import Cel, Shape, skia_matrix
from .character import FACE, Character, Design
from .color import Gradient, color, to_skia
from .config import Config
from .geometry import Path as Outline
from .scene import Scene
from .style import Finish, Palette, Style, find_style
from .text import Text
from .writer import VideoWriter

GUIDES = ("flat", "lines", "depth")
_WHITE, _BLACK = color("white"), color("black")
_MOODS = ("happy", "surprised", "sad", "determined")


class GuideBrush(Brush):
    """Draws a scene as one of the ``GUIDES``. ``level`` is how near the current cel is.

    Cels still see the real style, so they take the same pose as in the finished picture.
    """

    def __init__(self, kind: str, style: Style, config: Config, frame: int = 0, level: float = 0):
        super().__init__(style, config, frame)
        self.kind, self.level = kind, level
        self._pen = Brush(_plain(kind, style), config, frame)

    def using(self, style: Style | None) -> Brush:
        if style is None or style is self.style:
            return self
        return GuideBrush(self.kind, style, self.config, self.frame, self.level)

    def shows(self, role: str) -> bool:
        return role in ("color", "ink")

    def blend(self, mode: str) -> str:
        return mode if self.kind == "flat" else "normal"

    def near(self, cel: Cel) -> GuideBrush:
        """This brush, set to how near a cel of the scene is."""
        self.level = float(np.clip(0.1 + 0.8 * (cel.z + 100) / 200, 0, 1))
        return self

    @property
    def key(self) -> tuple:
        return (self.style, self.kind, self.level)

    def at(self, parallax: float) -> GuideBrush:
        # The sky is at 0.1 and the main plane at 0.5.
        self.level = float(np.clip(0.1 + 0.4 * parallax**0.5, 0, 1))
        return self

    def draw_fill(self, canvas, outline, fill, role: str) -> None:
        if self.kind == "flat":
            self._pen.draw_fill(canvas, outline, fill, role)
            return
        if _see_through(fill):  # A glow or a blush hides nothing.
            return
        if self.kind == "depth":
            paint = color((self.level,) * 3)
        else:
            # Pupils have no line, but they say where a character is looking.
            box = outline.getBounds()
            small = max(box.width(), box.height()) < 0.4
            dark = not isinstance(fill, Gradient) and fill[:3].mean() < 0.3
            paint = _BLACK if role == "ink" or small and dark else _WHITE
        canvas.drawPath(outline, fill_paint(paint))

    def draw_line(self, canvas, shape: Shape) -> None:
        if self.kind != "depth":
            self._pen.draw_line(canvas, shape)

    def draw_image(self, canvas, graded, target) -> None:
        if self.kind == "flat":
            self._pen.draw_image(canvas, graded, target)
            return
        tone = color((self.level,) * 3) if self.kind == "depth" else _WHITE
        shape = skia.ColorFilters.Blend(to_skia(tone), skia.BlendMode.kSrcIn)
        paint = skia.Paint(AntiAlias=True, ColorFilter=shape)
        self._draw_picture(canvas, graded(self._pen.style.palette), target, paint)


def _see_through(fill) -> bool:
    if isinstance(fill, Gradient):
        return bool(fill.colors[..., 3].min() < 0.5)
    return bool(fill[3] < 0.5)


def _plain(kind: str, style: Style) -> Style:
    """A style without anything that a guide leaves out."""
    if kind == "flat":
        return replace(style, finish=Finish())
    line = replace(
        style.line, color="#000000", scenery=True, outlines=True, opacity=1, match_fill=0
    )
    return replace(style, line=line, palette=Palette(), scenery=None, finish=Finish())


class GuideVideo:
    """Watches a scene while it renders, and writes one kind of guide next to it."""

    def __init__(self, kind: str, path: Path, config: Config):
        self.kind, self.config, self.path = kind, config, path
        self.pixels = np.zeros((config.pixel_height, config.pixel_width, 4), dtype=np.uint8)
        self._surface = skia.Surface(self.pixels, colorType=skia.kRGBA_8888_ColorType)
        self.writer = VideoWriter(path, config)

    def __call__(self, scene: Scene, frame: int, changed: bool, repeat: int) -> None:
        if changed:
            self.draw(scene, frame)
        self.writer.write(self.pixels, repeat)

    def draw(self, scene: Scene, frame: int) -> None:
        canvas = self._surface.getCanvas()
        style = find_style(scene.style)
        paper = style.palette.apply(color(scene.background))
        canvas.clear(to_skia({"flat": paper, "lines": _WHITE, "depth": _BLACK}[self.kind]))
        brush = GuideBrush(self.kind, style, self.config, frame)
        for cel in sorted(scene.cels, key=lambda c: c.z):
            canvas.save()
            canvas.concat(skia_matrix(scene.camera.view(cel.parallax)))
            cel.follow(scene.camera)
            cel.render(canvas, brush.near(cel))
            canvas.restore()
        self._surface.flushAndSubmit()


class Notes:
    """Watches a scene while it renders, and writes down where everything is at every frame."""

    def __init__(self):
        self.frames: list[dict] = []
        self.designs: list[Design] = []

    def __call__(self, scene: Scene, frame: int, changed: bool, repeat: int) -> None:
        people = []
        for cel in scene.cels:
            view = scene.camera.view(cel.parallax)
            for who in cel.family():
                if isinstance(who, Character):
                    if who.design not in self.designs:
                        self.designs.append(who.design)
                    people.append(self._where(who, view))
        x, y = scene.camera.pos
        camera = {"x": x, "y": y, "zoom": scene.camera.zoom}
        camera = {name: round(float(value), 3) for name, value in camera.items()}
        self.frames += [{"camera": camera, "characters": people}] * repeat

    def _where(self, who: Character, view: np.ndarray) -> dict:
        (x, y), (_, top) = ((view @ (*who.to_world(p)[:2], 1))[:2] for p in ((0, 0), (0, 1)))
        return {
            "character": self.designs.index(who.design) + 1,
            "at": [round(float(x)), round(float(y))],
            "pixels_per_unit": round(abs(float(y - top)), 1),
            "yaw": round(who.yaw + math.degrees(who.turn * 0.5), 1),
            "pitch": round(who.pitch + math.degrees(who.nod * 0.36), 1),
            **{name: round(float(getattr(who, name)), 2) for name in FACE},
        }


def export(make: type[Scene], folder: str | Path, config: Config | None = None,
           style: Style | str | None = None) -> dict[str, Path]:  # fmt: skip
    """Render a scene class and all its guides into a folder. Returns the files."""
    folder = Path(folder)
    scene = make(config)
    if style is not None:
        scene.style = style
    notes = Notes()
    guides = [GuideVideo(kind, folder / f"{kind}.mp4", scene.config) for kind in GUIDES]
    scene.watchers += [notes, *guides]
    try:
        files = {"color": scene.render(folder / "color.mp4")}
    except BaseException:
        for guide in guides:
            guide.writer.abort()
        raise
    for guide in guides:
        guide.writer.close()
        files[guide.kind] = guide.path
    shot = {
        "fps": scene.config.fps,
        "size": [scene.config.pixel_width, scene.config.pixel_height],
        "seconds": round(len(notes.frames) / scene.config.fps, 3),
        "characters": [_design(design) for design in notes.designs],
        "frames": notes.frames,
    }
    files["shot"] = folder / "shot.json"
    files["shot"].write_text(json.dumps(shot, indent=1), encoding="utf-8")
    files["prompt"] = folder / "prompt.txt"
    files["prompt"].write_text(prompt(make, notes.designs), encoding="utf-8")
    for i, design in enumerate(notes.designs, 1):
        name = f"character-{i}"
        files[name] = sheet(design, folder / f"{name}.png", scene.style)
    return files


def prompt(make: type[Scene], designs: list[Design]) -> str:
    """Instructions for a video model, from the scene's docstring and the characters' designs."""
    story = " ".join((make.__doc__ or "").split())
    lines = [
        "Redraw this video as a finished shot from a high budget anime film. Keep the camera, "
        "the framing, the timing, every pose and every expression exactly as they are.",
        *([f"What happens: {story}"] if story and make.__doc__ != Scene.__doc__ else []),
        *(f"Character {i}, drawn as on sheet {i}: {_looks(d)}." for i, d in enumerate(designs, 1)),
        "Give the hair separate strands with soft highlights, light the characters from where the "
        "light in the scene comes from, and paint the background in detail. Lines are thin and "
        "clean. The face, the hair, the colours and the clothes stay the same in every frame.",
        "Add no text, no new people and no cuts.",
    ]
    return "\n".join(lines) + "\n"


def _looks(design: Design) -> str:
    def name(part) -> str:
        return part if isinstance(part, str) else ""

    design = design.settled()
    hair = "no hair" if design.hair_style == "none" else (
        f"{name(design.hair_style)} {design.hair} hair")  # fmt: skip
    parts = [hair, f"{name(design.eye_shape)} {design.eyes} eyes", f"{design.skin} skin",
             f"a {design.top} {design.outfit} top with a {design.collar} collar and a "
             f"{design.scarf} {'bow' if design.outfit == 'sailor' else 'tie'}"]  # fmt: skip
    return ", ".join(" ".join(part.split()) for part in parts)


def _design(design: Design) -> dict:
    return {k: v for k, v in asdict(design).items() if isinstance(v, (str, float, int, bool))}


def sheet(design: Design, path: str | Path, style: Style | str = "modern") -> Path:
    """Draw a character from several sides and with several expressions, as one picture."""
    look = replace(find_style(style), finish=Finish())

    class Sheet(Scene):
        background = "#eef0f4"
        style = look

        def construct(self):
            sides = {"front": 0, "three quarters": 40, "side": 90, "back": 180}
            views = [(name, {"yaw": yaw}) for name, yaw in sides.items()]
            moods = [(name, {}) for name in _MOODS]
            for i, (name, pose) in enumerate(views + moods):
                x, y = -5.25 + 3.5 * (i % 4), 2 - 4 * (i // 4)
                cell = Shape(Outline.rect(3.4, 3.4), clip=True).place(x, y + 0.2)
                who = Character(design).set(**pose)
                if i > 3:
                    who.express(name)
                cell.attach(who.scale(0.9 if i > 3 else 0.72).place(0, -0.35 if i > 3 else 0.15))
                label = Text(name, size=0.24, fill="#3a3f52").move_to((x, y - 1.75))
                self.add(cell, label)

    return Sheet(Config(1920, 1080)).render_still(path)
