"""The stages of a production, in the order that an anime studio works in.

A scene is the storyboard and the direction. From it come, one after the other:

- ``layout``: a rough in blue pencil, with the construction of each head and the camera's frame.
- ``genga``: the key drawings. Clean black lines on white, with the edges of shadows in blue and
  of highlights in red, as animators mark them for the painters.
- ``paint``: the painted cels alone, in flat colours.
- ``background``: the scenery alone.
- ``final``: everything photographed together, with light, grain and the other finish.

Set ``scene.stage`` to see one of them, or write them all with :func:`produce`.
"""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import skia

from .brush import Brush
from .cel import Cel, Shape, skia_matrix
from .character import Character
from .color import Gradient, color, to_skia
from .config import Config
from .geometry import Path as Outline
from .scene import Scene
from .style import Finish, Line, Palette, Shading, Style, find_style

STAGES = ("layout", "genga", "paint", "background", "final")

_PAPER = {"layout": "#fbf9f2", "genga": "#ffffff", "paint": "#ffffff", "background": "#ffffff"}
_BLUE, _RED = "#3a6fd0", "#e2483d"


class DrawingBrush(Brush):
    """Draws cels as lines on paper, for the ``layout`` and ``genga`` stages."""

    def __init__(self, stage: str, style: Style, config: Config, frame: int = 0):
        super().__init__(style, config, frame)
        self.stage = stage
        look = Line(width=min(style.line.width, 1) * 0.9, color="#000000", scenery=True)
        if stage == "layout":
            look = Line(0.55, _BLUE, opacity=0.8, wobble=0.02, strokes=2, scenery=True)
        plain = replace(style, line=look, palette=Palette(), scenery=None, finish=Finish(),
                        shading=Shading())  # fmt: skip
        self._pen = Brush(plain, config, frame)

    def using(self, style: Style | None) -> Brush:
        if style is None or style is self.style:
            return self
        return DrawingBrush(self.stage, style, self.config, self.frame)

    def for_scenery(self) -> Brush:
        return self

    def blend(self, mode: str) -> str:
        return "normal"

    @property
    def key(self) -> tuple:
        return (self.style, self.stage)

    def shows(self, role: str) -> bool:
        return self.stage == "genga" or role in ("color", "ink")

    def bend(self, path: Outline, stroke: int = 0) -> Outline:
        return self._pen.bend(path, stroke)

    def draw_fill(self, canvas, outline, fill, role: str) -> None:
        if role in ("shade", "light", "cast"):  # Only its edge, in coloured pencil.
            paint = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=0.014)
            paint.setColor(to_skia(color(_RED if role == "light" else _BLUE)))
            canvas.drawPath(outline, paint)
            return
        faint = fill.colors[..., 3].min() < 0.5 if isinstance(fill, Gradient) else fill[3] < 0.5
        if faint:
            return
        tone = color(_PAPER[self.stage])
        if role == "ink":
            tone = color(_BLUE if self.stage == "layout" else "#000000")
        canvas.drawPath(outline, skia.Paint(AntiAlias=True, Color=to_skia(tone)))

    def draw_line(self, canvas, shape: Shape) -> None:
        if shape.inked and not (self.stage == "layout" and shape.stroke_width < 0.03):
            self._pen.draw_line(canvas, shape)

    def draw_image(self, canvas, graded, target) -> None:
        paint = skia.Paint(AntiAlias=True, Alphaf=0.35)
        self._draw_picture(canvas, graded(replace(Palette(), saturation=0)), target, paint)


def draw_stage(scene: Scene, canvas: skia.Canvas, frame: int) -> None:
    """Draw a scene as it looks at ``scene.stage``."""
    stage = scene.stage
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}, use one of {', '.join(STAGES)}")
    style = _bare(find_style(scene.style))
    lines = stage in ("layout", "genga")
    brush = (DrawingBrush(stage, style, scene.config, frame) if lines
             else Brush(style, scene.config, frame))  # fmt: skip
    paper = _PAPER[stage]
    if stage == "background":
        paper = style.palette.apply(color(scene.background))
    canvas.clear(to_skia(color(paper)))
    for cel in sorted(scene.cels, key=lambda c: c.z):
        if not lines and _is_scenery(cel) != (stage == "background"):
            continue
        canvas.save()
        canvas.concat(skia_matrix(scene.camera.view(cel.parallax)))
        cel.follow(scene.camera)
        cel.render(canvas, brush)
        if stage == "layout":
            for who in cel.family():
                if isinstance(who, Character):
                    _construct(canvas, who)
        canvas.restore()
    if stage == "layout":
        _draw_frame(canvas, scene.config)


def _bare(style: Style) -> Style:
    """A style before the camera: no finish, and shadows built from paint and not from strokes."""
    return replace(style, finish=Finish(), line=replace(style.line, hatching=0))


def _is_scenery(cel: Cel) -> bool:
    return any(c.scenery for c in cel.family())


def _construct(canvas: skia.Canvas, who: Character) -> None:
    """The ball of the head with its middle and eye lines, which show how it is turned."""
    pencil = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=0.022)
    pencil.setColor(to_skia(color(_RED + "b0")))
    skull, view = who.skull, who.view
    canvas.save()
    canvas.concat(skia_matrix(who.matrix() @ who.head.matrix()))
    level = -0.21 + who.face.eye_level
    around = np.linspace(view.center - 1.5, view.center + 1.5, 25)
    down = np.linspace(skull.top - 0.02, skull.bottom, 30)
    rows = [skull.at(around, np.full(25, level))]
    if view.cos > -0.1:
        rows.append(skull.at(np.zeros(30), down))
    for row in rows:
        x, y, _ = view.project(*(np.broadcast_to(v, row[1].shape) for v in row))
        line = Outline.smooth(np.stack([x, y], axis=1)[::3].tolist())
        canvas.drawPath(line.to_skia(), pencil)
    ball = Outline.smooth(skull.outline(view, rows=24), closed=True)
    canvas.drawPath(ball.to_skia(), pencil)
    canvas.restore()


def _draw_frame(canvas: skia.Canvas, config: Config) -> None:
    """The edge of the picture and the part that every screen shows, as on layout paper."""
    w, h = config.pixel_width, config.pixel_height
    canvas.save()
    canvas.resetMatrix()
    paint = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=h / 360)
    paint.setColor(to_skia(color(_RED + "90")))
    for inset in (0.02, 0.07):
        canvas.drawRect(skia.Rect.MakeLTRB(h * inset, h * inset, w - h * inset, h - h * inset),
                        paint)  # fmt: skip
    size = h * 0.03
    for a, b in (((w / 2 - size, h / 2), (w / 2 + size, h / 2)),
                 ((w / 2, h / 2 - size), (w / 2, h / 2 + size))):  # fmt: skip
        canvas.drawLine(*a, *b, paint)
    canvas.restore()


class TimingSheet:
    """Watches a scene while it renders, and numbers the drawings of each character."""

    def __init__(self):
        self.rows: list[dict] = []
        self._cast: list[Character] = []
        self._last: dict[int, tuple] = {}
        self._count: dict[int, int] = {}

    def __call__(self, scene: Scene, frame: int, changed: bool, repeat: int) -> None:
        row = {"seconds": round(frame / scene.config.fps, 3)}
        for cel in scene.cels:
            for who in cel.family():
                if not isinstance(who, Character):
                    continue
                if not any(who is one for one in self._cast):
                    self._cast.append(who)
                i = next(k for k, one in enumerate(self._cast) if one is who)
                pose = tuple(round(float(getattr(who, name)), 4) for name in who.params)
                if self._last.get(i) != pose:
                    self._last[i], self._count[i] = pose, self._count.get(i, 0) + 1
                row[f"character {i + 1}"] = self._count[i]
        x, y = scene.camera.pos
        row |= {"camera x": round(float(x), 3), "camera y": round(float(y), 3),
                "zoom": round(float(scene.camera.zoom), 3)}  # fmt: skip
        self.rows += [{"frame": frame + k + 1, **row} for k in range(repeat)]

    def save(self, path: Path) -> Path:
        names = ["frame", "seconds", *(f"character {i + 1}" for i in range(len(self._cast))),
                 "camera x", "camera y", "zoom"]  # fmt: skip
        with path.open("w", newline="", encoding="utf-8") as file:
            sheet = csv.DictWriter(file, names, restval="")
            sheet.writeheader()
            sheet.writerows(self.rows)
        return path


def produce(make: type[Scene], folder: str | Path, config: Config | None = None,
            style: Style | str | None = None, still: bool = False) -> dict[str, Path]:  # fmt: skip
    """Write every stage of a scene into a folder, as videos with a timing sheet or as pictures
    of its last frame. Returns the files."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for i, stage in enumerate(STAGES, 1):
        scene = make(config)
        scene.stage = stage
        if style is not None:
            scene.style = style
        path = folder / f"{i}-{stage}{'.png' if still else '.mp4'}"
        if still:
            files[stage] = scene.render_still(path)
            continue
        sheet = TimingSheet()
        if stage == "final":
            scene.watchers.append(sheet)
        files[stage] = scene.render(path)
        if stage == "final":
            files["timing"] = sheet.save(folder / "timing.csv")
    return files
