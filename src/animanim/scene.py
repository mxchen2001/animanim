"""Scenes: write one by subclassing :class:`Scene` and filling in ``construct``."""

from __future__ import annotations

import inspect
from dataclasses import replace
from pathlib import Path

import numpy as np
import skia

from .animation import Together, as_animation
from .brush import GRAIN_HOLD, Brush, Finisher
from .camera import Camera
from .cel import Cel, skia_matrix
from .color import color, to_skia
from .config import Config
from .style import Style, find_style
from .writer import VideoWriter


class Scene:
    """Holds the cels, the camera and the clock, and renders ``construct`` to a video.

    ::

        class Hello(Scene):
            def construct(self):
                hero = Character()
                self.play(FadeIn(hero))
                self.play(hero.animate.express("happy"), Blink(hero))
                self.wait()
    """

    background = "#10131f"
    #: The art style: a :class:`Style`, or the name of a preset in :mod:`animanim.styles`. It can
    #: change between calls to ``play``.
    style: Style | str = "modern"
    #: How many frames each drawing is held for, or ``None`` to leave it to the style.
    on: int | None = None
    #: How wide the frame is next to its height, such as 2.4 for a film. ``None`` keeps the shape
    #: of the config. Its width in pixels stays the same.
    aspect: float | None = None
    #: Which stage of the production to show, from :data:`~animanim.studio.STAGES`.
    stage: str = "final"

    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        if self.aspect is not None:
            height = max(round(self.config.pixel_width / self.aspect / 2), 1) * 2
            self.config = replace(self.config, pixel_height=height)
        self.camera = Camera(self.config)
        self.cels: list[Cel] = []
        self.frame = 0
        shape = (self.config.pixel_height, self.config.pixel_width, 4)
        self._pixels = np.zeros(shape, dtype=np.uint8)
        self._surface = skia.Surface(self._pixels, colorType=skia.kRGBA_8888_ColorType)
        self._finisher = Finisher(self.config)
        self._still: tuple[list, skia.Image] | None = None
        self._writer: VideoWriter | None = None
        #: Called with the scene, the frame number, whether the picture changed and how many
        #: frames it lasts, each time a picture has been drawn for the video.
        self.watchers: list = []

    def construct(self) -> None:
        """Describe the scene here."""
        raise NotImplementedError("a scene needs a construct method")

    @property
    def time(self) -> float:
        """Seconds of video so far."""
        return self.frame / self.config.fps

    @property
    def drawing_hold(self) -> int:
        """How many frames each drawing is held for."""
        return self.on or find_style(self.style).on

    # Contents

    def add(self, *cels: Cel) -> Scene:
        """Show cels at once. A cel inside a group brings the whole group with it."""
        for cel in cels:
            if cel.root not in self.cels:
                self.cels.append(cel.root)
        return self

    def remove(self, *cels: Cel) -> Scene:
        for cel in cels:
            if cel.parent is not None:
                cel.parent.detach(cel)
            elif cel in self.cels:
                self.cels.remove(cel)
        return self

    def clear(self) -> Scene:
        """Remove every cel, as at a cut."""
        self.cels.clear()
        return self

    # Time

    def play(self, *animations, **options) -> None:
        """Run animations together until the longest ends.

        ``run_time``, ``rate_func`` and ``on`` apply to all of them.
        """
        unknown = set(options) - {"run_time", "rate_func", "on"}
        if unknown:
            raise TypeError(f"play() does not take {', '.join(sorted(unknown))}")
        if not animations:
            raise ValueError("play() needs at least one animation")
        animations = [as_animation(a) for a in animations]
        for animation in animations:
            animation.configure(options)
        everything = Together(*animations)
        frames = max(round(everything.run_time * self.config.fps), 1)
        moving = {id(leaf.cel.root) for leaf in everything.leaves()}
        self._still = None
        everything.begin(self)
        changed = True
        for i in range(1, frames + 1):
            if i == frames:
                everything.finish()
                changed = True
            else:
                changed = everything.seek(i / self.config.fps) or changed
            changed = self._update() or changed
            self._emit(moving, changed)
            changed = False

    def wait(self, duration: float = 1.0) -> None:
        """Hold for ``duration`` seconds while updaters keep running."""
        frames = round(duration * self.config.fps)
        if duration < 0:
            raise ValueError("duration cannot be negative")
        self._still = None
        updating = any(c.updaters for cel in [*self.cels, self.camera] for c in cel.family())
        if not updating and not self._holds():
            if frames:
                self._emit(set(), True, repeat=frames)
            return
        for i in range(frames):
            changed = self._update()
            self._emit(set(), changed or i == 0)

    def _update(self) -> bool:
        dt = 1 / self.config.fps
        ran = [cel.update(dt, self.drawing_hold) for cel in [*self.cels, self.camera]]
        return any(ran)

    def _holds(self) -> set[int]:
        """How often the styles in use redraw a picture in which nothing moves."""
        main = find_style(self.style)
        own = {c.style for cel in self.cels for c in cel.family() if c.style is not None}
        holds = {style.line.boil for style in {main, *own} if style.line.boil}
        return holds | ({GRAIN_HOLD} if main.finish.grain > 0 else set())

    # Drawing

    def _emit(self, moving: set[int], changed: bool, repeat: int = 1) -> None:
        redrawn = any(self.frame % hold == 0 for hold in self._holds())
        frame, self.frame = self.frame, self.frame + repeat
        if self._writer is None:
            return
        if changed or redrawn:  # A held drawing reuses the last picture.
            self._draw(moving, frame)
        self._writer.write(self._pixels, repeat)
        for watch in self.watchers:
            watch(self, frame, changed or redrawn, repeat)

    def _draw(self, moving: set[int], frame: int) -> None:
        canvas = self._surface.getCanvas()
        if self.stage != "final":
            from .studio import draw_stage

            draw_stage(self, canvas, frame)
            self._surface.flushAndSubmit()
            return
        style = find_style(self.style)
        brush = Brush(style, self.config, frame)
        cels = sorted(self.cels, key=lambda c: c.z)
        still = 0
        if id(self.camera) not in moving and not self.camera.updaters:
            for cel in cels:
                if id(cel) in moving or any(c.updaters for c in cel.family()):
                    break
                still += 1
        # Everything behind the first moving cel is drawn once and reused.
        boils = [frame // hold for hold in sorted(self._holds())]
        key = [boils, *(id(c) for c in cels[:still])]
        if self._still is None or self._still[0] != key:
            canvas.clear(to_skia(style.palette.apply(color(self.background))))
            self._draw_cels(canvas, brush, cels[:still])
            self._still = (key, self._surface.makeImageSnapshot())
        else:
            canvas.drawImage(self._still[1], 0, 0)
        self._draw_cels(canvas, brush, cels[still:])
        self._finisher.apply(self._surface, style, frame)
        self._surface.flushAndSubmit()

    def _draw_cels(self, canvas: skia.Canvas, brush: Brush, cels: list[Cel]) -> None:
        for cel in cels:
            canvas.save()
            canvas.concat(skia_matrix(self.camera.view(cel.parallax)))
            cel.follow(self.camera)
            cel.render(canvas, brush)
            canvas.restore()

    def snapshot(self) -> np.ndarray:
        """The current picture as an RGBA array."""
        self._still = None
        self._draw(set(), self.frame)
        return self._pixels.copy()

    # Output

    def render(self, path: str | Path | None = None) -> Path:
        """Run ``construct`` and write an MP4. Returns where it is."""
        path = Path(path) if path else self.output_path(".mp4")
        self._writer = VideoWriter(path, self.config)
        try:
            self.construct()
            if self._writer.frames == 0:  # Nothing was played, so show the scene as it stands.
                self.wait(1 / self.config.fps)
        except BaseException:
            self._writer.abort()
            raise
        finally:
            writer, self._writer = self._writer, None
        writer.close()
        return path

    def render_still(self, path: str | Path | None = None) -> Path:
        """Run ``construct`` without video and save its last frame as a PNG."""
        path = Path(path) if path else self.output_path(".png")
        self.construct()
        path.parent.mkdir(parents=True, exist_ok=True)
        image = skia.Image.fromarray(self.snapshot(), colorType=skia.kRGBA_8888_ColorType)
        image.save(str(path), skia.kPNG)
        return path

    def output_path(self, suffix: str) -> Path:
        source = Path(inspect.getsourcefile(type(self)) or "scene").stem
        quality = f"{self.config.pixel_height}p{self.config.fps}"
        return self.config.media_dir / source / quality / f"{type(self).__name__}{suffix}"
