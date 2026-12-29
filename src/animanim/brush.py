"""Applies a style while drawing. Cels describe themselves, and the brush decides how they look."""

from __future__ import annotations

import random
from dataclasses import replace

import numpy as np
import skia

from .color import Gradient, color, mix_color, to_skia
from .config import Config
from .geometry import Path, pressure_profile
from .style import Style


class Brush:
    """A style at one moment in time. ``frame`` drives lines that boil."""

    def __init__(self, style: Style, config: Config, frame: int = 0):
        self.style, self.config, self.frame = style, config, frame

    def using(self, style: Style | None) -> Brush:
        """This brush, or one with a cel's own style when it has one."""
        if style is None or style is self.style:
            return self
        return Brush(style, self.config, self.frame)

    def for_scenery(self) -> Brush:
        """This brush with the colours that the style gives to scenery."""
        scenery = self.style.scenery
        if scenery is None or scenery == self.style.palette:
            return self
        return self.using(replace(self.style, palette=scenery))

    def bend(self, path: Path, stroke: int = 0) -> Path:
        """Move an outline as an unsteady hand would.

        The shift depends only on the position, so shapes that touch still touch.
        """
        line = self.style.line
        if line.wobble <= 0:
            return path
        redrawn = self.frame // line.boil if line.boil else 0
        phase = np.random.default_rng((redrawn, stroke)).uniform(0, 2 * np.pi, 4)
        curves = []
        for points in path.curves:
            x, y = points[..., 0], points[..., 1]
            shift = [
                np.sin(3.1 * x + 5.3 * y + phase[0]) + np.sin(-7.7 * x + 2.9 * y + phase[1]),
                np.sin(4.7 * x - 3.7 * y + phase[2]) + np.sin(2.3 * x + 8.1 * y + phase[3]),
            ]
            curves.append(points + np.stack(shift, axis=-1) * line.wobble / 2)
        return Path(curves, path.closed)

    def blend(self, mode: str) -> str:
        """How a cel that asks for this blend mode is laid over the others."""
        return mode

    @property
    def key(self) -> tuple:
        """What a recording made with this brush depends on."""
        return (self.style,)

    def at(self, parallax: float) -> Brush:
        """This brush for something in a :class:`~animanim.space.Space`, by how much it follows
        the camera. Only the depth guide draws it differently."""
        return self

    # Pictures

    def draw_image(self, canvas: skia.Canvas, graded, target: skia.Rect) -> None:
        """Paint a picture. ``graded`` returns it in the colours of a palette."""
        self._draw_picture(canvas, graded(self.style.palette), target, skia.Paint(AntiAlias=True))

    @staticmethod
    def _draw_picture(canvas, image: skia.Image, target: skia.Rect, paint: skia.Paint) -> None:
        sampling = skia.SamplingOptions(skia.CubicResampler.Mitchell())
        canvas.drawImageRect(image, target, sampling, paint)

    # Fills

    def draw_fill(self, canvas: skia.Canvas, outline: skia.Path, fill, role: str) -> None:
        if role == "ink" and self.style.line.color is not None:
            paint = fill_paint(color(self.style.line.color))
        else:
            paint = fill_paint(self.style.palette.paint(fill))
        shading = self.style.shading
        if role == "cast":
            paint = fill_paint(color(shading.cast))
            paint.setBlendMode(skia.BlendMode.kModulate)
        if role in ("shade", "light"):
            paint.setAlphaf(paint.getAlphaf() * min(max(shading.strength, 0), 1))
            if shading.kind == "soft":
                blur = skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, shading.softness)
                paint.setMaskFilter(blur)
        if role == "shade" and shading.kind in ("hatch", "dots"):
            paint = self._pattern_paint(canvas, shading)
        canvas.drawPath(outline, paint)

    def shows(self, role: str) -> bool:
        """Whether shapes with this role are drawn at all."""
        shading = self.style.shading
        return not (
            (role == "shade" and shading.kind == "none")
            or (role == "light" and not shading.highlights)
            or (role == "rim" and not (shading.highlights if shading.rim is None else shading.rim))
        )

    def _pattern_paint(self, canvas, shading) -> skia.Paint:
        """Hatching or dots in the ink colour, at a constant size on the screen."""
        pitch = max(shading.pitch * self.config.pixels_per_unit, 2.0)
        ink = color(self.style.line.color or "ink") * (1, 1, 1, min(max(shading.strength, 0), 1))
        paint = skia.Paint(AntiAlias=True, Color=to_skia(ink))
        tile = skia.Rect.MakeWH(pitch, pitch)
        recorder = skia.PictureRecorder()
        art = recorder.beginRecording(tile)
        if shading.kind == "hatch":
            art.drawRect(skia.Rect.MakeXYWH(0, 0, pitch, pitch * 0.2), paint)
        else:
            art.drawCircle(pitch / 2, pitch / 2, pitch * 0.32, paint)
        turned = skia.Matrix()
        turned.setRotate(-52 if shading.kind == "hatch" else 45)
        undo = skia.Matrix()
        if canvas.getTotalMatrix().invert(undo):
            turned.postConcat(undo)
        repeat = skia.TileMode.kRepeat
        shader = recorder.finishRecordingAsPicture().makeShader(
            repeat, repeat, skia.FilterMode.kLinear, turned, tile
        )
        return skia.Paint(AntiAlias=True, Shader=shader)

    # Lines

    def draw_line(self, canvas: skia.Canvas, shape) -> None:
        """Ink a shape's line. A line that is not ``inked`` is part of the design, not an outline,
        so it keeps its own colour and width."""
        line = self.style.line
        if shape.inked and shape.fill is not None and not line.outlines:
            return
        if shape.inked == "scenery" and not line.scenery:
            return
        paint, width = self._line_paint(shape), shape.stroke_width
        strokes = 1
        if shape.inked:
            width *= line.width
            strokes = line.strokes
            paint.setAlphaf(paint.getAlphaf() * min(max(line.opacity, 0), 1))
        if width <= 0:
            return
        drawn = min(shape.drawn, 1)
        for stroke in range(strokes):
            path = self.bend(shape.path, stroke)
            if shape.taper:
                canvas.drawPath(path.ribbon(width, shape.taper, drawn), paint)
            elif shape.inked and line.pressure > 0:
                profile = pressure_profile(min(line.pressure, 1))
                canvas.drawPath(path.ribbon(width * 1.15, profile, drawn), paint)
            else:
                paint.setStyle(skia.Paint.kStroke_Style)
                paint.setStrokeWidth(width)
                paint.setStrokeCap(skia.Paint.kRound_Cap)
                paint.setStrokeJoin(skia.Paint.kRound_Join)
                if line.gaps > 0 and shape.inked:
                    # Uneven lengths, so the breaks do not read as a dashed line.
                    gap = 0.14 * min(line.gaps, 1)
                    lengths = [3.1, gap, 0.3, gap * 0.6, 2.2, gap * 0.8, 3.7, gap * 1.2]
                    paint.setStrokeCap(skia.Paint.kButt_Cap)
                    paint.setPathEffect(skia.DashPathEffect.Make(lengths, 0.4 * stroke))
                if drawn < 1:
                    paint.setPathEffect(skia.TrimPathEffect.Make(0, drawn))
                canvas.drawPath(path.to_skia(), paint)

    def _line_paint(self, shape) -> skia.Paint:
        line, palette = self.style.line, self.style.palette
        if not shape.inked:
            return fill_paint(palette.paint(shape.stroke))
        ink = palette.paint(shape.stroke)
        if line.color is not None:
            alpha = 1 if isinstance(shape.stroke, Gradient) else shape.stroke[3]
            ink = color(line.color) * (1, 1, 1, alpha)
        if line.match_fill > 0 and shape.fill is not None and not isinstance(ink, Gradient):
            fill = shape.fill.colors[0] if isinstance(shape.fill, Gradient) else shape.fill
            deep = mix_color(palette.apply(fill), "#3a1c38", 0.5)
            ink = mix_color(ink, deep[:3], line.match_fill) * (1, 1, 1, ink[3])
        return fill_paint(ink)


def fill_paint(value) -> skia.Paint:
    paint = skia.Paint(AntiAlias=True)
    if isinstance(value, Gradient):
        paint.setShader(value.shader())
        paint.setDither(True)
    else:
        paint.setColor(to_skia(value))
    return paint


class Finisher:
    """Lays the paper, grain and other surface effects over a finished frame."""

    def __init__(self, config: Config):
        self.config = config
        self._textures: dict = {}

    def apply(self, surface: skia.Surface, style: Style, frame: int) -> None:
        finish = style.finish
        canvas = surface.getCanvas()
        w, h = self.config.pixel_width, self.config.pixel_height
        full = skia.Rect.MakeWH(w, h)
        if finish.bloom > 0:
            self._bloom(surface, canvas, finish.bloom)
        if finish.halftone > 0:
            pitch = max(finish.halftone * self.config.pixels_per_unit, 3.0)
            builder = skia.RuntimeEffectBuilder(_halftone_effect())
            builder.setChild("picture", surface.makeImageSnapshot().makeShader())
            builder.setUniform("pitch", float(pitch))
            canvas.drawRect(full, skia.Paint(Shader=builder.makeShader()))
        for name, amount in (("wash", finish.wash), ("texture", finish.texture)):
            if amount > 0:
                paint = skia.Paint(BlendMode=skia.BlendMode.kSoftLight, Alphaf=min(amount, 1))
                canvas.drawImage(self._texture(name), 0, 0, skia.SamplingOptions(), paint)
        if finish.paper is not None:
            paper = skia.Paint(
                BlendMode=skia.BlendMode.kMultiply, Color=to_skia(color(finish.paper))
            )
            canvas.drawRect(full, paper)
        if finish.vignette > 0:
            edge = 1 - 0.75 * min(finish.vignette, 1)
            shader = skia.GradientShader.MakeRadial(
                skia.Point(w / 2, h / 2), np.hypot(w, h) / 2 * 1.05,
                [skia.ColorWHITE, skia.ColorWHITE, to_skia(np.array([edge, edge, edge, 1]))],
                [0, 0.5, 1],
            )  # fmt: skip
            canvas.drawRect(full, skia.Paint(Shader=shader, BlendMode=skia.BlendMode.kMultiply))
        if finish.grain > 0:
            # One noise tile, moved to a new place for each drawing.
            rng = random.Random(frame // GRAIN_HOLD)
            shift = skia.Matrix.Translate(rng.randrange(512), rng.randrange(512))
            repeat = skia.TileMode.kRepeat
            noise = self._texture("grain").makeShader(repeat, repeat, skia.SamplingOptions(), shift)
            paint = skia.Paint(Shader=noise, BlendMode=skia.BlendMode.kSoftLight)
            paint.setAlphaf(min(finish.grain, 1))
            canvas.drawRect(full, paint)

    def _bloom(self, surface, canvas, amount) -> None:
        # The glow is blurry, so it is made at an eighth of the size.
        w, h = self.config.pixel_width, self.config.pixel_height
        small = skia.Surface(max(w // 8, 1), max(h // 8, 1))
        smooth = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
        blur = skia.ImageFilters.Blur(h / 8 * 0.02, h / 8 * 0.02)
        target = skia.Rect.MakeWH(small.width(), small.height())
        # Squaring the picture keeps the bright parts and drops the rest.
        picture = surface.makeImageSnapshot()
        small.getCanvas().drawImageRect(picture, target, smooth, skia.Paint(ImageFilter=blur))
        square = skia.Paint(BlendMode=skia.BlendMode.kMultiply)
        small.getCanvas().drawImage(small.makeImageSnapshot(), 0, 0, skia.SamplingOptions(), square)
        glow = skia.Paint(BlendMode=skia.BlendMode.kScreen, Alphaf=min(amount, 1) * 0.6)
        full = skia.Rect.MakeWH(w, h)
        linear = skia.SamplingOptions(skia.FilterMode.kLinear)
        canvas.drawImageRect(small.makeImageSnapshot(), full, linear, glow)

    def _texture(self, name: str) -> skia.Image:
        if name not in self._textures:
            w, h = self.config.pixel_width, self.config.pixel_height
            rng = np.random.default_rng(7)
            if name == "grain":
                grey = rng.normal(0.5, 0.2, (512, 512))
            elif name == "wash":
                grey = 0.5 + 0.34 * _clouds(rng, w, h, (h / 3, h / 7, h / 16))
            else:
                fine = h / 1080
                grey = 0.5 + 0.3 * _clouds(rng, w, h, (2.2 * fine, 4 * fine, 9 * fine))
            level = (np.clip(grey, 0, 1) * 255).astype(np.uint8)
            rgba = np.dstack([level, level, level, np.full_like(level, 255)])
            image = skia.Image.fromarray(rgba, colorType=skia.kRGBA_8888_ColorType)
            self._textures[name] = image
        return self._textures[name]


#: Film grain changes every this many frames.
GRAIN_HOLD = 2


def _clouds(rng, w: int, h: int, sizes) -> np.ndarray:
    """Smooth noise between about -1 and 1, summed over blobs of the given sizes in pixels."""
    total = np.zeros((h, w), dtype=np.float32)
    for size in sizes:
        rows, columns = int(h / max(size, 1)) + 3, int(w / max(size, 1)) + 3
        coarse = rng.uniform(0, 1, (rows, columns))
        level = (coarse * 255).astype(np.uint8)
        rgba = np.dstack([level, level, level, np.full_like(level, 255)])
        image = skia.Image.fromarray(rgba, colorType=skia.kRGBA_8888_ColorType)
        surface = skia.Surface(w, h)
        inside = skia.Rect.MakeXYWH(1, 1, columns - 2, rows - 2)
        cubic = skia.SamplingOptions(skia.CubicResampler.Mitchell())
        surface.getCanvas().drawImageRect(
            image,
            inside,
            skia.Rect.MakeWH(w, h),
            cubic,
            skia.Paint(),
            skia.Canvas.kFast_SrcRectConstraint,
        )
        total += surface.toarray()[..., 0].astype(np.float32) / 127.5 - 1
    return total / len(sizes) * 1.4


def _halftone_effect() -> skia.RuntimeEffect:
    global _HALFTONE
    if _HALFTONE is None:
        _HALFTONE = skia.RuntimeEffect.MakeForShader(_HALFTONE_SOURCE)
    return _HALFTONE


_HALFTONE = None
# Solid black and white stay solid. A grey becomes dots that cover the same share of the paper.
_HALFTONE_SOURCE = """
uniform shader picture;
uniform float pitch;

float light(float2 at) {
    return dot(picture.eval(at).rgb, half3(0.299, 0.587, 0.114));
}

half4 main(float2 at) {
    float level = light(at);
    // Keep the smooth edge between ink and paper, which the dots would turn ragged.
    float4 near = float4(light(at + float2(1.2, 0)), light(at - float2(1.2, 0)),
                         light(at + float2(0, 1.2)), light(at - float2(0, 1.2)));
    float low = min(min(near.x, near.y), min(near.z, near.w));
    float high = max(max(near.x, near.y), max(near.z, near.w));
    if (high - low > 0.6) return half4(half3(level), 1.0);
    float2 turned = float2(at.x + at.y, at.y - at.x) * 0.70710678 / pitch * 6.2831853;
    float screen = 0.5 + 0.25 * (cos(turned.x) + cos(turned.y));
    float edge = 1.2 / pitch;
    float grey = clamp((level - 0.18) / 0.74, 0.0, 1.0) * (1.0 + 2.0 * edge) - edge;
    return half4(half3(smoothstep(screen - edge, screen + edge, grey)), 1.0);
}
"""
