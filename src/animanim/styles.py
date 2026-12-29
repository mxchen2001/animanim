"""Ready-made art styles. Set one on a scene with ``style = styles.MANGA`` or by its name."""

from __future__ import annotations

from .style import Face, Finish, Line, Palette, Shading, Style

#: Clean lines, bright colours and hard shadows, like a current television series.
MODERN = Style()

#: Hand-painted film from the 1980s and 1990s: warm, slightly faded colours, thin lines, grain
#: and glowing highlights, with longer faces and smaller eyes.
RETRO = Style(
    line=Line(width=0.72, color="#2a1a1c", pressure=0.35),
    palette=Palette(saturation=0.74, contrast=0.95, brightness=-0.03, tint="#e8a860",
                    tint_amount=0.13),
    finish=Finish(grain=0.4, bloom=0.4, vignette=0.35),
    face=Face(chin=1.13, jaw=0.94, eye_width=1.06, eye_height=0.84, eye_level=0.03, iris=0.94,
              lashes=1.15, brows=1.25, nose=1.7, mouth=1.05),
)  # fmt: skip

#: Black ink and screentone on white paper.
MANGA = Style(
    line=Line(width=1.0, color="#000000", scenery=True, hatching=1),
    palette=Palette(saturation=0, contrast=1.25,
                    ramp=("#000000", "#1c1c1c", "#6a6a6a", "#c4c4c4", "#ffffff", "#ffffff")),
    finish=Finish(halftone=0.044),
    face=Face(eye_height=1.05, lashes=1.25, glint=1.15, nose=1.3, brows=1.1),
    on=3,
)  # fmt: skip

#: The inked page before any tone is laid on it: black lines, solid blacks and white paper.
INK = Style(
    line=Line(color="#000000", scenery=True, hatching=1),
    shading=Shading("none", highlights=True),
    palette=Palette(saturation=0, limit=("#000000", "#ffffff")),
    on=3,
)  # fmt: skip

#: Pale washes with soft shadows and coloured pencil lines on rough paper.
WATERCOLOR = Style(
    line=Line(width=0.62, match_fill=0.75, opacity=0.8, wobble=0.014, pressure=0.6),
    shading=Shading("soft", strength=0.75, softness=0.07),
    palette=Palette(saturation=0.8, contrast=0.8, brightness=0.07, tint="#fff4e2",
                    tint_amount=0.16),
    finish=Finish(paper="#fffaf0", texture=0.55, wash=0.6),
    face=Face(eye_width=0.92, eye_height=0.86, lashes=0.6, jaw=1.03, chin=0.96),
)  # fmt: skip

#: A pencil drawing that is redrawn every few frames, like an animator's rough.
SKETCH = Style(
    line=Line(width=0.5, color="#3b3f52", opacity=0.75, wobble=0.022, boil=4, pressure=0.7,
              strokes=2, scenery=True),
    shading=Shading("hatch", strength=0.55, pitch=0.085, highlights=False),
    palette=Palette(saturation=0.5, tint="#fbf7ec", tint_amount=0.8),
    finish=Finish(paper="#fbf7ec", texture=0.4),
    on=4,
)  # fmt: skip

#: A screen print: no outlines and a handful of inks.
POSTER = Style(
    line=Line(width=1.1, color="#1d2440", outlines=False),
    palette=Palette(limit=("#1d2440", "#2f5d8c", "#5f93bd", "#a9cbdc", "#7fb596", "#e4573d",
                           "#b8433a", "#f4a63a", "#eba98a", "#fbdcb4", "#fff7e6")),
    finish=Finish(texture=0.18),
    face=Face(glint=1.2, lashes=1.2),
    on=3,
    detail=0,
)  # fmt: skip

#: Super-deformed: a huge head, big eyes and thick, friendly lines.
CHIBI = Style(
    line=Line(width=1.45, match_fill=0.35),
    palette=Palette(saturation=1.12, brightness=0.03),
    face=Face(head=1.5, chin=0.8, jaw=1.08, eye_width=1.1, eye_height=1.2, eye_spacing=1.03,
              iris=1.1, eye_level=-0.1, glint=1.2, nose=0.6, mouth=0.9, brows=0.9),
    on=3,
)  # fmt: skip

#: An animated feature: thin dark lines, slightly soft shadows, fine shine on hair and a glow
#: around lights. Goes well with a :class:`~animanim.town.Town`.
THEATRICAL = Style(
    line=Line(width=0.5, color="#1d1830", pressure=0.35, match_fill=0.15),
    shading=Shading("soft", strength=0.95, softness=0.012, fine_shine=True),
    palette=Palette(saturation=0.92, contrast=1.03),
    finish=Finish(bloom=0.5, vignette=0.22, texture=0.06),
    face=Face(head=0.96, lashes=0.75, glint=1.1, nose=0.7, brows=0.75),
)  # fmt: skip

#: Grounded film drama: thin broken lines, flat colour, realistic faces with small eyes, and
#: characters that stand out from dark, muted scenery. The three variants after it are lighting
#: set-ups for single shots, or for single characters within a shot.
CINEMATIC = Style(
    line=Line(width=0.6, color="#17121c", gaps=0.2),
    shading=Shading("cel", highlights=False, cast="#c49aa8", skin="#cea3ab"),
    palette=Palette(saturation=0.86, contrast=0.98),
    scenery=Palette(saturation=0.5, contrast=0.8, brightness=-0.24, tint="#1b2f3a",
                    tint_amount=0.38),
    finish=Finish(texture=0.12, grain=0.16, bloom=0.2, vignette=0.4),
    face=Face(head=0.86, build=1.0, width=0.95, chin=1.17, jaw=0.93, neck=1.4, neck_length=0.2,
              neck_lines=True,
              open_jaw=0.4, eye_width=0.97, eye_spacing=0.95, eye_height=0.37, iris=0.68, glint=0,
              flat_iris=True, lashes=0.5,
              lower_lashes=True, brows=0.6, brow_level=0.02, brow_arch=0.35,
              nose_level=-0.07, nostrils=True, blush_lines=True,
              mouth=0.86, mouth_curve=0.55, fringe_shadow=0.45),
)  # fmt: skip

#: Everything in shades of red, for supporting figures behind a character in full colour.
CINEMATIC_RED = CINEMATIC.but(
    palette={"ramp": ("#0a151f", "#610e17", "#e81d28", "#fc4350")},
    scenery={"ramp": ("#0a151f", "#0a151f", "#12303c", "#1d4450")},
)

#: Dark figures against a bright blue distance.
CINEMATIC_BLUE = CINEMATIC.but(
    palette={"brightness": -0.12, "tint": "#1e63a2", "tint_amount": 0.18},
    scenery={"ramp": ("#111c20", "#1e63a2", "#5ca5ce", "#e4f1f2")},
)

#: Washed-out reflected light, with figures and scenery close to the same white.
CINEMATIC_PALE = CINEMATIC.but(
    palette={"contrast": 0.86, "brightness": 0.13, "tint": "#b7c7df", "tint_amount": 0.14},
    scenery={"ramp": ("#384150", "#6f92a9", "#b7c7df", "#f1f1f6")},
    finish={"vignette": 0, "bloom": 0.35},
)

#: The shade of an alley at noon: figures in a dim, warm grey with a thin bright edge, very fine
#: lines, and a street behind them that is so bright it turns white.
CINEMATIC_SHADE = CINEMATIC.but(
    line={"width": 0.42},
    shading={"rim": True, "skin": "#d6bcc4"},
    palette={"saturation": 0.9, "contrast": 1.0},
    scenery={"saturation": 0.8, "contrast": 1.0, "brightness": 0, "tint": None},
    face={"brows": 1.25},
    finish={"texture": 0.05, "grain": 0.06, "bloom": 0.3, "vignette": 0.22},
)

STYLES: dict[str, Style] = {
    "modern": MODERN,
    "retro": RETRO,
    "manga": MANGA,
    "ink": INK,
    "watercolor": WATERCOLOR,
    "sketch": SKETCH,
    "poster": POSTER,
    "chibi": CHIBI,
    "theatrical": THEATRICAL,
    "cinematic": CINEMATIC,
    "cinematic-red": CINEMATIC_RED,
    "cinematic-blue": CINEMATIC_BLUE,
    "cinematic-pale": CINEMATIC_PALE,
    "cinematic-shade": CINEMATIC_SHADE,
}
