# animanim

Animate anime with code, the way [manim](https://www.manim.community/) animates math. You write a
scene in Python, and animanim renders it to video.

![A scene rendered by animanim](docs/hello_anime.png)

```python
from animanim import *


class Hello(Scene):
    def construct(self):
        hana = Character().idle(wind=0.5)
        self.add(Sky(), Cloud().place(-3, 1).drift(), Hills(), Petals())

        self.play(FadeIn(hana, shift=UP))
        self.play(hana.animate.express("happy").look(0.4), Blink(hana))
        self.play(Talk(hana, "Hello, world!"), self.camera.animate.zoom_to(1.3))
        self.wait()
```

```console
$ animanim hello.py Hello -q m
media/hello/720p24/Hello.mp4
```

## Install

animanim needs Python 3.10 or later. It is not on PyPI yet, so install it from a clone:

```console
$ pip install -e .
```

Drawing uses [Skia](https://pypi.org/project/skia-python/) and encoding uses
[PyAV](https://pypi.org/project/av/). Both come as wheels, so you do not need to install FFmpeg. On
a Linux machine without a desktop, also run `apt install libegl1 libgl1`.

Then try the example, which uses most of the library:

```console
$ animanim examples/hello_anime.py HelloAnime -q m -p
```

`-q` picks the size (`l` 480p, `m` 720p, `h` 1080p, `k` 4K), `-p` opens the result, and `-s` saves
only the last frame, which is quick when you are composing a shot.

## How it maps to manim

| manim | animanim | |
| --- | --- | --- |
| `Scene`, `construct` | `Scene`, `construct` | `play`, `wait`, `add` and `remove` work the same way |
| `Mobject` | `Cel` | Anything that can be drawn. Named after the clear sheets anime was painted on |
| `VMobject` | `Shape` | Bezier outlines with a fill and an ink line |
| `VGroup` | `Group` | |
| `mobject.animate` | `cel.animate` | |
| `Create`, `Write` | `Draw` | |
| `Transform` | `Morph` | |
| `AnimationGroup`, `Succession` | `Together`, `Sequence` | |
| `MovingCameraScene` | `self.camera` | Every scene can move its camera |

The frame is 8 units tall, with the origin in the centre and y pointing up.

These parts are different, because anime needs them:

- **Animations combine.** An animation writes only the attributes it changes, so a character can
  walk, talk, blink and smile in one `play` call. In manim, two `.animate` calls on one object
  overwrite each other.
- **Drawings are held on twos.** Video runs at 24 frames a second, and each drawing stays for two
  of them, as in broadcast anime. The camera still moves on every frame. Set `on=1` or `on=3` on an
  animation, or on the scene.
- **Cels nest.** Each cel moves relative to its parent, so tilting a head carries the hair.
- **Cel shading.** A `Shape` with `clip=True` keeps its children inside its outline. Paint a shadow
  as a child and it cannot spill over the edge.
- **The camera is a multiplane camera.** Give a background a lower `parallax` and it moves less.

## Art styles

![One shot in six art styles](docs/styles.png)

A scene says what happens. A `Style` says how it is drawn, so you can change the look without
touching the scene:

```python
class Duel(Scene):
    style = "manga"
```

```console
$ animanim duel.py Duel --style watercolor
```

The presets are `modern` (the default), `retro`, `manga`, `ink`, `watercolor`, `sketch`, `poster`,
`chibi`, `theatrical` and `cinematic`. A style is plain data in eight parts:

| Part | Controls |
| --- | --- |
| `line` | Width, colour, pen pressure, wobble, breaks, lines that "boil", pencil strokes, outlines on or off |
| `shading` | Hard, soft, hatched, dotted or no shadows |
| `palette` | Saturation, contrast, tint, a ramp of colours, or a limited set of inks |
| `scenery` | A second palette for backgrounds only, so that characters stand out from them |
| `finish` | Paper, watercolour wash, film grain, bloom, vignette, halftone |
| `face` | Proportions: eyes, chin, head size, lashes, nose, mouth |
| `detail` | How much fine drawing there is: strands and locks of hair, folds in clothes. 0 turns it off |
| `on` | How many frames each drawing is held for |

To encode a style of your own, start from the nearest preset and change what differs:

```python
noir = styles.MANGA.but(
    line={"width": 1.6},
    finish={"halftone": 0, "grain": 0.5, "vignette": 0.8},
    face={"eye_height": 0.75, "chin": 1.2},
)
noir.save("noir.json")
```

The file works with `--style noir.json` and `Style.load("noir.json")`. A file can also name a
`"base"` preset and list only its changes:

```json
{"base": "retro", "line": {"width": 0.5}, "on": 3}
```

Set `self.style` between `play` calls to change style partway through, or pass `style=` to one cel
to draw only that cel differently. In a single cel's style, `finish` and `on` have no effect,
because they belong to the whole frame.

### One drawing style, several lighting set-ups

![The cinematic preset, a cast shadow, and its red, blue and pale set-ups](docs/cinematic.png)

A film keeps one way of drawing and changes the light from shot to shot. `cinematic` is built like
that: thin broken lines, flat colour, realistic faces, and muted scenery. Four variants keep the
drawing and change the light: `cinematic-red`, `cinematic-blue`, `cinematic-pale` and
`cinematic-shade`, which has finer lines and a thin bright edge. Make more with `but`:

```python
sunset = styles.CINEMATIC.but(
    palette={"tint": "#ff8a4a", "tint_amount": 0.15},
    scenery={
        "ramp": ("#241626", "#8a3b4a", "#e8804a", "#ffd9a0"),
        "brightness": 0,
        "tint_amount": 0,
    },
)
```

A variant can also apply to one character, as in
`Character(design, style="cinematic-red")` for the figures behind the lead. A large hard shadow
across the face is part of the acting, so it is a number on the character:
`hero.animate.set(cast=0.6)`, or a negative number for the other side. The style decides its colour
with `shading.cast`. See [examples/cinematic.py](examples/cinematic.py).
This style looks best with `Design(head="drawn")`, whose flat shapes suit its single tone.

In your own shapes, mark shadows with `role="shade"` and highlights with `role="light"`, so that
styles can redraw them.

## Characters from a description

![Six characters, each drawn from the line below it](docs/prompts.png)

`Prompt` turns a description into a character, a pose and a place. It looks the words up in tables,
with no AI model involved, so the same words always give the same picture.

```console
$ animanim --prompt "a shy girl with long silver hair, blunt bangs and red eyes, at dusk" -s
```

```python
look = Prompt("a boy with short messy blond hair, half closed green eyes, turned right")
hero = look.character()
look.design  # a Design, to change further
look.unknown  # the words that mean nothing to it
```

It knows colours and shades of them, hair styles, fringes, coloured tips, eye and brow shapes,
expressions, angles, art styles, places, and headbands, animal ears, glasses and earrings.

[compare_prompts.py](tools/compare_prompts.py) measures how close words alone get to real drawings.
It draws a prompt for each of 17 anime pictures, lays the drawing over the picture, and scores
proportions, colours, shapes and lines from 0 to 100. Over seven rounds of fixing the largest
differences the average went from 61.4 to 66.1, and every drawing is now most like the picture
that its own prompt describes. For comparison, two different pictures score 45 on average, and two
pictures of the same character by the same artist, at different angles, score 61. The pictures are
not in this repository. The scores are in [prompt_scores.json](tools/prompt_scores.json).

As one more round, Seedream 5 Pro finished [the same 17 drawings](docs/seedream). It keeps the
layout and gives better lines (70.7, up from 64.1) and painted hair, but dulls the colours, so it
scores 64.1. With the drawing's own colours put back it scores 66.4.

Being like a picture isn't the same as being good, so [score_anime.py](tools/score_anime.py) scores
a picture without any reference. **Quality** is what two open models trained on ratings of anime art
think of it. **Clean** is how little it looks like a drawing with something wrong, learned from
drawings and copies with one flaw each, such as a tilted eye or a melted face.

| | Quality | Clean | Total |
| --- | --- | --- | --- |
| Round 1 | 21.4 | 56.4 | 38.9 |
| Round 7 | 22.5 | 62.5 | 42.5 |
| Finished by Seedream | 49.5 | 66.6 | 58.0 |
| With smudges | 33.5 | 49.1 | 41.3 |

On characters it hadn't learned from, clean ranks the drawing above its flawed copy 99% of the time.
Between different drawings it is right about 77% of the time, so use it to compare versions of the
same drawing. It is weakest at clipped irises (90%), which `check_anatomy.py` finds exactly.

```console
$ pip install onnxruntime safetensors
$ python tools/score_anime.py picture.png another.png
```

## Characters

![The built-in expressions](docs/expressions.png)

`Character` is a rig: a drawing computed from about 20 numbers, such as `turn`, `smile` and
`eye_open`. `express` and `look` set several at once, `set` sets any of them, and `.animate` works
with all three. `idle()` adds breathing, blinking and hair that follows the wind and lags behind
movement.

### Faces

![Eight faces at three angles](docs/faces.png)

`face` picks a whole face: a head, eyes and proportions that suit each other. It works on top of
any art style, and every part can still be changed.

```python
Design(face="cool")
Design(face="cool", eye_shape="narrow")
```

The first faces are `gentle` (what you get if you name none), `bright`, `playful`, `kind`, `calm`, `cool`,
`mature` and `earnest`. They come from [search_faces.py](tools/search_faces.py), which scores a face
at seven angles by how its proportions compare with those of drawn anime faces. It built 4,800
faces, fitted curves through their measures, and used those to score a grid of 134 million
combinations of eye size, iris, mouth, nose, cheeks and more. The best ones were then adjusted by
eye. To find more, or to score the ones there are:

```console
$ python tools/search_faces.py -o found.json --picture found.png
$ python tools/search_faces.py --check
```

### A collection of heads

![Twenty-four heads, turned a little and from the side](docs/heads.png)

There are 24 sculpted heads, from `toddler` to `elder`. `face` picks one together with eyes that suit
it, and `head` changes the head alone:

```python
Design(face="elder")
Design(head="hero", eye_shape="narrow")
```

All of them work with every hairstyle, expression, angle and art style. `HEADS` lists them. To sculpt
your own, start from one and move its parts. 0 means no change, and most parts look natural from -1
to 1:

```python
Design(head=HEADS["hero"].but(jaw=0.8, nose_out=0.5))
Design(head=HeadShape(length=-0.5, cheeks=0.8, chin_out=0.3))
```

`animanim examples/heads.py Heads -s` draws the picture above, and `Bald` shows the heads without
hair. The code is in [heads.py](src/animanim/heads.py).

[first_star.py](examples/first_star.py) is a short scene in three shots with two of these heads, a child
and her grandmother.

### Any angle

![Sixteen angles of one character](docs/turnaround.png)

A character can face any direction. Give the angle in degrees, where 0 faces the viewer, 90 the right
of the screen, and 180 away. A second number looks up or down:

```python
hero.turn_to(45)
self.play(hero.animate(run_time=1.5).turn_to(180, pitch=10))
```

The head works the way 3D characters are drawn in anime games and concerts. It is a sculpted mesh
that is turned, posed and lit, and then traced into flat shapes and ink lines, so every art style can
draw it:

- The face is lit as if it were a smooth egg, so shadows fall in a few large, clean shapes.
- The hair casts its shadow on the face by being moved a little along the light.
- Lines are drawn where one surface ends in front of another. They are then redrawn as a few long pen
  strokes with sharp corners and thin ends, and short or doubled lines are left out, so that the
  result looks drawn and not rendered.
- Irises, lashes, brows, the nose and a closed mouth are drawn on the face, so that they stay crisp.
- The shine on the hair is one drawn shape that faces the viewer, as in a cel.
- Hair in front of an eye is moved out of the way, and brows show through the fringe.

The mesh code is in [sculpt.py](src/animanim/sculpt.py), the pen strokes in
[ink.py](src/animanim/ink.py) and the drawing in [sculpted.py](src/animanim/sculpted.py). A new pose takes about half a second to draw. Frames in
which the head does not move cost nothing extra.

The body is made of `Solid` shapes, each given by three curves: half of the front view, and the front
and back edges of the side view. `Design(head="drawn")` draws the head like that as well. That head
is quicker, and it cheats the way an illustrator does: the tables `_CHEATS` and `_SLIDES` in
[head.py](src/animanim/head.py) shift its features angle by angle.

The two heads that all others are sculpted from and seven hairstyles come from the sample characters of the
[VRoid Project](https://vroid.com/en), which it released under CC0. [pack_heads.py](tools/pack_heads.py)
turns the models into the files in `src/animanim/meshes`.

The tools below measure the drawn head.

To match a reference, [compare_face.py](tools/compare_face.py) measures the drawing against
landmarks read off a picture, prints the differences in percent of the head, and lays one over the
other. Change the tables and run it again until nothing stands out:

```console
$ python tools/compare_face.py reference.json --character examples/turnaround.py:KAITO
```

To keep a face from looking uncanny, [check_anatomy.py](tools/check_anatomy.py) compares it with a
real human face turned to the same angle. It doesn't ask for human proportions, because anime
departs from them on purpose. It checks that the nose, mouth and far eye move as they should when
the head turns, that the edge of the cheek is smooth, and that the eye and mouth look right from the
side. The same check runs on every art style in the tests:

```console
$ python tools/check_anatomy.py --character examples/turnaround.py:KAITO --style cinematic
```

The human face in `tools/human_face.json` is the canonical face mesh of
[MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker), under the Apache
License 2.0.

To see if a face has the proportions of anime, [check_anime.py](tools/check_anime.py) compares it
with a corpus of 26 anime faces. It prints the range of each proportion at each angle, what lies
outside it, and which faces are the most alike. With `--tune` it also works out the `Face` values
that come closest to the middle of the corpus, or of the faces named after `--like`:

```console
$ python tools/check_anime.py --character examples/turnaround.py:KAITO --style modern --tune -o faces.png
```

The corpus is `tools/anime_faces.json`. It holds measurements only, with the source and licence of
every face, and no pictures. Ten are 3D characters by the VRoid Project, read at nine angles from
the front to profile. Sixteen are drawings, read by eye, and five of them have a turned head. The
3D heads don't cheat the way drawings do, so for turned heads take the ranges as a guide. Add a
drawing to `tools/anime_drawings.json` and rebuild the corpus with
[build_corpus.py](tools/build_corpus.py), or keep it to yourself and pass it with `--extra`.

`Design` changes the look:

```python
ren = Character(Design(hair="#d9803f", eyes="#3fa06a", hair_style="short", scarf="#f0c34a"))
```

`outfit` is `sailor`, `shirt` or, on an inked character, `polo`. `shoulders` makes a character slighter (0.9) or broader (1.05). `iris` and `lids` make the irises
smaller and the eyes narrower. A style chooses between a slim body
and natural proportions with `face={"build": 1}`.

The head is built from separate parts, and any combination works:

![Hair, eyes, brows, heads, ears, mouths and fringes](docs/parts.png)

| Field | Built-in shapes |
| --- | --- |
| `head` | `soft`, `sharp`, or `drawn` for the one made of curves |
| `hair_style` | `long`, `short`, `messy`, `loose` (also `bob`), `tied` (also `ponytail`), `buns`, `knot`, `fluffy`, `cat`, `none` |
| `fringe` | the fringe of any hair style, or `none`. Left out, the hair keeps its own |
| `face` | `gentle`, `bright`, `playful`, `kind`, `calm`, `cool`, `earnest` |
| `eye_shape` | `round`, `wide`, `almond`, `narrow`, `upturned`, `droopy`, `sleepy` |
| `brow_shape` | `soft`, `straight`, `arched`, `angled`, `thick`, `short`, `none` |
| `nose_shape` | `line`, `dots`, `none`. Left out, the art style decides |
| `mouth_shape` | `plain`, `small`, `wide`, `full` |
| `ear_shape` | `round`, `small`, `pointed`, `none` |

Swap parts on a character with `change`, or make a part of your own from a built-in one:

```python
ren.change(hair_style="tied", fringe="short", eye_shape="almond")
ren.change(hair_style="none", eye_shape=EYES["droopy"].but(iris=0.8), ear_shape="pointed")
```

The shapes are plain data in [parts.py](src/animanim/parts.py) and [hair.py](src/animanim/hair.py).
[parts.py](examples/parts.py) in the examples draws them all.

To build your own rig, subclass `Rig`, list its numbers in `params`, and draw it in `pose`.

### Light and scenery

`lit` puts a figure into the light of the scene. It draws a bright edge on the side that the light
comes from, and washes the whole figure in the colour of the air:

```python
hero.lit(Light("#ffd9a0", angle=165, ambient="#f0a08c"))  # A low sun on the left.
```

`spill` lets the light glow softly past that edge. Any other cel takes the same light as `cel.light = Light(...)`. `City(light=..., haze=...)`,
`Cloud(rim=..., light=165)` and `Town(light=..., sun=-1)` catch it too.

`Town` is a city in three dimensions, seen from a roof. Its buildings are boxes at real distances,
drawn in perspective, so when the camera slides or pushes in, near roofs pass in front of far ones
and walls turn into view. `Railing` and `EveningClouds` go with it:

```python
self.add(
    Sky(("#34406e", "#7d6a94", "#e79c86", "#ffd08a")),
    EveningClouds(sun=(-4.7, -0.1)).drift(),
    Town(seed=5, towers=((5.7, 0.05, 78, 20),)),  # A building by hand: where its roof is on the
    Railing(),  # screen, and its distance and width in metres.
)
```

![The same rooftop before and after the camera moves](docs/town.png)

`Alley(seed=3)` is a narrow back alley with pipes, windows and a bright street at its end. The
camera can move into it. Give a character standing there `lit(Light(..., ambient="#2c2a3a",
amount=0.68))` so that the dark falls on them too, as in [examples/cinematic.py](examples/cinematic.py).

![A character in a dark alley](docs/alley.png)

`AlleyWall(seed=1)` is the same place seen like a film would shoot it: one worn wall close by on the
left, with rusty pipes, vents and peeling paint, that runs away to a bright street. Its surfaces
come from `worn`, which paints old plaster and rust on any `Box`.

![One shot in the alley, with a raised fist and a thin edge of light](docs/alley_wall.png)

[examples/alley.py](examples/alley.py) is this shot. It uses `aspect = 2.42` for the wide frame of a
film, the `cinematic-shade` style, the short-sleeved `polo` outfit whose arms swing out with
`set(arms=0.7)`, and a jointed `Hand`. A hand has the poses `open`, `relaxed`, `grip`, `fist` and
`point`, and can be turned any way:

```python
fist = Hand("relaxed", skin=REN.skin)
self.play(fist.animate.hold("fist", turn=28, bow=-48))
```

All three are kinds of `Space`, which draws any `Box` you give it. The depth guide below knows how far
away each box is.


## A studio's stages

`Design(head="inked")` draws a character the way a key animator does: every lock of hair, lash and
fold is a pen stroke that swells and tapers, and shadows can be hatched. It works at any angle and
in every style. `ink` is the bare inked page, and `manga` adds screentone.

![A manga page drawn by code](docs/manga_page.png)

A scene can be shown at each stage of a production: the `layout` in blue pencil, the key drawings
(`genga`) with shadows marked in blue and highlights in red, the painted cels, the background, and
the final picture.

```sh
animanim examples/manga_page.py Page --still                # The page above
animanim examples/manga_page.py Meeting --stage genga       # One stage
animanim examples/manga_page.py Meeting --studio meeting    # All of them, with a timing sheet
```

![Layout, key drawing, paint and final picture of one shot](docs/stages.png)

## Finishing a shot with an AI model

An AI video model can draw more detail than this library, but it does not remember who is in a
scene, where they stand or when they move. A scene does. `--guides` renders a scene together with
everything a model needs to finish it without changing it:

```bash
animanim examples/ai_finish.py Rooftop -q m --guides media/rooftop
```

| File | What it holds |
| --- | --- |
| `color.mp4` | the shot as it normally looks |
| `flat.mp4` | flat colours, without shadows, light or grain |
| `lines.mp4` | only the ink lines, black on white |
| `depth.mp4` | how near each cel is, from black (far) to white (near) |
| `character-1.png` | the character from four sides and with four expressions |
| `prompt.txt` | instructions made from the scene's docstring and the designs |
| `shot.json` | the designs, and where the camera and every character are at each frame |

A model redraws what it is shown, so detail in the scene is what keeps its drawing consistent. All
videos match frame for frame. animanim only writes these files. It does not send them anywhere.
`animanim.guides.export(MyScene, "folder")` does the same from Python.

## Development

```console
$ pip install -e . pytest ruff
$ pytest
$ ruff check . && ruff format --check .
```
