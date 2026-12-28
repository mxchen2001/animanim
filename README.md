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

## Characters

![The built-in expressions](docs/expressions.png)

`Character` is a rig: a drawing computed from about 20 numbers, such as `turn`, `smile` and
`eye_open`. `express` and `look` set several at once, `set` sets any of them, and `.animate` works
with all three. `idle()` adds breathing, blinking and hair that follows the wind and lags behind
movement.

`Design` changes the look:

```python
ren = Character(Design(hair="#d9803f", eyes="#3fa06a", hair_style="short", scarf="#f0c34a"))
```

To build your own rig, subclass `Rig`, list its numbers in `params`, and draw it in `pose`.

## Development

```console
$ pip install -e . pytest ruff
$ pytest
$ ruff check . && ruff format --check .
```
