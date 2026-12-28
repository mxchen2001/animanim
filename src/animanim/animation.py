"""Animations. Each one changes attributes of a cel as time passes.

An animation goes through ``begin``, then ``seek`` once per frame, then ``finish``, as in manim.
There is one difference: an animation only writes the attributes it changes. A character can
blink, talk and walk at the same time, because those animations never touch the same attribute.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator

import numpy as np

from .cel import Cel, Shape
from .color import Gradient
from .geometry import Path, align
from .rates import linear, overshoot, smooth


class Animation:
    """One change to one cel.

    ``on`` holds each drawing for that many frames. Anime is usually animated "on twos", so most
    styles use 2. Use 1 for full motion and 3 for a choppier look.
    """

    #: True when the cel should appear in the scene when the animation begins.
    introducer = True
    #: True when the cel should leave the scene when the animation finishes.
    remover = False

    def __init__(
        self,
        cel: Cel,
        *,
        run_time: float = 1.0,
        rate_func: Callable[[float], float] = smooth,
        on: int | None = None,
    ):
        if run_time < 0:
            raise ValueError("run_time cannot be negative")
        if on is not None and on < 1:
            raise ValueError("on must be at least 1")
        self.cel = cel
        self.run_time = run_time
        self.rate_func = rate_func
        self.on = on
        self.scene = None
        self.begun = self.finished = False
        self._shown_frame = None

    # Hooks for subclasses

    def setup(self) -> None:
        """Record the start state. Runs when the animation begins, not when it is created."""

    def interpolate(self, alpha: float) -> None:
        """Pose the cel. ``alpha`` has already been through the rate function."""

    def cleanup(self) -> None:
        """Runs after the last frame, once the cel has left the scene if it was going to."""

    # Lifecycle, driven by the scene

    def configure(self, options: dict) -> None:
        """Apply the options given to ``Scene.play``."""
        for name, value in options.items():
            setattr(self, name, value)

    def leaves(self) -> Iterator[Animation]:
        yield self

    def begin(self, scene) -> None:
        self.scene = scene
        self.begun = True
        if self.on is None:
            self.on = 1 if self.cel is scene.camera else scene.drawing_hold
        # Pose first, so an introduced cel never flashes up in its final state.
        self.setup()
        self.interpolate(self.rate_func(0))
        self._shown_frame = 0
        if self.introducer and self.cel is not scene.camera:
            scene.add(self.cel)

    def seek(self, time: float) -> bool:
        """Show the state at ``time`` seconds. True when the picture changed."""
        fps = self.scene.config.fps
        frame = math.ceil(round(time * fps, 6) / self.on) * self.on
        if frame == self._shown_frame:
            return False
        self._shown_frame = frame
        alpha = min(frame / fps / self.run_time, 1) if self.run_time else 1
        self.interpolate(self.rate_func(alpha))
        return True

    def finish(self) -> None:
        self.finished = True
        self.interpolate(self.rate_func(1))
        if self.remover:
            self.scene.remove(self.cel)
        self.cleanup()


# Interpolating attributes


def _align_values(a, b):
    """Convert two values into a pair that :func:`_mix` can interpolate."""
    if isinstance(a, Path):
        return align(a, b)
    if a is None and b is None:
        return None, None
    if a is None or b is None:  # Fade a fill or line in from, or out to, nothing.
        known = b if a is None else a
        clear = (known.colors.mean(axis=0) if isinstance(known, Gradient) else known) * (1, 1, 1, 0)
        a, b = (clear if a is None else a), (clear if b is None else b)
    if isinstance(a, Gradient) != isinstance(b, Gradient):
        a, b = (
            a if isinstance(a, Gradient) else b.filled_with(a),
            b if isinstance(b, Gradient) else a.filled_with(b),
        )
    return a, b


def _mix(a, b, t):
    if isinstance(a, Path | Gradient):
        return a.blend(b, t)
    return None if a is None else a + (b - a) * t


def _same(a, b) -> bool:
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, Path) and isinstance(b, Path):
        return (
            a.closed == b.closed
            and len(a.curves) == len(b.curves)
            and all(np.array_equal(p, q) for p, q in zip(a.curves, b.curves, strict=True))
        )
    if isinstance(a, Gradient) and isinstance(b, Gradient):
        names = ("colors", "stops", "start", "end")
        return a.radial == b.radial and all(
            np.array_equal(getattr(a, n), getattr(b, n)) for n in names
        )
    return a is b or (isinstance(a, float | int) and isinstance(b, float | int) and a == b)


class Track:
    """One attribute of one cel, moving from a start value to an end value."""

    def __init__(self, cel: Cel, name: str, start, end):
        self.cel, self.name, self.start, self.end = cel, name, start, end
        self.pair = _align_values(start, end)

    def apply(self, alpha: float) -> None:
        # Use the exact values at both ends, so repeated animations do not drift.
        if abs(alpha) < 1e-9:
            value = self.start
        elif abs(alpha - 1) < 1e-9:
            value = self.end
        else:
            value = _mix(*self.pair, alpha)
        setattr(self.cel, self.name, value)


def tracks_between(cel: Cel, target: Cel) -> list[Track]:
    """Every tracked attribute that differs between a cel's tree and a changed copy of it."""
    before, after = list(cel.family()), list(target.family())
    if [type(c) for c in before] != [type(c) for c in after]:
        raise ValueError("an animation cannot add or remove child cels, use attach or FadeIn")
    return [
        Track(a, name, getattr(a, name), getattr(b, name))
        for a, b in zip(before, after, strict=True)
        for name in a.tracked
        if not _same(getattr(a, name), getattr(b, name))
    ]


class Transition(Animation):
    """Moves tracked attributes to new values. Subclasses return their tracks."""

    def __init__(self, cel: Cel, **kwargs):
        super().__init__(cel, **kwargs)
        self.tracks: list[Track] = []

    def make_tracks(self) -> list[Track]:
        raise NotImplementedError

    def setup(self):
        self.tracks = self.make_tracks()

    def interpolate(self, alpha):
        for track in self.tracks:
            track.apply(alpha)

    def cleanup(self):
        if self.remover:  # Leave the cel as it was, so it can be shown again later.
            for track in self.tracks:
                track.apply(0)


class Change(Transition):
    """Animates a cel to the state that ``change(cel)`` would leave it in."""

    def __init__(self, cel: Cel, change: Callable[[Cel], object], **kwargs):
        super().__init__(cel, **kwargs)
        self.change = change

    def make_tracks(self):
        target = self.cel._copy_in_place()
        self.change(target)
        return tracks_between(self.cel, target)


class AnimateBuilder:
    """Records the calls made on ``cel.animate``. Calling it sets options for the animation::

    hero.animate(run_time=2, rate_func=overshoot).shift(UP).scale(1.2)
    """

    def __init__(self, cel: Cel):
        self._cel = cel
        self._calls: list[tuple] = []
        self._options: dict = {}

    def __call__(self, **options) -> AnimateBuilder:
        if self._calls:
            raise TypeError("give options right after .animate, before any method")
        self._options.update(options)
        return self

    def __getattr__(self, name: str):
        if name.startswith("_") or not callable(getattr(self._cel, name, None)):
            raise AttributeError(f"{type(self._cel).__name__} has no method {name!r} to animate")

        def record(*args, **kwargs) -> AnimateBuilder:
            self._calls.append((name, args, kwargs))
            return self

        return record

    def _build(self) -> Animation:
        calls = list(self._calls)

        def change(target):
            for name, args, kwargs in calls:
                getattr(target, name)(*args, **kwargs)

        return Change(self._cel, change, **self._options)


def as_animation(value) -> Animation:
    if isinstance(value, AnimateBuilder):
        return value._build()
    if isinstance(value, Animation):
        return value
    raise TypeError(f"expected an animation or cel.animate, got {type(value).__name__}")


# Entrances and exits


class _Fade(Transition):
    def __init__(self, cel: Cel, shift=(0, 0), scale: float = 1, **kwargs):
        super().__init__(cel, **kwargs)
        self.offset = np.asarray(shift, dtype=float)
        self.factor = scale

    def _away(self) -> list[tuple[str, object, object]]:
        """Each attribute with its value when shown and when faded away."""
        cel = self.cel
        rows = [("opacity", cel.opacity, 0.0)]
        if self.offset.any():
            rows.append(("pos", cel.pos, self.offset))
        if self.factor != 1:
            rows.append(("scaling", cel.scaling, cel.scaling * self.factor))
        return rows


class FadeIn(_Fade):
    """Appear, optionally while moving by ``shift`` or growing from ``scale``."""

    def make_tracks(self):
        return [
            Track(self.cel, name, shown - away if name == "pos" else away, shown)
            for name, shown, away in self._away()
        ]


class FadeOut(_Fade):
    """Disappear, optionally while moving by ``shift`` or shrinking to ``scale``."""

    remover = True

    def make_tracks(self):
        return [
            Track(self.cel, name, shown, shown + away if name == "pos" else away)
            for name, shown, away in self._away()
        ]


class PopIn(Transition):
    """Spring into view from nothing."""

    def __init__(self, cel: Cel, *, run_time: float = 0.5, rate_func=overshoot, **kwargs):
        super().__init__(cel, run_time=run_time, rate_func=rate_func, **kwargs)

    def make_tracks(self):
        return [Track(self.cel, "scaling", self.cel.scaling * 0, self.cel.scaling)]


class Draw(Animation):
    """Draw the ink lines of a cel, then let the colour flood in."""

    def __init__(self, cel: Cel, *, run_time: float = 1.5, rate_func=linear, **kwargs):
        super().__init__(cel, run_time=run_time, rate_func=rate_func, **kwargs)

    def setup(self):
        self.shapes = [
            (s, s.fill, s.stroke, s.drawn) for s in self.cel.family() if isinstance(s, Shape)
        ]
        if not self.shapes:
            raise TypeError("Draw needs a cel that contains at least one Shape")
        self.fills = [_align_values(None, fill) for _, fill, _, _ in self.shapes]

    def interpolate(self, alpha):
        line, colour = min(alpha / 0.7, 1), max((alpha - 0.5) / 0.5, 0)
        for (shape, fill, stroke, drawn), pair in zip(self.shapes, self.fills, strict=True):
            if alpha >= 1:
                shape.fill, shape.stroke, shape.drawn = fill, stroke, drawn
                continue
            shape.drawn = drawn * smooth(line)
            shape.fill = _mix(*pair, colour)
            if stroke is None and fill is not None:  # Shapes with no line get a temporary one.
                rgba = fill.colors[0] if isinstance(fill, Gradient) else fill
                shape.stroke = rgba * (1, 1, 1, 1 - colour)


class Morph(Transition):
    """Turn one shape into another. ``target`` replaces ``shape`` in the scene at the end."""

    remover = True

    def __init__(self, shape: Shape, target: Shape, **kwargs):
        for cel in (shape, target):
            if not isinstance(cel, Shape) or cel.children:
                raise TypeError("Morph works on two shapes that have no children")
        super().__init__(shape, **kwargs)
        self.target = target

    def make_tracks(self):
        return [
            Track(self.cel, name, getattr(self.cel, name), getattr(self.target, name))
            for name in Shape.tracked
        ]

    def cleanup(self):
        super().cleanup()
        self.scene.add(self.target)


# Timing


class Wait(Animation):
    """Do nothing for a while, inside a :class:`Sequence`."""

    introducer = False

    def __init__(self, run_time: float = 1.0):
        super().__init__(Cel(), run_time=run_time)


class Together(Animation):
    """Several animations at once. Each starts ``lag`` seconds after the one before it."""

    introducer = False

    def __init__(self, *animations, lag: float = 0, run_time: float | None = None):
        if lag < 0:
            raise ValueError("lag cannot be negative")
        self.animations = [as_animation(a) for a in animations]
        starts = self._starts(lag)
        self.schedule = list(zip(starts, self.animations, strict=True))
        self.natural_time = max((s + a.run_time for s, a in self.schedule), default=0)
        super().__init__(Cel(), run_time=self.natural_time if run_time is None else run_time)

    def _starts(self, lag: float) -> list[float]:
        return [i * lag for i in range(len(self.animations))]

    def configure(self, options):
        for name, value in options.items():
            if name == "run_time":
                self.run_time = value
            else:
                for animation in self.animations:
                    animation.configure({name: value})

    def leaves(self):
        for animation in self.animations:
            yield from animation.leaves()

    def begin(self, scene):
        self.scene = scene
        self.begun = True
        self._advance(0)

    def seek(self, time):
        speed = self.natural_time / self.run_time if self.run_time else 1
        return self._advance(min(time * speed, self.natural_time))

    def _advance(self, time: float) -> bool:
        # A child begins only when its turn comes, so it starts from the state it finds then.
        changed = False
        for start, animation in self.schedule:
            if animation.finished or time < start - 1e-9:
                continue
            if not animation.begun:
                animation.begin(self.scene)
                changed = True
            if time >= start + animation.run_time - 1e-9:
                animation.finish()
                changed = True
            else:
                changed = animation.seek(time - start) or changed
        return changed

    def finish(self):
        self.finished = True
        self._advance(math.inf)


class Sequence(Together):
    """Animations one after another, with ``lag`` seconds between them."""

    def _starts(self, lag):
        starts, time = [], 0.0
        for animation in self.animations:
            starts.append(time)
            time += animation.run_time + lag
        return starts
