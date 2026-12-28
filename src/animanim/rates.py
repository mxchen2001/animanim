"""Rate functions. Each maps progress through an animation, 0 to 1, to how far it has moved."""

from __future__ import annotations

import math


def linear(t: float) -> float:
    return t


def smooth(t: float) -> float:
    return t * t * t * (t * (6 * t - 15) + 10)


def ease_in(t: float) -> float:
    return t**3


def ease_out(t: float) -> float:
    return 1 - (1 - t) ** 3


def snap(t: float) -> float:
    """Arrive almost at once and settle, for hard anime poses."""
    return 1.0 if t >= 1 else 1 - 2 ** (-12 * t)


def overshoot(t: float) -> float:
    """Go past the target and come back."""
    return 1 + 2.7 * (t - 1) ** 3 + 1.7 * (t - 1) ** 2


def anticipate(t: float) -> float:
    """Pull back before moving forward."""
    return 2.7 * t**3 - 1.7 * t**2


def there_and_back(t: float) -> float:
    return smooth(1 - abs(2 * t - 1))


def bounce(t: float) -> float:
    """Swing past the target and settle on it, like a spring."""
    return 1.0 if t >= 1 else 1 - math.exp(-6 * t) * math.cos(4 * math.pi * t)
