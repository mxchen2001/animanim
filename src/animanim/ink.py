"""Turns chains of points that were traced from a picture into the strokes of a pen.

A traced line follows every bump of what it was traced from. Someone drawing it makes a few long
curves instead, which meet at sharp corners, and leaves small bumps out. :func:`strokes` finds the
corners and fits the curves, and :func:`tidy` picks and joins the lines that are worth drawing.
"""

from __future__ import annotations

import numpy as np

from .geometry import Path

#: The distance between points that corners are looked for at.
SPACING = 0.012


def strokes(points, closed: bool, loose: float, sharp: float = 55, arm: float = 0.06) -> list:
    """Fit cubic curves to a chain of points, as one ``(n, 4, 2)`` array for each pen stroke.

    A stroke ends where the chain turns by more than ``sharp`` degrees within ``arm``. The curves
    stay within about ``loose`` of the points.
    """
    points = _even(np.asarray(points, dtype=float), closed)
    if len(points) < 4:
        return []
    corners = _corners(points, closed, sharp, max(int(arm / SPACING), 2))
    if closed:
        if not corners:  # A round shape, which is closed without a corner.
            around = points[1] - points[-2]
            return [np.array(_fit(points, _unit(around), -_unit(around), loose))]
        points = np.roll(points[:-1], -corners[0], axis=0)
        points = np.concatenate([points, points[:1]])
        corners = [c - corners[0] for c in corners] + [len(points) - 1]
    else:
        corners = [0, *corners, len(points) - 1]
    out = []
    for a, b in zip(corners[:-1], corners[1:], strict=True):
        run = points[a : b + 1]
        if len(run) > 1:
            out.append(np.array(_fit(run, _heading(run), _heading(run[::-1]), loose)))
    return out


def outline(chains, loose: float) -> tuple[Path, Path]:
    """Closed chains as one path to fill, and as open pen strokes to ink."""
    areas, lines = [], []
    for chain in chains:
        found = strokes(chain, True, loose)
        if found:
            areas.append(np.concatenate(found))
            lines += found
    return Path(areas, [True] * len(areas)), Path(lines, [False] * len(lines))


def tidy(chains, shortest: float, gap: float = 0.16, apart: float = 0.045) -> list[np.ndarray]:
    """Join lines that carry on from each other, and leave out short and doubled ones."""
    chains = _linked([np.asarray(c, dtype=float) for c in chains if len(c) > 2], gap)
    chains = sorted(((_length(c), i, c) for i, c in enumerate(chains)), reverse=True)
    kept: list[np.ndarray] = []
    for length, _, chain in chains:
        if length < shortest:
            break
        chain = _even(chain, False)
        if kept:
            others = np.concatenate(kept)[::3]
            far = (chain[:, :1] - others[:, 0]) ** 2 + (chain[:, 1:] - others[:, 1]) ** 2
            near = far.min(1) < apart**2
            run = longest_run(~near)
            if (run[1] - run[0]) < len(chain):
                chain = chain[run[0] : run[1]]
                if len(chain) * SPACING < shortest:
                    continue
        kept.append(chain)
    return kept


def _length(chain: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(chain, axis=0), axis=1).sum())


def longest_run(flags: np.ndarray) -> tuple[int, int]:
    """Where the longest run of true values begins and ends."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], flags.astype(int), [0]])))
    if not len(edges):
        return 0, 0
    begins, ends = edges[::2], edges[1::2]
    best = np.argmax(ends - begins)
    return int(begins[best]), int(ends[best])


def _linked(chains: list[np.ndarray], gap: float) -> list[np.ndarray]:
    """Join the ends of chains that are close and point at each other, nearest first."""
    while len(chains) > 1:
        ends = np.array([(c[0], c[-1]) for c in chains]).reshape(-1, 2)
        ways = np.array([(-_heading(c), -_heading(c[::-1])) for c in chains]).reshape(-1, 2)
        across = ends[None] - ends[:, None]
        far = np.linalg.norm(across, axis=2)
        ahead = across / np.maximum(far, 1e-9)[..., None]
        # How well each end points at the other, and how well the two lines agree.
        there = (ahead * ways[:, None]).sum(2)
        agree = -(ways @ ways.T)
        close = far < 0.03
        good = (far < gap) & (agree > 0.75) & (close | ((there > 0.8) & (there.T > 0.8)))
        own = np.arange(len(ends)) // 2
        good &= own[:, None] != own[None]
        if not good.any():
            break
        a, b = np.unravel_index(np.argmin(np.where(good, far, np.inf)), far.shape)
        first, second = chains[a // 2], chains[b // 2]
        first = first if a % 2 else first[::-1]
        second = second[::-1] if b % 2 else second
        chains = [c for i, c in enumerate(chains) if i not in (a // 2, b // 2)]
        chains.append(np.concatenate([first, second]))
    return chains


def _even(points: np.ndarray, closed: bool) -> np.ndarray:
    """The same chain with points at even distances. A closed one ends on its first point."""
    if closed:
        points = np.concatenate([points, points[:1]])
    along = np.append(0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
    count = max(int(along[-1] / SPACING), 1) + 1
    at = np.linspace(0, along[-1], count)
    return np.stack([np.interp(at, along, points[:, i]) for i in (0, 1)], axis=1)


def _corners(points: np.ndarray, closed: bool, sharp: float, arm: int) -> list[int]:
    if closed:
        points = points[:-1]
    n = len(points)
    if n < 2 * arm + 1:
        return []
    at = np.arange(n) if closed else np.arange(arm, n - arm)
    before = points[at] - points[(at - arm) % n]
    after = points[(at + arm) % n] - points[at]
    cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
    turn = np.degrees(np.abs(np.arctan2(cross, (before * after).sum(1))))
    out: list[int] = []
    for i in np.argsort(-turn):
        if turn[i] < sharp:
            break
        k = int(at[i])
        away = [min(abs(k - o), n - abs(k - o)) if closed else abs(k - o) for o in out]
        if not away or min(away) >= arm:
            out.append(k)
    return sorted(out)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.hypot(*v)), 1e-9)


def _heading(points: np.ndarray) -> np.ndarray:
    """The direction that a chain sets off in."""
    return _unit(points[min(7, len(points) - 1)] - points[0])


def _fit(points: np.ndarray, leave: np.ndarray, arrive: np.ndarray, loose: float) -> list:
    """Cubic curves along points, from Schneider's "An algorithm for automatically fitting
    digitized curves". ``leave`` and ``arrive`` point into the curve from its two ends."""
    a, d = points[0], points[-1]
    reach = float(np.hypot(*(d - a))) / 3
    if len(points) < 4:
        return [np.array([a, a + leave * reach, d + arrive * reach, d])]
    along = np.append(0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
    t = along / along[-1]
    for _ in range(4):
        curve = _least_squares(points, t, leave, arrive)
        u = 1 - t
        where = np.stack([u**3, 3 * u * u * t, 3 * u * t * t, t**3], axis=1) @ curve
        off = where - points
        error = (off**2).sum(1)
        if error.max() < loose**2:
            return [curve]
        if error.max() > 16 * loose**2:
            break
        # Move each point's place on the curve to the nearest one (a Newton step).
        first = 3 * np.stack([u * u, 2 * u * t, t * t], axis=1) @ np.diff(curve, axis=0)
        second = 6 * np.stack([u, t], axis=1) @ np.diff(curve, 2, axis=0)
        under = (first**2).sum(1) + (off * second).sum(1)
        t = t - (off * first).sum(1) / np.where(np.abs(under) < 1e-9, 1, under)
        t = np.maximum.accumulate(np.clip(t, 0, 1))
        t[0], t[-1] = 0, 1
    middle = int(np.clip(np.argmax(error), 2, len(points) - 3))
    way = _unit(points[max(middle - 9, 0)] - points[min(middle + 9, len(points) - 1)])
    return [
        *_fit(points[: middle + 1], leave, way, loose),
        *_fit(points[middle:], -way, arrive, loose),
    ]


def _least_squares(points, t, leave, arrive) -> np.ndarray:
    a, d = points[0], points[-1]
    u = 1 - t
    b1, b2 = 3 * u * u * t, 3 * u * t * t
    one, two = b1[:, None] * leave, b2[:, None] * arrive
    rest = points - (u**3 + b1)[:, None] * a - (t**3 + b2)[:, None] * d
    c11, c12, c22 = (one * one).sum(), (one * two).sum(), (two * two).sum()
    x1, x2 = (one * rest).sum(), (two * rest).sum()
    under = c11 * c22 - c12 * c12
    chord = float(np.hypot(*(d - a)))
    if abs(under) > 1e-12:
        p, q = (x1 * c22 - x2 * c12) / under, (c11 * x2 - c12 * x1) / under
    else:
        p = q = 0.0
    longest = 1.5 * max(chord, float(len(points)) * SPACING / 2)
    if not (1e-4 < p < longest and 1e-4 < q < longest):
        p = q = chord / 3
    return np.array([a, a + leave * p, d + arrive * q, d])
