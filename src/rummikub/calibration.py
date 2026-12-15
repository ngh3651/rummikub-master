"""Turn the value network's raw estimate into an honest win probability for one opponent.

The network estimates P(win) *as if every player played like the network itself*
(that is what self-play teaches it). Against a different opponent that number can be
far off: against a "play whenever you can" opponent the network rarely saw an opponent
holding only one or two tiles, so it does not feel that danger. For display (beta
hints, coach) we therefore fit a small logistic correction on games against the real
opponent type:

    logit P(win) = c0 + c1*logit(v) + c2*log(1 + fewest opponent tiles) + c3*log(1 + my tiles now)
                   + c4 / (fewest opponent tiles)

The last term lets the estimate drop sharply when an opponent is down to one or two
tiles, the case the network has seen least.

The tile counts are taken *before* the move, so every option of one decision gets the
same correction and their order (the network's choice) never changes. The network's
*decisions* are unchanged; only the number shown to a person is corrected.
``apply`` is pure Python so it also runs in the browser (Pyodide without NumPy).

A fit only knows the tile counts its games reached. Two patient agents rarely let each
other get below eight tiles, so a fit on such games says nothing about an opponent with
one tile, and its curve outside the data can point the wrong way. ``fit_display`` stores
the tile-count range with at least ``min_count`` decisions on each side, and ``apply``
clamps the counts into it: outside the data the correction stays at its edge value, and
the agent's own score (which already includes the opponent's chance to go out next
turn) carries the rest.
"""

from __future__ import annotations

import math
from typing import Sequence, Union

# a fit: plain coefficients (older files) or {"coef": [...], "opp_min": [lo, hi], "my_now": [lo, hi]}
Fit = Union[Sequence[float], dict]


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def features(v: float, opp_min: int, my_now: int) -> list[float]:
    return [1.0, _logit(v), math.log1p(opp_min), math.log1p(my_now), 1.0 / max(opp_min, 1)]


def _clamp(x: int, bounds) -> int:
    return x if not bounds else min(max(x, bounds[0]), bounds[1])


def apply(fit_: Fit, v: float, opp_min: int, my_now: int) -> float:
    if isinstance(fit_, dict):
        coef = fit_["coef"]
        opp_min, my_now = _clamp(opp_min, fit_.get("opp_min")), _clamp(my_now, fit_.get("my_now"))
    else:
        coef = fit_
    # zip() stops at len(coef), so an older 4-coefficient fit still works
    z = sum(c * x for c, x in zip(coef, features(v, opp_min, my_now)))
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def support(values: Sequence[int], min_count: int = 50) -> list[int]:
    """[lo, hi]: the tile counts with at least ``min_count`` decisions at or beyond each end."""
    s = sorted(int(x) for x in values)
    k = min(max(min_count, 1), len(s)) - 1
    return [s[k], s[len(s) - 1 - k]]


def fit_display(rows: Sequence[tuple[float, int, int, float]], min_count: int = 50) -> dict:
    """``fit`` plus the tile-count range it may be trusted on (see the module notes)."""
    return {"coef": fit(rows), "opp_min": support([r[1] for r in rows], min_count),
            "my_now": support([r[2] for r in rows], min_count)}


def fit(rows: Sequence[tuple[float, int, int, float]], l2: float = 1e-3, iters: int = 50) -> list[float]:
    """Logistic regression (Newton / IRLS) on rows of (v, opp_min, my_now, outcome)."""
    import numpy as np

    X = np.array([features(v, o, m) for v, o, m, _ in rows])
    y = np.array([r[3] for r in rows], dtype=float)
    w = np.zeros(X.shape[1])
    w[1] = 1.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (p - y) + l2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return [float(c) for c in w]
