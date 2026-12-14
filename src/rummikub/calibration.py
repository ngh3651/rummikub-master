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
"""

from __future__ import annotations

import math
from typing import Sequence


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def features(v: float, opp_min: int, my_now: int) -> list[float]:
    return [1.0, _logit(v), math.log1p(opp_min), math.log1p(my_now), 1.0 / max(opp_min, 1)]


def apply(coef: Sequence[float], v: float, opp_min: int, my_now: int) -> float:
    # zip() stops at len(coef), so an older 4-coefficient fit still works
    z = sum(c * x for c, x in zip(coef, features(v, opp_min, my_now)))
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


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
