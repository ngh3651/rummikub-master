"""Encode a player's view of an *after-state* as a feature vector.

An after-state is what the table looks like right after the acting player has
finished their move (played tiles or drew one). The value network estimates
P(acting player eventually wins | after-state). Only information that player can
see goes in: their own rack, the table, the unseen tiles (= opponents' racks + pool,
not separated), every rack size, who has melded and how many tiles are left in the
pool. There are no strategy features: just raw counts.

Feature version 2 adds three *rule-derived* numbers about the acting player's own
next turn, computed exactly by the solver (a one-ply look at what the rules allow,
not an opinion about what is good): how many rack tiles could be laid down next turn
if the table stayed as it is (for a player who has not melded yet: the largest
legal initial meld), whether any play exists and whether that play would empty the
rack. The network still decides what these are worth.
"""

from __future__ import annotations

import numpy as np

from . import solver
from .game import Rules
from .tiles import NUM_TYPES

MAX_OPP = 3
DIM_V1 = 3 * 2 * NUM_TYPES + 7 + 3 * MAX_OPP  # 318 + 7 + 9 = 334
N_MOBILITY = 3
DIM_V2 = DIM_V1 + N_MOBILITY                     # 337
DIM = DIM_V1  # default for callers that do not pick a version
_EMPTY = [0] * NUM_TYPES


def version_of(dim: int) -> int:
    if dim == DIM_V1:
        return 1
    if dim == DIM_V2:
        return 2
    raise ValueError(f"unknown feature dimension {dim}")


def dim_of(version: int) -> int:
    return {1: DIM_V1, 2: DIM_V2}[version]


def mobility(rules: Rules, hand, table, melded_me: bool) -> np.ndarray:
    """Exact size of the largest play available from ``hand`` onto ``table``."""
    hand = [int(c) for c in hand]
    table = [int(c) for c in table]
    n = sum(hand)
    if n == 0:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if melded_me:
        res = solver.solve(table, hand, None, with_arrangement=False)
    else:
        res = solver.solve(_EMPTY, hand, None, min_points=rules.initial_meld, with_arrangement=False)
    k = res.num_used if res is not None else 0
    return np.array([k / 14.0, 1.0 if k > 0 else 0.0, 1.0 if k == n else 0.0], dtype=np.float32)

_VALUES = np.array([t % 13 + 1 for t in range(52)] + [30], dtype=np.float32)


def _planes(c: np.ndarray) -> np.ndarray:
    return np.concatenate([(c >= 1), (c >= 2)]).astype(np.float32)


def encode(rules: Rules, me: int, hand, table, melded, hand_sizes, pool_size: int,
           version: int = 1) -> np.ndarray:
    """``hand``/``table`` are count vectors *after* the move; ``hand_sizes`` likewise."""
    h = np.asarray(hand, dtype=np.int16)
    t = np.asarray(table, dtype=np.int16)
    deck = np.full(NUM_TYPES, rules.copies, dtype=np.int16)
    deck[-1] = rules.jokers
    unseen = deck - h - t
    x = np.empty(dim_of(version), dtype=np.float32)
    k = 0
    for arr in (h, t, unseen):
        x[k:k + 2 * NUM_TYPES] = _planes(arr)
        k += 2 * NUM_TYPES
    n = rules.num_players
    x[k] = h.sum() / 30.0
    x[k + 1] = float((h * _VALUES).sum()) / 150.0
    x[k + 2] = 1.0 if melded[me] else 0.0
    x[k + 3] = pool_size / 80.0
    x[k + 4] = 1.0 if n == 2 else 0.0
    x[k + 5] = 1.0 if n == 3 else 0.0
    x[k + 6] = 1.0 if n == 4 else 0.0
    k += 7
    for i in range(MAX_OPP):
        if i < n - 1:
            p = (me + 1 + i) % n  # opponents in turn order after me
            x[k] = hand_sizes[p] / 30.0
            x[k + 1] = 1.0 if melded[p] else 0.0
            x[k + 2] = 1.0
        else:
            x[k:k + 3] = 0.0
        k += 3
    assert k == DIM_V1
    if version >= 2:
        x[k:k + N_MOBILITY] = mobility(rules, h, t, bool(melded[me]))
    return x
