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

from typing import Optional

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
        k = solver.max_placed(table, hand)
    else:
        k = solver.max_placed(_EMPTY, hand, rules.initial_meld)
    return mobility_of(k, n)


def mobility_of(k: int, n: int) -> np.ndarray:
    """The mobility features of a rack of ``n`` tiles whose largest play has ``k`` tiles."""
    if n == 0:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return np.array([k / 14.0, 1.0 if k > 0 else 0.0, 1.0 if k == n else 0.0], dtype=np.float32)


def draw_mobilities(rules: Rules, hand, table, melded_me: bool, types) -> list[int]:
    """Largest play after drawing each tile type in ``types`` (solver.mobility_draws)."""
    if melded_me:
        return solver.mobility_draws(table, hand, types)
    return solver.mobility_draws(_EMPTY, hand, types, min_points=rules.initial_meld)


def play_mobilities(hand, table, plays) -> list[int]:
    """Largest next play after each play S in ``plays`` (melded once S is down), the
    mobility of the after-state (solver.forced_mobilities)."""
    return solver.forced_mobilities(table, hand, plays)

_VALUES = np.array([t % 13 + 1 for t in range(52)] + [30], dtype=np.float32)

# What a full-information critic sees on top of a player's own view (PLAN_V2 stage 3):
# for each opponent in turn order after the player, its rack (two planes), whether it
# could go out on its very next turn with the table as it is, and its largest play.
ORACLE_PER_OPP = 2 * NUM_TYPES + 2
ORACLE_EXTRA = MAX_OPP * ORACLE_PER_OPP           # 324
DIM_ORACLE = DIM_V2 + ORACLE_EXTRA                # 661


def color_permutation_index(dim: int) -> np.ndarray:
    """(24, dim) column maps, one per relabelling of the four colors: ``x[:, idx[i]]`` is the
    feature vector of the same position with the colors renamed by the i-th permutation.
    The rules treat every color alike, so that position is worth exactly the same (training
    on random relabellings = 24 times the data; PLAN_V2 stage 4). Only the tile planes
    move: rack values, rack sizes and the solver's mobility numbers do not depend on color."""
    import itertools

    starts = [k * NUM_TYPES for k in range(6)]                         # rack, table, unseen (x2)
    if dim == DIM_ORACLE:
        starts += [DIM_V2 + i * ORACLE_PER_OPP + j * NUM_TYPES for i in range(MAX_OPP) for j in range(2)]
    elif dim not in (DIM_V1, DIM_V2):
        raise ValueError(f"unknown feature dimension {dim}")
    perms = list(itertools.permutations(range(4)))
    idx = np.tile(np.arange(dim), (len(perms), 1))
    for i, perm in enumerate(perms):
        for s in starts:
            for c in range(4):
                idx[i, s + perm[c] * 13:s + perm[c] * 13 + 13] = np.arange(s + c * 13, s + c * 13 + 13)
    return idx


def recolor(counts, perm) -> list[int]:
    """Tile counts with color c renamed to ``perm[c]`` (jokers stay)."""
    out = [0] * NUM_TYPES
    for t, k in enumerate(counts):
        out[t if t == NUM_TYPES - 1 else perm[t // 13] * 13 + t % 13] += int(k)
    return out


def oracle_extra(rules: Rules, me: int, hands, table, melded) -> np.ndarray:
    """The hidden part of an after-state, for training only (``train.py``, ``oracle``):
    no agent that plays a game ever sees it. "Could go out" is exact: a melded opponent
    goes out if its whole rack plus the table can be laid out (``solver.max_placed``), an
    opponent that has not melded yet if its whole rack is a legal initial meld. With more
    than two players the opponents in between may still change the table first."""
    n = rules.num_players
    x = np.zeros(ORACLE_EXTRA, dtype=np.float32)
    for i in range(min(MAX_OPP, n - 1)):
        q = (me + 1 + i) % n
        k = i * ORACLE_PER_OPP
        h = np.asarray(hands[q], dtype=np.int16)
        x[k:k + 2 * NUM_TYPES] = _planes(h)
        size = int(h.sum())
        if size:
            rack = [int(c) for c in hands[q]]
            m = (solver.max_placed([int(c) for c in table], rack) if melded[q]
                 else solver.max_placed(_EMPTY, rack, rules.initial_meld))
            x[k + 2 * NUM_TYPES] = 1.0 if m == size else 0.0
            x[k + 2 * NUM_TYPES + 1] = m / 14.0
    return x


def _planes(c: np.ndarray) -> np.ndarray:
    return np.concatenate([(c >= 1), (c >= 2)]).astype(np.float32)


def encode(rules: Rules, me: int, hand, table, melded, hand_sizes, pool_size: int,
           version: int = 1, mobility_k: Optional[int] = None) -> np.ndarray:
    """``hand``/``table`` are count vectors *after* the move; ``hand_sizes`` likewise.
    ``mobility_k``: the size of the largest play from this rack, if already known."""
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
        x[k:k + N_MOBILITY] = (mobility(rules, h, t, bool(melded[me])) if mobility_k is None
                               else mobility_of(mobility_k, int(h.sum())))
    return x


def encode_draws(rules: Rules, me: int, hand, table, melded, hand_sizes, pool_size: int, version: int,
                 types, mobility_ks) -> np.ndarray:
    """``encode`` after drawing each tile type in ``types`` (one more copy in ``hand``, one
    tile fewer in the pool), one row per type, with the largest play after each draw given
    in ``mobility_ks`` (version >= 2). Only the drawn type's entries, the rack totals and the
    mobility differ between rows, so the rows are one encoding plus those changes; the
    result equals encoding each draw on its own."""
    h = np.asarray(hand, dtype=np.int16)
    x = encode(rules, me, hand, table, melded, hand_sizes, pool_size - 1, version,
               mobility_k=0 if version >= 2 else None)
    types = np.asarray(types, dtype=np.int64)
    X = np.repeat(x[None, :], len(types), axis=0)
    rows = np.arange(len(types))
    after = h[types] + 1                                   # copies on the rack after the draw
    X[rows, types] = 1.0                                   # rack plane ">= 1"
    X[rows, NUM_TYPES + types] = (after >= 2)              # rack plane ">= 2"
    deck = np.full(NUM_TYPES, rules.copies, dtype=np.int16)
    deck[-1] = rules.jokers
    left = (deck - h - np.asarray(table, dtype=np.int16))[types] - 1   # unseen after the draw
    X[rows, 4 * NUM_TYPES + types] = (left >= 1)           # unseen plane ">= 1"
    X[rows, 5 * NUM_TYPES + types] = (left >= 2)           # unseen plane ">= 2"
    n = int(h.sum()) + 1
    value_sum = int((h.astype(np.int64) * _VALUES.astype(np.int64)).sum())
    k = 6 * NUM_TYPES
    X[:, k] = n / 30.0
    X[rows, k + 1] = [float(value_sum + int(_VALUES[t])) / 150.0 for t in types]
    if version >= 2:
        X[:, DIM_V1:DIM_V1 + N_MOBILITY] = [mobility_of(int(m), n) for m in mobility_ks]
    return X
