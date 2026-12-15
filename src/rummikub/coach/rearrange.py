"""Fewest-drags rearrangement of the table, as an integer programme.

The engine decides *which* rack tiles to put down (the play ``S``); the exact solver
then says the table ``T + S`` can be split into valid sets. But a person has to
reach that split by dragging tiles one at a time within the turn timer, and many
different splits use the same tiles. This module picks the split a person can
reach with the fewest drags.

Model
-----
* The table currently shows sets ``C_1..C_m`` (ordered tiles, as on screen).
* A *target* set may be **anchored** to one current set. The tiles they share stay
  where they are; every other tile of the target has to be dragged in.
* A current run may also be **split** at one tile: the tile leaves, and the left
  and right pieces become two anchors (taking R4 out of R1-R7 leaves R1-R3 and
  R5-R7 standing with a single drag).
* Every rack tile that is played is one drag.

So ``drags = |T| - kept + |S|`` and we maximise ``kept``. Variables (in the spirit
of den Hertog & Hulshof, *Solving Rummikub problems by integer linear programming*,
2006):

* ``x_p`` - how many copies of valid set pattern ``p`` the final table uses
  (tile conservation: every tile of ``T + S`` is used exactly once),
* ``z_{p,a}`` - a copy of ``p`` is anchored to anchor ``a`` (gain = shared tiles),
* ``m_{c,mode}`` - current set ``c`` is kept whole or split at a position,
* optionally ``y_t`` - how many rack tiles of type ``t`` to play (free mode, used to
  propose "simpler" plays that trade tiles for fewer drags).

Solved with HiGHS through ``scipy.optimize.milp``. Without SciPy (the phone app)
``repair.py`` searches for small changes to the table as it stands and keeps whole
sets standing greedily; the best of those and of the old fallback (the DP solver's
arrangement plus greedy anchoring) is used - legal, and usually as short as the ILP.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from .. import solver
from ..sets import Placed
from ..tiles import JOKER, MAX_VALUE, NUM_COLORS, NUM_TYPES, Counts, color_of, tile_type, value_of

try:  # optional dependency (pip install rummikub-master[coach])
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix
except ImportError:  # pragma: no cover - depends on the environment
    milp = None


# ---------------------------------------------------------------------------- patterns

@dataclass(frozen=True)
class Pattern:
    placed: tuple[Placed, ...]          # display order (runs ascending), jokers carry what they represent
    counts: tuple[tuple[int, int], ...]  # sorted (tile type, copies), joker = 52
    is_run: bool

    @property
    def size(self) -> int:
        return len(self.placed)

    def count(self, t: int) -> int:
        for tt, n in self.counts:
            if tt == t:
                return n
        return 0


def _key(real: Sequence[int], nj: int) -> tuple:
    return tuple(sorted(real)), nj


def _mk(real: Sequence[int], placed: Sequence[Placed], nj: int, is_run: bool) -> Pattern:
    cnt: dict[int, int] = {}
    for t in real:
        cnt[t] = cnt.get(t, 0) + 1
    if nj:
        cnt[JOKER] = nj
    return Pattern(tuple(placed), tuple(sorted(cnt.items())), is_run)


def enumerate_patterns(universe: Sequence[int]) -> list[Pattern]:
    """Every valid set (as a tile multiset) that can be built from ``universe``."""
    J = min(universe[JOKER], 2)
    seen: dict[tuple, Pattern] = {}
    # runs
    for c in range(NUM_COLORS):
        for s in range(1, MAX_VALUE + 1):
            for L in range(3, MAX_VALUE - s + 2):
                vals = list(range(s, s + L))
                missing = [i for i, v in enumerate(vals) if universe[tile_type(c, v)] == 0]
                if len(missing) > J:
                    break
                avail = [i for i in range(L) if i not in missing]
                for e in range(0, J - len(missing) + 1):
                    for extra in itertools.combinations(avail, e):
                        jpos = set(missing) | set(extra)
                        if len(jpos) >= L:
                            continue
                        real = [tile_type(c, vals[i]) for i in range(L) if i not in jpos]
                        k = _key(real, len(jpos))
                        if k in seen:
                            continue
                        placed = [(JOKER if i in jpos else tile_type(c, v), tile_type(c, v))
                                  for i, v in enumerate(vals)]
                        seen[k] = _mk(real, placed, len(jpos), True)
    # groups
    for v in range(1, MAX_VALUE + 1):
        avail = [c for c in range(NUM_COLORS) if universe[tile_type(c, v)] > 0]
        for r in range(1, len(avail) + 1):
            for cols in itertools.combinations(avail, r):
                for nj in range(0, J + 1):
                    if not 3 <= r + nj <= 4:
                        continue
                    real = [tile_type(c, v) for c in cols]
                    k = _key(real, nj)
                    if k in seen:
                        continue
                    free = [c for c in range(NUM_COLORS) if c not in cols]
                    placed = [(t, t) for t in real] + [(JOKER, tile_type(free[i], v)) for i in range(nj)]
                    seen[k] = _mk(real, placed, nj, False)
    return list(seen.values())


# ---------------------------------------------------------------------------- results

@dataclass(frozen=True)
class Anchor:
    """A piece of current set ``set_index``: tiles ``[lo, hi)`` stay where they are."""

    set_index: int
    lo: int
    hi: int


@dataclass
class TargetSet:
    placed: tuple[Placed, ...]
    anchor: Optional[Anchor] = None
    kept: int = 0                      # tiles shared with the anchor (stay in place)

    @property
    def tiles(self) -> list[int]:
        return [t for t, _ in self.placed]


@dataclass
class Rearrangement:
    targets: list[TargetSet]
    played: Counts                     # rack tiles put down
    kept: int                          # table tiles that stay in place
    table_size: int
    optimal: bool
    method: str
    seconds: float = 0.0
    stats: dict = field(default_factory=dict)

    @property
    def num_played(self) -> int:
        return sum(self.played)

    @property
    def drags(self) -> int:
        """Lower bound on single-tile drags (steps.py may need a few more for space)."""
        return self.table_size - self.kept + self.num_played


def _counts(tiles: Sequence[int]) -> Counts:
    c = [0] * NUM_TYPES
    for t in tiles:
        c[t] += 1
    return c


def _is_run_like(tiles: Sequence[int]) -> bool:
    real = [t for t in tiles if t != JOKER]
    return len({color_of(t) for t in real}) == 1 and len({value_of(t) for t in real}) == len(real) > 1


def _anchors(current: Sequence[Sequence[int]]) -> tuple[list[Anchor], list[list[list[int]]]]:
    """Anchors and, per current set, its modes (each mode = list of anchor indices)."""
    anchors: list[Anchor] = []
    modes: list[list[list[int]]] = []
    for i, s in enumerate(current):
        ms = []
        anchors.append(Anchor(i, 0, len(s)))
        ms.append([len(anchors) - 1])
        if len(s) >= 3 and _is_run_like(s):
            for k in range(1, len(s) - 1):
                anchors.append(Anchor(i, 0, k))
                anchors.append(Anchor(i, k + 1, len(s)))
                ms.append([len(anchors) - 2, len(anchors) - 1])
        modes.append(ms)
    return anchors, modes


def _gain(p: Pattern, piece: Counts) -> int:
    return sum(min(n, piece[t]) for t, n in p.counts)


def _pattern_of(placed: Sequence[Placed]) -> Pattern:
    """A laid-out set (e.g. from ``solver.arrange``) as a Pattern."""
    real = [t for t, _ in placed if t != JOKER]
    reps = [r for _, r in placed]
    is_run = len(reps) > 1 and len({color_of(r) for r in reps}) == 1 and \
        len({value_of(r) for r in reps}) == len(reps)
    return _mk(real, placed, len(placed) - len(real), is_run)


# ---------------------------------------------------------------------------- planners

def plan(
    current: Sequence[Sequence[int]],
    rack: Sequence[int],
    play: Optional[Sequence[int]] = None,
    *,
    play_weight: Optional[Sequence[float]] = None,
    drag_cost: float = 1.0,
    melded: bool = True,
    min_points: int = 30,
    time_limit: float = 5.0,
    gain_fn: Optional[Callable[[Pattern, Anchor], int]] = None,
) -> Optional[Rearrangement]:
    """Fewest-drag arrangement of ``table + play``.

    ``current``: the table's sets as on screen (ordered tile lists).
    ``play``: rack tiles to put down (count vector). If None, the planner also
    chooses the play, maximising ``sum(play_weight[t] * played_t) - drag_cost * moved``
    where ``moved`` counts table tiles that have to be dragged (``play_weight``
    defaults to 1 per tile). A high ``drag_cost`` proposes simpler plays.
    ``melded=False``: the initial meld - the table may not be touched and the
    played tiles alone must be worth ``min_points``.
    ``gain_fn(pattern, anchor)``: how many tiles really stay in place if that
    pattern grows out of that anchor (default: shared tiles). ``steps.py`` passes a
    board-aware version that knows about walls, gaps and margins on the grid.
    Returns None if no legal arrangement exists.
    """
    if play is not None and any(p > r for p, r in zip(play, rack)):
        raise ValueError("play is not a subset of the rack")
    if not melded:
        return _plan_initial_meld(current, rack, play, min_points)
    if milp is None:
        if play is None:
            res = solver.solve(_counts([t for s in current for t in s]), list(rack), play_weight)
            if res is None:
                return None
            play = res.used
        return _plan_without_ilp(current, play, gain_fn, time_limit)
    return _plan_ilp(current, rack, play, play_weight, drag_cost, time_limit, gain_fn)


SEARCH_SECONDS = 0.15   # time cap for repair.plan_search when there is no ILP solver


def _plan_without_ilp(current, play, gain_fn, time_limit) -> Optional[Rearrangement]:
    """Best of the search planners in ``repair.py`` and the old fallback (most tiles kept)."""
    from .repair import plan_keep, plan_search  # repair imports this module

    t0 = time.perf_counter()
    best = None
    for make in (lambda: plan_search(current, play, gain_fn, time_limit=min(time_limit, SEARCH_SECONDS)),
                 lambda: plan_keep(current, play, gain_fn),
                 lambda: _plan_fallback(current, play, gain_fn)):
        r = make()
        if r is not None and (best is None or r.kept > best.kept):
            best = r
        if best is not None and best.optimal:
            break
    if best is not None:
        best.seconds = time.perf_counter() - t0
    return best


def _plan_initial_meld(current, rack, play, min_points) -> Optional[Rearrangement]:
    table_size = sum(len(s) for s in current)
    if play is None:
        res = solver.solve([0] * NUM_TYPES, list(rack), None, min_points=min_points)
    else:
        res = solver.solve(list(play), [0] * NUM_TYPES, None)
        if res is not None and res.points < min_points:
            return None
    if res is None:
        return None
    used = list(play) if play is not None else res.used
    targets = [TargetSet(tuple(s)) for s in res.arrangement]
    return Rearrangement(targets, used, table_size, table_size, True, "initial-meld")


def _plan_fallback(current, play, gain_fn=None) -> Optional[Rearrangement]:
    t0 = time.perf_counter()
    table = _counts([t for s in current for t in s])
    arr = solver.arrange([a + b for a, b in zip(table, play)])
    if arr is None:
        return None
    targets = [TargetSet(tuple(s)) for s in arr]
    pieces = [_counts(s) for s in current]
    pairs = []
    for ti, tg in enumerate(targets):
        tc = _counts([t for t, _ in tg.placed])
        for ci, pc in enumerate(pieces):
            g = sum(min(a, b) for a, b in zip(tc, pc))
            if g and gain_fn is not None:
                g = min(g, gain_fn(_pattern_of(tg.placed), Anchor(ci, 0, len(current[ci]))))
            if g:
                pairs.append((g, ti, ci))
    pairs.sort(reverse=True)
    used_t, used_c, kept = set(), set(), 0
    for g, ti, ci in pairs:
        if ti in used_t or ci in used_c:
            continue
        used_t.add(ti)
        used_c.add(ci)
        targets[ti].anchor = Anchor(ci, 0, len(current[ci]))
        targets[ti].kept = g
        kept += g
    return Rearrangement(targets, list(play), kept, sum(table), False, "fallback",
                         time.perf_counter() - t0)


def _plan_ilp(current, rack, play, play_weight, drag_cost, time_limit, gain_fn) -> Optional[Rearrangement]:
    t0 = time.perf_counter()
    table = _counts([t for s in current for t in s])
    table_size = sum(table)
    free_mode = play is None
    extra = list(rack) if free_mode else list(play)
    universe = [a + b for a, b in zip(table, extra)]
    patterns = enumerate_patterns(universe)
    anchors, modes = _anchors(current)
    piece_counts = [_counts(current[a.set_index][a.lo:a.hi]) for a in anchors]

    P = len(patterns)
    y_types = [t for t in range(NUM_TYPES) if free_mode and rack[t] > 0]
    Y = len(y_types)
    zs: list[tuple[int, int, int]] = []          # (pattern, anchor, gain)
    by_type: dict[int, list[int]] = {}
    for pi, p in enumerate(patterns):
        for t, _ in p.counts:
            by_type.setdefault(t, []).append(pi)
    for ai, pc in enumerate(piece_counts):
        cand = set()
        for t in range(NUM_TYPES):
            if pc[t]:
                cand.update(by_type.get(t, ()))
        for pi in cand:
            g = _gain(patterns[pi], pc)
            if g and gain_fn is not None:
                g = min(g, gain_fn(patterns[pi], anchors[ai]))
            if g:
                zs.append((pi, ai, g))
    Z = len(zs)
    mode_list = [(ci, mi) for ci, ms in enumerate(modes) for mi in range(len(ms))]
    mode_index = {cm: i for i, cm in enumerate(mode_list)}
    M = len(mode_list)
    n = P + Y + Z + M
    ox, oy, oz, om = 0, P, P + Y, P + Y + Z

    # objective (minimise)
    eps = 1e-3
    c = np.zeros(n)
    c[ox:ox + P] = eps                              # prefer fewer sets on ties
    w = play_weight if play_weight is not None else [1.0] * NUM_TYPES
    for j, t in enumerate(y_types):
        c[oy + j] = -float(w[t])
    for k, (_, _, g) in enumerate(zs):
        c[oz + k] = -(drag_cost if free_mode else 1.0) * g

    rows, cols, vals, lb, ub = [], [], [], [], []
    r = 0
    # tile conservation
    for t in range(NUM_TYPES):
        if universe[t] == 0:
            continue
        for pi in by_type.get(t, ()):
            rows.append(r); cols.append(ox + pi); vals.append(patterns[pi].count(t))
        if t in y_types:
            rows.append(r); cols.append(oy + y_types.index(t)); vals.append(-1)
            lb.append(table[t]); ub.append(table[t])
        else:
            lb.append(universe[t]); ub.append(universe[t])
        r += 1
    # each pattern copy anchored at most once
    zp: dict[int, list[int]] = {}
    za: dict[int, list[int]] = {}
    for k, (pi, ai, _) in enumerate(zs):
        zp.setdefault(pi, []).append(k)
        za.setdefault(ai, []).append(k)
    for pi, ks in zp.items():
        for k in ks:
            rows.append(r); cols.append(oz + k); vals.append(1)
        rows.append(r); cols.append(ox + pi); vals.append(-1)
        lb.append(-np.inf); ub.append(0)
        r += 1
    # each anchor used at most once, and only if its mode is chosen
    mode_of_anchor = {}
    for mi, (ci, j) in enumerate(mode_list):
        for ai in modes[ci][j]:
            mode_of_anchor[ai] = mi
    for ai, ks in za.items():
        for k in ks:
            rows.append(r); cols.append(oz + k); vals.append(1)
        rows.append(r); cols.append(om + mode_of_anchor[ai]); vals.append(-1)
        lb.append(-np.inf); ub.append(0)
        r += 1
    # one mode per current set
    for ci, ms in enumerate(modes):
        for j in range(len(ms)):
            rows.append(r); cols.append(om + mode_index[(ci, j)]); vals.append(1)
        lb.append(0); ub.append(1)
        r += 1

    A = coo_matrix((vals, (rows, cols)), shape=(r, n)).tocsr()
    lo = np.zeros(n)
    hi = np.ones(n)
    for pi, p in enumerate(patterns):
        cap = min(universe[t] // k for t, k in p.counts)
        hi[ox + pi] = cap
    for j, t in enumerate(y_types):
        hi[oy + j] = rack[t]
    res = milp(c, integrality=np.ones(n), bounds=Bounds(lo, hi),
               constraints=LinearConstraint(A, np.array(lb), np.array(ub)),
               options={"time_limit": time_limit, "disp": False})
    if res.x is None:
        return None
    x = np.round(res.x).astype(int)

    played = [0] * NUM_TYPES
    if free_mode:
        for j, t in enumerate(y_types):
            played[t] = int(x[oy + j])
    else:
        played = list(play)
    copies: list[list[Optional[tuple[Anchor, int]]]] = [[] for _ in range(P)]
    for k, (pi, ai, g) in enumerate(zs):
        if x[oz + k]:
            copies[pi].append((anchors[ai], g))
    targets: list[TargetSet] = []
    kept = 0
    for pi, p in enumerate(patterns):
        nx = int(x[ox + pi])
        anchored = copies[pi]
        for j in range(nx):
            if j < len(anchored):
                a, g = anchored[j]
                targets.append(TargetSet(p.placed, a, g))
                kept += g
            else:
                targets.append(TargetSet(p.placed))
    return Rearrangement(
        targets, played, kept, table_size, optimal=(res.status == 0), method="ilp",
        seconds=time.perf_counter() - t0,
        stats={"patterns": P, "anchor_vars": Z, "anchors": len(anchors)},
    )
