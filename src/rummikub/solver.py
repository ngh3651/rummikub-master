"""Exact Rummikub arrangement solver (pure-Python reference implementation).

Problem: given *mandatory* tiles (the table: every one of them must end up in a valid
set) and *optional* tiles (the player's rack), pick a sub-multiset ``S`` of the
optional tiles and arrange ``mandatory + S`` into valid groups/runs so that a
linear objective ``sum(weights[t][k])`` over the chosen optional copies is maximal.

* weights = 1 for every tile  -> play as many tiles as possible
* weights = tile values       -> play as many points as possible
* weights = learned scores    -> structured policy output (perturb-and-MAP)

The algorithm is the dynamic programme of van Rijn, Takes & Vis, "The Complexity of
Rummikub Problems" (BNAIC 2015, arXiv:1604.07553), extended with: mandatory vs.
optional tiles (table constraint), jokers as wildcards, an optional minimum-points
constraint (initial meld), arbitrary per-copy weights, and reconstruction of an
explicit arrangement.

Values are processed 1..13. For every colour the state keeps how many *open runs*
have length 1, 2 and >=3. Runs of length 1 or 2 are forced to continue; runs of
length >=3 may continue or close. Tiles of the current value that are not used to
continue/start runs go into groups at that value. To keep the branching small the
four colours of one value are processed one layer at a time ("broken profile"); the
group stage after the last colour only needs the number of real tiles put into
groups, the largest per-colour count and the number of jokers.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Optional, Sequence, Union

from .sets import Placed
from .tiles import JOKER, MAX_VALUE, NUM_COLORS, NUM_TYPES, tile_type, value_of

NEG = float("-inf")
Weights = Union[None, Sequence[float], Sequence[Sequence[float]]]


@dataclass
class SolveResult:
    used: list[int]                      # count vector of optional tiles used (the play S)
    weight: float                        # objective value
    points: int                          # face value of all placed tiles (jokers = represented)
    arrangement: list[list[Placed]] = field(default_factory=list)

    @property
    def num_used(self) -> int:
        return sum(self.used)


def _prefix_weights(optional: Sequence[int], weights: Weights) -> list[list[float]]:
    pre: list[list[float]] = []
    for t in range(NUM_TYPES):
        n = optional[t]
        if weights is None:
            per_copy = [1.0] * n
        else:
            w = weights[t]
            if isinstance(w, (int, float)):
                per_copy = [float(w)] * n
            else:
                per_copy = [float(w[k]) for k in range(n)]
        acc = [0.0]
        for x in per_copy:
            acc.append(acc[-1] + x)
        pre.append(acc)
    return pre


def _groups_feasible(R: int, maxg: int, jg: int) -> int:
    """Return a number of groups k that fits, or -1.

    R real tiles (at most ``maxg`` of one colour) plus ``jg`` jokers must form k
    groups of size 3..4 with distinct colours and >=1 real tile each.
    """
    if R == 0:
        return 0 if jg == 0 else -1
    G = R + jg
    for k in range(max(maxg, 1), R + 1):
        if 3 * k <= G <= 4 * k:
            return k
        if 3 * k > G:
            break
    return -1


def solve(
    mandatory: Sequence[int],
    optional: Sequence[int],
    weights: Weights = None,
    min_points: int = 0,
    with_arrangement: bool = True,
) -> Optional[SolveResult]:
    """Max-weight play. Returns None if the mandatory tiles alone can't be arranged."""
    if len(mandatory) != NUM_TYPES or len(optional) != NUM_TYPES:
        raise ValueError("count vectors must have length 53")
    Jm = mandatory[JOKER]
    Jt = Jm + optional[JOKER]
    wpre = _prefix_weights(optional, weights)
    use_pts = min_points > 0
    # With nothing optional every feasible arrangement has value 0, so the first one
    # found is optimal: stop searching as soon as one is found (pure feasibility).
    early = sum(optional) == 0
    # cap[c][v] = how many real tiles of colour c, value v exist at all (v = 14, 15 -> 0);
    # used to prune runs that can never be completed.
    cap = [[0] * (MAX_VALUE + 3) for _ in range(NUM_COLORS)]
    for cc in range(NUM_COLORS):
        for vv in range(1, MAX_VALUE + 1):
            tt = tile_type(cc, vv)
            cap[cc][vv] = mandatory[tt] + optional[tt]

    memo: dict[tuple, float] = {}
    choice: dict[tuple, tuple] = {}

    def f(v: int, c: int, state: tuple, jused: int, pts: int, R: int, maxg: int) -> float:
        if v > MAX_VALUE:
            for cc in range(NUM_COLORS):
                if state[3 * cc] or state[3 * cc + 1]:
                    return NEG
            if jused < Jm or pts < min_points:
                return NEG
            return wpre[JOKER][jused - Jm]
        key = (v, c, state, jused, pts, R, maxg)
        got = memo.get(key)
        if got is not None:
            return got
        best = NEG
        best_choice = None
        jrem = Jt - jused
        if c == NUM_COLORS:
            # group stage for value v
            for jg in range(jrem + 1):
                k = _groups_feasible(R, maxg, jg)
                if k < 0:
                    continue
                npts = min(min_points, pts + v * jg) if use_pts else 0
                val = f(v + 1, 0, state, jused + jg, npts, 0, 0)
                if val > best:
                    best = val
                    best_choice = ("g", jg, k, (v + 1, 0, state, jused + jg, npts, 0, 0))
                    if early:
                        break
        else:
            t = tile_type(c, v)
            m = mandatory[t]
            o = optional[t]
            i = 3 * c
            n1, n2, n3 = state[i], state[i + 1], state[i + 2]
            forced = n1 + n2
            wt = wpre[t]
            cap1 = cap[c][v + 1]
            cap2 = cap[c][v + 2]
            for u in range(m, m + o + 1):
                if forced > u + jrem:
                    continue
                wgain = wt[u - m]
                for e3 in range(n3 + 1):
                    base = forced + e3
                    smax = 0 if v >= MAX_VALUE - 1 else u + jrem - base
                    for s in range(smax + 1):
                        cons = base + s
                        nstate = state[:i] + (s, n1, n2 + e3) + state[i + 3:]
                        for r in range(max(0, cons - jrem), min(u, cons) + 1):
                            j = cons - r
                            jleft = jrem - j
                            # look-ahead: runs of length 1/2 after this value need tiles
                            # at v+1 (and new runs also at v+2); jokers can stand in.
                            if s + n1 > cap1 + jleft or s > cap2 + jleft:
                                continue
                            g = u - r
                            npts = min(min_points, pts + v * (u + j)) if use_pts else 0
                            nkey = (v, c + 1, nstate, jused + j, npts, R + g, g if g > maxg else maxg)
                            val = wgain + f(*nkey)
                            if val > best:
                                best = val
                                best_choice = ("c", u, e3, s, r, j, g, nkey)
                                if early:
                                    break
                        if early and best > NEG:
                            break
                    if early and best > NEG:
                        break
                if early and best > NEG:
                    break
        memo[key] = best
        if best_choice is not None:
            choice[key] = best_choice
        return best

    start = (1, 0, (0,) * (3 * NUM_COLORS), 0, 0, 0, 0)
    old_limit = sys.getrecursionlimit()
    if old_limit < 2000:
        sys.setrecursionlimit(2000)
    best = f(*start)
    if best == NEG:
        return None

    # Walk the choices to recover what was used and (optionally) the arrangement.
    used = [0] * NUM_TYPES
    key = start
    steps: list[tuple] = []
    while key[0] <= MAX_VALUE:
        ch = choice[key]
        steps.append((key, ch))
        key = ch[-1]
    final_jused = key[3]
    for (v, c, *_), ch in steps:
        if ch[0] == "c":
            t = tile_type(c, v)
            used[t] = ch[1] - mandatory[t]
    used[JOKER] = final_jused - Jm

    arrangement: list[list[Placed]] = []
    if with_arrangement:
        arrangement = _build_arrangement(steps)
    points = sum(value_of(rep) for st in arrangement for _, rep in st) if with_arrangement else 0
    return SolveResult(used=used, weight=best, points=points, arrangement=arrangement)


def _build_arrangement(steps: list[tuple]) -> list[list[Placed]]:
    finished: list[list[Placed]] = []
    open_runs = [{1: [], 2: [], 3: []} for _ in range(NUM_COLORS)]
    group_pool = [0] * NUM_COLORS
    for key, ch in steps:
        v, c = key[0], key[1]
        if ch[0] == "c":
            _, u, e3, s, r, j, g, _ = ch
            t = tile_type(c, v)
            o = open_runs[c]
            cont3 = o[3][:e3]
            finished.extend(o[3][e3:])
            new_runs: list[list[Placed]] = [[] for _ in range(s)]
            targets = o[1] + o[2] + cont3 + new_runs
            for idx, run in enumerate(targets):
                run.append((t if idx < r else JOKER, t))
            open_runs[c] = {1: new_runs, 2: o[1], 3: o[2] + cont3}
            group_pool[c] = g
        else:
            _, jg, k, _ = ch
            if k > 0:
                groups: list[list[Placed]] = [[] for _ in range(k)]
                order = sorted(range(NUM_COLORS), key=lambda cc: -group_pool[cc])
                for cc in order:
                    cnt = group_pool[cc]
                    if cnt == 0:
                        continue
                    targets = sorted(range(k), key=lambda gi: len(groups[gi]))[:cnt]
                    tt = tile_type(cc, v)
                    for gi in targets:
                        groups[gi].append((tt, tt))
                for _ in range(jg):
                    gi = min(range(k), key=lambda x: len(groups[x]))
                    present = {rep // MAX_VALUE for _, rep in groups[gi]}
                    missing = next(cc for cc in range(NUM_COLORS) if cc not in present)
                    groups[gi].append((JOKER, tile_type(missing, v)))
                finished.extend(groups)
            group_pool = [0] * NUM_COLORS
    for c in range(NUM_COLORS):
        for bucket in (1, 2, 3):
            finished.extend(open_runs[c][bucket])
    return finished


# ---------------------------------------------------------------------------
# Convenience wrappers
# ---------------------------------------------------------------------------

_EMPTY = (0,) * NUM_TYPES


def can_arrange(tiles: Sequence[int]) -> bool:
    """Can *all* of these tiles be partitioned into valid sets?"""
    if sum(tiles) == 0:
        return True
    return solve(tiles, _EMPTY, with_arrangement=False) is not None


def arrange(tiles: Sequence[int]) -> Optional[list[list[Placed]]]:
    res = solve(tiles, _EMPTY)
    return None if res is None else res.arrangement


def can_meld(tiles: Sequence[int], min_points: int) -> bool:
    """Can exactly these tiles form an initial meld worth at least ``min_points``?

    Joker values count as the tile they represent; the DP searches over that too.
    """
    if sum(tiles) == 0:
        return False
    return solve(tiles, _EMPTY, min_points=min_points, with_arrangement=False) is not None
