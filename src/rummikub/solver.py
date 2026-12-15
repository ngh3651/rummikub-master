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

import os
import sys
from dataclasses import dataclass, field
from typing import Optional, Sequence, Union

from .sets import Placed
from .tiles import JOKER, MAX_VALUE, NUM_COLORS, NUM_TYPES, tile_type, value_of

NEG = float("-inf")

try:  # optional fast backend (rust/, built with maturin)
    import rummikub_core as _core
except ImportError:  # pragma: no cover - depends on the environment
    _core = None

DEFAULT_BACKEND = "python" if (_core is None or os.environ.get("RUMMIKUB_PURE_PYTHON")) else "rust"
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


def _upper_bounds(wpre: list[list[float]]) -> list[list[float]]:
    """ub[v][c]: max weight still obtainable from DP layer (v, c) on (c = 4: group stage).

    Computed with the same float operations as the Rust port so both prune alike.
    """
    pos = [0.0] * NUM_TYPES
    for t in range(NUM_TYPES):
        acc = 0.0
        pre = wpre[t]
        for k in range(len(pre) - 1):
            d = pre[k + 1] - pre[k]
            if d > 0.0:
                acc += d
        pos[t] = acc
    joker_ub = max(wpre[JOKER])
    ub = [[0.0] * (NUM_COLORS + 1) for _ in range(MAX_VALUE + 2)]
    nxt = joker_ub
    for v in range(MAX_VALUE, 0, -1):
        ub[v][NUM_COLORS] = nxt
        for c in range(NUM_COLORS - 1, -1, -1):
            nxt = nxt + pos[tile_type(c, v)]
            ub[v][c] = nxt
    return ub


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


def _steps_py(mandatory: Sequence[int], optional: Sequence[int], wpre: list[list[float]],
              min_points: int):
    """Pure-Python DP. Returns None or (best weight, jokers used, optimal path steps)."""
    Jm = mandatory[JOKER]
    Jt = Jm + optional[JOKER]
    use_pts = min_points > 0
    # Upper bound of what is still achievable from layer (v, c): the positive weights of
    # every optional tile not yet decided plus the best joker term. A node stops
    # exploring as soon as it reaches its bound (nothing can beat it). With nothing
    # optional the bound is 0, so pure feasibility stops at the first arrangement.
    ub = _upper_bounds(wpre)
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
        ubv = ub[v][c]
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
                    if best >= ubv:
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
                                if best >= ubv:
                                    break
                        if best >= ubv:
                            break
                    if best >= ubv:
                        break
                if best >= ubv:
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

    key = start
    steps: list[tuple] = []
    while key[0] <= MAX_VALUE:
        ch = choice[key]
        steps.append(((key[0], key[1]), ch[:-1] + (None,)))
        key = ch[-1]
    return best, key[3], steps


def _steps_rust(mandatory, optional, wpre, min_points):
    out = _core.solve_steps(list(mandatory), list(optional), wpre, min_points)
    if out is None:
        return None
    best, jused, raw = out
    steps = []
    for v, c, kind, a, b, c2, d, e, f6 in raw:
        if kind == 0:
            steps.append(((v, c), ("c", a, b, c2, d, e, f6, None)))
        else:
            steps.append(((v, c), ("g", a, b, None)))
    return best, jused, steps


def solve(
    mandatory: Sequence[int],
    optional: Sequence[int],
    weights: Weights = None,
    min_points: int = 0,
    with_arrangement: bool = True,
    backend: Optional[str] = None,
) -> Optional[SolveResult]:
    """Max-weight play. Returns None if the mandatory tiles alone can't be arranged.

    ``backend``: "rust" (fast, needs the ``rummikub_core`` extension), "python"
    (reference) or None = rust when available.
    """
    if len(mandatory) != NUM_TYPES or len(optional) != NUM_TYPES:
        raise ValueError("count vectors must have length 53")
    wpre = _prefix_weights(optional, weights)
    use_rust = (backend or DEFAULT_BACKEND) == "rust"
    if use_rust and _core is None:
        raise RuntimeError("rust backend requested but rummikub_core is not installed")
    out = (_steps_rust if use_rust else _steps_py)(mandatory, optional, wpre, min_points)
    if out is None:
        return None
    best, final_jused, steps = out
    used = [0] * NUM_TYPES
    for (v, c), ch in steps:
        if ch[0] == "c":
            t = tile_type(c, v)
            used[t] = ch[1] - mandatory[t]
    used[JOKER] = final_jused - mandatory[JOKER]
    arrangement: list[list[Placed]] = _build_arrangement(steps) if with_arrangement else []
    points = sum(value_of(rep) for st in arrangement for _, rep in st)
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


def mobility_draws(mandatory: Sequence[int], optional: Sequence[int], types: Sequence[int],
                   min_points: int = 0, backend: Optional[str] = None) -> list[int]:
    """For each tile type t in ``types``: the most ``optional`` tiles that can be placed
    (with every ``mandatory`` tile) when one more copy of t is optional, 0 if none.

    This is the "what if I draw t" question of the value agents' draw expectation. The
    Rust core answers all types from one forward pass and one shared memo (rust/src/lib.rs,
    ``mobility_draws_core``); the reference, and the fallback for cores without it (the
    browser), is one ``solve`` per type.
    """
    if len(mandatory) != NUM_TYPES or len(optional) != NUM_TYPES:
        raise ValueError("count vectors must have length 53")
    use_rust = (backend or DEFAULT_BACKEND) == "rust"
    if use_rust and _core is not None and hasattr(_core, "mobility_draws"):
        mand, opt = [int(c) for c in mandatory], [int(c) for c in optional]
        base = _last["base"] if _last["key"] == (tuple(mand), tuple(opt), min_points) else None
        res = _core.mobility_draws(mand, opt, [int(t) for t in types], min_points, base)
        return [0 if r is None else int(round(r)) for r in res]
    out = []
    for t in types:
        opt = [int(c) for c in optional]
        opt[t] += 1
        r = solve(mandatory, opt, None, min_points=min_points, with_arrangement=False, backend=backend)
        out.append(0 if r is None else r.num_used)
    return out


# A value agent asks about one position several times in a row: its candidate plays
# (best_plays, all weights 1 first), the mobility after each candidate (forced_mobilities)
# and after each draw (mobility_draws). For a melded player these are all one problem, so
# best_plays keeps what it found for the problem it last solved: the largest play (the
# draws' lower bound) and the mobility after each play. A hit needs the very same problem,
# so no answer changes.
_last: dict = {"key": None, "base": None, "after": {}}


def best_plays(mandatory: Sequence[int], optional: Sequence[int], weight_sets: Sequence[Weights],
               min_points: int = 0, backend: Optional[str] = None) -> list[Optional[list[int]]]:
    """``solve(mandatory, optional, w, min_points).used`` for each ``w`` in ``weight_sets``
    (None where infeasible). The Rust core lists the problem's reachable states once and
    answers every weight vector from that list (``best_plays_core``); the reference, and the
    fallback for cores without it (the browser), is one ``solve`` per vector."""
    if len(mandatory) != NUM_TYPES or len(optional) != NUM_TYPES:
        raise ValueError("count vectors must have length 53")
    use_rust = (backend or DEFAULT_BACKEND) == "rust"
    if use_rust and _core is not None and hasattr(_core, "best_plays"):
        mand, opt = [int(c) for c in mandatory], [int(c) for c in optional]
        # one weight per tile type (None = all 1); the core sums the copies' weights itself
        ws = [[1.0] * NUM_TYPES if w is None else w for w in weight_sets]
        try:
            res, after = _core.best_plays(mand, opt, ws, min_points, mobility=min_points == 0)
        except TypeError:  # weights given per copy: answered below, one solve per vector
            res = None
        if res is not None:
            base = next(((float("-inf") if r is None else r[0]) for w, r in zip(ws, res)
                         if all(x == 1 for x in w)), None)
            _last.update(key=(tuple(mand), tuple(opt), min_points), base=base,
                         after={tuple(r[1]): k for r, k in zip(res, after) if r is not None and k is not None})
            return [None if r is None else list(r[1]) for r in res]
    out: list[Optional[list[int]]] = []
    for w in weight_sets:
        r = solve(mandatory, optional, w, min_points, with_arrangement=False, backend=backend)
        out.append(None if r is None else r.used)
    return out


def forced_mobilities(mandatory: Sequence[int], optional: Sequence[int], plays: Sequence[Sequence[int]],
                      backend: Optional[str] = None) -> list[int]:
    """For each play S (a sub-multiset of ``optional``): the most tiles of the rest of
    ``optional`` that can be placed once S is on the table, i.e.
    ``solve(mandatory + S, optional - S).num_used`` (0 if None). This is the next-turn
    mobility after S, all S answered from one list of states in the Rust core
    (``forced_mobility_core``)."""
    if len(mandatory) != NUM_TYPES or len(optional) != NUM_TYPES:
        raise ValueError("count vectors must have length 53")
    use_rust = (backend or DEFAULT_BACKEND) == "rust"
    if use_rust and _core is not None and hasattr(_core, "forced_mobility"):
        mand, opt = [int(c) for c in mandatory], [int(c) for c in optional]
        plays = [tuple(int(c) for c in S) for S in plays]
        known = _last["after"] if _last["key"] == (tuple(mand), tuple(opt), 0) else {}
        todo = [list(S) for S in plays if S not in known]
        if todo:
            known = dict(known)
            for S, r in zip(todo, _core.forced_mobility(mand, opt, todo)):
                known[tuple(S)] = 0 if r is None else int(r)
        return [known[S] for S in plays]
    out = []
    for S in plays:
        r = solve([int(a) + int(b) for a, b in zip(mandatory, S)], [int(a) - int(b) for a, b in zip(optional, S)],
                  None, with_arrangement=False, backend=backend)
        out.append(0 if r is None else r.num_used)
    return out
