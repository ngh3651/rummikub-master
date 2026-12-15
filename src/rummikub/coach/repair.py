"""Fewest-drags rearrangement without an ILP solver (the phone has no SciPy/HiGHS).

``rearrange.plan`` minimises drags exactly with an integer programme. On the phone
there is no SciPy, and the old fallback - lay the whole table out again with the DP
solver, then keep whatever happens to match - often moved tiles that could have
stayed (adding a black 1 to a 1-group took 4 drags instead of 1).

Two planners here work from the other end: start from the table as it is and change
as little as possible.

``plan_search`` (small changes, exact within its vocabulary)
    Every set on the table either stays as it is (and may grow: tiles added at the
    ends of a run, a missing colour added to a group, a hole refilled), gives a few
    tiles away (the end of a run, a tile of a group, a joker, a middle tile - which
    leaves a hole to refill or splits a run in two), or is broken up. The tiles given
    away join the played tiles in a *pool*; some of the pool grows the pieces that
    stay, the rest must form new sets on its own (the exact DP solver decides).
    Table tiles that move cost drags, so it tries none first (pure growth and new
    sets), then one, two, three (iterative deepening). For one choice of give-aways a
    small dynamic programme over the pieces decides which pool tiles grow which piece.

``plan_keep`` (any change, greedy)
    Keeps whole sets standing one by one as long as everything else can still be
    laid out, then lays out the rest with the DP solver and leaves in place whatever
    of it already stands there. Handles long chains of changes the search gives up on.

``rearrange.plan`` runs both (and the old fallback) and keeps the best.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from .. import solver
from ..sets import Placed
from ..tiles import JOKER, MAX_VALUE, NUM_COLORS, NUM_TYPES, Counts, color_of, tile_type, value_of
from .board import is_valid_ordered
from .rearrange import Anchor, Pattern, Rearrangement, TargetSet, _counts, _pattern_of

GainFn = Callable[[Pattern, Anchor], int]


# ---------------------------------------------------------------------------- readings

def run_reading(tiles: Sequence[Optional[int]]) -> Optional[tuple[int, int]]:
    """``(colour, value of the first cell)`` if the tiles, left to right, are (part of)
    a run. ``None`` entries are empty cells inside it."""
    real = [(i, t) for i, t in enumerate(tiles) if t is not None and t != JOKER]
    if not real:
        return None
    colours = {color_of(t) for _, t in real}
    base = {value_of(t) - i for i, t in real}
    if len(colours) != 1 or len(base) != 1:
        return None
    b = base.pop()
    if b < 1 or b + len(tiles) - 1 > MAX_VALUE:
        return None
    return colours.pop(), b


def group_reading(tiles: Sequence[int]) -> Optional[int]:
    """The value if the tiles are (part of) a group: one value, distinct colours, at most 4."""
    real = [t for t in tiles if t != JOKER]
    if not real or len(tiles) > 4:
        return None
    values = {value_of(t) for t in real}
    colours = [color_of(t) for t in real]
    if len(values) != 1 or len(set(colours)) != len(colours):
        return None
    return values.pop()


def _related(t: int, u: int) -> bool:
    """Could ``t`` and ``u`` sit in one set?"""
    if t == JOKER or u == JOKER:
        return True
    if value_of(t) == value_of(u):
        return color_of(t) != color_of(u)
    return color_of(t) == color_of(u) and abs(value_of(t) - value_of(u)) <= 2


def _group_placed(tiles: Sequence[int], v: int) -> tuple[Placed, ...]:
    real = [t for t in tiles if t != JOKER]
    free = [c for c in range(NUM_COLORS) if c not in {color_of(t) for t in real}]
    nj = len(tiles) - len(real)
    return tuple((t, t) for t in real) + tuple((JOKER, tile_type(free[q], v)) for q in range(nj))


def _placed_of(tiles: Sequence[int]) -> tuple[Placed, ...]:
    """A valid set as laid out on screen -> pattern (jokers carry what they stand for)."""
    v = group_reading(tiles)
    if v is not None and len({value_of(t) for t in tiles if t != JOKER}) == 1 and \
            len([t for t in tiles if t != JOKER]) > 1:
        return _group_placed(tiles, v)           # two or more real tiles of one value: a group
    rr = run_reading(tiles)
    if rr is not None:
        c, b = rr
        return tuple((t, tile_type(c, b + j)) for j, t in enumerate(tiles))
    return _group_placed(tiles, v)


# ---------------------------------------------------------------------------- pieces

@dataclass(frozen=True)
class _Piece:
    """What stays of a table set. Pool tiles may be added to it."""

    anchor: Anchor
    run: bool
    cells: tuple[Optional[int], ...]   # run: tile of each value lo, lo+1, ... (None = hole to refill)
    colour: int = 0                    # run
    lo: int = 0                        # run: value of cells[0]
    value: int = 0                     # group
    grow_left: bool = True             # run: may grow below lo (False next to a split gap)
    grow_right: bool = True

    @property
    def size(self) -> int:
        return sum(1 for t in self.cells if t is not None)

    @property
    def complete(self) -> bool:
        return len(self.cells) >= 3 and all(t is not None for t in self.cells)

    def placed(self) -> tuple[Placed, ...]:
        """The piece as it stands (only meaningful when complete)."""
        if self.run:
            return tuple((t, tile_type(self.colour, self.lo + j)) for j, t in enumerate(self.cells))
        return _group_placed([t for t in self.cells if t is not None], self.value)


@dataclass(frozen=True)
class _Option:
    loss: int                          # table tiles of this set that leave their cells
    removed: tuple[int, ...]
    pieces: tuple[_Piece, ...]


def _segments(positions: Sequence[int]) -> list[tuple[int, int]]:
    segs: list[tuple[int, int]] = []
    for p in positions:
        if segs and segs[-1][1] == p:
            segs[-1] = (segs[-1][0], p + 1)
        else:
            segs.append((p, p + 1))
    return segs


def _options(i: int, tiles: Sequence[int], max_give: int, relevant: Sequence[int],
             valid: bool) -> list[_Option]:
    """What set ``i`` may keep and give away, cheapest first; the last option breaks it up.

    Only tiles that could sit in a set with a ``relevant`` tile (the played tiles) are
    given away - anything else could not help them.
    """
    tiles = tuple(tiles)
    n = len(tiles)
    whole = Anchor(i, 0, n)
    rr = run_reading(tiles)
    out: dict[tuple, _Option] = {}

    def add(loss: int, removed: Sequence[int], pieces: Sequence[_Piece]) -> None:
        if any(all(t is None or t == JOKER for t in p.cells) for p in pieces):
            return  # a piece needs a real tile to say what it is
        key = (tuple(sorted(removed)), tuple(pieces))
        if key not in out:
            out[key] = _Option(loss, tuple(removed), tuple(pieces))

    def useful(t: int) -> bool:
        return t == JOKER or any(_related(t, u) for u in relevant)

    if rr is not None:
        add(0, (), [_Piece(whole, True, tiles, colour=rr[0], lo=rr[1])])
    v = group_reading(tiles)
    if v is not None:
        add(0, (), [_Piece(whole, False, tiles, value=v)])
    for r in range(1, min(max_give, n - 1) + 1):
        for gone in itertools.combinations(range(n), r):
            removed = [tiles[j] for j in gone]
            if not all(useful(t) for t in removed):
                continue
            rem = [j for j in range(n) if j not in gone]
            first, last = rem[0], rem[-1]
            if rr is not None:                                     # still a run, holes refilled
                cells = tuple(None if j in gone else tiles[j] for j in range(first, last + 1))
                add(r, removed, [_Piece(whole, True, cells, colour=rr[0], lo=rr[1] + first)])
            gv = group_reading([tiles[j] for j in rem])
            if gv is not None:                                     # what is left reads as a group
                add(r, removed, [_Piece(whole, False, tuple(tiles[j] for j in rem), value=gv)])
            segs = _segments(rem)
            if rr is not None and len(segs) == 2:                  # split: two runs stand apart
                (s0, e0), (s1, e1) = segs
                add(r, removed, [
                    _Piece(Anchor(i, 0, e0), True, tiles[s0:e0], colour=rr[0], lo=rr[1] + s0,
                           grow_right=False),
                    _Piece(Anchor(i, s1, n), True, tiles[s1:e1], colour=rr[0], lo=rr[1] + s1,
                           grow_left=False),
                ])
    opts = sorted(out.values(), key=lambda o: o.loss)
    if not valid or all(useful(t) for t in tiles):
        opts.append(_Option(n, tiles, ()))                         # break the set up
    return opts


# ---------------------------------------------------------------------------- growing pieces

def _available(pool: Sequence[int], need: Sequence[int]) -> bool:
    """Could these cells be filled from the pool (jokers standing in for missing tiles)?"""
    cnt: dict[int, int] = {}
    for t in need:
        cnt[t] = cnt.get(t, 0) + 1
    return sum(max(0, k - pool[t]) for t, k in cnt.items()) <= pool[JOKER]


def _growths(p: _Piece, pool: Sequence[int]) -> list[tuple[tuple[Placed, ...], dict[int, int]]]:
    """Every way to grow ``p`` into a valid set with pool tiles: (placed, tiles used)."""
    out: list[tuple[tuple[Placed, ...], dict[int, int]]] = []
    if p.run:
        c = p.colour
        hi = p.lo + len(p.cells) - 1
        holes = [p.lo + j for j, t in enumerate(p.cells) if t is None]
        max_left = p.lo - 1 if p.grow_left else 0
        max_right = MAX_VALUE - hi if p.grow_right else 0
        base = {p.lo + j: t for j, t in enumerate(p.cells) if t is not None}

        def fill(values: list[int], used: dict[int, int], chosen: dict[int, int], lo: int, top: int):
            if not values:
                cells = dict(base)
                cells.update(chosen)
                out.append((tuple((cells[x], tile_type(c, x)) for x in range(lo, top + 1)), dict(used)))
                return
            x = values[0]
            for cand in (tile_type(c, x), JOKER):
                if pool[cand] - used.get(cand, 0) > 0:
                    used[cand] = used.get(cand, 0) + 1
                    chosen[x] = cand
                    fill(values[1:], used, chosen, lo, top)
                    del chosen[x]
                    used[cand] -= 1
                    if not used[cand]:
                        del used[cand]

        for k_left in range(0, max_left + 1):
            left = [p.lo - j for j in range(1, k_left + 1)]
            if left and not _available(pool, [tile_type(c, x) for x in left]):
                break
            for k_right in range(0, max_right + 1):
                right = [hi + j for j in range(1, k_right + 1)]
                if right and not _available(pool, [tile_type(c, x) for x in left + right]):
                    break
                if not (k_left or k_right or holes):
                    continue                                       # that is no growth at all
                if hi + k_right - (p.lo - k_left) + 1 < 3:
                    continue
                fill(holes + left + right, {}, {}, p.lo - k_left, hi + k_right)
    else:
        v = p.value
        tiles = [t for t in p.cells if t is not None]
        have = {color_of(t) for t in tiles if t != JOKER}
        missing = [tile_type(c, v) for c in range(NUM_COLORS) if c not in have and pool[tile_type(c, v)] > 0]
        for r in range(0, len(missing) + 1):
            for add in itertools.combinations(missing, r):
                for j in range(0, min(pool[JOKER], 2) + 1):
                    if r + j == 0 or not 3 <= len(tiles) + r + j <= 4:
                        continue
                    used = {t: 1 for t in add}
                    if j:
                        used[JOKER] = j
                    out.append((_group_placed(tiles + list(add) + [JOKER] * j, v), used))
    return out


def _added(p: _Piece, placed: Sequence[Placed]) -> dict[int, int]:
    """Pool tiles that growing ``p`` into ``placed`` uses."""
    have: dict[int, int] = {}
    for t in p.cells:
        if t is not None:
            have[t] = have.get(t, 0) + 1
    add: dict[int, int] = {}
    for t, _ in placed:
        if have.get(t, 0) > 0:
            have[t] -= 1
        else:
            add[t] = add.get(t, 0) + 1
    return add


# ---------------------------------------------------------------------------- search

class _OutOfBudget(Exception):
    pass


class _Search:
    def __init__(self, current, play, gain_fn: Optional[GainFn], deadline: float, max_nodes: int):
        self.current = [tuple(s) for s in current]
        self.play = list(play)
        self.gain_fn = gain_fn
        self.deadline = deadline
        self.nodes = 0
        self.max_nodes = max_nodes
        self.arrange_cache: dict[tuple, Optional[list]] = {}
        self.gain_cache: dict[tuple, int] = {}
        self.growth_cache: dict[tuple, list] = {}

    # ---------------------------------------------------------------- helpers
    def tick(self) -> None:
        self.nodes += 1
        if self.nodes > self.max_nodes or (self.nodes % 32 == 0 and time.perf_counter() > self.deadline):
            raise _OutOfBudget

    def arrange(self, pool: Sequence[int]) -> Optional[list]:
        key = tuple(pool)
        if key not in self.arrange_cache:
            self.tick()
            self.arrange_cache[key] = solver.arrange(list(pool)) if sum(pool) else []
        return self.arrange_cache[key]

    def gain(self, placed: tuple[Placed, ...], piece: _Piece) -> int:
        """Tiles of the piece that stay in place when it becomes ``placed``."""
        key = (placed, piece.anchor)
        if key not in self.gain_cache:
            g = piece.size
            if self.gain_fn is not None:
                g = min(g, self.gain_fn(_pattern_of(placed), piece.anchor))
            self.gain_cache[key] = g
        return self.gain_cache[key]

    def growths(self, p: _Piece, pool: Sequence[int]):
        if p.run:
            key = (p, tuple(pool[p.colour * MAX_VALUE:(p.colour + 1) * MAX_VALUE]), pool[JOKER])
        else:
            key = (p, tuple(pool[tile_type(c, p.value)] for c in range(NUM_COLORS)), pool[JOKER])
        if key not in self.growth_cache:
            self.growth_cache[key] = _growths(p, pool)
        return self.growth_cache[key]

    # ---------------------------------------------------------------- phase B: grow the pieces
    def grow(self, pieces: Sequence[_Piece], pool: Counts):
        """Best (kept, [(piece, placed)], new sets) or None."""
        fixed, flex = [], []
        for p in pieces:
            opts = self.growths(p, pool)
            if not p.complete and not opts:
                return None                                         # a hole or a stub nobody can fill
            (flex if opts else fixed).append((p, opts))
        base = 0
        chosen: list[tuple[_Piece, tuple[Placed, ...]]] = []
        for p, _ in fixed:
            placed = p.placed()
            base += self.gain(placed, p)
            chosen.append((p, placed))
        flex.sort(key=lambda po: (po[0].complete, len(po[1])))     # stubs first, few choices first
        tops = [0] * (len(flex) + 1)
        for i in range(len(flex) - 1, -1, -1):
            tops[i] = tops[i + 1] + flex[i][0].size
        memo: dict[tuple, Optional[tuple[int, list]]] = {}

        def best(i: int, rest: tuple) -> Optional[tuple[int, list]]:
            key = (i, rest)
            if key in memo:
                return memo[key]
            self.tick()
            res = None
            if i == len(flex):
                if self.arrange(rest) is not None:
                    res = (0, [])
            else:
                p, opts = flex[i]
                cands = [(p.placed(), None)] if p.complete else []
                cands.extend(opts)
                for placed, used in cands:
                    if used is not None and any(rest[t] < k for t, k in used.items()):
                        continue
                    nxt = rest
                    if used:
                        lst = list(rest)
                        for t, k in used.items():
                            lst[t] -= k
                        nxt = tuple(lst)
                    sub = best(i + 1, nxt)
                    if sub is None:
                        continue
                    g = self.gain(placed, p) + sub[0]
                    if res is None or g > res[0]:
                        res = (g, [(p, placed)] + sub[1])
                        if g == tops[i]:
                            break                                   # nothing moves: cannot do better
            memo[key] = res
            return res

        res = best(0, tuple(pool))
        if res is None:
            return None
        g, picks = res
        rest = list(pool)
        for p, placed in picks:
            for t, k in _added(p, placed).items():
                rest[t] -= k
        return base + g, chosen + picks, self.arrange(rest)

    # ---------------------------------------------------------------- phase A: what the sets give away
    def run(self, max_loss: int):
        """Best (kept, targets) found within budget, or None."""
        relevant = [t for t in range(NUM_TYPES) for _ in range(self.play[t])]
        valid = [is_valid_ordered(s) for s in self.current]
        for s, ok in zip(self.current, valid):
            if not ok:
                relevant.extend(s)                                  # stray tiles need a home too
        per_set = [_options(i, s, max_loss, relevant, ok) for i, (s, ok) in enumerate(zip(self.current, valid))]
        if any(not opts for opts in per_set):
            return None
        floor = sum(min(o.loss for o in opts) for opts in per_set)  # tiles that must move anyway
        table_size = sum(len(s) for s in self.current)
        best = None
        try:
            for level in range(0, max_loss + 1):
                for combo in self._combos(per_set, level):
                    self.tick()
                    found = self._evaluate(combo)
                    if found is not None and (best is None or found[0] > best[0]):
                        best = found
                if best is not None and best[0] >= table_size - floor - (level + 1):
                    break                                           # a deeper level cannot keep more
        except _OutOfBudget:
            pass
        return best

    def _combos(self, per_set: list[list[_Option]], level: int):
        """One option per set, losing ``level`` tiles more than the sets must lose anyway."""
        n = len(per_set)
        base = [min(o.loss for o in opts) for opts in per_set]
        pick: list[_Option] = []

        def rec(i: int, left: int):
            if i == n:
                if left == 0:
                    yield list(pick)
                return
            for o in per_set[i]:
                extra = o.loss - base[i]
                if extra > left:
                    continue
                pick.append(o)
                yield from rec(i + 1, left - extra)
                pick.pop()

        yield from rec(0, level)

    def _evaluate(self, combo: Sequence[_Option]):
        pool = list(self.play)
        pieces: list[_Piece] = []
        broken: list[int] = []
        for i, o in enumerate(combo):
            for t in o.removed:
                pool[t] += 1
            pieces.extend(o.pieces)
            if not o.pieces:
                broken.append(i)
        grown = self.grow(pieces, pool)
        if grown is None or grown[2] is None:
            return None
        kept, picks, new_sets = grown
        targets = [TargetSet(placed, p.anchor, self.gain(placed, p)) for p, placed in picks]
        bonus, new_targets = _anchor_new(self.current, new_sets, broken, self.gain_fn)
        return kept + bonus, targets + new_targets


def _anchor_new(current, new_sets, free: Sequence[int], gain_fn: Optional[GainFn]):
    """New sets stand where a broken-up set stood, if they share tiles with it."""
    targets = [TargetSet(tuple(s)) for s in new_sets]
    pairs = []
    for ti, tg in enumerate(targets):
        tc = _counts(tg.tiles)
        for ci in free:
            cs = current[ci]
            g = sum(min(a, b) for a, b in zip(tc, _counts(cs)))
            if g and gain_fn is not None:
                g = min(g, gain_fn(_pattern_of(tg.placed), Anchor(ci, 0, len(cs))))
            if g:
                pairs.append((g, ti, ci))
    pairs.sort(key=lambda x: -x[0])
    used_t, used_c, bonus = set(), set(), 0
    for g, ti, ci in pairs:
        if ti in used_t or ci in used_c:
            continue
        used_t.add(ti)
        used_c.add(ci)
        targets[ti].anchor = Anchor(ci, 0, len(current[ci]))
        targets[ti].kept = g
        bonus += g
    return bonus, targets


# ---------------------------------------------------------------------------- public API

def plan_search(
    current: Sequence[Sequence[int]],
    play: Sequence[int],
    gain_fn: Optional[GainFn] = None,
    *,
    max_loss: int = 3,
    time_limit: float = 0.15,
    max_nodes: int = 20000,
) -> Optional[Rearrangement]:
    """Fewest table tiles moved, by search (see the module docstring).

    ``max_loss``: table tiles that may move beyond those that must move anyway.
    Returns the best plan found within ``time_limit`` seconds, or None.
    """
    t0 = time.perf_counter()
    search = _Search(current, play, gain_fn, t0 + time_limit, max_nodes)
    found = search.run(max_loss)
    if found is None:
        return None
    kept, targets = found
    table_size = sum(len(s) for s in current)
    return Rearrangement(targets, list(play), kept, table_size, optimal=(kept == table_size),
                         method="search", seconds=time.perf_counter() - t0,
                         stats={"nodes": search.nodes, "arranged": len(search.arrange_cache)})


def plan_keep(
    current: Sequence[Sequence[int]],
    play: Sequence[int],
    gain_fn: Optional[GainFn] = None,
) -> Optional[Rearrangement]:
    """Keep whole sets standing greedily, lay out the rest (see the module docstring)."""
    t0 = time.perf_counter()
    table = _counts([t for s in current for t in s])
    table_size = sum(table)
    everything = [a + b for a, b in zip(table, play)]
    if solver.arrange(everything) is None:
        return None
    best = None
    by_size = sorted(range(len(current)), key=lambda i: -len(current[i]))
    for order in (by_size, list(range(len(current)))):
        pool = list(everything)
        standing: list[int] = []
        for i in order:
            s = current[i]
            if not is_valid_ordered(s):
                continue
            rest = list(pool)
            for t in s:
                rest[t] -= 1
            if solver.arrange(rest) is not None:
                pool = rest
                standing.append(i)
        new_sets = solver.arrange(pool)
        targets = []
        kept = 0
        for i in standing:
            placed = _placed_of(current[i])
            g = len(placed)
            if gain_fn is not None:
                g = min(g, gain_fn(_pattern_of(placed), Anchor(i, 0, len(current[i]))))
            targets.append(TargetSet(placed, Anchor(i, 0, len(current[i])), g))
            kept += g
        free = [i for i in range(len(current)) if i not in standing]
        bonus, new_targets = _anchor_new(current, new_sets, free, gain_fn)
        if best is None or kept + bonus > best[0]:
            best = (kept + bonus, targets + new_targets)
    kept, targets = best
    return Rearrangement(targets, list(play), kept, table_size, optimal=(kept == table_size),
                         method="keep", seconds=time.perf_counter() - t0)
