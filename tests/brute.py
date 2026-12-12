"""Slow but obviously-correct reference implementations used to test the DP solver."""

from __future__ import annotations

import itertools
from functools import lru_cache

from rummikub.tiles import JOKER, MAX_VALUE, NUM_COLORS, NUM_TYPES, color_of, tile_type, value_of


def _candidate_sets(counts: tuple, t: int):
    """All sets (as count-vectors to remove) that contain real tile t, using tiles in counts."""
    v, c = value_of(t), color_of(t)
    J = counts[JOKER]
    # groups
    others = [cc for cc in range(NUM_COLORS) if cc != c]
    for size in (3, 4):
        for cols in itertools.combinations(others, size - 1):
            # each other colour is either a real tile or a joker
            for mask in itertools.product((0, 1), repeat=len(cols)):
                need = [0] * NUM_TYPES
                need[t] += 1
                jn = 0
                ok = True
                for cc, use_joker in zip(cols, mask):
                    if use_joker:
                        jn += 1
                    else:
                        tt = tile_type(cc, v)
                        need[tt] += 1
                        if need[tt] > counts[tt]:
                            ok = False
                if ok and jn <= J:
                    need[JOKER] = jn
                    yield tuple(need)
    # runs in colour c covering value v
    for lo in range(1, v + 1):
        for hi in range(max(v, lo + 2), MAX_VALUE + 1):
            positions = [x for x in range(lo, hi + 1) if x != v]
            for mask in itertools.product((0, 1), repeat=len(positions)):
                if sum(mask) > J:
                    continue
                need = [0] * NUM_TYPES
                need[t] += 1
                ok = True
                for x, use_joker in zip(positions, mask):
                    if not use_joker:
                        tt = tile_type(c, x)
                        need[tt] += 1
                        if need[tt] > counts[tt]:
                            ok = False
                            break
                if ok:
                    need[JOKER] = sum(mask)
                    yield tuple(need)


@lru_cache(maxsize=None)
def brute_can_arrange(counts: tuple) -> bool:
    real = [t for t in range(JOKER) if counts[t] > 0]
    if not real:
        return counts[JOKER] == 0
    t = real[0]
    for need in set(_candidate_sets(counts, t)):
        rest = tuple(a - b for a, b in zip(counts, need))
        if brute_can_arrange(rest):
            return True
    return False


def brute_best_play(mandatory, optional, weights):
    """Max over all sub-multisets S of optional with mandatory+S arrangeable."""
    types = [t for t in range(NUM_TYPES) if optional[t] > 0]
    best = None
    for pick in itertools.product(*[range(optional[t] + 1) for t in types]):
        S = [0] * NUM_TYPES
        for t, k in zip(types, pick):
            S[t] = k
        tot = tuple(m + s for m, s in zip(mandatory, S))
        if sum(tot) and not brute_can_arrange(tot):
            continue
        w = sum(weights[t] * S[t] for t in types)
        if best is None or w > best + 1e-9:
            best = w
    return best


@lru_cache(maxsize=None)
def brute_max_points(counts: tuple) -> float:
    """Max total represented value over all full arrangements (-inf if none)."""
    real = [t for t in range(JOKER) if counts[t] > 0]
    if not real:
        return 0 if counts[JOKER] == 0 else float("-inf")
    t = real[0]
    best = float("-inf")
    for need, pts in _candidate_sets_with_points(counts, t):
        rest = tuple(a - b for a, b in zip(counts, need))
        sub = brute_max_points(rest)
        if sub + pts > best:
            best = sub + pts
    return best


def _candidate_sets_with_points(counts: tuple, t: int):
    v, c = value_of(t), color_of(t)
    J = counts[JOKER]
    others = [cc for cc in range(NUM_COLORS) if cc != c]
    for size in (3, 4):
        for cols in itertools.combinations(others, size - 1):
            for mask in itertools.product((0, 1), repeat=len(cols)):
                need = [0] * NUM_TYPES
                need[t] += 1
                jn = 0
                ok = True
                for cc, use_joker in zip(cols, mask):
                    if use_joker:
                        jn += 1
                    else:
                        tt = tile_type(cc, v)
                        need[tt] += 1
                        if need[tt] > counts[tt]:
                            ok = False
                if ok and jn <= J:
                    need[JOKER] = jn
                    yield tuple(need), v * size
    for lo in range(1, v + 1):
        for hi in range(max(v, lo + 2), MAX_VALUE + 1):
            positions = [x for x in range(lo, hi + 1) if x != v]
            for mask in itertools.product((0, 1), repeat=len(positions)):
                if sum(mask) > J:
                    continue
                need = [0] * NUM_TYPES
                need[t] += 1
                ok = True
                for x, use_joker in zip(positions, mask):
                    if not use_joker:
                        tt = tile_type(c, x)
                        need[tt] += 1
                        if need[tt] > counts[tt]:
                            ok = False
                            break
                if ok:
                    need[JOKER] = sum(mask)
                    yield tuple(need), sum(range(lo, hi + 1))
