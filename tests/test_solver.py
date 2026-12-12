import random

import pytest

from brute import brute_best_play, brute_can_arrange, brute_max_points
from rummikub.sets import is_valid_placed_set
from rummikub.solver import can_arrange, can_meld, solve
from rummikub.tiles import JOKER, NUM_TYPES, counts_from_tiles, parse_tiles, tile_type


def C(s):
    return counts_from_tiles(parse_tiles(s))


def random_counts(rng, n_tiles, lo, hi, max_jokers=2, colors=4):
    """Random multiset concentrated in a value window so that sets are likely."""
    c = [0] * NUM_TYPES
    placed = 0
    while placed < n_tiles:
        if rng.random() < 0.08 and c[JOKER] < max_jokers:
            c[JOKER] += 1
            placed += 1
            continue
        t = tile_type(rng.randrange(colors), rng.randint(lo, hi))
        if c[t] < 2:
            c[t] += 1
            placed += 1
    return c


def constructed_counts(rng, n_sets, max_jokers=2):
    """Union of random valid sets (then optionally perturbed) -> many positive cases."""
    c = [0] * NUM_TYPES
    for _ in range(n_sets):
        for _ in range(20):
            if rng.random() < 0.5:
                v = rng.randint(1, 13)
                cols = rng.sample(range(4), rng.choice((3, 4)))
                tiles = [tile_type(col, v) for col in cols]
            else:
                col = rng.randrange(4)
                ln = rng.randint(3, 6)
                lo = rng.randint(1, 14 - ln)
                tiles = [tile_type(col, x) for x in range(lo, lo + ln)]
            if c[JOKER] < max_jokers and rng.random() < 0.25:
                tiles[rng.randrange(len(tiles))] = JOKER
            trial = c[:]
            for t in tiles:
                trial[t] += 1
            if all(trial[t] <= 2 for t in range(JOKER)) and trial[JOKER] <= max_jokers:
                c = trial
                break
    r = rng.random()
    if r < 0.3:  # remove a random tile
        ts = [t for t in range(NUM_TYPES) if c[t]]
        c[rng.choice(ts)] -= 1
    elif r < 0.5:  # add a random tile
        t = tile_type(rng.randrange(4), rng.randint(1, 13))
        if c[t] < 2:
            c[t] += 1
    return c


def check_arrangement(res, expected_total):
    flat = [0] * NUM_TYPES
    for st in res.arrangement:
        assert is_valid_placed_set(st), st
        for tile, _ in st:
            flat[tile] += 1
    assert flat == expected_total


@pytest.mark.parametrize(
    "s,expected",
    [
        ("R1 R2 R3", True),
        ("R1 R2", False),
        ("R5 B5 K5", True),
        ("R5 B5 R5", False),
        ("R1 J R3", True),
        ("J J R7", True),
        ("R12 R13 J", True),
        ("R13 K1 B2", False),  # no wrap-around 13-1
        ("R12 R13 R1", False),
        ("R5 B5 K5 J", True),
        ("R5 B5 K5 Y5 J", False),
        ("R1 R1 R2 R2 R3 R3 R4 R4 J J", True),
        ("K13 R13 B13 Y13 K13 R13", True),
        ("K13 R13 B13 Y13 K13", False),
    ],
)
def test_known_cases(s, expected):
    assert can_arrange(C(s)) is expected
    if expected:
        res = solve(C(s), [0] * NUM_TYPES)
        check_arrangement(res, C(s))


def test_random_can_arrange_matches_brute_force():
    rng = random.Random(0)
    n_true = 0
    for _ in range(1500):
        lo = rng.randint(1, 9)
        c = random_counts(rng, rng.randint(3, 11), lo, lo + 4)
        expected = brute_can_arrange(tuple(c))
        assert can_arrange(c) is expected, c
        if expected:
            n_true += 1
            check_arrangement(solve(c, [0] * NUM_TYPES), c)
    assert n_true > 20


def test_constructed_can_arrange_matches_brute_force():
    rng = random.Random(3)
    n_true = 0
    for _ in range(600):
        c = constructed_counts(rng, rng.randint(1, 4))
        expected = brute_can_arrange(tuple(c))
        assert can_arrange(c) is expected, c
        if expected:
            n_true += 1
            check_arrangement(solve(c, [0] * NUM_TYPES), c)
    assert n_true > 250


def test_random_best_play_matches_brute_force():
    rng = random.Random(1)
    for _ in range(250):
        lo = rng.randint(1, 9)
        table = random_counts(rng, rng.randint(0, 9), lo, lo + 4)
        if not brute_can_arrange(tuple(table)):
            continue
        hand = [0] * NUM_TYPES
        for _ in range(rng.randint(1, 7)):
            t = JOKER if rng.random() < 0.07 else tile_type(rng.randrange(4), rng.randint(lo, lo + 4))
            cap = 2 if t != JOKER else 2
            if table[t] + hand[t] < cap:
                hand[t] += 1
        weights = [rng.uniform(-1, 2) for _ in range(NUM_TYPES)]
        res = solve(table, hand, weights)
        expected = brute_best_play(table, hand, weights)
        assert res is not None
        assert abs(res.weight - expected) < 1e-9
        # the returned play must really be legal and respect the hand
        assert all(u <= h for u, h in zip(res.used, hand))
        total = [a + b for a, b in zip(table, res.used)]
        check_arrangement(res, total)


def test_random_meld_matches_brute_force():
    rng = random.Random(2)
    for _ in range(400):
        lo = rng.randint(1, 10)
        c = random_counts(rng, rng.randint(3, 9), lo, min(13, lo + 4))
        best_pts = brute_max_points(tuple(c))
        for thr in (10, 30):
            assert can_meld(c, thr) is (best_pts >= thr), (c, thr, best_pts)


def test_meld_joker_counts_as_represented_value():
    assert can_meld(C("R10 R11 J"), 30)  # J = R12 -> 33
    assert can_meld(C("R9 R10 R11"), 30)
    assert not can_meld(C("R8 R9 R10"), 30)  # 27
    assert not can_meld(C("R1 R2 J"), 30)
