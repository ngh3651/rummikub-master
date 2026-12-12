"""Coach planning: fewest-drag rearrangement, step instructions, step tracking."""

import random

import pytest

pytest.importorskip("scipy")

from rummikub import solver  # noqa: E402
from rummikub.agents import GreedyAgent  # noqa: E402
from rummikub.coach.board import Board, is_valid_ordered, set_ko, tile_ko  # noqa: E402
from rummikub.coach.rearrange import _plan_fallback, enumerate_patterns, plan  # noqa: E402
from rummikub.coach.steps import josa, make_plan  # noqa: E402
from rummikub.coach.tracker import StepTracker  # noqa: E402
from rummikub.game import GameState, Rules  # noqa: E402
from rummikub.sets import is_valid_set  # noqa: E402
from rummikub.tiles import JOKER, counts_from_tiles, parse_tiles  # noqa: E402


def C(s):
    return counts_from_tiles(parse_tiles(s))


def T(s):
    return parse_tiles(s)


# ---------------------------------------------------------------- rearrange (ILP)

def test_patterns_are_valid_and_unique():
    universe = C("R1 R2 R3 R4 R5 K4 B4 Y4 J J B12 B13 K13 R13")
    pats = enumerate_patterns(universe)
    keys = set()
    for p in pats:
        tiles = [t for t, _ in p.placed]
        assert is_valid_set(tiles)
        for t, n in p.counts:
            assert n <= universe[t]
        k = tuple(sorted(tiles))
        assert k not in keys
        keys.add(k)


def test_extension_is_one_drag():
    r = plan([T("R3 R4 R5"), T("K7 B7 Y7")], C("R6 K1"), C("R6"))
    assert r.drags == 1 and r.kept == 6


def test_taking_a_middle_tile_splits_a_run_for_free():
    # R4 out of R1..R7 leaves R1-R3 and R5-R7 standing: 3 drags (R4, K4, B4), not 6
    r = plan([T("R1 R2 R3 R4 R5 R6 R7")], C("K4 B4"), C("K4 B4"))
    assert r.drags == 3
    assert r.kept == 6


def test_joker_swap():
    r = plan([T("R3 J R5")], C("R4 K7 B7"), C("R4 K7 B7"))
    # R4 replaces the joker (1), the joker joins K7 B7 (1 + 2 rack tiles)
    assert r.drags == 4


def test_initial_meld_does_not_touch_table():
    r = plan([T("R3 R4 R5")], C("K10 K11 K12 B1"), None, melded=False)
    assert r is not None
    assert r.played == C("K10 K11 K12") and r.kept == 3      # 33 points, from the rack only
    assert all(tg.anchor is None for tg in r.targets)
    assert plan([T("R3 R4 R5")], C("K1 K2 K3"), None, melded=False) is None  # only 6 points


def _positions(n, seed=0, players=2):
    rng = random.Random(seed)
    out = []
    s = 0
    while len(out) < n:
        g = GameState.new(Rules(num_players=players), seed=1000 + s)
        s += 1
        ag = GreedyAgent("tiles")
        for _ in range(rng.randint(6, 40)):
            if g.done:
                break
            g.step(ag.act(g.observation()))
        if g.done:
            continue
        obs = g.observation()
        if not obs.melded[obs.player] or sum(obs.table) == 0:
            continue
        res = solver.solve(obs.table, obs.hand, None)
        if res is None or res.num_used == 0:
            continue
        sets = [[t for t, _ in st] for st in solver.arrange(obs.table)]
        out.append((sets, obs.hand, res.used))
    return out


@pytest.mark.parametrize("seed", [0, 1])
def test_ilp_is_legal_and_never_worse_than_fallback(seed):
    for sets, hand, play in _positions(12, seed):
        r = plan(sets, hand, play)
        fb = _plan_fallback(sets, play)
        assert r.optimal
        assert r.drags <= fb.drags
        table = [0] * 53
        for s in sets:
            for t in s:
                table[t] += 1
        final = [0] * 53
        for tg in r.targets:
            assert is_valid_set(tg.tiles)
            for t in tg.tiles:
                final[t] += 1
        assert final == [a + b for a, b in zip(table, play)]


def test_free_mode_proposes_a_legal_play():
    sets = [T("R3 R4 R5 R6"), T("K7 B7 Y7")]
    hand = C("R7 K6 B6 Y1")
    r = plan(sets, hand, None)
    assert sum(r.played) >= 1
    assert all(p <= h for p, h in zip(r.played, hand))


# ---------------------------------------------------------------- steps

def test_korean_particles():
    assert josa("빨강 3", "을", "를") == "빨강 3을"
    assert josa("파랑 2", "을", "를") == "파랑 2를"
    assert josa("조커", "을", "를") == "조커를"
    assert josa("파랑 11", "과", "와") == "파랑 11과"
    assert set_ko(T("R3 R4 J R6")) == "빨강 3-4-조커-6"
    assert set_ko(T("K7 B7 J")) == "7 그룹(검정·파랑·조커)"
    assert tile_ko(JOKER) == "조커"


def test_ordered_validity():
    assert is_valid_ordered(T("R3 R4 R5"))
    assert not is_valid_ordered(T("R5 R4 R3"))
    assert is_valid_ordered(T("R3 J R5"))
    assert is_valid_ordered(T("B7 K7 Y7"))
    assert not is_valid_ordered(T("R12 R13 R1"))


def test_extension_instruction():
    board = Board.from_sets(6, 24, [(0, 0, T("R3 R4 R5")), (0, 5, T("K7 B7 Y7"))])
    mp = make_plan(board, C("R6 K1"), C("R6"))
    assert mp.script() == ["1. 내 패의 빨강 6을 '빨강 3-4-5' 오른쪽 끝에 붙이세요"]


def _check_plan(board, rack, mp):
    b = board.copy()
    rk = list(rack)
    assert mp.boards[0].cells == board.cells
    for i, st in enumerate(mp.steps):
        assert b.is_free(st.dst)
        if st.src is None:
            rk[st.tile] -= 1
            assert rk[st.tile] >= 0
        else:
            assert b.cells[st.src] == st.tile
            b.take(st.src)
        b.put(st.dst, st.tile)
        assert b.cells == mp.boards[i + 1].cells
        assert rk == mp.racks[i + 1]
    assert b.is_valid()
    assert b.counts() == [a + p for a, p in zip(board.counts(), mp.played)]


@pytest.mark.parametrize("seed", [0, 1])
def test_plans_on_random_positions(seed):
    for sets, hand, play in _positions(15, seed + 10):
        board = Board.auto_layout(sets, rows=8, cols=20)
        mp = make_plan(board, hand, play)
        _check_plan(board, hand, mp)
        assert mp.drags >= mp.rearrangement.drags
        assert all(st.text for st in mp.steps)


def test_initial_meld_plan_leaves_table_alone():
    board = Board.from_sets(6, 24, [(0, 0, T("R3 R4 R5"))])
    mp = make_plan(board, C("K10 K11 K12 B1"), None, melded=False)
    _check_plan(board, C("K10 K11 K12 B1"), mp)
    assert all(st.src is None for st in mp.steps)
    assert mp.final.cells[(0, 0)] == T("R3")[0]


# ---------------------------------------------------------------- tracker

def _scenario():
    board = Board.from_sets(6, 24, [(0, 0, T("K2 R2 B2 Y2")), (0, 5, T("B6 B7 B8 B9 B10"))])
    rack = C("R1 R3 K5 Y9")
    return board, rack, make_plan(board, rack, C("R1 R3"))


def test_tracker_follows_steps_to_done():
    board, rack, mp = _scenario()
    tr = StepTracker(mp)
    b, rk = board.copy(), list(rack)
    assert tr.observe(b, rk).kind == "same"
    for i, st in enumerate(mp.steps):
        if st.src is None:
            rk[st.tile] -= 1
        else:
            b.take(st.src)
        b.put(st.dst, st.tile)
        u = tr.observe(b, rk)
        assert u.kind == ("done" if i == len(mp.steps) - 1 else "advanced")


def test_tracker_waits_while_a_tile_is_in_the_air():
    board, rack, mp = _scenario()
    tr = StepTracker(mp)
    st = mp.steps[0]
    b, rk = board.copy(), list(rack)
    if st.src is None:
        rk[st.tile] -= 1          # picked up from the rack, not dropped yet
    else:
        b.take(st.src)
    assert tr.observe(b, rk).kind == "dragging"


def test_tracker_replans_after_a_different_drop():
    board, rack, mp = _scenario()
    tr = StepTracker(mp)
    st = mp.steps[0]
    b, rk = board.copy(), list(rack)
    if st.src is None:
        rk[st.tile] -= 1
    else:
        b.take(st.src)
    b.put((5, 23), st.tile)       # somewhere else
    u = tr.observe(b, rk)
    # same sets in another place counts as done ("advanced"), anything else is "replanned";
    # either way the remaining drags are recomputed from the real positions
    assert u.kind in ("replanned", "advanced") and u.step is not None
    assert tr.plan is not mp
    # finishing the new plan reaches a valid table with the same tiles
    for st in tr.plan.steps:
        if st.src is None:
            rk[st.tile] -= 1
        else:
            b.take(st.src)
        b.put(st.dst, st.tile)
        u = tr.observe(b, rk)
    assert u.kind == "done"
    assert b.is_valid() and b.counts() == mp.final.counts()


def test_tracker_notices_reset():
    board, rack, mp = _scenario()
    tr = StepTracker(mp)
    b, rk = mp.boards[2].copy(), list(mp.racks[2])
    assert tr.observe(b, rk).kind == "advanced"
    assert tr.observe(board.copy(), list(rack)).kind == "reset"
    assert tr.i == 0


def test_tracker_replans_after_a_drop_onto_the_wrong_set():
    board, rack, mp = _scenario()
    tr = StepTracker(mp)
    st = mp.steps[0]
    b, rk = board.copy(), list(rack)
    if st.src is None:
        rk[st.tile] -= 1
    else:
        b.take(st.src)
    b.put((0, 10), st.tile)       # glued to the end of B6..B10
    u = tr.observe(b, rk)
    assert u.kind == "replanned" and u.step is not None
    for st in tr.plan.steps:
        if st.src is None:
            rk[st.tile] -= 1
        else:
            b.take(st.src)
        b.put(st.dst, st.tile)
        u = tr.observe(b, rk)
    assert u.kind == "done" and b.is_valid()


def test_new_set_keeps_off_the_outer_columns():
    # the outermost columns can be half hidden on a phone; use them only when nothing else fits
    rack = counts_from_tiles(parse_tiles("R3 R4 R5"))
    plan = make_plan(Board(3, 10), rack, play=rack)
    assert sorted(plan.final.cells) == [(0, 1), (0, 2), (0, 3)]
