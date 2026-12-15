"""Coach planning without an ILP solver, as on the phone (no SciPy): coach/repair.py."""

import random

import pytest

from rummikub.coach import rearrange
from rummikub.coach.board import Board
from rummikub.coach.rearrange import _plan_fallback, plan
from rummikub.coach.repair import group_reading, run_reading
from rummikub.coach.steps import board_gain_fn, make_plan
from rummikub.sets import is_valid_set
from rummikub.tiles import counts_from_tiles, parse_tiles

from positions import human_layout, positions


def C(s):
    return counts_from_tiles(parse_tiles(s)) if s else [0] * 53


def T(s):
    return parse_tiles(s)


@pytest.fixture
def no_ilp(monkeypatch):
    monkeypatch.setattr(rearrange, "milp", None)
    # only the node budget limits the search: the same answer on a slow machine
    monkeypatch.setattr(rearrange, "SEARCH_SECONDS", 60.0)


def _legal(sets, play, r):
    table = [0] * 53
    for s in sets:
        for t in s:
            table[t] += 1
    final = [0] * 53
    anchors = set()
    for tg in r.targets:
        assert is_valid_set(tg.tiles), tg.tiles
        for t in tg.tiles:
            final[t] += 1
        if tg.anchor is not None:
            assert tg.anchor not in anchors
            anchors.add(tg.anchor)
    assert final == [a + b for a, b in zip(table, play)]
    assert r.drags >= sum(play)


def test_readings():
    assert run_reading(T("J R4 R5")) == (1, 3)          # red, first cell is a 3
    assert run_reading(T("R5 R4 R3")) is None             # runs read left to right
    assert run_reading(T("R12 R13 J")) is None            # no 14
    assert group_reading(T("R5 J B5")) == 5
    assert group_reading(T("R5 R5 B5")) is None


# (table sets, played tiles, fewest drags) - the same answers as the ILP gives
CASES = {
    "extend a run": ([T("R3 R4 R5"), T("K7 B7 Y7")], "R6", 1),
    "colour onto a group": ([T("K1 R1 B1"), T("Y2 Y3 Y4")], "Y1", 1),
    "both ends of a run": ([T("R3 R4 R5")], "R2 R6", 2),
    "new set beside": ([T("R3 R4 R5")], "K9 K10 K11", 3),
    "middle tile splits a run": ([T("R1 R2 R3 R4 R5 R6 R7")], "K4 B4", 3),
    "joker swap": ([T("R3 J R5")], "R4 K7 B7", 4),
    "end of a long run": ([T("R2 R3 R4 R5"), T("K9 K10 K11")], "B5 Y5", 3),
    "joker moves to a run": ([T("Y5 K5 J"), T("R9 R10 R11")], "R5 B5", 3),
    "group of four gives one": ([T("R5 B5 Y5 K5")], "R6 R7", 3),
    "run read as a group": ([T("B6 B7 J"), T("K4 K5 K6 K7"), T("K9 K10 K11")], "R6 R7", 4),
    "stray tile mid-turn": ([T("K5"), T("R5 B5 Y5")], "", 1),
    "half-built group mid-turn": ([T("R5 B5"), T("Y3 Y4 Y5 Y6")], "K5", 1),
}


@pytest.mark.parametrize("name", list(CASES))
def test_small_changes(no_ilp, name):
    sets, play, drags = CASES[name]
    r = plan(sets, C(play), C(play))
    _legal(sets, C(play), r)
    assert r.drags == drags


def _boards(n, seed):
    """Positions laid out the way people leave tables, with walls between the sets."""
    rng = random.Random(seed)
    for sets, hand, play in positions(n, seed):
        board = Board.auto_layout(human_layout(sets, rng), rows=8, cols=22)
        yield board, hand, play


@pytest.mark.parametrize("seed", [0, 1])
def test_never_worse_than_the_old_fallback(no_ilp, seed):
    for board, hand, play in _boards(10, seed):
        current = board.sets()
        sets = [list(s.tiles) for s in current]
        gain = board_gain_fn(board, current)
        r = plan(sets, hand, play, gain_fn=gain)
        _legal(sets, play, r)
        assert r.kept >= _plan_fallback(sets, play, gain).kept


@pytest.mark.parametrize("seed", [0, 1])
def test_step_plans_without_ilp(no_ilp, seed):
    for board, hand, play in _boards(8, seed + 5):
        mp = make_plan(board, hand, play)
        b = board.copy()
        rk = list(hand)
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
        assert b.is_valid()
        assert b.counts() == [a + p for a, p in zip(board.counts(), mp.played)]
        assert mp.drags >= mp.rearrangement.drags


def test_close_to_the_ilp(monkeypatch):
    pytest.importorskip("scipy")
    extra = []
    for board, hand, play in _boards(20, 3):
        current = board.sets()
        sets = [list(s.tiles) for s in current]
        best = plan(sets, hand, play, gain_fn=board_gain_fn(board, current))
        with monkeypatch.context() as m:
            m.setattr(rearrange, "milp", None)
            m.setattr(rearrange, "SEARCH_SECONDS", 60.0)
            r = plan(sets, hand, play, gain_fn=board_gain_fn(board, current))
        extra.append(r.drags - best.drags)
    assert sum(1 for e in extra if e == 0) >= 18, extra
    assert max(extra) <= 2, extra
