"""Browser-beta session: set display, validation messages, full human-vs-AI games."""

import json

import numpy as np
import pytest

from rummikub import solver
from rummikub.agents import GreedyAgent
from rummikub.features import DIM_V2
from rummikub.mlp import MLP
from rummikub.play import AI, HUMAN, Session, keep_layout, place_set
from rummikub.sets import is_valid_placed_set
from rummikub.tiles import JOKER, add_counts, counts_from_tiles, format_tile, parse_tiles


def T(s):
    return parse_tiles(s)


def names(placed):
    return [format_tile(rep) + ("*" if t == JOKER else "") for t, rep in placed]


def test_place_set_orders_and_assigns_jokers():
    assert names(place_set(T("R3 R1 R2"))) == ["R1", "R2", "R3"]
    assert names(place_set(T("R5 J R6"))) == ["R5", "R6", "R7*"]
    assert names(place_set(T("R12 J R13"))) == ["R11*", "R12", "R13"]
    assert names(place_set(T("R5 J R7"))) == ["R5", "R6*", "R7"]
    g = place_set(T("Y5 J B5"))
    assert is_valid_placed_set(g) and len({rep for _, rep in g}) == 3
    assert place_set(T("R1 B2 K3")) is None
    assert place_set(T("R1 R2")) is None
    assert place_set(T("J J J")) is None
    for s in ["R5 J J", "K1 K2 J J", "R9 B9 K9 Y9", "J R13 B13"]:
        assert is_valid_placed_set(place_set(T(s)))


def test_keep_layout_keeps_untouched_sets():
    old = [place_set(T("R1 R2 R3")), place_set(T("B7 K7 Y7"))]
    table = add_counts(counts_from_tiles(T("R1 R2 R3 B7 K7 Y7")), counts_from_tiles(T("R4")))
    new = keep_layout(old, table)
    # R1-R3 must absorb R4, so only the 7-group can stay as it was
    assert names(new[0]) == ["K7", "B7", "Y7"]
    assert names(new[1]) == ["R1", "R2", "R3", "R4"]
    assert all(is_valid_placed_set(s) for s in new)
    assert sorted(t for s in new for t, _ in s) == sorted(T("R1 R2 R3 R4 B7 K7 Y7"))


def _human_sets(sess, S):
    g = sess.g
    if g.melded[HUMAN]:
        arr = keep_layout(sess.layout, add_counts(g.table, S))
    else:
        arr = sess.layout + solver.arrange(S)
    return json.dumps([[t for t, _ in s] for s in arr])


@pytest.mark.parametrize("opponent", ["greedy", "value"])
def test_full_games_through_session(opponent):
    net = MLP(DIM_V2, (16, 8), seed=1)
    predict = (lambda X: net.predict(np.asarray(X, dtype=np.float32))) if opponent == "value" else None
    human = GreedyAgent("tiles")
    max_turns = 10_000 if solver.DEFAULT_BACKEND == "rust" or opponent == "greedy" else 16
    for seed in range(3):
        sess = Session(predict=predict, opponent=opponent, seed=seed)
        while not sess.g.done and sess.g.turn < max_turns:
            st = json.loads(sess.state())
            if st["turn"] == "ai":
                assert json.loads(sess.ai_move())["ok"]
            else:
                act = human.act(sess.g.observation(HUMAN))
                if act.is_draw:
                    assert json.loads(sess.human_draw())["ok"]
                else:
                    sets = _human_sets(sess, list(act.play))
                    chk = json.loads(sess.check(sets))
                    assert chk["ok"], chk
                    assert json.loads(sess.human_play(sets))["ok"]
            g = sess.g
            assert g.tile_count() == 106
            assert sorted(t for s in sess.layout for t, _ in s) == [t for t in range(53) for _ in range(g.table[t])]
            assert all(is_valid_placed_set(s) for s in sess.layout)
        st = json.loads(sess.state())
        if max_turns > 1000:
            assert st["done"] and st["winners"] and len(st["scores"]) == 2


def test_validation_messages():
    sess = Session(opponent="greedy", seed=3, human_first=True)
    g = sess.g
    rack = [t for t in range(53) for _ in range(g.hands[HUMAN][t])]
    # not on the rack
    missing = next(t for t in range(52) if g.hands[HUMAN][t] == 0)
    r = json.loads(sess.check(json.dumps([[missing, missing, missing]])))
    assert not r["ok"] and r["sets"][0] is None
    # nothing played
    assert json.loads(sess.check("[]"))["message"].startswith("내 패에서")
    # a valid set worth < 30 before the initial meld
    g.hands[HUMAN] = counts_from_tiles(T("R1 R2 R3 B9 K9 Y9 R10 R11 R12 B1 B2 K4 K5 Y13"))
    r = json.loads(sess.check(json.dumps([T("R1 R2 R3")])))
    assert not r["ok"] and r["meld_points"] == 6 and "30" in r["message"]
    r = json.loads(sess.check(json.dumps([T("R1 R2 R3"), T("B9 K9 Y9")])))
    assert r["ok"] and r["meld_points"] == 33
    assert json.loads(sess.human_play(json.dumps([T("R1 R2 R3"), T("B9 K9 Y9")])))["ok"]
    assert g.current == AI
    sess.ai_move()
    # after the AI moved, taking a table tile back into the rack is refused
    if g.current == HUMAN:
        sets = [[t for t, _ in s] for s in sess.layout]
        sets[0] = sets[0][1:]
        r = json.loads(sess.check(json.dumps(sets)))
        assert not r["ok"]
    assert len(rack) == 14


def test_hint_lists_options():
    net = MLP(DIM_V2, (16, 8), seed=1)
    sess = Session(predict=lambda X: net.predict(np.asarray(X, dtype=np.float32)), seed=1, human_first=True)
    h = json.loads(sess.hint())
    assert h["ok"] and h["options"] and all(0 <= o["win"] <= 1 for o in h["options"])


def test_hint_and_ai_show_a_go_out_as_a_certain_win():
    net = MLP(DIM_V2, (16, 8), seed=1)
    predict = lambda X: net.predict(np.asarray(X, dtype=np.float32))  # noqa: E731
    sess = Session(predict=predict, seed=2, human_first=True)
    sess.g.hands[HUMAN] = counts_from_tiles(T("R10 R11 R12 B9 K9 Y9"))
    top = json.loads(sess.hint())["options"][0]
    assert top["wins"] and top["win"] == 1.0 and len(top["tiles"]) == 6 and not top["calibrated"]
    # the AI side: a rack it can empty is played out at once and reported as 100%
    sess = Session(predict=predict, seed=3, human_first=False)
    sess.g.hands[AI] = counts_from_tiles(T("R10 R11 R12 B9 K9 Y9"))
    assert json.loads(sess.ai_move())["ok"]
    st = json.loads(sess.state())
    assert st["done"] and st["winners"] == ["ai"] and sess.ai_estimate == 1.0
