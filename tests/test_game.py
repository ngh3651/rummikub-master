import random

import pytest

from rummikub import solver
from rummikub.agents import CasualAgent, GreedyAgent, RandomAgent
from rummikub.game import Action, GameState, IllegalMove, Rules, play_game
from rummikub.tiles import NUM_TYPES, counts_from_tiles, parse_tiles


def C(s):
    return counts_from_tiles(parse_tiles(s))


def test_deal():
    g = GameState.new(Rules(num_players=4), seed=0)
    assert all(sum(h) == 14 for h in g.hands)
    assert len(g.pool) == 106 - 56
    assert g.tile_count() == 106


@pytest.mark.parametrize("n", [2, 3, 4])
def test_full_games_keep_invariants(n):
    rng = random.Random(n)
    agents = [GreedyAgent("tiles"), CasualAgent(simple_rearrange=True), CasualAgent(), RandomAgent(seed=2)][:n]
    for seed in range(6):
        g = GameState.new(Rules(num_players=n), seed=seed, first_player=rng.randrange(n))
        while not g.done:
            g.step(agents[g.current].act(g.observation()))
            assert g.tile_count() == 106
            assert solver.can_arrange(g.table)
        assert g.winners
        assert abs(sum(g.rewards()) - 1.0) < 1e-9


def make_state(hand, table="", melded=True, pool=None):
    rules = Rules(num_players=2)
    g = GameState.new(rules, seed=0)
    g.hands[0] = C(hand)
    g.table = C(table) if table else [0] * NUM_TYPES
    g.melded = [melded, True]
    if pool is not None:
        g.pool = pool
    return g


def test_initial_meld_needs_30_points_from_own_tiles():
    g = make_state("R8 R9 R10 K1", melded=False)
    with pytest.raises(IllegalMove):
        g.step(Action.put(C("R8 R9 R10")))  # 27 points
    g = make_state("R10 R11 R12 K1", melded=False)
    g.step(Action.put(C("R10 R11 R12")))
    assert g.melded[0]


def test_meld_cannot_use_table_tiles():
    # R10 R11 on the table, but before melding P0 may not extend it
    g = make_state("R12 B1 B2", table="R9 R10 R11", melded=False)
    assert not g.is_legal(Action.put(C("R12")))


def test_rearranging_table_is_allowed_after_meld():
    # table: R3 R4 R5 R6 ; play R5 B5 K5? -> needs splitting the run:
    # R3 R4 R5 | R6? no. Use the classic: table R3 R4 R5 R6, hand R7 B6 K6
    g = make_state("B6 K6 Y1", table="R3 R4 R5 R6")
    # R6 joins B6 K6 as a group, R3 R4 R5 stays a run
    g.step(Action.put(C("B6 K6")))
    assert solver.can_arrange(g.table)


def test_illegal_play_rejected():
    g = make_state("R1 B9 K13", table="R3 R4 R5")
    with pytest.raises(IllegalMove):
        g.step(Action.put(C("B9")))
    with pytest.raises(IllegalMove):
        g.step(Action.put(C("Y7")))  # not on the rack


def test_going_out_wins():
    g = make_state("R6", table="R3 R4 R5")
    g.step(Action.put(C("R6")))
    assert g.done and g.winners == [0]
    assert g.scores()[0] > 0


def test_empty_pool_ends_after_everyone_passes():
    g = make_state("R1 K9", table="R3 R4 R5", pool=[])
    g.hands[1] = C("B2 B13")
    g.step(Action.draw())  # pass
    assert not g.done
    g.step(Action.draw())  # pass
    assert g.done
    assert g.winners == [0]  # 10 points vs 15 points
