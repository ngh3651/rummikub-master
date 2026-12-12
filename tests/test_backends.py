"""Differential test: the Rust solver must give exactly the same answers as Python."""

import random

import pytest

from rummikub import solver
from rummikub.agents import GreedyAgent, RandomAgent
from rummikub.game import GameState, Rules
from rummikub.tiles import NUM_TYPES
from test_solver import constructed_counts, random_counts

pytestmark = pytest.mark.skipif(solver._core is None, reason="rummikub_core not built")


def same(mandatory, optional, weights=None, min_points=0):
    a = solver.solve(mandatory, optional, weights, min_points, backend="python")
    b = solver.solve(mandatory, optional, weights, min_points, backend="rust")
    if a is None or b is None:
        assert a is None and b is None
        return
    assert a.weight == b.weight
    assert a.used == b.used
    assert a.arrangement == b.arrangement


def test_random_small_cases_identical():
    rng = random.Random(10)
    for _ in range(1500):
        lo = rng.randint(1, 9)
        table = constructed_counts(rng, rng.randint(1, 4)) if rng.random() < 0.6 else random_counts(
            rng, rng.randint(0, 10), lo, lo + 4)
        hand = random_counts(rng, rng.randint(0, 8), lo, min(13, lo + 4))
        hand = [max(0, min(h, 2 - t)) for h, t in zip(hand, table)]  # at most 2 of each type
        w = None if rng.random() < 0.3 else [rng.uniform(-1, 2) for _ in range(NUM_TYPES)]
        same(table, hand, w)
        same(hand, [0] * NUM_TYPES, None, 30)  # meld check
        same([0] * NUM_TYPES, hand, w, 30)     # best initial meld


def test_states_from_real_games_identical():
    agents = [GreedyAgent("tiles"), RandomAgent(seed=3), GreedyAgent("points"), RandomAgent(seed=4)]
    rng = random.Random(11)
    checked = 0
    for seed in range(4):
        g = GameState.new(Rules(num_players=4), seed=seed)
        while not g.done:
            if g.turn % 3 == 0:
                h = g.hands[g.current]
                w = [rng.uniform(-1, 2) for _ in range(NUM_TYPES)]
                same(g.table, h, w)
                checked += 1
            g.step(agents[g.current].act(g.observation()))
    assert checked > 20
