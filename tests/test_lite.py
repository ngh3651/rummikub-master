"""The NumPy-free browser agent must match the NumPy training agent exactly."""

import random

import numpy as np
import pytest

from rummikub import solver
from rummikub.agents import GreedyAgent
from rummikub.agents.candidates import candidate_plays
from rummikub.agents.value import ValueAgent
from rummikub.features import DIM_V1, DIM_V2, encode
from rummikub.game import GameState, Rules
from rummikub.lite import LiteValueAgent, PureMLP, encode_list
from rummikub.mlp import MLP


def _positions(n_games=6, players=(2, 3, 4)):
    for seed in range(n_games):
        n = players[seed % len(players)]
        g = GameState.new(Rules(num_players=n), seed=seed)
        bot = GreedyAgent("tiles")
        while not g.done:
            yield g
            g.step(bot.act(g.observation()))


@pytest.mark.parametrize("version", [1, 2])
def test_encode_list_matches_numpy(version):
    for g in _positions():
        p = g.current
        sizes = [sum(h) for h in g.hands]
        a = encode(g.rules, p, g.hands[p], g.table, g.melded, sizes, len(g.pool), version)
        b = np.array(encode_list(g.rules, p, g.hands[p], g.table, g.melded, sizes, len(g.pool), version),
                     dtype=np.float32)
        assert np.array_equal(a, b)


def test_pure_mlp_matches_numpy():
    net = MLP(DIM_V1, (8, 4), seed=2)
    X = np.random.default_rng(0).random((5, DIM_V1)).astype(np.float32)
    pure = PureMLP([p.tolist() for p in net.params])
    assert np.allclose(pure(X.tolist()), net.predict(X), atol=1e-5)


def test_lite_batched_draw_features_match_one_solve_per_draw():
    net = MLP(DIM_V2, (8,), seed=1)
    b = LiteValueAgent(lambda X: net.predict(np.asarray(X, dtype=np.float32)), version=2, n_random=4)
    max_turns = 10_000 if solver.DEFAULT_BACKEND == "rust" else 6
    g = GameState.new(Rules(num_players=3), seed=23)
    while not g.done and g.turn < max_turns:
        obs = g.observation()
        types = [t for t, u in enumerate(obs.unseen) if u > 0]
        assert b._draws(obs, types) == [b._after_draw(obs, t) for t in types]
        plays = candidate_plays(obs, random.Random(g.turn), 4)
        assert b._plays(obs, plays) == [b._after_play(obs, S) for S in plays]
        g.step(b.act(obs))


@pytest.mark.parametrize("n", [2, 4])
def test_lite_agent_plays_like_numpy_agent(n):
    net = MLP(DIM_V2, (32, 16), seed=5)

    def predict(X):
        return net.predict(np.asarray(X, dtype=np.float32))

    # the pure-Python solver is ~25x slower; there a shorter stretch of each game is compared
    max_turns = 10_000 if solver.DEFAULT_BACKEND == "rust" else 12
    for seed in range(2):
        g = GameState.new(Rules(num_players=n), seed=100 + seed)
        a = ValueAgent(net, n_random=6, seed=seed)
        b = LiteValueAgent(predict, version=2, n_random=6, seed=seed)
        while not g.done and g.turn < max_turns:
            obs = g.observation()
            ea, eb = a.evaluate(obs), b.evaluate(obs)
            assert [s for _, s in ea] == [s for _, s in eb] or abs(ea[0][0] - ea[1][0]) < 1e-6
            assert np.allclose([v for v, _ in ea], [v for v, _ in eb], atol=1e-6)
            g.step(a.act(obs) if random.random() < 0.5 else b.act(obs))
            b.rng.setstate(a.rng.getstate())
