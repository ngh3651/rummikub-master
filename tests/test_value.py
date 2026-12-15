"""Tests for the M3 learning pieces: features, the NumPy MLP, TD targets and the value agent."""

import random

import numpy as np
import pytest

from rummikub import solver
from rummikub.agents.value import ValueAgent, candidate_plays
from rummikub.features import DIM_V1, DIM_V2, encode, mobility
from rummikub.game import Action, GameState, Rules
from rummikub.mlp import MLP
from rummikub.tiles import NUM_TYPES, counts_from_tiles, parse_tiles
from rummikub.train import _lambda_returns


def C(s):
    return counts_from_tiles(parse_tiles(s))


EMPTY = [0] * NUM_TYPES


def test_encode_dims_and_tile_planes():
    rules = Rules(num_players=3)
    hand, table = C("R1 R1 B5"), C("K7 K8 K9")
    x1 = encode(rules, 0, hand, table, [True, False, True], [3, 10, 12], 40)
    x2 = encode(rules, 0, hand, table, [True, False, True], [3, 10, 12], 40, version=2)
    assert x1.shape == (DIM_V1,) and x2.shape == (DIM_V2,)
    assert np.array_equal(x1, x2[:DIM_V1])
    r1 = parse_tiles("R1")[0]
    assert x1[r1] == 1 and x1[NUM_TYPES + r1] == 1  # two copies of R1 in hand
    assert x1.sum() > 0 and np.isfinite(x2).all()


def test_mobility_melded_and_initial_meld():
    rules = Rules()
    # Melded: R4 extends the run on the table, B9 cannot be placed.
    m = mobility(rules, C("R4 B9"), C("R1 R2 R3"), melded_me=True)
    assert m[0] == pytest.approx(1 / 14) and m[1] == 1 and m[2] == 0
    # Same rack can be emptied when both tiles fit.
    m = mobility(rules, C("R4 K10"), C("R1 R2 R3 K11 K12 K13"), melded_me=True)
    assert m[0] == pytest.approx(2 / 14) and m[2] == 1
    # Not melded: 1-2-3 run is only 6 points, below the 30-point initial meld.
    m = mobility(rules, C("R1 R2 R3"), EMPTY, melded_me=False)
    assert m.tolist() == [0.0, 0.0, 0.0]
    m = mobility(rules, C("R10 R11 R12 B1"), EMPTY, melded_me=False)
    assert m[0] == pytest.approx(3 / 14) and m[1] == 1 and m[2] == 0


def test_mlp_gradient_matches_numeric():
    rng = np.random.default_rng(0)
    net = MLP(6, (5, 4), seed=1)
    for k in range(len(net.params)):
        net.params[k] = net.params[k].astype(np.float64)
        net.params[k] += 0.1 * rng.standard_normal(net.params[k].shape)  # non-zero biases
    x = rng.standard_normal((8, 6))
    y = rng.random(8)

    def loss():
        z = net.logits(x)
        p = 1.0 / (1.0 + np.exp(-z))
        return -np.mean(y * np.log(p + 1e-6) + (1 - y) * np.log(1 - p + 1e-6))

    _, grads = net.gradients(x, y)
    eps = 1e-6
    for k, P in enumerate(net.params):
        for idx in [tuple(rng.integers(0, s) for s in P.shape) for _ in range(4)]:
            P[idx] += eps
            up = loss()
            P[idx] -= 2 * eps
            down = loss()
            P[idx] += eps
            assert grads[k][idx] == pytest.approx((up - down) / (2 * eps), rel=1e-3, abs=1e-6)


def test_widen_input_keeps_outputs():
    net = MLP(DIM_V1, (16, 8), seed=3)
    x = np.random.default_rng(1).random((5, DIM_V1)).astype(np.float32)
    before = net.predict(x)
    net.widen_input(DIM_V2)
    x2 = np.concatenate([x, np.ones((5, DIM_V2 - DIM_V1), dtype=np.float32)], axis=1)
    assert np.allclose(before, net.predict(x2))
    net.train_step(x2, np.ones(5, dtype=np.float32))  # Adam state was widened too


def test_lambda_returns():
    values = np.array([0.5, 0.2, 0.6, 0.4, 0.9], dtype=np.float32)
    players = [0, 1, 0, 1, 0]
    rewards = [1.0, 0.0]
    t = _lambda_returns(values, players, rewards, lam=0.5)
    assert t[4] == pytest.approx(1.0)
    assert t[2] == pytest.approx(0.5 * 0.9 + 0.5 * 1.0)
    assert t[0] == pytest.approx(0.5 * 0.6 + 0.5 * t[2])
    assert t[3] == pytest.approx(0.0)
    assert t[1] == pytest.approx(0.5 * 0.4 + 0.5 * 0.0)
    mc = _lambda_returns(values, players, rewards, lam=1.0)
    assert mc.tolist() == [1.0, 0.0, 1.0, 0.0, 1.0]


def test_mobility_draws_known_cases():
    """Largest play after drawing each tile, melded and not, jokers included."""
    J = parse_tiles("J")[0]

    def draws(hand, table, names, min_points=0):
        types = [parse_tiles(s)[0] for s in names]
        return solver.mobility_draws(table, C(hand), types, min_points)

    # Melded: R4 extends the table's run, a joker can too, B8 and R5 fit nowhere.
    assert draws("B9", C("R1 R2 R3"), ["R4", "B8", "R5", "J"]) == [1, 0, 0, 1]
    # Not melded: R10 R11 is only 21 points; a third tile of the run makes 30 or more.
    assert draws("R10 R11 B1", EMPTY, ["R12", "R9", "R13", "J", "B1"], 30) == [3, 3, 0, 3, 0]
    # The same type twice, and no types at all.
    assert draws("R10 R11", EMPTY, ["R12", "R12"], 30) == [3, 3]
    assert draws("R10 R11", EMPTY, [], 30) == []
    assert J == NUM_TYPES - 1


def test_batched_draw_features_match_one_solve_per_draw():
    """The features after every draw and after every candidate play, from the batched
    solves, equal those computed one solve at a time, so batching changes no value and
    no move."""
    from rummikub.agents import make_agent

    agent = ValueAgent(MLP(DIM_V2, (8,), seed=1), n_random=4, seed=0)
    max_turns = 10_000 if solver.DEFAULT_BACKEND == "rust" else 6
    checked = 0
    for n, seed, bot in ((2, 21, "hoarder"), (4, 22, "greedy-tiles")):
        g = GameState.new(Rules(num_players=n), seed=seed)
        bot = make_agent(bot)
        while not g.done and g.turn < max_turns:
            obs = g.observation(g.current)
            types = [t for t in range(NUM_TYPES) if obs.unseen[t] > 0]
            batched = agent._draws(obs, types)
            one_by_one = np.stack([agent._after_draw(obs, t) for t in types])
            assert np.array_equal(batched, one_by_one)
            plays = candidate_plays(obs, random.Random(checked), 4)
            if plays:
                assert np.array_equal(agent._plays(obs, plays), np.stack([agent._after_play(obs, S) for S in plays]))
            checked += 1
            g.step(bot.act(obs))
    assert checked >= 12


def test_candidate_plays_are_legal():
    g = GameState.new(Rules(num_players=2), seed=4)
    obs = g.observation(g.current)
    for S in candidate_plays(obs, random.Random(0), 8):
        assert all(s <= h for s, h in zip(S, obs.hand))
        assert g.is_legal(Action.put(S))


@pytest.mark.parametrize("dim", [DIM_V1, DIM_V2])
@pytest.mark.parametrize("n", [2, 4])
def test_value_agent_plays_full_games(dim, n):
    net = MLP(dim, (32, 16), seed=n)
    # The pure-Python solver is ~25x slower; there a capped game still checks legality.
    max_turns = 10_000 if solver.DEFAULT_BACKEND == "rust" else 40
    for seed in range(2):
        agents = [ValueAgent(net, n_random=4, epsilon=0.1, seed=seed + i) for i in range(n)]
        g = GameState.new(Rules(num_players=n), seed=seed)
        while not g.done and g.turn < max_turns:
            g.step(agents[g.current].act(g.observation(g.current)))  # raises IllegalMove if illegal
            assert g.tile_count() == 106
        if g.done:
            assert sum(g.rewards()) == pytest.approx(1.0)
