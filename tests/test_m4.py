"""Tests for M4 pieces: style bots, the Elo ladder, league self-play and decision-time search."""

import random

import numpy as np
import pytest

from rummikub import solver
from rummikub.agents import make_agent
from rummikub.agents.search import SearchAgent, determinize
from rummikub.agents.styles import STYLE_SPECS
from rummikub.agents.value import ValueAgent, candidate_plays
from rummikub.features import DIM_V2
from rummikub.game import Action, GameState, Rules
from rummikub.ladder import fit_luce, label_of, markdown, rate, run_ladder
from rummikub.mlp import MLP
from rummikub.tiles import JOKER, NUM_TYPES, add_counts, full_deck

FAST = solver.DEFAULT_BACKEND == "rust"
MAX_TURNS = 10_000 if FAST else 30  # the pure-Python solver is much slower: cap games in CI


def _play(agents, n, seed, max_turns=MAX_TURNS):
    g = GameState.new(Rules(num_players=n), seed=seed)
    while not g.done and g.turn < max_turns:
        g.step(agents[g.current].act(g.observation(g.current)))  # raises IllegalMove if illegal
        assert g.tile_count() == 106
    return g


@pytest.mark.parametrize("n", [2, 4])
def test_style_bots_play_legal_games(n):
    specs = list(STYLE_SPECS) + ["tactician", "hoarder4"]
    for seed in range(2):
        chosen = random.Random(seed).sample(specs, n)
        _play([make_agent(s, seed=seed) for s in chosen], n, seed)


def test_joker_keeper_keeps_jokers_unless_going_out():
    from rummikub.tiles import counts_from_tiles, parse_tiles

    agent = make_agent("joker-keeper")
    g = GameState.new(Rules(num_players=2), seed=0)
    g.melded = [True, True]
    g.table = counts_from_tiles(parse_tiles("R1 R2 R3"))
    g.hands[0] = counts_from_tiles(parse_tiles("R4 J B9"))
    a = agent.act(g.observation(0))
    assert not a.is_draw and a.play[JOKER] == 0  # plays R4, keeps the joker
    g.hands[0] = counts_from_tiles(parse_tiles("R4 J"))
    a = agent.act(g.observation(0))
    assert a.play[JOKER] == 1  # R4 + joker empties the rack


def test_fit_luce_recovers_ratings():
    rng = np.random.default_rng(0)
    true = np.array([0.0, 200.0, 400.0, -100.0])
    g = 10 ** (true / 400)
    for k in (2, 4):
        P, R = [], []
        for _ in range(8000):
            t = rng.choice(4, k, replace=False)
            w = rng.choice(k, p=g[t] / g[t].sum())
            r = np.zeros(k)
            r[w] = 1
            P.append(t)
            R.append(r)
        est = fit_luce(np.array(P), np.array(R), 4)
        assert np.allclose(est - est[0], true, atol=40)


def test_ladder_end_to_end():
    res = rate(run_ladder(["greedy-tiles", "tactician", "casual"], 2, 3, seed=1, workers=2), bootstrap=20)
    assert res.games == 9 and res.elo[0] == pytest.approx(1000.0)
    assert "tactician" in markdown(res)
    res4 = rate(run_ladder(["greedy-tiles", "tactician", "casual", "human50"], 4, 4, seed=1, workers=2),
                bootstrap=5)
    assert res4.games == 4 and np.allclose(res4.rewards.sum(axis=1), 1.0)
    assert label_of("m3=value:models/m3_v2.npz") == "m3"
    assert label_of("value:models/m3_v2.npz") == "m3_v2"


def test_determinize_is_consistent_with_observation():
    g = GameState.new(Rules(num_players=4), seed=3)
    for _ in range(9):  # a few turns so the table and racks differ
        g.step(make_agent("greedy-tiles").act(g.observation()))
    obs = g.observation(g.current)
    for s in range(5):
        w = determinize(obs, random.Random(s))
        assert w.hands[obs.player] == obs.hand and w.table == obs.table
        assert [sum(h) for h in w.hands] == obs.hand_sizes
        assert len(w.pool) == obs.pool_size and w.current == obs.player
        everything = add_counts(w.table, [0] * NUM_TYPES)
        for h in w.hands:
            everything = add_counts(everything, h)
        for t in w.pool:
            everything[t] += 1
        assert everything == full_deck()


def test_hold_jokers_candidate_and_sampled_draws():
    from rummikub.tiles import counts_from_tiles, parse_tiles

    g = GameState.new(Rules(num_players=2), seed=0)
    g.melded = [True, True]
    g.table = counts_from_tiles(parse_tiles("R1 R2 R3"))
    g.hands[0] = counts_from_tiles(parse_tiles("R4 J B9"))
    obs = g.observation(0)
    plays = candidate_plays(obs, random.Random(0), 0, hold_jokers=True)
    assert any(p[JOKER] == 0 and sum(p) == 1 for p in plays)
    net = MLP(DIM_V2, (16, 8), seed=0)
    v = ValueAgent(net, draw_samples=3, seed=0).draw_value(obs)
    assert 0.0 <= v <= 1.0


def test_search_agent_plays_legal_games():
    net = MLP(DIM_V2, (16, 8), seed=1)
    for n in (2, 3):
        agents = [SearchAgent(net, top_k=2, determinizations=2, margin=1.0, seed=7),
                  *[ValueAgent(net, n_random=3, seed=i) for i in range(n - 1)]]
        _play(agents, n, seed=n, max_turns=MAX_TURNS if FAST else 12)


def test_league_training_iteration(tmp_path):
    from rummikub.train import TrainConfig, Trainer

    init = tmp_path / "init.npz"
    MLP(DIM_V2, (16, 8), seed=0).save(init)
    cfg = TrainConfig(out=str(tmp_path / "run"), minutes=0.0, games_per_iter=4, player_mix=(2, 4),
                      eval_every=0, workers=2, init_weights=str(init), league_prob=1.0,
                      snapshot_every=1, style_opponents=("hoarder",), style_share=0.5, n_random=2)
    tr = Trainer(cfg)
    assert len(tr.pool) == 1  # the starting model is the first pool member
    rng = random.Random(0)
    for _ in range(20):
        seats = tr._seats(rng, 4)
        assert seats.count("self") == 1 and len(seats) == 4
        assert all(s == "self" or s == "hoarder" or s.startswith("snap:") for s in seats)
    if FAST:
        cfg.minutes, cfg.iterations = 10.0, 1
        tr.run()
        assert tr.games == 4 and tr.games_by_n.get(2, 0) + tr.games_by_n.get(4, 0) == 4
        assert tr.games_by_n["league"] == 4 and len(tr.pool) == 2


def test_pro_record_summary(tmp_path):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "pro_record", Path(__file__).resolve().parents[1] / "scripts" / "pro_record.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = [{"date": "2026-12-12", "players": "4", "level": "pro", "ai": "coach", "result": r,
             "tiles_left": "0", "note": ""} for r in ("win", "loss", "loss", "win")]
    out = mod.summary(rows)
    assert "| pro | 4 | coach | 4 | 2 | 50%" in out and "25%" in out
    assert mod.summary([]) == "no games recorded yet"
    assert mod.load(tmp_path / "missing.csv") == []


def test_calibration_fit_and_apply():
    import math

    from rummikub import calibration

    rng = random.Random(0)
    true = [0.3, 0.8, -0.6, 0.2, -0.9]
    rows = []
    for _ in range(8000):
        v, o, m = rng.random() * 0.9 + 0.05, rng.randint(1, 14), rng.randint(1, 20)
        z = sum(c * x for c, x in zip(true, calibration.features(v, o, m)))
        rows.append((v, o, m, 1.0 if rng.random() < 1 / (1 + math.exp(-z)) else 0.0))
    coef = calibration.fit(rows)
    # the tile terms are correlated, so compare predicted probabilities, not coefficients
    grid = [(v, o, m) for v in (0.2, 0.5, 0.8) for o in (1, 2, 5, 12) for m in (3, 10, 18)]
    assert max(abs(calibration.apply(coef, *x) - calibration.apply(true, *x)) for x in grid) < 0.06
    # same tile counts -> order of options is kept
    assert calibration.apply(coef, 0.4, 1, 10) < calibration.apply(coef, 0.6, 1, 10)
    # an older 4-coefficient fit (no 1/opp term) still applies
    assert 0 < calibration.apply(true[:4], 0.5, 3, 10) < 1


def test_calibration_is_not_extrapolated_beyond_its_games():
    from rummikub import calibration

    # games where the opponent never held fewer than 6 tiles
    rng = random.Random(1)
    rows = [(rng.random() * 0.9 + 0.05, rng.randint(6, 30), rng.randint(3, 25), float(rng.random() < 0.5))
            for _ in range(3000)]
    fitted = calibration.fit_display(rows, min_count=50)
    lo, hi = fitted["opp_min"]
    assert 6 <= lo <= 7 and 29 <= hi <= 30 and fitted["my_now"][0] >= 3
    # one opponent tile is shown like the smallest count the games reached
    assert calibration.apply(fitted, 0.5, 1, 10) == calibration.apply(fitted, 0.5, lo, 10)
    assert calibration.apply(fitted, 0.5, 99, 10) == calibration.apply(fitted, 0.5, hi, 10)
    # inside the range a dict fit equals its plain coefficients
    assert calibration.apply(fitted, 0.4, 12, 10) == calibration.apply(fitted["coef"], 0.4, 12, 10)
    assert calibration.support([1, 2, 3, 4, 5], min_count=2) == [2, 4]


def test_beta_hint_uses_calibration():
    from rummikub.play import Session

    net = MLP(DIM_V2, (16, 8), seed=0)
    pred = lambda X: net.predict(np.asarray(X, dtype=np.float32)).tolist()  # noqa: E731
    coef = {"greedy": [-2.0, 1.0, 0.0, 0.0]}
    sess = Session(predict=pred, opponent="greedy", seed=1, human_first=True, calibration=coef)
    import json

    opts = json.loads(sess.hint())["options"]
    assert opts and all(o["calibrated"] for o in opts)
    assert all(o["win"] < o["raw"] for o in opts)  # the -2 offset lowers every estimate
    wins = [o["win"] for o in opts]
    assert wins == sorted(wins, reverse=True)


def test_beta_ai_estimate_uses_calibration():
    import json

    from rummikub.play import Session

    net = MLP(DIM_V2, (16, 8), seed=0)
    pred = lambda X: net.predict(np.asarray(X, dtype=np.float32)).tolist()  # noqa: E731
    raw = Session(predict=pred, opponent="value", seed=3, human_first=True)
    cal = Session(predict=pred, opponent="value", seed=3, human_first=True,
                  calibration={"value": [-3.0, 1.0, 0.0, 0.0]})
    for s in (raw, cal):
        s.human_draw()
        s.ai_move()
    a, b = (json.loads(s.state())["ai_estimate"] for s in (raw, cal))
    assert a is not None and b is not None and b < a
