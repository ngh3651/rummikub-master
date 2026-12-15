"""PLAN_V2 stage 3: extra outputs, expected draw backups, the full-information critic,
rare starts and the training options that use them (``train.py``)."""

import pickle

import numpy as np
import pytest

from rummikub import solver
from rummikub.features import DIM_ORACLE, DIM_V2, ORACLE_PER_OPP, oracle_extra
from rummikub.game import Rules
from rummikub.mlp import MLP
from rummikub.tiles import NUM_TYPES, counts_from_tiles, parse_tiles
from rummikub.train import AUX_KINDS, N_AUX, TrainConfig, Trainer, _play_games, aux_targets, pool_mean

FAST = solver.DEFAULT_BACKEND == "rust"


def C(s):
    return counts_from_tiles(parse_tiles(s))


def _sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def test_extra_outputs_gradient_matches_numeric():
    rng = np.random.default_rng(0)
    heads = ("bce", "mse", "soft", "soft", "soft")
    net = MLP(6, (5, 4), seed=1, heads=heads)
    for k in range(len(net.params)):
        net.params[k] = net.params[k].astype(np.float64)
        net.params[k] += 0.1 * rng.standard_normal(net.params[k].shape)
    n = 8
    x = rng.standard_normal((n, 6)).astype(np.float32).astype(np.float64)
    y = rng.random(n)
    t = rng.random((n, 5))
    w = rng.random((n, 5)) + 0.5
    w[1, :] = 0.0                       # a row without any extra target
    w[2, 4] = 0.0                       # a 2-seat row: the third softmax member does not exist
    t[:, 2:] = 0.0
    for i in range(n):
        live = [j for j in range(2, 5) if w[i, j] > 0]
        w[i, live] = w[i, live[0]] if live else 0.0          # one weight per softmax row
        if live:
            t[i, live[i % len(live)]] = 1.0
    eps = 1e-6

    def loss():
        Z = net.outputs(x.copy())
        p = _sig(Z[:, 0])
        L = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
        q = _sig(Z[:, 1])
        L += -(w[:, 0] * (t[:, 0] * np.log(q + eps) + (1 - t[:, 0]) * np.log(1 - q + eps))).sum() / n
        L += (w[:, 1] * (Z[:, 2] - t[:, 1]) ** 2).sum() / (2 * n)
        for i in range(n):
            live = w[i, 2:] > 0
            if not live.any():
                continue
            z = Z[i, 3:][live]
            s = np.exp(z - z.max())
            s /= s.sum()
            L += -w[i, 2:][live].max() * (t[i, 2:][live] * np.log(s + eps)).sum() / n
        return L

    main, grads = net.gradients(x, y, t, w)
    assert net.last_aux_loss > 0
    assert main + net.last_aux_loss == pytest.approx(loss(), rel=1e-6)
    h = 1e-6
    for k, P in enumerate(net.params):
        for idx in [tuple(rng.integers(0, s) for s in P.shape) for _ in range(5)]:
            P[idx] += h
            up = loss()
            P[idx] -= 2 * h
            down = loss()
            P[idx] += h
            assert grads[k][idx] == pytest.approx((up - down) / (2 * h), rel=1e-3, abs=1e-6)


def test_added_heads_keep_the_value_and_value_only_drops_them(tmp_path):
    net = MLP(DIM_V2, (16, 8), seed=3)
    x = np.random.default_rng(1).random((5, DIM_V2)).astype(np.float32)
    before = net.predict(x)
    net.add_heads(AUX_KINDS, seed=2)
    assert net.n_out == 1 + N_AUX and net.heads == AUX_KINDS
    assert np.allclose(before, net.predict(x))
    heads = net.predict_heads(x)
    assert heads.shape == (5, N_AUX)
    assert np.allclose(heads[:, 8:].sum(axis=1), 1.0)          # the seat softmax
    net.train_step(x, np.ones(5, dtype=np.float32), np.zeros((5, N_AUX)), np.ones((5, N_AUX)))
    lean = net.value_only()
    assert lean.n_out == 1 and np.allclose(lean.predict(x), net.predict(x))
    net.save(tmp_path / "full.npz")
    again = MLP.load(tmp_path / "full.npz")
    assert again.n_out == 1 + N_AUX and np.allclose(again.predict(x), net.predict(x))


def test_aux_targets_two_players():
    # moves 0..9 alternate P0, P1; P1 empties its rack with move 9
    players = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    moves = list(range(10))
    T, W = aux_targets(players, moves, 2, 9, [1], True, [5, 0], weight=0.5)
    me, opp = T[:, 0:3], T[:, 3:6]
    assert me[9].tolist() == [1, 1, 1]          # the go-out itself
    assert me[7].tolist() == [1, 1, 1]          # out with its next move
    assert me[5].tolist() == [0, 1, 1]
    assert me[1].tolist() == [0, 0, 0]          # five moves later
    assert opp[8].tolist() == [1, 1, 1]         # the opponent goes out before P0 moves again
    assert opp[6].tolist() == [0, 1, 1]
    assert opp[2].tolist() == [0, 0, 0]
    assert opp[1::2].sum() == 0 and me[0::2].sum() == 0
    assert T[0, 6] == pytest.approx(5 / 30) and T[0, 7] == 0.0 and T[1, 6] == 0.0 and T[1, 7] == pytest.approx(5 / 30)
    assert T[0, 8:].tolist() == [0, 1, 0, 0] and T[1, 8:].tolist() == [1, 0, 0, 0]
    assert W[0].tolist() == [0.5] * 10 + [0, 0]


def test_aux_targets_tie_on_rack_values():
    T, W = aux_targets([1], [4], 3, 30, [0, 2], False, [3, 7, 3])
    assert T[0, :6].sum() == 0                  # nobody went out
    assert T[0, 8:11].tolist() == [0, 0.5, 0.5] and W[0, 8:].tolist() == [1, 1, 1, 0]


def test_pool_mean_counts_every_copy():
    assert pool_mean(([0, 5, 52], [0.2, 0.6, 0.9]), [5, 5, 0, 52]) == pytest.approx((0.6 * 2 + 0.2 + 0.9) / 4)


def test_oracle_sees_each_opponents_rack_and_immediate_go_out():
    rules = Rules(num_players=3)
    hands = [C("B1"), C("R4"), C("R10 R11 R12 K5")]
    table = C("R1 R2 R3")
    x = oracle_extra(rules, 0, hands, table, [True, True, False])
    assert x.shape == (DIM_ORACLE - DIM_V2,)
    a, b = x[:ORACLE_PER_OPP], x[ORACLE_PER_OPP:2 * ORACLE_PER_OPP]
    assert a[:NUM_TYPES].sum() == 1 and a[2 * NUM_TYPES] == 1.0         # R4 completes R1-R4
    assert b[:NUM_TYPES].sum() == 4 and b[2 * NUM_TYPES] == 0.0         # K5 is left over
    assert b[2 * NUM_TYPES + 1] == pytest.approx(3 / 14)                # its 33-point initial meld
    assert x[2 * ORACLE_PER_OPP:].sum() == 0                            # no third opponent
    y = oracle_extra(Rules(num_players=2), 1, [C("R10 R11 R12"), C("B2")], table, [False, True])
    assert y[2 * NUM_TYPES] == 1.0                                      # its whole rack is a meld


@pytest.mark.skipif(not FAST, reason="needs the Rust solver for whole self-play games")
def test_play_games_with_every_stage3_option():
    net = MLP(DIM_V2, (16, 8), seed=0, heads=AUX_KINDS)
    critic = MLP(DIM_ORACLE, (16, 8), seed=1)
    opts = {"expected_draws": True, "aux": 0.5, "oracle": 0.5, "oracle_weights": critic.get_weights(),
            "oracle_hidden": (16, 8), "threat_worlds": 4, "rare_starts": 1.0}
    res = _play_games((net.get_weights(), (16, 8), [(3, ["self", "self"]), (4, ["self", "greedy-points", "self"])],
                       0.05, 2, 0.7, opts))
    n = len(res["y"])
    assert n > 20 and res["x"].shape == (n, DIM_V2) and res["ox"].shape == (n, DIM_ORACLE)
    assert res["aux_t"].shape == (n, N_AUX) and res["oy"].shape == (n,)
    assert np.all((res["y"] >= 0) & (res["y"] <= 1)) and np.all((res["oy"] >= 0) & (res["oy"] <= 1))
    assert np.all(res["aux_t"][:, :6].astype(np.float32).sum(axis=1) <= 3)


@pytest.mark.skipif(not FAST, reason="needs the Rust solver for whole self-play games")
def test_trainer_with_every_stage3_option_saves_and_resumes(tmp_path):
    init = tmp_path / "init.npz"
    MLP(DIM_V2, (16, 8), seed=0).save(init)
    cfg = TrainConfig(out=str(tmp_path / "run"), minutes=10.0, iterations=1, games_per_iter=4,
                      player_mix=(2, 3), eval_every=0, workers=2, init_weights=str(init), league_prob=0.5,
                      snapshot_every=1, pool_max=1, style_opponents=("hoarder",), n_random=2,
                      expected_draws=True, aux=0.5, oracle=0.5, threat_worlds=4, rare_starts=0.5)
    tr = Trainer(cfg)
    assert tr.net.heads == AUX_KINDS and tr.oracle.params[0].shape[0] == DIM_ORACLE
    tr.run()
    assert tr.games == 4 and tr.bn > 0 and len(tr.pool) == 2
    assert np.isfinite(tr.box[:tr.bn].astype(np.float32)).all()
    assert MLP.load(tmp_path / "run" / "value.npz").n_out == 1
    assert MLP.load(tmp_path / "run" / "latest.npz").n_out == 1 + N_AUX
    with open(tmp_path / "run" / "log.csv") as f:
        header, row = f.read().splitlines()[:2]
    cols = dict(zip(header.split(","), row.split(",")))
    assert cols["aux_loss"] != "" and cols["oracle_loss"] != "" and cols["exploit_games"] == ""
    again = Trainer(cfg)
    assert again.iteration == 1 and again.oracle is not None and again.net.heads == AUX_KINDS
    with open(tmp_path / "run" / "state.pkl", "rb") as f:
        assert pickle.load(f)["games"] == 4


def _nightly():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "nightly", Path(__file__).resolve().parents[1] / "scripts" / "nightly.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_nightly_config_and_plan():
    nightly = _nightly()
    conf = nightly.load_config()
    assert 1 <= len(conf["variants"]) <= 4                       # the agreed budget: about 4 runners
    for name in conf["variants"]:
        cfg = nightly.train_config(name, 1.0, conf, runs="r")
        assert cfg.out == f"r/{name}" and cfg.init_weights.endswith("m5.npz") and cfg.save_every > 0
    base = nightly.train_config("base", 1.0, conf)
    assert not (base.expected_draws or base.aux or base.oracle or base.threat_worlds or base.rare_starts)
    night = nightly.plan({"EVENT": "schedule"}, conf)
    assert night["minutes"] == "270" and night["deals"] == "300" and int(night["train_timeout"]) <= 305
    assert json_list(night["variants"]) == list(conf["variants"])
    pr = nightly.plan({"EVENT": "pull_request"}, conf)
    assert pr["minutes"] == "2" and pr["deals"] == "2"
    manual = nightly.plan({"EVENT": "workflow_dispatch", "ONLY": "base, signal", "MINUTES": "999"}, conf)
    assert json_list(manual["variants"]) == ["base", "signal"] and manual["minutes"] == "290"
    with pytest.raises(SystemExit):
        nightly.plan({"ONLY": "nope"}, conf)
    with pytest.raises(SystemExit):
        nightly.train_config("nope", 1.0, conf)
    assert nightly.eval_key(conf, 200) != nightly.eval_key(conf, 100)


def json_list(s):
    import json

    return json.loads(s)


def test_nightly_report_and_history(tmp_path):
    import csv
    import json

    nightly = _nightly()
    cell = {"deals": 2, "win": 0.75, "lo": 0.5, "hi": 1.0, "turns": 60.0, "results": "cc6c"}
    four = {"opponent": "greedy-tiles", "games": 4, "win": 0.5, "lo": 0.15, "hi": 0.85, "turns": 70.0,
            "results": "0c0c"}
    two = {"greedy-tiles": cell, "hoarder99": cell, "value:models/m5.npz?t=24&det=1": cell}
    ref_two = dict(two, hoarder99=dict(cell, results="c0c0"))        # per deal the variant scores +0.5, +0.25 more
    (tmp_path / "ev").mkdir()
    (tmp_path / "ev" / "reference.json").write_text(json.dumps({"name": "m5", "two_player": ref_two,
                                                                "four_player": four}))
    (tmp_path / "ev" / "signal.json").write_text(json.dumps(
        {"name": "signal", "games": 1234, "commit": "abc", "night": {"games": 1000, "minutes": 60, "games_per_hour": 1000},
         "two_player": two, "four_player": four}))
    hist = tmp_path / "history.csv"
    hist.write_text("date,name,games\n2026-12-15,base,1344\n")      # a row from another generation
    for date in ("2026-12-16", "2026-12-17"):
        nightly.main(["report", "--evals", str(tmp_path / "ev"), "--history", str(hist), "--date", date,
                      "--out", str(tmp_path / "report.md")])
    text = (tmp_path / "report.md").read_text()
    assert "| **m5** | 기준 | - |" in text and "| **signal** | 1,234 | 1,000판 (1,000/시간) |" in text
    assert "참는 봇 2인" in text and "m5와 2인" in text and "75.0% (50.0%~100.0%)" in text
    # the paired comparison with the reference: same results -> 0; +0.5 and +0.25 -> +37.5%p, interval above 0
    assert "## m5와 같은 패로 비교" in text
    assert ("| **signal** | +0.0%p (+0.0~+0.0) | **+37.5%p (+13.0~+62.0)** | +0.0%p (+0.0~+0.0) "
            "| +0.0%p (+0.0~+0.0) |") in text
    rows = list(csv.DictReader(hist.open()))
    assert [r["date"] for r in rows] == ["2026-12-16", "2026-12-17"] and rows[0]["name"] == "signal"
    assert rows[0]["generation"] == str(nightly.load_config()["generation"])
    assert rows[1]["참는 봇 2인"] == "0.75" and rows[1]["greedy-tiles 4p"] == "0.5"


def test_nightly_restore_keeps_only_the_current_generation(tmp_path):
    import tarfile

    nightly = _nightly()
    conf = nightly.load_config()
    runs = tmp_path / "runs"

    def archive(gen, extra=None):
        src = tmp_path / "src" / "base"
        src.mkdir(parents=True, exist_ok=True)
        (src / "state.pkl").write_bytes(b"x")
        mark = src / "generation"
        if gen is None:
            mark.unlink(missing_ok=True)
        else:
            mark.write_text(str(gen))
        path = tmp_path / "base.tar.gz"
        with tarfile.open(path, "w:gz") as tf:
            tf.add(src, arcname="base")
            if extra:
                tf.add(src / "state.pkl", arcname=extra)
        return path

    assert nightly.restore("base", archive(conf["generation"]), conf, str(runs))
    assert (runs / "base" / "state.pkl").exists()
    assert not nightly.restore("base", archive(None), conf, str(runs))      # made before generations
    assert not (runs / "base").exists()
    assert not nightly.restore("base", archive(conf["generation"] + 1), conf, str(runs))
    with pytest.raises(SystemExit):
        nightly.restore("base", archive(conf["generation"], extra="other/state.pkl"), conf, str(runs))


def test_color_relabelling_is_exact():
    import random as _random

    from rummikub.agents import make_agent
    from rummikub.features import DIM_V1, color_permutation_index, encode, recolor
    from rummikub.game import GameState

    idx2, idx1, idxo = (color_permutation_index(d) for d in (DIM_V2, DIM_V1, DIM_ORACLE))
    assert idx2.shape == (24, DIM_V2) and idxo.shape == (24, DIM_ORACLE)
    assert all(sorted(row) == list(range(DIM_V2)) for row in idx2)          # each is a permutation
    assert np.array_equal(idx1, idx2[:, :DIM_V1])
    import itertools

    perms = list(itertools.permutations(range(4)))
    rules = Rules(num_players=3)
    g = GameState.new(rules, seed=11)
    agents = [make_agent("greedy-tiles") for _ in range(3)]
    for _ in range(14):                       # a position with a table, racks of mixed colors
        g.step(agents[g.current].act(g.observation(g.current)))
    for i in _random.Random(0).sample(range(24), 5):
        perm = perms[i]
        hands = [recolor(h, perm) for h in g.hands]
        table = recolor(g.table, perm)
        sizes = [sum(h) for h in g.hands]
        for p in range(3):
            x = encode(rules, p, g.hands[p], g.table, g.melded, sizes, len(g.pool), 2)
            y = encode(rules, p, hands[p], table, g.melded, sizes, len(g.pool), 2)
            assert np.array_equal(x[idx2[i]], y)                           # mobility included
            xo = np.concatenate([x, oracle_extra(rules, p, g.hands, g.table, g.melded)])
            yo = np.concatenate([y, oracle_extra(rules, p, hands, table, g.melded)])
            assert np.array_equal(xo[idxo[i]], yo)


@pytest.mark.skipif(not FAST, reason="needs the Rust solver for whole self-play games")
def test_exploiter_plays_the_learner_and_joins_the_pool(tmp_path):
    import random as _random

    init = tmp_path / "init.npz"
    MLP(DIM_V2, (16, 8), seed=0).save(init)
    cfg = TrainConfig(out=str(tmp_path / "run"), minutes=10.0, iterations=1, games_per_iter=6, player_mix=(2, 3),
                      eval_every=0, workers=2, init_weights=str(init), league_prob=0.5, snapshot_every=1,
                      style_opponents=("hoarder",), n_random=2, exploit_share=0.5, exploit_every=1,
                      color_aug=True, oracle=0.5)
    tr = Trainer(cfg)
    assert tr.exploiter is not None and tr.perm.shape == (24, DIM_V2) and tr.operm.shape == (24, DIM_ORACLE)
    tr.run()
    assert tr.games_by_n.get("exploit", 0) > 0 and tr.ex_bn > 0 and len(tr.exploit_pool) == 1
    seats = [tr._seats(_random.Random(s), 3) for s in range(60)]
    assert any("exploit" in s for s in seats)
    assert any(any(x.startswith("snap:") and "exploit" in x for x in s) for s in seats)
    assert all(s.count("self") + s.count("exploit") >= 1 for s in seats)
    with open(tmp_path / "run" / "log.csv") as f:
        header, row = f.read().splitlines()[:2]
    assert header.endswith("exploit_games,exploit_loss") and row.split(",")[-1] != ""
    again = Trainer(cfg)
    assert again.exploiter is not None and again.exploit_pool == tr.exploit_pool


def test_every_game_result_is_kept_in_order():
    from rummikub.arena import run_duplicate_parallel, run_match_parallel
    from rummikub.game import Rules

    r = run_duplicate_parallel(["greedy-tiles", "hoarder99"], 3, seed=5, workers=2)
    assert len(r.game_scores) == 6
    assert r.deal_scores == [(r.game_scores[2 * d] + r.game_scores[2 * d + 1]) / 2 for d in range(3)]
    specs = ["greedy-tiles", "hoarder", "greedy-tiles", "hoarder"]
    m = run_match_parallel(specs, 6, Rules(num_players=4), seed=3, workers=2)
    assert len(m.game_scores) == 6 and abs(sum(m.game_scores) - m.wins[0]) < 1e-9
    assert run_match_parallel(specs, 6, Rules(num_players=4), seed=3, workers=3).game_scores == m.game_scores
    nightly = _nightly()
    assert nightly.encode_scores([0, 1, 1 / 2, 1 / 3, 1 / 4]) == "0c643"
    assert nightly.decode_scores("0c643") == [0, 1, 1 / 2, 1 / 3, 1 / 4]
    a = {"results": nightly.encode_scores([1, 1, 1, 0, 1, 1])}
    b = {"results": nightly.encode_scores([1, 0, 1, 0, 0, 1])}
    m_, lo, hi = nightly.paired_difference(a, b, 2)      # per deal: +0.5, 0, +0.5
    assert abs(m_ - 1 / 3) < 1e-12 and lo < m_ < hi
    assert nightly.paired_difference(a, {"results": "c"}, 2) is None and nightly.paired_difference(a, {}, 1) is None
