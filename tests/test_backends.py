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


def _draw_positions(n_games, seed):
    """(mandatory, rack, min_points) from real games: melded and not, racks small to large."""
    from rummikub.agents import make_agent

    rng = random.Random(seed)
    out = []
    for k in range(n_games):
        g = GameState.new(Rules(num_players=rng.choice([2, 4])), seed=seed * 1000 + k)
        bots = [make_agent(rng.choice(["casual-plus", "hoarder", "hoarder99", "greedy-tiles"]))
                for _ in range(g.rules.num_players)]
        while not g.done and g.turn < 160:
            if rng.random() < 0.25:
                p = g.current
                melded = g.melded[p]
                out.append((list(g.table) if melded else [0] * NUM_TYPES, list(g.hands[p]),
                            0 if melded else g.rules.initial_meld))
            g.step(bots[g.current].act(g.observation()))
    return out


def _one_solve_per_type(mandatory, rack, types, min_points, backend):
    out = []
    for t in types:
        opt = list(rack)
        opt[t] += 1
        r = solver.solve(mandatory, opt, None, min_points, with_arrangement=False, backend=backend)
        out.append(0 if r is None else r.num_used)
    return out


def test_batched_draw_mobility_matches_one_solve_per_type():
    """Rust's one-pass mobility for every draw (mobility_draws_core) against one Rust solve
    per drawn type, on positions from games of patient and greedy bots."""
    positions = _draw_positions(14, seed=5)
    assert len(positions) > 120
    for mand, rack, mp in positions:
        types = [t for t in range(NUM_TYPES) if mand[t] + rack[t] < 2]
        assert solver.mobility_draws(mand, rack, types, mp, backend="rust") == \
            _one_solve_per_type(mand, rack, types, mp, "rust")


def test_batched_draw_mobility_matches_python_reference():
    rng = random.Random(12)
    for mand, rack, mp in _draw_positions(4, seed=6):
        if sum(rack) > 9 or rng.random() < 0.5:  # the Python solver is slow on big racks
            continue
        types = [t for t in range(NUM_TYPES) if mand[t] + rack[t] < 2]
        assert solver.mobility_draws(mand, rack, types, mp, backend="rust") == \
            solver.mobility_draws(mand, rack, types, mp, backend="python")


def _weight_sets(rng, rack, n=12):
    present = [t for t in range(NUM_TYPES) if rack[t]]
    out = [[1.0] * NUM_TYPES]
    for _ in range(n):
        keep = rng.uniform(0.1, 0.8)
        w = [1.0 + 0.01 * rng.random() for _ in range(NUM_TYPES)]
        for t in present:
            if rng.random() < keep:
                w[t] = -1.0
        out.append(w)
    return out


def test_best_plays_and_forced_mobility_match_one_solve_each():
    """One list of reachable states answering many weight vectors (best_plays_core) and the
    mobility after many plays (forced_mobility_core) against one Rust solve per query, with
    the states listed and with the fallback that solves each query (max_nodes=1)."""
    rng = random.Random(7)
    positions = _draw_positions(8, seed=8)
    assert len(positions) > 80
    for i, (mand, rack, mp) in enumerate(positions):
        ws = _weight_sets(rng, rack)
        want = [solver.solve(mand, rack, w, mp, with_arrangement=False, backend="rust") for w in ws]
        want = [None if r is None else r.used for r in want]
        assert solver.best_plays(mand, rack, ws, mp, backend="rust") == want
        if i % 4 == 0:  # the fallback when the list of states grows too big
            fallback, after = solver._core.best_plays(mand, rack, ws, mp, max_nodes=1, mobility=True)
            assert [None if r is None else list(r[1]) for r in fallback] == want
            assert after == []  # no list of states, so no mobility after the plays either
        # best_plays kept the largest play for this problem: the draws reuse it as their
        # lower bound and must give the same answers as when they find it themselves
        types = [t for t in range(NUM_TYPES) if mand[t] + rack[t] < 2]
        assert solver._last["key"] == (tuple(mand), tuple(rack), mp)
        assert solver._last["base"] == (float("-inf") if want[0] is None else sum(want[0]))
        assert solver.mobility_draws(mand, rack, types, mp, backend="rust") == \
            [0 if r is None else int(round(r)) for r in solver._core.mobility_draws(mand, rack, types, mp)]
        # the mobility after each of these plays, as an after-state's features need it
        table = mand if mp == 0 else [0] * NUM_TYPES
        plays = [u for u in want if u is not None and sum(u)] + [[0] * NUM_TYPES]
        expect = []
        for S in plays:
            r = solver.solve([a + b for a, b in zip(table, S)], [a - b for a, b in zip(rack, S)], None,
                             with_arrangement=False, backend="rust")
            expect.append(0 if r is None else r.num_used)
        # melded: best_plays also kept the mobility after each of its plays (same list of
        # states); unmelded, the meld rule differs, so nothing is kept and all is solved
        kept = solver._last["after"]
        if mp == 0:
            assert all(tuple(S) in kept for S in plays[:-1])
            assert all(kept[tuple(S)] == m for S, m in zip(plays, expect) if tuple(S) in kept)
        else:
            assert solver._last["key"] != (tuple(table), tuple(rack), 0)
        assert solver.forced_mobilities(table, rack, plays, backend="rust") == expect
        assert [0 if r is None else r for r in solver._core.forced_mobility(table, rack, plays)] == expect
        if i % 4 == 0:
            fallback = solver._core.forced_mobility(table, rack, plays, max_nodes=1)
            assert [0 if r is None else r for r in fallback] == expect
        if i % 4 == 1 and sum(rack) <= 9:  # the Python reference is slow on big racks
            assert solver.forced_mobilities(table, rack, plays[:3], backend="python") == expect[:3]
            assert solver.best_plays(mand, rack, ws[:3], mp, backend="python") == want[:3]


def _no_solve(*args, **kwargs):
    raise AssertionError("solved instead of recalled")


def test_after_states_recalled_from_the_batched_answers(monkeypatch):
    """The trainer encodes the state right after a value agent's move. Its mobility is
    answered from what the agent's batched calls found (solver.max_placed), with no solve,
    and equals a solve: after each draw, after each candidate play, and after a pass."""
    rng = random.Random(9)
    checked = 0
    for i, (mand, rack, mp) in enumerate(_draw_positions(6, seed=9)):
        if i % 3:
            continue
        # as ValueAgent.analyse: candidates, then the draws, then the mobility after each play
        best = solver.best_plays(mand, rack, _weight_sets(rng, rack, 4), mp, backend="rust")
        plays = [u for u in best if u is not None and sum(u)]
        types = [t for t in range(NUM_TYPES) if mand[t] + rack[t] < 2]
        draws = solver.mobility_draws(mand, rack, types, mp, backend="rust")
        table = mand if mp == 0 else [0] * NUM_TYPES
        after = solver.forced_mobilities(table, rack, plays, backend="rust")
        want = {(tuple(mand), tuple(rack), mp): 0 if best[0] is None else sum(best[0])}
        for t, k in zip(types, draws):
            want[(tuple(mand), tuple(c + (u == t) for u, c in enumerate(rack)), mp)] = k
        for S, k in zip(plays, after):
            want[(tuple(a + b for a, b in zip(table, S)), tuple(a - b for a, b in zip(rack, S)), 0)] = k
        with monkeypatch.context() as m:
            m.setattr(solver, "solve", _no_solve)
            for (mm, oo, p), k in want.items():
                assert solver.max_placed(list(mm), list(oo), p, backend="rust") == k
        for (mm, oo, p), k in want.items():
            r = solver.solve(list(mm), list(oo), None, p, with_arrangement=False, backend="rust")
            assert (0 if r is None else r.num_used) == k
            checked += 1
    assert checked > 300
    # a problem none of them answered is solved
    mand, rack, mp = _draw_positions(1, seed=10)[0]
    r = solver.solve(mand, rack, None, mp, with_arrangement=False, backend="rust")
    assert solver.max_placed(mand, rack, mp, backend="rust") == (0 if r is None else r.num_used)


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
