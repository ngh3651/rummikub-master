"""Rules-exact parts of the value agents (PLAN_V2 stage 1): go-outs, opponents' immediate
wins, and the same move for the same position."""

import functools
import random

import numpy as np
import pytest

from rummikub import solver
from rummikub.agents import make_agent
from rummikub.agents.lookahead import (Option, _World, apply_threat, deal_worlds, opponent_out_risk,
                                       position_seed)
from rummikub.agents.value import ValueAgent
from rummikub.features import DIM_V2
from rummikub.game import Action, GameState, Observation, Rules
from rummikub.lite import LiteValueAgent
from rummikub.mlp import MLP
from rummikub.tiles import NUM_TYPES, counts_from_tiles, parse_tiles


def C(s):
    return counts_from_tiles(parse_tiles(s))


def _obs(hand, table, opp_size=10, pool=40, melded=None, n=2):
    sizes = [sum(hand)] + [opp_size] * (n - 1)
    melded = [True] * n if melded is None else list(melded)
    return Observation(player=0, rules=Rules(num_players=n), hand=hand, table=table, melded=melded,
                       hand_sizes=sizes, pool_size=pool, turn=20, history=[])


def _saturated_net(bias=50.0):
    """A network that rates every position a certain win (sigmoid saturates to exactly 1.0)."""
    net = MLP(DIM_V2, (8, 4), seed=0)
    net.params[-1][...] = bias
    return net


def test_go_out_is_a_win_and_always_taken():
    obs = _obs(C("R10 R11 R12 K5"), C("K6 K7 K8"))
    for net in (_saturated_net(), MLP(DIM_V2, (16, 8), seed=3)):
        agent = ValueAgent(net, n_random=6, epsilon=1.0, seed=0)  # exploring on every move
        opts = agent.analyse(obs)
        assert opts[0].wins and opts[0].value == 1.0 and opts[0].score == 1.0
        assert opts[0].play == list(obs.hand)
        for _ in range(5):
            assert agent.act(obs) == Action.put(obs.hand)


def test_go_out_rule_can_be_switched_off():
    obs = _obs(C("R10 R11 R12 K5"), C("K6 K7 K8"))
    opts = ValueAgent(MLP(DIM_V2, (16, 8), seed=3), n_random=6, seed=0, take_wins=False).analyse(obs)
    assert not any(o.wins for o in opts)
    assert all(o.value < 1.0 for o in opts)


def test_position_seed_is_stable_and_position_specific():
    a = _obs(C("R1 R2 B7"), C("K6 K7 K8"))
    b = _obs(C("R1 R2 B7"), C("K6 K7 K8"))
    c = _obs(C("R1 R2 B8"), C("K6 K7 K8"))
    assert position_seed(a) == position_seed(b) != position_seed(c)
    assert 0 <= position_seed(a) < 2 ** 64


def test_deterministic_agents_agree_on_every_position():
    net = MLP(DIM_V2, (16, 8), seed=5)
    g = GameState.new(Rules(num_players=2), seed=7)
    bot = make_agent("greedy-tiles")
    a = ValueAgent(net, n_random=6, seed=1, deterministic=True, threat_worlds=4)
    b = ValueAgent(net, n_random=6, seed=999, deterministic=True, threat_worlds=4)
    max_turns = 10_000 if solver.DEFAULT_BACKEND == "rust" else 12
    while not g.done and g.turn < max_turns:
        obs = g.observation()
        oa, ob = a.analyse(obs), b.analyse(obs)
        assert [o.play for o in oa] == [o.play for o in ob]
        assert [o.score for o in oa] == [o.score for o in ob]
        assert a.act(obs) == b.act(obs)
        g.step(bot.act(obs))


def test_opponent_out_risk_on_given_racks():
    melded = [_World(hands=[C("K12 K13")], melded=[True], out_without_table=[False])]
    assert opponent_out_risk(C("K9 K10 K11"), melded) == 1.0   # K9..K13
    assert opponent_out_risk(C("K9 K10"), melded) == 0.0       # K9 K10 _ K12 K13 is not a set
    two = melded + [_World(hands=[C("R1 B5")], melded=[True], out_without_table=[False])]
    assert opponent_out_risk(C("K9 K10 K11"), two) == 0.5
    unmelded = [_World(hands=[C("R10 R11 R12")], melded=[False], out_without_table=[True])]
    assert opponent_out_risk(C("K9 K10"), unmelded) == 1.0     # its whole rack is a 33-point meld


def test_deal_worlds_respects_rack_sizes_and_unseen_tiles():
    obs = _obs(C("R1 R2 B7"), C("K6 K7 K8"), opp_size=9, n=4)
    worlds = deal_worlds(obs, random.Random(0), 5)
    unseen = obs.unseen
    for w in worlds:
        assert [sum(h) for h in w.hands] == [9, 9, 9]
        assert all(c <= u for h in w.hands for c, u in zip(h, unseen))
        tot = [sum(h[t] for h in w.hands) for t in range(NUM_TYPES)]
        assert all(c <= u for c, u in zip(tot, unseen))


def test_deal_is_exact_with_empty_pool_in_two_player_games():
    hand, table = C("R1 R2 B7"), C("K6 K7 K8")
    deck_rest = sum(Observation(0, Rules(num_players=2), hand, table, [True, True], [3, 0], 0, 0, []).unseen)
    obs = _obs(hand, table, opp_size=deck_rest, pool=0)
    worlds = deal_worlds(obs, random.Random(0), 24)
    assert len(worlds) == 1 and worlds[0].hands[0] == obs.unseen


def test_apply_threat_reranks_the_checked_options():
    obs = _obs(C("K11 R1 B5"), C("K8 K9 K10 R2 R3 R4"))
    opts = [Option(0.9, C("K11")), Option(0.8, C("R1")), Option(0.7, None), Option(0.6, C("K11 R1"))]
    world = _World(hands=[C("K12 K13")], melded=[True], out_without_table=[False])
    import rummikub.agents.lookahead as la

    orig = la.deal_worlds
    la.deal_worlds = lambda o, r, w: [world]
    try:
        apply_threat(obs, opts, random.Random(0), worlds=1, top=2)
    finally:
        la.deal_worlds = orig
    # K11 lets K12 K13 go out (risk 1 -> score 0); R1 is safe; drawing was checked too
    assert [o.play for o in opts[:3]] == [C("R1"), None, C("K11")]
    assert opts[0].risk == 0.0 and opts[2].risk == 1.0 and opts[2].score == 0.0
    assert opts[3].risk is None and opts[3].score == 0.6  # below the checked options, unchanged


@pytest.mark.parametrize("n", [2, 4])
def test_lite_agent_matches_numpy_agent_with_threat_and_determinism(n):
    net = MLP(DIM_V2, (32, 16), seed=6)

    def predict(X):
        return net.predict(np.asarray(X, dtype=np.float32))

    max_turns = 10_000 if solver.DEFAULT_BACKEND == "rust" else 10
    g = GameState.new(Rules(num_players=n), seed=300 + n)
    a = ValueAgent(net, n_random=6, seed=0, threat_worlds=6, deterministic=True)
    b = LiteValueAgent(predict, version=2, n_random=6, seed=0, threat_worlds=6, deterministic=True)
    while not g.done and g.turn < max_turns:
        obs = g.observation()
        oa, ob = a.analyse(obs), b.analyse(obs)
        assert [o.play for o in oa] == [o.play for o in ob] or abs(oa[0].score - oa[1].score) < 1e-6
        assert np.allclose([o.score for o in oa], [o.score for o in ob], atol=1e-6)
        assert [o.risk for o in oa] == [o.risk for o in ob]
        g.step(a.act(obs))


@functools.lru_cache(maxsize=None)
def _empty_pool_positions(limit=4):
    """Real 2-player positions with an empty pool (casual bots that never rearrange the
    table often get stuck until the pool runs out)."""
    found = []
    for seed in range(60):
        g = GameState.new(Rules(num_players=2), seed=seed)
        bots = [make_agent("casual"), make_agent("casual")]
        while not g.done:
            if g.pool == [] and sum(g.hands[g.current]) > 0:
                found.append(g.observation())
                if len(found) >= limit:
                    return tuple(found)
                break  # one position per game: more variety
            g.step(bots[g.current].act(g.observation()))
    return tuple(found)


@pytest.mark.skipif(solver.DEFAULT_BACKEND != "rust", reason="slow on the pure-Python solver")
def test_endgame_search_scores_are_exact_where_the_game_ends():
    from rummikub.agents import endgame

    net = MLP(DIM_V2, (16, 8), seed=2)
    agent = ValueAgent(net, n_random=6, seed=0, deterministic=True, endgame=True)
    positions = _empty_pool_positions(4)
    assert positions, "no empty-pool position found"
    for obs in positions:
        assert endgame.applies(obs)
        opts = agent.analyse(obs)
        assert all(0.0 <= o.score <= 1.0 for o in opts)
        assert [o.score for o in opts] == sorted((o.score for o in opts), reverse=True)
        for o in opts:
            if o.wins:
                assert o.score == 1.0
            if o.risk == 1.0:
                assert o.score == 0.0
        if opts[0].wins:
            continue  # the win is taken; the other options are not searched
        # the opponent's rack is known: a play after which it can go out is scored as a loss
        theirs = obs.unseen
        for o in opts:
            if o.play is not None and not o.wins:
                table = [a + b for a, b in zip(obs.table, o.play)]
                if obs.melded[1 - obs.player] and solver.can_arrange([a + b for a, b in zip(table, theirs)]):
                    assert o.score == 0.0 and o.risk == 1.0


def test_endgame_pass_after_a_pass_ends_the_game_by_rack_value():
    from rummikub.agents import endgame
    from rummikub.game import Event

    # copies=1, no jokers: 52 tiles. The opponent passed; the pool is empty.
    rules = Rules(num_players=2, copies=1, jokers=0)
    hand, table = C("R1 B2"), C("R5 R6 R7 B9 B10 B11")
    unseen = Observation(0, rules, hand, table, [True, True], [2, 0], 0, 30, []).unseen
    obs = Observation(0, rules, hand, table, [True, True], [2, sum(unseen)], 0, 30, [Event(1, "pass")])
    opts = [Option(0.3, None)]
    endgame.rescore(obs, opts, lambda view, S: 0.5, random.Random(0))
    assert opts[0].score == 1.0  # 3 points on my rack against the whole rest of the deck


@pytest.mark.skipif(solver.DEFAULT_BACKEND != "rust", reason="slow on the pure-Python solver")
def test_lite_endgame_matches_numpy_endgame():
    net = MLP(DIM_V2, (16, 8), seed=4)

    def predict(X):
        return net.predict(np.asarray(X, dtype=np.float32))

    a = ValueAgent(net, n_random=6, seed=0, deterministic=True, endgame=True)
    b = LiteValueAgent(predict, version=2, n_random=6, seed=0, deterministic=True, endgame=True)
    for obs in _empty_pool_positions(4)[:2]:
        oa, ob = a.analyse(obs), b.analyse(obs)
        assert [o.play for o in oa] == [o.play for o in ob]
        assert np.allclose([o.score for o in oa], [o.score for o in ob], atol=1e-6)


def test_pruned_threat_check_picks_the_same_move():
    net = MLP(DIM_V2, (32, 16), seed=8)
    g = GameState.new(Rules(num_players=2), seed=21)
    bot = make_agent("hoarder")
    a = ValueAgent(net, n_random=8, seed=0, threat_worlds=8, deterministic=True)
    max_turns = 10_000 if solver.DEFAULT_BACKEND == "rust" else 10
    while not g.done and g.turn < max_turns:
        obs = g.observation()
        full, pruned = a.analyse(obs), a.analyse(obs, prune=True)
        assert full[0].play == pruned[0].play and full[0].score == pruned[0].score
        g.step(bot.act(obs))


def _positions(n, games, seed):
    """Observations from greedy games (unmelded and melded opponents, big tables)."""
    from rummikub.agents import GreedyAgent

    out = []
    for g in range(games):
        state = GameState.new(Rules(num_players=n), seed=seed + g)
        agents = [GreedyAgent() for _ in range(n)]
        while not state.done and state.turn < 120:
            obs = state.observation()
            out.append(obs)
            state.step(agents[state.current].act(obs))
    return out


class _PlainPython(random.Random):
    """Not exactly random.Random, so deal_worlds takes its pure-Python path."""


@pytest.mark.skipif(not hasattr(solver._core, "deal_worlds"), reason="needs the Rust deal")
@pytest.mark.parametrize("n", [2, 3, 4])
def test_rust_deal_matches_the_python_deal_and_leaves_the_same_generator(n):
    for i, obs in enumerate(_positions(n, 2, 300 + n)[::3]):
        a, b = random.Random(i), _PlainPython(i)
        a.random(), b.random()            # start somewhere inside the state block
        wa, wb = deal_worlds(obs, a, 24), deal_worlds(obs, b, 24)
        assert [(w.hands, w.melded, w.out_without_table) for w in wa] == \
               [(w.hands, w.melded, w.out_without_table) for w in wb]
        assert a.getstate() == b.getstate()
        assert a.random() == b.random()


@pytest.mark.skipif(not hasattr(solver._core, "can_arrange"), reason="needs the Rust check")
def test_rust_can_arrange_matches_the_solver_on_tables_with_racks():
    rng = random.Random(5)
    checked = 0
    for obs in _positions(4, 3, 400)[::2]:
        for w in deal_worlds(obs, rng, 6):
            for h in w.hands:
                tiles = [a + b for a, b in zip(obs.table, h)]
                want = solver.solve(tiles, [0] * NUM_TYPES, with_arrangement=False, backend="rust") is not None
                assert solver.can_arrange(tiles) is want
                checked += 1
    assert checked > 300
