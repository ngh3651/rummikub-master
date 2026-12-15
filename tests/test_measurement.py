"""Stage 0 measurement tools (PLAN_V2): duplicate deals and the patient reference bots."""

import json

import numpy as np

from rummikub.agents import make_agent
from rummikub.arena import run_duplicate_parallel
from rummikub.game import Action, GameState, Observation, Rules
from rummikub.ladder import rate, run_ladder, schedule_2p
from rummikub.tiles import counts_from_tiles, parse_tiles


def C(s):
    return counts_from_tiles(parse_tiles(s))


def test_schedule_2p_plays_every_deal_twice_with_racks_swapped():
    jobs = schedule_2p(3, 4, seed=10)
    assert len(jobs) == 3 * 4
    by_group = {}
    for seats, seed, first, group in jobs:
        by_group.setdefault(group, []).append((seats, seed, first))
    for games in by_group.values():
        (s1, d1, f1), (s2, d2, f2) = games
        assert s1 == s2[::-1] and d1 == d2 and f1 == f2
    # every pair sees the same deals
    deals = {tuple(sorted({d for s, d, _, _ in jobs if set(s) == pair})) for pair in ({0, 1}, {0, 2}, {1, 2})}
    assert len(deals) == 1


def test_duplicate_match_resumes_from_its_file(tmp_path):
    out = tmp_path / "games.jsonl"
    r = run_duplicate_parallel(["greedy-tiles", "hoarder99"], 3, seed=5, workers=2, out=str(out))
    assert r.deals == 3 and len(out.read_text().splitlines()) == 6
    assert all(x in (0.0, 0.25, 0.5, 0.75, 1.0) for x in r.deal_scores)
    lo, hi = r.interval()
    assert 0.0 <= lo <= r.win_rate <= hi <= 1.0
    again = run_duplicate_parallel(["greedy-tiles", "hoarder99"], 3, seed=5, workers=2, out=str(out))
    assert again.deal_scores == r.deal_scores and len(out.read_text().splitlines()) == 6
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert {tuple(x["seats"]) for x in rows} == {(0, 1), (1, 0)}
    assert all(x["split_draws"] for x in rows)
    # games of the other format in the same file are not reused
    shared = run_duplicate_parallel(["greedy-tiles", "hoarder99"], 3, seed=5, workers=2, out=str(out),
                                    split_draws=False)
    assert shared.deals == 3 and len(out.read_text().splitlines()) == 12


def _draws(seed, seat1_plays, split):
    """Tiles seat 0 draws in its first 10 turns while seat 1 plays (greedy) or only draws."""
    g = GameState.new(Rules(num_players=2), seed=seed, split_draws=split)
    greedy = make_agent("greedy-tiles")
    got = []
    for _ in range(20):
        if g.current == 0:
            before = list(g.hands[0])
            g.step(Action.draw())
            got.append([i for i, (a, b) in enumerate(zip(before, g.hands[0])) if a != b][0])
        else:
            g.step(greedy.act(g.observation()) if seat1_plays else Action.draw())
        assert g.tile_count() == 106
    return got


def test_split_draws_give_each_seat_its_own_draws():
    # one shared pile: once seat 1 plays instead of drawing, seat 0 gets different tiles
    changed = sum(_draws(s, True, False) != _draws(s, False, False) for s in range(6))
    assert changed >= 4
    # each seat drawing from its own end: seat 0's tiles never depend on what seat 1 did
    assert all(_draws(s, True, True) == _draws(s, False, True) for s in range(6))
    # the deal itself is the same deal
    a, b = GameState.new(Rules(num_players=2), seed=9), GameState.new(Rules(num_players=2), seed=9, split_draws=True)
    assert a.hands == b.hands and sorted(a.pool) == sorted(b.pool)


def test_ladder_bootstrap_resamples_whole_deals():
    res = run_ladder(["greedy-tiles", "hoarder99", "casual"], 2, 4, seed=3, workers=2)
    assert res.groups is not None and len(np.unique(res.groups)) == res.games // 2
    res = rate(res, bootstrap=20)
    assert np.all(res.lo <= res.elo + 1e-9) and np.all(res.elo <= res.hi + 1e-9)


def test_patient_bot_waits_for_the_whole_rack():
    bot = make_agent("hoarder99")
    obs = Observation(player=0, rules=Rules(num_players=2), hand=C("R10 R11 R12 K5"), table=C("B1 B2 B3"),
                      melded=[True, True], hand_sizes=[4, 9], pool_size=30, turn=20, history=[])
    assert bot.act(obs) == Action.draw()              # could play 3 tiles, but not all 4
    obs.hand = C("R10 R11 R12 B4")
    assert bot.act(obs) == Action.put(C("R10 R11 R12 B4"))  # the whole rack goes out


def test_layout_tracker_counts_drags():
    from rummikub.execution import LayoutTracker, drags_within, seconds

    t = LayoutTracker()
    assert t.play(C("R10 R11 R12")) == 3                      # three tiles from the rack
    assert t.play(C("R10 R11 R12 R13")) == 1                  # one more at the end of the run
    # B10 K10 from the rack + R10 taken off the run to make a group: 3 drags
    assert t.play(C("R10 R11 R12 R13 B10 K10")) == 3
    assert seconds(6) == 27.0 and drags_within(30) == 6 and drags_within(60) == 14


def _before_a_draw(seed, n_moves):
    """A 2-player game (split draws) after ``n_moves`` greedy moves, player to move drawing."""
    g = GameState.new(Rules(num_players=2), seed=seed, split_draws=True)
    greedy = make_agent("greedy-tiles")
    for _ in range(n_moves):
        g.step(greedy.act(g.observation()))
    return g


def test_draw_luck_averages_zero_over_the_pool():
    """The luck of a draw is W(tile drawn) minus W's mean over the pool, so over every tile
    the pool could give (each equally likely) it averages exactly 0: the adjusted result
    keeps the result's expectation whatever the network says."""
    from rummikub.luck import LuckMeter

    meter = LuckMeter()
    for seed, n in ((3, 4), (8, 11)):
        g = _before_a_draw(seed, n)
        assert g.pool and not g.done
        end = 0 if g.current % 2 else -1          # where this seat's draw comes from
        lucks = []
        for k in range(len(g.pool)):              # every tile in the pool, as the one drawn
            h = GameState.new(Rules(num_players=2), seed=seed, split_draws=True)
            h.hands, h.table, h.melded, h.current = g.hands, g.table, g.melded, g.current
            h.pool = list(g.pool)
            h.pool[k], h.pool[end] = h.pool[end], h.pool[k]
            for a in (0, 1):
                lucks.append((a, meter.draw_luck(h, a)))
        for a in (0, 1):
            xs = [x for b, x in lucks if b == a]
            assert abs(sum(xs) / len(xs)) < 1e-6
            assert max(xs) - min(xs) > 1e-3     # the tile drawn does matter
        # one seat's luck is the other's loss
        assert all(abs(x + y) < 1e-6 for (_, x), (_, y) in zip(lucks[0::2], lucks[1::2]))


class _FixedLuck:
    """Plumbing only: every draw of seat a counts as +0.01 of luck, the other seat's -0.01."""

    def draw_luck(self, g, a):
        return 0.01 if g.current == a else -0.01


def test_duplicate_match_with_luck(tmp_path, monkeypatch):
    import rummikub.arena as arena

    monkeypatch.setattr(arena, "_METER", _FixedLuck())  # the forked workers inherit it
    out = tmp_path / "games.jsonl"
    r = run_duplicate_parallel(["greedy-tiles", "hoarder99"], 2, seed=7, workers=2, out=str(out), luck=True)
    assert r.adjusted is not None and len(r.adjusted) == 2
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 4 and all("luck" in x and x["luck"] != 0 for x in rows)
    # adjusted = result minus luck, game by game
    by = {(x["seed"], x["seats"][0]): x for x in rows}
    for d, adj in enumerate(r.adjusted):
        a, b = by[(7 + d, 0)], by[(7 + d, 1)]
        assert abs(adj - (a["rewards"][0] - a["luck"] + b["rewards"][0] - b["luck"]) / 2) < 1e-9
    assert "luck-adjusted" in r.summary()
    # resumes without playing again
    again = run_duplicate_parallel(["greedy-tiles", "hoarder99"], 2, seed=7, workers=2, out=str(out), luck=True)
    assert again.adjusted == r.adjusted and len(out.read_text().splitlines()) == 4
