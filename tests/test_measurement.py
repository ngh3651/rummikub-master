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
