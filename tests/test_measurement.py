"""Stage 0 measurement tools (PLAN_V2): duplicate deals and the patient reference bots."""

import json

import numpy as np

from rummikub.agents import make_agent
from rummikub.arena import run_duplicate_parallel
from rummikub.game import Action, Observation, Rules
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
