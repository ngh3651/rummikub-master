"""Physical move plans: replaying the moves must turn the old table into the target."""

import random
from collections import Counter

from rummikub import solver
from rummikub.agents import GreedyAgent
from rummikub.game import GameState, Rules
from rummikub.moves import RACK, describe, plan_moves, set_ko
from rummikub.play import keep_layout, place_set
from rummikub.tiles import add_counts, parse_tiles


def T(s):
    return parse_tiles(s)


def replay(old_sets, plan, n_targets):
    sets = [Counter(s) for s in old_sets]
    new = {}
    rack_used = Counter()
    for m in plan.moves:
        c = Counter(m.tiles)
        if m.to_rack:
            assert not (c - sets[m.src])
            sets[m.src] -= c
            rack_used.subtract(c)
            continue
        if m.src == RACK:
            rack_used.update(c)
        else:
            assert not (c - sets[m.src]), "moved a tile that is not there"
            sets[m.src] -= c
        if m.dst_new is not None:
            new.setdefault(m.dst_new, Counter())
            new[m.dst_new] += c
        else:
            sets[m.dst_old] += c
    return sets, new, rack_used


def check(old_sets, target_sets):
    plan = plan_moves(old_sets, target_sets)
    sets, new, rack_used = replay(old_sets, plan, len(target_sets))
    got = sorted(tuple(sorted(c.elements())) for c in sets + list(new.values()) if c)
    want = sorted(tuple(sorted(s)) for s in target_sets)
    assert got == want
    tgt_total = sum((Counter(s) for s in target_sets), Counter())
    old_total = sum((Counter(s) for s in old_sets), Counter())
    rack_used.subtract(tgt_total)
    rack_used.update(old_total)
    assert all(v == 0 for v in rack_used.values())
    assert len(describe(plan, old_sets)) == len(plan.moves)
    return plan


def test_simple_extend_and_split():
    old = [T("R3 R4 R5 R6"), T("K7 B7 Y7")]
    # play R7 from the rack onto the group, keep the run
    p = check(old, [T("R3 R4 R5 R6"), T("K7 B7 Y7 R7")])
    assert len(p.moves) == 1 and p.moves[0].src == RACK and p.moves[0].dst_old == 1
    # split the run: R6 joins a new 6-group with K6 B6 from the rack
    p = check(old, [T("R3 R4 R5"), T("K7 B7 Y7"), T("R6 K6 B6")])
    assert [(m.src, m.dst_new) for m in p.moves] == [(0, 0), (RACK, 0)]
    text = describe(p, old)
    assert "빨강 3~6" in text[0] and "빨강 6" in text[0] and "새 묶음 ①" in text[0]
    assert text[1].startswith("내 패에서")


def test_follow_along_replans_after_any_move():
    """The beta re-plans after each move the person makes, also when they deviate."""
    old = [T("R3 R4 R5 R6"), T("K7 B7 Y7")]
    target = [T("R3 R4 R5"), T("K7 B7 Y7"), T("R6 K6 B6")]
    # person did part of a step: R6 already in a new set with K6
    p = check([T("R3 R4 R5"), T("K7 B7 Y7"), T("R6 K6")], target)
    assert [m.tiles for m in p.moves] == [T("B6")]
    # person put a wrong rack tile (Y1) into the 7-group: it goes back first
    p = check([T("R3 R4 R5 R6"), T("K7 B7 Y7 Y1")], target)
    assert p.moves[0].to_rack and p.moves[0].tiles == T("Y1")
    assert "내 패로 돌려놓기" in describe(p, [T("R3 R4 R5 R6"), T("K7 B7 Y7 Y1")])[0]
    # person moved a table tile somewhere odd: R6 alone, then the plan brings it home
    p = check([T("R3 R4 R5"), T("K7 B7 Y7"), T("R6")], target)
    assert sum(len(m.tiles) for m in p.moves) == 2
    # already there: nothing left to do
    assert check(target, target).moves == []


def test_particles():
    from rummikub.moves import _eul

    assert _eul("빨강 6") == "을" and _eul("파랑 2") == "를" and _eul("조커") == "를"
    assert _eul("노랑 12") == "를" and _eul("검정 13") == "을"


def test_set_names():
    assert set_ko(T("R3 R4 J")) == "빨강 3~4 + 조커"
    assert set_ko(T("K7 B7 Y7")) == "7 그룹(검정·파랑·노랑)"


def test_random_game_plans_replay_exactly():
    rng = random.Random(0)
    bot = GreedyAgent("tiles")
    checked = 0
    for seed in range(8):
        g = GameState.new(Rules(num_players=2), seed=seed)
        layout = []
        while not g.done:
            act = bot.act(g.observation())
            if not act.is_draw:
                S = list(act.play)
                if g.melded[g.current]:
                    target = keep_layout(layout, add_counts(g.table, S))
                else:
                    target = layout + solver.arrange(S)
                check([[t for t, _ in s] for s in layout], [[t for t, _ in s] for s in target])
                checked += 1
                layout = target
            g.step(act)
        # a fresh arrangement of the whole table (worst case: many moves) also replays
        if layout:
            from rummikub.tiles import counts_from_tiles
            fresh = solver.arrange(counts_from_tiles(t for s in layout for t, _ in s))
            rng.shuffle(fresh)
            check([[t for t, _ in s] for s in layout], [[t for t, _ in s] for s in fresh])
    assert checked > 30
    assert place_set(T("R1 R2 R3"))
