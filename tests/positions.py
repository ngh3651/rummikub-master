"""Mid-game positions for the coach's planner tests (table sets, rack, a legal play)."""

import random

from rummikub import solver
from rummikub.agents import GreedyAgent
from rummikub.coach.rearrange import enumerate_patterns
from rummikub.game import GameState, Rules
from rummikub.tiles import JOKER, NUM_TYPES


def positions(n, seed=0, players=2):
    """``n`` positions from greedy self-play where the player to move can play tiles.

    The table sets are the solver's own arrangement; ``human_layout`` gives others.
    """
    rng = random.Random(seed)
    out = []
    s = 0
    while len(out) < n:
        g = GameState.new(Rules(num_players=players), seed=1000 + s)
        s += 1
        ag = GreedyAgent("tiles")
        for _ in range(rng.randint(6, 40)):
            if g.done:
                break
            g.step(ag.act(g.observation()))
        if g.done:
            continue
        obs = g.observation()
        if not obs.melded[obs.player] or sum(obs.table) == 0:
            continue
        res = solver.solve(obs.table, obs.hand, None)
        if res is None or res.num_used == 0:
            continue
        sets = [[t for t, _ in st] for st in solver.arrange(obs.table)]
        out.append((sets, obs.hand, res.used))
    return out


def human_layout(sets, rng):
    """The same tiles split into sets at random, as people leave them on the table."""
    rem = [0] * NUM_TYPES
    for st in sets:
        for t in st:
            rem[t] += 1
    out = []
    while sum(rem):
        normal = [t for t in range(NUM_TYPES) if rem[t] and t != JOKER]
        t = rng.choice(normal) if normal else JOKER
        pats = [p for p in enumerate_patterns(rem) if p.count(t) and all(rem[x] >= k for x, k in p.counts)]
        rng.shuffle(pats)
        for p in pats:
            nxt = list(rem)
            for x, k in p.counts:
                nxt[x] -= k
            if solver.can_arrange(nxt):
                rem = nxt
                seq = [a for a, _ in p.placed]
                if not p.is_run:
                    rng.shuffle(seq)
                out.append(seq)
                break
        else:  # pragma: no cover - can_arrange guarantees a way on
            raise AssertionError("no set fits")
    rng.shuffle(out)
    return out
