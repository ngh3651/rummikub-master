"""How many drags each agent's plays need, and how often they would not fit a turn limit.

    python scripts/exec_profile.py "value:models/m5.npz?t=24&det=1" hoarder99 --games 200

Counts, per agent, the drags of every play (rack tiles put down + table tiles moved to
another set, with the beta's layout rules) and the share of plays that need more than
30 s or 60 s at 3 s + 4 s per drag (docs/COACH.md). 2-4 agents, seats rotated.
"""

import argparse
import multiprocessing as mp
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rummikub.agents import make_agent  # noqa: E402
from rummikub.execution import LayoutTracker, drags_within  # noqa: E402
from rummikub.game import GameState, Rules  # noqa: E402


def _game(args):
    specs, seed, first = args
    n = len(specs)
    agents = [make_agent(sp, seed=seed * 31 + i) for i, sp in enumerate(specs)]
    g = GameState.new(Rules(num_players=n), seed=seed, first_player=first)
    tracker = LayoutTracker()
    drags = [[] for _ in range(n)]
    while not g.done:
        p = g.current
        act = agents[p].act(g.observation(p))
        g.step(act)
        if not act.is_draw:
            drags[p].append(tracker.play(g.table))
    return drags, g.rewards()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("agents", nargs="+")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--seed", type=int, default=880_000)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    n = len(a.agents)
    jobs = [(a.agents, a.seed + g, g % n) for g in range(a.games)]
    per = [[] for _ in range(n)]
    over30 = [0] * n
    over60 = [0] * n
    wins = [0.0] * n
    l30, l60 = drags_within(30), drags_within(60)
    with mp.get_context("fork").Pool(a.workers) as pool:
        for drags, rewards in pool.imap_unordered(_game, jobs, chunksize=2):
            for i in range(n):
                per[i] += drags[i]
                over30[i] += any(d > l30 for d in drags[i])
                over60[i] += any(d > l60 for d in drags[i])
                wins[i] += rewards[i]
    print(f"{a.games} games; 30 s = {l30} drags, 60 s = {l60} drags")
    for i, spec in enumerate(a.agents):
        d = sorted(per[i])
        if not d:
            print(f"  {spec}: no plays")
            continue
        q = lambda f: d[min(len(d) - 1, int(f * len(d)))]  # noqa: E731
        print(f"  {spec}: win {wins[i] / a.games:.1%}; {len(d)} plays, drags mean {sum(d) / len(d):.1f}, "
              f"median {q(0.5)}, p90 {q(0.9)}, max {d[-1]}; plays over 30 s {sum(x > l30 for x in d) / len(d):.1%}, "
              f"over 60 s {sum(x > l60 for x in d) / len(d):.1%}; games with a play over 30 s "
              f"{over30[i] / a.games:.0%}, over 60 s {over60[i] / a.games:.0%}")


if __name__ == "__main__":
    main()
