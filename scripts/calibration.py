"""Is the value network's win estimate honest? (reliability check)

Plays a learned agent against an opponent and, at every one of its decisions, records
the estimate of the move it chose together with the opponents' smallest rack size. At
the end it compares the average estimate with the real win rate, overall, by estimate
bucket and by "fewest tiles any opponent holds". A well-calibrated network shows the
same numbers in both columns.

    python scripts/calibration.py models/m4.npz --opponent greedy-tiles --games 300
"""

import argparse
import multiprocessing as mp
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from rummikub.agents import make_agent  # noqa: E402
from rummikub.agents.value import ValueAgent  # noqa: E402
from rummikub.game import Action, GameState, Rules  # noqa: E402
from rummikub.mlp import MLP  # noqa: E402

BINS_OPP = [(1, 1), (2, 2), (3, 4), (5, 7), (8, 12), (13, 99)]
BINS_P = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 1.01)]


def _one(args):
    model, opp, n, seed = args
    me = seed % n
    agent = ValueAgent(MLP.load(model), seed=seed)
    others = [make_agent(opp, seed=seed * 7 + i) for i in range(n)]
    g = GameState.new(Rules(num_players=n), seed=seed, first_player=(seed // n) % n)
    rows = []
    while not g.done:
        p = g.current
        obs = g.observation(p)
        if p == me:
            v, S = agent.evaluate(obs)[0]
            opp_min = min(obs.hand_sizes[q] for q in range(n) if q != me)
            rows.append((v, opp_min, obs.hand_sizes[me]))
            g.step(Action.draw() if S is None else Action.put(S))
        else:
            g.step(others[p].act(obs))
    won = g.rewards()[me]
    return [(v, o, h, won) for v, o, h in rows], won


def table(rows, key, bins, label, integer=True):
    out = [f"| {label} | 결정 수 | AI 추정 승률 평균 | 실제 승률 |", "|---|---:|---:|---:|"]
    for lo, hi in bins:
        sel = [r for r in rows if (lo <= key(r) <= hi if integer else lo <= key(r) < hi)]
        if not sel:
            continue
        a = np.array(sel)
        name = (f"{lo}" if lo == hi else f"{lo}–{hi}") if integer else f"{lo:.0%}–{min(hi, 1):.0%}"
        out.append(f"| {name} | {len(a)} | {a[:, 0].mean():.1%} | {a[:, 3].mean():.1%} |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--opponent", default="greedy-tiles")
    ap.add_argument("--players", type=int, default=2)
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--seed", type=int, default=880_000)
    a = ap.parse_args()
    with mp.get_context("fork").Pool() as pool:
        games = pool.map(_one, [(a.model, a.opponent, a.players, a.seed + i) for i in range(a.games)])
    rows = [r for g, _ in games for r in g]
    wins = np.mean([w for _, w in games])
    print(f"{a.model} vs {a.opponent} ({a.players}p): {a.games} games, win {wins:.1%}, {len(rows)} decisions")
    print(f"average estimate {np.mean([r[0] for r in rows]):.1%} vs actual {np.mean([r[3] for r in rows]):.1%}\n")
    print(table(rows, lambda r: r[1], BINS_OPP, "상대 최소 장수"))
    print()
    print(table(rows, lambda r: r[0], BINS_P, "AI 추정 승률", integer=False))


if __name__ == "__main__":
    main()
