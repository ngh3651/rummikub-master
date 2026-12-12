"""Compare a value agent's decisions with what greedy-tiles would do in the same spot.

Plays the value agent against greedy-tiles (2 players, seats alternate) and, at every
value-agent turn, also asks greedy what it would play. Reports how often the agent
draws although tiles could be played, plays fewer/more tiles, etc. This is a
diagnostic only: it does not feed back into training.

    python scripts/decision_stats.py runs/m3-td/latest.npz --games 120
"""

import argparse
import os
import sys
from collections import Counter

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rummikub.agents import GreedyAgent  # noqa: E402
from rummikub.agents.value import ValueAgent  # noqa: E402
from rummikub.game import GameState, Rules  # noqa: E402
from rummikub.mlp import MLP  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--games", type=int, default=120)
    ap.add_argument("--players", type=int, default=2)
    a = ap.parse_args()
    net = MLP.load(a.model)
    greedy = GreedyAgent("tiles")
    cats: Counter = Counter()
    wins = 0.0
    for seed in range(a.games):
        n = a.players
        me = seed % n
        agent = ValueAgent(net, seed=seed)
        g = GameState.new(Rules(num_players=n), seed=50_000 + seed)
        while not g.done:
            p = g.current
            obs = g.observation(p)
            if p == me:
                act = agent.act(obs)
                ref = greedy.act(obs)
                k = 0 if act.is_draw else sum(act.play)
                r = 0 if ref.is_draw else sum(ref.play)
                if k == 0 and r == 0:
                    cats["both draw"] += 1
                elif k == 0:
                    cats["draws, greedy would play"] += 1
                elif k < r:
                    cats["plays fewer"] += 1
                elif k == r:
                    cats["same count"] += 1
                else:
                    cats["plays more"] += 1
            else:
                act = greedy.act(obs)
            g.step(act)
        wins += g.rewards()[me]
    total = sum(cats.values())
    print(f"{a.model}: win {wins / a.games:.1%} over {a.games} games, {total} decisions")
    for k, v in cats.most_common():
        print(f"  {k:28s} {v / total:6.1%}")


if __name__ == "__main__":
    main()
