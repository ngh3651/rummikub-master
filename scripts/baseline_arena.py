"""Baseline tournament: random vs greedy bots (2-player and 4-player)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rummikub.agents import GreedyAgent, RandomAgent  # noqa: E402
from rummikub.arena import run_match  # noqa: E402
from rummikub.game import Rules  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=200)
    args = ap.parse_args()
    pairs = [
        ("greedy-tiles vs random", [GreedyAgent("tiles"), RandomAgent(seed=7)]),
        ("greedy-tiles vs greedy-points", [GreedyAgent("tiles"), GreedyAgent("points")]),
    ]
    for title, agents in pairs:
        print(f"== {title} (2p)")
        print(run_match(agents, args.games, Rules(num_players=2)).summary())
    four = [GreedyAgent("tiles"), GreedyAgent("points"), RandomAgent(seed=1), RandomAgent(seed=2)]
    print("== 4-player free-for-all")
    print(run_match(four, args.games, Rules(num_players=4)).summary())


if __name__ == "__main__":
    main()
