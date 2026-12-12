"""Baseline tournament: random vs greedy bots (2-player and 4-player), all CPU cores."""

import argparse
import os
import sys

# Self-play runs one process per core; tiny matrix products are fastest single-threaded
# (multi-threaded BLAS in every worker oversubscribes the CPU badly).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rummikub.arena import run_match_parallel  # noqa: E402
from rummikub.game import Rules  # noqa: E402
from rummikub.solver import DEFAULT_BACKEND  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    print(f"solver backend: {DEFAULT_BACKEND}")
    matches = [
        ("greedy-tiles vs random (2p)", ["greedy-tiles", "random"], 2),
        ("greedy-tiles vs greedy-points (2p)", ["greedy-tiles", "greedy-points"], 2),
        ("4-player free-for-all", ["greedy-tiles", "greedy-points", "random", "random"], 4),
    ]
    for title, specs, n in matches:
        r = run_match_parallel(specs, args.games, Rules(num_players=n), workers=args.workers)
        print(f"== {title}\n{r.summary()}  ({r.games / r.seconds:.0f} games/s wall)")


if __name__ == "__main__":
    main()
