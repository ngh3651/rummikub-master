"""Play one match between any agents (seat rotation, 95% intervals, all CPU cores).

    python scripts/match.py value:models/m3_v2.npz tactician --games 500
    python scripts/match.py "search:models/m4.npz?k=3&d=8" tactician tactician tactician --games 400
"""

import argparse
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rummikub.arena import run_match_parallel  # noqa: E402
from rummikub.game import Rules  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("agents", nargs="+", help="2-4 agent specs, one per seat")
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    r = run_match_parallel(a.agents, a.games, Rules(num_players=len(a.agents)), seed=a.seed, workers=a.workers)
    print(r.summary(), flush=True)


if __name__ == "__main__":
    main()
