"""Play one match between any agents (seat rotation, 95% intervals, all CPU cores).

    python scripts/match.py value:models/m3_v2.npz tactician --games 500
    python scripts/match.py "search:models/m4.npz?k=3&d=8" tactician tactician tactician --games 400
    python scripts/match.py "value:models/m5.npz?t=24&det=1" hoarder99 --duplicate 500 --out runs/m5x_h99.jsonl

``--duplicate N`` (2 players): N deals, each played twice with the racks swapped and each
seat drawing from its own end of the pool, so the two games of a deal share all of its
luck; the interval is computed over deals. ``--shared-draws`` keeps the one draw pile
(the format before 2026-12-15, kept for comparison). ``--luck`` also reports every game's
result minus the luck of its draws, read by a value network (rummikub/luck.py): the same
expectation, a narrower interval.
"""

import argparse
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rummikub.arena import run_duplicate_parallel, run_match_parallel  # noqa: E402
from rummikub.game import Rules  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("agents", nargs="+", help="2-4 agent specs, one per seat")
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--duplicate", type=int, default=0, metavar="DEALS",
                    help="2 players: play DEALS deals twice each with the racks swapped")
    ap.add_argument("--out", default=None, help="--duplicate: append every game here and resume from it")
    ap.add_argument("--shared-draws", action="store_true", help="--duplicate: one draw pile for both seats")
    ap.add_argument("--luck", action="store_true", help="--duplicate: also the luck-adjusted result")
    a = ap.parse_args()
    if a.duplicate:
        r = run_duplicate_parallel(a.agents, a.duplicate, seed=a.seed, workers=a.workers, out=a.out,
                                   split_draws=not a.shared_draws, luck=a.luck)
    else:
        r = run_match_parallel(a.agents, a.games, Rules(num_players=len(a.agents)), seed=a.seed, workers=a.workers)
    print(r.summary(), flush=True)


if __name__ == "__main__":
    main()
