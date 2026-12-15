"""Elo ladder of agents in 2- and 4-player games (all CPU cores).

    python scripts/ladder.py --games-2p 200 --games-4p 1200 \
        --agents m3_v2=value:models/m3_v2.npz greedy-tiles tactician human75 ...

Writes a markdown report and a JSON file (default: docs/ladder.md / docs/ladder.json).
"""

import argparse
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rummikub.ladder import markdown, rate, run_ladder  # noqa: E402
from rummikub.solver import DEFAULT_BACKEND  # noqa: E402

DEFAULT_AGENTS = ["m5x=value:models/m5.npz?t=24&det=1", "m5=value:models/m5.npz", "m4=value:models/m4.npz",
                  "hoarder99", "tactician99", "tactician", "joker-keeper", "hoarder", "greedy-tiles", "greedy-points",
                  "human75", "human50", "casual-plus"]
# bots never used as training opponents, marked with a dagger in the report
# (m5 added human50 and greedy-points to the training pool). hoarder99 / tactician99 hold
# everything back until the whole rack goes out at once: the patient style that beats
# m5 (PLAN_V2), so every ladder must contain them.
HELD_OUT = ["hoarder99", "tactician99", "tactician", "joker-keeper", "greedy-tiles", "casual-plus"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", nargs="+", default=DEFAULT_AGENTS)
    ap.add_argument("--games-2p", type=int, default=200, help="games per pair (deals x 2: racks swapped)")
    ap.add_argument("--games-4p", type=int, default=1200, help="total 4-player games")
    ap.add_argument("--held-out", nargs="*", default=HELD_OUT, help="labels never used in training (marked †)")
    ap.add_argument("--out", default="docs/ladder")
    ap.add_argument("--seed", type=int, default=31_000_000)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    print(f"solver backend: {DEFAULT_BACKEND}", flush=True)
    report, data = [], {}
    for k, games in ((2, a.games_2p), (4, a.games_4p)):
        if games <= 0:
            continue
        res = rate(run_ladder(a.agents, k, games, seed=a.seed + k, workers=a.workers, progress=True))
        md = markdown(res, set(a.held_out))
        print(f"\n== {k} players: {res.games} games, {res.seconds:.0f}s\n{md}", flush=True)
        report.append(f"## {k}인전 ({res.games:,}판)\n\n{md}\n")
        data[f"{k}p"] = res.to_json()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(report), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
