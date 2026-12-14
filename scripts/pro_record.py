"""Record and summarise real games against the official app's computer players.

The headline metric of the project is the win rate against the app's "Pro" bots
(Single Play). We cannot run the app ourselves, so every game is written down here:

    python scripts/pro_record.py add --players 4 --result win
    python scripts/pro_record.py add --players 2 --result loss --tiles-left 5 --ai none --note "joker kept too long"
    python scripts/pro_record.py summary

``--ai`` says how the game was played: ``none`` (on your own, the baseline), ``coach``
(following the coach's advice) or ``partial`` (looked at advice sometimes). The summary
gives the win rate per player count and mode with a 95% Wilson interval and the
"equal strength" rate 1/players for comparison.
"""

import argparse
import csv
import datetime as dt
import math
import sys
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "pro_games.csv"
FIELDS = ["date", "players", "level", "ai", "result", "tiles_left", "note"]


def wilson(wins: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = wins / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load(path: Path = DATA) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summary(rows: list[dict]) -> str:
    groups: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        key = (r["level"], int(r["players"]), r["ai"])
        groups[key][0] += 1
        groups[key][1] += r["result"] == "win"
    if not groups:
        return "no games recorded yet"
    lines = ["| 상대 | 인원 | AI 사용 | 판수 | 승 | 승률 (95% 구간) | 실력이 같을 때 |",
             "|---|---:|---|---:|---:|---|---:|"]
    for (level, n, ai), (games, wins) in sorted(groups.items()):
        lo, hi = wilson(wins, games)
        lines.append(f"| {level} | {n} | {ai} | {games} | {wins} | {wins / games:.0%} ({lo:.0%}–{hi:.0%}) | {1 / n:.0%} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add")
    add.add_argument("--players", type=int, required=True, choices=[2, 3, 4])
    add.add_argument("--result", required=True, choices=["win", "loss"])
    add.add_argument("--level", default="pro")
    add.add_argument("--ai", default="coach", choices=["none", "coach", "partial"])
    add.add_argument("--tiles-left", type=int, default=0)
    add.add_argument("--note", default="")
    add.add_argument("--date", default=dt.date.today().isoformat())
    sub.add_parser("summary")
    a = ap.parse_args()
    if a.cmd == "add":
        new = not DATA.exists()
        DATA.parent.mkdir(parents=True, exist_ok=True)
        with open(DATA, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, FIELDS)
            if new:
                w.writeheader()
            w.writerow({"date": a.date, "players": a.players, "level": a.level, "ai": a.ai,
                        "result": a.result, "tiles_left": a.tiles_left if a.result == "loss" else 0,
                        "note": a.note})
    print(summary(load()))


if __name__ == "__main__":
    sys.exit(main())
