"""Replay a screen recording through the coach, as if it were live.

    ffmpeg -i game.mp4 -vf fps=2 frames/%04d.png
    python scripts/coach_replay.py --frames frames --fps 2 --players 2 --turn-seconds 60 \\
        --turns runs/game_turns.jsonl

Prints what the coach would have said and when, and writes one JSON line per turn
(seat, rack size and table size before/after, drew or played, how many tiles): the
raw material for measuring how the app's computer players play.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

from rummikub.agents.value import ValueAgent  # noqa: E402
from rummikub.coach import default_model  # noqa: E402
from rummikub.coach.session import CoachConfig, CoachSession  # noqa: E402
from rummikub.coach.vision.profile import load_profile  # noqa: E402
from rummikub.coach.vision.recognize import Recognizer, Templates  # noqa: E402
from rummikub.game import Rules  # noqa: E402
from rummikub.mlp import MLP  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--profile", default=os.path.join(ROOT, "profiles", "rummikub_app_2340x1080.json"))
    ap.add_argument("--players", type=int, default=2)
    ap.add_argument("--seat", type=int, default=0)
    ap.add_argument("--turn-seconds", type=float, default=60)
    ap.add_argument("--model")
    ap.add_argument("--turns", help="write one JSON line per turn here")
    args = ap.parse_args()

    profile = load_profile(args.profile)
    rec = Recognizer(profile, Templates.load(os.path.join(os.path.dirname(os.path.abspath(args.profile)),
                                                          profile.templates)))
    coach = CoachSession(rec, ValueAgent(MLP.load(args.model or default_model(args.players)), seed=0),
                         Rules(num_players=args.players),
                         CoachConfig(my_seat=args.seat, turn_seconds=args.turn_seconds))
    names = sorted(n for n in os.listdir(args.frames) if n.lower().endswith(".png"))
    slowest = 0.0
    for i, name in enumerate(names):
        t = i / args.fps
        t0 = time.time()
        msgs = coach.feed(np.asarray(Image.open(os.path.join(args.frames, name)).convert("RGB")), t=t)
        slowest = max(slowest, time.time() - t0)
        for m in msgs:
            print(f"{t:7.1f}s  {m}")
    print(f"\n{len(names)} frames, slowest frame {slowest:.2f}s")
    print("turns:")
    for r in coach.turns:
        print("  ", json.dumps(r, ensure_ascii=False))
    if args.turns:
        os.makedirs(os.path.dirname(os.path.abspath(args.turns)), exist_ok=True)
        with open(args.turns, "w", encoding="utf-8") as f:
            for r in coach.turns:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
