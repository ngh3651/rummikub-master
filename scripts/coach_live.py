"""Live coach: read the mirrored phone screen and print advice, one drag at a time.

    scrcpy --no-audio --max-fps 10 --stay-awake          # mirror the phone (USB debugging on)
    python scripts/coach_live.py --profile profiles/rummikub_app_2340x1080.json \\
        --players 4 --turn-seconds 30 --source adb

On Windows, ``coach_windows.bat`` (repository root) does the setup and starts this with adb.

The official app's profile and templates ship in ``profiles/`` (made from the user's
screenshots with ``scripts/coach_real_app.py``); another phone or app needs its own.

``--source region --region LEFT,TOP,WIDTH,HEIGHT`` reads the scrcpy window from the PC
screen instead (``pip install mss``), which is faster than adb screencap. Keep ``--fps`` at
4 or more: the computer players often draw in under half a second.

``--turns games/2026-12-12.jsonl`` keeps one JSON line per turn (every seat: rack size and
table size before/after, drew or played, tiles left in the pool), the same as
``scripts/coach_replay.py`` writes for a recording.

Use it in practice games against the computer (or to review), not to get secret help
in games against friends.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rummikub.agents.value import ValueAgent  # noqa: E402
from rummikub.coach.capture import AdbScreencap, ScreenRegion  # noqa: E402
from rummikub.coach import default_model  # noqa: E402
from rummikub.coach.session import CoachConfig, CoachSession  # noqa: E402
from rummikub.coach.vision.profile import ScreenProfile  # noqa: E402
from rummikub.coach.vision.recognize import Recognizer, Templates  # noqa: E402
from rummikub.game import Rules  # noqa: E402
from rummikub.mlp import MLP  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--templates", help="glyph templates (default: the one the profile names)")
    ap.add_argument("--model", help="value-net weights (default: the strongest for --players)")
    ap.add_argument("--players", type=int, default=2)
    ap.add_argument("--seat", type=int, default=0, help="which panel is you (profile order)")
    ap.add_argument("--turn-seconds", type=float, default=60)
    ap.add_argument("--source", choices=["adb", "region"], default="adb")
    ap.add_argument("--region", help="LEFT,TOP,WIDTH,HEIGHT of the scrcpy window")
    ap.add_argument("--fps", type=float, default=4)
    ap.add_argument("--turns", help="keep one JSON line per turn in this file")
    args = ap.parse_args()

    with open(args.profile, encoding="utf-8") as f:
        profile = ScreenProfile.from_json(f.read())
    if not (args.templates or profile.templates):
        ap.error("the profile names no templates; pass --templates")
    templates = args.templates or os.path.join(os.path.dirname(os.path.abspath(args.profile)), profile.templates)
    rec = Recognizer(profile, Templates.load(templates))
    coach = CoachSession(rec, ValueAgent(MLP.load(args.model or default_model(args.players))), Rules(num_players=args.players),
                         CoachConfig(my_seat=args.seat, turn_seconds=args.turn_seconds))
    if args.source == "adb":
        src = AdbScreencap()
    else:
        src = ScreenRegion(*[int(x) for x in args.region.split(",")])
    print("코치 시작 (Ctrl+C로 종료)")
    period = 1.0 / args.fps
    saved = 0
    try:
        while True:
            t0 = time.time()
            for msg in coach.feed(src.grab()):
                print(time.strftime("%H:%M:%S"), msg)
            if args.turns and len(coach.turns) != saved:
                saved = len(coach.turns)
                save_turns(args.turns, coach.turns)
            time.sleep(max(0.0, period - (time.time() - t0)))
    except KeyboardInterrupt:
        if args.turns:
            save_turns(args.turns, coach.turns)
            print(f"차례 기록 {len(coach.turns)}개를 {args.turns}에 저장했어요")


def save_turns(path: str, turns: list) -> None:
    """The whole log each time (a record is completed only when its seat's next turn starts)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in turns:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
