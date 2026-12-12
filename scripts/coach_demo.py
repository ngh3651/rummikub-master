"""End-to-end coach demo on synthetic screens - no phone needed.

A game is played between "me" (seat 0, a simulated person who follows the coach's
instructions one drag at a time) and bots. Every frame the coach sees is rendered
as a picture, degraded like a real capture, and read back by the recogniser - the
coach never looks at the game state directly.

    python scripts/coach_demo.py --seed 3 --my-turns 3 --out runs/coach_demo

``--deviate`` makes the simulated person drop one tile somewhere else than told,
to show the coach noticing it and re-planning.
"""

from __future__ import annotations

import argparse
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rummikub.agents import GreedyAgent  # noqa: E402
from rummikub.agents.value import ValueAgent  # noqa: E402
from rummikub.coach.board import Board, tile_ko  # noqa: E402
from rummikub.coach import default_model  # noqa: E402
from rummikub.coach.session import CoachConfig, CoachSession  # noqa: E402
from rummikub.coach.steps import NoRoom, make_plan  # noqa: E402
from rummikub.coach.vision.calibrate import synthetic_templates  # noqa: E402
from rummikub.coach.vision.profile import SYNTHETIC  # noqa: E402
from rummikub.coach.vision.recognize import Recognizer  # noqa: E402
from rummikub.coach.vision.render import ScreenState, degrade, render  # noqa: E402
from rummikub.game import Action, GameState, Rules  # noqa: E402
from rummikub.mlp import MLP  # noqa: E402
from rummikub.tiles import tiles_from_counts  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--players", type=int, default=2)
    ap.add_argument("--my-turns", type=int, default=4, help="stop after coaching this many of my turns")
    ap.add_argument("--model", help="value-net weights (default: the strongest for --players)")
    ap.add_argument("--deviate", action="store_true", help="misplace one tile once to show re-planning")
    ap.add_argument("--out", default=None, help="folder for frames (PNG) and the transcript")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rules = Rules(num_players=args.players)
    g = GameState.new(rules, seed=args.seed)
    rows, cols = SYNTHETIC.board_grid
    board = Board(rows, cols)
    rec = Recognizer(SYNTHETIC, synthetic_templates())
    coach = CoachSession(rec, ValueAgent(MLP.load(args.model or default_model(args.players)), seed=args.seed), rules,
                         CoachConfig(my_seat=0, turn_seconds=60))
    bots = {p: GreedyAgent("tiles") for p in range(1, args.players)}
    names = ["Me", "A", "B", "C"][: args.players]
    transcript: list[str] = []
    frame_no = [0]

    def say(line: str) -> None:
        print(line)
        transcript.append(line)

    def show(active: int, timer: float = 1.0, tag: str = "") -> list[str]:
        sizes = [sum(h) for h in g.hands]
        sizes[0] = sum(rack[0])
        st = ScreenState(board, tiles_from_counts(rack[0]), active, timer, sizes, names)
        img = degrade(render(st, SYNTHETIC, 1600), rng, rng.choice([0.8, 1.0, 1.2]))
        if args.out and tag:
            frame_no[0] += 1
            img.save(os.path.join(args.out, f"{frame_no[0]:03d}_{tag}.png"))
        msgs = []
        for _ in range(coach.config.stable_frames):
            msgs += coach.feed(np.asarray(img))
        for m in msgs:
            for line in m.splitlines():
                say(f"  [코치] {line}")
        return msgs

    if args.out:
        os.makedirs(args.out, exist_ok=True)
    rack = {0: list(g.hands[0])}
    coached = 0
    deviated = False
    while not g.done and coached < args.my_turns:
        p = g.current
        rack[0] = list(g.hands[0])
        if p != 0:
            show(p)
            action = bots[p].act(g.observation())
            if not action.is_draw:
                try:
                    plan = make_plan(board, g.hands[p], list(action.play), melded=g.melded[p])
                except NoRoom:
                    say("(테이블이 가득 차서 데모를 끝냅니다)")
                    break
                board = plan.final.copy()
            what = "먹기" if action.is_draw else "내기 " + ", ".join(tile_ko(t) for t in tiles_from_counts(action.play))
            say(f"상대 {names[p]}: {what}")
            g.step(action)
            continue

        coached += 1
        say(f"\n=== 내 차례 #{coached} (테이블 {sum(g.table)}장, 내 패 {sum(g.hands[0])}장) ===")
        show(0, timer=rng.uniform(0.6, 1.0), tag="turn_start")
        start_rack = list(rack[0])
        if coach.state != "guiding":
            g.step(Action.draw())
            say("(나: 먹기)")
            continue
        guard = 0
        while coach.state == "guiding" and guard < 60:
            guard += 1
            step = coach.tracker.step
            dst = step.dst
            if args.deviate and not deviated and coach.tracker.i == 1:
                free = [(r, c) for r in range(rows) for c in range(cols)
                        if all(board.is_free((r, c + d)) for d in (-1, 0, 1) if 0 <= c + d < cols)
                        and (r, c) not in coach.tracker.plan.final.cells]
                dst = free[-1]
                deviated = True
                say(f"(나: 안내와 다른 곳 {dst}에 놓음)")
            if step.src is None:
                rack[0][step.tile] -= 1
            else:
                board.take(step.src)
            board.put(dst, step.tile)
            show(0, timer=0.5, tag="deviation" if dst != step.dst else "step")
        played = [a - b for a, b in zip(start_rack, rack[0])]
        if coach.state != "done" or not board.is_valid():
            say("(안내가 끝나지 않아 데모를 멈춥니다)")
            break
        g.step(Action.put(played))
        say(f"(나: {sum(played)}장 냄, 테이블 정상)")

    if args.out:
        with open(os.path.join(args.out, "transcript.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(transcript) + "\n")


if __name__ == "__main__":
    main()
