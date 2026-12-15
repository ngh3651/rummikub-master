"""The phone overlay's Python side: frames in, JSON of what to draw out (rummikub.coach.mobile)."""

import dataclasses
import json
import os
import random

import numpy as np
import pytest

from rummikub.agents.value import ValueAgent
from rummikub.coach.board import Board
from rummikub.coach.mobile import PhoneCoach, _shift, find_assets
from rummikub.mlp import MLP
from rummikub.tiles import counts_from_tiles, parse_tiles, tiles_from_counts

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
MODEL = os.path.join(ROOT, "models", "m3_v2.npz")
KEYS = {"v", "state", "status", "summary", "message", "step", "button", "tiles", "turn", "warn", "ms"}


def _check(out: dict) -> dict:
    """Every answer has the same fields, a known state and boxes inside the frame."""
    assert set(out) == KEYS
    assert out["v"] == 1
    assert out["state"] in {"waiting", "my_turn", "guiding", "draw", "done", "error"}
    assert isinstance(out["status"], str) and out["status"]
    boxes = [t[:4] for t in out["tiles"]]
    if out["step"]:
        boxes += [out["step"]["src"], out["step"]["dst"]]
    if out["button"]:
        boxes.append(out["button"]["box"])
    for b in boxes:
        assert len(b) == 4 and all(0.0 <= v <= 1.0 for v in b) and b[0] <= b[2] and b[1] <= b[3]
    json.dumps(out, ensure_ascii=False)
    return out


def _overlap(a, b) -> float:
    """Intersection over the smaller box."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / small


class FixedAgent(ValueAgent):
    """The value agent with a fixed answer, so the test does not depend on what the AI likes."""

    def __init__(self, play):
        super().__init__(MLP.load(MODEL), seed=0)
        self.play = play

    def evaluate(self, obs):
        if self.play is None:
            return [(2.0, None)]
        return [(2.0, list(self.play)), (0.0, None)]


# ------------------------------------------------------------------------------ no rendering needed

def test_assets_on_a_pc_are_the_repository():
    assert find_assets() == ROOT
    assert find_assets("/somewhere") == "/somewhere"
    assert os.path.exists(os.path.join(find_assets(), "profiles", "rummikub_app_2340x1080.json"))


def test_default_agent_reads_models_from_a_directory():
    from rummikub.coach import default_agent, default_model

    agent = default_agent(2, os.path.join(ROOT, "models"))
    assert agent.net.params[0].shape == MLP.load(default_model(2)).params[0].shape


def test_real_profile_blank_frame_and_garbage():
    coach = PhoneCoach(players=2, turn_seconds=60)            # repository profile, templates, model
    assert coach.profile.draw_button is not None and coach.profile.confirm_button is not None
    bad = _check(json.loads(coach.feed(b"\x00" * 10, 100, 100)))
    assert bad["state"] == "error" and bad["message"]
    W, H = 1170, 540
    out = _check(json.loads(coach.feed(bytes(W * H * 3), W, H, t=0.0)))   # still usable after an error
    assert out["state"] == "waiting" and out["status"] == "인식 대기"
    # nothing on the table yet: the cell grid is a guess from the rack's tile size, kept on the table
    geo = coach.session.recognizer.geometry(W, H)
    assert not geo.exact
    board = coach.profile.board
    for cell in ((0, 0), (99, 99)):
        x0, y0, x1, y1 = geo.cell_box(cell)
        assert board[0] * W - 1 <= x0 < x1 <= board[2] * W + 1
        assert board[1] * H - 1 <= y0 < y1 <= board[3] * H + 1


def test_shift_finds_a_wrapped_lattice():
    T = parse_tiles
    plan = Board.from_sets(6, 20, [(0, 1, T("R3 R4 R5")), (2, 4, T("K7 B7 Y7"))]).cells
    seen = {(r, c + 1): t for (r, c), t in plan.items()}
    assert _shift(plan, seen) == (0, 1)
    assert _shift(plan, dict(plan)) == (0, 0)
    one_moved = dict(plan)
    one_moved.pop((0, 1))
    assert _shift(plan, one_moved) == (0, 0)        # a tile in the air is not a shifted lattice


# ------------------------------------------------------------------------------ rendered screens

def _synthetic(play=None, players=2, **profile_extra):
    pytest.importorskip("PIL")       # renders the test screens; the reader itself needs numpy only
    from rummikub.coach.vision.calibrate import synthetic_templates
    from rummikub.coach.vision.profile import SYNTHETIC
    from rummikub.coach.vision.recognize import Recognizer

    profile = dataclasses.replace(SYNTHETIC, **profile_extra)
    return profile, PhoneCoach(players=players, recognizer=Recognizer(profile, synthetic_templates()),
                               agent=FixedAgent(play), debug=True)


def _frame(profile, board, rack_tiles, active, sizes, rng):
    from rummikub.coach.vision.render import ScreenState, degrade, render

    img = np.asarray(degrade(render(ScreenState(board, rack_tiles, active, 0.9, sizes, ["Me", "A"]), profile), rng))
    return img


def _px_to_frac(rect, W, H):
    x, y, w, h = rect
    return [x / W, y / H, (x + w) / W, (y + h) / H]


def test_guides_a_turn_drag_by_drag_and_points_at_the_right_places():
    T = parse_tiles
    rng = random.Random(0)
    # K3 + B3 from the rack and R3 taken off the end of the run: drags from the rack and from the table
    play = counts_from_tiles(T("K3 B3"))
    profile, coach = _synthetic(play, confirm_button=(0.9, 0.75, 0.98, 0.95), draw_button=(0.9, 0.5, 0.98, 0.7))
    from rummikub.coach.vision.render import cell_rect

    board = Board.from_sets(6, 24, [(0, 0, T("R3 R4 R5 R6 R7")), (0, 7, T("K9 B9 Y9")), (1, 0, T("K1 R1 B1 Y1"))])
    rack = counts_from_tiles(T("K3 B3 Y12 K5 B6 R11"))
    coach.session.melded = [True, True]
    sources = []
    t = 0.0

    def show(active, n=2):
        nonlocal t
        img = _frame(profile, board, tiles_from_counts(rack), active, [sum(rack), 9], rng)
        H, W = img.shape[:2]
        out = None
        for _ in range(n):
            out = _check(json.loads(coach.feed(img.tobytes(), W, H, t=t)))
            t += 0.3
        return out, W, H

    out, W, H = show(1)
    assert out["state"] == "waiting" and out["status"] == "상대 차례"
    assert out["turn"]["active"] == 1
    assert len(out["tiles"]) == sum(board.counts()) + sum(rack)       # debug: every tile read
    out, W, H = show(0)
    assert out["state"] == "guiding", out
    assert out["summary"] and out["summary"].startswith("추천")
    start = list(rack)
    for _ in range(30):
        tr = coach.session.tracker
        st = tr.step
        s = out["step"]
        assert s["index"] == tr.i and s["total"] == len(tr.plan.steps) and s["text"] == st.text
        assert s["dst_exact"] and s["src_found"]
        # the drop box is the planned cell, the pick-up box is a tile of the right kind
        assert _overlap(s["dst"], _px_to_frac(cell_rect(profile, W, H, "board", *st.dst), W, H)) > 0.9
        sources.append(st.src)
        if st.src is None:
            assert s["src_rack"]
            rack_order = tiles_from_counts(rack)
            cols = profile.rack_grid[1]
            spots = [_px_to_frac(cell_rect(profile, W, H, "rack", i // cols, i % cols), W, H)
                     for i, x in enumerate(rack_order) if x == st.tile]
            assert max(_overlap(s["src"], r) for r in spots) > 0.8
            rack[st.tile] -= 1
        else:
            assert not s["src_rack"]
            assert _overlap(s["src"], _px_to_frac(cell_rect(profile, W, H, "board", *st.src), W, H)) > 0.8
            board.take(st.src)
        board.put(st.dst, st.tile)
        out, W, H = show(0)
        if out["state"] != "guiding":
            break
    assert out["state"] == "done", out
    assert out["button"]["kind"] == "confirm" and out["button"]["box"] == [0.9, 0.75, 0.98, 0.95]
    assert board.is_valid()
    assert [a - b for a, b in zip(start, rack)] == play
    assert None in sources and any(x is not None for x in sources)     # rack and table drags both seen
    out, W, H = show(1, n=1)
    assert out["state"] == "waiting" and out["message"] == "차례가 끝났어요" and out["summary"] is None


def test_draw_advice_points_at_the_draw_button():
    T = parse_tiles
    rng = random.Random(1)
    profile, coach = _synthetic(None, draw_button=(0.9, 0.5, 0.98, 0.7))
    board = Board.from_sets(6, 24, [(0, 0, T("R3 R4 R5"))])
    rack = tiles_from_counts(counts_from_tiles(T("K1 Y5 B9")))
    img = _frame(profile, board, rack, 0, [3, 9], rng)
    H, W = img.shape[:2]
    outs = [_check(json.loads(coach.feed(img.tobytes(), W, H, t=0.3 * i))) for i in range(3)]
    assert outs[0]["message"] == "내 차례예요"
    assert outs[-1]["state"] == "draw" and outs[-1]["status"] == "먹기 추천"
    assert outs[-1]["button"] == {"kind": "draw", "box": [0.9, 0.5, 0.98, 0.7], "text": "+ 눌러서 한 장 먹기"}
    assert outs[-1]["step"] is None and "먹기" in outs[-1]["summary"]


def test_playing_something_else_stops_the_guidance():
    T = parse_tiles
    rng = random.Random(2)
    play = counts_from_tiles(T("R7"))
    profile, coach = _synthetic(play)
    coach.session.melded = [True, True]
    board = Board.from_sets(6, 24, [(0, 0, T("R3 R4 R5 R6")), (1, 0, T("K1 R1 B1 Y1"))])
    rack = counts_from_tiles(T("R7 Y12 K2"))

    def show(n=2):
        img = _frame(profile, board, tiles_from_counts(rack), 0, [sum(rack), 9], rng)
        H, W = img.shape[:2]
        return [_check(json.loads(coach.feed(img.tobytes(), W, H))) for _ in range(n)][-1]

    assert show()["state"] == "guiding"
    rack[parse_tiles("K2")[0]] -= 1            # puts K2 next to the group instead (not the advice)
    board.put((1, 4), parse_tiles("K2")[0])
    out = show()
    assert out["state"] == "my_turn" and out["status"] == "안내 멈춤 · 직접 두세요"
    assert coach.session.last_update == "off_plan"
