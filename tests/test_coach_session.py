"""End to end: rendered frames -> coach session -> one drag at a time -> legal table."""

import os
import random

import numpy as np
import pytest

pytest.importorskip("PIL")   # renders the test screens; without scipy the planner uses its fallback

from rummikub.agents.value import ValueAgent  # noqa: E402
from rummikub.coach.board import Board  # noqa: E402
from rummikub.coach.session import CoachConfig, CoachSession  # noqa: E402
from rummikub.coach.vision.calibrate import synthetic_templates  # noqa: E402
from rummikub.coach.vision.profile import SYNTHETIC  # noqa: E402
from rummikub.coach.vision.recognize import Recognizer  # noqa: E402
from rummikub.coach.vision.render import ScreenState, degrade, render  # noqa: E402
from rummikub.game import Rules  # noqa: E402
from rummikub.mlp import MLP  # noqa: E402
from rummikub.tiles import counts_from_tiles, parse_tiles, tiles_from_counts  # noqa: E402

MODEL = os.path.join(os.path.dirname(__file__), "..", "models", "m3_v2.npz")


def test_coached_turn_ends_with_a_legal_table():
    rng = random.Random(0)
    T = parse_tiles
    board = Board.from_sets(6, 24, [(0, 0, T("R3 R4 R5 R6")), (0, 6, T("K7 B7 Y7")), (1, 0, T("K1 R1 B1 Y1")),
                                    (1, 6, T("B9 B10 B11 B12"))])
    rack = counts_from_tiles(T("R7 Y12 B13 K13 Y2 K5 B6 R11"))
    rules = Rules(num_players=2)
    coach = CoachSession(Recognizer(SYNTHETIC, synthetic_templates()), ValueAgent(MLP.load(MODEL), seed=0),
                         rules, CoachConfig(my_seat=0))
    coach.melded = [True, True]

    def show(active):
        st = ScreenState(board, tiles_from_counts(rack), active, 0.9, [sum(rack), 9], ["Me", "A"])
        img = np.asarray(degrade(render(st), rng))
        out = []
        for _ in range(2):
            out += coach.feed(img)
        return out

    assert show(1) == []                      # opponent's turn: nothing to say
    msgs = show(0)
    assert msgs and msgs[0] == "내 차례예요"
    if coach.state != "guiding":
        pytest.skip("the AI chose to draw here")
    start = list(rack)
    for _ in range(40):
        st = coach.tracker.step
        if st.src is None:
            rack[st.tile] -= 1
        else:
            board.take(st.src)
        board.put(st.dst, st.tile)
        show(0)
        if coach.state != "guiding":
            break
    assert coach.state == "done"
    assert board.is_valid()
    played = [a - b for a, b in zip(start, rack)]
    assert sum(played) >= 1
    assert "차례가 끝났어요" in show(1)
    # one record per turn: the opponent's, mine (closed when the next turn began), the next one
    assert [r["seat"] for r in coach.turns] == [1, 0, 1]
    assert coach.turns[1]["table_after"] == sum(board.counts())


def test_default_model_per_player_count():
    import os

    from rummikub.coach import default_model

    assert os.path.basename(default_model(2)) == "m5.npz"
    assert os.path.basename(default_model(4)) == "m3_v2.npz"
    assert all(os.path.exists(default_model(n)) for n in (2, 3, 4))


class _Screens:
    """Stands in for the recogniser: hands the session prepared reads, one per frame."""

    def __init__(self):
        self.next = None

    def read(self, img):
        return self.next


def _read(board, rack, active, sizes, pool=None):
    from rummikub.coach.vision.recognize import ScreenRead

    return ScreenRead(board=board, rack=list(rack), board_tiles=[], rack_tiles=[], active=active, timer=None,
                      hand_sizes=list(sizes), pool_size=pool)


def test_plan_is_redone_when_a_late_tile_lands():
    """The turn passed to me while the opponent's last tile was still on its way (the read at
    the turn change missed it). The plan was made without that tile, so the tiles on the
    screen never match it: once the screen has been steady a moment, the coach plans again."""
    T = parse_tiles
    sets = [(0, 0, T("R3 R4 R5 R6")), (0, 6, T("K7 B7 Y7")), (1, 0, T("K1 R1 B1 Y1"))]
    before = Board.from_sets(6, 24, sets)
    after = Board.from_sets(6, 24, sets + [(2, 0, T("Y9 Y10 Y11"))])     # the late tiles
    rack = counts_from_tiles(T("R7 Y12 B13 K13 Y2 K5 B6 R11"))
    screens = _Screens()
    coach = CoachSession(screens, ValueAgent(MLP.load(MODEL), seed=0), Rules(num_players=2), CoachConfig(my_seat=0))
    coach.melded = [True, True]
    t = 0.0

    def feed(read, n=1):
        nonlocal t
        out = []
        for _ in range(n):
            screens.next = read
            out += coach.feed(None, t=t)
            t += 0.25
        return out

    feed(_read(before, rack, 1, [8, 9], pool=60), 4)
    msgs = feed(_read(before, rack, 0, [8, 6], pool=60))
    assert msgs[0] == "내 차례예요"
    if coach.state != "guiding":
        pytest.skip("the AI chose to draw here")
    msgs = feed(_read(after, rack, 0, [8, 6], pool=60), 4)       # steady for 1 s: still waiting
    assert "화면을 다시 읽어서 추천을 새로 계산할게요" not in msgs
    msgs = feed(_read(after, rack, 0, [8, 6], pool=60), 4)
    assert "화면을 다시 읽어서 추천을 새로 계산할게요" in msgs
    assert coach.tracker is None or sum(coach.tracker.tiles) == sum(after.counts()) + sum(rack)


def test_turn_log_uses_counters_and_the_usual_pool_value():
    """Rack sizes come from the counters (they change at once), the pool from the value shown
    most often during the turn (the counter animates when someone draws)."""
    T = parse_tiles
    board = Board.from_sets(6, 24, [(0, 0, T("R3 R4 R5"))])
    rack = counts_from_tiles(T("R7 Y12 B13"))
    screens = _Screens()
    coach = CoachSession(screens, ValueAgent(MLP.load(MODEL), seed=0), Rules(num_players=2), CoachConfig(my_seat=0))
    t = 0.0

    def feed(read, n=1):
        nonlocal t
        for _ in range(n):
            screens.next = read
            coach.feed(None, t=t)
            t += 0.25

    feed(_read(board, rack, 1, [3, 9], pool=60), 6)
    feed(_read(board, rack, 1, [3, 10], pool=59))       # the opponent draws: the counter rolls ...
    feed(_read(board, rack, 0, [3, 10], pool=58))       # ... and is caught mid-way as my turn starts
    feed(_read(board, rack, 0, [3, 10], pool=59), 6)
    feed(_read(board, rack, 1, [4, 10], pool=58), 2)
    first, mine = coach.turns[0], coach.turns[1]
    assert (first["seat"], first["hand_before"], first["hand_after"], first["action"]) == (1, 9, 10, "draw")
    assert first["pool"] == 60
    assert (mine["seat"], mine["hand_before"], mine["pool"], mine["table_after"]) == (0, 3, 59, 3)
    assert "hand_after" not in mine        # known when my next turn starts
