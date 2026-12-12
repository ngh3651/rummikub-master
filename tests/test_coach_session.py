"""End to end: rendered frames -> coach session -> one drag at a time -> legal table."""

import os
import random

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("PIL")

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


def test_default_model_per_player_count():
    import os

    from rummikub.coach import default_model

    assert os.path.basename(default_model(2)) == "m4.npz"
    assert os.path.basename(default_model(4)) == "m3_v2.npz"
    assert all(os.path.exists(default_model(n)) for n in (2, 3, 4))
