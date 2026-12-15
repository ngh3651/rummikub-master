"""Coach screen reading on synthetic screens (no phone needed)."""

import random

import numpy as np
import pytest

pytest.importorskip("PIL")   # renders the test screens; the reader itself needs numpy only (vision/ndi.py)

from rummikub.coach.board import Board  # noqa: E402
from rummikub.coach.vision.calibrate import synthetic_templates  # noqa: E402
from rummikub.coach.vision.correct import correct  # noqa: E402
from rummikub.coach.vision.profile import SYNTHETIC, ScreenProfile  # noqa: E402
from rummikub.coach.vision.recognize import Recognizer, Templates  # noqa: E402
from rummikub.coach.vision.render import ScreenState, degrade, render  # noqa: E402
from rummikub.tiles import JOKER, counts_from_tiles, parse_tiles  # noqa: E402


@pytest.fixture(scope="module")
def rec():
    return Recognizer(SYNTHETIC, synthetic_templates())


def _state(active=0, timer=0.62, sizes=(11, 9, 14, 6)):
    T = parse_tiles
    board = Board.auto_layout([T("R3 R4 R5 R6"), T("K7 B7 Y7"), T("B10 B11 J B13"), T("K1 R1 B1 Y1"),
                               T("Y8 Y9 Y10 Y11 Y12"), T("K10 K11 K12 K13"), T("R9 B9 K9")], rows=6, cols=24)
    rack = T("K2 K3 R9 B5 Y13 J K12 R12 B6 Y4 K10 R8 B8 Y6 Y5 K13 R13 R10 B2")
    return ScreenState(board, rack, active, timer, list(sizes), ["Me", "A", "B", "C"])


@pytest.mark.parametrize("scale,seed", [(1.0, 0), (0.75, 1), (1.3, 2)])
def test_reads_degraded_screen(rec, scale, seed):
    st = _state(active=seed % 4, timer=0.3 + 0.2 * seed)
    img = degrade(render(st), random.Random(seed), scale)
    r = rec.read(np.asarray(img))
    correct(r)
    assert r.board.cells == st.board.cells
    assert r.rack == counts_from_tiles(st.rack)
    assert r.active == st.active
    assert abs(r.timer - st.timer) < 0.03
    assert r.hand_sizes == st.hand_sizes
    assert not r.warnings


def test_no_turn_highlight(rec):
    r = rec.read(np.asarray(render(_state(active=None))))
    assert r.active is None


def test_rules_fix_a_doubtful_tile(rec):
    st = _state()
    r = rec.read(np.asarray(render(st)))
    # pretend the recogniser was unsure about R5 in R3-R4-R5-R6 and slightly preferred R6
    tr = next(t for t in r.board_tiles if t.cell == (0, 2))
    r5, r6 = tr.tile, parse_tiles("R6")[0]
    tr.candidates = [(r6, 0.90), (r5, 0.86)]
    tr.tile = r6
    r.board.cells[(0, 2)] = r6
    fixes = correct(r)
    assert [(f.before, f.after) for f in fixes] == [(r6, r5)]
    assert r.board.cells == st.board.cells


def test_confident_reads_are_not_forced_valid(rec):
    # during my own turn a half-built set is invalid on purpose: keep it as read
    T = parse_tiles
    board = Board.from_sets(6, 24, [(0, 0, T("R3 R4 R5")), (2, 3, T("K9 B9"))])
    r = rec.read(np.asarray(render(ScreenState(board, T("K1"), 0, 1.0, [1, 2, 3, 4]))))
    assert correct(r) == []
    assert r.board.cells == board.cells


def test_templates_and_profile_roundtrip(tmp_path, rec):
    t = rec.t
    path = str(tmp_path / "t.npz")
    t.save(path)
    t2 = Templates.load(path)
    assert t2.labels == t.labels
    # stored as 8-bit: every glyph comes back almost exactly (correlation with itself ~1)
    assert np.allclose(t2.glyphs, t.glyphs, atol=2e-3)
    assert (np.einsum("ij,ij->i", t2.glyphs, t.glyphs) > 0.9995).all()
    assert t2.digit_labels == t.digit_labels
    p2 = ScreenProfile.from_json(SYNTHETIC.to_json())
    assert p2 == SYNTHETIC


def test_joker_is_recognised(rec):
    st = _state()
    r = rec.read(np.asarray(render(st)))
    assert r.rack[JOKER] == 1 and r.board.counts()[JOKER] == 1
