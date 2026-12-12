"""Coach on the official app's screen layout (profile + templates in ``profiles/``).

The user's screenshots are not in the repository. Set ``RUMMIKUB_SCREENSHOTS`` to the
folder holding them to also run the end-to-end check against the hand labels in
``tests/data/real_app_labels.json``.
"""

import json
import os

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("PIL")

from PIL import Image, ImageDraw  # noqa: E402

from rummikub.coach.board import Board  # noqa: E402
from rummikub.coach.vision.calibrate import shot_cells, synthetic_templates  # noqa: E402
from rummikub.coach.vision.profile import load_profile  # noqa: E402
from rummikub.coach.vision.recognize import LABELS, Recognizer, Templates  # noqa: E402
from rummikub.coach.vision.render import ScreenState, render  # noqa: E402
from rummikub.tiles import counts_from_tiles, parse_tiles  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
LABELS_FILE = os.path.join(ROOT, "tests", "data", "real_app_labels.json")


@pytest.fixture(scope="module")
def labels():
    with open(LABELS_FILE, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def profile(labels):
    return load_profile(os.path.join(ROOT, labels["profile"]))


@pytest.fixture(scope="module")
def templates(profile):
    return Templates.load(os.path.join(ROOT, "profiles", profile.templates))


def test_templates_cover_every_label(templates):
    assert set(templates.labels) == set(LABELS)
    assert set(templates.digit_labels) == set(range(10))
    assert set(templates.timer_labels) == set(range(10))
    norms = np.linalg.norm(templates.glyphs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)


def test_grid_reader_on_rendered_screen(profile):
    """Grid detection + grey-face / ink colours, on a screen drawn with the app's layout."""
    T = parse_tiles
    board = Board.from_sets(6, 20, [(0, 4, T("Y1 K1 R1 B1")), (2, 1, T("K8 K9 K10 J K12")),
                                    (3, 16, T("Y13 K13 R13")), (5, 10, T("B11 B12 B13"))])
    rack = T("K6 R7 B11 K10 R4 K5 Y13 Y3 R2 Y10 B13 R6 B3 Y1 J")
    rec = Recognizer(profile, synthetic_templates(profile))
    for width in (1200, 2340):
        read = rec.read(np.asarray(render(ScreenState(board, rack, active=None), profile, width)))
        assert read.board.cells == board.cells
        assert read.rack == counts_from_tiles(rack)
        assert sorted(tr.cell for tr in read.rack_tiles)[:3] == [(0, 0), (0, 1), (0, 2)]


def test_turn_ring(profile, templates):
    W, H = 2340, 1080
    rec = Recognizer(profile, templates)
    img = Image.new("RGB", (W, H), profile.ring_bg_rgb)
    assert rec.read(np.asarray(img)).active is None
    cx, cy, r = profile.avatars[2]
    cx, cy, r = cx * W, cy * H, r * H
    d = ImageDraw.Draw(img)
    for rr in range(int(1.06 * r), int(1.3 * r)):
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=(200, 205, 215))
    assert rec.read(np.asarray(img)).active == 2


SHOTS = os.environ.get("RUMMIKUB_SCREENSHOTS")


@pytest.mark.skipif(not SHOTS, reason="set RUMMIKUB_SCREENSHOTS to the folder with the app screenshots")
@pytest.mark.parametrize("scale", [1.0, 0.44])
def test_real_screenshots(labels, profile, templates, scale):
    rec = Recognizer(profile, templates)
    for name, entry in labels["shots"].items():
        path = os.path.join(SHOTS, name)
        if not os.path.exists(path):
            pytest.skip(f"{name} not in {SHOTS}")
        im = Image.open(path).convert("RGB")
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.BILINEAR)
        read = rec.read(np.asarray(im))
        got = {("board",) + c: t for c, t in read.board.cells.items()}
        got.update({("rack",) + tr.cell: tr.tile for tr in read.rack_tiles})
        assert got == shot_cells(entry), name
        assert read.active == entry["active"], name
        assert read.timer_seconds == entry["seconds"], name
        assert read.hand_sizes == entry["hand_sizes"], name
        assert read.pool_size == entry["pool"], name
        assert not read.warnings, name
