"""Build glyph templates: from synthetic renders, or from labelled real screenshots.

For the real app the user sends a screenshot and types what is on the rack
(``"K1 R5 B13 J ..."`` in reading order). The rack tiles are found with the profile,
paired with the typed labels, and the ink of each number becomes its template
(averaged over colours and over several screenshots). Rack-size digits are labelled
the same way from the panels.
"""

from __future__ import annotations

import random
from typing import Iterable, Optional, Sequence

import numpy as np

from ...tiles import JOKER, value_of
from .profile import SYNTHETIC, ScreenProfile
from .recognize import GLYPH, GLYPH_W, Recognizer, Templates


def _label(t: int) -> str:
    return "J" if t == JOKER else str(value_of(t))


def templates_from_examples(examples: Iterable[tuple[str, np.ndarray]],
                            digits: Optional[Iterable[tuple[int, np.ndarray]]] = None) -> Templates:
    """``examples``: (label "1".."13"/"J", normalised glyph); ``digits``: (0..9, glyph)."""
    ex = list(examples)
    labels = [lab for lab, _ in ex]
    glyphs = np.stack([g.ravel() for _, g in ex])
    dl, dg = None, None
    if digits is not None:
        dx = list(digits)
        if dx:
            dl = [d for d, _ in dx]
            dg = np.stack([g.ravel() for _, g in dx])
    return Templates(labels, glyphs, dl, dg)


def examples_from_rack(img: np.ndarray, rack_labels: Sequence[int], profile: ScreenProfile,
                       base: Optional[Templates] = None) -> list[tuple[str, np.ndarray]]:
    """Pair the rack tiles found on a screenshot (reading order) with typed labels."""
    rec = Recognizer(profile, base or Templates(["1"], np.zeros((1, GLYPH * GLYPH_W))))
    boxes = rec.find_tiles(np.asarray(img)[:, :, :3], profile.rack, profile.rack_grid)
    boxes.sort(key=lambda b: (round((b[1] + b[3]) / 2 / max(1, b[3] - b[1])), b[0]))
    if len(boxes) != len(rack_labels):
        raise ValueError(f"found {len(boxes)} rack tiles but {len(rack_labels)} labels were given")
    out = []
    for b, t in zip(boxes, rack_labels):
        g, _ = rec.glyph_of(np.asarray(img)[b[1]:b[3], b[0]:b[2], :3])
        if g is not None:
            out.append((_label(t), g))
    return out


_SYNTH_CACHE: dict = {}


def synthetic_templates(profile: ScreenProfile = SYNTHETIC) -> Templates:
    """Templates for the synthetic renderer (rendered once, then cached)."""
    if profile.name in _SYNTH_CACHE:
        return _SYNTH_CACHE[profile.name]
    from PIL import Image, ImageDraw

    from ..board import Board
    from .recognize import _normalise
    from .render import PANEL_BG, ScreenState, _font, degrade, render

    tiles = [v - 1 for v in range(1, 14)] + [JOKER]              # black 1..13 + joker
    tiles += [26 + v - 1 for v in range(1, 14)]                    # blue 1..13
    rows, cols = profile.board_grid
    examples = []
    rng = random.Random(1234)
    for width in (900, 1600, 2200):
        for start in range(0, len(tiles), profile.rack_grid[1]):
            chunk = tiles[start:start + profile.rack_grid[1]]
            clean = render(ScreenState(Board(rows, cols), chunk, active=None), profile, width)
            examples += examples_from_rack(np.asarray(clean), chunk, profile)
            for _ in range(2):  # captures are never pixel-perfect: learn from degraded copies too
                examples += examples_from_rack(np.asarray(degrade(clean, rng)), chunk, profile)
    digits = []
    for px in (10, 14, 18, 24, 30, 40, 52):
        for d in range(10):
            im = Image.new("RGB", (2 * px, 2 * px), PANEL_BG)
            ImageDraw.Draw(im).text((px, px), str(d), fill=profile.count_rgb, font=_font(px), anchor="mm")
            w = 255.0 - np.abs(np.asarray(im).astype(np.int16) - np.array(profile.count_rgb)).max(axis=2)
            bg, peak = float(np.median(w)), float(w.max())
            g = _normalise(np.clip((w - bg) / (peak - bg), 0, 1))
            if g is not None:
                digits.append((d, g))
    t = templates_from_examples(examples, digits)
    _SYNTH_CACHE[profile.name] = t
    return t
