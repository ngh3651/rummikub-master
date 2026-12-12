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


# ---------------------------------------------------------------------------- real screenshots

def shot_cells(entry: dict) -> dict[tuple[str, int, int], int]:
    """Labelled tiles of one screenshot: ``{("rack"|"board", row, col): tile}``.

    ``entry["rack"]`` maps a rack row to the tiles from its first cell on;
    ``entry["board"]`` maps a board row to ``{first col: tiles}`` (one entry per set).
    """
    from ...tiles import parse_tiles

    out = {}
    for r, s in entry.get("rack", {}).items():
        for c, t in enumerate(parse_tiles(s)):
            out[("rack", int(r), c)] = t
    for r, sets in entry.get("board", {}).items():
        for c0, s in sets.items():
            for i, t in enumerate(parse_tiles(s)):
                out[("board", int(r), int(c0) + i)] = t
    return out


def examples_from_shot(img: np.ndarray, entry: dict, profile: ScreenProfile, scales=(1.0, 0.6, 0.4)):
    """Glyph examples from one labelled screenshot, also at lower capture resolutions.

    Returns ``(tiles, counts, timer, problems)``: tile examples ``(label, glyph, id)``,
    rack-size / pool digits ``(digit, glyph, id)``, seconds digits ``(digit, glyph, id)``
    and a list of things that did not line up with the labels. ``id`` names what was
    seen (place and label), so a leave-one-out test can drop every copy of one tile,
    including the same tile on another screenshot and the downscaled copies.
    """
    from PIL import Image

    want = shot_cells(entry)
    tiles, counts, timer, problems = [], [], [], []
    base = Image.fromarray(np.asarray(img)[:, :, :3])
    for scale in scales:
        im = base if scale == 1.0 else base.resize((round(base.width * scale), round(base.height * scale)),
                                                   Image.BILINEAR)
        a = np.asarray(im)
        H, W = a.shape[:2]
        rec = Recognizer(profile, Templates(["1"], np.zeros((1, GLYPH * GLYPH_W))))
        seen = set()
        for key, area, grid in (("board", profile.board, profile.board_grid), ("rack", profile.rack, profile.rack_grid)):
            for b in rec.find_tiles(a, area, grid):
                cell = (key,) + rec._cell(b, area, grid, W, H)
                if cell not in want:
                    problems.append(f"x{scale}: tile found at unlabelled {cell}")
                    continue
                seen.add(cell)
                g, _ = rec.glyph_of(a[b[1]:b[3], b[0]:b[2]])
                if g is not None:
                    tiles.append((_label(want[cell]), g, cell + (want[cell],)))
        problems += [f"x{scale}: labelled {c} not found" for c in sorted(set(want) - seen)]
        numbers = [(rec.count_box(pb), n, False, f"seat{i}")
                   for i, (pb, n) in enumerate(zip(profile.panels, entry.get("hand_sizes", [])))]
        if profile.pool is not None and entry.get("pool") is not None:
            numbers.append((profile.pool, entry["pool"], False, "pool"))
        seat = entry.get("active")
        if profile.timer_mode == "avatar" and seat is not None and entry.get("seconds") is not None:
            cx, cy, r = profile.avatars[seat]
            cx, cy, r = cx * W, cy * H, r * H
            numbers.append((((cx - 0.6 * r) / W, (cy - 0.45 * r) / H, (cx + 0.6 * r) / W, (cy + 0.45 * r) / H),
                            entry["seconds"], True, f"timer{seat}"))
        for box, n, is_timer, where in numbers:
            gl = rec.count_glyphs(a, box, profile.timer_rgb if is_timer else None)
            if len(gl) != len(str(n)):
                problems.append(f"x{scale}: {len(gl)} digits found for {n}")
                continue
            (timer if is_timer else counts).extend(
                (int(ch), g, (where, i, n)) for i, (ch, g) in enumerate(zip(str(n), gl)))
    return tiles, counts, timer, problems


def font_digits(font_path: str, sizes=(14, 20, 28, 40), missing: Optional[Iterable[int]] = None):
    """Digits drawn with a system font: a stand-in for digits not seen on a screenshot yet."""
    from PIL import Image, ImageDraw, ImageFont

    from .recognize import _normalise

    out = []
    for d in (range(10) if missing is None else missing):
        for px in sizes:
            font = ImageFont.truetype(font_path, px)
            im = Image.new("L", (2 * px, 2 * px), 0)
            ImageDraw.Draw(im).text((px, px), str(d), fill=255, font=font, anchor="mm")
            g = _normalise(np.asarray(im, dtype=np.float32) / 255.0)
            if g is not None:
                out.append((d, g))
    return out


def templates_from_shots(shots, profile: ScreenProfile, count_font: Optional[str] = None,
                         timer_font: Optional[str] = None):
    """Templates for a real app from labelled screenshots ``[(img, entry), ...]``.

    Digits that never appeared on a screenshot are filled in from a similar system font
    (only those digits, so real examples decide everything else). Returns
    ``(templates, report)``.
    """
    tiles, counts, timer, problems = [], [], [], []
    for img, entry in shots:
        t, c, s, p = examples_from_shot(img, entry, profile)
        tiles += t
        counts += c
        timer += s
        problems += p
    report = {"tiles": len(tiles), "count_digits": len(counts), "timer_digits": len(timer), "problems": problems}
    tiles = [(lab, g) for lab, g, _ in tiles]
    counts = [(d, g) for d, g, _ in counts]
    timer = [(d, g) for d, g, _ in timer]
    for name, bank, font in (("count", counts, count_font), ("timer", timer, timer_font)):
        miss = sorted(set(range(10)) - {d for d, _ in bank})
        report[f"{name}_missing"] = miss
        if miss and font:
            bank += font_digits(font, missing=miss)
            report[f"{name}_from_font"] = miss
    t = templates_from_examples(tiles, counts or None)
    if timer:
        t.timer_labels = [d for d, _ in timer]
        t.timer_digits = np.stack([g.ravel() for _, g in timer])
    report["tile_labels_missing"] = sorted((set(str(v) for v in range(1, 14)) | {"J"}) - set(t.labels),
                                           key=lambda x: (len(x), x))
    return t, report
