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

from ...tiles import JOKER, NUM_TYPES, value_of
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
    located, _, _ = rec.locate(np.asarray(img)[:, :, :3], "rack")
    boxes = [b for b, _ in sorted(located, key=lambda bc: bc[1])]    # reading order: (row, col)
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
        for key in ("board", "rack"):
            located, _, _ = rec.locate(a, key)
            for b, c in located:
                cell = (key,) + c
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
                         timer_font: Optional[str] = None, extra_counts=(), extra_timer=()):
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
    counts = [(e[0], e[1]) for e in list(counts) + list(extra_counts)]
    timer = [(e[0], e[1]) for e in list(timer) + list(extra_timer)]
    report["count_digits"], report["timer_digits"] = len(counts), len(timer)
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


# ---------------------------------------------------------------------------- self-labelled digits

def _clean_by_class(examples, min_corr: float = 0.85):
    """Drop examples that do not look like the rest of their class (a wrong label) or that
    look more like another class. ``examples``: (digit, glyph)."""
    if not examples:
        return []
    labels = np.array([e[0] for e in examples])
    G = np.stack([e[1].ravel() for e in examples])
    means = {}
    for d in np.unique(labels):
        m = G[labels == d].mean(axis=0)
        for _ in range(2):                       # re-centre on the agreeing majority
            c = G[labels == d] @ (m / np.linalg.norm(m))
            if (c >= min_corr).any():
                m = G[labels == d][c >= min_corr].mean(axis=0)
        means[int(d)] = m / np.linalg.norm(m)
    keys = sorted(means)
    M = np.stack([means[k] for k in keys])
    keep = []
    for e, row in zip(examples, G @ M.T):
        own = row[keys.index(int(e[0]))]
        if own >= min_corr and own >= row.max() - 1e-9:
            keep.append(e)
    return keep


def digits_from_frames(frames, profile: ScreenProfile, templates: Templates):
    """Digit examples from a screen recording, labelled by the rules of the game instead of by hand.

    * pool: every tile is on the table, on a rack or in the pool, so pool = 106 - table - racks
      (frames where nothing is being dragged and at least two rack sizes were read);
    * seconds: within one turn the number counts down by one per second from the turn limit;
      the start time is fitted to the readings, so a few misread frames do not matter.

    ``frames``: iterable of (seconds since start, image). Returns ``(count_examples,
    timer_examples, report)`` with examples ``(digit, glyph, id)`` (``id`` = which number at which
    place, the same on every frame that shows it); examples that disagree with the rest of their
    digit are dropped.
    """
    rec = Recognizer(profile, templates)
    rows = []
    for t, img in frames:
        img = np.asarray(img)[:, :, :3]
        H, W = img.shape[:2]
        r = rec.read(img)
        tim = []
        if r.active is not None and profile.timer_mode == "avatar" and r.active < len(profile.avatars):
            cx, cy, rr = profile.avatars[r.active]
            cx, cy, rr = cx * W, cy * H, rr * H
            tim = rec.count_glyphs(img, ((cx - 0.6 * rr) / W, (cy - 0.45 * rr) / H, (cx + 0.6 * rr) / W,
                                         (cy + 0.45 * rr) / H), profile.timer_rgb)
        pool = rec.count_glyphs(img, profile.pool) if profile.pool is not None else []
        rows.append((t, r, pool, tim))
    total = 2 * NUM_TYPES            # 106: two copies of every tile type, jokers included
    labels = []
    for t, r, pool, _ in rows:
        # my rack is read twice, tile by tile and from my counter. While a drawn tile flies in
        # (or the deal runs) the two differ, and so would the label: skip those frames.
        mine = int(sum(r.rack))
        sizes = [mine] + [s for s in r.hand_sizes[1:] if s is not None]
        lab = total - sum(r.board.counts()) - sum(sizes)
        ok = (r.pool_size is not None and not r.dragging and len(sizes) >= 2 and 0 <= lab <= total
              and r.hand_sizes and r.hand_sizes[0] in (None, mine))
        labels.append(lab if ok and len(pool) == len(str(lab)) else None)
    counts = []
    for i, (t, r, pool, _) in enumerate(rows):
        # counters update a moment apart: a label must hold on a neighbouring frame too
        lab = labels[i]
        if lab is None or lab not in (labels[i - 1] if i else None, labels[i + 1] if i + 1 < len(rows) else None):
            continue
        counts += [(int(ch), g, ("pool", lab, k)) for k, (ch, g) in enumerate(zip(str(lab), pool))]
    timer = []
    segs: list[list] = []
    for row in rows:
        if not segs or row[1].active != segs[-1][0][1].active:
            segs.append([row])
        else:
            segs[-1].append(row)
    for seg in segs:
        if seg[0][1].active is None or len(seg) < 3:
            continue
        reads = [(t, r.timer_seconds) for t, r, _, _ in seg if r.timer_seconds is not None]
        if not reads:
            continue
        best = None
        for start in sorted({s for _, s in reads} | {30, 60, 90, 120}):
            for t0 in np.arange(seg[0][0] - 1.5, seg[0][0] + 0.01, 0.05):
                score = sum(1 for t, s in reads if s == start - int(np.floor(t - t0)))
                if best is None or score > best[0]:
                    best = (score, start, t0)
        score, start, t0 = best
        if score < 0.5 * len(reads):
            continue
        for t, _, _, tim in seg:
            lab = start - int(np.floor(t - t0))
            if lab >= 0 and len(tim) == len(str(lab)):
                timer += [(int(ch), g, ("timer", seg[0][1].active, lab, i))
                          for i, (ch, g) in enumerate(zip(str(lab), tim))]
    c_keep, t_keep = _clean_by_class(counts), _clean_by_class(timer)
    report = {"frames": len(rows), "count_labelled": len(counts), "count_kept": len(c_keep),
              "timer_labelled": len(timer), "timer_kept": len(t_keep),
              "count_digits": sorted({e[0] for e in c_keep}), "timer_digits": sorted({e[0] for e in t_keep})}
    return c_keep, t_keep, report
