"""Calibrate and test the screen reader on labelled screenshots of the real app.

The labels file (``tests/data/real_app_labels.json``) says what is on each screenshot:
rack and table tiles by grid cell, whose turn it is, the seconds left, every rack
size and the pool size. The screenshots themselves stay out of the repository.

    # leave-one-out accuracy + a full read of every screenshot
    python scripts/coach_real_app.py --shots DIR

    # also write the glyph templates the live coach loads
    python scripts/coach_real_app.py --shots DIR --out profiles/rummikub_app_templates.npz

    # add digits from a screen recording (frames: ffmpeg -i game.mp4 -vf fps=2 frames/%04d.png),
    # labelled by the game itself: pool = 106 - table - racks, seconds count down by one
    python scripts/coach_real_app.py --shots DIR --frames frames --fps 2 --out ...

Leave-one-out: every tile is read with templates built from all *other* tiles (every
copy of the same tile - on another screenshot or downscaled - is left out too), at the
full resolution and at lower mirroring resolutions.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

from rummikub.coach.vision.calibrate import (  # noqa: E402
    digits_from_frames, examples_from_shot, shot_cells, templates_from_shots)
from rummikub.coach.vision.profile import load_profile  # noqa: E402
from rummikub.coach.vision.recognize import Recognizer  # noqa: E402
from rummikub.tiles import format_tile as tile_str  # noqa: E402

FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"


def leave_one_out(examples) -> tuple[int, int, list]:
    labels = [lab for lab, _, _ in examples]
    G = np.stack([g.ravel() for _, g, _ in examples])
    ids = [i for _, _, i in examples]
    ok, errors = 0, []
    for k, (lab, g, ident) in enumerate(examples):
        s = G @ g.ravel()
        s[[j for j, i in enumerate(ids) if i == ident]] = -9
        pred = labels[int(np.argmax(s))]
        if pred == lab:
            ok += 1
        else:
            errors.append((ident, lab, pred))
    return ok, len(examples), errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=os.path.join(ROOT, "tests", "data", "real_app_labels.json"))
    ap.add_argument("--shots", required=True, help="folder with the screenshots named in the labels file")
    ap.add_argument("--out", help="write glyph templates here")
    ap.add_argument("--font", default=FONT if os.path.exists(FONT) else None,
                    help="system font for digits not seen on any screenshot yet")
    ap.add_argument("--frames", help="folder of frames from a screen recording (self-labelled digits)")
    ap.add_argument("--fps", type=float, default=2.0, help="frame rate the frames were extracted at")
    args = ap.parse_args()

    with open(args.labels, encoding="utf-8") as f:
        labels = json.load(f)
    profile = load_profile(os.path.join(ROOT, labels["profile"]))
    shots = [(np.asarray(Image.open(os.path.join(args.shots, name)).convert("RGB")), entry)
             for name, entry in labels["shots"].items()]

    # ---- leave-one-out
    tiles, counts, timer = [], [], []
    for img, entry in shots:
        t, c, s, problems = examples_from_shot(img, entry, profile)
        tiles += t
        counts += c
        timer += s
        for p in problems:
            print("  !", p)
    extra_c, extra_t = [], []
    if args.frames:
        first, _ = templates_from_shots(shots, profile, count_font=args.font, timer_font=args.font)
        names = sorted(n for n in os.listdir(args.frames) if n.lower().endswith(".png"))
        frames = ((i / args.fps, np.asarray(Image.open(os.path.join(args.frames, n)).convert("RGB")))
                  for i, n in enumerate(names))
        extra_c, extra_t, rep = digits_from_frames(frames, profile, first)
        print("recording:", rep)
        counts += extra_c
        timer += extra_t
    for name, ex in (("tiles", tiles), ("rack-size digits", counts), ("seconds digits", timer)):
        ok, n, errors = leave_one_out(ex)
        print(f"leave-one-out {name}: {ok}/{n} ({100 * ok / max(1, n):.1f}%)")
        seen = {}
        for ident, lab, pred in errors:
            seen.setdefault((lab, pred), []).append(ident)
        for (lab, pred), ids in seen.items():
            single = sum(1 for e in ex if e[0] == lab and e[2] not in ids) == 0
            print(f"    {lab} read as {pred} x{len(ids)}" + ("  (only example of this label)" if single else ""))

    # ---- full read with templates from every screenshot
    templates, report = templates_from_shots(shots, profile, count_font=args.font, timer_font=args.font,
                                             extra_counts=extra_c, extra_timer=extra_t)
    print("templates:", {k: v for k, v in report.items() if k != "problems"})
    rec = Recognizer(profile, templates)
    total_bad = 0
    for (img, entry), name in zip(shots, labels["shots"]):
        for scale in (1.0, 0.5, 0.35):
            im = Image.fromarray(img)
            if scale != 1.0:
                im = im.resize((round(im.width * scale), round(im.height * scale)), Image.BILINEAR)
            read = rec.read(np.asarray(im))
            got = {("board",) + c: t for c, t in read.board.cells.items()}
            got.update({("rack",) + tr.cell: tr.tile for tr in read.rack_tiles})
            want = shot_cells(entry)
            bad = [f"{k}: {tile_str(v)} read as {tile_str(got[k]) if k in got else '-'}"
                   for k, v in want.items() if got.get(k) != v]
            bad += [f"{k}: extra {tile_str(v)}" for k, v in got.items() if k not in want]
            for key, val in (("active", read.active), ("seconds", read.timer_seconds),
                             ("hand_sizes", read.hand_sizes), ("pool", read.pool_size)):
                if key in entry and entry[key] != val:
                    bad.append(f"{key}: {entry[key]} read as {val}")
            total_bad += len(bad)
            status = "ok" if not bad else "; ".join(bad)
            print(f"{name} @ {im.width}px: {len(want)} tiles, turn {read.active}, {read.timer_seconds}s, "
                  f"sizes {read.hand_sizes}, pool {read.pool_size} -> {status}")
            for w in read.warnings:
                print("    warning:", w)
    if args.out:
        templates.save(args.out)
        print(f"saved {len(templates.labels)} tile glyphs + digits to {args.out}")
    sys.exit(1 if total_bad else 0)


if __name__ == "__main__":
    main()
