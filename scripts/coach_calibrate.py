"""Make glyph templates for the real app from your own screenshots.

1. Take a few screenshots of the game (phone screenshot or scrcpy, same resolution).
2. For each one, type the rack tiles in reading order (top row left to right, then
   the bottom row): K = black, R = red, B = blue, Y = yellow/orange, J = joker.
3. Optionally give the rack-size numbers shown in the player panels (seat order).

    python scripts/coach_calibrate.py --profile my_phone.json \\
        --shot s1.png --rack "K1 R5 B13 J Y7 ..." --sizes 14,9 \\
        --shot s2.png --rack "..." --out my_phone_templates.npz

For the official app use ``scripts/coach_real_app.py`` (labels by grid cell, leave-one-out
accuracy); the profile and templates it made are in ``profiles/``.

``--init-profile my_phone.json`` writes a starting profile (the synthetic layout) to
edit: the boxes are fractions of the screen width/height.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rummikub.coach.vision.calibrate import examples_from_rack, templates_from_examples  # noqa: E402
from rummikub.coach.vision.profile import SYNTHETIC, ScreenProfile  # noqa: E402
from rummikub.coach.vision.recognize import GLYPH, GLYPH_W, Recognizer, Templates  # noqa: E402
from rummikub.tiles import parse_tiles  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-profile")
    ap.add_argument("--profile")
    ap.add_argument("--shot", action="append", default=[])
    ap.add_argument("--rack", action="append", default=[])
    ap.add_argument("--sizes", action="append", default=[])
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.init_profile:
        with open(args.init_profile, "w", encoding="utf-8") as f:
            f.write(SYNTHETIC.to_json())
        print(f"wrote {args.init_profile}; edit the boxes to match your screen")
        return
    if not (args.profile and args.shot and args.out) or len(args.shot) != len(args.rack):
        ap.error("need --profile, --out and one --rack per --shot")
    with open(args.profile, encoding="utf-8") as f:
        profile = ScreenProfile.from_json(f.read())
    examples, digits = [], []
    blank = Recognizer(profile, Templates(["1"], np.zeros((1, GLYPH * GLYPH_W))))
    for i, (shot, rack) in enumerate(zip(args.shot, args.rack)):
        img = np.asarray(Image.open(shot).convert("RGB"))
        ex = examples_from_rack(img, parse_tiles(rack), profile)
        examples += ex
        print(f"{shot}: {len(ex)} rack tiles labelled")
        if i < len(args.sizes):
            sizes = [s.strip() for s in args.sizes[i].split(",")]
            for seat, s in enumerate(sizes):
                gl = blank.count_glyphs(img, blank.count_box(profile.panels[seat]))
                if len(gl) != len(s):
                    print(f"  seat {seat}: found {len(gl)} digits for '{s}', skipped")
                    continue
                digits += [(int(ch), g) for ch, g in zip(s, gl)]
    t = templates_from_examples(examples, digits or None)
    missing = sorted((set(str(v) for v in range(1, 14)) | {"J"}) - set(t.labels), key=lambda x: (len(x), x))
    t.save(args.out)
    print(f"saved {len(t.labels)} glyphs to {args.out}" + (f"; still missing: {missing}" if missing else ""))


if __name__ == "__main__":
    main()
