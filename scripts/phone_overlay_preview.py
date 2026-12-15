"""See on a PC what the phone overlay app would draw over the game.

Feeds screenshots or the frames of a screen recording to the same Python code the
Android app runs (``rummikub.coach.mobile.PhoneCoach``), one frame at a time, and saves
the frames with the returned overlay drawn on top (pick-up box, drop box, arrow, button,
status line).

    ffmpeg -i game.mp4 -vf fps=4,scale=1170:-1 frames/%04d.png
    python scripts/phone_overlay_preview.py --frames frames --fps 4 --players 2 --out preview
    python scripts/phone_overlay_preview.py --shots shot1.png shot2.png --players 4 --out preview

``--save guide`` (default) keeps only frames where something is shown on my turn
(a drag, the draw button, the check button), first frame of each new step; ``--save all``
keeps every frame. ``--log`` writes the JSON of every frame (one line each).

Screenshots and recordings show other players' names: keep them and the previews out of
the repository.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rummikub.coach.mobile import PhoneCoach  # noqa: E402

COLORS = {"src": (255, 214, 0), "dst": (0, 229, 255), "arrow": (255, 255, 255), "draw": (255, 140, 0),
          "confirm": (60, 220, 100), "tile": (255, 0, 255)}


class PlayMost:
    """Wraps the AI so that its biggest candidate play always wins (and drawing never does):
    only for looking at the drag guidance on a recording where the AI would draw."""

    def __init__(self, agent):
        self.agent = agent

    def evaluate(self, obs):
        return [(-1.0 if play is None else sum(play) + v, play) for v, play in self.agent.evaluate(obs)]

    def __getattr__(self, name):
        return getattr(self.agent, name)


def _font(px: int):
    for name in ("malgun.ttf", "AppleSDGothicNeo.ttc", "NanumGothic.ttf", "NotoSansCJK-Regular.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"):
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=px)
    except TypeError:
        return ImageFont.load_default()


def _px(box, W, H):
    return [box[0] * W, box[1] * H, box[2] * W, box[3] * H]


def draw_overlay(img: Image.Image, ov: dict) -> Image.Image:
    """The overlay JSON drawn the way the app draws it (roughly)."""
    out = img.convert("RGB").copy()
    W, H = out.size
    d = ImageDraw.Draw(out, "RGBA")
    lw = max(2, W // 300)
    for t in ov.get("tiles") or []:
        d.rectangle(_px(t[:4], W, H), outline=COLORS["tile"] + (200,), width=1)
        d.text((t[0] * W + 2, t[1] * H + 1), t[4], fill=COLORS["tile"], font=_font(max(10, H // 60)))
    st = ov.get("step")
    if st:
        s, e = _px(st["src"], W, H), _px(st["dst"], W, H)
        d.rounded_rectangle(s, radius=lw * 3, outline=COLORS["src"], width=2 * lw)
        if st["dst_exact"]:
            d.rounded_rectangle(e, radius=lw * 3, outline=COLORS["dst"], width=2 * lw)
        else:   # a guessed spot: a bigger, fainter area
            g = (e[2] - e[0]) * 0.6
            d.rounded_rectangle([e[0] - g, e[1] - g, e[2] + g, e[3] + g], radius=lw * 4,
                                outline=COLORS["dst"] + (160,), width=lw)
        a = ((s[0] + s[2]) / 2, (s[1] + s[3]) / 2)
        b = ((e[0] + e[2]) / 2, (e[1] + e[3]) / 2)
        d.line([a, b], fill=COLORS["arrow"], width=lw)
        v = np.subtract(b, a)
        n = float(np.hypot(*v)) or 1.0
        u, p = v / n, np.array([-v[1], v[0]]) / n
        tip = np.array(b)
        size = 6 * lw
        d.polygon([tuple(tip), tuple(tip - size * u + 0.6 * size * p), tuple(tip - size * u - 0.6 * size * p)],
                  fill=COLORS["arrow"])
    btn = ov.get("button")
    if btn:
        d.rounded_rectangle(_px(btn["box"], W, H), radius=lw * 4, outline=COLORS[btn["kind"]], width=3 * lw)
    # the texts go on a band under the frame, so they hide nothing
    lines = [f"[{ov['state']}] {ov['status']}  ({ov['ms']} ms)"]
    if st:
        lines.append(f"{st['index'] + 1}/{st['total']} {st['text']}" + ("" if st["dst_exact"] else "  (놓을 곳은 어림)"))
    if btn:
        lines.append(btn["text"])
    if ov.get("message"):
        lines.append("» " + ov["message"])
    f = _font(max(12, H // 30))
    step = f.size + 8 if hasattr(f, "size") else 20
    band = Image.new("RGB", (W, H + step * len(lines) + 8), (0, 0, 0))
    band.paste(out, (0, 0))
    db = ImageDraw.Draw(band)
    for i, line in enumerate(lines):
        db.text((8, H + 4 + i * step), line, fill=(255, 255, 255), font=f)
    return band


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--frames", help="folder of frames (sorted by name)")
    src.add_argument("--shots", nargs="+", help="screenshots; each is fed --repeat times")
    ap.add_argument("--fps", type=float, default=4, help="frames per second of --frames")
    ap.add_argument("--repeat", type=int, default=3, help="frames per screenshot (the coach waits for steady reads)")
    ap.add_argument("--players", type=int, default=2)
    ap.add_argument("--turn-seconds", type=float, default=60)
    ap.add_argument("--melded", action="store_true", help="I made my initial meld before the first frame")
    ap.add_argument("--width", type=int, default=1170, help="scale frames to this width first (the app does too)")
    ap.add_argument("--debug", action="store_true", help="also outline every tile read")
    ap.add_argument("--prefer-play", action="store_true",
                    help="advise the biggest play instead of the AI's choice (to see drag guidance;"
                         " the win %% in the summary is then meaningless)")
    ap.add_argument("--save", choices=["guide", "all", "none"], default="guide")
    ap.add_argument("--out", default="overlay_preview")
    ap.add_argument("--log", help="write every frame's JSON here (one line each)")
    args = ap.parse_args()

    coach = PhoneCoach(players=args.players, turn_seconds=args.turn_seconds, melded=args.melded, debug=args.debug)
    if args.prefer_play:
        coach.session.agent = PlayMost(coach.session.agent)
    if args.frames:
        paths = sorted(glob.glob(os.path.join(args.frames, "*.png")) + glob.glob(os.path.join(args.frames, "*.jpg")))
        feed = [(p, i / args.fps) for i, p in enumerate(paths)]
    else:
        feed = [(p, 0.0) for p in args.shots for _ in range(args.repeat)]
        feed = [(p, 0.25 * i) for i, (p, _) in enumerate(feed)]
    os.makedirs(args.out, exist_ok=True)
    log = open(args.log, "w", encoding="utf-8") if args.log else None
    times, last_key, saved = [], None, 0
    for path, t in feed:
        img = Image.open(path).convert("RGB")
        if args.width and img.width != args.width:
            img = img.resize((args.width, round(img.height * args.width / img.width)), Image.BILINEAR)
        ov = json.loads(coach.feed(np.asarray(img).tobytes(), img.width, img.height, t=t))
        times.append(ov["ms"])
        if log:
            log.write(json.dumps({"frame": os.path.basename(path), "t": t, **ov}, ensure_ascii=False) + "\n")
        key = (ov["state"], ov["step"] and (ov["step"]["index"], ov["step"]["text"]), ov["button"] and ov["button"]["kind"])
        if key != last_key:
            step = f" · {ov['step']['index'] + 1}/{ov['step']['total']} {ov['step']['text']}" if ov["step"] else ""
            print(f"{t:7.2f}s {os.path.basename(path)} [{ov['state']}] {ov['status']}{step}"
                  + (f"  » {ov['message']}" if ov["message"] else ""))
        keep = args.save == "all" or (args.save == "guide" and key != last_key
                                      and ov["state"] in ("guiding", "draw", "done"))
        if keep:
            name = f"{saved:03d}_{ov['state']}_{os.path.splitext(os.path.basename(path))[0]}.jpg"
            draw_overlay(img, ov).save(os.path.join(args.out, name), quality=85)
            saved += 1
        last_key = key
    if log:
        log.close()
    if times:
        ts = sorted(times)
        print(f"{len(times)} frames: median {statistics.median(ts):.0f} ms, p90 {ts[int(0.9 * (len(ts) - 1))]} ms,"
              f" max {ts[-1]} ms; {saved} previews in {args.out}")


if __name__ == "__main__":
    main()
