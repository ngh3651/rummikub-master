"""Synthetic game screens for testing the recogniser without the real app.

The look is deliberately generic (cream tiles with coloured numbers on a green
table, a wooden rack, player panels with a highlighted border for the player
to move, a timer bar). It is *not* a copy of any app; the real app is handled by a
profile + glyph templates calibrated from the user's own screenshots.

``degrade`` adds the defects of a real capture (resampling, blur, JPEG, brightness)
so the tests check that recognition does not depend on pixel-perfect input.
"""

from __future__ import annotations

import io
import random
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ...tiles import COLOR_NAMES, JOKER, color_of, value_of
from ..board import Board
from .profile import SYNTHETIC, ScreenProfile

BG = (22, 62, 42)
BOARD_BG = (28, 84, 54)
RACK_BG = (150, 102, 60)
OUTLINE = (120, 110, 90)
PANEL_BG = (45, 45, 50)
NAME_RGB = (150, 150, 155)
TIMER_BG = (60, 60, 60)


@dataclass
class ScreenState:
    board: Board
    rack: Sequence[int]                         # tile types in rack order
    active: Optional[int] = 0                   # seat whose turn it is
    timer: Optional[float] = 1.0                # fraction of the turn time left
    hand_sizes: list[int] = field(default_factory=lambda: [14, 14, 14, 14])
    names: list[str] = field(default_factory=lambda: ["나", "A", "B", "C"])


def _font(px: int):
    try:
        return ImageFont.load_default(size=max(px, 6))
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _box(profile_box, W, H):
    x0, y0, x1, y1 = profile_box
    return x0 * W, y0 * H, x1 * W, y1 * H


def draw_tile(d: ImageDraw.ImageDraw, x0: float, y0: float, w: float, h: float, tile: int,
              profile: ScreenProfile) -> None:
    r = max(2, int(0.12 * w))
    lw = max(1, int(0.04 * w))
    d.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=r, fill=profile.face_rgb, outline=OUTLINE, width=lw)
    cx, cy = x0 + w / 2, y0 + h * 0.45
    if tile == JOKER:
        rr = 0.3 * w
        ink = profile.ink["R"]
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=profile.ink["K"], width=max(2, int(0.07 * w)))
        e = 0.07 * w
        for dx in (-0.11 * w, 0.11 * w):
            d.ellipse([cx + dx - e, cy - 0.1 * w - e, cx + dx + e, cy - 0.1 * w + e], fill=ink)
        d.arc([cx - 0.18 * w, cy - 0.12 * w, cx + 0.18 * w, cy + 0.18 * w], 20, 160, fill=ink,
              width=max(2, int(0.06 * w)))
        return
    ink = profile.ink[COLOR_NAMES[color_of(tile)]]
    text = str(value_of(tile))
    font = _font(int(0.5 * h))
    d.text((cx, cy), text, fill=ink, font=font, anchor="mm", stroke_width=max(1, int(0.025 * h)),
           stroke_fill=ink)
    # the small dot below the number, as on real tiles
    e = 0.05 * w
    d.ellipse([cx - e, y0 + 0.8 * h - e, cx + e, y0 + 0.8 * h + e], fill=ink)


def cell_rect(profile: ScreenProfile, W: int, H: int, area: str, row: int, col: int):
    box, (rows, cols) = (profile.board, profile.board_grid) if area == "board" else (profile.rack, profile.rack_grid)
    x0, y0, x1, y1 = _box(box, W, H)
    cw, ch = (x1 - x0) / cols, (y1 - y0) / rows
    mx, my = 0.05 * cw, 0.05 * ch
    return x0 + col * cw + mx, y0 + row * ch + my, cw - 2 * mx, ch - 2 * my


def render(state: ScreenState, profile: ScreenProfile = SYNTHETIC, width: int = 1600) -> Image.Image:
    W = width
    H = int(round(W / profile.aspect))
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle(_box(profile.board, W, H), fill=BOARD_BG)
    d.rectangle(_box(profile.rack, W, H), fill=RACK_BG)
    for (r, c), t in state.board.cells.items():
        draw_tile(d, *cell_rect(profile, W, H, "board", r, c), t, profile)
    rows, cols = profile.rack_grid
    for i, t in enumerate(state.rack):
        draw_tile(d, *cell_rect(profile, W, H, "rack", i // cols, i % cols), t, profile)
    for seat, pb in enumerate(profile.panels):
        if seat >= len(state.hand_sizes):
            break
        x0, y0, x1, y1 = _box(pb, W, H)
        hl = state.active == seat
        d.rounded_rectangle([x0, y0, x1, y1], radius=int(0.1 * (y1 - y0)), fill=PANEL_BG,
                            outline=profile.highlight_rgb if hl else PANEL_BG, width=max(3, int(0.06 * (y1 - y0))))
        f = _font(int(0.3 * (y1 - y0)))
        d.text((x0 + 0.08 * (x1 - x0), (y0 + y1) / 2), state.names[seat], fill=NAME_RGB, font=f, anchor="lm")
        d.text((x1 - 0.1 * (x1 - x0), (y0 + y1) / 2), str(state.hand_sizes[seat]), fill=profile.count_rgb,
               font=_font(int(0.42 * (y1 - y0))), anchor="rm")
    if profile.timer is not None and state.timer is not None:
        x0, y0, x1, y1 = _box(profile.timer, W, H)
        d.rectangle([x0, y0, x1, y1], fill=TIMER_BG)
        if state.timer > 0:
            d.rectangle([x0, y0, x0 + (x1 - x0) * min(state.timer, 1.0), y1], fill=profile.timer_rgb)
    return img


def degrade(img: Image.Image, rng: random.Random, scale: float = 1.0) -> Image.Image:
    """Resample, blur, shift brightness and JPEG-compress like a real capture would."""
    out = img
    if scale != 1.0:
        out = out.resize((int(img.width * scale), int(img.height * scale)), Image.BILINEAR)
    out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.0, 0.8)))
    arr = np.asarray(out).astype(np.float32)
    arr = arr * rng.uniform(0.92, 1.06) + rng.uniform(-8, 8)
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=rng.randint(60, 90))
    buf.seek(0)
    return Image.open(buf).convert("RGB")
