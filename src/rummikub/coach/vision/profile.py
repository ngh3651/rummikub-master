"""Where things are on the screen, and what they look like.

Everything app-specific lives in a ``ScreenProfile`` (JSON), so the recogniser does
not hard-code any layout. Coordinates are fractions of the screen width/height, so
one profile works at any mirroring resolution with the same aspect ratio.

``SYNTHETIC`` describes the test screens drawn by ``render.py``. Profiles for the
real app live in ``profiles/`` and are made from the user's screenshots
(``scripts/coach_calibrate.py``).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Optional

__all__ = ["ScreenProfile", "SYNTHETIC", "load_profile"]

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 as fractions of the screen
RGB = tuple[int, int, int]


@dataclass
class ScreenProfile:
    name: str
    aspect: float                               # width / height of the screen
    board: Box                                  # area holding the table grid
    board_grid: tuple[int, int]                 # rows, cols of tile cells
    rack: Box
    rack_grid: tuple[int, int]
    tile_aspect: float = 0.72                   # tile width / height
    face_rgb: RGB = (244, 235, 208)             # tile face colour
    face_tol: int = 40                          # max per-channel distance to count as face
    ink: dict[str, RGB] = field(default_factory=lambda: {
        "K": (30, 30, 30), "R": (210, 30, 40), "B": (30, 90, 215), "Y": (225, 135, 0)})
    panels: list[Box] = field(default_factory=list)   # one per seat, seat 0 = me
    highlight_rgb: RGB = (255, 215, 0)          # border of the player whose turn it is
    highlight_min_frac: float = 0.04
    count_rgb: RGB = (255, 255, 255)            # rack-size digits inside a panel
    count_area: Box = (0.45, 0.0, 1.0, 1.0)     # where in the panel the digits are (panel fractions)
    timer: Optional[Box] = None
    timer_rgb: RGB = (80, 200, 120)
    templates: Optional[str] = None             # path to glyph templates (.npz), None = synthetic
    # --- tiles ---------------------------------------------------------------------------
    detect: str = "components"                  # "components": blobs of face colour; "grid": test every cell
    face_mode: str = "rgb"                      # "rgb": close to face_rgb; "neutral": bright and grey (shaded tiles)
    face_min_brightness: int = 140              # neutral mode
    face_max_sat: int = 40                      # neutral mode
    ink_min_sat: int = 80                       # neutral mode: coloured ink is at least this saturated
    ink_max_brightness: int = 110               # neutral mode: black ink is at most this bright
    glyph_band: tuple[float, float] = (0.0, 0.72)   # vertical part of a tile holding the number
    presence_band: tuple[float, float] = (0.62, 0.8)  # grid mode: tile face visible here (below the number)
    # --- whose turn / timer -----------------------------------------------------------------
    turn_mode: str = "highlight"                # "highlight": coloured panel border; "ring": ring around avatar
    avatars: list[tuple[float, float, float]] = field(default_factory=list)  # (cx/W, cy/H, r/H) per seat
    ring_band: tuple[float, float] = (1.09, 1.27)     # ring radii relative to the avatar radius
    ring_angles: tuple[float, float] = (100.0, 230.0)  # degrees, counter-clockwise from 3 o'clock
    ring_bg_rgb: RGB = (15, 45, 100)            # what the ring area looks like when there is no ring
    ring_bg_tol: int = 35
    ring_min_frac: float = 0.5
    timer_mode: str = "bar"                     # "bar": filled fraction; "avatar": seconds inside the avatar
    pool: Optional[Box] = None                  # digits of the number of tiles left to draw
    # --- lattices that move (detect="lattice") ---------------------------------------------
    # The app zooms the table (bigger tiles when there are few players / few tiles) and
    # widens the rack when it fills up. The table lattice is then found on every frame from
    # the tiles themselves; only the shape of a cell relative to a tile is fixed.
    lattice_ratio: tuple[float, float] = (0.7311, 1.1123)  # table cell pitch (x, y) / tile height
    tile_ratio: float = 0.70                    # tile width / tile height
    rack_area: Optional[Box] = None             # widest the rack gets (lattice mode)
    rack_pitch: float = 0.0                     # rack column pitch / screen width (lattice mode)
    # --- buttons the phone overlay points at (optional) -------------------------------------
    draw_button: Optional[Box] = None           # draw a tile ("+", shows the pool count)
    confirm_button: Optional[Box] = None        # end the turn (appears once tiles were moved)
    notes: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, text: str) -> "ScreenProfile":
        d = json.loads(text)
        for k in ("board", "rack", "timer", "board_grid", "rack_grid", "face_rgb", "highlight_rgb",
                  "count_rgb", "count_area", "timer_rgb", "glyph_band", "presence_band", "ring_band",
                  "ring_angles", "ring_bg_rgb", "pool", "lattice_ratio", "rack_area", "draw_button",
                  "confirm_button"):
            if d.get(k) is not None:
                d[k] = tuple(d[k])
        d["panels"] = [tuple(p) for p in d.get("panels", [])]
        d["avatars"] = [tuple(a) for a in d.get("avatars", [])]
        d["ink"] = {k: tuple(v) for k, v in d.get("ink", {}).items()}
        return cls(**d)


SYNTHETIC = ScreenProfile(
    name="synthetic",
    aspect=20 / 9,
    board=(0.02, 0.12, 0.98, 0.69),
    board_grid=(6, 24),
    rack=(0.14, 0.72, 0.86, 0.97),
    rack_grid=(2, 18),
    panels=[(0.01, 0.72, 0.12, 0.86), (0.04, 0.01, 0.22, 0.11), (0.41, 0.01, 0.59, 0.11), (0.78, 0.01, 0.96, 0.11)],
    timer=(0.14, 0.685, 0.86, 0.705),
)


def load_profile(path: str) -> ScreenProfile:
    with open(path, encoding="utf-8") as f:
        return ScreenProfile.from_json(f.read())
