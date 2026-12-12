"""Where things are on the screen, and what they look like.

Everything app-specific lives in a ``ScreenProfile`` (JSON), so the recogniser does
not hard-code any layout. Coordinates are fractions of the screen width/height, so
one profile works at any mirroring resolution with the same aspect ratio.

``SYNTHETIC`` describes the test screens drawn by ``render.py``. A profile for the
real app is made from a few of the user's screenshots (``scripts/coach_calibrate.py``).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Optional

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

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, text: str) -> "ScreenProfile":
        d = json.loads(text)
        for k in ("board", "rack", "timer", "board_grid", "rack_grid", "face_rgb", "highlight_rgb",
                  "count_rgb", "count_area", "timer_rgb"):
            if d.get(k) is not None:
                d[k] = tuple(d[k])
        d["panels"] = [tuple(p) for p in d.get("panels", [])]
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
