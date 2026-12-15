"""Read a game screen: table grid, my rack, whose turn it is, the timer, rack sizes.

Pipeline (classical CV, CPU, a few tens of milliseconds per frame):

1. **Tiles**: pixels close to the tile-face colour, holes filled (the printed number
   makes a hole), connected components. Blobs wider than one tile (tiles touching
   in a set) are cut at the expected tile pitch. Apps that keep tiles on a fixed
   lattice (the official app) use ``detect="grid"`` instead: every cell is tested for
   a tile face just below where the number is printed, which also works when tiles
   touch or overlap (the two rack rows do).
2. **Number / joker**: the ink inside a tile is cropped, normalised to 24x24 and
   compared with glyph templates (normalised correlation). The top candidates and
   scores are kept so rule-based correction can revisit doubtful tiles.
3. **Colour**: mean colour of the ink pixels, nearest of the four ink colours.
4. **Grid**: tile centres snap to the profile's board grid -> ``Board``.
5. **Turn / timer / rack sizes**: highlight pixels in each seat's panel (or the ring
   drawn around the avatar of the player to move), filled fraction of the timer bar
   (or the seconds printed on that avatar), digits in each panel.

A small CNN can replace step 2 later (the interface - candidates with scores - is
the same); with mirrored screens, templates are usually already near perfect.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# scipy.ndimage / Pillow on a PC, the same operations in plain numpy on the phone (ndi.py)
from .ndi import ndimage, resize_box

from ...tiles import COLOR_NAMES, JOKER, NUM_TYPES, Counts, tile_type
from ..board import Board, Cell
from .profile import ScreenProfile

GLYPH = 24
GLYPH_W = 36
LABELS = [str(v) for v in range(1, 14)] + ["J"]


@dataclass
class TileRead:
    tile: int
    box: tuple[int, int, int, int]              # x0, y0, x1, y1 in pixels
    candidates: list[tuple[int, float]]         # (tile type, score), best first
    cell: Optional[Cell] = None

    @property
    def confidence(self) -> float:
        if len(self.candidates) < 2:
            return 1.0
        return self.candidates[0][1] - self.candidates[1][1]


@dataclass
class ScreenRead:
    board: Board
    rack: Counts
    board_tiles: list[TileRead]
    rack_tiles: list[TileRead]
    active: Optional[int]
    timer: Optional[float]
    hand_sizes: list[Optional[int]]
    warnings: list[str] = field(default_factory=list)
    timer_seconds: Optional[int] = None         # seconds shown on screen, when the app prints them
    pool_size: Optional[int] = None             # tiles left to draw, when the app shows it
    dragging: bool = False                      # a tile off the table lattice: someone is moving it


@dataclass
class BoardGeometry:
    """Where the table cells are on screen (pixels), so a cell can be pointed at even when it
    is empty (the phone overlay draws "drop it here" boxes from this)."""

    x0: float                                   # left / top of the tile in cell (0, 0)
    y0: float
    px: float                                   # cell pitch
    py: float
    tw: float                                   # tile size
    th: float
    rows: int
    cols: int
    exact: bool = True                          # False: guessed, no tile seen on the table yet

    def cell_box(self, cell: Cell) -> tuple[float, float, float, float]:
        r, c = cell
        if not self.exact:                      # a guess: keep it on the table area
            r, c = min(max(r, 0), self.rows - 1), min(max(c, 0), self.cols - 1)
        x, y = self.x0 + c * self.px, self.y0 + r * self.py
        return x, y, x + self.tw, y + self.th


# ---------------------------------------------------------------------------- glyphs

def _normalise(mask: np.ndarray) -> Optional[np.ndarray]:
    """Crop to the ink, scale to GLYPH pixels high (wide numbers keep their resolution),
    centre on a GLYPH x GLYPH_W canvas, blur a little (tolerates 1-pixel shifts),
    zero mean, unit norm."""
    ys, xs = np.nonzero(mask > 0.3)
    if len(ys) < 4:
        return None
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    h, w = m.shape
    scale = min(GLYPH / h, GLYPH_W / w)
    th, tw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    small = resize_box(m, (tw, th))
    out = np.zeros((GLYPH, GLYPH_W), np.float32)
    y0, x0 = (GLYPH - th) // 2, (GLYPH_W - tw) // 2
    out[y0:y0 + th, x0:x0 + tw] = small
    out = ndimage.gaussian_filter(out, 0.8)
    out -= out.mean()
    n = np.linalg.norm(out)
    return out / n if n > 0 else None


@dataclass
class Templates:
    """Glyph exemplars (nearest-neighbour by correlation; labels may repeat)."""

    labels: list[str]
    glyphs: np.ndarray                          # (n, GLYPH*GLYPH_W), unit norm
    digit_labels: Optional[list[int]] = None    # rack-size counter digits
    digits: Optional[np.ndarray] = None
    timer_labels: Optional[list[int]] = None    # seconds-left digits (other font in some apps)
    timer_digits: Optional[np.ndarray] = None

    def match(self, g: np.ndarray) -> list[tuple[str, float]]:
        s = self.glyphs @ g.ravel()
        best: dict[str, float] = {}
        for lab, v in zip(self.labels, s):
            if v > best.get(lab, -2.0):
                best[lab] = float(v)
        return sorted(best.items(), key=lambda kv: -kv[1])

    def digit(self, g: np.ndarray, timer: bool = False) -> int:
        labels, bank = self.digit_labels, self.digits
        if timer and self.timer_digits is not None:
            labels, bank = self.timer_labels, self.timer_digits
        s = bank @ g.ravel()
        return int(labels[int(np.argmax(s))])

    def save(self, path: str) -> None:
        # 8-bit glyphs (with one scale per glyph) keep the file small; matching is unaffected
        banks = {}
        for name, a in (("glyphs", self.glyphs), ("digits", self.digits), ("timer_digits", self.timer_digits)):
            a = np.zeros((0, GLYPH * GLYPH_W), np.float32) if a is None else np.asarray(a, np.float32)
            scale = np.abs(a).max(axis=1, keepdims=True) / 127.0 if len(a) else np.zeros((0, 1), np.float32)
            scale[scale == 0] = 1.0
            banks[name] = np.round(a / scale).astype(np.int8)
            banks[name + "_scale"] = scale.astype(np.float32)
        np.savez_compressed(path, labels=np.array(self.labels),
                            digit_labels=np.array(self.digit_labels or [], dtype=int),
                            timer_labels=np.array(self.timer_labels or [], dtype=int), **banks)

    @classmethod
    def load(cls, path: str) -> "Templates":
        z = np.load(path)

        def bank(name):
            if name not in z.files:
                return np.zeros((0, GLYPH * GLYPH_W), np.float32)
            a = z[name].astype(np.float32)
            if name + "_scale" in z.files:
                a = a * z[name + "_scale"]
                n = np.linalg.norm(a, axis=1, keepdims=True)
                a = a / np.where(n > 0, n, 1.0)
            return a

        g, d, t = bank("glyphs"), bank("digits"), bank("timer_digits")
        dl = [int(x) for x in z["digit_labels"]] if "digit_labels" in z.files else []
        tl = [int(x) for x in z["timer_labels"]] if "timer_labels" in z.files else []
        return cls([str(x) for x in z["labels"]], g,
                   dl if d.size else None, d if d.size else None,
                   tl if t.size else None, t if t.size else None)


# ---------------------------------------------------------------------------- recogniser

class Recognizer:
    def __init__(self, profile: ScreenProfile, templates: Templates):
        self.p = profile
        self.t = templates
        self.board_geometry: Optional[BoardGeometry] = None   # table cells of the last frame read
        self._frame_size: Optional[tuple[int, int]] = None     # (W, H) of the last frame read

    # -- helpers ------------------------------------------------------------------
    def _px(self, box, W, H):
        x0, y0, x1, y1 = box
        return int(x0 * W), int(y0 * H), int(round(x1 * W)), int(round(y1 * H))

    def _face_mask(self, img: np.ndarray) -> np.ndarray:
        if self.p.face_mode == "neutral":
            # shaded tiles (bevel, dimple, watermark): anything bright and grey is face
            a = img.astype(np.int16)
            hi, lo = a.max(axis=2), a.min(axis=2)
            return (hi >= self.p.face_min_brightness) & (hi - lo <= self.p.face_max_sat)
        d = np.abs(img.astype(np.int16) - np.array(self.p.face_rgb, np.int16)).max(axis=2)
        return d <= self.p.face_tol

    def _ink_strength(self, crop: np.ndarray) -> np.ndarray:
        """0 = tile face, 1 = clearly ink; anti-aliased / blurred edges in between."""
        if self.p.face_mode == "neutral":
            # ink is either clearly coloured or clearly dark; the grey face is neither
            a = crop.astype(np.float32)
            hi, lo = a.max(axis=2), a.min(axis=2)
            colour = np.clip((hi - lo - (self.p.ink_min_sat - 30)) / 60.0, 0, 1)
            dark = np.clip((self.p.ink_max_brightness + 30 - hi) / 60.0, 0, 1)
            k = np.maximum(colour, dark)
        else:
            d = np.abs(crop.astype(np.int16) - np.array(self.p.face_rgb, np.int16)).max(axis=2).astype(np.float32)
            lo = 1.0 * self.p.face_tol
            k = np.clip((d - lo) / (2.5 * self.p.face_tol), 0, 1)
        # ignore a thin frame (rounded corners, outline remnants)
        h, w = k.shape
        fy, fx = max(1, h // 14), max(1, w // 10)
        k[:fy] = 0
        k[-fy:] = 0
        k[:, :fx] = 0
        k[:, -fx:] = 0
        return k

    def glyph_of(self, crop: np.ndarray) -> tuple[Optional[np.ndarray], np.ndarray]:
        """(normalised glyph of the number, boolean ink mask of the whole tile)."""
        k = self._ink_strength(crop)
        # the number sits in the upper part of the tile; the dot / logo below it is not part of it
        h = k.shape[0]
        a, b = self.p.glyph_band
        upper = k.copy()
        upper[:int(a * h)] = 0
        upper[int(b * h):] = 0
        return _normalise(upper), upper >= 0.6

    def classify(self, crop: np.ndarray) -> list[tuple[int, float]]:
        g, ink = self.glyph_of(crop)
        if g is None:
            return []
        matches = self.t.match(g)
        px = crop[ink]
        if len(px):
            mean = px.reshape(-1, 3).mean(axis=0)
            dist = {c: float(np.linalg.norm(mean - np.array(rgb))) for c, rgb in self.p.ink.items()}
        else:
            dist = {c: 0.0 for c in self.p.ink}
        colors = sorted(dist, key=dist.get)
        out = []
        for lab, s in matches[:4]:
            if lab == "J":
                out.append((JOKER, s))
            else:
                v = int(lab)
                out.append((tile_type(COLOR_NAMES.index(colors[0]), v), s))
        if out and out[0][0] != JOKER and len(colors) > 1:
            # second-best colour as an extra candidate, scored a little lower
            v = int(matches[0][0]) if matches[0][0] != "J" else None
            if v is not None:
                out.append((tile_type(COLOR_NAMES.index(colors[1]), v), matches[0][1] - 0.05))
        out.sort(key=lambda x: -x[1])
        return out

    def find_tiles(self, img: np.ndarray, box, grid) -> list[tuple[int, int, int, int]]:
        if self.p.detect == "grid":
            return self.find_tiles_grid(img, box, grid)
        H, W = img.shape[:2]
        x0, y0, x1, y1 = self._px(box, W, H)
        rows, cols = grid
        cw, ch = (x1 - x0) / cols, (y1 - y0) / rows
        mask = self._face_mask(img[y0:y1, x0:x1])
        mask = ndimage.binary_fill_holes(mask)
        mask = ndimage.binary_opening(mask, iterations=1)
        lab, n = ndimage.label(mask)
        out = []
        for sl in ndimage.find_objects(lab):
            if sl is None:
                continue
            ys, xs = sl
            h, w = ys.stop - ys.start, xs.stop - xs.start
            if h < 0.5 * ch or w < 0.35 * cw:
                continue
            k = max(1, int(round(w / cw)))
            for i in range(k):
                a = xs.start + int(round(i * w / k))
                b = xs.start + int(round((i + 1) * w / k))
                out.append((x0 + a, y0 + ys.start, x0 + b, y0 + ys.stop))
        return out

    def find_tiles_grid(self, img: np.ndarray, box, grid) -> list[tuple[int, int, int, int]]:
        """Test every cell of a fixed lattice for a tile; return the face box inside each."""
        H, W = img.shape[:2]
        x0, y0, x1, y1 = self._px(box, W, H)
        rows, cols = grid
        cw, ch = (x1 - x0) / cols, (y1 - y0) / rows
        # the number is a hole in the face; filling it once for the whole area is enough
        # (the background between tiles always reaches the edge of the area)
        face = ndimage.binary_fill_holes(self._face_mask(img[y0:y1, x0:x1]))
        pa, pb = self.p.presence_band
        out = []
        for r in range(rows):
            for c in range(cols):
                ca, cb = int(round(r * ch)), int(round((r + 1) * ch))
                xa, xb = int(round(c * cw)), int(round((c + 1) * cw))
                probe = face[ca + int(pa * ch):ca + int(pb * ch), xa + int(0.2 * cw):xa + int(0.8 * cw)]
                if probe.size == 0 or probe.mean() < 0.5:
                    continue
                m = face[ca:cb, xa:xb]
                ys = np.nonzero(m.mean(axis=1) >= 0.5)[0]
                xs = np.nonzero(m.mean(axis=0) >= 0.5)[0]
                if len(ys) < 0.5 * ch or len(xs) < 0.35 * cw:
                    continue
                out.append((x0 + xa + int(xs[0]), y0 + ca + int(ys[0]),
                            x0 + xa + int(xs[-1]) + 1, y0 + ca + int(ys[-1]) + 1))
        return out

    # -- lattices that move -------------------------------------------------------------
    def _scan(self, face, ox, oy, px_, py_, cols, rows, tile_w, tile_h):
        """Test the lattice cells (tile-sized boxes at ox + c*px_, oy + r*py_) for a tile face;
        returns [(box in area pixels, (r, c))]."""
        pa, pb = self.p.presence_band
        H, W = face.shape
        out = []
        for r in range(rows):
            for c in range(cols):
                xa, ya = ox + c * px_, oy + r * py_
                # the probe sits below the number, in the middle of the tile
                ca = int(round(ya + pa * py_ - 0.5 * (py_ - tile_h)))
                cb = int(round(ya + pb * py_ - 0.5 * (py_ - tile_h)))
                probe = face[max(0, ca):max(0, cb), max(0, int(xa + 0.2 * tile_w)):max(0, int(xa + 0.8 * tile_w))]
                if probe.size == 0 or probe.mean() < 0.5:
                    continue
                y0, y1 = max(0, int(round(ya))), min(H, int(round(ya + tile_h)))
                x0, x1 = max(0, int(round(xa))), min(W, int(round(xa + tile_w)))
                m = face[y0:y1, x0:x1]
                ys = np.nonzero(m.mean(axis=1) >= 0.5)[0]
                xs = np.nonzero(m.mean(axis=0) >= 0.5)[0]
                if len(ys) < 0.5 * tile_h or len(xs) < 0.35 * tile_w:
                    continue
                out.append(((x0 + int(xs[0]), y0 + int(ys[0]), x0 + int(xs[-1]) + 1, y0 + int(ys[-1]) + 1), (r, c)))
        return out

    @staticmethod
    def _phase(values, pitch) -> float:
        """Common offset of positions on a lattice of this pitch (robust circular median)."""
        v = np.asarray(values, float) % pitch
        ang = v / pitch * 2 * np.pi
        mean = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) % (2 * np.pi) / (2 * np.pi) * pitch
        d = (v - mean + pitch / 2) % pitch - pitch / 2      # residuals around the mean
        return float((mean + np.median(d)) % pitch)

    @classmethod
    def _fit_lattice(cls, values, pitch) -> tuple[float, float]:
        """(offset, pitch): the pitch guessed from the tile size is refined by a line fit
        through the positions, so far columns stay aligned on small (downscaled) screens."""
        v = np.asarray(values, float)
        if len(np.unique(np.round(v))) >= 3:
            # the guess from the tile size can be a few % off; pick the pitch (within 10%) on
            # which the measured edges line up best, then refine it with a line fit
            cand = pitch * np.linspace(0.9, 1.1, 81)
            coh = np.abs(np.exp(2j * np.pi * v[None, :] / cand[:, None]).mean(axis=1))
            coh -= 0.02 * np.abs(cand / pitch - 1)          # ties: stay near the guess
            pitch = float(cand[int(np.argmax(coh))])
        off = cls._phase(v, pitch)
        for _ in range(2):
            k = np.round((v - off) / pitch)
            if len(np.unique(k)) < 2:
                break
            slope, icpt = np.polyfit(k, v, 1)
            if not 0.9 * pitch < slope < 1.1 * pitch:
                break
            pitch, off = float(slope), float(icpt)
        return float(off % pitch), float(pitch)

    def board_lattice(self, img):
        """Find the table lattice from the tiles on it: tile size, then the common offset.
        Returns (ox, oy, px, py, tile_w, tile_h, rows, cols, dragging) in area pixels or None."""
        H, W = img.shape[:2]
        x0, y0, x1, y1 = self._px(self.p.board, W, H)
        face = ndimage.binary_fill_holes(self._face_mask(img[y0:y1, x0:x1]))
        m = ndimage.binary_opening(face, iterations=2)
        lab, _ = ndimage.label(m)
        comps = []
        for sl in ndimage.find_objects(lab):
            if sl is None:
                continue
            h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            if h >= 0.05 * H and w >= 0.5 * self.p.tile_ratio * h:
                comps.append((sl[0].start, sl[1].start, h, w))
        if not comps:
            return None
        th = float(np.median([c[2] for c in comps]))
        tw = self.p.tile_ratio * th
        px_, py_ = self.p.lattice_ratio[0] * th, self.p.lattice_ratio[1] * th
        lefts, tops = [], []
        for top, left, h, w in comps:
            if abs(h - th) > 0.15 * th:
                continue                     # a tile being dragged (or two touching rows)
            n = max(1, int(round((w + px_ - tw) / px_)))
            # measured edges only: the first tile's left, and the last tile's left from the right end
            lefts += [left] if n == 1 else [left, left + w - tw]
            tops += [top] if n == 1 else [top, top]
        if not lefts:
            return None
        ox, px_ = self._fit_lattice(lefts, px_)
        oy, py_ = self._fit_lattice(tops, py_)
        dragging = any(abs(h - th) > 0.15 * th or
                       abs(((top - oy + py_ / 2) % py_) - py_ / 2) > 0.12 * py_ or
                       abs(((left - ox + px_ / 2) % px_) - px_ / 2) > 0.15 * px_
                       for top, left, h, w in comps)
        cols = int((x1 - x0 - tw - ox) // px_) + 1
        rows = int((y1 - y0 - th - oy) // py_) + 1
        return ox, oy, px_, py_, tw, th, rows, cols, dragging

    def rack_lattice(self, img):
        """The rack keeps its tile size but grows wider: fit the column offset to the tiles."""
        H, W = img.shape[:2]
        x0, y0, x1, y1 = self._px(self.p.rack_area or self.p.rack, W, H)
        rows = self.p.rack_grid[0]
        pitch = self.p.rack_pitch * W
        tw = 0.97 * pitch
        rh = (y1 - y0) / rows
        face = ndimage.binary_fill_holes(self._face_mask(img[y0:y1, x0:x1]))
        pa, pb = self.p.presence_band
        lefts = []
        for r in range(rows):
            band = face[int(r * rh + pa * rh):int(r * rh + pb * rh)]
            on = np.concatenate([[False], band.mean(axis=0) > 0.5, [False]])
            edges = np.flatnonzero(on[1:] != on[:-1])
            for a, b in zip(edges[::2], edges[1::2]):
                n = int(round((b - a + pitch - tw) / pitch))
                lefts += [a + i * pitch for i in range(n)]
        if not lefts:
            return None
        ox = self._phase(lefts, pitch)
        cols = int((x1 - x0 - tw - ox) // pitch) + 1
        return ox, 0.0, pitch, rh, tw, rh, rows, cols, False

    def locate(self, img, area: str):
        """Tiles of the table or the rack: [(box in screen pixels, cell)], (rows, cols), dragging."""
        H, W = img.shape[:2]
        if area == "board":
            self._frame_size = (W, H)
        if self.p.detect != "lattice":
            box, grid = (self.p.board, self.p.board_grid) if area == "board" else (self.p.rack, self.p.rack_grid)
            if area == "board":
                self.board_geometry = self._grid_geometry(W, H)
            return [(b, self._cell(b, box, grid, W, H)) for b in self.find_tiles(img, box, grid)], grid, False
        box = self.p.board if area == "board" else (self.p.rack_area or self.p.rack)
        x0, y0, _, _ = self._px(box, W, H)
        lat = self.board_lattice(img) if area == "board" else self.rack_lattice(img)
        if area == "board" and lat is None:
            lat = getattr(self, "_last_board", None)   # empty table: keep the last lattice
            if lat is None:
                self.board_geometry = None
                return [], self.p.board_grid, False
            self.board_geometry = BoardGeometry(x0 + lat[0], y0 + lat[1], *lat[2:8])
            return [], (lat[6], lat[7]), False
        if lat is None:
            return [], self.p.rack_grid, False
        ox, oy, px_, py_, tw, th, rows, cols, dragging = lat
        if area == "board":
            self.board_geometry = BoardGeometry(x0 + ox, y0 + oy, px_, py_, tw, th, rows, cols)
        face = ndimage.binary_fill_holes(self._face_mask(img[y0:y0 + int(oy + rows * py_ + th),
                                                           x0:x0 + int(ox + cols * px_ + tw)]))
        if area == "rack":
            # whole row bands; the bottom row may cover the foot of the top row.
            # Columns are counted from the left edge of the usual (narrowest) rack, so a rack
            # that has grown wider gets negative columns on the left.
            rx0 = self._px(self.p.rack, W, H)[0] - x0
            found = []
            for r in range(rows):
                f = face[int(r * py_):int((r + 1) * py_)]
                for b, _ in self._scan(f, ox, 0, px_, py_, cols, 1, tw, py_):
                    c = int(np.floor(((b[0] + b[2]) / 2 - rx0) / px_))
                    found.append(((b[0], b[1] + int(r * py_), b[2], b[3] + int(r * py_)), (r, c)))
        else:
            found = self._scan(face, ox, oy, px_, py_, cols, rows, tw, th)
            if not dragging and len(found) >= 3:
                self._last_board = lat                 # a settled table (not the deal animation)
        return ([((b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0), cell) for b, cell in found],
                (rows, cols), dragging)

    # -- where the table cells are (for pointing at them) --------------------------------
    def _grid_geometry(self, W, H) -> BoardGeometry:
        x0, y0, x1, y1 = self._px(self.p.board, W, H)
        rows, cols = self.p.board_grid
        cw, ch = (x1 - x0) / cols, (y1 - y0) / rows
        return BoardGeometry(x0, y0, cw, ch, cw, ch, rows, cols)

    def geometry(self, W: Optional[int] = None, H: Optional[int] = None) -> BoardGeometry:
        """The table cells on screen (pixels) for the last frame read. Before any tile has been on
        the table the lattice is unknown: then it is guessed from the rack's tile size (the app
        shows an empty or sparse table at the rack's scale) and marked ``exact=False``."""
        if W is None or H is None:
            if self._frame_size is None:
                raise ValueError("no frame read yet: pass the frame size")
            W, H = self._frame_size
        if self.p.detect != "lattice":
            return self._grid_geometry(W, H)
        if self.board_geometry is not None and self._frame_size == (W, H):
            return self.board_geometry
        x0, y0, x1, y1 = self._px(self.p.board, W, H)
        px_ = self.p.rack_pitch * W if self.p.rack_pitch > 0 else (x1 - x0) / self.p.board_grid[1]
        th = px_ / self.p.lattice_ratio[0]
        py_, tw = self.p.lattice_ratio[1] * th, self.p.tile_ratio * th
        cols = max(1, int((x1 - x0 - tw) // px_) + 1)
        rows = max(1, int((y1 - y0 - th) // py_) + 1)
        # the app centres its lattice on the table area (2-player recording: first row 54 px down
        # at 1170 px wide, as centring predicts; 4 players: 6 x 20 cells fill the area exactly)
        gx = x0 + (x1 - x0 - (cols - 1) * px_ - tw) / 2
        gy = y0 + (y1 - y0 - (rows - 1) * py_ - th) / 2
        return BoardGeometry(gx, gy, px_, py_, tw, th, rows, cols, exact=False)

    def cell_box(self, cell: Cell, W: Optional[int] = None, H: Optional[int] = None):
        """Screen box (x0, y0, x1, y1) of a table cell, occupied or not."""
        return self.geometry(W, H).cell_box(cell)

    def _cell(self, box_px, area_box, grid, W, H) -> Cell:
        x0, y0, x1, y1 = self._px(area_box, W, H)
        rows, cols = grid
        cx = (box_px[0] + box_px[2]) / 2
        cy = (box_px[1] + box_px[3]) / 2
        c = int((cx - x0) / ((x1 - x0) / cols))
        r = int((cy - y0) / ((y1 - y0) / rows))
        return min(max(r, 0), rows - 1), min(max(c, 0), cols - 1)

    def _read_tiles(self, img, area: str):
        located, grid, dragging = self.locate(img, area)
        reads = []
        for bx, cell in located:
            crop = img[bx[1]:bx[3], bx[0]:bx[2]]
            cands = self.classify(crop)
            if not cands:
                continue
            reads.append(TileRead(cands[0][0], bx, cands, cell))
        return reads, grid, dragging

    def _frac_close(self, img, box, rgb, tol=60) -> float:
        H, W = img.shape[:2]
        x0, y0, x1, y1 = self._px(box, W, H)
        reg = img[y0:y1, x0:x1].astype(np.int16)
        if reg.size == 0:
            return 0.0
        d = np.abs(reg - np.array(rgb, np.int16)).max(axis=2)
        return float((d <= tol).mean())

    def _timer(self, img) -> Optional[float]:
        if self.p.timer is None:
            return None
        H, W = img.shape[:2]
        x0, y0, x1, y1 = self._px(self.p.timer, W, H)
        reg = img[y0:y1, x0:x1].astype(np.int16)
        d = np.abs(reg - np.array(self.p.timer_rgb, np.int16)).max(axis=2)
        cols = (d <= 60).mean(axis=0) > 0.5
        return float(cols.mean())

    def count_glyphs(self, img, box, rgb=None) -> list[np.ndarray]:
        """Normalised glyphs of the digits of colour ``rgb`` (default: the rack-size
        counter) inside ``box``, left to right."""
        H, W = img.shape[:2]
        x0, y0, x1, y1 = self._px(box, W, H)
        reg = img[y0:y1, x0:x1].astype(np.int16)
        if reg.size == 0:
            return []
        # closeness to the digit colour; threshold halfway between background and the digits
        # (adaptive, so small blurred digits in a downscaled mirror still come out whole)
        rgb = self.p.count_rgb if rgb is None else rgb
        w = 255.0 - np.abs(reg - np.array(rgb, np.int16)).max(axis=2)
        bg, peak = float(np.median(w)), float(np.percentile(w, 99.7))
        if peak - bg < 60 or peak < 155:     # nothing of the digit colour here (e.g. a green button)
            return []
        soft = np.clip((w - bg) / (peak - bg), 0, 1).astype(np.float32)
        m = soft >= 0.5
        # label on a slightly grown mask so thin strokes (the waist of a 3) stay connected
        lab, n = ndimage.label(ndimage.binary_dilation(m, iterations=1))
        lab = lab * m                      # bounding boxes of the real strokes, not the grown mask
        objs = [(i + 1, sl) for i, sl in enumerate(ndimage.find_objects(lab)) if sl is not None]
        if not objs:
            return []
        tallest = max(sl[0].stop - sl[0].start for _, sl in objs)
        glyphs = []
        for i, sl in objs:
            ys, xs = sl
            h, w = ys.stop - ys.start, xs.stop - xs.start
            if h < 0.6 * tallest or h < 0.12 * (y1 - y0):
                continue
            comp = np.where(lab[sl] == i, soft[sl], 0.0)
            parts = [(0, w)]
            if w > 1.0 * h:   # two digits touching: cut at the thinnest column near the middle
                prof = comp.sum(axis=0)
                lo, hi = int(0.3 * w), int(0.7 * w)
                cut = lo + int(np.argmin(prof[lo:hi])) if hi > lo else w // 2
                parts = [(0, cut), (cut, w)]
            for a, b in parts:
                g = _normalise(comp[:, a:b])
                if g is not None:
                    glyphs.append((xs.start + a, g))
        glyphs.sort(key=lambda x: x[0])
        return [g for _, g in glyphs]

    def count_box(self, panel):
        """The part of a seat panel that shows the rack size."""
        bx0, by0, bx1, by1 = panel
        ax0, ay0, ax1, ay1 = self.p.count_area
        w, h = bx1 - bx0, by1 - by0
        return bx0 + ax0 * w, by0 + ay0 * h, bx0 + ax1 * w, by0 + ay1 * h

    def _count(self, img, panel, box=None) -> Optional[int]:
        if self.t.digits is None:
            return None
        glyphs = self.count_glyphs(img, box or self.count_box(panel))
        if not glyphs or len(glyphs) > 3:
            return None
        n = int("".join(str(self.t.digit(g)) for g in glyphs))
        return n if n <= 2 * NUM_TYPES else None      # a counter mid-animation, not a number

    def ring_fraction(self, img, avatar) -> float:
        """Share of the sampled ring arc around an avatar that is not plain background."""
        H, W = img.shape[:2]
        cx, cy, r = avatar[0] * W, avatar[1] * H, avatar[2] * H
        ang = np.deg2rad(np.arange(self.p.ring_angles[0], self.p.ring_angles[1], 2.0))
        rad = r * np.linspace(self.p.ring_band[0], self.p.ring_band[1], 6)
        xs = np.clip(np.round(cx + rad[:, None] * np.cos(ang)).astype(int), 0, W - 1)
        ys = np.clip(np.round(cy - rad[:, None] * np.sin(ang)).astype(int), 0, H - 1)
        px = img[ys, xs].astype(np.int16)
        far = np.abs(px - np.array(self.p.ring_bg_rgb, np.int16)).max(axis=2) > self.p.ring_bg_tol
        return float((far.mean(axis=0) > 0.5).mean())

    def avatar_seconds(self, img, avatar) -> Optional[int]:
        """Seconds left, printed on the avatar of the player to move."""
        if self.t.digits is None:
            return None
        H, W = img.shape[:2]
        cx, cy, r = avatar[0] * W, avatar[1] * H, avatar[2] * H
        box = ((cx - 0.6 * r) / W, (cy - 0.45 * r) / H, (cx + 0.6 * r) / W, (cy + 0.45 * r) / H)
        glyphs = self.count_glyphs(img, box, self.p.timer_rgb)
        if not glyphs or len(glyphs) > 3:
            return None
        return int("".join(str(self.t.digit(g, timer=True)) for g in glyphs))

    def _turn(self, img) -> Optional[int]:
        if self.p.turn_mode == "ring":
            fr = [self.ring_fraction(img, av) for av in self.p.avatars]
            return int(np.argmax(fr)) if fr and max(fr) >= self.p.ring_min_frac else None
        fr = [self._frac_close(img, pb, self.p.highlight_rgb) for pb in self.p.panels]
        return int(np.argmax(fr)) if fr and max(fr) >= self.p.highlight_min_frac else None

    # -- public -------------------------------------------------------------------
    def read(self, img: np.ndarray) -> ScreenRead:
        img = np.asarray(img)[:, :, :3]
        H, W = img.shape[:2]
        warnings = []
        if abs(W / H - self.p.aspect) > 0.05 * self.p.aspect:
            warnings.append(f"화면 비율 {W / H:.2f}이 프로필({self.p.aspect:.2f})과 다릅니다")
        board_tiles, (rows, cols), dragging = self._read_tiles(img, "board")
        rack_tiles, _, _ = self._read_tiles(img, "rack")
        board = Board(rows, cols)
        for tr in board_tiles:
            if tr.cell in board.cells:
                warnings.append(f"칸 {tr.cell}에 타일이 두 개 인식됨")
                continue
            board.put(tr.cell, tr.tile)
        rack = [0] * NUM_TYPES
        for tr in rack_tiles:
            rack[tr.tile] += 1
        active = self._turn(img)
        sizes = [self._count(img, pb) for pb in self.p.panels]
        timer, seconds = None, None
        if self.p.timer_mode == "avatar":
            if active is not None and active < len(self.p.avatars):
                seconds = self.avatar_seconds(img, self.p.avatars[active])
        else:
            timer = self._timer(img)
        pool = self._count(img, None, self.p.pool) if self.p.pool is not None else None
        known = [x for x in sizes if x is not None]
        if pool is not None and len(known) >= 2 and not dragging:
            # every tile is on the table, on a rack or in the pool: a cheap sanity check of the read
            # (seats without a number are empty seats in a smaller game)
            total = sum(board.counts()) + sum(known) + pool
            if total != 2 * NUM_TYPES:   # two copies of every tile type, jokers included
                warnings.append(f"타일 수가 맞지 않음: 판 {sum(board.counts())} + 손패 {sum(known)} + 더미 {pool} = {total}")
        return ScreenRead(board, rack, board_tiles, rack_tiles, active, timer, sizes, warnings, seconds, pool,
                          dragging)
