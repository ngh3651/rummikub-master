"""The phone overlay's brain: a screen frame in, what to draw over the game out.

The Android app (``android/``) captures the official Rummikub app's screen
(MediaProjection), hands the newest frame to :class:`PhoneCoach` a few times a second
(Python runs on the phone through Chaquopy), and draws what comes back on a
transparent window above the game:

* the tile to pick up (on the rack or on the table) and the cell to drop it on,
  one drag at a time (the coach checks each drag on screen before the next one),
* the "+" button when drawing a tile is the advice, the green check once every tile
  of the plan is down,
* a short status line, the advice summary and the newest coach message.

``feed`` returns JSON (``v`` = 1). Boxes are ``[x0, y0, x1, y1]`` as fractions of the
frame's width and height, so the app can map them onto its own window whatever size
the frame was scaled to::

    {"v": 1,
     "state": "waiting" | "my_turn" | "guiding" | "draw" | "done" | "error",
     "status": "2/5 단계",                 short text for a status chip (always set)
     "summary": "추천: ... · 3단계 (~15초)" | null,   this turn's advice (my turn only)
     "message": "좋아요 (1/3)" | null,     newest notice of this frame (not the step text,
                                           not the summary: those have their own fields)
     "step": null | {"index": 0, "total": 3, "text": "...", "tile": "파랑 8",
                     "src": [..], "src_rack": true, "src_found": true,
                     "dst": [..], "dst_exact": true, "temporary": false},
     "button": null | {"kind": "draw" | "confirm", "box": [..], "text": "..."},
     "tiles": [[x0, y0, x1, y1, "R5"], ...],   every tile read (debug only, else [])
     "turn": {"active": 1 | null, "seconds": 42 | null},
     "warn": string | null,
     "ms": 87}

States: not my turn -> ``waiting``; my turn and a drag to show -> ``guiding``; the advice
is to draw -> ``draw``; every drag done -> ``done`` (press the check button); my turn
without guidance (the player played something else, no plan, an error in the planner)
-> ``my_turn`` with the reason in ``status``. ``feed`` never raises: a frame it cannot
handle gives ``error`` and the next frame is processed normally.

``dst_exact`` is false while no tile has been on the table yet: the table's grid (the app
zooms it) is then guessed from the rack's tile size, so the box marks the area to drop
the first tile in rather than an exact cell; once that tile lands the grid is known and
the coach re-plans the remaining drags from what is really on the table.
"""

from __future__ import annotations

import json
import os
import time
from typing import Optional, Sequence

import numpy as np

from ..game import Rules
from ..tiles import format_tile
from . import default_agent
from .board import tile_ko
from .session import CoachConfig, CoachSession
from .vision.profile import ScreenProfile, load_profile
from .vision.recognize import Recognizer, Templates

PROFILE = "rummikub_app_2340x1080.json"
VERSION = 1


def find_assets(assets_dir: Optional[str] = None) -> str:
    """Directory holding ``models/`` and ``profiles/``: the argument, else the package
    ``rummikub_assets`` that the Android build packs them into, else the repository root."""
    if assets_dir:
        return assets_dir
    try:
        import rummikub_assets  # noqa: F401  (only exists inside the phone app)

        return os.path.dirname(os.path.abspath(rummikub_assets.__file__))
    except ImportError:
        pass
    here = os.path.dirname(os.path.abspath(__file__))          # .../src/rummikub/coach
    return os.path.normpath(os.path.join(here, "..", "..", ".."))


def _frac(box: Sequence[float], W: int, H: int) -> list[float]:
    x0, y0, x1, y1 = box
    return [round(min(max(v / s, 0.0), 1.0), 4) for v, s in ((x0, W), (y0, H), (x1, W), (y1, H))]


def _center(box: Sequence[float]) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _shift(expected: dict, seen: dict) -> tuple[int, int]:
    """(dr, dc) that best maps the cells the plan expects onto the cells on screen.

    The table lattice is fitted on every frame; if its phase wrapped by one cell since the
    plan was made, everything on screen is one row/column off from the plan's numbering.
    A shift is only taken when it explains clearly more tiles than no shift."""
    if not expected or not seen:
        return 0, 0

    def score(dr, dc):
        return sum(1 for (r, c), t in expected.items() if seen.get((r + dr, c + dc)) == t)

    base = score(0, 0)
    best, best_score = (0, 0), base
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if (dr, dc) != (0, 0):
                s = score(dr, dc)
                if s > best_score:
                    best, best_score = (dr, dc), s
    if best_score >= base + 2 and best_score >= 0.5 * len(expected):
        return best
    return 0, 0


class PhoneCoach:
    """One coaching session for the phone app (see the module docstring for the JSON).

    ``players``: seats in the game (2-4); ``turn_seconds``: the room's turn limit;
    ``melded``: I already made my initial meld (coach started mid-game); ``debug``: also
    return every tile read, so the app can show how the screen was read. Tests inject
    ``recognizer``, ``agent`` or ``profile`` (+ ``templates``).
    """

    def __init__(self, players: int = 2, turn_seconds: float = 60.0, melded: bool = False,
                 debug: bool = False, assets_dir: Optional[str] = None, *,
                 profile=None, templates=None, recognizer: Optional[Recognizer] = None,
                 agent=None, seat: int = 0):
        self.assets = find_assets(assets_dir)
        if recognizer is None:
            recognizer = self._recognizer(profile, templates)
        if agent is None:
            agent = default_agent(players, os.path.join(self.assets, "models"))
        self.rules = Rules(num_players=players)
        self.session = CoachSession(recognizer, agent, self.rules,
                                    CoachConfig(my_seat=seat, turn_seconds=float(turn_seconds)))
        self.debug = bool(debug)
        self._pick: Optional[tuple] = None        # (step key, centre) of the rack tile pointed at
        self._in_game = False                     # the last frame looked like the game
        if melded:
            self.set_melded(True)

    def _recognizer(self, profile, templates) -> Recognizer:
        path = None
        if profile is None:
            profile = os.path.join(self.assets, "profiles", PROFILE)
        if isinstance(profile, str):
            path = profile
            profile = load_profile(path)
        if templates is None:
            if not profile.templates:
                raise ValueError("the profile names no glyph templates; pass templates=")
            base = os.path.dirname(path) if path else os.path.join(self.assets, "profiles")
            templates = os.path.join(base, profile.templates)
        if isinstance(templates, str):
            templates = Templates.load(templates)
        return Recognizer(profile, templates)

    # ------------------------------------------------------------------ settings
    @property
    def profile(self) -> ScreenProfile:
        return self.session.recognizer.p

    def set_melded(self, on: bool) -> None:
        """I have (not) made my initial meld yet: the coach only sees melds made while it runs."""
        self.session.melded[self.session.config.my_seat] = bool(on)

    def set_debug(self, on: bool) -> None:
        self.debug = bool(on)

    # ------------------------------------------------------------------ frames
    def feed(self, rgb, width: int, height: int, t: Optional[float] = None) -> str:
        """One frame (``width*height*3`` RGB bytes, rows top to bottom) -> overlay JSON."""
        return json.dumps(self.update(rgb, width, height, t), ensure_ascii=False)

    def update(self, rgb, width: int, height: int, t: Optional[float] = None) -> dict:
        """Like :meth:`feed`, as a dict."""
        t0 = time.perf_counter()
        try:
            img = self._frame(rgb, width, height)
            why = self.not_game(img)
            if why is not None:
                # another app, a black frame (the game went to the background), a menu: do not let
                # it into the session (it would look like a turn change) and draw nothing
                out = self._blank("waiting", "인식 대기")
                out["message"] = why if self._in_game else None
                out["turn"]["active"] = self.session.turn_owner
                self._in_game = False
            else:
                self._in_game = True
                msgs = self.session.feed(img, time.monotonic() if t is None else float(t))
                out = self._overlay(img.shape[1], img.shape[0], msgs)
        except Exception as e:  # noqa: BLE001 - the overlay must keep running
            out = self._blank("error", "오류")
            out["message"] = f"화면을 처리하다 문제가 생겼어요 ({type(e).__name__})"
            out["warn"] = str(e)[:200] or type(e).__name__
        out["ms"] = int(round(1000 * (time.perf_counter() - t0)))
        return out

    def not_game(self, img: np.ndarray) -> Optional[str]:
        """Why this frame is not the game table (None if it looks like it).

        A flat frame (black: the game is in the background) or several lit turn rings at once
        (the ring test sees anything that is not the table's blue as a ring) is not the game."""
        if float(img[::8, ::8].std()) < 6.0:
            return "게임 화면이 안 보여요"
        p = self.profile
        if p.turn_mode == "ring" and len(p.avatars) >= 2:
            rec = self.session.recognizer
            if sum(rec.ring_fraction(img, av) >= p.ring_min_frac for av in p.avatars) >= 2:
                return "게임 화면이 안 보여요"
        return None

    @staticmethod
    def _frame(rgb, width: int, height: int) -> np.ndarray:
        width, height = int(width), int(height)
        if width <= 0 or height <= 0:
            raise ValueError(f"bad frame size {width}x{height}")
        if isinstance(rgb, np.ndarray):
            buf = np.ascontiguousarray(rgb, dtype=np.uint8).reshape(-1)
        else:
            try:
                buf = np.frombuffer(rgb, dtype=np.uint8)     # bytes, bytearray, Java byte[] (buffer protocol)
            except TypeError:
                buf = np.frombuffer(bytes(rgb), dtype=np.uint8)
        if buf.size != width * height * 3:
            raise ValueError(f"frame has {buf.size} bytes, {width}x{height} RGB needs {width * height * 3}")
        # a private copy: the caller's buffer (a Java array) may be reused for the next frame
        return buf.reshape(height, width, 3).copy()

    # ------------------------------------------------------------------ overlay
    @staticmethod
    def _blank(state: str, status: str) -> dict:
        return {"v": VERSION, "state": state, "status": status, "summary": None, "message": None, "step": None,
                "button": None, "tiles": [], "turn": {"active": None, "seconds": None}, "warn": None, "ms": 0}

    def _overlay(self, W: int, H: int, msgs: list[str]) -> dict:
        s = self.session
        read = s.last_read
        me = s.config.my_seat
        owner = s.turn_owner
        out = self._blank("waiting", "상대 차례")
        out["message"] = self._notice(msgs)
        out["turn"] = {"active": owner if owner is not None else read.active, "seconds": read.timer_seconds}
        out["warn"] = read.warnings[0] if read.warnings else None
        if self.debug:
            out["tiles"] = [_frac(tr.box, W, H) + [format_tile(tr.tile)] for tr in read.board_tiles + read.rack_tiles]
        if owner != me:
            self._pick = None
            if owner is None:
                out["status"] = "인식 대기" if not (read.board_tiles or read.rack_tiles) else "차례 확인 중"
            return out
        out["summary"] = s.advice.summary() if s.advice is not None else None
        tracker = s.tracker
        choice = s.choice
        if s.state == "guiding" and tracker is not None and tracker.step is not None:
            out["state"] = "guiding"
            out["step"] = self._step(W, H)
            out["status"] = f"{tracker.i + 1}/{len(tracker.plan.steps)} 단계"
        elif s.last_update == "done":
            out["state"], out["status"] = "done", "다 놓았어요 · ✓ 누르기"
            out["button"] = self._button("confirm", "✓ 눌러서 차례 끝내기")
        elif s.last_update is None and choice is not None and choice.play is None:
            out["state"], out["status"] = "draw", "먹기 추천"
            out["button"] = self._button("draw", "+ 눌러서 한 장 먹기")
        else:
            out["state"] = "my_turn"
            out["status"] = {"off_plan": "안내 멈춤 · 직접 두세요",
                             "error": "계산 실패 · 직접 두세요"}.get(s.last_update, "내 차례 · 직접 두세요")
        return out

    def _notice(self, msgs: list[str]) -> Optional[str]:
        """Newest message that is neither the advice summary nor a step instruction."""
        s = self.session
        summary = s.advice.summary() if s.advice is not None else None
        for m in reversed(msgs):
            head = m.split(". ", 1)[0]
            if m == summary or (head.count("/") == 1 and head.replace("/", "").isdigit()):
                continue
            return m
        return None

    def _button(self, kind: str, text: str) -> Optional[dict]:
        box = self.profile.draw_button if kind == "draw" else self.profile.confirm_button
        if box is None:
            return None
        return {"kind": kind, "box": [round(float(v), 4) for v in box], "text": text}

    def _step(self, W: int, H: int) -> dict:
        s = self.session
        tracker, read, rec = s.tracker, s.last_read, s.recognizer
        st = tracker.step
        geo = rec.geometry(W, H)
        dr, dc = _shift(tracker.plan.boards[tracker.i].cells, read.board.cells)
        src_found = True
        if st.src is None:
            cands = sorted((tr for tr in read.rack_tiles if tr.tile == st.tile), key=lambda tr: tr.cell or (0, 0))
            key = (id(tracker.plan), tracker.i, st.tile)
            if cands:
                pick = cands[0]
                if self._pick is not None and self._pick[0] == key:
                    px, py = self._pick[1]
                    pick = min(cands, key=lambda tr: (_center(tr.box)[0] - px) ** 2 + (_center(tr.box)[1] - py) ** 2)
                box = pick.box
                self._pick = (key, _center(box))
            else:                       # not read on the rack (hidden or misread): point at the rack
                src_found = False
                p = self.profile
                rb = p.rack_area or p.rack
                box = (rb[0] * W, rb[1] * H, rb[2] * W, rb[3] * H)
        else:
            cell = (st.src[0] + dr, st.src[1] + dc)
            same = [tr for tr in read.board_tiles if tr.tile == st.tile and tr.cell is not None]
            at = [tr for tr in same if tr.cell == cell]
            if at:
                box = at[0].box
            elif same:
                box = min(same, key=lambda tr: abs(tr.cell[0] - cell[0]) + abs(tr.cell[1] - cell[1])).box
            else:
                src_found = False
                box = geo.cell_box(cell)
        dst = geo.cell_box((st.dst[0] + dr, st.dst[1] + dc))
        return {"index": tracker.i, "total": len(tracker.plan.steps), "text": st.text, "tile": tile_ko(st.tile),
                "src": _frac(box, W, H), "src_rack": st.src is None, "src_found": src_found,
                "dst": _frac(dst, W, H), "dst_exact": bool(geo.exact), "temporary": bool(st.temporary)}


def create(players: int = 2, turn_seconds: float = 60.0, melded: bool = False, debug: bool = False) -> PhoneCoach:
    """Convenience for the app: ``mobile.callAttr("create", players, seconds, melded, debug)``."""
    return PhoneCoach(players, turn_seconds, melded, debug)


__all__ = ["PhoneCoach", "create", "find_assets"]
