"""The coach loop: frames in, short Korean messages out.

    waiting  --(my turn marker lights up)-->  advise + plan  -->  guiding (one drag at a time)
       ^                                                               |
       +----------------(someone else's turn marker lights up)---------+

* The turn marker only has to be steady for two frames; the table and rack have to be
  steady (and nothing dragged) for two frames before a step is checked.
* The advice is computed from the last settled table seen before the turn began, so it
  does not matter if the player has already started moving tiles when the coach notices
  the turn: the tracker then re-plans from what is on the table now.
* Who has made the initial meld is inferred from the screen: a seat whose turn ends
  with more tiles on the table has melded.
* A failure inside the planner ends the guidance for that turn with a message; it never
  stops the coach.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..game import Rules
from .advisor import Advice, advise, observation_from_screen
from .tracker import StepTracker
from .vision.correct import correct
from .vision.recognize import Recognizer, ScreenRead


@dataclass
class CoachConfig:
    my_seat: int = 0
    turn_seconds: float = 60.0
    per_drag: float = 4.0
    stable_frames: int = 2      # table and rack must look the same this many frames in a row
    turn_frames: int = 1        # the turn marker is unambiguous; quick turns (an instant draw) are short
    recheck_seconds: float = 1.5  # tiles on screen still differ from the plan this long: plan again


@dataclass
class CoachSession:
    recognizer: Recognizer
    agent: object
    rules: Rules
    config: CoachConfig = field(default_factory=CoachConfig)

    state: str = "waiting"
    melded: list[bool] = field(default_factory=list)
    advice: Optional[Advice] = None
    tracker: Optional[StepTracker] = None
    log: list[str] = field(default_factory=list)
    turns: list[dict] = field(default_factory=list)   # one record per turn seen (all seats)
    _last_key: object = None
    _stable: int = 0
    _turn_owner: Optional[int] = None
    _turn_start_tiles: int = 0
    _active_seen: Optional[int] = None
    _active_count: int = 0
    _settled: Optional[ScreenRead] = None      # last steady read with a valid table
    _now: float = 0.0
    _pool_seen: dict = field(default_factory=dict)  # pool counter readings during this turn
    _mismatch_since: Optional[float] = None    # steady screen whose tiles are not the plan's tiles
    last_read: Optional[ScreenRead] = None     # the read of the last frame fed (for drawing over the screen)
    last_update: Optional[str] = None          # this turn's last tracker update kind (done, off_plan, ...)

    def __post_init__(self):
        if not self.melded:
            self.melded = [self.rules.initial_meld <= 0] * self.rules.num_players

    @property
    def turn_owner(self) -> Optional[int]:
        """Whose turn it is, as the coach has settled it (None until a turn marker was seen)."""
        return self._turn_owner

    @property
    def choice(self):
        """The option being guided this turn (the quick one when the best does not fit in time)."""
        return None if self.advice is None else (self.advice.quick or self.advice.best)

    # ------------------------------------------------------------------ frames
    def feed(self, img: np.ndarray, t: Optional[float] = None) -> list[str]:
        """One frame; ``t`` = its time in seconds (default: now)."""
        self._now = time.time() if t is None else t
        read = self.recognizer.read(img)
        correct(read)
        self.last_read = read
        out: list[str] = []
        if read.pool_size is not None and not read.dragging:
            self._pool_seen[read.pool_size] = self._pool_seen.get(read.pool_size, 0) + 1
        if read.active is not None:
            if read.active == self._active_seen:
                self._active_count += 1
            else:
                self._active_seen, self._active_count = read.active, 1
            if self._active_count == self.config.turn_frames and read.active != self._turn_owner:
                out += self._turn_change(read)
        if read.dragging:
            self._last_key, self._stable = None, 0      # a tile in the air: wait until it lands
        else:
            key = (tuple(sorted(read.board.cells.items())), tuple(read.rack))
            if key != self._last_key:
                self._last_key, self._stable = key, 1
            else:
                self._stable += 1
            if self._stable == self.config.stable_frames:
                out += self._on_stable(read)
            elif (self.state == "guiding" and self._mismatch_since is not None
                  and self._stable > self.config.stable_frames
                  and self._now - self._mismatch_since >= self.config.recheck_seconds):
                # The screen has been steady for a while, but its tiles are not the ones the plan
                # was made for (a tile that landed late when the turn began, or a misread):
                # plan again from what is on the screen now.
                out += ["화면을 다시 읽어서 추천을 새로 계산할게요"] + self._start_turn(read, again=True)
        self.log.extend(out)
        return out

    def _turn_change(self, read: ScreenRead) -> list[str]:
        out: list[str] = []
        me = self.config.my_seat
        prev = self._turn_owner
        # the screen as the turn changes hands, unless a tile is still landing
        fresh = not read.dragging and read.board.is_valid()
        base = read if fresh or self._settled is None else self._settled
        settled = base.board
        if prev is not None and sum(settled.counts()) > self._turn_start_tiles:
            self.melded[prev] = True
        if prev == me and self.state != "waiting":
            out.append("차례가 끝났어요")
        self._log_turn(prev, read)
        self._turn_owner = read.active
        self._turn_start_tiles = sum(settled.counts())
        self.state = "waiting"
        self.tracker = None
        self.last_update = None
        self._mismatch_since = None
        if read.active == me:
            out += self._start_turn(base, seconds=read.timer_seconds)
            if self.tracker is not None and (base.board.cells != read.board.cells or base.rack != read.rack):
                out += self._observe(read)                # tiles already moved: re-plan from here
        return out

    def _hand(self, seat: int, read: ScreenRead) -> Optional[int]:
        # the counter next to the avatar first: it changes at once, while rack tiles slide
        # into place for a second after a draw
        if seat < len(read.hand_sizes) and read.hand_sizes[seat] is not None:
            return read.hand_sizes[seat]
        if seat == self.config.my_seat:
            return int(sum(read.rack))
        s = self._settled
        return s.hand_sizes[seat] if s is not None and seat < len(s.hand_sizes) else None

    def _log_turn(self, prev: Optional[int], read: ScreenRead) -> None:
        """One record per turn: rack size and table size before/after, so play styles can be
        measured from logs. A rack only changes on its owner's turn and the table only on the
        mover's turn, so "after" is read at the start of the next turn (counters and tiles
        have finished moving by then)."""
        # the table as the turn changes hands; the last steady read if a tile is still landing
        fresh = not read.dragging and read.board.is_valid()
        table = sum((read.board if fresh or self._settled is None else self._settled.board).counts())
        hand = self._hand(read.active, read)
        if self.turns and "end" not in self.turns[-1]:
            self.turns[-1].update(end=round(self._now, 2), table_after=table)
            if self._pool_seen:   # the counter animates when someone draws: keep its usual value
                self.turns[-1]["pool"] = max(self._pool_seen, key=self._pool_seen.get)
        self._pool_seen = {}
        for rec in reversed(self.turns):
            if rec["seat"] == read.active:
                rec["hand_after"] = hand
                if rec["hand_before"] is not None and hand is not None:
                    rec["action"] = "draw" if hand > rec["hand_before"] else (
                        "play" if hand < rec["hand_before"] else "none")
                    rec["tiles_played"] = max(0, rec["hand_before"] - hand)
                break
        if not hand and not table:
            return                                          # the deal is still running
        self.turns.append({"turn": len(self.turns) + 1, "seat": read.active, "start": round(self._now, 2),
                           "hand_before": hand, "table_before": table, "pool": read.pool_size})

    def _on_stable(self, read: ScreenRead) -> list[str]:
        if read.board.is_valid():
            self._settled = read
        if self.state == "guiding" and self.tracker is not None:
            return self._observe(read)
        return []

    def _observe(self, read: ScreenRead) -> list[str]:
        out: list[str] = []
        try:
            upd = self.tracker.observe(read.board, read.rack)
        except Exception as e:  # noqa: BLE001 - never let one bad frame stop the coach
            self.state = "done"
            self.last_update = "error"
            return [f"다시 계산하다 문제가 생겨서 이번 차례 안내를 멈출게요 ({type(e).__name__})"]
        self.last_update = upd.kind
        if upd.kind == "dragging":
            if self._mismatch_since is None:
                self._mismatch_since = self._now
            return out
        self._mismatch_since = None
        if upd.kind == "same":
            return out
        if upd.message:
            out.append(upd.message)
        if upd.kind in ("done", "off_plan"):
            self.state = "done"
        elif upd.step is not None:
            out.append(f"{upd.index + 1}/{upd.total}. {upd.step.text}")
        return out

    def _start_turn(self, read: ScreenRead, seconds: Optional[int] = None, again: bool = False) -> list[str]:
        me = self.config.my_seat
        self._mismatch_since = None
        self.last_update = None
        hello = [] if again else ["내 차례예요"]
        sizes = [s if s is not None else 14 for s in read.hand_sizes[: self.rules.num_players]]
        while len(sizes) < self.rules.num_players:
            sizes.append(14)
        sizes[me] = sum(read.rack)
        obs = observation_from_screen(read.rack, read.board.counts(), hand_sizes=sizes, melded=self.melded,
                                      rules=self.rules, player=me)
        time_left = None
        seconds = read.timer_seconds if seconds is None else seconds
        if seconds is not None and 0 <= seconds <= self.config.turn_seconds:
            time_left = float(seconds)                        # the app prints the seconds left
        elif read.timer is not None:
            time_left = read.timer * self.config.turn_seconds  # the app shows a shrinking bar
        try:
            self.advice = advise(obs, read.board, self.agent, time_left=time_left, per_drag=self.config.per_drag)
        except Exception as e:  # noqa: BLE001
            self.state = "done"
            self.last_update = "error"
            return hello + [f"추천을 계산하다 문제가 생겼어요 ({type(e).__name__}). 이번 차례는 직접 두세요"]
        out = hello + [self.advice.summary()]
        choice = self.advice.quick or self.advice.best
        if choice.play is None or choice.plan is None or not choice.plan.steps:
            self.state = "done"
            return out
        self.tracker = StepTracker(choice.plan, melded=self.melded[me])
        self.state = "guiding"
        first = choice.plan.steps[0]
        out.append(f"1/{choice.plan.drags}. {first.text}")
        return out
