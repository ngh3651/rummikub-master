"""The coach loop: frames in, short Korean messages out.

    waiting  --(my panel lights up)-->  advise + plan  -->  guiding (one drag at a time)
       ^                                                         |
       +----------------(someone else's panel lights up)---------+

* A frame is acted on only once the same read has been seen twice in a row
  (a tile being dragged must not trigger anything).
* Who has made the initial meld is inferred from the screen: a seat whose turn ends
  with more tiles on the table has melded.
"""

from __future__ import annotations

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
    stable_frames: int = 2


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
    _last_key: object = None
    _stable: int = 0
    _turn_owner: Optional[int] = None
    _turn_start_tiles: int = 0

    def __post_init__(self):
        if not self.melded:
            self.melded = [self.rules.initial_meld <= 0] * self.rules.num_players

    # ------------------------------------------------------------------ frames
    def feed(self, img: np.ndarray) -> list[str]:
        read = self.recognizer.read(img)
        correct(read)
        key = (tuple(sorted(read.board.cells.items())), tuple(read.rack), read.active)
        if key != self._last_key:
            self._last_key = key
            self._stable = 1
        else:
            self._stable += 1
        if self._stable != self.config.stable_frames:
            return []
        out = self._on_stable(read)
        self.log.extend(out)
        return out

    def _on_stable(self, read: ScreenRead) -> list[str]:
        out: list[str] = []
        me = self.config.my_seat
        if read.active != self._turn_owner and read.active is not None:
            prev = self._turn_owner
            if prev is not None and sum(read.board.counts()) > self._turn_start_tiles:
                self.melded[prev] = True
            if prev == me and self.state != "waiting":
                out.append("차례가 끝났어요")
            self._turn_owner = read.active
            self._turn_start_tiles = sum(read.board.counts())
            self.state = "waiting"
            self.tracker = None
            if read.active == me:
                out += self._start_turn(read)
            return out
        if self.state == "guiding" and self.tracker is not None:
            upd = self.tracker.observe(read.board, read.rack)
            if upd.kind in ("same", "dragging"):
                return out
            if upd.message:
                out.append(upd.message)
            if upd.kind == "done":
                self.state = "done"
            elif upd.kind == "off_plan":
                self.state = "done"
            elif upd.step is not None:
                out.append(f"{upd.index + 1}/{upd.total}. {upd.step.text}")
        return out

    def _start_turn(self, read: ScreenRead) -> list[str]:
        me = self.config.my_seat
        sizes = [s if s is not None else 14 for s in read.hand_sizes[: self.rules.num_players]]
        while len(sizes) < self.rules.num_players:
            sizes.append(14)
        sizes[me] = sum(read.rack)
        obs = observation_from_screen(read.rack, read.board.counts(), hand_sizes=sizes, melded=self.melded,
                                      rules=self.rules, player=me)
        time_left = None
        if read.timer_seconds is not None and 0 <= read.timer_seconds <= self.config.turn_seconds:
            time_left = float(read.timer_seconds)            # the app prints the seconds left
        elif read.timer is not None:
            time_left = read.timer * self.config.turn_seconds  # the app shows a shrinking bar
        self.advice = advise(obs, read.board, self.agent, time_left=time_left, per_drag=self.config.per_drag)
        out = ["내 차례예요", self.advice.summary()]
        choice = self.advice.quick or self.advice.best
        if choice.play is None or choice.plan is None or not choice.plan.steps:
            self.state = "done"
            return out
        self.tracker = StepTracker(choice.plan, melded=self.melded[me])
        self.state = "guiding"
        first = choice.plan.steps[0]
        out.append(f"1/{choice.plan.drags}. {first.text}")
        return out
