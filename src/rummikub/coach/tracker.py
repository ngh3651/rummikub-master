"""Show one drag at a time and only move on once the screen confirms it.

The tracker is fed every recognised frame (table board + my rack). It compares the
frame with the boards the plan expects after each drag:

* exactly the expected board after the next drag (or a later one) -> advance,
* the same sets but placed somewhere else -> accept, re-plan the rest from what is
  actually on screen (later drags refer to real positions),
* anything else that can still reach the planned final table -> re-plan,
* back to the starting board -> the app's undo/reset (or a timeout) happened,
* tiles missing from both table and rack -> a tile is being dragged right now,
  wait for the next frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from ..tiles import Counts
from .board import Board
from .steps import MovePlan, Step, make_plan


@dataclass
class Update:
    kind: str                 # same | advanced | done | replanned | reset | dragging | off_plan
    step: Optional[Step]      # the drag to show now (None when done / off plan)
    index: int                # how many drags are done in the current plan
    total: int
    message: str


class StepTracker:
    def __init__(self, plan: MovePlan, melded: bool = True):
        self.plan = plan
        self.melded = melded
        self.i = 0
        self.goal = plan.final.counts()
        self.tiles = [a + b for a, b in zip(plan.start.counts(), plan.rack)]
        self.origin = plan.start.copy()
        self.frozen = [] if melded else list(plan.start.cells)

    @property
    def step(self) -> Optional[Step]:
        return self.plan.steps[self.i] if self.i < len(self.plan.steps) else None

    def _update(self, kind: str, message: str) -> Update:
        return Update(kind, self.step, self.i, len(self.plan.steps), message)

    def observe(self, board: Board, rack: Sequence[int]) -> Update:
        rack = list(rack)
        if [a + b for a, b in zip(board.counts(), rack)] != self.tiles:
            return self._update("dragging", "타일을 옮기는 중이에요")
        n = len(self.plan.steps)
        for j in range(n, self.i - 1, -1):
            if self.plan.boards[j].cells == board.cells and self.plan.racks[j] == rack:
                if j == self.i:
                    return self._update("same", "")
                self.i = j
                if j == n:
                    return self._update("done", "다 됐어요! 이제 차례 끝내기를 누르세요")
                return self._update("advanced", f"좋아요 ({j}/{n})")
        if board.cells == self.origin.cells and self.i > 0:
            return self._replan(board, rack, "reset", "처음 상태로 돌아갔어요. 처음부터 다시 안내할게요")
        for j in range(n, self.i, -1):
            if self.plan.boards[j].structure() == board.structure() and self.plan.racks[j] == rack:
                if j == n:
                    self.i = n
                    return self._update("done", "다 됐어요! 이제 차례 끝내기를 누르세요")
                return self._replan(board, rack, "advanced", "좋아요. 놓은 자리에 맞춰 남은 단계를 다시 계산했어요")
        return self._replan(board, rack, "replanned", "안내와 다르게 옮기셨네요. 지금 화면에서 다시 계산했어요")

    def _replan(self, board: Board, rack: Counts, kind: str, message: str) -> Update:
        table = board.counts()
        rest = [g - t for g, t in zip(self.goal, table)]
        if min(rest) < 0 or any(r > k for r, k in zip(rest, rack)):
            return Update("off_plan", None, self.i, len(self.plan.steps),
                          "추천과 다른 타일이 테이블에 있어요. 지금 상태로 새로 추천할게요")
        plan = make_plan(board, rack, rest, melded=self.melded, frozen=self.frozen)
        if plan is None:
            return Update("off_plan", None, self.i, len(self.plan.steps),
                          "지금 상태에서는 계획한 배치를 만들 수 없어요. 새로 추천할게요")
        self.plan = plan
        self.i = 0
        if not plan.steps:
            return self._update("done", "다 됐어요! 이제 차례 끝내기를 누르세요")
        return self._update(kind, message)
