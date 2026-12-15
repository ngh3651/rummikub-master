"""How much a person has to do to carry out a move (PLAN_V2: execution budget).

The engine only knows tile multisets. A person in the app has to drag every tile that
changes place: each rack tile it puts down and each table tile that ends up in another
set. ``LayoutTracker`` keeps a concrete table layout through a game the way the beta does
(sets that the move does not touch stay where they are, ``play.keep_layout``) and counts
those drags with the beta's move planner (``moves.plan_moves``).

``seconds`` uses the coach's estimate (docs/COACH.md): 3 s + 4 s per drag. A turn limit
of 30 s then allows about 6 drags, 60 s about 14.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .moves import plan_moves
from .play import keep_layout
from .sets import Placed

SECONDS_FIXED, SECONDS_PER_DRAG = 3.0, 4.0


def seconds(drags: int) -> float:
    return SECONDS_FIXED + SECONDS_PER_DRAG * drags


def drags_within(limit_seconds: float) -> int:
    return int((limit_seconds - SECONDS_FIXED) // SECONDS_PER_DRAG)


@dataclass
class LayoutTracker:
    layout: list[list[Placed]] = field(default_factory=list)

    def play(self, table_after: Sequence[int]) -> int:
        """Apply a play (the whole table after it); returns the number of drags it took."""
        new = keep_layout(self.layout, table_after)
        old_sets = [[t for t, _ in s] for s in self.layout]
        new_sets = [[t for t, _ in s] for s in new]
        plan = plan_moves(old_sets, new_sets)
        self.layout = new
        return sum(len(m.tiles) for m in plan.moves)
