"""What to play this turn, with how long it takes to carry out.

The learned AI (``ValueAgent``) scores every candidate - drawing included - by its
estimated win probability. The coach adds what the AI does not see: a person has to
drag the tiles before the turn timer runs out. So each candidate gets a drag plan
(``steps.make_plan``) and a time estimate, and the advice shows

* **best**: the highest estimated win probability, and
* **quick**: the best option that comfortably fits in the time that is left, when
  the best one does not.

Extra candidates come from the fewest-drags programme in "free" mode (it trades
tiles for fewer drags), so a simple play exists even if the AI's own candidate
sampler did not propose one. Nothing here is a strategy rule: which option wins is
still the value network's call; the timer is a hard constraint of the app.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ..game import Observation
from ..tiles import Counts, tiles_from_counts
from .board import Board, tile_ko
from .rearrange import plan as plan_rearrangement
from .steps import SECONDS_OVERHEAD, SECONDS_PER_DRAG, MovePlan, NoRoom, board_gain_fn, make_plan


@dataclass
class Option:
    play: Optional[Counts]           # None = draw a tile
    win: float                       # value-net estimate of the win probability
    plan: Optional[MovePlan] = None
    seconds: float = 2.0

    @property
    def drags(self) -> int:
        return 0 if self.plan is None else self.plan.drags

    def label(self) -> str:
        if self.play is None:
            return "먹기(타일 한 장 가져오기)"
        tiles = ", ".join(tile_ko(t) for t in tiles_from_counts(self.play))
        return f"내기: {tiles}"


@dataclass
class Advice:
    options: list[Option]                      # best first
    best: Option
    quick: Optional[Option] = None             # set when best may not fit in time
    time_left: Optional[float] = None
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        def line(tag, o):
            extra = "" if o.play is None else f" · {o.drags}단계 (~{o.seconds:.0f}초)"
            return f"{tag}: {o.label()} · 예상 승률 {100 * o.win:.1f}%{extra}"
        out = [line("추천", self.best)]
        if self.quick is not None:
            out.append(line("시간이 부족하면", self.quick))
        close = [o for o in self.options[1:4] if self.best.win - o.win < 0.01]
        if close:
            out.append("비슷한 수: " + " / ".join(f"{o.label()} {100 * o.win:.1f}%" for o in close))
        return "\n".join(out + self.notes)


def _value(agent, obs: Observation, play: Optional[Counts]) -> float:
    if play is None:
        return agent.draw_value(obs)
    return float(agent.net.predict(agent._after_play(obs, play)[None, :])[0])


def advise(
    obs: Observation,
    board: Board,
    agent,
    *,
    time_left: Optional[float] = None,
    per_drag: float = SECONDS_PER_DRAG,
    overhead: float = SECONDS_OVERHEAD,
    safety: float = 0.8,
    max_options: int = 8,
) -> Advice:
    """``obs`` is what the AI may know (from the screen), ``board`` the table layout."""
    me = obs.player
    melded = obs.melded[me]
    scored: dict[Optional[tuple], float] = {}
    for v, play in agent.evaluate(obs):
        scored[None if play is None else tuple(play)] = v
    if melded and sum(obs.table):
        current = board.sets()
        gain = board_gain_fn(board, current)
        for cost in (0.5, 1.5):
            rr = plan_rearrangement([list(s.tiles) for s in current], obs.hand, None,
                                    drag_cost=cost, gain_fn=gain, time_limit=2.0)
            if rr is not None and rr.num_played and tuple(rr.played) not in scored:
                scored[tuple(rr.played)] = _value(agent, obs, rr.played)

    ranked = sorted(scored.items(), key=lambda kv: -kv[1])[:max_options]
    options: list[Option] = []
    for key, v in ranked:
        if key is None:
            options.append(Option(None, v, None, overhead))
            continue
        try:
            mp = make_plan(board, obs.hand, list(key), melded=melded)
        except NoRoom:
            mp = None
        if mp is None:
            continue
        options.append(Option(list(key), v, mp, mp.seconds(per_drag, overhead)))
    best = options[0]
    quick = None
    notes = []
    if time_left is not None and best.seconds > safety * time_left:
        fits = [o for o in options if o.seconds <= safety * time_left]
        if fits:
            quick = fits[0]
        else:
            notes.append("남은 시간이 매우 짧아요. 먹기를 고려하세요")
    return Advice(options, best, quick, time_left, notes)


def observation_from_screen(
    rack: Counts,
    table: Counts,
    *,
    hand_sizes: list[int],
    melded: list[bool],
    rules,
    player: int = 0,
    turn: int = 0,
) -> Observation:
    """Build the AI's observation from what the coach read on screen."""
    on_table = sum(table)
    pool = rules.deck_size - on_table - sum(hand_sizes)
    return Observation(player=player, rules=rules, hand=list(rack), table=list(table), melded=list(melded),
                       hand_sizes=list(hand_sizes), pool_size=max(pool, 0), turn=turn, history=[])


__all__ = ["Advice", "Option", "advise", "observation_from_screen"]
