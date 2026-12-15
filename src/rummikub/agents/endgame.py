"""Reading ahead once nothing is hidden: 2 players, empty pool (PLAN_V2 stage 1).

When the pool is empty in a 2-player game, every unseen tile is in the opponent's rack,
so the position is fully known. No one can draw any more: a player either plays tiles
or passes, and two passes in a row end the game, won by the lower rack value (jokers
count 30, as in ``GameState``). This module scores each of my candidate moves by playing
the position out two plies, exactly:

1. my move: a play that empties my rack wins (1). If the opponent passed just before
   and I pass too, the game ends now and the rack values decide.
2. every opponent reply it can make (its candidate plays and passing): emptying its
   rack wins for it (0); a pass after my pass ends the game by rack value.
3. back on my turn: if I can then empty my rack, I win (1). Otherwise the value
   network's estimate is used (1 - the opponent's after-state value), or the rack-value
   result if the opponent just passed and ending the game now is better for me.

The opponent is assumed to pick the reply that is worst for me (minimax). Candidate
plays come from the same solver-based generator as everywhere else, plus the play that
sheds the most rack value, which is what decides a game that ends by passing. The
opponent's replies are candidates, not every legal play, so a score of 1 means "no
candidate reply saves the opponent", not a proof. With very large racks the search is
skipped (``MAX_RACK_TILES``) and the agent falls back to the exact one-ply threat check.
"""

from __future__ import annotations

import random
from typing import Callable, Optional, Sequence

from .. import solver
from ..game import Observation
from ..tiles import JOKER, NUM_TYPES, rack_value, value_of
from .candidates import candidate_plays
from .lookahead import Option

_EMPTY = [0] * NUM_TYPES
_POINTS_W = [float(value_of(t)) for t in range(JOKER)] + [30.0]

# value(view, play) -> network estimate that view.player wins after making ``play`` (None = pass)
ValueFn = Callable[[Observation, Optional[Sequence[int]]], float]


# above this many rack tiles (both racks together) the search is too slow for a turn
# (tens of seconds with 45-tile racks); the exact one-ply threat check is used instead
MAX_RACK_TILES = 40


def applies(obs: Observation, max_rack_tiles: int = MAX_RACK_TILES) -> bool:
    if obs.rules.num_players != 2 or obs.pool_size != 0:
        return False
    return sum(obs.hand) + obs.hand_sizes[1 - obs.player] <= max_rack_tiles


def _trailing_passes(obs: Observation) -> int:
    k = 0
    for ev in reversed(obs.history):
        if ev.kind != "pass":
            break
        k += 1
    return k


def _view(obs: Observation, player: int, hand, table, melded, sizes) -> Observation:
    return Observation(player=player, rules=obs.rules, hand=list(hand), table=list(table), melded=list(melded),
                       hand_sizes=list(sizes), pool_size=0, turn=obs.turn, history=[])


def _can_go_out(rules, hand, table, melded: bool) -> bool:
    if sum(hand) == 0:
        return True
    if melded:
        return solver.can_arrange([a + b for a, b in zip(table, hand)])
    return solver.can_meld(hand, rules.initial_meld)


def _rack_result(mine, theirs, joker_penalty: int) -> float:
    a, b = rack_value(mine, joker_penalty), rack_value(theirs, joker_penalty)
    return 1.0 if a < b else 0.5 if a == b else 0.0


def points_play(view: Observation) -> Optional[list[int]]:
    """The legal play that sheds the most rack value (jokers 30)."""
    if not view.melded[view.player]:
        res = solver.solve(_EMPTY, view.hand, _POINTS_W, min_points=view.rules.initial_meld, with_arrangement=False)
    else:
        res = solver.solve(view.table, view.hand, _POINTS_W, with_arrangement=False)
    return None if res is None or res.num_used == 0 else res.used


def replies(view: Observation, rng: random.Random, n_random: int) -> list[Optional[list[int]]]:
    plays = candidate_plays(view, rng, n_random)
    extra = points_play(view)
    if extra is not None and extra not in plays:
        plays.append(extra)
    return [None] + plays


def rescore(obs: Observation, options: list[Option], value: ValueFn, rng: random.Random,
            n_random: int = 6) -> None:
    """Score every option by the two-ply search above; re-orders ``options`` in place."""
    me, opp = obs.player, 1 - obs.player
    rules = obs.rules
    theirs = obs.unseen                      # the opponent's whole rack
    passes = _trailing_passes(obs)
    for o in options:
        if o.wins:
            o.score, o.risk = 1.0, 0.0
            continue
        S = o.play
        table1 = list(obs.table) if S is None else [a + b for a, b in zip(obs.table, S)]
        mine1 = list(obs.hand) if S is None else [a - b for a, b in zip(obs.hand, S)]
        melded1 = list(obs.melded)
        if S is not None:
            melded1[me] = True
        passes1 = passes + 1 if S is None else 0
        if passes1 >= 2:                     # the opponent passed and I pass: game over
            o.score, o.risk = _rack_result(mine1, theirs, rules.joker_penalty), 0.0
            continue
        sizes1 = [0, 0]
        sizes1[me], sizes1[opp] = sum(mine1), sum(theirs)
        oview = _view(obs, opp, theirs, table1, melded1, sizes1)
        worst, risk = 1.0, 0.0
        for R in replies(oview, rng, n_random):
            if R is not None and sum(R) == sum(theirs):
                worst, risk = 0.0, 1.0       # it goes out
                break
            if R is None:
                if passes1 + 1 >= 2:          # my pass, its pass: game over
                    res = _rack_result(mine1, theirs, rules.joker_penalty)
                    worst = min(worst, res)
                    continue
                table2, theirs2, melded2, passes2 = table1, theirs, melded1, passes1 + 1
            else:
                table2 = [a + b for a, b in zip(table1, R)]
                theirs2 = [a - b for a, b in zip(theirs, R)]
                melded2 = list(melded1)
                melded2[opp] = True
                passes2 = 0
            if _can_go_out(rules, mine1, table2, melded2[me]):
                res = 1.0                     # my next move empties my rack
            else:
                res = 1.0 - value(oview, R)   # the opponent's estimate after its reply
                if passes2 == 1:              # it passed: I may end the game by passing too
                    res = max(res, _rack_result(mine1, theirs2, rules.joker_penalty))
            worst = min(worst, res)
        o.score, o.risk = worst, risk
    options.sort(key=lambda o: (-o.score, -o.value))
