"""Exact consequences of the rules, used by the value agents at decision time (PLAN_V2 stage 1).

None of this is strategy. Three facts follow from the rules alone:

1. **A play that empties the rack wins the game.** Its value is exactly 1, not the
   network's estimate of the position after it, so it is always chosen and always shown
   as 100%.
2. **An opponent may win on its very next turn.** It does so if *all* of its rack tiles
   plus the table (as it is after my move) can be arranged into valid sets, or, before
   its initial meld, if its whole rack is a valid initial meld. The opponents' racks are
   hidden, so this is estimated by dealing the unseen tiles at random into racks of the
   public sizes and checking every dealt world exactly with the solver. In a 2-player
   game with an empty pool the opponent's rack is known and the check is exact.
   A move is then ranked by ``(1 - risk) * value``: the chance that the opponent cannot
   win at once, times the network's estimate for the game going on.
3. **The same position always gets the same move.** With ``deterministic=True`` every
   random choice of a decision (candidate sampling, dealt worlds) is seeded from the
   position itself, not from the history of the game or the agent.

Everything here is NumPy-free so the browser agent (``rummikub.lite``) uses the same code.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional, Sequence

from .. import solver
from ..game import Observation
from ..tiles import NUM_TYPES, tiles_from_counts


@dataclass
class Option:
    """One candidate move as the agent sees it."""

    value: float                      # network estimate of P(win) after the move (1.0 if it wins at once)
    play: Optional[list[int]]         # tiles put on the table; None = draw (pass when the pool is empty)
    wins: bool = False                # empties the rack: the game is won with this move
    risk: Optional[float] = None      # estimated P(an opponent goes out before my next turn); None = not checked
    score: Optional[float] = None     # what the agent ranks by; value * (1 - risk) once risk is known

    def __post_init__(self):
        if self.score is None:
            self.score = self.value


_FNV_OFFSET, _FNV_PRIME, _MASK64 = 0xCBF29CE484222325, 0x100000001B3, (1 << 64) - 1


def position_seed(obs: Observation) -> int:
    """A stable 64-bit seed for "this position, seen by this player" (FNV-1a over the public
    facts and the own rack; the same on every platform, the browser included)."""
    key = [obs.player, obs.rules.num_players, obs.pool_size, *obs.hand, *obs.table,
           *(1 if m else 0 for m in obs.melded), *obs.hand_sizes]
    h = _FNV_OFFSET
    for b in ",".join(map(str, key)).encode():
        h = ((h ^ b) * _FNV_PRIME) & _MASK64
    return h


def wins_now(obs: Observation, play: Optional[Sequence[int]]) -> bool:
    return play is not None and sum(play) == sum(obs.hand) and sum(play) > 0


@dataclass
class _World:
    hands: list[list[int]]     # one rack per opponent, in seat order after me
    melded: list[bool]
    out_without_table: list[bool]  # unmelded opponent: its whole rack is an initial meld (table-independent)


def deal_worlds(obs: Observation, rng: random.Random, worlds: int) -> list[_World]:
    """``worlds`` random deals of the unseen tiles into racks of the opponents' public sizes."""
    n = obs.rules.num_players
    me = obs.player
    opps = [(me + i) % n for i in range(1, n)]
    unseen = tiles_from_counts(obs.unseen)
    sizes = [obs.hand_sizes[p] for p in opps]
    # every unseen tile is in an opponent's rack when the pool is empty: one deal is exact
    if obs.pool_size == 0 and n == 2:
        worlds = 1
    melded = [bool(obs.melded[p]) for p in opps]
    core = solver._core
    if solver.DEFAULT_BACKEND == "rust" and type(rng) is random.Random and hasattr(core, "deal_worlds"):
        # the same deals, step for step, from the same generator state (CPython's shuffle in Rust)
        version, internal, gauss = rng.getstate()
        state, index, hands, alone = core.deal_worlds(list(internal[:-1]), internal[-1], unseen, sizes, worlds,
                                                      [not m for m in melded], obs.rules.initial_meld)
        rng.setstate((version, (*state, index), gauss))
        return [_World(h, melded, a) for h, a in zip(hands, alone)]
    out = []
    for _ in range(worlds):
        rng.shuffle(unseen)
        hands, k = [], 0
        for s in sizes:
            c = [0] * NUM_TYPES
            for t in unseen[k:k + s]:
                c[t] += 1
            k += s
            hands.append(c)
        no_table = [(not m) and solver.can_meld(h, obs.rules.initial_meld) for h, m in zip(hands, melded)]
        out.append(_World(hands, melded, no_table))
    return out


def opponent_out_risk(table_after: Sequence[int], worlds: Sequence[_World]) -> float:
    """Fraction of the dealt worlds in which some opponent can empty its rack on its next turn."""
    if not worlds:
        return 0.0
    hits = 0
    for w in worlds:
        for h, m, nt in zip(w.hands, w.melded, w.out_without_table):
            if nt or (m and solver.can_arrange([a + b for a, b in zip(table_after, h)])):
                hits += 1
                break
    return hits / len(worlds)


def apply_threat(obs: Observation, options: list[Option], rng: random.Random, worlds: int, top: int,
                 prune: bool = False) -> None:
    """Check the opponents' immediate wins for the ``top`` best options (and drawing), then
    re-rank those by ``value * (1 - risk)``. ``options`` must be sorted best first; it is
    re-ordered in place. Options below ``top`` keep their order behind the checked ones.

    ``prune=True`` is for choosing a move only: since a score never exceeds the value, the
    options are checked in order of value and checking stops once no remaining option can
    beat the best score so far. The chosen move is the same as without pruning; options
    left unchecked keep ``risk=None`` and are placed after the checked ones."""
    if not options or options[0].wins or worlds <= 0:
        return
    head = options[:top]
    if all(o.play is not None for o in head):
        head = head + [next(o for o in options if o.play is None)]
    dealt = deal_worlds(obs, rng, worlds)
    checked, best = [], -1.0
    for o in head:                       # in order of value (the draw, if appended, is lowest)
        if prune and checked and o.value <= best:
            break
        table = list(obs.table) if o.play is None else [a + b for a, b in zip(obs.table, o.play)]
        o.risk = opponent_out_risk(table, dealt)
        o.score = (1.0 - o.risk) * o.value
        best = max(best, o.score)
        checked.append(o)
    ids = set(map(id, checked))
    rest = [o for o in options if id(o) not in ids]
    checked.sort(key=lambda o: -o.score)
    options[:] = checked + rest
