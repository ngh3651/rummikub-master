"""Where are the tiles I can't see?  (v0: exact probabilities under a uniform prior)

From one player's point of view every unseen tile copy is either in the pool or in
some opponent's rack. Before using any behavioural clues, all arrangements of the
unseen copies that respect the known rack sizes are equally likely. Under that
prior the numbers below are exact (hypergeometric):

* P(my next draw is tile t)       = unseen[t] / U
* P(opponent i holds >= 1 of t)   = 1 - C(U - unseen[t], h_i) / C(U, h_i)
* E[copies of t in opponent i]    = unseen[t] * h_i / U

where U = number of unseen copies and h_i = opponent i's rack size.

This is only the starting point. Opponents' actions leak information ("drew
instead of playing although R5 would have fitted", "kept 3 tiles back after
melding"). The learned belief model (roadmap M4) is trained on self-play logs to
predict every opponent's real rack from the public history, and replaces this prior.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb

from .game import Observation
from .tiles import NUM_TYPES, format_tile


@dataclass
class TileBelief:
    tile: int
    unseen: int                      # copies I can't see
    p_next_draw: float               # chance the next tile I draw is this one
    p_held: dict[int, float]         # opponent seat -> P(holds >= 1 copy)
    p_pool: float                    # P(at least one copy is still in the pool)

    def describe(self) -> str:
        held = ", ".join(f"P{p} {v:.0%}" for p, v in self.p_held.items())
        return (f"{format_tile(self.tile)}: 안 보이는 {self.unseen}장 | 다음에 뽑을 확률 {self.p_next_draw:.1%}"
                f" | 더미에 남아 있을 확률 {self.p_pool:.0%} | 보유 확률 {held}")


def _p_at_least_one(U: int, u: int, h: int) -> float:
    if u <= 0 or h <= 0:
        return 0.0
    if U - u < h:
        return 1.0
    return 1.0 - comb(U - u, h) / comb(U, h)


def uniform_beliefs(obs: Observation) -> list[TileBelief]:
    unseen = obs.unseen
    U = sum(unseen)
    opps = [p for p in range(obs.rules.num_players) if p != obs.player]
    out = []
    for t in range(NUM_TYPES):
        u = unseen[t]
        out.append(TileBelief(
            tile=t,
            unseen=u,
            p_next_draw=(u / U) if (U and obs.pool_size) else 0.0,
            p_held={p: _p_at_least_one(U, u, obs.hand_sizes[p]) for p in opps},
            p_pool=_p_at_least_one(U, u, obs.pool_size),
        ))
    return out
