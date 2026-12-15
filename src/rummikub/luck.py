"""Luck-adjusted results for 2-player matches (PLAN_V2 stage 0: a narrower interval from
the same games).

Every draw takes a uniformly random tile from what is left of the shuffled pool. Let W be
any fixed estimate of agent A's chance to win, read right after the draw. The luck of a
draw is W after the tile actually drawn minus the mean of W over the tiles in the pool,
each tile equally likely. Given everything before the draw, that mean is exactly W's
expectation, so the luck averages 0 whatever W is, and

    adjusted result = result - the luck of every draw in the game

has the same expectation as the result. The better W predicts the outcome, the less the
adjusted result varies (the control variates of AIVAT, Burch et al. 2018). Here W is a
value network read from the drawer's side: P(A wins) for A's draws, 1 - P(B wins) for B's.

The deal is not adjusted; the duplicate format (arena.run_duplicate_parallel) already
plays every deal from both sides.

Measured 2026-12-15 with W = models/m5.npz (400 deal pairs each, m5 without the threat
check against greedy-tiles, tactician and hoarder99): the interval did not narrow (widths
4.0 -> 4.3, 5.5 -> 5.3, 4.3 -> 5.5 points). m5's luck correlates only 0.1 to 0.4 with the
result and overstates it about 2 to 9 times. The tool waits for a better W, such as the
full-information critic of PLAN_V2 stage 3.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from .game import GameState
from .mlp import MLP
from .tiles import NUM_TYPES

DEFAULT_NET = Path(__file__).resolve().parents[2] / "models" / "m5.npz"


class LuckMeter:
    """``draw_luck(g, a)``: the luck, for the player in seat ``a``, of the draw the player
    to move in ``g`` is about to make (2 players)."""

    def __init__(self, net_path: Optional[str] = None):
        from .agents.value import ValueAgent

        self.agent = ValueAgent(MLP.load(str(net_path or DEFAULT_NET)))

    def draw_luck(self, g: GameState, a: int) -> float:
        if g.rules.num_players != 2:
            raise ValueError("luck adjustment needs 2 players (P(A wins) = 1 - P(B wins))")
        if not g.pool:
            return 0.0
        p = g.current
        counts = np.bincount(np.asarray(g.pool), minlength=NUM_TYPES)
        types = [int(t) for t in np.flatnonzero(counts)]
        v = self.agent.net.predict(self.agent._draws(g.observation(p), types)).astype(np.float64)
        if p != a:
            v = 1.0 - v
        drawn = g.pool[0] if g.split_draws and p % 2 else g.pool[-1]
        expected = float(np.dot(counts[types], v)) / len(g.pool)
        return float(v[types.index(drawn)]) - expected


def play_measured(agents, seed: int, first_player: int, split_draws: bool, meter: LuckMeter,
                  a: int = 0) -> tuple[GameState, float]:
    """Play one 2-player game; return it and the total luck of its draws for seat ``a``."""
    from .game import Rules

    g = GameState.new(Rules(num_players=2), seed=seed, first_player=first_player, split_draws=split_draws)
    luck = 0.0
    while not g.done:
        action = agents[g.current].act(g.observation())
        if action.is_draw:
            luck += meter.draw_luck(g, a)
        g.step(action)
    return g, luck
