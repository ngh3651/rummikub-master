"""Baseline agents.

These are *reference opponents* for measuring progress, not part of the learning
agent: the learner must beat them without inheriting any of their logic.
"""

from __future__ import annotations

import random
from typing import Optional

from .. import solver
from ..game import Action, Observation
from ..tiles import JOKER, NUM_TYPES, value_of

_EMPTY = [0] * NUM_TYPES


def best_play(obs: Observation, weights) -> Optional[list[int]]:
    """Max-weight legal play for this observation (None if nothing can be played)."""
    if not obs.melded[obs.player]:
        res = solver.solve(_EMPTY, obs.hand, weights, min_points=obs.rules.initial_meld,
                           with_arrangement=False)
    else:
        res = solver.solve(obs.table, obs.hand, weights, with_arrangement=False)
    if res is None or res.num_used == 0:
        return None
    return res.used


class Agent:
    name = "agent"

    def act(self, obs: Observation) -> Action:  # pragma: no cover - interface
        raise NotImplementedError


class RandomAgent(Agent):
    """Plays a random legal subset (random linear weights, perturb-and-MAP style)."""

    name = "random"

    def __init__(self, seed: Optional[int] = None, draw_prob: float = 0.25):
        self.rng = random.Random(seed)
        self.draw_prob = draw_prob

    def act(self, obs: Observation) -> Action:
        if self.rng.random() < self.draw_prob:
            return Action.draw()
        w = [self.rng.uniform(-1.0, 1.0) for _ in range(NUM_TYPES)]
        S = best_play(obs, w)
        return Action.draw() if S is None else Action.put(S)


class GreedyAgent(Agent):
    """"Play whenever you can": always plays the largest legal set of rack tiles.

    mode="tiles" maximises the number of tiles, mode="points" the face value.
    Ties are broken toward getting rid of high numbers. Draws only when stuck.
    """

    def __init__(self, mode: str = "tiles"):
        self.mode = mode
        self.name = f"greedy-{mode}"
        if mode == "tiles":
            self.w = [1.0 + 0.001 * value_of(t) for t in range(JOKER)] + [1.0]
        elif mode == "points":
            self.w = [float(value_of(t)) for t in range(JOKER)] + [0.5]
        else:
            raise ValueError(mode)

    def act(self, obs: Observation) -> Action:
        S = best_play(obs, self.w)
        return Action.draw() if S is None else Action.put(S)


def make_agent(spec: str, seed: int = 0) -> Agent:
    """Build an agent from a short name (used by multi-process runners)."""
    if spec == "random":
        return RandomAgent(seed=seed)
    if spec.startswith("greedy-"):
        return GreedyAgent(spec.split("-", 1)[1])
    raise ValueError(f"unknown agent {spec!r}")
