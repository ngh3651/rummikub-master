"""Learned after-state value agent (roadmap M3).

Each turn:
1. **Candidates**: the exact solver is asked for the best legal play under several
   weight vectors: "+1 for every tile" (play as much as possible) and random
   "keep these tiles back" vectors (+1 for tiles to play, -1 for tiles to keep).
   This proposes plays of every size, including holding tiles back, without any
   opinion about which is good. Drawing is always a candidate.
2. **Evaluation**: the value network scores the after-state of every candidate.
   Drawing is scored as the expectation over the tile that will be drawn, which
   from this player's view is uniform over the unseen copies.
3. The best-scoring candidate is played (epsilon-greedy during self-play).

Everything that resembles strategy (keep the joker? hold a run back? draw on
purpose?) is left to the value network, which learns it from game outcomes.
"""

from __future__ import annotations

import random
from typing import Optional

import numpy as np

from .. import solver
from ..features import encode, version_of
from ..game import Action, Observation
from ..mlp import MLP
from ..tiles import JOKER, NUM_TYPES

_EMPTY = [0] * NUM_TYPES


def candidate_plays(obs: Observation, rng: random.Random, n_random: int,
                    hold_jokers: bool = False) -> list[list[int]]:
    hand = obs.hand
    me = obs.player
    present = [t for t in range(NUM_TYPES) if hand[t]]
    weight_sets = [[1.0] * NUM_TYPES]
    if hold_jokers and hand[JOKER]:
        # the largest play that keeps the wildcards on the rack (an option, not advice)
        weight_sets.append([1.0] * JOKER + [-1.0])
    for _ in range(n_random):
        keep_p = rng.uniform(0.1, 0.8)
        w = [1.0 + 0.01 * rng.random() for _ in range(NUM_TYPES)]
        for t in present:
            if rng.random() < keep_p:
                w[t] = -1.0
        weight_sets.append(w)
    seen: dict[tuple, list[int]] = {}
    for w in weight_sets:
        if not obs.melded[me]:
            res = solver.solve(_EMPTY, hand, w, min_points=obs.rules.initial_meld, with_arrangement=False)
        else:
            res = solver.solve(obs.table, hand, w, with_arrangement=False)
        if res is not None and res.num_used:
            seen.setdefault(tuple(res.used), res.used)
    return list(seen.values())


class ValueAgent:
    name = "value"

    def __init__(self, net: MLP, n_random: int = 12, epsilon: float = 0.0,
                 seed: Optional[int] = None, draw_samples: Optional[int] = None,
                 hold_jokers: bool = False):
        self.net = net
        self.version = version_of(net.params[0].shape[0])
        self.n_random = n_random
        self.epsilon = epsilon
        self.rng = random.Random(seed)
        # None = exact expectation over every unseen tile type; k = average over k sampled
        # draws (cheaper; used for simulated players inside search)
        self.draw_samples = draw_samples
        self.hold_jokers = hold_jokers

    # -- after-state features ---------------------------------------------------
    def _after_play(self, obs: Observation, S) -> np.ndarray:
        me = obs.player
        hand = [h - s for h, s in zip(obs.hand, S)]
        table = [a + s for a, s in zip(obs.table, S)]
        melded = list(obs.melded)
        melded[me] = True
        sizes = list(obs.hand_sizes)
        sizes[me] = sum(hand)
        return encode(obs.rules, me, hand, table, melded, sizes, obs.pool_size, self.version)

    def _after_draw(self, obs: Observation, tile: Optional[int]) -> np.ndarray:
        me = obs.player
        hand = list(obs.hand)
        sizes = list(obs.hand_sizes)
        pool = obs.pool_size
        if tile is not None:
            hand[tile] += 1
            sizes[me] += 1
            pool -= 1
        return encode(obs.rules, me, hand, obs.table, obs.melded, sizes, pool, self.version)

    def draw_value(self, obs: Observation) -> float:
        if obs.pool_size == 0:
            return float(self.net.predict(self._after_draw(obs, None))[0])
        unseen = obs.unseen
        types = [t for t in range(NUM_TYPES) if unseen[t] > 0]
        if self.draw_samples and self.draw_samples < len(types):
            drawn = self.rng.choices(types, weights=[unseen[t] for t in types], k=self.draw_samples)
            X = np.stack([self._after_draw(obs, t) for t in drawn])
            return float(self.net.predict(X).mean())
        X = np.stack([self._after_draw(obs, t) for t in types])
        p = self.net.predict(X)
        w = np.array([unseen[t] for t in types], dtype=np.float64)
        return float((p * w).sum() / w.sum())

    def evaluate(self, obs: Observation) -> list[tuple[float, Optional[list[int]]]]:
        """[(estimated win probability, play or None for draw)], best first."""
        plays = candidate_plays(obs, self.rng, self.n_random, self.hold_jokers)
        out: list[tuple[float, Optional[list[int]]]] = [(self.draw_value(obs), None)]
        if plays:
            X = np.stack([self._after_play(obs, S) for S in plays])
            for v, S in zip(self.net.predict(X), plays):
                out.append((float(v), S))
        out.sort(key=lambda x: -x[0])
        return out

    def act(self, obs: Observation) -> Action:
        scored = self.evaluate(obs)
        if self.epsilon and self.rng.random() < self.epsilon:
            _, choice = self.rng.choice(scored)
        else:
            _, choice = scored[0]
        return Action.draw() if choice is None else Action.put(choice)
