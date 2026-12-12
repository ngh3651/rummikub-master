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

from ..features import encode, version_of
from ..game import Action, Observation
from ..mlp import MLP
from ..tiles import NUM_TYPES
from .candidates import candidate_plays  # noqa: F401  (re-exported)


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
