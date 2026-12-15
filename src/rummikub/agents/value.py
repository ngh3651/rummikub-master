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

Exact consequences of the rules are not left to the network (``lookahead.py``): a play
that empties the rack is a win (value 1, always taken), ``threat_worlds > 0`` checks
whether an opponent could go out right after each of the best moves, and
``deterministic=True`` makes the move a function of the position alone.
"""

from __future__ import annotations

import random
from typing import Optional

import numpy as np

from ..features import draw_mobilities, encode, encode_draws, play_mobilities, version_of
from ..game import Action, Observation
from ..mlp import MLP
from ..tiles import NUM_TYPES
from .candidates import candidate_plays  # noqa: F401  (re-exported)
from . import endgame as _endgame
from .lookahead import Option, apply_threat, position_seed


class ValueAgent:
    name = "value"

    def __init__(self, net: MLP, n_random: int = 12, epsilon: float = 0.0,
                 seed: Optional[int] = None, draw_samples: Optional[int] = None,
                 hold_jokers: bool = False, take_wins: bool = True, threat_worlds: int = 0,
                 threat_top: int = 6, deterministic: bool = False, endgame: bool = False):
        self.net = net
        self.version = version_of(net.params[0].shape[0])
        self.n_random = n_random
        self.epsilon = epsilon
        self.rng = random.Random(seed)
        # None = exact expectation over every unseen tile type; k = average over k sampled
        # draws (cheaper; used for simulated players inside search)
        self.draw_samples = draw_samples
        self.hold_jokers = hold_jokers
        # rules-exact parts (lookahead.py): a go-out is a win; opponents' immediate wins;
        # seed every random choice of a decision from the position itself
        self.take_wins = take_wins
        self.threat_worlds = threat_worlds
        self.threat_top = threat_top
        self.deterministic = deterministic
        # 2 players, empty pool: everything is known, read two plies ahead (endgame.py)
        self.endgame = endgame
        self.last_draw: Optional[tuple] = None

    # -- after-state features ---------------------------------------------------
    def _after_play(self, obs: Observation, S, mobility_k: Optional[int] = None) -> np.ndarray:
        me = obs.player
        hand = [h - s for h, s in zip(obs.hand, S)]
        table = [a + s for a, s in zip(obs.table, S)]
        melded = list(obs.melded)
        melded[me] = True
        sizes = list(obs.hand_sizes)
        sizes[me] = sum(hand)
        return encode(obs.rules, me, hand, table, melded, sizes, obs.pool_size, self.version, mobility_k)

    def _plays(self, obs: Observation, plays: list[list[int]]) -> np.ndarray:
        """Features after each play; the largest next play after each comes from one call
        (features.play_mobilities)."""
        ks = (play_mobilities(obs.hand, obs.table, plays) if self.version >= 2 else [None] * len(plays))
        return np.stack([self._after_play(obs, S, k) for S, k in zip(plays, ks)])

    def _after_draw(self, obs: Observation, tile: Optional[int], mobility_k: Optional[int] = None) -> np.ndarray:
        me = obs.player
        hand = list(obs.hand)
        sizes = list(obs.hand_sizes)
        pool = obs.pool_size
        if tile is not None:
            hand[tile] += 1
            sizes[me] += 1
            pool -= 1
        return encode(obs.rules, me, hand, obs.table, obs.melded, sizes, pool, self.version, mobility_k)

    def _draws(self, obs: Observation, types: list[int]) -> np.ndarray:
        """Features after drawing each of ``types`` (features.encode_draws); the largest play
        after each draw comes from one batched solve (features.draw_mobilities)."""
        ks = (draw_mobilities(obs.rules, obs.hand, obs.table, obs.melded[obs.player], types)
              if self.version >= 2 else None)
        return encode_draws(obs.rules, obs.player, obs.hand, obs.table, obs.melded, obs.hand_sizes,
                            obs.pool_size, self.version, types, ks)

    def _value_after(self, view: Observation, S) -> float:
        x = self._after_draw(view, None) if S is None else self._after_play(view, S)
        return float(self.net.predict(x)[0])

    def draw_value(self, obs: Observation, rng: Optional[random.Random] = None) -> float:
        if obs.pool_size == 0:
            return float(self.net.predict(self._after_draw(obs, None))[0])
        unseen = obs.unseen
        types = [t for t in range(NUM_TYPES) if unseen[t] > 0]
        if self.draw_samples and self.draw_samples < len(types):
            drawn = (rng or self.rng).choices(types, weights=[unseen[t] for t in types], k=self.draw_samples)
            return float(self.net.predict(self._draws(obs, drawn)).mean())
        p = self.net.predict(self._draws(obs, types))
        self.last_draw = (types, p)  # the value after each possible draw (train.py: expected backups)
        w = np.array([unseen[t] for t in types], dtype=np.float64)
        return float((p * w).sum() / w.sum())

    def analyse(self, obs: Observation, prune: bool = False) -> list[Option]:
        """Every candidate move with its value, risk and score, best first. ``prune=True``
        when only the best move is needed (fewer threat checks, same choice)."""
        rng = random.Random(position_seed(obs)) if self.deterministic else self.rng
        plays = candidate_plays(obs, rng, self.n_random, self.hold_jokers)
        out = [Option(self.draw_value(obs, rng), None)]
        if plays:
            n = sum(obs.hand)
            for v, S in zip(self.net.predict(self._plays(obs, plays)), plays):
                wins = self.take_wins and sum(S) == n
                out.append(Option(1.0 if wins else float(v), S, wins=wins))
        out.sort(key=lambda o: (-o.score, not o.wins))  # a win first, even against a saturated 1.0
        if self.endgame and _endgame.applies(obs) and not out[0].wins:
            extra = _endgame.points_play(obs)
            if extra is not None and all(o.play != extra for o in out):
                out.append(Option(self._value_after(obs, extra), extra))
            _endgame.rescore(obs, out, self._value_after, rng)
        elif self.threat_worlds:
            apply_threat(obs, out, rng, self.threat_worlds, self.threat_top, prune=prune)
        return out

    def evaluate(self, obs: Observation) -> list[tuple[float, Optional[list[int]]]]:
        """[(score, play or None for draw)], best first. The score is the estimated win
        probability (1.0 for a play that empties the rack), times the chance that no
        opponent can go out right after the move when the threat check is on."""
        return [(o.score, o.play) for o in self.analyse(obs)]

    def act(self, obs: Observation) -> Action:
        # only the best move needs its exact score: an exploring move is drawn uniformly
        # from all the options, whatever their order
        options = self.analyse(obs, prune=True)
        choice = options[0].play
        # exploration never gives away a win that is on the table
        if self.epsilon and not options[0].wins and self.rng.random() < self.epsilon:
            choice = self.rng.choice(options).play
        return Action.draw() if choice is None else Action.put(choice)
