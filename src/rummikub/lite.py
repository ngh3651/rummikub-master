"""NumPy-free twin of ``features.encode`` and ``agents.value.ValueAgent``.

The browser beta runs this package in Pyodide without NumPy (smaller download), and
does the network's matrix products in JavaScript. Everything that decides *which*
move is played (candidates, features, draw expectation, tie order) is the same code
path as the NumPy agent; ``tests/test_lite.py`` checks both give the same features
and the same moves.
"""

from __future__ import annotations

import random
from typing import Callable, Optional, Sequence

from . import solver
from .agents.candidates import candidate_plays
from .agents import endgame as _endgame
from .agents.lookahead import Option, apply_threat, position_seed
from .game import Action, Observation, Rules
from .tiles import NUM_TYPES

Predict = Callable[[list[list[float]]], Sequence[float]]

_EMPTY = [0] * NUM_TYPES
_VALUES = [t % 13 + 1 for t in range(52)] + [30]
MAX_OPP = 3
DIM_V1 = 3 * 2 * NUM_TYPES + 7 + 3 * MAX_OPP
DIM_V2 = DIM_V1 + 3


def mobility_list(rules: Rules, hand: Sequence[int], table: Sequence[int], melded_me: bool) -> list[float]:
    hand = [int(c) for c in hand]
    n = sum(hand)
    if n == 0:
        return [0.0, 0.0, 1.0]
    if melded_me:
        res = solver.solve([int(c) for c in table], hand, None, with_arrangement=False)
    else:
        res = solver.solve(_EMPTY, hand, None, min_points=rules.initial_meld, with_arrangement=False)
    k = res.num_used if res is not None else 0
    return mobility_of(k, n)


def mobility_of(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 0.0, 1.0]
    return [k / 14.0, 1.0 if k > 0 else 0.0, 1.0 if k == n else 0.0]


def encode_list(rules: Rules, me: int, hand, table, melded, hand_sizes, pool_size: int,
                version: int = 2, mobility_k: Optional[int] = None) -> list[float]:
    deck = [rules.copies] * NUM_TYPES
    deck[-1] = rules.jokers
    unseen = [d - h - t for d, h, t in zip(deck, hand, table)]
    x: list[float] = []
    for arr in (hand, table, unseen):
        x.extend(1.0 if c >= 1 else 0.0 for c in arr)
        x.extend(1.0 if c >= 2 else 0.0 for c in arr)
    n = rules.num_players
    x.append(sum(hand) / 30.0)
    x.append(float(sum(h * v for h, v in zip(hand, _VALUES))) / 150.0)
    x.append(1.0 if melded[me] else 0.0)
    x.append(pool_size / 80.0)
    x.extend([1.0 if n == 2 else 0.0, 1.0 if n == 3 else 0.0, 1.0 if n == 4 else 0.0])
    for i in range(MAX_OPP):
        if i < n - 1:
            p = (me + 1 + i) % n
            x.extend([hand_sizes[p] / 30.0, 1.0 if melded[p] else 0.0, 1.0])
        else:
            x.extend([0.0, 0.0, 0.0])
    if version >= 2:
        x.extend(mobility_list(rules, hand, table, bool(melded[me])) if mobility_k is None
                 else mobility_of(mobility_k, sum(int(c) for c in hand)))
    return x


class LiteValueAgent:
    """Same decisions as ``ValueAgent``; ``predict`` maps feature rows to win probabilities."""

    name = "value"

    def __init__(self, predict: Predict, version: int = 2, n_random: int = 12,
                 epsilon: float = 0.0, seed: Optional[int] = None, take_wins: bool = True,
                 threat_worlds: int = 0, threat_top: int = 6, deterministic: bool = False,
                 endgame: bool = False):
        self.predict = predict
        self.version = version
        self.n_random = n_random
        self.epsilon = epsilon
        self.rng = random.Random(seed)
        self.take_wins = take_wins
        self.threat_worlds = threat_worlds
        self.threat_top = threat_top
        self.deterministic = deterministic
        # 2 players, empty pool: everything is known, read two plies ahead (endgame.py)
        self.endgame = endgame

    def _after_play(self, obs: Observation, S, mobility_k: Optional[int] = None) -> list[float]:
        me = obs.player
        hand = [h - s for h, s in zip(obs.hand, S)]
        table = [a + s for a, s in zip(obs.table, S)]
        melded = list(obs.melded)
        melded[me] = True
        sizes = list(obs.hand_sizes)
        sizes[me] = sum(hand)
        return encode_list(obs.rules, me, hand, table, melded, sizes, obs.pool_size, self.version, mobility_k)

    def _plays(self, obs: Observation, plays: list[list[int]]) -> list[list[float]]:
        """Features after each play; the largest next play after each comes from one call
        (solver.forced_mobilities), as in the NumPy agent."""
        ks: list = [None] * len(plays)
        if self.version >= 2:
            ks = solver.forced_mobilities([int(c) for c in obs.table], [int(c) for c in obs.hand], plays)
        return [self._after_play(obs, S, k) for S, k in zip(plays, ks)]

    def _after_draw(self, obs: Observation, tile: Optional[int], mobility_k: Optional[int] = None) -> list[float]:
        me = obs.player
        hand = list(obs.hand)
        sizes = list(obs.hand_sizes)
        pool = obs.pool_size
        if tile is not None:
            hand[tile] += 1
            sizes[me] += 1
            pool -= 1
        return encode_list(obs.rules, me, hand, obs.table, obs.melded, sizes, pool, self.version, mobility_k)

    def _value_after(self, view: Observation, S) -> float:
        x = self._after_draw(view, None) if S is None else self._after_play(view, S)
        return float(self.predict([x])[0])

    def _draws(self, obs: Observation, types: list[int]) -> list[list[float]]:
        """Features after drawing each of ``types``; the largest play after each draw comes
        from one batched solve (solver.mobility_draws), as in the NumPy agent."""
        ks: list = [None] * len(types)
        if self.version >= 2:
            melded = bool(obs.melded[obs.player])
            ks = solver.mobility_draws([int(c) for c in obs.table] if melded else _EMPTY,
                                       [int(c) for c in obs.hand], types,
                                       0 if melded else obs.rules.initial_meld)
        return [self._after_draw(obs, t, k) for t, k in zip(types, ks)]

    def draw_value(self, obs: Observation) -> float:
        if obs.pool_size == 0:
            return float(self.predict([self._after_draw(obs, None)])[0])
        unseen = obs.unseen
        types = [t for t in range(NUM_TYPES) if unseen[t] > 0]
        p = self.predict(self._draws(obs, types))
        w = [unseen[t] for t in types]
        return float(sum(float(a) * b for a, b in zip(p, w)) / sum(w))

    def analyse(self, obs: Observation, prune: bool = False) -> list[Option]:
        """Every candidate move with its value, risk and score, best first. ``prune=True``
        when only the best move is needed (fewer threat checks, same choice)."""
        rng = random.Random(position_seed(obs)) if self.deterministic else self.rng
        plays = candidate_plays(obs, rng, self.n_random)
        out = [Option(self.draw_value(obs), None)]
        if plays:
            n = sum(obs.hand)
            for v, S in zip(self.predict(self._plays(obs, plays)), plays):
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
        """[(score, play or None for draw)], best first (see ``ValueAgent.evaluate``)."""
        return [(o.score, o.play) for o in self.analyse(obs)]

    def act(self, obs: Observation) -> Action:
        # only the best move needs its exact score: an exploring move is drawn uniformly
        # from all the options, whatever their order
        options = self.analyse(obs, prune=True)
        choice = options[0].play
        if self.epsilon and not options[0].wins and self.rng.random() < self.epsilon:
            choice = self.rng.choice(options).play
        return Action.put(choice) if choice is not None else Action.draw()


class PureMLP:
    """Pure-Python forward pass (slow; for environments with neither NumPy nor JS)."""

    def __init__(self, params: list):
        self.params = params  # [W0 (rows of lists), b0, W1, b1, ...]

    def __call__(self, X: list[list[float]]) -> list[float]:
        import math

        out = []
        n_layers = len(self.params) // 2
        for x in X:
            h = x
            for i in range(n_layers):
                W, b = self.params[2 * i], self.params[2 * i + 1]
                z = list(b)
                for xi, row in zip(h, W):
                    if xi:
                        for j, w in enumerate(row):
                            z[j] += xi * w
                h = [max(0.0, v) for v in z] if i < n_layers - 1 else z
            out.append(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, h[0])))))
        return out
