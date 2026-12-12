"""Candidate plays for the value agents (numpy-free, so it also runs in the browser).

The exact solver is asked for the best legal play under several weight vectors:
"+1 for every tile" (play as much as possible) and random "keep these tiles back"
vectors (+1 for tiles to play, -1 for tiles to keep). This proposes plays of every
size, including holding tiles back, without any opinion about which is good.
"""

from __future__ import annotations

import random

from .. import solver
from ..game import Observation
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
