"""Baseline agents.

These are *reference opponents* for measuring progress, not part of the learning
agent: the learner must beat them without inheriting any of their logic.
"""

from __future__ import annotations

import random
from typing import Optional

from .. import solver
from ..sets import is_valid_placed_set, is_valid_set
from ..game import Action, Observation
from ..tiles import JOKER, MAX_VALUE, NUM_COLORS, NUM_TYPES, color_of, sub_counts, tile_type, value_of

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


class CasualAgent(Agent):
    """Rough model of an occasional human player (a measuring stick, not a strategy).

    It never rearranges the table. Each turn it (1) lays down the largest group of
    new sets it can make from its own rack, then (2) adds single rack tiles to the
    ends of runs or as the 4th tile of a 3-group already on the table. It draws when
    neither finds anything.
    """

    name = "casual"

    def __init__(self, simple_rearrange: bool = False):
        # simple_rearrange=True adds the two rearrangements casual players use most:
        # splitting a run to insert a tile, and borrowing a tile from a run end / 4-group.
        self.simple_rearrange = simple_rearrange
        if simple_rearrange:
            self.name = "casual-plus"

    def act(self, obs: Observation) -> Action:
        if not obs.melded[obs.player]:
            res = solver.solve(_EMPTY, obs.hand, None, min_points=obs.rules.initial_meld,
                               with_arrangement=False)
            if res is None or res.num_used == 0:
                return Action.draw()
            return Action.put(res.used)
        play = [0] * NUM_TYPES
        own = solver.solve(_EMPTY, obs.hand, None, with_arrangement=False)
        if own is not None and own.num_used:
            play = list(own.used)
        rest = sub_counts(obs.hand, play)
        table_sets = solver.arrange(obs.table) or []
        changed = True
        while changed:
            changed = False
            for st in table_sets:
                reps = [rep for _, rep in st]
                cols = {color_of(r) for r in reps}
                vals = sorted(value_of(r) for r in reps)
                if len(cols) == 1 and len(set(vals)) == len(vals):  # run
                    col = next(iter(cols))
                    for v in (vals[0] - 1, vals[-1] + 1):
                        if 1 <= v <= MAX_VALUE:
                            t = tile_type(col, v)
                            if rest[t] > 0:
                                rest[t] -= 1
                                play[t] += 1
                                st.append((t, t))
                                changed = True
                                break
                elif len(st) == 3:  # group of 3 -> add the missing colour
                    for col in range(NUM_COLORS):
                        t = tile_type(col, vals[0])
                        if col not in cols and rest[t] > 0:
                            rest[t] -= 1
                            play[t] += 1
                            st.append((t, t))
                            changed = True
                            break
            if not changed and self.simple_rearrange:
                changed = self._split_insert(table_sets, rest, play) or self._borrow(table_sets, rest, play)
        if sum(play) == 0:
            return Action.draw()
        return Action.put(play)

    @staticmethod
    def _split_insert(table_sets, rest, play) -> bool:
        """[R3 R4 R5 R6 R7] + R5 -> [R3 R4 R5] [R5 R6 R7]."""
        for idx, st in enumerate(table_sets):
            reps = sorted(st, key=lambda p: value_of(p[1]))
            cols = {color_of(r) for _, r in reps}
            vals = [value_of(r) for _, r in reps]
            if len(cols) != 1 or len(set(vals)) != len(vals) or len(reps) < 5:
                continue
            col = next(iter(cols))
            for pos in range(2, len(reps) - 2):
                t = tile_type(col, vals[pos])
                if rest[t] > 0:
                    left, right = reps[: pos + 1], [(t, t)] + reps[pos + 1:]
                    if is_valid_placed_set(left) and is_valid_placed_set(right):
                        rest[t] -= 1
                        play[t] += 1
                        table_sets[idx] = left
                        table_sets.append(right)
                        return True
        return False

    @staticmethod
    def _borrow(table_sets, rest, play) -> bool:
        """Take an end tile of a 4+ run (or a tile of a 4-group) to make a new set with two rack tiles."""
        hand_tiles = [t for t in range(JOKER) for _ in range(rest[t])]
        for idx, st in enumerate(table_sets):
            if len(st) < 4:
                continue
            reps = sorted(st, key=lambda p: value_of(p[1]))
            is_run = len({color_of(r) for _, r in reps}) == 1
            options = [0, len(reps) - 1] if is_run else list(range(len(reps)))
            for k in options:
                borrowed = reps[k]
                if borrowed[0] == JOKER:
                    continue
                remaining = reps[:k] + reps[k + 1:]
                if not is_valid_placed_set(remaining):
                    continue
                for i in range(len(hand_tiles)):
                    for j in range(i + 1, len(hand_tiles)):
                        a, b = hand_tiles[i], hand_tiles[j]
                        if is_valid_set([borrowed[0], a, b]):
                            for t in (a, b):
                                rest[t] -= 1
                                play[t] += 1
                            table_sets[idx] = remaining
                            table_sets.append([borrowed, (a, a), (b, b)])
                            return True
        return False


def make_agent(spec: str, seed: int = 0) -> Agent:
    """Build an agent from a short name (used by multi-process runners).

    ``value:<model.npz>[?t=24&det=1]`` is the learned agent (options: see below);
    ``search:<model.npz>[?k=4&d=16]`` the same network with decision-time search. See
    ``styles.py`` for the style bots.
    """
    from .styles import make_style

    style = make_style(spec, seed=seed)
    if style is not None:
        return style
    if spec == "random":
        return RandomAgent(seed=seed)
    if spec == "casual":
        return CasualAgent()
    if spec == "casual-plus":
        return CasualAgent(simple_rearrange=True)
    if spec.startswith("value:"):
        from ..mlp import MLP
        from .search import parse_options
        from .value import ValueAgent

        path, opts = parse_options(spec.split(":", 1)[1])
        # value:<model.npz>?t=24&det=1&eg=1  (t = threat worlds, tk = options checked, det = same
        # position -> same move, eg = 2-player empty-pool endgame search, go=0 = old behaviour
        # that may skip a winning go-out, n = candidates)
        return ValueAgent(MLP.load(path), seed=seed, hold_jokers=opts.get("hj", "0") == "1",
                          n_random=int(opts.get("n", 12)), take_wins=opts.get("go", "1") == "1",
                          threat_worlds=int(opts.get("t", 0)), threat_top=int(opts.get("tk", 6)),
                          deterministic=opts.get("det", "0") == "1", endgame=opts.get("eg", "0") == "1")
    if spec.startswith("search:"):
        from .search import make_search_agent

        return make_search_agent(spec.split(":", 1)[1], seed=seed)
    if spec.startswith("greedy-"):
        return GreedyAgent(spec.split("-", 1)[1])
    raise ValueError(f"unknown agent {spec!r}")
