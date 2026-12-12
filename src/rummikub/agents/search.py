"""Decision-time search on top of the learned value network (roadmap M4, stage B).

The plain value agent looks one move ahead: it scores the position right after each
candidate move. This agent "thinks" further, like an engine does at the board:

1. Ask the value agent for its candidates and keep the few best (``top_k``, only those
   within ``margin`` of the best). A move that empties the rack is played at once.
2. **Determinize** the hidden information ``determinizations`` times: deal the unseen
   tiles at random into the opponents' racks (their sizes are public) and the pool
   (random order). This is the uniform belief of ``belief.py``; a learned belief model
   can replace it later.
3. In every sampled world play each candidate, let every opponent answer with the value
   network's own policy (each opponent only uses *its* rack and the public table), and
   when it is our turn again score the best move we would then have (draw included, as
   an expectation over the tiles we cannot see). If someone goes out first, the result
   is exact (1 or 0).
4. Play the candidate with the best average. All candidates see the same sampled
   worlds (common random numbers), so the comparison is far less noisy than the
   individual estimates.

No strategy is added: the only ingredients are the rules, sampling of what we cannot
see, and the learned network. Our own decisions never peek at the sampled hidden
tiles, so the usual "strategy fusion" problem of determinized search does not arise
for our moves; the approximations are the belief (uniform) and the opponent model
(the network's own policy).
"""

from __future__ import annotations

import random
from typing import Optional

import numpy as np

from ..game import Action, GameState, Observation
from ..mlp import MLP
from ..tiles import NUM_TYPES, tiles_from_counts
from .value import ValueAgent


def _trailing_passes(obs: Observation) -> int:
    k = 0
    for ev in reversed(obs.history):
        if ev.kind != "pass":
            break
        k += 1
    return k


def determinize(obs: Observation, rng: random.Random) -> GameState:
    """A full game state consistent with everything ``obs.player`` can see."""
    n = obs.rules.num_players
    me = obs.player
    unseen = tiles_from_counts(obs.unseen)
    rng.shuffle(unseen)
    hands: list[list[int]] = []
    k = 0
    for p in range(n):
        if p == me:
            hands.append(list(obs.hand))
            continue
        h = [0] * NUM_TYPES
        for t in unseen[k:k + obs.hand_sizes[p]]:
            h[t] += 1
        k += obs.hand_sizes[p]
        hands.append(h)
    pool = unseen[k:]
    assert len(pool) == obs.pool_size, "observation is inconsistent"
    return GameState(rules=obs.rules, hands=hands, table=list(obs.table), pool=pool,
                     melded=list(obs.melded), current=me, turn=obs.turn,
                     passes_in_a_row=_trailing_passes(obs))


def _copy(g: GameState) -> GameState:
    return GameState(rules=g.rules, hands=[list(h) for h in g.hands], table=list(g.table),
                     pool=list(g.pool), melded=list(g.melded), current=g.current, turn=g.turn,
                     passes_in_a_row=g.passes_in_a_row)


class SearchAgent:
    name = "search"

    def __init__(self, net: MLP, top_k: int = 4, determinizations: int = 12, margin: float = 0.2,
                 n_random: int = 12, opp_n_random: int = 4, opp_draw_samples: int = 6,
                 leaf_n_random: int = 6, leaf_draw_samples: Optional[int] = 10,
                 hold_jokers: bool = False, leaf: str = "me", seed: Optional[int] = None):
        self.base = ValueAgent(net, n_random=n_random, seed=seed, hold_jokers=hold_jokers)
        self.net = net
        self.top_k = top_k
        self.determinizations = determinizations
        self.margin = margin
        self.opp_n_random = opp_n_random
        self.opp_draw_samples = opp_draw_samples
        self.leaf_n_random = leaf_n_random
        self.leaf_draw_samples = leaf_draw_samples
        self.hold_jokers = hold_jokers
        # leaf="me": score our best move at our next turn (any number of players).
        # leaf="opp" (2 players): 1 - the opponent's own estimate of its reply. Cheaper,
        # so more sampled worlds fit in the same time.
        self.leaf = leaf
        self.rng = random.Random(seed)
        self.last: list[tuple[float, float, Optional[list[int]]]] = []  # (1-ply, searched, move)

    def _sim_agent(self, seed: int, n_random: int, draw_samples: Optional[int]) -> ValueAgent:
        return ValueAgent(self.net, n_random=n_random, seed=seed, draw_samples=draw_samples,
                          hold_jokers=self.hold_jokers)

    def _rollout(self, world: GameState, me: int, move: Optional[list[int]], seed: int) -> float:
        g = _copy(world)
        g.step(Action.draw() if move is None else Action.put(move))
        k = 0
        opp_value = None
        while not g.done and g.current != me:
            opp = self._sim_agent(seed * 17 + k, self.opp_n_random, self.opp_draw_samples)
            v, S = opp.evaluate(g.observation(g.current))[0]
            g.step(Action.draw() if S is None else Action.put(S))
            opp_value = v
            k += 1
        if g.done:
            return g.rewards()[me]
        if self.leaf == "opp" and g.rules.num_players == 2 and opp_value is not None:
            return 1.0 - opp_value
        leaf = self._sim_agent(seed * 17 + 999, self.leaf_n_random, self.leaf_draw_samples)
        return leaf.evaluate(g.observation(me))[0][0]

    def act(self, obs: Observation) -> Action:
        scored = self.base.evaluate(obs)
        self.last = [(v, v, S) for v, S in scored]
        for _, S in scored:
            if S is not None and sum(S) == sum(obs.hand):
                return Action.put(S)  # going out wins the game
        best = scored[0][0]
        cands = [(v, S) for v, S in scored[: self.top_k] if v >= best - self.margin]
        if len(cands) == 1:
            return Action.draw() if cands[0][1] is None else Action.put(cands[0][1])
        totals = np.zeros(len(cands))
        for d in range(self.determinizations):
            world = determinize(obs, self.rng)
            seed = self.rng.randrange(1 << 30)
            for i, (_, S) in enumerate(cands):
                totals[i] += self._rollout(world, obs.player, S, seed)
        means = totals / self.determinizations
        self.last = sorted([(v, float(m), S) for (v, S), m in zip(cands, means)], key=lambda x: -x[1])
        choice = cands[int(np.argmax(means))][1]
        return Action.draw() if choice is None else Action.put(choice)


def parse_options(text: str) -> tuple[str, dict[str, str]]:
    path, _, query = text.partition("?")
    opts = dict(kv.split("=", 1) for kv in query.split("&") if kv)
    return path, opts


def make_search_agent(text: str, seed: int = 0) -> SearchAgent:
    """``models/x.npz?k=4&d=12&m=0.2&hj=1&leaf=opp`` -> SearchAgent."""
    path, o = parse_options(text)
    return SearchAgent(MLP.load(path), top_k=int(o.get("k", 4)), determinizations=int(o.get("d", 12)),
                       margin=float(o.get("m", 0.2)), hold_jokers=o.get("hj", "0") == "1",
                       leaf_draw_samples=int(o["lds"]) if "lds" in o else 10, leaf=o.get("leaf", "me"),
                       seed=seed)


__all__ = ["SearchAgent", "determinize", "make_search_agent", "parse_options"]
