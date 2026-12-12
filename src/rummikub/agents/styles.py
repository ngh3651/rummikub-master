"""More reference opponents with distinct playing styles (measuring sticks only).

The point of these bots is *coverage*: an agent that only beats one kind of opponent
has learned to exploit that opponent, not to play well. Each bot below stands for a
style that real players show, so the evaluation (``rummikub.ladder``) can check that
a learned agent beats all of them, not just ``greedy-tiles``.

None of this logic is ever used by the learning agent's decisions.

* ``human<P>`` (e.g. ``human50``): spots the full table rearrangement on P% of its
  turns (then plays like greedy-tiles); on the other turns it only does what casual
  players do (own sets, add to run ends / 3-groups, split a run, borrow an end tile),
  like ``casual-plus``. A rough model of a decent human who sometimes misses moves.
* ``hoarder``: after its initial meld it holds tiles back and only plays when it can
  lay down at least 3 tiles at once or go out. "Patient" style.
* ``joker-keeper``: greedy-tiles that never lets go of a joker unless that empties its
  rack (or it cannot otherwise make the initial meld).
"""

from __future__ import annotations

import random
from typing import Optional

from ..game import Action, Observation
from ..tiles import JOKER, value_of
from . import Agent, CasualAgent, GreedyAgent, best_play

_GREEDY_TILES_W = [1.0 + 0.001 * value_of(t) for t in range(JOKER)] + [1.0]


class SometimesSeesAgent(Agent):
    """Full rearrangement with probability ``p``, casual-plus otherwise."""

    def __init__(self, p: float = 0.5, seed: Optional[int] = None):
        self.p = p
        self.name = f"human{int(round(100 * p))}"
        self.rng = random.Random(seed)
        self.full = GreedyAgent("tiles")
        self.casual = CasualAgent(simple_rearrange=True)

    def act(self, obs: Observation) -> Action:
        return (self.full if self.rng.random() < self.p else self.casual).act(obs)


class HoarderAgent(Agent):
    """Plays only big chunks (>= min_tiles) or the final go-out play once melded."""

    def __init__(self, min_tiles: int = 3):
        self.min_tiles = min_tiles
        self.name = "hoarder" if min_tiles == 3 else f"hoarder{min_tiles}"

    def act(self, obs: Observation) -> Action:
        S = best_play(obs, _GREEDY_TILES_W)
        if S is None:
            return Action.draw()
        if not obs.melded[obs.player]:
            return Action.put(S)
        n = sum(S)
        if n >= self.min_tiles or n == sum(obs.hand) or obs.pool_size == 0:
            return Action.put(S)
        return Action.draw()


class JokerKeeperAgent(Agent):
    """greedy-tiles, except jokers stay on the rack unless they let it go out."""

    name = "joker-keeper"

    def __init__(self):
        self.no_joker_w = list(_GREEDY_TILES_W)
        self.no_joker_w[JOKER] = -100.0

    def act(self, obs: Observation) -> Action:
        full = best_play(obs, _GREEDY_TILES_W)
        if full is None:
            return Action.draw()
        if sum(full) == sum(obs.hand) or not obs.hand[JOKER]:
            return Action.put(full)
        S = best_play(obs, self.no_joker_w)
        if S is not None and S[JOKER] == 0:
            return Action.put(S)
        if not obs.melded[obs.player]:
            return Action.put(full)  # cannot make the initial meld without the joker
        return Action.draw()


STYLE_SPECS = ("human50", "human75", "hoarder", "joker-keeper")


def make_style(spec: str, seed: int = 0) -> Optional[Agent]:
    if spec.startswith("human") and spec[5:].isdigit():
        return SometimesSeesAgent(int(spec[5:]) / 100.0, seed=seed)
    if spec == "hoarder":
        return HoarderAgent()
    if spec.startswith("hoarder") and spec[7:].isdigit():
        return HoarderAgent(int(spec[7:]))
    if spec == "joker-keeper":
        return JokerKeeperAgent()
    if spec == "tactician":
        return TacticianAgent()
    if spec.startswith("tactician") and spec[9:].isdigit():
        return TacticianAgent(int(spec[9:]))
    return None


__all__ = ["SometimesSeesAgent", "HoarderAgent", "JokerKeeperAgent", "STYLE_SPECS", "make_style"]


class TacticianAgent(Agent):
    """Common human advice combined: keep jokers (joker-keeper) *and* hold small plays back
    (hoarder). The strongest hand-written bot here; still only a measuring stick."""

    def __init__(self, min_tiles: int = 3):
        self.keeper = JokerKeeperAgent()
        self.min_tiles = min_tiles
        self.name = "tactician" if min_tiles == 3 else f"tactician{min_tiles}"

    def act(self, obs: Observation) -> Action:
        a = self.keeper.act(obs)
        if a.is_draw or not obs.melded[obs.player]:
            return a
        n = sum(a.play)
        if n >= self.min_tiles or n == sum(obs.hand) or obs.pool_size == 0:
            return a
        return Action.draw()
