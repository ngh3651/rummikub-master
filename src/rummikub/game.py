"""Game state and rules (official Rummikub rules, configurable for app variants).

Key modelling choice: because players may freely rearrange the whole table during
their turn, the table is fully described by the *multiset* of tiles on it. A play is
therefore just "which tiles from my rack do I add", and it is legal iff the new table
multiset can be split into valid sets (checked exactly by ``solver``).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional

from . import solver
from .tiles import (
    JOKER,
    NUM_TYPES,
    Counts,
    add_counts,
    format_counts,
    full_deck,
    is_subset,
    rack_value,
    sub_counts,
    tiles_from_counts,
    total,
)


@dataclass(frozen=True)
class Rules:
    num_players: int = 4
    hand_size: int = 14
    copies: int = 2                 # copies of each coloured number
    jokers: int = 2
    initial_meld: int = 30          # points needed for the first play (0 disables)
    joker_penalty: int = 30         # rack value of a joker at the end
    max_turns: int = 2000           # safety valve; real games end long before

    @property
    def deck_size(self) -> int:
        return 52 * self.copies + self.jokers


@dataclass(frozen=True)
class Action:
    """``play`` is a count vector of rack tiles to put on the table; None means draw/pass."""

    play: Optional[tuple[int, ...]] = None

    @staticmethod
    def draw() -> "Action":
        return Action(None)

    @staticmethod
    def put(counts) -> "Action":
        return Action(tuple(counts))

    @property
    def is_draw(self) -> bool:
        return self.play is None

    def __str__(self) -> str:
        return "DRAW" if self.play is None else f"PLAY[{format_counts(self.play)}]"


@dataclass
class Event:
    player: int
    kind: str              # "play" | "draw" | "pass"
    tiles: Optional[tuple[int, ...]] = None  # tiles played (public); drawn tile is private


@dataclass
class Observation:
    """Everything one player is allowed to know."""

    player: int
    rules: Rules
    hand: Counts
    table: Counts
    melded: list[bool]
    hand_sizes: list[int]
    pool_size: int
    turn: int
    history: list[Event]

    @property
    def unseen(self) -> Counts:
        """Tiles this player cannot see: opponents' racks + pool."""
        deck = full_deck(self.rules.copies, self.rules.jokers)
        return sub_counts(deck, add_counts(self.hand, self.table))


class IllegalMove(ValueError):
    pass


@dataclass
class GameState:
    rules: Rules
    hands: list[Counts]
    table: Counts
    pool: list[int]               # face-down tiles, drawn from the end
    melded: list[bool]
    current: int = 0
    turn: int = 0
    passes_in_a_row: int = 0      # only counts once the pool is empty
    done: bool = False
    winners: list[int] = field(default_factory=list)
    history: list[Event] = field(default_factory=list)
    # duplicate measurement: odd seats draw from the front of the pool, even seats from the end
    split_draws: bool = False

    # ------------------------------------------------------------------ setup
    @classmethod
    def new(cls, rules: Rules = Rules(), seed: Optional[int] = None, first_player: int = 0,
            split_draws: bool = False) -> "GameState":
        """``split_draws``: for duplicate matches (arena.run_duplicate_parallel). The pool is a
        uniformly shuffled sequence, so a tile taken from its front is as random as one taken
        from its end, and nobody sees the order: the game is unchanged. But each seat's draws
        then no longer depend on what the other seat did, so swapping the racks between two
        agents swaps all of the deal's luck, the draws included."""
        rng = random.Random(seed)
        pool = tiles_from_counts(full_deck(rules.copies, rules.jokers))
        rng.shuffle(pool)
        hands = []
        for _ in range(rules.num_players):
            hand = [0] * NUM_TYPES
            for _ in range(rules.hand_size):
                hand[pool.pop()] += 1
            hands.append(hand)
        return cls(
            rules=rules,
            hands=hands,
            table=[0] * NUM_TYPES,
            pool=pool,
            melded=[rules.initial_meld <= 0] * rules.num_players,
            current=first_player,
            split_draws=split_draws,
        )

    # ------------------------------------------------------------------ queries
    def observation(self, player: Optional[int] = None) -> Observation:
        p = self.current if player is None else player
        return Observation(
            player=p,
            rules=self.rules,
            hand=list(self.hands[p]),
            table=list(self.table),
            melded=list(self.melded),
            hand_sizes=[total(h) for h in self.hands],
            pool_size=len(self.pool),
            turn=self.turn,
            history=list(self.history),
        )

    def is_legal(self, action: Action, player: Optional[int] = None) -> bool:
        try:
            self._check(action, self.current if player is None else player)
            return True
        except IllegalMove:
            return False

    def _check(self, action: Action, p: int) -> None:
        if self.done:
            raise IllegalMove("game is over")
        if action.is_draw:
            return
        S = list(action.play)
        if len(S) != NUM_TYPES or min(S) < 0:
            raise IllegalMove("malformed play")
        if total(S) == 0:
            raise IllegalMove("a play must place at least one tile")
        if not is_subset(S, self.hands[p]):
            raise IllegalMove("play uses tiles not on the rack")
        if not self.melded[p]:
            # initial meld: new sets from own tiles only, worth >= initial_meld points
            if not solver.can_meld(S, self.rules.initial_meld):
                raise IllegalMove(f"initial meld must be valid sets worth >= {self.rules.initial_meld}")
        else:
            if not solver.can_arrange(add_counts(self.table, S)):
                raise IllegalMove("table cannot be arranged into valid sets")

    # ------------------------------------------------------------------ transitions
    def step(self, action: Action) -> None:
        p = self.current
        self._check(action, p)
        if action.is_draw:
            if self.pool:
                self.hands[p][self.pool.pop(0) if self.split_draws and p % 2 else self.pool.pop()] += 1
                self.history.append(Event(p, "draw"))
                self.passes_in_a_row = 0
            else:
                self.history.append(Event(p, "pass"))
                self.passes_in_a_row += 1
        else:
            S = list(action.play)
            self.hands[p] = sub_counts(self.hands[p], S)
            self.table = add_counts(self.table, S)
            self.melded[p] = True
            self.history.append(Event(p, "play", tuple(S)))
            self.passes_in_a_row = 0
            if total(self.hands[p]) == 0:
                self.done = True
                self.winners = [p]
        self.turn += 1
        if not self.done:
            if self.passes_in_a_row >= self.rules.num_players or self.turn >= self.rules.max_turns:
                self._finish_by_rack_value()
            else:
                self.current = (self.current + 1) % self.rules.num_players

    def _finish_by_rack_value(self) -> None:
        vals = [rack_value(h, self.rules.joker_penalty) for h in self.hands]
        best = min(vals)
        self.done = True
        self.winners = [i for i, v in enumerate(vals) if v == best]

    # ------------------------------------------------------------------ results
    def rewards(self) -> list[float]:
        """Win-probability style reward: 1 for the winner (split on ties), else 0."""
        if not self.done:
            raise RuntimeError("game not finished")
        share = 1.0 / len(self.winners)
        return [share if i in self.winners else 0.0 for i in range(self.rules.num_players)]

    def scores(self) -> list[int]:
        """Official-style scoring: losers lose their rack value; a single winner gains
        the sum of the differences to every loser (= sum of rack values if they went out)."""
        if not self.done:
            raise RuntimeError("game not finished")
        vals = [rack_value(h, self.rules.joker_penalty) for h in self.hands]
        out = [-v for v in vals]
        if len(self.winners) == 1:
            w = self.winners[0]
            out[w] = sum(v - vals[w] for i, v in enumerate(vals) if i != w)
        return out

    def tile_count(self) -> int:
        return sum(total(h) for h in self.hands) + total(self.table) + len(self.pool)

    def __str__(self) -> str:
        lines = [f"turn {self.turn}, to move: P{self.current}, pool {len(self.pool)}"]
        lines.append(f"table: {format_counts(self.table)}")
        for i, h in enumerate(self.hands):
            lines.append(f"P{i}{'*' if self.melded[i] else ' '} ({total(h):2d}): {format_counts(h)}")
        return "\n".join(lines)


def play_game(agents, rules: Rules = Rules(), seed: Optional[int] = None, first_player: int = 0,
              verbose: bool = False, split_draws: bool = False) -> GameState:
    """Run one game. ``agents[i].act(observation) -> Action``."""
    g = GameState.new(rules, seed=seed, first_player=first_player, split_draws=split_draws)
    while not g.done:
        obs = g.observation()
        action = agents[g.current].act(obs)
        if verbose:
            print(f"P{g.current}: {action}")
        g.step(action)
    return g
