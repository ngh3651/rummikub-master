"""Head-to-head evaluation with seat rotation and confidence intervals.

``run_duplicate_parallel`` is the low-noise format for 2 players (PLAN_V2 stage 0): every
deal is played twice with the racks swapped between the agents, the same seat moving
first, like duplicate bridge, and the confidence interval is computed over deals, not
games. With one shared draw pile, swapping the racks does not swap the draws: every play
instead of a draw shifts which tile goes to whom, so after a few turns the two games of a
deal had independent luck (measured: no narrower interval). So each seat draws from its
own end of the shuffled pool (``GameState.split_draws``), which leaves the game itself
unchanged and makes the swap complete.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .game import Rules, play_game


def wilson(wins: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = wins / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass
class MatchResult:
    names: list[str]
    games: int
    wins: list[float]
    mean_turns: float
    seconds: float
    game_scores: Optional[list[float]] = None   # agent 0's result in each game, in game order

    def summary(self) -> str:
        lines = [f"{self.games} games, {self.mean_turns:.1f} turns/game, "
                 f"{1000 * self.seconds / max(1, self.games):.1f} ms/game (wall)"]
        for name, w in zip(self.names, self.wins):
            lo, hi = wilson(w, self.games)
            lines.append(f"  {name:16s} win {w / self.games:6.1%}  (95% CI {lo:.1%}-{hi:.1%})")
        return "\n".join(lines)


def run_match(agents, games: int, rules: Rules | None = None, seed: int = 0) -> MatchResult:
    """Every game rotates who sits first so no agent profits from the seat."""
    n = len(agents)
    rules = rules or Rules(num_players=n)
    wins = [0.0] * n
    turns = 0
    t0 = time.perf_counter()
    for g in range(games):
        first = g % n
        state = play_game(agents, rules, seed=seed + g, first_player=first)
        for i, r in enumerate(state.rewards()):
            wins[i] += r
        turns += state.turn
    return MatchResult([a.name for a in agents], games, wins, turns / max(1, games), time.perf_counter() - t0)


def _play_one(args):
    specs, rules, seed, first = args
    from .agents import make_agent

    agents = [make_agent(sp, seed=seed * 31 + i) for i, sp in enumerate(specs)]
    state = play_game(agents, rules, seed=seed, first_player=first)
    return state.rewards(), state.turn


def run_match_parallel(specs: list[str], games: int, rules: Rules | None = None, seed: int = 0,
                       workers: int | None = None) -> MatchResult:
    """Like run_match but agents are given by name and games run on all CPU cores."""
    import multiprocessing as mp

    n = len(specs)
    rules = rules or Rules(num_players=n)
    jobs = [(specs, rules, seed + g, g % n) for g in range(games)]
    wins = [0.0] * n
    scores = []
    turns = 0
    t0 = time.perf_counter()
    with mp.get_context("fork").Pool(workers) as pool:
        for rewards, t in pool.imap(_play_one, jobs, chunksize=8):     # in game order
            for i, r in enumerate(rewards):
                wins[i] += r
            scores.append(rewards[0])
            turns += t
    return MatchResult(list(specs), games, wins, turns / max(1, games), time.perf_counter() - t0, scores)


# ------------------------------------------------------------------ duplicate format (2 players)
_METER = None


def _play_seated(args):
    specs, seats, seed, first, split, luck = args
    from .agents import make_agent

    agents = [make_agent(specs[i], seed=seed * 31 + s) for s, i in enumerate(seats)]
    if luck:
        global _METER
        from .luck import LuckMeter, play_measured

        if _METER is None:
            _METER = LuckMeter()
        state, drawn = play_measured(agents, seed, first, split, _METER, a=seats.index(0))
    else:
        state, drawn = play_game(agents, Rules(num_players=len(seats)), seed=seed, first_player=first,
                                 split_draws=split), None
    rewards = state.rewards()
    return seed, list(seats), [rewards[seats.index(i)] for i in range(len(specs))], state.turn, drawn


@dataclass
class DuplicateResult:
    names: list[str]
    deals: int
    deal_scores: list[float]     # agent 0's mean result over the two seatings of each deal
    split_deals: int             # deals where each agent won once (the seat decided)
    mean_turns: float
    seconds: float
    # with luck=True: the same, each game's result minus the luck of its draws (luck.py)
    adjusted: Optional[list[float]] = None
    game_scores: Optional[list[float]] = None   # agent 0's result in every game: deal 0 in seats (0, 1), (1, 0), deal 1, ...

    @property
    def win_rate(self) -> float:
        return sum(self.deal_scores) / max(1, self.deals)

    def interval(self, z: float = 1.96, scores: Optional[list[float]] = None) -> tuple[float, float]:
        xs = self.deal_scores if scores is None else scores
        n = len(xs)
        if n < 2:
            return (0.0, 1.0)
        m = sum(xs) / n
        var = sum((x - m) ** 2 for x in xs) / (n - 1)
        half = z * math.sqrt(var / n)
        return (max(0.0, m - half), min(1.0, m + half))

    def summary(self) -> str:
        lo, hi = self.interval()
        plain = wilson(self.win_rate * 2 * self.deals, 2 * self.deals)
        return (f"{self.deals} deals x 2 seatings = {2 * self.deals} games, {self.mean_turns:.1f} turns/game, "
                f"{1000 * self.seconds / max(1, 2 * self.deals):.1f} ms/game (wall)\n"
                f"  {self.names[0]} vs {self.names[1]}: {self.names[0]} wins {self.win_rate:.1%} "
                f"(95% CI {lo:.1%}-{hi:.1%}; as independent games it would be {plain[0]:.1%}-{plain[1]:.1%})\n"
                f"  deals won once by each side (decided by the racks): {self.split_deals}/{self.deals}"
                + ("" if self.adjusted is None else
                   f"\n  luck-adjusted: {sum(self.adjusted) / max(1, self.deals):.1%} "
                   f"(95% CI {self.interval(scores=self.adjusted)[0]:.1%}-{self.interval(scores=self.adjusted)[1]:.1%})"))


def run_duplicate_parallel(specs: list[str], deals: int, seed: int = 0, workers: Optional[int] = None,
                           out: Optional[str] = None, split_draws: bool = True, luck: bool = False) -> DuplicateResult:
    """2 agents, ``deals`` deals, each played twice with the racks swapped (same first seat).

    With ``out`` every finished game is appended to that JSON-lines file at once, and games
    already in it (played with the same ``split_draws``, and with their luck if ``luck``)
    are not played again, so a run that was cut off resumes where it stopped. ``luck``:
    also the luck-adjusted result of every game (luck.py)."""
    import multiprocessing as mp

    assert len(specs) == 2, "the duplicate format is for 2 players"
    jobs = []
    for d in range(deals):
        first = d % 2
        for seats in ((0, 1), (1, 0)):
            jobs.append((specs, seats, seed + d, first, split_draws, luck))
    done: dict[tuple[int, int], tuple[list[float], int, Optional[float]]] = {}
    path = Path(out) if out else None
    if path and path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("split_draws", False) == split_draws and (not luck or "luck" in r):
                    done[(r["seed"], r["seats"][0])] = (r["rewards"], r["turns"], r.get("luck"))
    todo = [j for j in jobs if (j[2], j[1][0]) not in done]
    t0 = time.perf_counter()
    f = open(path, "a") if path else None
    try:
        if todo:
            with mp.get_context("fork").Pool(workers) as pool:
                for seed_, seats, rewards, turns, drawn in pool.imap_unordered(_play_seated, todo, chunksize=2):
                    done[(seed_, seats[0])] = (rewards, turns, drawn)
                    if f:
                        rec = {"seed": seed_, "seats": seats, "rewards": rewards, "turns": turns,
                               "split_draws": split_draws}
                        if drawn is not None:
                            rec["luck"] = drawn
                        f.write(json.dumps(rec) + "\n")
                        f.flush()
    finally:
        if f:
            f.close()
    scores, adjusted, games, split, turns = [], [], [], 0, 0
    for d in range(deals):
        a, ta, la = done[(seed + d, 0)]
        b, tb, lb = done[(seed + d, 1)]
        scores.append((a[0] + b[0]) / 2)
        games += [a[0], b[0]]
        if luck:
            adjusted.append((a[0] - la + b[0] - lb) / 2)
        split += int(a[0] != b[0] and a[0] + b[0] == 1.0)
        turns += ta + tb
    return DuplicateResult(list(specs), deals, scores, split, turns / max(1, 2 * deals), time.perf_counter() - t0,
                           adjusted if luck else None, games)
