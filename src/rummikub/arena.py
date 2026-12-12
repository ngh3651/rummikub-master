"""Head-to-head evaluation with seat rotation and confidence intervals."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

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
    turns = 0
    t0 = time.perf_counter()
    with mp.get_context("fork").Pool(workers) as pool:
        for rewards, t in pool.imap_unordered(_play_one, jobs, chunksize=8):
            for i, r in enumerate(rewards):
                wins[i] += r
            turns += t
    return MatchResult(list(specs), games, wins, turns / max(1, games), time.perf_counter() - t0)
