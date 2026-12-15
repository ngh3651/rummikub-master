"""Rating ladder: many agents, 2- and 4-player tables, one Elo-style number each.

Win rate against a single bot says little (a weak bot is easy to beat, and an agent
can learn to exploit one style). The ladder instead plays every agent against many
others and fits one rating per agent.

Model (Luce / Plackett-Luce for first place): agent ``i`` has strength
``g_i = 10 ** (r_i / 400)``; at a table ``T`` it wins with probability
``g_i / sum(g_j for j in T)``. With two players this is exactly the Elo / Bradley-Terry
model, with four players it is its standard multiplayer extension (only "who won"
counts, which is what Rummikub rewards). Ties (equal rack values when the pool runs
out) split the win. The maximum-likelihood ratings are found with the MM algorithm
(Hunter 2004, "MM algorithms for generalized Bradley-Terry models"), anchored so that
``greedy-tiles`` = 1000 (or the mean = 1000 if it is absent). 95% intervals come from a
bootstrap over games.

2-player ladders are full round robins in the duplicate format: every pair plays each
deal twice with the racks swapped (the same seat moves first), the same deals for every
pair, first move alternating between deals. The bootstrap resamples whole deals, so the
intervals account for the two games of a deal being linked. 4-player ladders cycle
through all 4-agent combinations in shuffled seat orders, rotating the first player.
"""

from __future__ import annotations

import itertools
import multiprocessing as mp
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .game import Rules

ANCHOR = "greedy-tiles"
ANCHOR_ELO = 1000.0


def label_of(spec: str) -> str:
    if "=" in spec.split(":", 1)[0]:
        return spec.split("=", 1)[0]
    if spec.startswith("value:"):
        return Path(spec.split(":", 1)[1]).stem
    if spec.startswith("search:"):
        path, _, opts = spec.split(":", 1)[1].partition("?")
        return Path(path).stem + "+search" + (f"({opts})" if opts else "")
    return spec


def spec_of(spec: str) -> str:
    head = spec.split(":", 1)[0]
    return spec.split("=", 1)[1] if "=" in head else spec


@dataclass
class LadderResult:
    labels: list[str]
    num_players: int
    players: np.ndarray            # (games, k) agent indices per seat
    rewards: np.ndarray            # (games, k) 1 win / 0 loss / split ties
    turns: np.ndarray              # (games,)
    seconds: float
    groups: np.ndarray = field(default=None)  # type: ignore  # games sharing a deal (2p duplicate)
    elo: np.ndarray = field(default=None)  # type: ignore
    lo: np.ndarray = field(default=None)   # type: ignore
    hi: np.ndarray = field(default=None)   # type: ignore

    @property
    def games(self) -> int:
        return len(self.players)

    def win_rate(self) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.labels)
        wins = np.bincount(self.players.ravel(), self.rewards.ravel(), minlength=n)
        played = np.bincount(self.players.ravel(), minlength=n)
        return wins, played

    def head_to_head(self) -> tuple[np.ndarray, np.ndarray]:
        """2-player only: wins[i, j] = games i won against j, games[i, j] played."""
        n = len(self.labels)
        W = np.zeros((n, n))
        G = np.zeros((n, n))
        for (a, b), (ra, rb) in zip(self.players, self.rewards):
            W[a, b] += ra
            W[b, a] += rb
            G[a, b] += 1
            G[b, a] += 1
        return W, G

    def to_json(self) -> dict:
        wins, played = self.win_rate()
        return {
            "num_players": self.num_players,
            "games": int(self.games),
            "seconds": round(self.seconds, 1),
            "agents": [
                {"label": lab, "elo": round(float(e), 1), "elo_lo": round(float(lo), 1),
                 "elo_hi": round(float(hi), 1), "games": int(p), "wins": float(w)}
                for lab, e, lo, hi, w, p in zip(self.labels, self.elo, self.lo, self.hi, wins, played)
            ],
        }


# --------------------------------------------------------------------- fitting
def fit_luce(players: np.ndarray, rewards: np.ndarray, n: int, prior: float = 1.0,
             iters: int = 500, tol: float = 1e-9) -> np.ndarray:
    """MM fit of first-place Luce strengths; returns ratings on the 400*log10 scale.

    ``prior`` adds that many virtual 2-player games (half won) against a fixed agent of
    strength 1 for every agent, so ratings stay finite with 0% or 100% records.
    """
    wins = np.bincount(players.ravel(), rewards.ravel(), minlength=n) + 0.5 * prior
    tables, inv = np.unique(np.sort(players, axis=1), axis=0, return_inverse=True)
    counts = np.bincount(inv.ravel(), minlength=len(tables)).astype(np.float64)
    gamma = np.ones(n)
    for _ in range(iters):
        s = gamma[tables].sum(axis=1)                       # (tables,)
        contrib = np.repeat((counts / s)[:, None], tables.shape[1], axis=1)
        denom = np.bincount(tables.ravel(), contrib.ravel(), minlength=n) + prior / (gamma + 1.0)
        new = wins / denom
        done = np.max(np.abs(np.log(new) - np.log(gamma))) < tol
        gamma = new
        if done:
            break
    return 400.0 * np.log10(gamma)


def _anchor(r: np.ndarray, labels: list[str]) -> np.ndarray:
    if ANCHOR in labels:
        return r - r[labels.index(ANCHOR)] + ANCHOR_ELO
    return r - r.mean() + ANCHOR_ELO


def rate(res: LadderResult, bootstrap: int = 300, seed: int = 0) -> LadderResult:
    n = len(res.labels)
    res.elo = _anchor(fit_luce(res.players, res.rewards, n), res.labels)
    rng = np.random.default_rng(seed)
    groups = res.groups if res.groups is not None else np.arange(res.games)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    samples = []
    for _ in range(bootstrap):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[k] for k in pick])
        samples.append(_anchor(fit_luce(res.players[idx], res.rewards[idx], n), res.labels))
    S = np.array(samples) if samples else np.array([res.elo])
    res.lo = np.percentile(S, 2.5, axis=0)
    res.hi = np.percentile(S, 97.5, axis=0)
    return res


# --------------------------------------------------------------------- playing
def schedule_2p(n_agents: int, games_per_pair: int, seed: int) -> list[tuple[tuple[int, ...], int, int, int]]:
    """Duplicate round robin: (seats, deal seed, first seat, deal group) per game."""
    jobs = []
    for k, (a, b) in enumerate(itertools.combinations(range(n_agents), 2)):
        for g in range(games_per_pair):
            d = g // 2  # the same deals for every pair; each deal twice, racks swapped
            seats = (a, b) if g % 2 == 0 else (b, a)
            jobs.append((seats, seed + d, d % 2, k * games_per_pair + d))
    return jobs


def schedule_multi(n_agents: int, k: int, games: int, seed: int) -> list[tuple[tuple[int, ...], int, int]]:
    rng = random.Random(seed)
    combos = list(itertools.combinations(range(n_agents), k))
    jobs = []
    g = 0
    while g < games:
        rng.shuffle(combos)
        for c in combos:
            seats = list(c)
            rng.shuffle(seats)
            for first in range(k):
                if g >= games:
                    break
                jobs.append((tuple(seats), seed + g, first, g))
                g += 1
    return jobs


def _play(args):
    specs, seats, n, seed, first = args
    from .agents import make_agent
    from .game import play_game

    agents = [make_agent(specs[i], seed=seed * 31 + s) for s, i in enumerate(seats)]
    # 2 players: duplicate deals, each seat drawing from its own end of the pool (arena.py)
    st = play_game(agents, Rules(num_players=n), seed=seed, first_player=first, split_draws=n == 2)
    return seats, st.rewards(), st.turn


def run_ladder(specs: list[str], num_players: int, games: int, seed: int = 0,
               workers: int | None = None, progress: bool = False) -> LadderResult:
    """``games`` = games per pair for 2 players, total games for 3-4 players."""
    labels = [label_of(s) for s in specs]
    real = [spec_of(s) for s in specs]
    n = len(specs)
    if num_players == 2:
        jobs = schedule_2p(n, games, seed)
    else:
        if n < num_players:
            raise ValueError("need at least as many agents as seats")
        jobs = schedule_multi(n, num_players, games, seed)
    # expensive (learned) agents first so the pool does not end on a long tail
    cost = lambda j: sum(1 for i in j[0] if ":" in real[i])
    order = sorted(range(len(jobs)), key=lambda i: -cost(jobs[i]))
    t0 = time.perf_counter()
    P = np.zeros((len(jobs), num_players), dtype=np.int64)
    R = np.zeros((len(jobs), num_players))
    T = np.zeros(len(jobs), dtype=np.int64)
    G = np.array([jobs[i][3] for i in order], dtype=np.int64)
    with mp.get_context("fork").Pool(workers) as pool:
        args = [(real, jobs[i][0], num_players, jobs[i][1], jobs[i][2]) for i in order]
        for k, (seats, rewards, turns) in enumerate(pool.imap(_play, args, chunksize=4)):
            P[k] = seats
            R[k] = rewards
            T[k] = turns
            if progress and (k + 1) % 200 == 0:
                print(f"  {k + 1}/{len(jobs)} games, {time.perf_counter() - t0:.0f}s", flush=True)
    return LadderResult(labels, num_players, P, R, T, time.perf_counter() - t0, groups=G)


# --------------------------------------------------------------------- report
def markdown(res: LadderResult, held_out: set[str] | None = None) -> str:
    wins, played = res.win_rate()
    order = np.argsort(-res.elo)
    k = res.num_players
    lines = [f"| 순위 | 에이전트 | Elo (95% 구간) | 판수 | 승률 (기준 {100 / k:.0f}%) |",
             "|---:|---|---|---:|---:|"]
    for rank, i in enumerate(order, 1):
        mark = " †" if held_out and res.labels[i] in held_out else ""
        lines.append(f"| {rank} | {res.labels[i]}{mark} | **{res.elo[i]:.0f}** ({res.lo[i]:.0f}–{res.hi[i]:.0f}) "
                     f"| {int(played[i])} | {wins[i] / max(1, played[i]):.1%} |")
    if k == 2:
        W, G = res.head_to_head()
        lines += ["", "맞대결 승률 (행이 열을 이긴 비율):", "",
                  "| | " + " | ".join(res.labels[j] for j in order) + " |",
                  "|---|" + "---:|" * len(order)]
        for i in order:
            cells = []
            for j in order:
                cells.append("–" if i == j or G[i, j] == 0 else f"{W[i, j] / G[i, j]:.0%}")
            lines.append(f"| {res.labels[i]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
