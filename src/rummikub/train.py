"""Self-play training of the after-state value network (roadmap M3).

Targets are TD(lambda) returns over each player's own sequence of after-states (as in
TD-Gammon): G_T = final result (1 win / 0 loss / 1/k for a k-way tie) and
G_t = (1 - lambda) * V(x_{t+1}) + lambda * G_{t+1}. lambda = 1 gives plain Monte-Carlo
targets (as in DouZero); smaller lambda trades a little bias for much less variance,
which matters in a game with this much luck. Games are
played by copies of the current network on all CPU cores; the network is trained
on a replay buffer of recent positions; every few iterations it is saved and
evaluated against the greedy baseline with seat rotation.
"""

from __future__ import annotations

import csv
import multiprocessing as mp
import pickle
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .agents.value import ValueAgent
from .arena import run_match_parallel
from .features import dim_of, encode, version_of
from .game import GameState, Rules
from .mlp import MLP


@dataclass
class TrainConfig:
    out: str = "runs/m3"
    minutes: float = 9.0                 # wall-clock budget of this call (resumable)
    games_per_iter: int = 64
    player_mix: tuple = (2, 2, 2, 3, 4)  # number of players sampled per game
    epsilon: float = 0.05
    n_random: int = 10
    lam: float = 0.7                     # TD(lambda); 1.0 = Monte-Carlo
    buffer_size: int = 400_000
    batch: int = 512
    passes: float = 2.0                  # gradient passes over each new sample
    lr: float = 1e-3
    hidden: tuple = (256, 128)
    features: int = 1                    # feature version (2 = + exact next-turn mobility)
    eval_every: int = 10
    eval_games: int = 200
    workers: int = 0                     # 0 = all cores
    seed: int = 0


def _lambda_returns(values: np.ndarray, players: list[int], rewards: list[float], lam: float) -> np.ndarray:
    """Per-player TD(lambda) targets for a game's after-states (in move order)."""
    targets = np.zeros(len(players), dtype=np.float32)
    by_player: dict[int, list[int]] = {}
    for i, p in enumerate(players):
        by_player.setdefault(p, []).append(i)
    for p, idx in by_player.items():
        g = rewards[p]
        for k in range(len(idx) - 1, -1, -1):
            i = idx[k]
            if k < len(idx) - 1:
                g = (1 - lam) * float(values[idx[k + 1]]) + lam * g
            targets[i] = g
    return targets


def _play_games(args):
    weights, hidden, jobs, epsilon, n_random, lam = args
    version = version_of(weights[0].shape[0])
    net = MLP(dim_of(version), hidden)
    net.set_weights(weights)
    xs, ys, turns = [], [], 0
    for seed, n in jobs:
        rules = Rules(num_players=n)
        agent = ValueAgent(net, n_random=n_random, epsilon=epsilon, seed=seed)
        g = GameState.new(rules, seed=seed, first_player=seed % n)
        gx, gp = [], []
        while not g.done:
            p = g.current
            g.step(agent.act(g.observation(p)))
            sizes = [sum(h) for h in g.hands]
            gx.append(encode(rules, p, g.hands[p], g.table, g.melded, sizes, len(g.pool), version))
            gp.append(p)
        r = g.rewards()
        X = np.stack(gx)
        if lam < 1.0:
            y = _lambda_returns(net.predict(X), gp, r, lam)
        else:
            y = np.array([r[p] for p in gp], dtype=np.float32)
        xs.append(X.astype(np.float16))
        ys.append(y)
        turns += g.turn
    return np.concatenate(xs), np.concatenate(ys), turns


class Trainer:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.dir = Path(cfg.out)
        self.dir.mkdir(parents=True, exist_ok=True)
        state = self.dir / "state.pkl"
        if state.exists():
            with open(state, "rb") as f:
                saved = pickle.load(f)
            self.net, self.iteration, self.games, self.positions = (
                saved["net"], saved["iteration"], saved["games"], saved["positions"])
        else:
            self.net = MLP(dim_of(cfg.features), cfg.hidden, seed=cfg.seed, lr=cfg.lr)
            self.iteration = self.games = self.positions = 0
        self.net.lr = cfg.lr
        dim = self.net.params[0].shape[0]
        self.bx = np.zeros((cfg.buffer_size, dim), dtype=np.float16)
        self.by = np.zeros(cfg.buffer_size, dtype=np.float32)
        self.bn = 0
        self.bpos = 0
        self.rng = np.random.default_rng(cfg.seed + self.iteration)

    def _add(self, x, y):
        n = len(y)
        idx = (self.bpos + np.arange(n)) % self.cfg.buffer_size
        self.bx[idx] = x
        self.by[idx] = y
        self.bpos = (self.bpos + n) % self.cfg.buffer_size
        self.bn = min(self.cfg.buffer_size, self.bn + n)

    def save(self):
        with open(self.dir / "state.pkl", "wb") as f:
            pickle.dump({"net": self.net, "iteration": self.iteration, "games": self.games,
                         "positions": self.positions, "config": asdict(self.cfg)}, f)
        self.net.save(self.dir / "latest.npz")

    def evaluate(self) -> dict:
        path = str(self.dir / "latest.npz")
        res = {}
        r2 = run_match_parallel([f"value:{path}", "greedy-tiles"], self.cfg.eval_games,
                                Rules(num_players=2), seed=10_000_000)
        res["vs_greedy_2p"] = r2.wins[0] / r2.games
        r4 = run_match_parallel([f"value:{path}", "greedy-tiles", "greedy-tiles", "greedy-tiles"],
                                self.cfg.eval_games, Rules(num_players=4), seed=20_000_000)
        res["vs_greedy_4p"] = r4.wins[0] / r4.games
        return res

    def run(self):
        cfg = self.cfg
        workers = cfg.workers or mp.cpu_count()
        deadline = time.time() + cfg.minutes * 60
        log_path = self.dir / "log.csv"
        new_log = not log_path.exists()
        pyrng = random.Random(cfg.seed * 7919 + self.iteration)
        with mp.get_context("fork").Pool(workers) as pool, open(log_path, "a", newline="") as logf:
            log = csv.writer(logf)
            if new_log:
                log.writerow(["iteration", "games", "positions", "loss", "turns_per_game",
                              "vs_greedy_2p", "vs_greedy_4p", "seconds"])
            while time.time() < deadline:
                t0 = time.time()
                jobs = [(self.games + i + 1_000 * cfg.seed, pyrng.choice(cfg.player_mix))
                        for i in range(cfg.games_per_iter)]
                chunks = [jobs[i::workers] for i in range(workers)]
                w = self.net.get_weights()
                results = pool.map(_play_games, [(w, cfg.hidden, ch, cfg.epsilon, cfg.n_random, cfg.lam)
                                                 for ch in chunks if ch])
                n_new, turns = 0, 0
                for x, y, t in results:
                    self._add(x, y)
                    n_new += len(y)
                    turns += t
                self.games += len(jobs)
                self.positions += n_new
                steps = max(1, int(n_new * cfg.passes / cfg.batch))
                losses = []
                for _ in range(steps):
                    idx = self.rng.integers(0, self.bn, size=min(cfg.batch, self.bn))
                    losses.append(self.net.train_step(self.bx[idx].astype(np.float32), self.by[idx]))
                self.iteration += 1
                ev = {}
                if self.iteration % cfg.eval_every == 0:
                    self.save()
                    ev = self.evaluate()
                log.writerow([self.iteration, self.games, self.positions, round(float(np.mean(losses)), 5),
                              round(turns / len(jobs), 1), ev.get("vs_greedy_2p", ""),
                              ev.get("vs_greedy_4p", ""), round(time.time() - t0, 1)])
                logf.flush()
                if ev:
                    print(f"it {self.iteration} games {self.games} loss {np.mean(losses):.4f} "
                          f"vs greedy 2p {ev['vs_greedy_2p']:.1%} 4p {ev['vs_greedy_4p']:.1%}", flush=True)
        self.save()
