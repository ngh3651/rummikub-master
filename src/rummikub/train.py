"""Self-play training of the after-state value network (roadmap M3).

Targets are TD(lambda) returns over each player's own sequence of after-states (as in
TD-Gammon): G_T = final result (1 win / 0 loss / 1/k for a k-way tie) and
G_t = (1 - lambda) * V(x_{t+1}) + lambda * G_{t+1}. lambda = 1 gives plain Monte-Carlo
targets (as in DouZero); smaller lambda trades a little bias for much less variance,
which matters in a game with this much luck. Games are
played by copies of the current network on all CPU cores; the network is trained
on a replay buffer of recent positions; every few iterations it is saved and
evaluated against a held-out baseline bot with seat rotation.

League play (``league_prob`` > 0): pure self-play can drift into habits that only work
against itself. In that share of games the learner takes one seat and every other seat
is filled from an opponent pool: frozen snapshots of earlier versions of the network
(saved every ``snapshot_every`` iterations, plus the starting model) and, with
probability ``style_share``, one of the ``style_opponents`` bots. Only the learner's own
after-states are trained on in those games (the value is "P(I win) against this mix of
opponents"). Bots used here should be kept out of the evaluation set.

Every game is counted by its number of players (``games_by_n``) so 2- and 4-player
training can be reported separately.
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
    iterations: int = 0                  # stop after this many iterations in this call (0 = no cap)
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
    eval_opponent: str = "tactician"     # held-out bot for the progress log
    workers: int = 0                     # 0 = all cores
    seed: int = 0
    init_weights: str = ""               # start a new run from these weights (.npz)
    league_prob: float = 0.0             # share of games against the opponent pool
    snapshot_every: int = 0              # iterations between pool snapshots (0 = never)
    style_opponents: tuple = ()          # style bots that may fill pool seats
    style_share: float = 0.25            # P(pool seat is a style bot rather than a snapshot)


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


_POOL_NETS: dict[str, MLP] = {}


def _opponent(spec: str, seed: int, n_random: int):
    """A frozen pool member: ``snap:<path.npz>`` or a bot name."""
    if spec.startswith("snap:"):
        path = spec[5:]
        if path not in _POOL_NETS:
            _POOL_NETS[path] = MLP.load(path)
        return ValueAgent(_POOL_NETS[path], n_random=n_random, epsilon=0.0, seed=seed)
    from .agents import make_agent

    return make_agent(spec, seed=seed)


def _play_games(args):
    """``jobs``: (seed, seats) with seats[i] = "self" (the learner) or a pool spec."""
    weights, hidden, jobs, epsilon, n_random, lam = args
    version = version_of(weights[0].shape[0])
    net = MLP(dim_of(version), hidden)
    net.set_weights(weights)
    xs, ys, turns = [], [], 0
    for seed, seats in jobs:
        n = len(seats)
        rules = Rules(num_players=n)
        learner = ValueAgent(net, n_random=n_random, epsilon=epsilon, seed=seed)
        agents = [learner if sp == "self" else _opponent(sp, seed * 7 + i, n_random)
                  for i, sp in enumerate(seats)]
        g = GameState.new(rules, seed=seed, first_player=seed % n)
        gx, gp = [], []
        while not g.done:
            p = g.current
            g.step(agents[p].act(g.observation(p)))
            if seats[p] == "self":
                sizes = [sum(h) for h in g.hands]
                gx.append(encode(rules, p, g.hands[p], g.table, g.melded, sizes, len(g.pool), version))
                gp.append(p)
        turns += g.turn
        if not gx:
            continue
        r = g.rewards()
        X = np.stack(gx)
        if lam < 1.0:
            y = _lambda_returns(net.predict(X), gp, r, lam)
        else:
            y = np.array([r[p] for p in gp], dtype=np.float32)
        xs.append(X.astype(np.float16))
        ys.append(y)
    if not xs:
        return np.zeros((0, dim_of(version)), dtype=np.float16), np.zeros(0, dtype=np.float32), turns
    return np.concatenate(xs), np.concatenate(ys), turns


class Trainer:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.dir = Path(cfg.out)
        self.dir.mkdir(parents=True, exist_ok=True)
        state = self.dir / "state.pkl"
        self.pool: list[str] = []
        self.games_by_n: dict[int, int] = {}
        if state.exists():
            with open(state, "rb") as f:
                saved = pickle.load(f)
            self.net, self.iteration, self.games, self.positions = (
                saved["net"], saved["iteration"], saved["games"], saved["positions"])
            self.pool = saved.get("pool", [])
            self.games_by_n = saved.get("games_by_n", {})
        elif cfg.init_weights:
            src = MLP.load(cfg.init_weights)
            self.net = MLP(src.params[0].shape[0], tuple(w.shape[1] for w in src.params[0:-2:2]),
                           seed=cfg.seed, lr=cfg.lr)
            self.net.set_weights(src.get_weights())
            self.iteration = self.games = self.positions = 0
            if cfg.league_prob > 0:
                self._snapshot(name="init")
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
                         "positions": self.positions, "config": asdict(self.cfg),
                         "pool": self.pool, "games_by_n": self.games_by_n}, f)
        self.net.save(self.dir / "latest.npz")

    def _snapshot(self, name: str | None = None) -> None:
        path = self.dir / "pool" / f"{name or f'it{self.iteration:05d}'}.npz"
        self.net.save(path)
        self.pool.append(str(path))

    def _seats(self, rng: random.Random, n: int) -> list[str]:
        cfg = self.cfg
        if not self.pool and not cfg.style_opponents or rng.random() >= cfg.league_prob:
            return ["self"] * n
        seats = []
        for _ in range(n - 1):
            if cfg.style_opponents and (not self.pool or rng.random() < cfg.style_share):
                seats.append(rng.choice(cfg.style_opponents))
            else:
                seats.append("snap:" + rng.choice(self.pool))
        seats.insert(rng.randrange(n), "self")
        return seats

    def evaluate(self) -> dict:
        path = str(self.dir / "latest.npz")
        opp = self.cfg.eval_opponent
        res = {}
        r2 = run_match_parallel([f"value:{path}", opp], self.cfg.eval_games,
                                Rules(num_players=2), seed=10_000_000)
        res["eval_2p"] = r2.wins[0] / r2.games
        r4 = run_match_parallel([f"value:{path}", opp, opp, opp],
                                self.cfg.eval_games, Rules(num_players=4), seed=20_000_000)
        res["eval_4p"] = r4.wins[0] / r4.games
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
                log.writerow(["iteration", "games", "games_2p", "games_3p", "games_4p", "league_games",
                              "positions", "loss", "turns_per_game",
                              f"vs_{cfg.eval_opponent}_2p", f"vs_{cfg.eval_opponent}_4p", "seconds"])
            start_iter = self.iteration
            while time.time() < deadline and not (cfg.iterations and self.iteration - start_iter >= cfg.iterations):
                t0 = time.time()
                jobs = []
                league = 0
                for i in range(cfg.games_per_iter):
                    seats = self._seats(pyrng, pyrng.choice(cfg.player_mix))
                    league += seats.count("self") < len(seats)
                    jobs.append((self.games + i + 1_000 * cfg.seed, seats))
                    self.games_by_n[len(seats)] = self.games_by_n.get(len(seats), 0) + 1
                self.games_by_n["league"] = self.games_by_n.get("league", 0) + league
                w = self.net.get_weights()
                # One task per game, so a worker that drew long games doesn't hold up the
                # iteration (fixed shares of 16 games each took 11 to 17 s). Results are put
                # back in the order of the old fixed shares (games i, i + workers, ...), so the
                # replay buffer receives the same positions in the same order as before.
                per_game = pool.map(_play_games, [(w, cfg.hidden, [job], cfg.epsilon, cfg.n_random, cfg.lam)
                                                  for job in jobs], chunksize=1)
                results = [per_game[i] for k in range(workers) for i in range(k, len(jobs), workers)]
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
                if cfg.snapshot_every and cfg.league_prob > 0 and self.iteration % cfg.snapshot_every == 0:
                    self._snapshot()
                ev = {}
                if cfg.eval_every and self.iteration % cfg.eval_every == 0:
                    self.save()
                    ev = self.evaluate()
                gb = self.games_by_n
                log.writerow([self.iteration, self.games, gb.get(2, 0), gb.get(3, 0), gb.get(4, 0),
                              gb.get("league", 0), self.positions, round(float(np.mean(losses)), 5),
                              round(turns / len(jobs), 1), ev.get("eval_2p", ""),
                              ev.get("eval_4p", ""), round(time.time() - t0, 1)])
                logf.flush()
                if ev:
                    print(f"it {self.iteration} games {self.games} (2p {gb.get(2, 0)} / 3p {gb.get(3, 0)} / "
                          f"4p {gb.get(4, 0)}) loss {np.mean(losses):.4f} vs {cfg.eval_opponent} "
                          f"2p {ev['eval_2p']:.1%} 4p {ev['eval_4p']:.1%}", flush=True)
        self.save()
