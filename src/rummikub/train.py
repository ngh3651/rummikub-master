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

PLAN_V2 stage 3 changes what the network learns from (all off by default, which is the
m5 recipe):

* ``expected_draws``: when the learner draws from the pool, the bootstrap value of that
  after-state is the exact mean over the tiles that were really in the pool, not the
  value after the one tile that happened to come. The decision already computed the value
  after every possible draw, so this costs nothing. It removes the luck of the learner's
  own next draw from the one-step part of the target; the mean of the target is unchanged.
* ``aux`` (> 0, the weight): extra outputs that share the hidden layers and are trained on
  what happened later in the game: did I go out within 1, 2, 3 of my turns, did an
  opponent go out before my 1st, 2nd, 3rd next turn, how many tiles I and the next
  opponent held at the end, and which seat won (a softmax over the seats). The agent
  still reads output 0 only.
* ``oracle`` (> 0, the share): a second network sees the hidden part of the position as
  well (every opponent's rack, whether each opponent could go out at once; see
  ``features.oracle_extra``) and learns by TD(lambda) from the same games. The learner's
  target becomes ``(1 - oracle) * its own TD target + oracle * the critic's value of the
  actual position``. The critic's value averaged over what the learner cannot see is
  exactly what the learner should predict, with much less noise than a game result
  (PerfectDou, Suphx). The critic is never used to choose a move.
* ``threat_worlds``: the learner plays with the threat check of ``lookahead.py`` on, the
  same way it plays when deployed, so the network learns the value of that stronger
  policy (a first, cheap form of "search-improved targets").
* ``rare_starts``: in that share of games one seat (any seat) first plays greedy-points
  until it is down to 1-3 tiles and then plays normally. Self-play almost never reaches
  an opponent with so few tiles; these games do. The rushing seat's own moves during the
  rush are not trained on.
* ``exploit_share``: an exploiter learner (AlphaStar's "main exploiter") plays that share of
  the games against the current learner and learns, by plain TD(lambda), only to beat it.
  Starting from the same weights, it can drift to whatever the learner handles badly, for
  example far more patience than the learner ever meets in self-play. The learner trains on
  its own moves in those games too, and every ``exploit_every`` iterations a snapshot of the
  exploiter joins the pool, where it fills a league seat with probability ``exploit_seat``.
  No strategy is written in: the exploiter finds the weakness by itself.
* ``color_aug``: every training sample is shown with its four colors renamed at random
  (one of 24 relabellings, ``features.color_permutation_index``). The rules treat all colors
  alike, so this is exact extra data (PLAN_V2 stage 4).
"""

from __future__ import annotations

import csv
import multiprocessing as mp
import os
import pickle
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .agents import GreedyAgent
from .agents.value import ValueAgent
from .arena import run_match_parallel
from .features import DIM_ORACLE, color_permutation_index, dim_of, encode, oracle_extra, version_of
from .game import GameState, Rules
from .mlp import MLP
from .tiles import NUM_TYPES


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
    pool_max: int = 0                    # snapshots kept besides the starting model (0 = all)
    save_every: int = 0                  # iterations between saves (0 = only with eval / at the end)
    # PLAN_V2 stage 3 (see the module docstring); all off = the m5 recipe
    expected_draws: bool = False
    aux: float = 0.0
    oracle: float = 0.0
    threat_worlds: int = 0
    rare_starts: float = 0.0
    exploit_share: float = 0.0
    exploit_every: int = 20
    exploit_seat: float = 0.5
    color_aug: bool = False


# The extra outputs (``aux``), in order after the value output.
AUX_HEADS = ("me_out_1", "me_out_2", "me_out_3", "opp_out_1", "opp_out_2", "opp_out_3",
             "me_tiles", "opp_tiles", "seat_0", "seat_1", "seat_2", "seat_3")
AUX_KINDS = ("bce",) * 6 + ("mse",) * 2 + ("soft",) * 4
N_AUX = len(AUX_HEADS)


def _lambda_returns(values: np.ndarray, players: list[int], rewards: list[float], lam: float) -> np.ndarray:
    """Per-player TD(lambda) targets for a game's after-states (in move order).
    ``values[i]`` is what after-state i is worth when it is bootstrapped from, i.e. the
    value used in the target of the same player's previous after-state."""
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


def aux_targets(players: list[int], moves: list[int], n: int, last: int, winners: list[int],
                went_out: bool, final_sizes: list[int], weight: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Targets and weights of the extra outputs for a game's recorded after-states.

    ``players[i]`` made the move with index ``moves[i]`` (0-based, every turn is one move
    and turns go round in seat order, so that player's k-th next move would have index
    ``moves[i] + k * n``); ``last`` is the index of the game's last move. "I go out within
    k turns": this player emptied its rack with a move at most k of its own moves later
    (the go-out after-state itself counts as 0). "An opponent goes out before my k-th next
    turn": another player emptied its rack before that move. A game that ended on rack
    values (no more tiles, or the turn limit) has nobody going out. Tiles are the final
    rack sizes / 30. The seat outputs are relative to the player (0 = itself, 1 = next in
    turn order, ...); a tie shares the win; seats beyond ``n`` get no weight."""
    T = np.zeros((len(players), N_AUX), dtype=np.float32)
    W = np.zeros_like(T)
    W[:, :8] = weight
    share = 1.0 / len(winners)
    out = winners[0] if went_out else None
    for i, (p, m) in enumerate(zip(players, moves)):
        for k in (1, 2, 3):
            if out == p:
                T[i, k - 1] = 1.0 if last <= m + k * n else 0.0
            elif out is not None:
                T[i, 2 + k] = 1.0 if last < m + k * n else 0.0
        T[i, 6] = final_sizes[p] / 30.0
        T[i, 7] = final_sizes[(p + 1) % n] / 30.0
        for s in range(n):
            W[i, 8 + s] = weight
            if (p + s) % n in winners:
                T[i, 8 + s] = share
    return T, W


def pool_mean(last_draw: tuple, pool: list[int]) -> float:
    """The exact mean value of a draw over the tiles really in the pool (each copy counts).
    ``last_draw``: (tile types, value after drawing each) as the drawing agent computed them
    over every tile it could not see, which includes every tile in the pool."""
    types, vals = last_draw
    counts = np.bincount(pool, minlength=NUM_TYPES)
    value = dict(zip(types, vals))
    return float(sum(c * float(value[t]) for t, c in enumerate(counts) if c) / len(pool))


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
    """``jobs``: (seed, seats) with seats[i] = "self" (the learner) or a pool spec.
    ``opts``: the stage 3 options (``TrainConfig``) and the critic's weights."""
    weights, hidden, jobs, epsilon, n_random, lam, opts = args
    opts = opts or {}
    version = version_of(weights[0].shape[0])
    net = MLP(dim_of(version), hidden)
    net.set_weights(weights)
    critic = None
    if opts.get("oracle_weights") is not None:
        critic = MLP(DIM_ORACLE, opts["oracle_hidden"])
        critic.set_weights(opts["oracle_weights"])
    exploiter_net = None
    if opts.get("exploit_weights") is not None:
        exploiter_net = MLP(dim_of(version), opts["exploit_hidden"])
        exploiter_net.set_weights(opts["exploit_weights"])
    expected = opts.get("expected_draws", False)
    aux = opts.get("aux", 0.0)
    share = opts.get("oracle", 0.0)
    rare = opts.get("rare_starts", 0.0)
    out = {"x": [], "y": [], "aux_t": [], "aux_w": [], "ox": [], "oy": [], "ex_x": [], "ex_y": [], "turns": 0}
    for seed, seats in jobs:
        n = len(seats)
        rules = Rules(num_players=n)
        learner = ValueAgent(net, n_random=n_random, epsilon=epsilon, seed=seed,
                             threat_worlds=opts.get("threat_worlds", 0))
        exploiter = (ValueAgent(exploiter_net, n_random=n_random, epsilon=epsilon, seed=seed + 7_777_777)
                     if "exploit" in seats else None)
        agents = [learner if sp == "self" else exploiter if sp == "exploit" else _opponent(sp, seed * 7 + i, n_random)
                  for i, sp in enumerate(seats)]
        g = GameState.new(rules, seed=seed, first_player=seed % n)
        rush, rush_to, rusher = None, 0, None
        if rare:
            rr = random.Random(seed * 31 + 7)
            if rr.random() < rare:
                rush, rush_to, rusher = rr.randrange(n), rr.choice((1, 2, 3)), GreedyAgent("points")
        gx, gp, gm, gox, ebar = [], [], [], [], []
        ex_x, ex_p = [], []
        while not g.done:
            p = g.current
            if p == rush and sum(g.hands[p]) <= rush_to:
                rush = None
            rushing = p == rush
            action = (rusher if rushing else agents[p]).act(g.observation(p))
            record = seats[p] == "self" and not rushing
            e = None
            if record and expected and action.is_draw and g.pool and learner.last_draw is not None:
                e = pool_mean(learner.last_draw, g.pool)
            g.step(action)
            if record:
                sizes = [sum(h) for h in g.hands]
                gx.append(encode(rules, p, g.hands[p], g.table, g.melded, sizes, len(g.pool), version))
                gp.append(p)
                gm.append(g.turn - 1)
                ebar.append(e)
                if critic is not None:
                    gox.append(oracle_extra(rules, p, g.hands, g.table, g.melded))
            elif seats[p] == "exploit" and not rushing:
                sizes = [sum(h) for h in g.hands]
                ex_x.append(encode(rules, p, g.hands[p], g.table, g.melded, sizes, len(g.pool), version))
                ex_p.append(p)
        out["turns"] += g.turn
        r = g.rewards()
        if ex_x:
            EX = np.stack(ex_x)
            ey = (_lambda_returns(exploiter_net.predict(EX), ex_p, r, lam) if lam < 1.0
                  else np.array([r[p] for p in ex_p], dtype=np.float32))
            out["ex_x"].append(EX.astype(np.float16))
            out["ex_y"].append(ey)
        if not gx:
            continue
        X = np.stack(gx)
        if lam < 1.0:
            boot = net.predict(X)
            for i, e in enumerate(ebar):
                if e is not None:
                    boot[i] = e
            y = _lambda_returns(boot, gp, r, lam)
        else:
            y = np.array([r[p] for p in gp], dtype=np.float32)
        if critic is not None:
            XO = np.concatenate([X, np.stack(gox)], axis=1)
            vo = critic.predict(XO)
            yo = (_lambda_returns(vo, gp, r, lam) if lam < 1.0
                  else np.array([r[p] for p in gp], dtype=np.float32))
            y = ((1 - share) * y + share * vo).astype(np.float32)
            out["ox"].append(XO.astype(np.float16))
            out["oy"].append(yo)
        if aux:
            sizes = [sum(h) for h in g.hands]
            went_out = len(g.winners) == 1 and sizes[g.winners[0]] == 0
            T, W = aux_targets(gp, gm, n, g.turn - 1, g.winners, went_out, sizes, aux)
            out["aux_t"].append(T.astype(np.float16))
            out["aux_w"].append(W.astype(np.float16))
        out["x"].append(X.astype(np.float16))
        out["y"].append(y)
    return {k: (np.concatenate(v) if v else None) if k != "turns" else v for k, v in out.items()}


class Trainer:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.dir = Path(cfg.out)
        self.dir.mkdir(parents=True, exist_ok=True)
        state = self.dir / "state.pkl"
        self.pool: list[str] = []
        self.games_by_n: dict[int, int] = {}
        self.oracle: Optional[MLP] = None
        self.exploiter: Optional[MLP] = None
        self.exploit_pool: list[str] = []
        if state.exists():
            with open(state, "rb") as f:
                saved = pickle.load(f)
            self.net, self.iteration, self.games, self.positions = (
                saved["net"], saved["iteration"], saved["games"], saved["positions"])
            self.pool = saved.get("pool", [])
            self.games_by_n = saved.get("games_by_n", {})
            self.oracle = saved.get("oracle")
            self.exploiter = saved.get("exploiter")
            self.exploit_pool = saved.get("exploit_pool", [])
        elif cfg.init_weights:
            src = MLP.load(cfg.init_weights).value_only()
            self.net = MLP(src.params[0].shape[0], tuple(w.shape[1] for w in src.params[0:-2:2]),
                           seed=cfg.seed, lr=cfg.lr)
            self.net.set_weights(src.get_weights())
            self.iteration = self.games = self.positions = 0
            if cfg.league_prob > 0:
                self._snapshot(name="init")
        else:
            self.net = MLP(dim_of(cfg.features), cfg.hidden, seed=cfg.seed, lr=cfg.lr)
            self.iteration = self.games = self.positions = 0
        if not hasattr(self.net, "heads"):      # a network pickled before the extra outputs existed
            self.net.heads, self.net.last_aux_loss = (), 0.0
        if cfg.aux and not self.net.heads:
            self.net.add_heads(AUX_KINDS, seed=cfg.seed)
        if not cfg.oracle:
            self.oracle = None
        elif self.oracle is None:
            # the critic starts as the learner's value with zero weight on the hidden inputs
            self.oracle = self.net.value_only()
            self.oracle.widen_input(DIM_ORACLE)
        if cfg.exploit_share and self.exploiter is None:
            # the exploiter starts where the learner starts (the configured weights)
            self.exploiter = (MLP.load(cfg.init_weights).value_only() if cfg.init_weights
                              else self.net.value_only())
        if not cfg.exploit_share:
            self.exploiter = None
        self.net.lr = cfg.lr
        for other in (self.oracle, self.exploiter):
            if other is not None:
                other.lr = cfg.lr
        dim = self.net.params[0].shape[0]
        self.bx = np.zeros((cfg.buffer_size, dim), dtype=np.float16)
        self.by = np.zeros(cfg.buffer_size, dtype=np.float32)
        self.bt = np.zeros((cfg.buffer_size, N_AUX), dtype=np.float16) if cfg.aux else None
        self.bw = np.zeros((cfg.buffer_size, N_AUX), dtype=np.float16) if cfg.aux else None
        self.box = np.zeros((cfg.buffer_size, DIM_ORACLE), dtype=np.float16) if cfg.oracle else None
        self.boy = np.zeros(cfg.buffer_size, dtype=np.float32) if cfg.oracle else None
        self.bn = 0
        self.bpos = 0
        ex_size = cfg.buffer_size // 2 if cfg.exploit_share else 1
        self.ex_bx = np.zeros((ex_size, dim), dtype=np.float16)
        self.ex_by = np.zeros(ex_size, dtype=np.float32)
        self.ex_bn = self.ex_bpos = 0
        self.perm = color_permutation_index(dim) if cfg.color_aug else None
        self.operm = color_permutation_index(DIM_ORACLE) if cfg.color_aug and cfg.oracle else None
        self.rng = np.random.default_rng(cfg.seed + self.iteration)

    def _add(self, res: dict) -> int:
        y = res["y"]
        if y is None:
            return 0
        n = len(y)
        idx = (self.bpos + np.arange(n)) % self.cfg.buffer_size
        self.bx[idx] = res["x"]
        self.by[idx] = y
        if self.bt is not None:
            self.bt[idx] = res["aux_t"]
            self.bw[idx] = res["aux_w"]
        if self.box is not None:
            self.box[idx] = res["ox"]
            self.boy[idx] = res["oy"]
        self.bpos = (self.bpos + n) % self.cfg.buffer_size
        self.bn = min(self.cfg.buffer_size, self.bn + n)
        return n

    def _add_exploiter(self, res: dict) -> int:
        y = res.get("ex_y")
        if y is None:
            return 0
        n = len(y)
        idx = (self.ex_bpos + np.arange(n)) % len(self.ex_by)
        self.ex_bx[idx] = res["ex_x"]
        self.ex_by[idx] = y
        self.ex_bpos = (self.ex_bpos + n) % len(self.ex_by)
        self.ex_bn = min(len(self.ex_by), self.ex_bn + n)
        return n

    def save(self):
        """Every file is written to a temporary name and then renamed, so a run that is
        stopped at any moment (a time limit) leaves the previous complete save."""
        def atomic(path: Path, write):
            tmp = path.with_name(path.name + ".tmp")
            with open(tmp, "wb") as f:      # a file object: np.savez would add ".npz" to a name
                write(f)
            os.replace(tmp, path)

        atomic(self.dir / "state.pkl", lambda f: pickle.dump(
            {"net": self.net, "iteration": self.iteration, "games": self.games, "positions": self.positions,
             "config": asdict(self.cfg), "pool": self.pool, "games_by_n": self.games_by_n,
             "oracle": self.oracle, "exploiter": self.exploiter, "exploit_pool": self.exploit_pool}, f))
        atomic(self.dir / "latest.npz", lambda f: np.savez(f, *self.net.params))
        atomic(self.dir / "value.npz", lambda f: np.savez(f, *self.net.value_only().params))

    def _snapshot(self, name: str | None = None) -> None:
        path = self.dir / "pool" / f"{name or f'it{self.iteration:05d}'}.npz"
        self.net.value_only().save(path)
        self.pool.append(str(path))
        if self.cfg.pool_max:
            kept = [p for p in self.pool if not p.endswith("init.npz")]
            for old in kept[:max(0, len(kept) - self.cfg.pool_max)]:
                self.pool.remove(old)
                Path(old).unlink(missing_ok=True)

    def _exploit_snapshot(self) -> None:
        path = self.dir / "pool" / f"exploit{self.iteration:05d}.npz"
        self.exploiter.save(path)
        self.exploit_pool.append(str(path))
        if self.cfg.pool_max:
            for old in self.exploit_pool[:max(0, len(self.exploit_pool) - self.cfg.pool_max)]:
                self.exploit_pool.remove(old)
                Path(old).unlink(missing_ok=True)

    def _seats(self, rng: random.Random, n: int) -> list[str]:
        cfg = self.cfg
        if cfg.exploit_share and rng.random() < cfg.exploit_share:
            # the exploiter against the current learner in every other seat
            seats = ["self"] * (n - 1)
            seats.insert(rng.randrange(n), "exploit")
            return seats
        if not self.pool and not cfg.style_opponents or rng.random() >= cfg.league_prob:
            return ["self"] * n
        seats = []
        for _ in range(n - 1):
            if self.exploit_pool and rng.random() < cfg.exploit_seat:
                seats.append("snap:" + rng.choice(self.exploit_pool))
            elif cfg.style_opponents and (not self.pool or rng.random() < cfg.style_share):
                seats.append(rng.choice(cfg.style_opponents))
            else:
                seats.append("snap:" + rng.choice(self.pool))
        seats.insert(rng.randrange(n), "self")
        return seats

    def _opts(self) -> dict:
        cfg = self.cfg
        return {"expected_draws": cfg.expected_draws, "aux": cfg.aux, "oracle": cfg.oracle,
                "oracle_weights": self.oracle.get_weights() if self.oracle is not None else None,
                "oracle_hidden": tuple(w.shape[1] for w in self.oracle.params[0:-2:2]) if self.oracle else (),
                "threat_worlds": cfg.threat_worlds, "rare_starts": cfg.rare_starts,
                "exploit_weights": self.exploiter.get_weights() if self.exploiter is not None else None,
                "exploit_hidden": tuple(w.shape[1] for w in self.exploiter.params[0:-2:2]) if self.exploiter else ()}

    def evaluate(self) -> dict:
        path = str(self.dir / "value.npz")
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
        hidden = tuple(w.shape[1] for w in self.net.params[0:-2:2])
        with mp.get_context("fork").Pool(workers) as pool, open(log_path, "a", newline="") as logf:
            log = csv.writer(logf)
            if new_log:
                log.writerow(["iteration", "games", "games_2p", "games_3p", "games_4p", "league_games",
                              "positions", "loss", "turns_per_game",
                              f"vs_{cfg.eval_opponent}_2p", f"vs_{cfg.eval_opponent}_4p", "seconds",
                              "aux_loss", "oracle_loss", "exploit_games", "exploit_loss"])
            start_iter = self.iteration
            while time.time() < deadline and not (cfg.iterations and self.iteration - start_iter >= cfg.iterations):
                t0 = time.time()
                jobs = []
                league = 0
                exploit_games = 0
                for i in range(cfg.games_per_iter):
                    seats = self._seats(pyrng, pyrng.choice(cfg.player_mix))
                    exploit_games += "exploit" in seats
                    league += seats.count("self") < len(seats) and "exploit" not in seats
                    jobs.append((self.games + i + 1_000 * cfg.seed, seats))
                    self.games_by_n[len(seats)] = self.games_by_n.get(len(seats), 0) + 1
                self.games_by_n["league"] = self.games_by_n.get("league", 0) + league
                if exploit_games:
                    self.games_by_n["exploit"] = self.games_by_n.get("exploit", 0) + exploit_games
                w = self.net.get_weights()
                opts = self._opts()
                # One task per game, so a worker that drew long games doesn't hold up the
                # iteration (fixed shares of 16 games each took 11 to 17 s). Results are put
                # back in the order of the old fixed shares (games i, i + workers, ...), so the
                # replay buffer receives the same positions in the same order as before.
                per_game = pool.map(_play_games, [(w, hidden, [job], cfg.epsilon, cfg.n_random, cfg.lam, opts)
                                                  for job in jobs], chunksize=1)
                results = [per_game[i] for k in range(workers) for i in range(k, len(jobs), workers)]
                n_new, ex_new, turns = 0, 0, 0
                for res in results:
                    n_new += self._add(res)
                    ex_new += self._add_exploiter(res)
                    turns += res["turns"]
                self.games += len(jobs)
                self.positions += n_new
                steps = max(1, int(n_new * cfg.passes / cfg.batch))
                losses, aux_losses, oracle_losses = [], [], []
                for _ in range(steps if self.bn else 0):
                    idx = self.rng.integers(0, self.bn, size=min(cfg.batch, self.bn))
                    x = self.bx[idx].astype(np.float32)
                    pid = None
                    if self.perm is not None:
                        pid = self.rng.integers(0, len(self.perm), size=len(idx))
                        x = x[np.arange(len(idx))[:, None], self.perm[pid]]
                    if self.bt is not None:
                        losses.append(self.net.train_step(x, self.by[idx], self.bt[idx], self.bw[idx]))
                        aux_losses.append(self.net.last_aux_loss)
                    else:
                        losses.append(self.net.train_step(x, self.by[idx]))
                    if self.oracle is not None:
                        xo = self.box[idx].astype(np.float32)
                        if pid is not None:
                            xo = xo[np.arange(len(idx))[:, None], self.operm[pid]]
                        oracle_losses.append(self.oracle.train_step(xo, self.boy[idx]))
                exploit_losses = []
                for _ in range(max(1, int(ex_new * cfg.passes / cfg.batch)) if ex_new else 0):
                    idx = self.rng.integers(0, self.ex_bn, size=min(cfg.batch, self.ex_bn))
                    x = self.ex_bx[idx].astype(np.float32)
                    if self.perm is not None:
                        x = x[np.arange(len(idx))[:, None], self.perm[self.rng.integers(0, len(self.perm), size=len(idx))]]
                    exploit_losses.append(self.exploiter.train_step(x, self.ex_by[idx]))
                self.iteration += 1
                if cfg.snapshot_every and cfg.league_prob > 0 and self.iteration % cfg.snapshot_every == 0:
                    self._snapshot()
                if self.exploiter is not None and cfg.exploit_every and self.iteration % cfg.exploit_every == 0:
                    self._exploit_snapshot()
                ev = {}
                if cfg.eval_every and self.iteration % cfg.eval_every == 0:
                    self.save()
                    ev = self.evaluate()
                elif cfg.save_every and self.iteration % cfg.save_every == 0:
                    self.save()
                gb = self.games_by_n
                mean = lambda v: round(float(np.mean(v)), 5) if v else ""
                log.writerow([self.iteration, self.games, gb.get(2, 0), gb.get(3, 0), gb.get(4, 0),
                              gb.get("league", 0), self.positions, mean(losses),
                              round(turns / len(jobs), 1), ev.get("eval_2p", ""),
                              ev.get("eval_4p", ""), round(time.time() - t0, 1),
                              mean(aux_losses), mean(oracle_losses), exploit_games or "", mean(exploit_losses)])
                logf.flush()
                if ev:
                    print(f"it {self.iteration} games {self.games} (2p {gb.get(2, 0)} / 3p {gb.get(3, 0)} / "
                          f"4p {gb.get(4, 0)}) loss {np.mean(losses):.4f} vs {cfg.eval_opponent} "
                          f"2p {ev['eval_2p']:.1%} 4p {ev['eval_4p']:.1%}", flush=True)
        self.save()
