"""Is playing a joker early a mistake? (experiment, not part of any agent)

Compares the learned agent with a copy that is *forced* to keep its jokers unless the
play empties its rack (or it cannot make the initial meld otherwise). If the forced copy
wins more, the network undervalues jokers; if not, its early joker plays are fine.
Also reports how often the learned agent plays a joker while a joker-free play of the
same size existed.

    python scripts/joker_experiment.py models/m4.npz --games 400
"""

import argparse
import multiprocessing as mp
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rummikub.agents import make_agent  # noqa: E402
from rummikub.agents.value import ValueAgent  # noqa: E402
from rummikub.arena import wilson  # noqa: E402
from rummikub.game import Action, GameState, Rules  # noqa: E402
from rummikub.mlp import MLP  # noqa: E402
from rummikub.tiles import JOKER  # noqa: E402


class KeepJokers(ValueAgent):
    def evaluate(self, obs):
        scored = super().evaluate(obs)
        if not obs.hand[JOKER]:
            return scored
        n = sum(obs.hand)
        keep = [(v, S) for v, S in scored if S is None or S[JOKER] == 0 or sum(S) == n]
        if not obs.melded[obs.player] and not any(S is not None for _, S in keep):
            return scored  # cannot meld without the joker
        return keep or scored


def _game(args):
    model, opp, seed, variant = args
    net = MLP.load(model)
    me = seed % 2
    cls = KeepJokers if variant == "keep" else ValueAgent
    a = cls(net, seed=seed, hold_jokers=True)
    b = make_agent(opp, seed=seed + 1)
    g = GameState.new(Rules(num_players=2), seed=seed, first_player=(seed // 2) % 2)
    early = 0
    while not g.done:
        p = g.current
        obs = g.observation(p)
        if p == me:
            v, S = a.evaluate(obs)[0]
            if S is not None and S[JOKER] and sum(S) < sum(obs.hand):
                early += 1
            g.step(Action.draw() if S is None else Action.put(S))
        else:
            g.step(b.act(obs))
    return g.rewards()[me], early


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--opponents", nargs="+", default=["tactician", "greedy-tiles"])
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--seed", type=int, default=990_000)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    with mp.get_context("fork").Pool(a.workers) as pool:
        for opp in a.opponents:
            for variant in ("free", "keep"):
                res = pool.map(_game, [(a.model, opp, a.seed + i, variant) for i in range(a.games)])
                w = sum(r for r, _ in res)
                lo, hi = wilson(w, a.games)
                early = sum(e for _, e in res) / a.games
                label = "network decides" if variant == "free" else "forced to keep jokers"
                print(f"vs {opp:13s} {label:22s} win {w / a.games:.1%} ({lo:.1%}-{hi:.1%}), "
                      f"joker played before going out: {early:.2f} times/game", flush=True)


if __name__ == "__main__":
    main()
