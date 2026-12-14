"""Fit the display correction of ``rummikub.calibration`` for one model (2-player beta).

Plays the model (standing in for a person who follows its advice) against each
opponent type, checks the correction by two-fold cross-validation over whole games and
fits the shipped coefficients on all games.
Writes ``models/<model>.calib.json``, which ``scripts/build_web.py`` ships to the beta.

    python scripts/fit_calibration.py models/m4.npz --games 600 --rows-dir runs/calib_m4
    python scripts/fit_calibration.py models/m4.npz --refit --rows-dir runs/calib_m4   # reuse saved games
"""

import argparse
import json
import multiprocessing as mp
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from rummikub import calibration  # noqa: E402
from rummikub.agents import make_agent  # noqa: E402
from rummikub.agents.value import ValueAgent  # noqa: E402
from rummikub.game import Action, GameState, Rules  # noqa: E402
from rummikub.mlp import MLP  # noqa: E402

OPPONENTS = {"greedy": "greedy-tiles", "value": "value:{model}"}


def _game(args):
    model, opp, seed = args
    me = seed % 2
    a = ValueAgent(MLP.load(model), seed=seed)
    b = make_agent(opp, seed=seed + 1)
    g = GameState.new(Rules(num_players=2), seed=seed, first_player=(seed // 2) % 2)
    rows = []
    while not g.done:
        p = g.current
        obs = g.observation(p)
        if p == me:
            v, S = a.evaluate(obs)[0]
            rows.append((v, obs.hand_sizes[1 - me], sum(obs.hand)))
            g.step(Action.draw() if S is None else Action.put(S))
        else:
            g.step(b.act(obs))
    r = g.rewards()[me]
    return [(v, o, m, r) for v, o, m in rows]


def report(rows, coef, name):
    a = np.array(rows)
    raw = a[:, 0]
    cal = np.array([calibration.apply(coef, v, int(o), int(m)) for v, o, m, _ in rows]) if coef else raw
    y = a[:, 3]
    lines = [f"  {name}: {len(rows)} decisions, actual {y.mean():.1%}, raw {raw.mean():.1%}, calibrated {cal.mean():.1%}"]
    for lo, hi in ((1, 1), (2, 2), (3, 4), (5, 8), (9, 99)):
        sel = (a[:, 1] >= lo) & (a[:, 1] <= hi)
        if sel.sum():
            lines.append(f"    opponent {lo}-{hi} tiles: n={sel.sum():5d} actual {y[sel].mean():.1%} "
                         f"raw {raw[sel].mean():.1%} calibrated {cal[sel].mean():.1%}")
    brier_raw = float(np.mean((raw - y) ** 2))
    brier_cal = float(np.mean((cal - y) ** 2))
    lines.append(f"    Brier score raw {brier_raw:.4f} -> calibrated {brier_cal:.4f}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--games", type=int, default=600)
    ap.add_argument("--seed", type=int, default=770_000)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--rows-dir", default=None, help="save (or with --refit, load) the recorded decisions here")
    ap.add_argument("--refit", action="store_true",
                    help="reuse rows saved earlier in --rows-dir; play games only for opponents without saved rows")
    a = ap.parse_args()
    out = {"model": Path(a.model).name,
           "features": "1, logit(v), log1p(opp_min), log1p(my_now), 1/opp_min",
           "players": 2, "coef": {}}
    rows_dir = Path(a.rows_dir) if a.rows_dir else None
    if rows_dir:
        rows_dir.mkdir(parents=True, exist_ok=True)
    with mp.get_context("fork").Pool(a.workers) as pool:
        for key, spec in OPPONENTS.items():
            spec = spec.format(model=a.model)
            saved = rows_dir / f"{key}.json" if rows_dir else None
            if a.refit and saved and saved.exists():
                games = json.loads(saved.read_text())
            else:
                games = pool.map(_game, [(a.model, spec, a.seed + i) for i in range(a.games)])
                if saved:
                    saved.write_text(json.dumps(games))
            # two folds of whole games; blocks of 4 seeds so each fold has every seat / first-player combination
            folds = [[r for i, g in enumerate(games) if (i // 4) % 2 == k for r in g] for k in (0, 1)]
            coef = calibration.fit(folds[0] + folds[1])
            out["coef"][key] = coef
            print(f"opponent {key} ({spec}): coef {np.round(coef, 3).tolist()} (fit on all {len(games)} games)")
            for k in (0, 1):
                held_coef = calibration.fit(folds[1 - k])
                print(report(folds[k], None, f"fold {k} held-out, raw"))
                print(report(folds[k], held_coef, f"fold {k} held-out, calibrated (fit on the other fold)"), flush=True)
    path = Path(a.model).with_suffix(".calib.json")
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
