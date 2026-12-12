"""Train the M3 after-state value agent by self-play. Resumable: rerun to continue."""

import argparse
import os
import sys

# Self-play runs one process per core; tiny matrix products are fastest single-threaded
# (multi-threaded BLAS in every worker oversubscribes the CPU badly).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rummikub.train import TrainConfig, Trainer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/m3")
    ap.add_argument("--minutes", type=float, default=9.0)
    ap.add_argument("--games-per-iter", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-games", type=int, default=200)
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--lam", type=float, default=0.7, help="TD(lambda); 1.0 = Monte-Carlo")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--init-from", default=None, help="copy state.pkl from another run to start")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--features", type=int, default=1, help="feature version for a new run (2 = + mobility)")
    a = ap.parse_args()
    if a.init_from and not (Path(a.out) / "state.pkl").exists():
        import shutil

        Path(a.out).mkdir(parents=True, exist_ok=True)
        shutil.copy(Path(a.init_from) / "state.pkl", Path(a.out) / "state.pkl")
        import pickle

        from rummikub.features import dim_of

        with open(Path(a.out) / "state.pkl", "rb") as f:
            st = pickle.load(f)
        if st["net"].params[0].shape[0] < dim_of(a.features):
            st["net"].widen_input(dim_of(a.features))  # warm start: new features begin at zero weight
            with open(Path(a.out) / "state.pkl", "wb") as f:
                pickle.dump(st, f)
    cfg = TrainConfig(out=a.out, minutes=a.minutes, games_per_iter=a.games_per_iter,
                      eval_every=a.eval_every, eval_games=a.eval_games, epsilon=a.epsilon,
                      workers=a.workers, lam=a.lam, lr=a.lr, features=a.features)
    Trainer(cfg).run()


if __name__ == "__main__":
    main()
