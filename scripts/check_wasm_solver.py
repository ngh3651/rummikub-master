"""Differential check: the WebAssembly solver (browser beta) must equal the Python reference.

    cargo build --release --target wasm32-unknown-unknown --manifest-path web/solver-wasm/Cargo.toml
    python scripts/check_wasm_solver.py            # needs node
"""

import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from rummikub import solver  # noqa: E402
from rummikub.agents import GreedyAgent, RandomAgent  # noqa: E402
from rummikub.game import GameState, Rules  # noqa: E402
from rummikub.tiles import NUM_TYPES  # noqa: E402
from test_solver import constructed_counts, random_counts  # noqa: E402

WASM = ROOT / "web" / "solver-wasm" / "target" / "wasm32-unknown-unknown" / "release" / "rummikub_solver_wasm.wasm"


def cases(n_random: int = 1500):
    rng = random.Random(20)
    for _ in range(n_random):
        lo = rng.randint(1, 9)
        table = constructed_counts(rng, rng.randint(1, 4)) if rng.random() < 0.6 else random_counts(
            rng, rng.randint(0, 10), lo, lo + 4)
        hand = random_counts(rng, rng.randint(0, 8), lo, min(13, lo + 4))
        hand = [max(0, min(h, 2 - t)) for h, t in zip(hand, table)]
        w = None if rng.random() < 0.3 else [rng.uniform(-1, 2) for _ in range(NUM_TYPES)]
        yield table, hand, w, 0
        yield hand, [0] * NUM_TYPES, None, 30
        yield [0] * NUM_TYPES, hand, w, 30
    agents = [GreedyAgent("tiles"), RandomAgent(seed=3), GreedyAgent("points"), RandomAgent(seed=4)]
    for seed in range(4):
        g = GameState.new(Rules(num_players=4), seed=seed)
        while not g.done:
            if g.turn % 3 == 0:
                w = [rng.uniform(-1, 2) for _ in range(NUM_TYPES)]
                yield list(g.table), list(g.hands[g.current]), w, 0
            g.step(agents[g.current].act(g.observation()))


def raw(steps):
    out = []
    for (v, c), ch in steps:
        if ch[0] == "c":
            out.append([v, c, 0, *ch[1:7]])
        else:
            out.append([v, c, 1, ch[1], ch[2], 0, 0, 0, 0])
    return out


def main() -> None:
    items, expected = [], []
    for m, o, w, mp in cases():
        wpre = solver._prefix_weights(o, w)
        items.append({"mandatory": m, "optional": o, "wflat": [x for t in wpre for x in t], "min_points": mp})
        res = solver._steps_py(m, o, wpre, mp)
        expected.append(None if res is None else [res[0], res[1], raw(res[2])])
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(items, f)
    out = subprocess.run(["node", str(ROOT / "web" / "solver-wasm" / "check.mjs"), str(WASM), f.name],
                         check=True, capture_output=True, text=True).stdout
    got = json.loads(out)
    bad = 0
    for i, (e, g) in enumerate(zip(expected, got)):
        if e is None:
            ok = g == 0
        else:
            ok = isinstance(g, list) and g[0] == e[0] and g[1] == e[1] and int(g[2]) == len(e[2]) and [
                [int(x) for x in g[3 + 9 * k: 12 + 9 * k]] for k in range(len(e[2]))] == e[2]
        if not ok:
            bad += 1
            if bad <= 3:
                print("mismatch", i, items[i], e, g)
    print(f"{len(expected)} cases, {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
