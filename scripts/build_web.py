"""Assemble the static browser beta (GitHub Pages) into one folder.

    python scripts/build_web.py --out _site --pyodide-dir node_modules/pyodide

Layout of the output:
    index.html, app.js, worker.js, style.css   UI (web/)
    py/rummikub/...  + py/manifest.json        the NumPy-free part of the engine
    model/model.bin + model/model.json         value-network weights as raw float32
    solver.wasm                                the Rust solver compiled to WebAssembly
    pyodide/                                   Pyodide runtime (vendored, same origin)

Build the WebAssembly solver first:
    cargo build --release --target wasm32-unknown-unknown --manifest-path web/solver-wasm/Cargo.toml
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PYODIDE_VERSION = "314.0.8"
PY_FILES = [
    "rummikub/__init__.py",
    "rummikub/tiles.py",
    "rummikub/sets.py",
    "rummikub/solver.py",
    "rummikub/game.py",
    "rummikub/lite.py",
    "rummikub/play.py",
    "rummikub/moves.py",
    "rummikub/agents/__init__.py",
    "rummikub/agents/candidates.py",
    "rummikub/agents/lookahead.py",
    "rummikub/agents/endgame.py",
    "rummikub/calibration.py",
    "rummikub_core.py",  # browser shim that forwards to solver.wasm
]
WASM = ROOT / "web" / "solver-wasm" / "target" / "wasm32-unknown-unknown" / "release" / "rummikub_solver_wasm.wasm"
PYODIDE_FILES = ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"]


def export_model(npz: Path, out: Path) -> None:
    data = np.load(npz)
    params = [data[f"arr_{i}"].astype("<f4") for i in range(len(data.files))]
    shapes = []
    for i in range(0, len(params), 2):
        W, b = params[i], params[i + 1]
        assert W.ndim == 2 and b.shape == (W.shape[1],)
        shapes += [list(W.shape), list(b.shape)]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "model.bin", "wb") as f:
        for p in params:
            f.write(p.tobytes())
    meta = {"shapes": shapes, "source": npz.name}
    calib = npz.with_suffix(".calib.json")  # display correction per opponent (scripts/fit_calibration.py)
    if calib.exists():
        meta["calibration"] = json.loads(calib.read_text())["coef"]
    (out / "model.json").write_text(json.dumps(meta))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="_site")
    ap.add_argument("--model", default=str(ROOT / "models" / "m5.npz"))
    ap.add_argument("--pyodide-dir", default=None, help=f"unpacked npm package pyodide@{PYODIDE_VERSION}")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "web", out, ignore=shutil.ignore_patterns("solver-wasm", "py"))
    for f in PY_FILES:
        dst = out / "py" / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = ROOT / "web" / "py" / f if f == "rummikub_core.py" else ROOT / "src" / f
        shutil.copy(src, dst)
    if not WASM.exists():
        sys.exit(f"missing {WASM}: build web/solver-wasm first (see docstring)")
    shutil.copy(WASM, out / "solver.wasm")
    (out / "py" / "manifest.json").write_text(json.dumps(PY_FILES))
    export_model(Path(a.model), out / "model")
    if a.pyodide_dir:
        src = Path(a.pyodide_dir)
        version = json.loads((src / "package.json").read_text())["version"]
        if version != PYODIDE_VERSION:
            sys.exit(f"pyodide {version} found, expected {PYODIDE_VERSION}")
        (out / "pyodide").mkdir()
        for f in PYODIDE_FILES:
            shutil.copy(src / f, out / "pyodide" / f)
    (out / ".nojekyll").write_text("")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"built {out} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
