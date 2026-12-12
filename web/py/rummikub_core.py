"""Browser stand-in for the ``rummikub_core`` Python extension.

``rummikub.solver`` imports ``rummikub_core`` when it exists and then uses the fast
backend. In the browser that name resolves to this file, which forwards to the very
same Rust solver compiled to WebAssembly (``web/solver-wasm``, loaded by worker.js).
"""

import js
from pyodide.ffi import to_js


def solve_steps(mandatory, optional, wpre, min_points=0):
    flat = [x for t in range(53) for x in wpre[t]]
    out = js.rkSolve(to_js(list(mandatory)), to_js(list(optional)), to_js(flat), min_points).to_py()
    if not out:
        return None
    n = int(out[2])
    steps = [tuple(int(x) for x in out[3 + 9 * i: 12 + 9 * i]) for i in range(n)]
    return out[0], int(out[1]), steps
