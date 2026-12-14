// Runs the Python engine (Pyodide) off the main thread so the page never freezes
// while the AI thinks. The value network's matrix products run here in JavaScript.
import { loadPyodide } from "./pyodide/pyodide.mjs";

let session = null;
let newSession = null;
let layers = null; // [{W: Float32Array, b: Float32Array, nIn, nOut}]

function predict(rows) {
  const out = new Array(rows.length);
  for (let r = 0; r < rows.length; r++) {
    let h = rows[r];
    for (let l = 0; l < layers.length; l++) {
      const { W, b, nIn, nOut } = layers[l];
      const z = Float64Array.from(b);
      for (let i = 0; i < nIn; i++) {
        const xi = h[i];
        if (xi === 0) continue; // inputs are mostly 0/1 planes
        const off = i * nOut;
        for (let j = 0; j < nOut; j++) z[j] += xi * W[off + j];
      }
      if (l < layers.length - 1) for (let j = 0; j < nOut; j++) if (z[j] < 0) z[j] = 0;
      h = z;
    }
    const x = Math.max(-30, Math.min(30, h[0]));
    out[r] = 1 / (1 + Math.exp(-x));
  }
  return out;
}
self.mlpPredict = predict;

// The exact solver: the Rust core compiled to WebAssembly (web/solver-wasm).
let wasm = null;
async function loadSolver() {
  const res = await fetch("solver.wasm");
  const { instance } = await WebAssembly.instantiate(await res.arrayBuffer(), {});
  wasm = instance.exports;
}
self.rkSolve = (mand, opt, wflat, minPoints) => {
  const IN = new Float64Array(wasm.memory.buffer, wasm.input_ptr(), wasm.input_len());
  IN.set(mand, 0);
  IN.set(opt, 53);
  IN[106] = minPoints;
  IN.set(wflat, 107);
  const r = wasm.solve();
  if (r < 0) throw new Error("solver: bad input");
  if (r === 0) return [];
  const OUT = new Float64Array(wasm.memory.buffer, wasm.output_ptr(), 3);
  const n = OUT[2];
  return Array.from(new Float64Array(wasm.memory.buffer, wasm.output_ptr(), 3 + 9 * n));
};

async function loadModel() {
  const meta = await (await fetch("model/model.json")).json();
  self.calibJSON = JSON.stringify(meta.calibration || null);
  const buf = await (await fetch("model/model.bin")).arrayBuffer();
  const all = new Float32Array(buf);
  layers = [];
  let off = 0;
  for (let i = 0; i < meta.shapes.length; i += 2) {
    const [nIn, nOut] = meta.shapes[i];
    const W = all.subarray(off, off + nIn * nOut);
    off += nIn * nOut;
    const b = all.subarray(off, off + nOut);
    off += nOut;
    layers.push({ W, b, nIn, nOut });
  }
}

async function init() {
  post({ type: "progress", text: "파이썬 엔진 불러오는 중…" });
  const [pyodide] = await Promise.all([
    loadPyodide({ indexURL: new URL("./pyodide/", import.meta.url).href }),
    loadModel(),
    loadSolver(),
  ]);
  post({ type: "progress", text: "규칙 엔진·AI 준비 중…" });
  const files = await (await fetch("py/manifest.json")).json();
  for (const f of files) {
    const text = await (await fetch("py/" + f)).text();
    const path = "/home/pyodide/" + f;
    pyodide.FS.mkdirTree(path.substring(0, path.lastIndexOf("/")));
    pyodide.FS.writeFile(path, text);
  }
  newSession = pyodide.runPython(`
import sys
sys.path.insert(0, "/home/pyodide")
import js
from pyodide.ffi import to_js
from rummikub.play import Session
from rummikub import solver
assert solver.DEFAULT_BACKEND == "rust", "WebAssembly solver not active"

def _predict(X):
    return js.mlpPredict(to_js(X)).to_py()

import json as _json
_calibration = _json.loads(str(js.calibJSON))

def new_session(opponent, seed, human_first):
    # the network is always loaded: it plays as "value" and gives hints against either opponent
    return Session(predict=_predict, opponent=opponent, seed=seed, human_first=human_first,
                   calibration=_calibration)
new_session
`);
}

function post(msg) {
  self.postMessage(msg);
}

const ready = init().then(
  () => post({ type: "ready" }),
  (e) => post({ type: "fatal", text: String(e && e.stack ? e.stack : e) }),
);

self.onmessage = async (ev) => {
  const { id, cmd, args } = ev.data;
  await ready;
  try {
    let result;
    const t0 = performance.now();
    if (cmd === "new") {
      if (session) session.destroy();
      session = newSession(args.opponent, args.seed, args.humanFirst);
      result = session.state();
    } else if (cmd === "state") result = session.state();
    else if (cmd === "check") result = session.check(JSON.stringify(args.sets));
    else if (cmd === "play") result = session.human_play(JSON.stringify(args.sets));
    else if (cmd === "draw") result = session.human_draw();
    else if (cmd === "ai") result = session.ai_move();
    else if (cmd === "hint") result = session.hint();
    else if (cmd === "plan") result = session.plan(JSON.stringify(args.sets), JSON.stringify(args.target));
    else throw new Error("unknown command " + cmd);
    post({ type: "reply", id, ok: true, result: JSON.parse(result), ms: performance.now() - t0 });
  } catch (e) {
    post({ type: "reply", id, ok: false, error: String(e && e.message ? e.message : e) });
  }
};
