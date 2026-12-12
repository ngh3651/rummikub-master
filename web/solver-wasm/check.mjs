// Runs solver.wasm on cases written by scripts/check_wasm_solver.py and prints the raw results.
import { readFileSync } from "node:fs";

const [wasmPath, casesPath] = process.argv.slice(2);
const { instance } = await WebAssembly.instantiate(readFileSync(wasmPath), {});
const w = instance.exports;
const cases = JSON.parse(readFileSync(casesPath, "utf8"));
const results = cases.map(({ mandatory, optional, wflat, min_points }) => {
  const IN = new Float64Array(w.memory.buffer, w.input_ptr(), w.input_len());
  IN.set(mandatory, 0);
  IN.set(optional, 53);
  IN[106] = min_points;
  IN.set(wflat, 107);
  const r = w.solve();
  if (r !== 1) return r;
  const n = new Float64Array(w.memory.buffer, w.output_ptr(), 3)[2];
  return Array.from(new Float64Array(w.memory.buffer, w.output_ptr(), 3 + 9 * n));
});
process.stdout.write(JSON.stringify(results));
