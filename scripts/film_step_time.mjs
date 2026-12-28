// same scenes through the package: node time.mjs <pkg/p.js> <n>
import { createRequire } from "node:module";
const p = createRequire(import.meta.url)(process.argv[2]);
const n = +(process.argv[3] ?? 32);
const { performance } = globalThis;
const inside = (x) => x >= Math.floor(n / 4) && x < Math.floor((3 * n) / 4);
const h2 = Math.floor(n / 2);
function bed(s, i, k, l) {
  const fall = (n - i) * l * 0.05;
  if (s === "pool") return inside(i) && inside(k) ? -0.005 : 0;
  if (s === "spill") return i >= Math.floor((3 * n) / 4) ? -0.02 : inside(i) && inside(k) ? -0.005 : inside(k) ? 0 : 0.01;
  if (s === "channel" && (k === h2 || k + 1 === h2)) return fall - 0.005;
  return fall;
}
for (const l of [0.001, 0.01]) for (const s of ["dry", "rain", "pool", "spill", "channel"]) {
  const w = p.WasmPhysicsWorld.withConfig(0, -9.80665, 0, 8, 4);
  const hs = new Float64Array(n * n);
  for (let k = 0; k < n; k++) for (let i = 0; i < n; i++) hs[i + k * n] = bed(s, i, k, l);
  const f = w.addWaterFilm(n, n, l, 0, 0, hs, s === "dry" ? 0 : 100, 0, true);
  if (f === undefined) { console.log(`WASM|scene=${s}|cell_mm=${l * 1e3}|grid=${n}|not added`); continue; }
  if (s === "pool" || s === "spill") for (let k = 0; k < n; k++) for (let i = 0; i < n; i++) if (inside(i) && inside(k)) w.pourWater(f, (i + 0.5) * l, (k + 0.5) * l, 0.0049 * l * l);
  const ms = []; let refused = "";
  for (let q = 0; q < 150; q++) {
    if (s === "channel") w.pourWater(f, 0.5 * l, (h2 + 0.5) * l, 0.001 * l * l);
    const t = performance.now();
    try { w.step(1 / 60); } catch { refused = `|refused=${q}`; break; }
    if (q >= 30) ms.push(performance.now() - t);
  }
  ms.sort((a, b) => a - b);
  console.log(`WASM|scene=${s}|cell_mm=${l * 1e3}|grid=${n}x${n}|median_ms=${ms[ms.length >> 1]?.toFixed(3)}|p95_ms=${ms[Math.floor(ms.length * 0.95)]?.toFixed(3)}|max_ms=${ms.at(-1)?.toFixed(3)}|frames=${ms.length}${refused}|digest=${Array.from(w.stateDigest().slice(0, 8), (x) => x.toString(16).padStart(2, "0")).join("")}`);
}
