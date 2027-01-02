// The neutral package behaves as the package it was made from, bit for bit.
//
//   node scripts/neutral_equivalence.mjs <original-dir> <neutral-dir> <name-map.json>
//
// <original-dir> holds the wasm-bindgen `--target web --out-name p` output, <neutral-dir> the
// package scripts/neutral_pkg.py made from it, <name-map.json> its private name map. The same
// scene (a static plane, two dynamic bodies on a ball joint, 120 steps of 1/60) runs through both,
// (and a second scene through the rest of the API, `wide`), and the positions, rotations and the
// whole serialized state (`serializeState`: positions,
// velocities, rotations, angular velocities, sleep state) must be equal byte for byte: renaming and
// overwriting text must not change behaviour. The wasm API exports no law identifier, so a string
// that feeds one is kept out by the build's source check (neutral_pkg.py --data-literals), not
// here. Exit 0 when equal, 1 when not, 2 when nothing could be compared.

import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [origDir, neutralDir, mapFile] = process.argv.slice(2);
if (!origDir || !neutralDir || !mapFile) {
  console.error("usage: neutral_equivalence.mjs <original-dir> <neutral-dir> <name-map.json>");
  process.exit(2);
}
const map = JSON.parse(fs.readFileSync(mapFile, "utf8")).api;

async function load(dir, base) {
  const glue = await import(pathToFileURL(path.join(dir, `${base}.js`)).href);
  glue.initSync({ module: fs.readFileSync(path.join(dir, `${base}${base === "p" ? "_bg" : ""}.wasm`)) });
  return glue;
}

// the API of the original package: the methods and static functions of its world class, its free
// functions and the constructor (the glue's own helpers that free a world are not API)
function exportsOf(glue) {
  const World = glue.WasmPhysicsWorld;
  const own = new Set(["constructor", "free", "__destroy_into_raw", "__wrap"]);
  const fns = (o) => Object.getOwnPropertyNames(o).filter((n) => typeof o[n] === "function" && !own.has(n) && !n.startsWith("__"));
  const free = Object.keys(glue).filter((n) => typeof glue[n] === "function" && !["initSync", "default", "WasmPhysicsWorld"].includes(n) && !n.startsWith("__"));
  return new Set([...fns(World.prototype), ...fns(World), ...free, "new"]);
}

// calls a function of the original name on either package; a name the package does not have is an
// error (never a silent undefined, which would compare as equal on both sides), and every name
// called is recorded so that the run can require the whole API
function api(glue, neutral, called) {
  const name = (n) => {
    if (neutral && !(n in map)) throw new Error(`the name map has no ${n}`);
    return neutral ? map[n] : n;
  };
  const World = glue[name("WasmPhysicsWorld")];
  if (typeof World !== "function") throw new Error("the package has no world class");
  const fn = (holder, n) => {
    const f = holder[name(n)];
    if (typeof f !== "function") throw new Error(`the package has no ${n}`);
    called.add(n);
    return f;
  };
  return {
    world: () => fn(World, "withConfig").call(World, 0, -10, 0, 8, 4),
    fresh: () => {
      called.add("new");
      return new World();
    },
    call: (w, n, ...args) => fn(w, n).apply(w, args),
    free: (n, ...args) => fn(glue, n)(...args),
    // another class of the package, by its original name, and its static functions
    klass: (n) => {
      const C = glue[name(n)];
      if (typeof C !== "function") throw new Error(`the package has no ${n}`);
      called.add(n);
      return C;
    },
    statik: (C, n, ...args) => fn(C, n).apply(C, args),
    // a getter: `length` is a JS builtin name the renamer keeps (scripts/neutral_pkg.py
    // JS_BUILTINS), so it is read by its own name in both packages; any other getter goes through the map
    prop: (o, n) => {
      const key = n === "length" ? n : name(n);
      const v = o[key];
      if (v === undefined || typeof v === "function") throw new Error(`the package has no getter ${n}`);
      called.add(n);
      return v;
    },
  };
}

const f = (x) => new Float64Array(x);
// an add must succeed: an id that is not a number (a refused add gives undefined) would compare as
// equal on both sides, so it stops the run
const id = (x, what) => {
  if (typeof x !== "number" || !Number.isFinite(x)) throw new Error(`${what} gave no id (${x})`);
  return x;
};
// a yes / no result or a count, as bytes
const val = (x, what) => {
  if (typeof x !== "boolean" && typeof x !== "number") throw new Error(`${what} gave ${x}`);
  return f([Number(x)]);
};

// a refused call must throw an error of this name in both packages: a page compares it as text, and
// the renamer overwrites engine names in the text of the wasm (scripts/neutral_pkg.py)
const refusedAs = (word, call) => {
  let got = "no refusal";
  try {
    call();
  } catch (e) {
    got = e.name;
  }
  if (got !== word) throw new Error(`a refusal should be named ${word}, got ${got}`);
  return new TextEncoder().encode(got);
};

function run(a) {
  const w = a.world();
  const plane = id(a.call(w, "addStaticPlane", 0, 1, 0, 0), "addStaticPlane");
  const b0 = id(a.call(w, "addDynamicBody", 0, 5, 0, 1), "addDynamicBody");
  const b1 = id(a.call(w, "addDynamicBody", 1, 5, 0, 2), "addDynamicBody");
  const joint = id(a.call(w, "addBallJoint", b0, b1, f([0, 0, 0, -1, 0, 0])), "addBallJoint");
  for (let i = 0; i < 120; i++) a.call(w, "step", 1 / 60);
  return {
    ids: f([plane, b0, b1, joint]),
    positions: a.call(w, "getPositions"),
    rotations: a.call(w, "getRotations"),
    serializedState: a.call(w, "serializeState"),
  };
}

// a small block of water in its own world (a water step costs far more than a body step, so it
// stays out of the long scenes): a ball coupled to it, a few steps, the particles read back and the
// ball decoupled; every value compared
function water(a) {
  const w = a.world();
  const out = {};
  a.call(w, "setSubsteps", 1);
  const ball = id(a.call(w, "addDynamicBody", 0.2, 0.25, 0.2, 1), "addDynamicBody");
  const block = id(a.call(w, "addWaterBlock", f([0, 0, 0]), f([0.4, 0.4, 0.4]), 0.1, f([-0.2, 0, -0.2]), f([0.6, 1, 0.6])), "addWaterBlock");
  out.ids = f([ball, block]);
  out.count = val(a.call(w, "fluidParticleCount", block), "fluidParticleCount");
  out.coupled = val(a.call(w, "coupleWaterBody", block, ball, 0, 0.08, 0, 0), "coupleWaterBody");
  for (let i = 0; i < 3; i++) a.call(w, "step", 1 / 60);
  out.positions = a.call(w, "fluidPositions", block);
  if (!(out.positions instanceof Float64Array) || out.positions.length === 0) throw new Error("fluidPositions gave no particles");
  out.digest = a.call(w, "stateDigest");
  out.decoupled = val(a.call(w, "decoupleWaterBody", block, ball), "decoupleWaterBody");
  out.after = a.call(w, "stateDigest");
  return out;
}

// a small water film in its own world: rain on a slope with an open edge, a pour, a few steps, the
// depths and the ledger read back; every value compared
function film(a) {
  const w = a.world();
  const out = {};
  const heights = f([0.003, 0.002, 0.001, 0, 0.003, 0.002, 0.001, 0]);
  const i = id(a.call(w, "addWaterFilm", 4, 2, 0.01, 0.5, -0.5, heights, 300, 20, true), "addWaterFilm");
  out.ids = f([i]);
  out.poured = val(a.call(w, "pourWater", i, 0.515, -0.485, 5e-8), "pourWater");
  for (let n = 0; n < 30; n++) a.call(w, "step", 1 / 60);
  for (const n of ["waterFilmDepths", "waterFilmLedger", "waterFilmWork"]) {
    out[n] = a.call(w, n, i);
    if (!(out[n] instanceof Float64Array) || out[n].length === 0) throw new Error(`${n} gave no values`);
  }
  out.digest = a.call(w, "stateDigest");
  return out;
}

// a small box of smoke in its own world: a source, a puff, a few steps, both fields and the ledger
// read back; every value compared
function smoke(a) {
  const w = a.world();
  const out = {};
  const i = id(a.call(w, "addSmokeBox", 4, 8, 4, 0.01, true), "addSmokeBox");
  out.ids = f([i]);
  out.source = val(a.call(w, "addSmokeSource", i, 1, 0, 1, 3, 1, 3, 200, 0.1), "addSmokeSource");
  out.puff = val(a.call(w, "addSmokePuff", i, 0, 5, 1, 2, 7, 2, 40, 0.5), "addSmokePuff");
  for (let n = 0; n < 30; n++) a.call(w, "step", 1 / 60);
  for (const n of ["smokeHeat", "smokeSoot", "smokeLedger"]) {
    out[n] = a.call(w, n, i);
    if (!(out[n] instanceof Float64Array) || out[n].length === 0) throw new Error(`${n} gave no values`);
  }
  out.digest = a.call(w, "stateDigest");
  return out;
}

// a tap over a film, with a spray between them: the parcels in the air and where the water is
function spray(a) {
  const w = a.world();
  const out = {};
  const add = (...args) => id(a.call(w, "addWaterFilm", ...args), "addWaterFilm");
  const top = add(1, 1, 0.01, 0.02, 0.03, f([0.3]), 36000, 0, true, true);
  const catches = add(5, 5, 0.01, 0, 0.01, f(new Array(25).fill(0)), 0, 0, false, true);
  const s = id(a.call(w, "addWaterSpray", new Uint32Array([top]), new Uint32Array([catches]), 0.002, -0.1, -0.2, -0.1, -0.2, 0.2, 0.4, 0.2), "addWaterSpray");
  out.ids = f([top, catches, s]);
  for (let n = 0; n < 40; n++) a.call(w, "step", 1 / 60);
  for (const n of ["waterSprayParcels", "waterSprayLedger"]) {
    out[n] = a.call(w, n, s);
    if (!(out[n] instanceof Float64Array) || out[n].length === 0) throw new Error(`${n} gave no values`);
  }
  out.digest = a.call(w, "stateDigest");
  return out;
}

// a car driven over a plane: what its wheels do and where it goes
function vehicle(a) {
  const w = a.world();
  const out = {};
  id(a.call(w, "addStaticPlane", 0, 1, 0, 0), "addStaticPlane");
  const body = a.call(w, "addDynamicBody", 0, 0.8, 0, 1000);
  out.moments = val(a.call(w, "setBodyInertia", body, 1500, 1800, 500), "setBodyInertia");
  const wheels = [[-0.8, 1.2], [0.8, 1.2], [-0.8, -1.2], [0.8, -1.2]]
    .flatMap(([x, z]) => [x, -0.2, z, 0.3, 0.3, 5e4, 4500, z > 0 ? 0.5 : 0, z < 0 ? 1 : 0]);
  const car = id(a.call(w, "addVehicle", body, 0, f(wheels), f([12, 7]), 100, 7000, 2500, 1500, 1500, 5000, 8e4, 6e4, 0.66, 0), "addVehicle");
  out.driven = val(a.call(w, "driveVehicle", car, 1, 0, 0, 0.3, 1), "driveVehicle");
  for (let n = 0; n < 40; n++) a.call(w, "step", 1 / 60);
  out.state = a.call(w, "vehicleState", car);
  if (!(out.state instanceof Float64Array) || out.state.length === 0) throw new Error("vehicleState gave no values");
  out.digest = a.call(w, "stateDigest");
  return out;
}

// a row of sources beside a block of glass: the field and its clock
function wave(a) {
  const w = a.world();
  const out = {};
  const cells = Array.from({ length: 30 * 24 }, (_, i) => (i % 30 > 12 && i % 30 < 18 ? 2.25 : 1));
  const i = id(a.call(w, "addWaveField", 30, 24, 1, 120, true, false, f(cells), f([]), f([11, 1, 1, 20, 1, 0.2])), "addWaveField");
  for (let n = 0; n < 20; n++) a.call(w, "step", 1 / 60);
  out.driven = val(a.call(w, "driveWave", i, 0, 0.5, 0.25), "driveWave");
  for (let n = 0; n < 20; n++) a.call(w, "step", 1 / 60);
  for (const n of ["waveField", "waveState"]) {
    out[n] = a.call(w, n, i);
    if (!(out[n] instanceof Float64Array) || out[n].length === 0) throw new Error(`${n} gave no values`);
  }
  out.digest = a.call(w, "stateDigest");
  return out;
}

// a shock and a heat pulse in a tube of gas: the gas, its clock and a gas that has not stopped
function tube(a) {
  const w = a.world();
  const out = {};
  const half = (l, r) => Float64Array.from({ length: 24 }, (_, i) => (i < 12 ? l : r));
  const i = id(a.call(w, "addGasTube", 1 / 24, 1, 1.4, half(1, 0.125), half(0.5, 0), half(1, 0.1), false, true), "addGasTube");
  for (let n = 0; n < 20; n++) {
    if (n === 7 && a.call(w, "heatGas", i, 4, 12) !== true) throw new Error("heatGas was refused");
    a.call(w, "step", 1 / 60);
  }
  for (const n of ["gasTube", "gasState"]) {
    out[n] = a.call(w, n, i);
    if (!(out[n] instanceof Float64Array) || out[n].length === 0) throw new Error(`${n} gave no values`);
  }
  out.gasStopped = new TextEncoder().encode(a.call(w, "gasStopped", i) ?? "runs");
  out.digest = a.call(w, "stateDigest");
  out.refusal = refusedAs("cell", () => a.call(w, "heatGas", i, 99, 1));
  // two halves that part at 8 leave an open tube empty: the gas stops, and says so in a word
  const e = a.world();
  id(a.call(e, "addDynamicBody", 0, 50, 0, 1), "addDynamicBody");
  const eight = (l, r) => Float64Array.from({ length: 8 }, (_, k) => (k < 4 ? l : r));
  const j = id(a.call(e, "addGasTube", 0.01, 1, 3, eight(1, 1), eight(-8, 8), eight(1, 1), true, true), "addGasTube");
  let why;
  for (let n = 0; n < 1500 && why === undefined; n++) {
    a.call(e, "step", 1 / 60);
    why = a.call(e, "gasStopped", j);
  }
  if (why !== "cold") throw new Error(`the empty tube should stop as cold, got ${why}`);
  out.stopped = new TextEncoder().encode(why);
  return out;
}

// a block of ice at a warm wall and a hand that warms it: heat, solid parts and surface
function melt(a) {
  const w = a.world();
  const out = {};
  const start = Float64Array.from({ length: 512 }, (_, k) => ((k * 7 + 3) % 9) - 6);
  const walls = [undefined, 12, undefined, undefined, -5, undefined];
  const add = (t) => a.call(w, "addMeltingBox", 8, 8, 8, 0.002, 2.2, 1.93e6, 0.6, 4.19e6, 3.06e8, 0, 40, walls, t);
  const i = id(add(start), "addMeltingBox");
  for (let n = 0; n < 40; n++) {
    if (n === 15 && a.call(w, "warmMelt", i, 0.008, 0.008, 0.008, 0.005, 20) !== true) throw new Error("warmMelt was refused");
    a.call(w, "step", 1 / 60);
  }
  const surface = a.call(w, "meltSurface", i);
  out.positions = surface.positions;
  out.triangles = surface.triangles;
  for (const n of ["meltSolid", "meltTemperature", "meltState"]) out[n] = a.call(w, n, i);
  for (const [n, v] of Object.entries(out)) if (!ArrayBuffer.isView(v) || v.length === 0) throw new Error(`${n} gave no values`);
  out.digest = a.call(w, "stateDigest");
  out.refusal = refusedAs("miss", () => a.call(w, "warmMelt", i, -1, 0, 0, 0.1, 1));
  out.small = refusedAs("small", () => add(start.map((_, k) => (k ? 1 : -1))));
  return out;
}

// a coil held warm at one end, a flame at its middle and colder air: heat and shape
function strip(a) {
  const w = a.world();
  const out = {};
  const layer = (expansion) => Float64Array.of(0.0001, 1.5e11, expansion, 60, 3.5e6);
  const start = Float64Array.from({ length: 128 }, (_, k) => 20 + ((k * 7) % 5) * 10);
  const add = (coil) => a.call(w, "addBimetalStrip", layer(1e-6), layer(1.9e-5), 0.2, coil, 10, 20, 20, 5, 80, undefined, start);
  const i = id(add(100), "addBimetalStrip");
  for (let n = 0; n < 40; n++) {
    if (n === 15 && a.call(w, "warmStrip", i, 0.08, 0.12, 300) !== true) throw new Error("warmStrip was refused");
    if (n === 25 && a.call(w, "setStripAir", i, -15) !== true) throw new Error("setStripAir was refused");
    a.call(w, "step", 1 / 60);
  }
  for (const n of ["stripShape", "stripTemperature", "stripState"]) out[n] = a.call(w, n, i);
  for (const [n, v] of Object.entries(out)) if (!ArrayBuffer.isView(v) || v.length === 0) throw new Error(`${n} gave no values`);
  out.digest = a.call(w, "stateDigest");
  out.refusal = refusedAs("miss", () => a.call(w, "warmStrip", i, 1, 2, 1));
  out.air = refusedAs("limit", () => a.call(w, "setStripAir", i, 5000));
  out.bent = refusedAs("bent", () => add(1000));
  return out;
}

// a bumpy land with an open edge, dug by hand, lifted faster and left by its sea
function land(a) {
  const w = a.world();
  const out = {};
  const start = Float64Array.from({ length: 96 }, (_, k) => ((k * k * 7 + k * 3) % 23) / 2);
  const add = (edges) => a.call(w, "addRiverLand", 12, 8, 100, 0.0007, 0.4, 0.05, 0.001, 1000, 60000, Uint8Array.from(edges), 1, start);
  const i = id(add([1, 0, 0, 1]), "addRiverLand");
  for (let n = 0; n < 40; n++) {
    if (n === 10 && a.call(w, "raiseLand", i, 650, 350, 150, -20) !== true) throw new Error("raiseLand was refused");
    if (n === 20 && a.call(w, "setLandUplift", i, 0.002) !== true) throw new Error("setLandUplift was refused");
    if (n === 30 && a.call(w, "setLandSea", i, -5) !== true) throw new Error("setLandSea was refused");
    a.call(w, "step", 1 / 60);
  }
  for (const n of ["landHeights", "landWater", "landArea", "landState"]) out[n] = a.call(w, n, i);
  for (const [n, v] of Object.entries(out)) if (!ArrayBuffer.isView(v) || v.length === 0) throw new Error(`${n} gave no values`);
  out.digest = a.call(w, "stateDigest");
  out.refusal = refusedAs("miss", () => a.call(w, "raiseLand", i, -900, 0, 10, 1));
  out.uplift = refusedAs("limit", () => a.call(w, "setLandUplift", i, 5));
  out.sea = refusedAs("limit", () => a.call(w, "setLandSea", i, 1e6));
  out.shut = refusedAs("shut", () => add([0, 0, 0, 0]));
  return out;
}

// a block split by a ball that is thrown at it and pushed on the way
function split(a) {
  // a world that slows no motion down
  const w = a.fresh();
  a.call(w, "setGravity", 0, -9.81, 0);
  a.call(w, "setSubsteps", 8);
  const out = {};
  const add = (strength) => a.call(w, "addSplitBlock", 0, 2, 0, 0.01, 0.005, 0.3, 0.008325, 0.015, 0.19, 1.82e9, 380, 1190, strength, 0.24);
  const ball = (x, y) => {
    const b = id(a.call(w, "addDynamicBody", x, y, 0, 0.2082), "addDynamicBody");
    if (a.call(w, "setCollisionRadius", b, 0.0185) !== true) throw new Error("setCollisionRadius was refused");
    return b;
  };
  const block = id(add(1.6e8), "addSplitBlock");
  const first = ball(0, 2.1);
  out.weak = refusedAs("weak", () => add(1e6));
  if (a.call(w, "listSplitBall", block, first) !== true) throw new Error("listSplitBall was refused");
  a.call(w, "setVelocity", first, 0, -1, 0);
  out.reason = refusedAs("substep", () => {
    try {
      a.call(w, "step", 1 / 29);
    } catch (e) {
      // the error's own name is one the renamer overwrites, the reason is a plain word
      if (e.block !== block || e.ball !== first) throw e;
      throw Object.assign(new Error(e.message), { name: e.reason });
    }
  });
  for (let n = 0; n < 60; n++) {
    a.call(w, "step", 1 / 60);
    if (n === 7) a.call(w, "applyImpulse", first, 0, -0.01, 0);
  }
  for (const n of ["splitBlockState", "splitBlockBend", "splitBlockSearches", "splitBallMotion"]) {
    out[n] = a.call(w, n, block);
    if (!(out[n] instanceof Float64Array) || out[n].length === 0) throw new Error(`${n} gave no values`);
  }
  for (const n of ["splitBallPlace", "splitBallOutside"]) {
    const word = a.call(w, n, block);
    if (typeof word !== "string") throw new Error(`${n} gave no word`);
    out[n] = new TextEncoder().encode(word);
  }
  out.splitBallBody = val(a.call(w, "splitBallBody", block), "splitBallBody");
  out.splitBallCompared = val(a.call(w, "splitBallCompared", block), "splitBallCompared");
  out.digest = a.call(w, "stateDigest");
  if (a.call(w, "unlistSplitBall", block, first) !== true) throw new Error("unlistSplitBall was refused");
  // one that a hand would let go deep in the slit
  const deep = ball(0, 1.85);
  out.deep = refusedAs("deep", () => a.call(w, "listSplitBall", block, deep));
  return out;
}

// a small crystal that is heated: the places of its atoms, their clock and energies
function crystal(a) {
  const w = a.world();
  const out = {};
  const places = Float64Array.from({ length: 81 }, (_, k) => 1.25 * ([1, 3, 9].map((d) => Math.floor(k / 3 / d) % 3)[k % 3] + 0.5));
  const speeds = Float64Array.from({ length: 81 }, (_, k) => ((k * 7 + 3) % 9) / 8 - 0.5);
  const i = id(a.call(w, "addAtomBox", 1, 1, 3.75, 3.75, 3.75, places, speeds), "addAtomBox");
  for (let n = 0; n < 40; n++) {
    if (n === 15 && a.call(w, "heatAtoms", i, 1.5) !== true) throw new Error("heatAtoms was refused");
    a.call(w, "step", 1 / 60);
  }
  for (const n of ["atomPositions", "atomState"]) {
    out[n] = a.call(w, n, i);
    if (!(out[n] instanceof Float64Array) || out[n].length === 0) throw new Error(`${n} gave no values`);
  }
  out.atomsStopped = new TextEncoder().encode(a.call(w, "atomsStopped", i) ?? "run");
  out.digest = a.call(w, "stateDigest");
  out.refusal = refusedAs("factor", () => a.call(w, "heatAtoms", i, 3));
  return out;
}

// a ball thrown through a medium that takes another one along: how the medium moves
function bath(a) {
  const w = a.world();
  const out = {};
  for (const x of [0, 5]) id(a.call(w, "addDynamicBody", x, 9, 0, 1.5), "addDynamicBody");
  a.call(w, "setVelocity", 0, 3, -1, 2);
  const i = id(a.call(w, "addDragMedium", 7, 0.5, 0, 0, new Uint32Array([0, 1]), new Float64Array([20, 9])), "addDragMedium");
  for (let n = 0; n < 20; n++) a.call(w, "step", 1 / 60);
  for (const n of ["mediumVelocity", "mediumMomentum"]) {
    out[n] = a.call(w, n, i);
    if (!(out[n] instanceof Float64Array) || out[n].length === 0) throw new Error(`${n} gave no values`);
  }
  out.digest = a.call(w, "stateDigest");
  // 0.6 of the ball's speed in a substep at 8 of them, 1.2 at 4
  const strong = a.world();
  const ball = id(a.call(strong, "addDynamicBody", 0, 9, 0, 1), "addDynamicBody");
  id(a.call(strong, "addDragMedium", 1e6, 0, 0, 0, new Uint32Array([ball]), f([288])), "addDragMedium");
  out.refusal = refusedAs("drag", () => a.call(strong, "setSubsteps", 4));
  return out;
}

// a soft block that lands beside the origin and is poked: its vertices and its skin
function soft(a) {
  const w = a.world();
  const out = {};
  const i = id(a.call(w, "addSoftBlock", 2, 1, 1, 0.05, 0.1, 0.02, 0, 3e4, 0.3, 500, 0.005, 0.5), "addSoftBlock");
  for (let n = 0; n < 20; n++) a.call(w, "step", 1 / 60);
  out.poked = val(a.call(w, "pokeSoftBlock", i, 0.1, 0.05, 0, 0.04, 1, 2, -1), "pokeSoftBlock");
  for (let n = 0; n < 20; n++) a.call(w, "step", 1 / 60);
  for (const [n, kind] of [["softBlockPositions", Float64Array], ["softBlockSurface", Uint32Array]]) {
    out[n] = a.call(w, n, i);
    if (!(out[n] instanceof kind) || out[n].length === 0) throw new Error(`${n} gave no values`);
  }
  out.digest = a.call(w, "stateDigest");
  return out;
}

// a second scene through the rest of the API: every joint kind, shaped bodies, a height field and a
// triangle mesh, material and gravity setters, a magnet, impulses, the scene queries, removal, and a save /
// step / load round trip; every value the API returns is compared (the setters return nothing)
function wide(a) {
  const w = a.world();
  const out = {};
  const add = (n, ...args) => id(a.call(w, n, ...args), n);
  out.statics = f([
    add("addStaticPlane", 0, 1, 0, 0),
    add("addStaticHeightField", f([0, 0.1, 0.2, 0.1, 0.3, 0.1, 0, 0.2, 0]), 3, 3, 1, 4, 0, 4),
    add("addStaticTriMesh", f([-8, 0.5, -8, -6, 0.5, -8, -8, 0.5, -6]), new Uint32Array([0, 1, 2])),
  ]);
  const b = [];
  for (let i = 0; i < 6; i++) b.push(add("addDynamicBody", i * 0.7, 2 + i, 0.3 * i, 1 + i));
  b.push(add("addStaticBody", 3, 0.5, 3));
  b.push(add("addKinematicBody", -3, 1, -3));
  b.push(add("addShapedBody", 0, 0.3, 0.2, 0.4, 2, 1, 6, 1));
  b.push(add("addShapedBody", 1, 0.2, 0.5, 0, 1, -1, 6, 1));
  b.push(add("addShapedBody", 3, 0.3, 0.2, 0.25, 1, 2, 7, -1));
  out.bodies = f(b);
  out.joints = f([
    add("addHingeJoint", b[0], b[1], f([0.3, 0, 0, -0.3, 0, 0]), f([0, 0, 1, 0, 0, 1])),
    add("addFixedJoint", b[1], b[2], f([0, 0.4, 0, 0, -0.4, 0]), f([0, 0, 0, 1])),
    add("addSliderJoint", b[2], b[3], f([1, 0, 0]), f([0, 0, 0, 0, 0, 0])),
    add("addSpringJoint", b[3], b[4], f([0, 0, 0, 0, 0, 0]), 1.2, 40, 0.5),
    add("addBallJoint", b[4], b[5], f([0, 0, 0, -0.5, 0, 0])),
  ]);
  a.call(w, "setRestitution", b[0], 0.6);
  a.call(w, "setFriction", b[1], 0.2);
  a.call(w, "setGravityScale", b[2], 0.5);
  out.radiusSet = val(a.call(w, "setCollisionRadius", b[3], 0.45), "setCollisionRadius");
  // a registered material for body 0 and a magnet beside its fall, pulling that material
  const mat = id(a.call(w, "registerMaterial", 0.4, 0.3), "registerMaterial");
  out.material = f([mat]);
  out.materialSet = val(a.call(w, "setBodyMaterial", b[0], mat), "setBodyMaterial");
  out.magnet = f([id(a.call(w, "addMagnet", 0.3, 0.8, 0, 0, 400, 0, 0.1, mat, 3, 1.7e6, 7850), "addMagnet")]);
  // the magnet's pull on a probe of that material beside it (the law a step applies)
  out.magnetForce = f(a.call(w, "magnetForceAt", mat, 0.6, 0.8, 0, 0.1, 2.0) ?? []);
  // an orientation and a spin set directly (both report whether the body exists)
  out.rotationSet = val(a.call(w, "setRotation", b[1], 0, 0.3826834323650898, 0, 0.9238795325112867), "setRotation");
  out.spinSet = val(a.call(w, "setAngularVelocity", b[2], 0, 0, 1.5), "setAngularVelocity");
  // a body locked to the x-y plane (z position, x and y rotations), and the lock read back
  out.axisLockSet = val(a.call(w, "setBodyAxisLock", b[4], 28), "setBodyAxisLock");
  out.axisLock = val(a.call(w, "bodyAxisLock", b[4]), "bodyAxisLock");
  // a wind zone over the scene: a resident, in the snapshot and the digest from here on
  out.wind = f([id(a.call(w, "addWindZone", -9, -9, -9, 9, 9, 9, 1, 0, 0.5, 2, 0.5, 1.5, 1.2, 0.9, 0.3), "addWindZone")]);
  // a pool under the scene: another resident, its count in the snapshot and the digest
  out.pool = f([id(a.call(w, "addBuoyancyZone", -9, -9, -9, 9, 0.5, 9, 40, 10, 0.75, 0.3), "addBuoyancyZone")]);
  // a rope tied to one body: a resident whose particles are in the snapshot and the digest
  out.rope = f([id(a.call(w, "addRope", [0, 6, 0], [1, 5, 0], 4, 0.5, 0.99, null, [0, 0, 0], b[5], [0, 0, 0]), "addRope")]);
  // two bodies and a static one that attract each other: a resident with its list in the digest
  out.attraction = f([id(a.call(w, "addNBody", new Uint32Array([b[1], b[2], b[6]]), f([0, 0, 3]), 0.5, 0.25), "addNBody")]);
  a.call(w, "applyImpulse", b[5], 1, 2, -0.5);
  a.call(w, "setVelocity", b[4], 0.5, 0, 0.25);
  a.call(w, "setKinematicTarget", b[7], -2.5, 1.2, -3, 0, 0.3826834323650898, 0, 0.9238795325112867);
  a.call(w, "setPosition", b[6], 3, 0.6, 3.2);
  a.call(w, "setVelocitiesBatch", f(b.flatMap((_, i) => [0.1 * i, 0, -0.05 * i])));
  a.call(w, "applyImpulsesBatch", f([b[0], 0, 1, 0, b[2], 0.5, 0, 0, 99, 1, 1, 1]));
  out.cleared = val(a.call(w, "clearCollisionRadius", b[3]), "clearCollisionRadius");
  out.clearedAgain = val(a.call(w, "clearCollisionRadius", b[3]), "clearCollisionRadius");
  a.call(w, "setSubsteps", 6);
  a.call(w, "stepN", 1 / 60, 90);
  a.call(w, "setGravity", 0, -9.5, 0.3);
  out.shapeSet = val(a.call(w, "setBodyShape", b[8], 2, 0.3, 0.6, 0), "setBodyShape");
  // the contacts of a step that has some (an empty array compares nothing)
  for (let i = 0; i < 60; i++) {
    a.call(w, "step", 1 / 60);
    const events = a.call(w, "getContactEvents");
    if (out.contactEvents === undefined && events.length > 0) out.contactEvents = events;
  }
  if (out.contactEvents === undefined) throw new Error("getContactEvents returned nothing in 60 steps");
  out.removed = val(a.call(w, "removeJoint", 1), "removeJoint");
  out.removedStatic = val(a.call(w, "removeStaticCollider", 2), "removeStaticCollider");
  out.counts = f(["bodyCount", "jointCount", "staticColliderCount"].map((n) => val(a.call(w, n), n)[0]));
  out.types = f(b.map((i) => val(a.call(w, "getBodyType", i), "getBodyType")[0]));
  // the queries must hit something (an empty result compares nothing); checked with every value below
  out.raycast = a.call(w, "raycast", 0, 10, 0, 0, -1, 0, 50, 4);
  out.castRay = a.call(w, "castRay", f([0.2, 10, 0.1]), f([0, -1, 0]), 50, undefined);
  out.castSphere = a.call(w, "castSphere", f([1, 10, 0]), 0.3, f([0, -1, 0]), 50, undefined);
  out.castCapsule = a.call(w, "castCapsule", f([0, 10, 1]), f([0, 10.5, 1]), 0.2, f([0, -1, 0]), 50, undefined);
  out.overlap = a.call(w, "overlapSphere", f([0, 1, 0]), 3, undefined);
  out.observe = a.call(w, "observeBody", b[0]);
  // the rope's particles after the steps (the rope is the third resident)
  out.ropePositions = a.call(w, "ropePositions", out.rope[0]);
  // the energy of the attraction at the head of the last substep (the fourth resident)
  out.attractionEnergy = val(a.call(w, "nbodyPotential", out.attraction[0]), "nbodyPotential");
  out.states = a.call(w, "getStates");
  out.velocities = a.call(w, "getVelocities");
  const saved = a.call(w, "serializeState");
  out.saved = saved;
  for (let i = 0; i < 30; i++) a.call(w, "step", 1 / 60);
  out.after = a.call(w, "serializeState");
  out.loaded = val(a.call(w, "deserializeState", saved), "deserializeState");
  out.reloaded = a.call(w, "serializeState");
  // the whole-world snapshot and its identifiers, then a restore after more steps: the steps must move
  // the digest (a restore that does nothing would otherwise compare as equal on both sides)
  const snap = a.call(w, "snapshotWorld");
  out.snapshot = snap;
  out.digest = a.call(w, "stateDigest");
  out.lawId = a.call(w, "lawId");
  for (let i = 0; i < 10; i++) a.call(w, "step", 1 / 60);
  out.movedDigest = a.call(w, "stateDigest");
  if (out.movedDigest.every((x, i) => x === out.digest[i])) throw new Error("the steps after snapshotWorld did not move the digest");
  if (a.call(w, "restoreWorld", snap) !== undefined) throw new Error("restoreWorld returned a value");
  out.restoredDigest = a.call(w, "stateDigest");
  // a soft letter: a square outline cut into a cloth, grabbed at its centre, moved, read back,
  // released, grabbed again and thrown; every cloth export is called and every value compared
  const cloth = id(
    a.call(w, "addClothOutline", f([0, 0, 0, 1, 0, 0, 0, 1, 0]), f([0, 0, 0.3, 0, 0.3, 0.3, 0, 0.3]),
      new Uint32Array([4]), 0.1, 0.01, 0, 0, 4, 2, 0.98, 0, 0),
    "addClothOutline",
  );
  if (cloth < 0) throw new Error("addClothOutline refused the square");
  out.clothCount = val(a.call(w, "clothCount"), "clothCount");
  out.clothParticles = val(a.call(w, "clothParticleCount", cloth), "clothParticleCount");
  out.clothRest = a.call(w, "clothRestPositions", cloth);
  out.clothTriangles = a.call(w, "clothTriangles", cloth);
  // a number, the id clothMoveGrab takes (undefined when no particle is in reach)
  const grab = id(a.call(w, "clothGrab", cloth, 0.15, 0.15, 0, 0.2), "clothGrab");
  out.clothMoved = val(a.call(w, "clothMoveGrab", grab, 0.15, 0.25, 0.1), "clothMoveGrab");
  for (let i = 0; i < 10; i++) a.call(w, "step", 1 / 60);
  out.clothPositions = a.call(w, "clothPositions", cloth);
  out.clothAsleep = val(a.call(w, "clothAsleep", cloth), "clothAsleep");
  out.clothReleased = val(a.call(w, "clothRelease", grab), "clothRelease");
  // after the first grab the particle nearest the origin is 0.221 m from it, out of a 0.2 reach, so
  // the second grab is at the centre again (0.03 m from that particle)
  const grab2 = id(a.call(w, "clothGrab", cloth, 0.15, 0.15, 0, 0.2), "the second clothGrab");
  out.clothThrown = val(a.call(w, "clothReleaseWithVelocity", grab2, 0, 0.5, 0), "clothReleaseWithVelocity");
  for (let i = 0; i < 5; i++) a.call(w, "step", 1 / 60);
  out.clothBytes = a.call(w, "clothStateBytes", cloth);
  out.clothDigest = a.call(w, "clothStateDigest", cloth);
  const version = a.free("alicePhysicsVersion");
  if (typeof version !== "string") throw new Error(`alicePhysicsVersion gave ${version}`);
  out.version = new TextEncoder().encode(version);
  const sid = a.free("semanticsId");
  if (!(sid instanceof Uint8Array) || sid.length !== 32) throw new Error(`semanticsId gave ${sid}`);
  out.semanticsId = sid;
  // a blow from a point, holds that pull bodies to places and let go, all through the step
  out.radial = val(a.call(w, "applyRadialImpulse", 0, 1, 0, 6, 3), "applyRadialImpulse");
  out.held = val(a.call(w, "holdBody", b[0], 0, 1.5, 0, 8), "holdBody");
  out.moved = val(a.call(w, "moveHold", b[0], 0.2, 1.6, 0), "moveHold");
  for (let i = 0; i < 20; i++) a.call(w, "step", 1 / 60);
  out.released = val(a.call(w, "releaseHold", b[0]), "releaseHold");
  out.formed = val(a.call(w, "formBodies", new Uint32Array([b[1], b[2]]), f([0, 1, 0, 0.5, 1, 0]), 8), "formBodies");
  for (let i = 0; i < 20; i++) a.call(w, "step", 1 / 60);
  out.letGo = val(a.call(w, "releaseHolds"), "releaseHolds");
  out.heldState = a.call(w, "serializeState");
  // the input log: two entries, its code, and back
  const Log = a.klass("WasmInputLog");
  const log = new Log();
  if (a.call(log, "record", 3, new Uint8Array([1, 2])) !== true) throw new Error("record refused the first entry");
  a.call(log, "record", 7, new Uint8Array([9]));
  out.logLength = val(a.prop(log, "length"), "length");
  out.logStep = f([a.call(log, "stepAt", 1)]);
  out.logInput = a.call(log, "inputAt", 0);
  const code = a.call(log, "toCode", new Uint8Array(32).map((_, i) => i));
  if (typeof code !== "string") throw new Error(`toCode gave ${code}`);
  out.logCode = new TextEncoder().encode(code);
  const back = a.statik(Log, "fromCode", code);
  out.logBack = val(a.prop(back, "length"), "length");
  out.codeHead = a.statik(Log, "codeHead", code);
  const fresh = a.fresh();
  out.freshCount = val(a.call(fresh, "bodyCount"), "bodyCount");
  return out;
}

const neutralBase = fs.readdirSync(neutralDir).find((f) => /^p-[0-9a-f]{12}\.js$/.test(f))?.slice(0, -3);
if (!neutralBase) {
  console.error("neutral_equivalence: no p-<h12>.js in the neutral directory");
  process.exit(2);
}
const origGlue = await load(origDir, "p");
const calledA = new Set();
const calledB = new Set();
let a;
let b;
try {
  const origApi = api(origGlue, false, calledA);
  const neutralApi = api(await load(neutralDir, neutralBase), true, calledB);
  const all = (x) => ({ ...run(x), ...Object.fromEntries([wide, water, film, smoke, spray, vehicle, wave, soft, bath, tube, crystal, melt, strip, land, split].flatMap((s) => Object.entries(s(x)).map(([k, v]) => [`${s.name}.${k}`, v]))) });
  a = all(origApi);
  b = all(neutralApi);
} catch (e) {
  console.error(`neutral_equivalence: ${e.message}`);
  process.exit(2);
}
// the scenes must go through every export of the package, on both sides
const exported = exportsOf(origGlue);
const missed = [...exported].filter((n) => !calledA.has(n)).sort();
const sameCalls = calledA.size === calledB.size && [...calledA].every((n) => calledB.has(n));
console.log(`API exports called: ${exported.size - missed.length} of ${exported.size}`);
if (exported.size === 0 || missed.length || !sameCalls) {
  console.error(`neutral_equivalence: not called: ${missed.join(", ") || "(none)"}; same calls on both sides: ${sameCalls}`);
  process.exit(2);
}
const bytes = (x) => Buffer.from(x.buffer, x.byteOffset, x.byteLength);
let compared = 0;
let differ = 0;
for (const k of Object.keys(a)) {
  // every value must be bytes and not empty (a missing or empty one would compare nothing)
  if (!ArrayBuffer.isView(a[k]) || a[k].length === 0) {
    console.error(`neutral_equivalence: the original package gave no ${k} (or an empty one)`);
    process.exit(2);
  }
  compared += 1;
  const same = ArrayBuffer.isView(b[k]) && bytes(a[k]).equals(bytes(b[k]));
  if (!same) differ += 1;
  console.log(`${k}: ${same ? "equal" : "DIFFERENT"} (${bytes(a[k]).length} bytes)`);
}
if (compared === 0) {
  console.error("neutral_equivalence: compared nothing");
  process.exit(2);
}
console.log(`neutral equivalence: ${compared} values compared, ${differ} different`);
process.exit(differ ? 1 : 0);
