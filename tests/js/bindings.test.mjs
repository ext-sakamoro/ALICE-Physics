// End-to-end tests of the WebAssembly binding called from JavaScript, through the
// package wasm-bindgen generates (the same path a browser or Node application
// takes). Build the package first:
//   wasm-pack build --dev --target nodejs --out-dir <dir> -- --features wasm
// then run:
//   ALICE_JS_PKG=<dir> node --test tests/js/
//
// Expected values are closed forms (rest height = radius, arm length = anchor
// distance), not values produced by calling the binding.

import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import path from "node:path";

const pkgDir = process.env.ALICE_JS_PKG;
if (!pkgDir) throw new Error("set ALICE_JS_PKG to the wasm-pack output directory");
const { WasmPhysicsWorld, WasmInputLog, semanticsId } = createRequire(import.meta.url)(path.resolve(pkgDir, "alice_physics.js"));

const DT = 1 / 60;
const world = () => WasmPhysicsWorld.withConfig(0, -10, 0, 8, 4);
const pos = (w, id) => Array.from(w.getPositions().slice(3 * id, 3 * id + 3));
const vel = (w, id) => Array.from(w.getVelocities().slice(3 * id, 3 * id + 3));

test("a sphere dropped on a static plane rests at its radius", () => {
  const w = world();
  assert.equal(w.addStaticPlane(0, 1, 0, 0), 0);
  const ball = w.addDynamicBody(0, 3, 0, 1);
  assert.equal(w.setCollisionRadius(ball, 0.5), true);
  let lowest = Infinity;
  for (let i = 0; i < 240; i++) {
    w.step(DT);
    lowest = Math.min(lowest, pos(w, ball)[1]);
  }
  const [, y] = pos(w, ball);
  assert.ok(Math.abs(y - 0.5) <= 0.01, `rest height ${y}, expected 0.5`);
  assert.ok(lowest >= 0.5 - 0.01, `sank to ${lowest}`);
  assert.ok(Math.abs(vel(w, ball)[1]) <= 0.01, `vertical velocity ${vel(w, ball)[1]}`);
});

test("a sphere dropped on a flat height field rests at its radius above it", () => {
  const w = world();
  const h = 2;
  const heights = new Float64Array(4 * 4).fill(h);
  assert.equal(w.addStaticHeightField(heights, 4, 4, 1, -1.5, 0, -1.5), 0);
  const ball = w.addDynamicBody(0, 5, 0, 1);
  w.setCollisionRadius(ball, 0.5);
  for (let i = 0; i < 240; i++) w.step(DT);
  const [, y] = pos(w, ball);
  assert.ok(Math.abs(y - (h + 0.5)) <= 0.02, `rest height ${y}, expected ${h + 0.5}`);
});

test("a ball-jointed pendulum keeps its arm and swings", () => {
  const w = world();
  const pivot = w.addStaticBody(0, 0, 0);
  const bob = w.addDynamicBody(2, 0, 0, 1);
  assert.equal(w.addBallJoint(pivot, bob, new Float64Array([0, 0, 0, -2, 0, 0])), 0);
  assert.equal(w.jointCount(), 1);
  let lowest = 0;
  for (let i = 0; i < 180; i++) {
    w.step(DT);
    const [x, y, z] = pos(w, bob);
    const arm = Math.hypot(x, y, z);
    assert.ok(Math.abs(arm - 2) <= 0.05, `frame ${i}: arm ${arm}, expected 2`);
    lowest = Math.min(lowest, y);
  }
  assert.ok(lowest < -1, `the bob must swing down (lowest y ${lowest})`);
});

test("the same calls give bit-identical states", () => {
  const run = () => {
    const w = world();
    w.addStaticPlane(0, 1, 0, 0);
    const a = w.addShapedBody(0, 0.5, 0.5, 0.5, 2, 0, 4, 0);
    const b = w.addDynamicBody(0.3, 7, 0.1, 1);
    w.setCollisionRadius(b, 0.4);
    w.addSpringJoint(a, b, new Float64Array(6), 2, 40, 0.5);
    for (let i = 0; i < 120; i++) w.step(DT);
    return Array.from(w.getPositions());
  };
  assert.deepEqual(run(), run());
});

test("refused arguments return undefined / false and change nothing", () => {
  const w = world();
  const s = w.addStaticBody(0, 0, 0);
  const d = w.addDynamicBody(2, 0, 0, 1);
  const six = new Float64Array(6);
  assert.equal(w.setCollisionRadius(d, 0), false);
  assert.equal(w.setCollisionRadius(d, Number.NaN), false);
  assert.equal(w.setCollisionRadius(99, 1), false);
  assert.equal(w.addShapedBody(9, 1, 1, 1, 1, 0, 0, 0), undefined, "unknown shape kind");
  assert.equal(w.addShapedBody(0, 1, 1, 1, -1, 0, 0, 0), undefined, "negative density");
  assert.equal(w.addStaticPlane(0, 0, 0, 0), undefined, "zero normal");
  assert.equal(w.addStaticTriMesh(new Float64Array(9), new Uint32Array([0, 1, 3])), undefined, "index out of range");
  assert.equal(w.addBallJoint(d, d, six), undefined, "joint to itself");
  assert.equal(w.addBallJoint(s, 99, six), undefined, "unknown body");
  assert.equal(w.addHingeJoint(s, d, six, six), undefined, "zero axes");
  assert.equal(w.addSpringJoint(s, d, six, 1, 0, 0), undefined, "zero stiffness");
  assert.equal(w.removeJoint(0), false);
  assert.equal(w.jointCount(), 0);
  assert.equal(w.staticColliderCount(), 0);
  assert.equal(w.bodyCount(), 2);
});

// oracle: SHA-256 over the 32 domain bytes (themselves the SHA-256 of "alice-physics/state-digest/v1"), then
// snapshotWorld(), recomputed with WebCrypto (an implementation independent of the crate's)
async function digestOf(snapshot) {
  const text = new TextEncoder().encode("alice-physics/state-digest/v1");
  const domain = new Uint8Array(await crypto.subtle.digest("SHA-256", text));
  const all = new Uint8Array(domain.length + snapshot.length);
  all.set(domain, 0);
  all.set(snapshot, domain.length);
  return new Uint8Array(await crypto.subtle.digest("SHA-256", all));
}

const jointedScene = () => {
  const w = world();
  w.addStaticPlane(0, 1, 0, 0);
  const a = w.addDynamicBody(0, 5, 0, 1);
  const b = w.addDynamicBody(1, 5, 0, 2);
  w.addBallJoint(a, b, [0, 0, 0, -1, 0, 0]);
  return w;
};

test("stateDigest is SHA-256 of the domain and snapshotWorld (WebCrypto recomputation)", async () => {
  const w = jointedScene();
  for (let i = 0; i < 30; i++) w.step(DT);
  const d = w.stateDigest();
  assert.equal(d.length, 32);
  assert.deepEqual(Array.from(d), Array.from(await digestOf(w.snapshotWorld())));
  assert.equal(w.lawId().length, 32);
});

test("restoreWorld brings back joints that deserializeState drops, with the same digest", () => {
  const w = jointedScene();
  for (let i = 0; i < 20; i++) w.step(DT);
  const blob = w.snapshotWorld();
  const digest = Array.from(w.stateDigest());
  const fresh = world();
  fresh.restoreWorld(blob);
  assert.equal(fresh.jointCount(), 1);
  assert.deepEqual(Array.from(fresh.stateDigest()), digest);
  for (let i = 0; i < 40; i++) {
    w.step(DT);
    fresh.step(DT);
  }
  assert.deepEqual(Array.from(fresh.stateDigest()), Array.from(w.stateDigest()));
});

// A ball in a steady wind, no gravity, in a world built by withConfig, which keeps 0.99 of the
// velocity at the end of every frame. Within a frame of length T the drag u' = -c·u² (u = U - v,
// c = ½ρCdA/m) takes u to u/(1 + c·u·T), so the steady speed is the fixed point of
// v = 0.99·(U - u/(1 + c·u·T)). Here U = 10 m/s and c = 0.25 /m.
test("a ball in a wind zone reaches the speed where drag balances the frame damping", () => {
  const w = WasmPhysicsWorld.withConfig(0, 0, 0, 8, 4);
  const ball = w.addDynamicBody(0, 0, 0, 2);
  assert.equal(w.addWindZone(-1e3, -1e3, -1e3, 1e3, 1e3, 1e3, 1, 0, 0, 10, 0, 0, 1, 1, 1), 0);
  for (let i = 0; i < 1200; i++) w.step(DT);
  let want = 0;
  for (let i = 0; i < 5000; i++) {
    const u = 10 - want;
    want = 0.99 * (10 - u / (1 + 0.25 * u * DT));
  }
  const [vx, vy, vz] = vel(w, ball);
  assert.ok(Math.abs(vx - want) < 0.001 * want, `vx ${vx}, want ${want}`);
  assert.equal(vy, 0);
  assert.equal(vz, 0);
});

test("a gusting wind zone rewinds to the same bits through snapshotWorld", () => {
  const w = WasmPhysicsWorld.withConfig(0, -10, 0, 8, 4);
  w.addDynamicBody(0, 5, 0, 1);
  assert.equal(w.addWindZone(-50, -50, -50, 50, 50, 50, 1, 0, 0.5, 6, 3, 1.5, 1.2, 0.9, 0.4), 0);
  for (let i = 0; i < 30; i++) w.step(DT);
  const blob = w.snapshotWorld();
  const run = () => {
    for (let i = 0; i < 90; i++) w.step(DT);
    return [Array.from(w.stateDigest()), Array.from(w.getPositions())];
  };
  const first = run();
  w.restoreWorld(blob);
  assert.deepEqual(Array.from(w.snapshotWorld()), Array.from(blob));
  assert.deepEqual(run(), first);
});

test("a wind zone's arguments are checked and a world without it refuses its snapshot", () => {
  const w = WasmPhysicsWorld.withConfig(0, 0, 0, 8, 4);
  assert.equal(w.addWindZone(1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1), undefined, "inside out");
  assert.equal(w.addWindZone(0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 1, 1), undefined, "no direction");
  assert.equal(w.addWindZone(0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1), undefined, "no air");
  // past the range of the fixed point, on every argument and on either side
  const good = [0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1];
  for (let i = 0; i < good.length; i++) {
    for (const value of [1e19, 1e30, Number.MAX_VALUE, -1e19, -1e30, -Number.MAX_VALUE]) {
      const p = good.slice();
      p[i] = value;
      assert.equal(w.addWindZone(...p), undefined, `argument ${i} = ${value}`);
    }
  }
  assert.equal(w.addWindZone(0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1), 0);
  const blob = w.snapshotWorld();
  const plain = WasmPhysicsWorld.withConfig(0, 0, 0, 8, 4);
  assert.throws(() => plain.restoreWorld(blob));
});

// A sphere of half the fluid's density floats with its centre on the surface, where the submerged
// cap is half the ball: m·g = ρ·(V/2)·g. A rest height does not depend on the frame damping.
test("a ball of half the density floats on its centre, from the radius the world knows", () => {
  const w = WasmPhysicsWorld.withConfig(0, -10, 0, 8, 4);
  const volume = (4 * Math.PI) / 3;
  const ball = w.addDynamicBody(0, 0.25, 0, 0.5 * volume);
  assert.equal(w.setCollisionRadius(ball, 1), true);
  assert.equal(w.addBuoyancyZone(-1e3, -1e3, -1e3, 1e3, 0, 1e3, 1, 10, 8, 0), 0);
  for (let i = 0; i < 1800; i++) w.step(DT);
  const [x, y, z] = pos(w, ball);
  assert.ok(Math.abs(y) < 1e-3, `y ${y}`);
  assert.equal(x, 0);
  assert.equal(z, 0);
  // the same ball with half the radius displaces an eighth and sinks
  assert.equal(w.setCollisionRadius(ball, 0.5), true);
  for (let i = 0; i < 60; i++) w.step(DT);
  assert.ok(pos(w, ball)[1] < -0.1, `y ${pos(w, ball)[1]}`);
});

test("a buoyancy zone rewinds to the same bits through snapshotWorld", () => {
  const w = WasmPhysicsWorld.withConfig(0, -10, 0, 8, 4);
  const ball = w.addDynamicBody(0.5, 2, 0, 1);
  w.setCollisionRadius(ball, 0.6);
  assert.equal(w.addBuoyancyZone(-50, -50, -50, 50, 0, 50, 2, 10, 1.5, 0.5), 0);
  for (let i = 0; i < 30; i++) w.step(DT);
  const blob = w.snapshotWorld();
  const run = () => {
    for (let i = 0; i < 90; i++) w.step(DT);
    return [Array.from(w.stateDigest()), Array.from(w.getPositions())];
  };
  const first = run();
  w.restoreWorld(blob);
  assert.deepEqual(Array.from(w.snapshotWorld()), Array.from(blob));
  assert.deepEqual(run(), first);
});

test("a buoyancy zone's arguments are checked and a world without it refuses its snapshot", () => {
  const w = WasmPhysicsWorld.withConfig(0, 0, 0, 8, 4);
  assert.equal(w.addBuoyancyZone(1, 0, 0, 0, 1, 1, 1, 1, 0, 0), undefined, "inside out");
  assert.equal(w.addBuoyancyZone(0, 0, 0, 1, 1, 1, 0, 1, 0, 0), undefined, "no density");
  assert.equal(w.addBuoyancyZone(0, 0, 0, 1, 1, 1, 1, 0, 0, 0), undefined, "no gravity");
  assert.equal(w.addBuoyancyZone(0, 0, 0, 1, 1, 1, 1, 1, -1, 0), undefined, "negative drag");
  // past the range of the fixed point, on every argument and on either side
  const good = [0, 0, 0, 1, 1, 1, 1, 1, 0, 0];
  for (let i = 0; i < good.length; i++) {
    for (const value of [1e19, 1e30, Number.MAX_VALUE, -1e19, -1e30, -Number.MAX_VALUE]) {
      const p = good.slice();
      p[i] = value;
      assert.equal(w.addBuoyancyZone(...p), undefined, `argument ${i} = ${value}`);
    }
  }
  assert.equal(w.addBuoyancyZone(0, 0, 0, 1, 1, 1, 1, 1, 0, 0), 0);
  const blob = w.snapshotWorld();
  const plain = WasmPhysicsWorld.withConfig(0, 0, 0, 8, 4);
  assert.throws(() => plain.restoreWorld(blob));
});

function hangingBall(mass) {
  const w = WasmPhysicsWorld.withConfig(0, -10, 0, 8, 4);
  const top = w.addStaticBody(0, 0, 0);
  const ball = w.addDynamicBody(0.8, -1.8, 0, mass);
  const rope = w.addRope([0, 0, 0], [0.8, -1.8, 0], 8, 1, 1, top, [0, 0, 0], ball, [0, 0, 0]);
  return { w, ball, rope };
}

// oracle: a rope from JS holds the ball at its length while the ball swings past the bottom
test("a rope tied to a ball holds it at the rope's length and swings it", () => {
  const { w, ball, rope } = hangingBall(4);
  const length = Math.hypot(0.8, 1.8);
  let lowestX = Infinity;
  for (let i = 0; i < 128; i++) {
    w.step(1 / 64);
    const all = w.getPositions();
    const [x, y, z] = [all[ball * 3], all[ball * 3 + 1], all[ball * 3 + 2]];
    assert.ok(Math.abs(Math.hypot(x, y, z) - length) < length * 0.05, `frame ${i}`);
    lowestX = Math.min(lowestX, x);
  }
  assert.ok(lowestX < -0.1, `the ball swung to x = ${lowestX}`);
  const p = w.ropePositions(rope);
  assert.equal(p.length, 9 * 3);
  assert.deepEqual(Array.from(p.slice(0, 3)), [0, 0, 0], "the tied end stays on the anchor");
});

test("a rope rewinds to the same bits through snapshotWorld", () => {
  const { w } = hangingBall(4);
  for (let i = 0; i < 32; i++) w.step(1 / 64);
  const blob = w.snapshotWorld();
  for (let i = 0; i < 32; i++) w.step(1 / 64);
  const end = Array.from(w.snapshotWorld());
  w.restoreWorld(blob);
  for (let i = 0; i < 32; i++) w.step(1 / 64);
  assert.deepEqual(Array.from(w.snapshotWorld()), end);
});

test("a rope's arguments are checked and a world without it refuses its snapshot", () => {
  const w = WasmPhysicsWorld.withConfig(0, -10, 0, 8, 4);
  const o = [0, 0, 0];
  const x = [1, 0, 0];
  const add = (start, end, segments, mass, damping, body) =>
    w.addRope(start, end, segments, mass, damping, body, o, undefined, o);
  assert.equal(add(o, x, 0, 1, 1), undefined, "no segments");
  assert.equal(add(o, x, 2000, 1, 1), undefined, "too many segments");
  assert.equal(add(o, o, 2, 1, 1), undefined, "ends coincide");
  assert.equal(add(o, x, 2, 0, 1), undefined, "no mass");
  assert.equal(add(o, x, 2, 1, 1.5), undefined, "damping above 1");
  assert.equal(add(o, x, 2, 1, 1, 7), undefined, "no such body");
  for (const value of [1e19, 1e30, Number.MAX_VALUE, -1e19, -1e30, -Number.MAX_VALUE, NaN]) {
    assert.equal(add([value, 0, 0], x, 2, 1, 1), undefined, `start ${value}`);
    assert.equal(add(o, [0, value, 0], 2, 1, 1), undefined, `end ${value}`);
    assert.equal(add(o, x, 2, value, 1), undefined, `mass ${value}`);
    assert.equal(add(o, x, 2, 1, value), undefined, `damping ${value}`);
  }
  assert.equal(add(o, x, 2, 1, 1), 0);
  assert.equal(w.ropePositions(1), undefined, "no such participant");
  const blob = w.snapshotWorld();
  const plain = WasmPhysicsWorld.withConfig(0, -10, 0, 8, 4);
  assert.throws(() => plain.restoreWorld(blob));
});

test("a refused restoreWorld throws an Error named by its kind and changes nothing", () => {
  const w = jointedScene();
  const before = Array.from(w.stateDigest());
  const blob = jointedScene().snapshotWorld();
  blob[blob.length - 20] ^= 1;
  assert.throws(() => w.restoreWorld(blob), (e) => e instanceof Error && e.name === "ChecksumMismatch");
  assert.throws(() => w.restoreWorld(new Uint8Array(3)), (e) => e.name === "Truncated");
  assert.deepEqual(Array.from(w.stateDigest()), before);
});

test("one impulse changes the digest, the same calls do not", () => {
  const a = jointedScene();
  const b = jointedScene();
  assert.deepEqual(Array.from(a.stateDigest()), Array.from(b.stateDigest()));
  b.applyImpulse(0, 0, 1, 0);
  assert.notDeepEqual(Array.from(a.stateDigest()), Array.from(b.stateDigest()));
});

// golden (regenerated on purpose only, with the Rust test that pins the same two values,
// tests/state_digest.rs GOLDEN_STATE_DIGEST / GOLDEN_LAW_ID): the jointed scene after 120 steps
// must give these exact bytes in WebAssembly as on every native platform
// re-pinned under world snapshot version 11 (a cloth's area constraint): only the version in the header
// moved; the same value as GOLDEN_STATE_DIGEST in tests/state_digest.rs
// re-pinned under PHYSICS_SEMANTICS_ID 9257a7b8… (the new pins static plane, dynamic vehicle and dynamic vehicle without aerodynamics): the identifier in the header moved
test("the jointed scene's digest and law id are the golden the native platforms compute", () => {
  const w = jointedScene();
  for (let i = 0; i < 120; i++) w.step(DT);
  const hex = (b) => Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
// re-pinned under PHYSICS_SEMANTICS_ID 12b69825… (the new pin sdf collider contacts): the identifier in the header moved
  // re-pinned under PHYSICS_SEMANTICS_ID 0cbaea9d… (942b47c5, the try_step entries removed) and world snapshot version 12 (ff017ecf, a cloth's constraint rest values): the identifier and the version in the header moved; the same value as GOLDEN_STATE_DIGEST in tests/state_digest.rs; the same tree with the identifier set back to 12b69825…, WORLD_SNAPSHOT_VERSION to 11 and no appended rest lists gives the previous pin bit for bit
  // re-pinned under PHYSICS_SEMANTICS_ID da946cdb… (the mpm2d walls pin added and the fluid pbf pin re-recorded): the identifier in the header moved, nothing else
  // re-pinned under PHYSICS_SEMANTICS_ID 9008e203… (the Law output pin binding_api added; no stepped bit moved): the identifier in the header moved, nothing else
  // re-pinned under PHYSICS_SEMANTICS_ID bdb72ddc… (the pin fluid friction added): the identifier in the header moved, nothing else
  // re-pinned under PHYSICS_SEMANTICS_ID 40110118… (the pin held drops added): the identifier in the header moved, nothing else
  // re-pinned under PHYSICS_SEMANTICS_ID 2529705a… (the pin fluid pair balance added, the pin law output: binding_api moved): the identifier in the header moved, nothing else
  // re-pinned under PHYSICS_SEMANTICS_ID e91ee3f1… (the pin fluid ground resistance added): the identifier in the header moved, nothing else
  assert.equal(hex(w.stateDigest()), "a8a33fd8167f49ea636b806c9c486663eb9ce47f152f805bbf35dd90af7301ab");
  // re-pinned under PHYSICS_SEMANTICS_ID 12b69825… (the new pin sdf collider contacts): the identifier in the header moved (cfd5c515… → fd30df55…)
  // re-pinned under PHYSICS_SEMANTICS_ID 0cbaea9d… (942b47c5, the try_step entries removed) and world snapshot version 12 (ff017ecf, a cloth's constraint rest values): the identifier and the version in the header moved (fd30df55… → 56842f24…); the same tree with the identifier set back to 12b69825…, WORLD_SNAPSHOT_VERSION to 11 and no appended rest lists gives the previous pin bit for bit
  // re-pinned under PHYSICS_SEMANTICS_ID da946cdb… (the mpm2d walls pin added and the fluid pbf pin re-recorded): the identifier in the header moved, nothing else
  // re-pinned under PHYSICS_SEMANTICS_ID 9008e203… (the Law output pin binding_api added; no stepped bit moved): the identifier in the header moved, nothing else
  // re-pinned under PHYSICS_SEMANTICS_ID bdb72ddc… (the pin fluid friction added): the identifier in the header moved, nothing else
  // re-pinned under PHYSICS_SEMANTICS_ID 40110118… (the pin held drops added): the identifier in the header moved, nothing else
  // re-pinned under PHYSICS_SEMANTICS_ID 2529705a… (the pin fluid pair balance added, the pin law output: binding_api moved): the identifier in the header moved, nothing else
  // re-pinned under PHYSICS_SEMANTICS_ID e91ee3f1… (the pin fluid ground resistance added): the identifier in the header moved, nothing else
  assert.equal(hex(w.lawId()), "0852ba56b97622f6bd48bb7d262e8f071807f798746abe9ffd9dc8e6c8708de9");
});

test("setRotation normalises, refuses the zero quaternion and a bad id, and is saved by snapshotWorld", () => {
  const w = world();
  const b = w.addDynamicBody(0, 5, 0, 1);
  const before = Array.from(w.stateDigest());
  assert.equal(w.setRotation(b, 0, 0, 2, 0), true);
  assert.deepEqual(Array.from(w.getRotations().slice(4 * b, 4 * b + 4)), [0, 0, 1, 0]);
  assert.notDeepEqual(Array.from(w.stateDigest()), before);
  assert.equal(w.setRotation(b, 0, 0, 0, 0), false);
  assert.equal(w.setRotation(b, NaN, 0, 0, 1), false);
  assert.equal(w.setRotation(99, 0, 0, 0, 1), false);
  assert.deepEqual(Array.from(w.getRotations().slice(4 * b, 4 * b + 4)), [0, 0, 1, 0]);
});

test("a fixed joint takes a rotation of any size", () => {
  const w = WasmPhysicsWorld.withConfig(0, 0, 0, 8, 4);
  const a = w.addDynamicBody(0, 0, 0, 1);
  const b = w.addDynamicBody(0, 0, 0, 1);
  const anchors = new Float64Array(6);
  assert.notEqual(w.addFixedJoint(a, b, anchors, new Float64Array([8.3e15, -1.5e16, 3.1e15, -2.2e17])), undefined);
  assert.equal(w.addFixedJoint(a, b, anchors, new Float64Array(4)), undefined);
});

// a box at rest on a floor is asleep after 240 steps; a spin makes it turn
test("a spin wakes a sleeping body", () => {
  const w = new WasmPhysicsWorld();
  w.addStaticPlane(0, 1, 0, 0);
  const b = w.addShapedBody(0, 0.5, 0.5, 0.5, 1000, 0, 0.5, 0);
  for (let i = 0; i < 240; i++) w.step(DT);
  assert.equal(w.setAngularVelocity(b, 0, 3, 0), true);
  for (let i = 0; i < 10; i++) w.step(DT);
  assert.ok(Math.abs(w.getRotations()[4 * b + 3] - 1) > 1e-6);
});

// withConfig keeps the world's per-step damping, so the closed form (a half turn for pi rad/s
// over 1 s with no damping) is checked in the Rust test of binding_api; here: the turn is about
// z only, in the positive sense, and grows with time
test("setAngularVelocity turns a free body about the given axis", () => {
  const w = WasmPhysicsWorld.withConfig(0, 0, 0, 8, 4);
  const b = w.addDynamicBody(0, 0, 0, 1);
  assert.equal(w.setAngularVelocity(b, 0, 0, Math.PI), true);
  assert.equal(w.setAngularVelocity(99, 0, 0, 1), false);
  assert.equal(w.setAngularVelocity(b, Infinity, 0, 0), false);
  const angleAt = () => {
    const [qx, qy, qz, qw] = Array.from(w.getRotations().slice(4 * b, 4 * b + 4));
    assert.ok(Math.abs(qx) < 1e-9 && Math.abs(qy) < 1e-9, `${qx} ${qy}`);
    return 2 * Math.atan2(qz, qw);
  };
  for (let i = 0; i < 10; i++) w.step(DT);
  const early = angleAt();
  for (let i = 0; i < 10; i++) w.step(DT);
  const later = angleAt();
  assert.ok(early > 0 && later > early, `${early} then ${later}`);
});

test("an axis-locked body keeps its locked coordinates", () => {
  // a body thrown out of the x-y plane and locked to it (z position, x and y rotations: 4 + 8
  // + 16) keeps z = 0 exactly and falls under gravity as before; a seventh bit is refused
  const w = world();
  const b = w.addDynamicBody(0, 10, 0, 1);
  assert.equal(w.setBodyAxisLock(b, 28), true);
  assert.equal(w.bodyAxisLock(b), 28);
  assert.equal(w.setBodyAxisLock(b, 64), false);
  assert.equal(w.setBodyAxisLock(9, 4), false);
  assert.equal(w.bodyAxisLock(9), undefined);
  w.setVelocity(b, 1, 0, 3);
  for (let k = 0; k < 30; k++) w.step(DT);
  const [x, y, z] = pos(w, b);
  assert.equal(z, 0);
  assert.equal(vel(w, b)[2], 0);
  assert.ok(x > 0.4 && y < 10, `${x} ${y}`);
});

// the semantics identifier is the one the world snapshot's header carries (the snapshot is written
// under this build's semantics), 32 bytes, and the same on every call
test("semanticsId is the semantics identifier the snapshot header carries", () => {
  const id = Array.from(semanticsId());
  assert.equal(id.length, 32);
  assert.deepEqual(Array.from(semanticsId()), id);
  const snap = Array.from(world().snapshotWorld());
  const at = snap.findIndex((_, i) => id.every((b, j) => snap[i + j] === b));
  assert.ok(at >= 0, "the snapshot holds the semantics identifier");
});

test("a blow, a hold and a log through the bindings", () => {
  const w = WasmPhysicsWorld.withConfig(0, 0, 0, 2, 4);
  const a = w.addDynamicBody(1, 0, 0, 1);
  const b = w.addDynamicBody(3, 0, 0, 1);
  assert.equal(w.applyRadialImpulse(0, 0, 0, 2, 4), 1);
  assert.equal(w.applyRadialImpulse(0, 0, 0, -1, 4), undefined);
  assert.equal(w.applyRadialImpulse(NaN, 0, 0, 2, 4), undefined);
  assert.equal(w.holdBody(b, 3, 2, 0, 6), true);
  assert.equal(w.holdBody(b, 3, 2, 0, 6), false);
  assert.equal(w.holdBody(9999, 0, 0, 0, 6), false);
  assert.equal(w.holdBody(a, 0, 0, 0, 0), false);
  assert.equal(w.moveHold(a, 0, 0, 0), false);
  assert.equal(w.moveHold(b, 3, 4, 0), true);
  for (let i = 0; i < 240; i++) w.step(1 / 60);
  const all = w.getPositions();
  assert.ok(Math.abs(all[b * 3 + 1] - 4) < 0.01, `${all}`);
  assert.equal(w.releaseHold(b), true);
  assert.equal(w.releaseHold(b), false);
  assert.equal(w.formBodies(new Uint32Array([a, b]), new Float64Array([0, 1, 0, 0, 2, 0]), 6), true);
  assert.equal(w.formBodies(new Uint32Array([a]), new Float64Array([0, 1]), 6), false);
  assert.equal(w.releaseHolds(), 2);

  const log = new WasmInputLog();
  assert.equal(log.record(3, new Uint8Array([1, 2])), true);
  assert.equal(log.record(2, new Uint8Array([])), false);
  assert.equal(log.record(1.5, new Uint8Array([])), false);
  const digest = w.stateDigest();
  const code = log.toCode(digest);
  assert.equal(log.toCode(new Uint8Array(3)), undefined);
  const back = WasmInputLog.fromCode(code);
  assert.equal(back.length, 1);
  assert.equal(back.stepAt(0), 3);
  assert.deepEqual(Array.from(back.inputAt(0)), [1, 2]);
  assert.deepEqual(Array.from(WasmInputLog.codeHead(code)), Array.from(digest.slice(0, 4)));
  assert.equal(WasmInputLog.fromCode("not a code"), undefined);
});

test("magnetForceAt is the closed-form pull of a dipole on its axis, and nothing for an unnamed material", () => {
  const w = world();
  const mat = w.registerMaterial(0.4, 0.3);
  const [m, chi, ms, density, mass, r] = [400, 3, 1.7e6, 7850, 2, 0.8];
  assert.equal(w.addMagnet(0, 0, 0, 0, m, 0, 0.1, mat, chi, ms, density), 0);
  // on the axis, below saturation: |B| = mu0·m / (2π r³), F = (chi·V/mu0)·∇(|B|²/2)
  // = 3·chi·V·mu0·m² / (4π² r⁷) toward the magnet, V = mass / density
  const mu0 = 4e-7 * Math.PI;
  const expected = (3 * chi * (mass / density) * mu0 * m * m) / (4 * Math.PI * Math.PI * r ** 7);
  const f = Array.from(w.magnetForceAt(mat, 0, r, 0, 0.1, mass));
  assert.equal(f.length, 3);
  assert.ok(Math.abs(f[1] + expected) <= 1e-9 * expected, `fy ${f[1]}, expected ${-expected}`);
  assert.ok(Math.abs(f[0]) <= 1e-12 * expected && Math.abs(f[2]) <= 1e-12 * expected, `off-axis ${f}`);
  assert.equal(w.magnetForceAt(mat + 1, 0, r, 0, 0.1, mass), undefined, "no magnet names it");
  assert.equal(w.magnetForceAt(mat, 0, r, 0, 0.1, 0), undefined, "zero mass");
  assert.equal(w.magnetForceAt(mat, 0, r, 0, -1, mass), undefined, "negative radius");
});

test("a step that faults throws StepError and the next step is refused", () => {
  // drag 1/2 * rho * C_d * A * v^2 = 1/2 * 1e6 * 1 * 1e6 * 1e12 = 5e23 N, past the
  // fixed-point range (2^63 ~ 9.2e18): the zone faults during the step, which still ran
  const w = world();
  w.addDynamicBody(0, 0, 0, 1);
  assert.equal(w.addWindZone(-10, -10, -10, 10, 10, 10, 1, 0, 0, 1e6, 0, 0, 1e6, 1, 1e6), 0);
  const before = Array.from(w.stateDigest());
  assert.throws(() => w.step(DT), (e) => e.name === "StepError" && e.message.includes("(world written: true)"));
  const after = Array.from(w.stateDigest());
  assert.notDeepEqual(after, before);
  for (let i = 0; i < 2; i++) {
    assert.throws(() => w.stepN(DT, 3), (e) => e.name === "StepError" && e.message.includes("(world written: false)"));
  }
  assert.deepEqual(Array.from(w.stateDigest()), after);
});

// Water: a block on a lattice inside an open-topped tank
const waterWorld = (gy) => WasmPhysicsWorld.withConfig(0, gy, 0, 8, 4);
const centroidY = (p) => {
  let s = 0;
  for (let i = 1; i < p.length; i += 3) s += p[i];
  return s / (p.length / 3);
};

// oracle: the forces inside the water sum to zero, so before it reaches the tank floor
// its centroid falls freely, d = g t^2 / 2, within the time stepping's g * dt * t / 2
// (semi-implicit Euler at the coarsest step); g = 20 so the fluid's own default gravity
// would miss the band
test("a block of water falls freely under the world's gravity until it reaches the tank floor", () => {
  const w = waterWorld(-20);
  const water = w.addWaterBlock([0, 1, 0], [0.4, 1.4, 0.4], 0.1, [-0.2, 0, -0.2], [0.6, 2, 0.6]);
  assert.equal(water, 0);
  assert.equal(w.fluidParticleCount(water), 64);
  const y0 = centroidY(w.fluidPositions(water));
  assert.ok(Math.abs(y0 - 1.2) < 1e-12, `the lattice is centred in the block: ${y0}`);
  const frames = 10;
  for (let i = 0; i < frames; i++) w.step(DT);
  const t = frames * DT;
  const drop = y0 - centroidY(w.fluidPositions(water));
  const exact = 0.5 * 20 * t * t;
  assert.ok(Math.abs(drop - exact) <= 0.5 * 20 * DT * t, `drop ${drop} vs ${exact}`);
});

// oracle: the tank holds the water: after it lands no particle passes the tank's walls,
// the first shell of boundary particles half a spacing outside each face
// (Fluid::box_boundary), and none rises above the tank's top
test("the tank holds a block of water that lands in it", () => {
  const w = waterWorld(-10);
  const water = w.addWaterBlock([0, 0.3, 0], [0.4, 0.7, 0.4], 0.1, [-0.2, 0, -0.2], [0.6, 1.2, 0.6]);
  for (let i = 0; i < 90; i++) w.step(DT);
  const p = w.fluidPositions(water);
  assert.equal(p.length, 64 * 3);
  for (let i = 0; i < p.length; i += 3) {
    assert.ok(p[i] > -0.25 && p[i] < 0.65 && p[i + 2] > -0.25 && p[i + 2] < 0.65, `particle ${i / 3} left the tank`);
    assert.ok(p[i + 1] > -0.05 && p[i + 1] < 1.2, `particle ${i / 3} at y = ${p[i + 1]}`);
  }
});

test("a block of water's arguments are checked and nothing is added on a refusal", () => {
  const w = waterWorld(-10);
  const lo = [0, 0, 0];
  const hi = [0.4, 0.4, 0.4];
  const tlo = [-0.2, 0, -0.2];
  const thi = [0.6, 1, 0.6];
  for (const s of [0, -0.1, NaN, Infinity]) {
    assert.equal(w.addWaterBlock(lo, hi, s, tlo, thi), undefined, `spacing ${s}`);
  }
  assert.equal(w.addWaterBlock(hi, lo, 0.1, tlo, thi), undefined, "inside out");
  assert.equal(w.addWaterBlock([-0.3, 0, 0], hi, 0.1, tlo, thi), undefined, "past the tank's side");
  assert.equal(w.addWaterBlock(lo, [0.4, 1.1, 0.4], 0.1, tlo, thi), undefined, "above the tank");
  assert.equal(w.addWaterBlock([0, 0, 0], [2.6, 2.6, 2.6], 0.1, [0, 0, 0], [3, 3, 3]), undefined, "26^3 particles, past the cap");
  for (const v of [1e19, -1e19, Number.MAX_VALUE, NaN]) {
    assert.equal(w.addWaterBlock([v, 0, 0], hi, 0.1, tlo, thi), undefined, `min ${v}`);
    assert.equal(w.addWaterBlock(lo, hi, 0.1, tlo, [v, 1, 0.6]), undefined, `tank max ${v}`);
  }
  assert.equal(w.fluidPositions(0), undefined, "nothing was added");
  assert.equal(w.addWaterBlock(lo, hi, 0.1, tlo, thi), 0);
  const blob = w.snapshotWorld();
  assert.throws(() => waterWorld(-10).restoreWorld(blob), "a world without the water refuses its snapshot");
});

function wetBall() {
  const w = waterWorld(-10);
  const ball = w.addDynamicBody(0.2, 0.25, 0.2, 1);
  const water = w.addWaterBlock([0, 0, 0], [0.4, 0.4, 0.4], 0.1, [-0.2, 0, -0.2], [0.6, 1, 0.6]);
  return { w, ball, water };
}

test("coupling a body to the water is part of the state and decoupling gives it back", () => {
  const { w, ball, water } = wetBall();
  const before = Array.from(w.stateDigest());
  assert.equal(w.coupleWaterBody(water, ball, 0, 0.08, 0, 0), true);
  assert.notDeepEqual(Array.from(w.stateDigest()), before);
  assert.equal(w.coupleWaterBody(water, ball, 0, 0.08, 0, 0), false, "already coupled");
  assert.equal(w.decoupleWaterBody(water, ball), true);
  assert.deepEqual(Array.from(w.stateDigest()), before);
  assert.equal(w.decoupleWaterBody(water, ball), false, "not coupled");
});

test("a coupling's arguments are checked and nothing changes on a refusal", () => {
  const { w, ball, water } = wetBall();
  const before = Array.from(w.stateDigest());
  assert.equal(w.coupleWaterBody(water, 7, 0, 0.08, 0, 0), false, "no such body");
  assert.equal(w.coupleWaterBody(water + 1, ball, 0, 0.08, 0, 0), false, "no such participant");
  assert.equal(w.coupleWaterBody(water, ball, 3, 0.08, 0, 0), false, "no such shape");
  assert.equal(w.coupleWaterBody(water, ball, 0, 0, 0, 0), false, "zero radius");
  assert.equal(w.coupleWaterBody(water, ball, 1, 0.1, -0.1, 0.1), false, "negative half extent");
  assert.equal(w.coupleWaterBody(water, ball, 2, 0.05, NaN, 0), false, "capsule length NaN");
  assert.equal(w.coupleWaterBody(water, ball, 0, 1e39, 0, 0), false, "radius past f32");
  assert.equal(w.decoupleWaterBody(water, 7), false, "no such body to decouple");
  assert.deepEqual(Array.from(w.stateDigest()), before);
  const rope = w.addRope([0, 2, 0], [1, 2, 0], 2, 1, 1, undefined, [0, 0, 0], undefined, [0, 0, 0]);
  assert.equal(w.coupleWaterBody(rope, ball, 0, 0.08, 0, 0), false, "not water");
  assert.equal(w.fluidPositions(rope), undefined, "a rope is not water");
  // every shape couples
  assert.equal(w.coupleWaterBody(water, ball, 1, 0.05, 0.05, 0.05), true, "box");
  assert.equal(w.decoupleWaterBody(water, ball), true);
  assert.equal(w.coupleWaterBody(water, ball, 2, 0.05, 0, 0), true, "capsule of no length");
});

test("water with a coupled body rewinds to the same bits through snapshotWorld", () => {
  const { w, ball, water } = wetBall();
  assert.equal(w.coupleWaterBody(water, ball, 0, 0.08, 0, 0), true);
  for (let i = 0; i < 10; i++) w.step(DT);
  const blob = w.snapshotWorld();
  for (let i = 0; i < 10; i++) w.step(DT);
  const end = Array.from(w.snapshotWorld());
  w.restoreWorld(blob);
  for (let i = 0; i < 10; i++) w.step(DT);
  assert.deepEqual(Array.from(w.snapshotWorld()), end);
  // a world with the water but not the coupling refuses it
  const plain = wetBall();
  assert.throws(() => plain.w.restoreWorld(blob));
});
