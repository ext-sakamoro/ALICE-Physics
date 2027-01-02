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
import { readFileSync } from "node:fs";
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
  assert.equal(hex(w.stateDigest()), "ba3aff58c0063cde073bfb05eee5d8c903afeb25d19aeebb1c1083134c52b227");
  // re-pinned under PHYSICS_SEMANTICS_ID 12b69825… (the new pin sdf collider contacts): the identifier in the header moved (cfd5c515… → fd30df55…)
  // re-pinned under PHYSICS_SEMANTICS_ID 0cbaea9d… (942b47c5, the try_step entries removed) and world snapshot version 12 (ff017ecf, a cloth's constraint rest values): the identifier and the version in the header moved (fd30df55… → 56842f24…); the same tree with the identifier set back to 12b69825…, WORLD_SNAPSHOT_VERSION to 11 and no appended rest lists gives the previous pin bit for bit
  // re-pinned under PHYSICS_SEMANTICS_ID da946cdb… (the mpm2d walls pin added and the fluid pbf pin re-recorded): the identifier in the header moved, nothing else
  // re-pinned under PHYSICS_SEMANTICS_ID 9008e203… (the Law output pin binding_api added; no stepped bit moved): the identifier in the header moved, nothing else
  assert.equal(hex(w.lawId()), "ea60ce7bd1f3d5a36d828b9c4452805793d96ff0b32a0e14a2e14a18cd1d8de8");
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

// ---- mutual attraction (addNBody) ----

// a world of its own for orbits: no gravity, no damping
const space = () => {
  const w = new WasmPhysicsWorld();
  w.setGravity(0, 0, 0);
  return w;
};
const body = (w, p, v, mass) => {
  const id = w.addDynamicBody(...p, mass);
  w.setVelocity(id, ...v);
  return id;
};
const minus = (a, b) => a.map((x, i) => x - b[i]);

// oracle: Newton's law with Plummer softening, written out here: one step of one substep gives
// dv = G m d / (|d|^2 + e^2)^1.5 dt from the constants and the places of the call, then the
// places move by the new velocity times dt. The bodies fly to begin with, so a pull read after
// the drift, or a drift with the old velocity, is seen
test("one substep of the attraction is Newton's law with its softening", () => {
  const [g, soft, dt] = [3, 0.5, 1 / 64];
  const w = space();
  w.setSubsteps(1);
  const p = [[0.25, -1, 2], [1.5, 0.75, 0.5]];
  const m = [2, 5];
  const v = [[0.5, -2, 1], [-1, 3, 0.25]];
  const ids = p.map((q, i) => body(w, q, v[i], m[i]));
  const index = w.addNBody(ids, [0, 0], g, soft);
  assert.equal(index, 0);
  assert.equal(w.nbodyPotential(index), 0, "before the first step");
  w.step(dt);
  const d = minus(p[1], p[0]);
  const rho = Math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2 + soft ** 2);
  for (const [i, other, sign] of [[0, 1, 1], [1, 0, -1]]) {
    vel(w, ids[i]).forEach((got, axis) => {
      const want = v[i][axis] + (sign * g * m[other] * d[axis] * dt) / rho ** 3;
      const place = pos(w, ids[i])[axis];
      assert.ok(Math.abs(place - (p[i][axis] + want * dt)) < 1e-15, `body ${i}, axis ${axis}: at ${place}`);
      assert.ok(Math.abs(got - want) < 2e-15, `body ${i}, axis ${axis}: ${got} for ${want}`);
    });
  }
  const u = (-g * m[0] * m[1]) / rho;
  assert.ok(Math.abs(w.nbodyPotential(index) - u) < 1e-14, `${w.nbodyPotential(index)} for ${u}`);
});

// The time until the orbiter, seen from the centre, crosses its starting ray (+x) upwards after a
// turn. Inside the frame of the crossing its height is the cubic through both ends and slopes.
const period = (w, centre, orbiter, dt, most) => {
  const seen = () => [minus(pos(w, orbiter), pos(w, centre))[1], minus(vel(w, orbiter), vel(w, centre))[1]];
  let [y0, v0] = seen();
  for (let frame = 0; frame < most; frame++) {
    w.step(dt);
    const [y1, v1] = seen();
    if (y0 < 0 && y1 >= 0) {
      const y = (s) =>
        (2 * s ** 3 - 3 * s * s + 1) * y0 + (s ** 3 - 2 * s * s + s) * v0 * dt +
        (3 * s * s - 2 * s ** 3) * y1 + (s ** 3 - s * s) * v1 * dt;
      let [lo, hi] = [0, 1];
      for (let i = 0; i < 60; i++) {
        const mid = (lo + hi) / 2;
        if (y(mid) < 0) lo = mid;
        else hi = mid;
      }
      return (frame + lo) * dt;
    }
    [y0, v0] = [y1, v1];
  }
  assert.fail(`no full turn in ${most} frames`);
};

// an orbit of eccentricity 1/2 and semi-major axis `a` from its far point
const G = 200;
const orbit = (a, sun, planet, fixed, substeps) => {
  const w = space();
  w.setSubsteps(substeps);
  const gm = G * (fixed ? sun : sun + planet);
  const r = 1.5 * a;
  const v = Math.sqrt(gm * (2 / r - 1 / a));
  const share = fixed ? 0 : planet / (sun + planet);
  const s = fixed ? w.addStaticBody(0, 0, 0) : body(w, [-share * r, 0, 0], [0, -share * v, 0], sun);
  const p = body(w, [(1 - share) * r, 0, 0], [0, (1 - share) * v, 0], planet);
  assert.equal(w.addNBody([s, p], [fixed ? sun : 0, 0], G, 1 / 1024), 0);
  const kepler = 2 * Math.PI * Math.sqrt(a ** 3 / gm);
  return { w, s, p, kepler, period: period(w, s, p, DT, Math.ceil((1.2 * kepler) / DT)) };
};

// oracle: Kepler's third law, T = 2 pi sqrt(a^3 / G(M + m)), and T = 2 pi sqrt(a^3 / G M) around a
// fixed sun, with the two known departures from it, A (w h)^2 + B (soft / a)^2, w = 2 pi / T.
// Symplectic Euler places the bodies where the leapfrog of the same substep h does when it starts
// with half a kick more. The start lies at an end of the orbit, because the leapfrog is symmetric
// in time and the speed there is across the radius. The leapfrog keeps the energy
// K = v^2/2 - 1/r + h^2 H,
// H = (v.V''.v) / 12 - |V'|^2 / 24 (units of G M = a = 1). Averaged over an ellipse,
// H = (3 / (N^3 l^5) - 1 / (N^5 l^3)) / 48, and the softening adds soft^2 / (2 N^3 l^3), with
// N^2 = a and l the angular momentum. dK/dN is the rate from far point to far point, dK/dl the
// turning of the far point, and the start fixes N. What is left out is of the order of (w h)^2
// at the near point, 2.2e-4 of the error itself at 4 substeps, and of the reading of the
// crossing inside a frame, 2.5e-4 of it at 8: together under 1e-3.
const departure = (e) => {
  const l = Math.sqrt(1 - e * e);
  const r = 1 + e;
  const v2 = (1 - e) / (1 + e);
  const swing = l / r ** 2; // the angular speed at the far point
  const scheme =
    3 * (1 / (12 * r ** 4) + v2 / (12 * r ** 3) - (3 / l ** 5 - 1 / l ** 3) / 48) -
    (5 / l ** 3 - 9 / l ** 5) / 48 - (3 / l ** 4 - 15 / l ** 6) / 48 / swing;
  const softening = 3 * (1 / (2 * r ** 3) - 1 / (2 * l ** 3)) + 1.5 / l ** 3 + 1.5 / l ** 4 / swing;
  return [scheme, softening];
};

test("orbits keep Kepler's third law, around a free and around a fixed sun", () => {
  const turns = [];
  const [scheme, softening] = departure(0.5);
  for (const [a, sun, planet, fixed] of [[8, 3, 1, false], [16, 3, 1, false], [8, 4, 1, true]]) {
    for (const substeps of [4, 8]) {
      const o = orbit(a, sun, planet, fixed, substeps);
      const error = o.period / o.kepler - 1;
      const want = scheme * ((2 * Math.PI) / o.kepler * (DT / substeps)) ** 2 + softening * (1 / 1024 / a) ** 2;
      console.log(`KEPLER a=${a} fixed=${fixed} substeps=${substeps} T=${o.period} error=${error} want=${want} off=${error / want - 1}`);
      assert.ok(Math.abs(error / want - 1) < 1e-3, `a = ${a}, ${substeps} substeps: ${error} for ${want}`);
      if (fixed) assert.deepEqual(pos(o.w, o.s), [0, 0, 0], "the fixed sun does not move");
      if (substeps === 8) turns.push(o.period);
    }
  }
  assert.ok(Math.abs(turns[1] / turns[0] - Math.sqrt(8)) < 1e-4, "T^2 goes with a^3");
  // the same total mass, but around a fixed sun only the sun's own counts
  assert.ok(Math.abs(turns[2] / turns[0] - 1) < 1e-5);
  const heavy = orbit(8, 4, 1, false, 8);
  assert.ok(Math.abs(turns[2] / heavy.period - Math.sqrt(5 / 4)) < 1e-5, "free and fixed differ");
});

// a sun, two planets, a fixed mass and a crate that is not in the list
const system = (o = {}) => {
  const { g = 2, soft = 0.25, held = 1.5, order = [0, 1, 2, 3], add = true } = o;
  const w = space();
  const ids = [
    body(w, [0, 0, 0], [0, 0, 0.125], 8),
    body(w, [3, 0, 0], [0, 2, 0], 0.5),
    body(w, [0, -6, 1], [1.5, 0, 0], 0.25),
    w.addStaticBody(-9, 4, 0),
    body(w, [1, 7, -2], [0.25, -0.5, 0], 2),
  ];
  const masses = [0, 0, 0, held];
  const index = add ? w.addNBody(order.map((k) => ids[k]), order.map((k) => masses[k]), g, soft) : undefined;
  return { w, ids, index };
};

test("the momentum of a free set is kept and a body outside the list is left alone", () => {
  const { w, ids } = system();
  const { w: plain } = system({ add: false });
  const crate = ids[4];
  for (let i = 0; i < 120; i++) {
    w.step(DT);
    plain.step(DT);
  }
  assert.deepEqual([pos(w, crate), vel(w, crate)], [pos(plain, crate), vel(plain, crate)]);
  assert.notDeepEqual(pos(w, ids[1]), pos(plain, ids[1]));

  const mass = [8, 0.5, 0.25];
  const total = (v, k) => mass.reduce((sum, m, i) => sum + m * vel(v, i)[k], 0);
  const { w: free, ids: b } = system({ add: false });
  assert.equal(free.addNBody(b.slice(0, 3), [0, 0, 0], 2, 0.25), 0);
  const before = [0, 1, 2].map((k) => total(free, k));
  const held = [0, 1, 2].map((k) => total(system().w, k));
  for (let i = 0; i < 120; i++) free.step(DT);
  before.forEach((p, k) => assert.ok(Math.abs(total(free, k) - p) < 1e-13, `axis ${k}`));
  // with the fixed mass in the list the set is pulled toward it
  assert.ok(Math.abs(total(w, 0) - held[0]) > 1e-2);
});

test("every argument of an attraction is in the digest, and a snapshot fits only the same one", () => {
  const digest = (o) => Buffer.from(system(o).w.stateDigest()).toString("hex");
  const all = [{}, { g: 2.5 }, { soft: 0.5 }, { held: 1.25 }, { order: [1, 0, 2, 3] }, { order: [0, 1, 2] }, { add: false }];
  const digests = all.map(digest);
  assert.equal(new Set(digests).size, all.length, "two scenes share a digest");
  assert.equal(digest({}), digests[0], "the same calls give the same digest");

  const { w, index } = system();
  for (let i = 0; i < 30; i++) w.step(DT);
  const blob = w.snapshotWorld();
  const u = w.nbodyPotential(index);
  for (let i = 0; i < 30; i++) w.step(DT);
  const end = Array.from(w.snapshotWorld());
  // into a fresh world, and back into the same one
  for (const target of [system().w, w]) {
    target.restoreWorld(blob);
    assert.equal(target.nbodyPotential(index), u);
    for (let i = 0; i < 30; i++) target.step(DT);
    assert.deepEqual(Array.from(target.snapshotWorld()), end);
  }
  for (const o of all.slice(1)) {
    const other = system(o).w;
    const before = Array.from(other.stateDigest());
    assert.throws(() => other.restoreWorld(blob), `${JSON.stringify(o)}`);
    assert.deepEqual(Array.from(other.stateDigest()), before);
  }
});

test("close, coincident and distant bodies do not stop the world", () => {
  // the smallest and a larger softening, 10 minutes for a fall from rest
  for (const soft of [1 / 1024, 0.05]) {
    for (const gap of [0, 1e-10, 1e-8, 1e-6, 1.3]) {
      const w = space();
      const a = body(w, [0, 0, 0], [0, 0, 0], 1);
      const b = body(w, [gap, 0, 0], [0, 0, 0], 1);
      const n = w.addNBody([a, b], [0, 0], 1, soft);
      w.stepN(DT, gap === 1.3 ? 36000 : 600);
      assert.ok(w.nbodyPotential(n) < 0);
    }
  }
  // both sides of 3.04e9, where the square of a distance stops to fit: G M/r^2 for M = 2^40
  for (const r of [3.0e9, 3.1e9]) {
    const w = space();
    w.setSubsteps(1);
    const sun = w.addStaticBody(0, 0, 0);
    const p = body(w, [0, r, 0], [0, 0, 0], 1);
    assert.equal(w.addNBody([sun, p], [2 ** 40, 0], 2 ** 20, 2 ** 20), 0);
    w.step(1);
    const want = -(2 ** 60) / r ** 2;
    assert.ok(Math.abs(vel(w, p)[1] / want - 1) < 1e-6, `${r}: ${vel(w, p)[1]} for ${want}`);
  }
});

// oracle: the energy of two bodies that fall through each other, from the places and speeds of the
// page: kinetic + the softened potential. The places belong to the end of a substep and the speeds
// to its middle in effect, so the sum swings by a share of the pull over half a substep.
test("a close pass inside the stated softening keeps its energy", () => {
  const soft = 0.05;
  const w = space();
  const [a, b] = [body(w, [-0.65, 0, 0], [0, 0, 0], 1), body(w, [0.65, 0, 0], [0, 0, 0], 1)];
  assert.equal(w.addNBody([a, b], [0, 0], 1, soft), 0);
  const energy = () => {
    const d = Math.hypot(...minus(pos(w, a), pos(w, b)), soft);
    const v2 = [a, b].reduce((s, i) => s + vel(w, i).reduce((t, x) => t + x * x, 0), 0);
    return v2 / 2 - 1 / d;
  };
  const start = energy();
  let passes = 0;
  let side = -1;
  let widest = 0;
  let worst = 0;
  for (let i = 0; i < 1800; i++) {
    w.step(DT);
    const x = pos(w, a)[0] - pos(w, b)[0];
    if (Math.sign(x) !== side) passes += 1;
    side = Math.sign(x);
    widest = Math.max(widest, Math.abs(x));
    // away from the pass the swing is v a h / 2, at most 1.3% here
    if (Math.abs(x) > 0.5) worst = Math.max(worst, Math.abs(energy() / start - 1));
  }
  console.log(`PASS passes=${passes} widest=${widest} worst=${worst}`);
  assert.ok(passes > 5, `${passes} passes`);
  assert.ok(widest < 1.3 * 1.1, `thrown out to ${widest}`);
  assert.ok(worst > 0 && worst < 0.05, `energy off by ${worst} of itself`);
});

test("an attraction's arguments are checked and its work is capped", () => {
  const { w, ids } = system({ add: false });
  const before = Array.from(w.stateDigest());
  const none = (what, ...args) => {
    assert.equal(w.addNBody(...args), undefined, what);
    assert.deepEqual(Array.from(w.stateDigest()), before, what);
  };
  none("lists of different lengths", [0, 1], [0], 1, 1);
  none("no such body", [0, 9], [0, 0], 1, 1);
  none("listed twice", [0, 0], [0, 0], 1, 1);
  none("no mass for the fixed one", [0, ids[3]], [0, 0], 1, 1);
  none("a mass for a dynamic one", [0, 1], [0, 1], 1, 1);
  none("softening 0", [0, 1], [0, 0], 1, 0);
  none("g 0", [0, 1], [0, 0], 0, 1);
  for (const bad of [NaN, Infinity, 1e30, -1]) {
    none(`g ${bad}`, [0, 1], [0, 0], bad, 1);
    none(`softening ${bad}`, [0, 1], [0, 0], 1, bad);
    none(`mass ${bad}`, [0, ids[3]], [0, bad], 1, 1);
  }
  const n = w.addNBody([0, 1], [0, 0], 1, 1);
  assert.equal(n, 0);
  assert.equal(w.addNBody([1, 0], [0, 0], 1, 1), undefined, "the pair attracts already");
  assert.equal(w.nbodyPotential(1), undefined);

  // 57 bodies at 8 substeps, not 58; and then not 9 substeps
  const crowd = (count) => {
    const c = space();
    const list = Array.from({ length: count }, (_, i) => c.addDynamicBody(4 * i, 0, 0, 1));
    return { c, index: c.addNBody(list, list.map(() => 0), 1, 1) };
  };
  assert.equal(crowd(58).index, undefined);
  const { c, index } = crowd(57);
  assert.equal(index, 0);
  const digest = Array.from(c.stateDigest());
  // 1596 pairs times 9 substeps times 5
  assert.throws(
    () => c.setSubsteps(9),
    (e) => e instanceof Error && e.name === "WorkRefusal" && e.message.includes("71820") && e.message.includes("65536"),
  );
  assert.deepEqual(Array.from(c.stateDigest()), digest);
  c.setSubsteps(7);
  // a world without an attraction takes any number
  space().setSubsteps(4000000000);
});

test("a listed body that gets too fast stops the step, and a snapshot brings the world back", () => {
  const { w, ids, index } = system();
  w.step(DT);
  const blob = w.snapshotWorld();
  w.setVelocity(ids[4], 2 ** 30, 0, 0);
  w.step(DT);
  w.restoreWorld(blob);
  w.setVelocity(ids[1], 0, 0, -(2 ** 29) - 1);
  assert.throws(() => w.step(DT), (e) => e instanceof Error && e.name === "StepError");
  assert.equal(w.nbodyPotential(index), undefined);
  assert.throws(() => w.setSubsteps(4), (e) => e.name === "WorkRefusal");
  assert.equal(w.addNBody([ids[1], ids[4]], [0, 0], 1, 1), undefined);
  w.restoreWorld(blob);
  w.step(DT);
  assert.ok(w.nbodyPotential(index) < 0);
});

// golden (changed on purpose only, with its twin mixed_attractions_end_on_the_pinned_digest in
// src/binding_api.rs): the mixed attractions after 120 steps end on these bytes in WebAssembly as
// natively. Bodies 1 and 2 collide on the way, which the test checks first.
test("the mixed attractions' digest is the golden the native platforms compute", () => {
  const w = space();
  const ids = [w.addStaticBody(0, 0, 0)];
  for (const [p, v, mass] of [
    [[8, 0, 0], [0, 3, 0], 1],
    [[8, 1.5, 0.25], [0, 1, 0], 0.5],
    [[0, -12, 1], [2.5, 0, 0.25], 2],
    [[40, 0, 0], [0, 0.5, 0], 3],
    [[42, 0, 0], [0, -0.5, 0], 3],
    [[4, 4, 4], [0.25, 0, 0], 1],
  ]) ids.push(body(w, p, v, mass));
  for (const i of [1, 2]) assert.ok(w.setCollisionRadius(ids[i], 0.5));
  assert.equal(w.addNBody(ids.slice(0, 4), [64, 0, 0, 0], 1, 0.25), 0);
  assert.equal(w.addNBody(ids.slice(4, 6), [0, 0], 2, 0.5), 1);
  let closest = Infinity;
  for (let i = 0; i < 120; i++) {
    w.step(DT);
    const d = minus(pos(w, ids[1]), pos(w, ids[2]));
    closest = Math.min(closest, Math.hypot(...d));
  }
  assert.ok(closest > 0.9 && closest < 1.05, `they touch at 1 apart: ${closest}`);
  assert.deepEqual(vel(w, ids[6]), [0.25, 0, 0], "outside both lists");
  const hex = Array.from(w.stateDigest(), (x) => x.toString(16).padStart(2, "0")).join("");
  assert.equal(hex, "be4dd677fa4766ac8259d9c753743fdfa2d0de33b55e195f80b20ccc8dcfc5bb");
});

// ---- water film: rain and poured water running down a bed (addWaterFilm)

const NU = 1e-6;
const Q = 2 ** -32; // one quantum of depth (m)
const MMH = 1 / 3.6e6; // 1 mm/h in m/s
const sum = (a) => a.reduce((s, v) => s + v, 0);
const filmWorld = (g = 20, substeps = 8) => WasmPhysicsWorld.withConfig(0, -g, 0, substeps, 4);
// a film from named values, so that a test says only what differs from a flat dry 4 x 3 bed
const FILM = { nx: 4, nz: 3, cell: 0.01, ox: 0, oz: 0, rain: 0, evap: 0, open: false };
function addFilm(w, o = {}) {
  const f = { ...FILM, ...o };
  const heights = f.heights ?? new Float64Array(f.nx * f.nz);
  return w.addWaterFilm(f.nx, f.nz, f.cell, f.ox, f.oz, heights, f.rain, f.evap, f.open, ...(f.spray === undefined ? [] : [f.spray]));
}
const centre = (f, i, k) => [f.ox + (i + 0.5) * f.cell, f.oz + (k + 0.5) * f.cell];

// oracle: on a level bed with walls the rain stays where it falls, so every cell holds R t, less
// what is not yet a whole quantum
test("rain on a level bed with walls stands R t deep in every cell at every step", () => {
  const w = filmWorld();
  const film = addFilm(w, { nx: 5, nz: 3, rain: 250 });
  assert.equal(film, 0);
  let compared = 0;
  for (let n = 1; n <= 120; n++) {
    w.step(DT);
    for (const h of w.waterFilmDepths(film)) {
      assert.ok(Math.abs(h - 250 * MMH * n * DT) <= 2 * Q, `step ${n}: ${h}`);
      compared++;
    }
  }
  assert.equal(compared, 120 * 15);
});

// oracle: volume counted here: the depths against rain - evaporation, each rate its own closed form.
// Evaporation starts once a cell is deeper than the film's wet threshold (1 um): it misses the time
// the rain takes to lay that down, and at most the world substep after it
test("rain less evaporation is what stands, and the ledger names each part", () => {
  const w = filmWorld();
  const [r, e, steps] = [400, 150, 240];
  const film = addFilm(w, { nx: 5, nz: 3, rain: r, evap: e });
  for (let n = 0; n < steps; n++) w.step(DT);
  const t = steps * DT;
  const slack = 2 * Q + e * MMH * (1e-6 / (r * MMH) + DT / 8);
  const depths = w.waterFilmDepths(film);
  assert.equal(depths.length, 15);
  for (const h of depths) assert.ok(Math.abs(h - (r - e) * MMH * t) <= slack, `${h}`);
  const [rain, poured, evaporated, outflow] = w.waterFilmLedger(film);
  assert.ok(Math.abs(rain - 15 * r * MMH * t) <= 15 * 2 * Q, `rain ${rain}`);
  assert.ok(Math.abs(evaporated - 15 * e * MMH * t) <= 15 * slack, `evaporated ${evaporated}`);
  assert.equal(poured, 0);
  assert.equal(outflow, 0);
  assert.equal(rain + poured - evaporated - outflow, sum(depths));
});

// oracle: Nusselt's film. Rain R on a plane of slope S running into a deep trench carries q = R x
// past x in the steady state, h0 = (3 nu q / (g S))^(1/3). The surface is flatter than the bed by
// dh/dx = h0 / (3 x), so h lies between h0 and h0 (1 - 2 h0 / (3 x S))^(-1/3), twice that term.
// Steady after the time of concentration h(L) / R; the run is longer than twice it
test("rain on a slope runs off at Nusselt's depth, for two gravities and two rains", () => {
  const [n, l, S] = [32, 0.02, 1 / 20];
  const heights = Array.from({ length: n + 1 }, (_, i) => (i < n ? (n - i) * l * S : -0.1));
  let compared = 0;
  for (const g of [20, 9.80665]) {
    for (const rain of [200, 100]) {
      const w = filmWorld(g);
      const film = addFilm(w, { nx: n + 1, nz: 1, cell: l, heights, rain });
      const R = rain * MMH;
      const h0 = (x) => Math.cbrt((3 * NU * R * x) / (g * S));
      const settle = (2.2 * h0(n * l)) / R;
      for (let i = 0; i * DT < settle; i++) w.step(DT);
      const d = w.waterFilmDepths(film);
      for (let i = 4; i <= 28; i++) {
        const x = (i + 1) * l;
        const lo = h0(x);
        const hi = lo * (1 - (2 * lo) / (3 * x * S)) ** (-1 / 3);
        assert.ok(d[i] >= lo * 0.999 && d[i] <= hi * 1.001, `g ${g} rain ${rain} cell ${i}: ${d[i]} not in ${lo} .. ${hi}`);
        compared++;
      }
    }
  }
  assert.equal(compared, 4 * 25);
});

// oracle: one open cell drains over its four edges at the critical flux sqrt(g) h^(3/2) each:
// h(t) = (h0^(-1/2) + 2 sqrt(g) t / l)^(-2), from 0.9 mm to 0.7 mm. The explicit step is first
// order: relative error at most 4 sqrt(g h0) dt / l, for either step size
test("an open cell drains at the critical rate in either step size", () => {
  const [l, h0, g] = [0.01, 0.9e-3, 20];
  const h = (t) => (h0 ** -0.5 + (2 * Math.sqrt(g) * t) / l) ** -2;
  for (const dt of [1 / 3840, 1 / 7680]) {
    const w = filmWorld(g, 1);
    const film = addFilm(w, { nx: 1, nz: 1, cell: l, open: true });
    const given = w.pourWater(film, l / 2, l / 2, h0 * l * l);
    assert.ok(Math.abs(given - h0 * l * l) <= Q * l * l);
    let n = 0;
    while (h(n * dt) > 0.7e-3) {
      w.step(dt);
      n++;
      const [d] = w.waterFilmDepths(film);
      const bound = (4 * Math.sqrt(g * h0) * dt) / l;
      assert.ok(Math.abs(d / h(n * dt) - 1) <= bound, `dt ${dt} step ${n}: ${d} against ${h(n * dt)}`);
    }
    assert.ok(n >= 15, `${n} steps`);
    const [, poured, , outflow] = w.waterFilmLedger(film);
    assert.ok(outflow > 0 && poured - outflow === sum(w.waterFilmDepths(film)));
  }
});

// oracle: a groove across a bed that slopes down to it from both sides takes all the rain, so it is
// full at t = V / (R N l^2), V its volume below the rim and N all cells. What it holds before that is
// the rain on all cells less what is still on its way down the slopes: a slope wetted from dry holds
// no more than its steady film, in the j-th cell from the ridge at most Nusselt's depth for the flux
// R j l with the profile's factor of the test above
test("a groove fills with all the rain of the bed and is where the heights put it", () => {
  const f = { ...FILM, nx: 12, nz: 5, ox: 0.3, oz: -0.7, rain: 900 };
  const [g, S, depth, col] = [20, 0.2, 0.02, 8]; // off the middle, nx != nz: an exchanged index misses it
  const heights = [];
  for (let k = 0; k < f.nz; k++) for (let i = 0; i < f.nx; i++) heights.push(i === col ? -depth : Math.abs(i - col) * f.cell * S);
  const w = filmWorld(g);
  const film = addFilm(w, { ...f, heights });
  const R = f.rain * MMH;
  const N = f.nx * f.nz;
  const steady = (j) => {
    const x = j * f.cell;
    const h0 = Math.cbrt((3 * NU * R * x) / (g * S));
    return h0 * (1 - (2 * h0) / (3 * x * S)) ** (-1 / 3);
  };
  let onSlopes = 0; // summed over the cells, as the depths below are
  for (let j = 1; j <= col; j++) onSlopes += f.nz * steady(j);
  for (let j = 1; j < f.nx - col; j++) onSlopes += f.nz * steady(j);
  const full = (depth * f.nz) / (R * N);
  assert.ok(onSlopes < 0.12 * depth * f.nz, `the bound is worth something: ${onSlopes}`);
  let compared = 0;
  let d;
  for (let i = 1; i * DT < full; i++) {
    w.step(DT);
    if (i % 30) continue;
    d = w.waterFilmDepths(film);
    let inGroove = 0;
    for (let k = 0; k < f.nz; k++) inGroove += d[col + k * f.nx];
    const all = R * i * DT * N;
    assert.ok(inGroove <= all + N * Q && inGroove >= all - onSlopes, `t ${i * DT}: ${inGroove} of ${all}`);
    assert.ok(Math.abs(sum(d) - all) <= N * 2 * Q);
    compared++;
  }
  assert.ok(compared >= 10, `${compared}`);
  const levels = Array.from({ length: f.nz }, (_, k) => d[col + k * f.nx]);
  assert.ok(Math.max(...levels) - Math.min(...levels) <= 0.01 * Math.max(...levels), `${levels}`);
});

// oracle: cell (i, k) is [i + k nx] and holds the points from (ox + i l, oz + k l) on; one pour
// wets that cell alone, by the volume over l^2, floored to a whole quantum
test("a pour goes into the cell under its point and into the film it names", () => {
  const w = filmWorld();
  const f = { ...FILM, nx: 6, nz: 3, cell: 0.02, ox: 1.5, oz: -0.25 };
  const first = addFilm(w, f);
  const second = addFilm(w, f);
  assert.deepEqual([first, second], [0, 1]);
  const volume = 1.23e-7;
  const got = w.pourWater(second, ...centre(f, 4, 1), volume);
  const area = f.cell * f.cell;
  assert.ok(got <= volume && got > volume - 1.001 * Q * area, `${got}`);
  const d = Array.from(w.waterFilmDepths(second));
  assert.equal(d.length, 18);
  assert.deepEqual(d.map((h) => h > 0), d.map((_, c) => c === 4 + 1 * 6));
  assert.ok(Math.abs(d[10] * area - got) <= 1e-12 * got);
  assert.ok(w.waterFilmDepths(first).every((h) => h === 0), "the other film stays dry");
  assert.deepEqual(Array.from(w.waterFilmLedger(second)), [0, d[10], 0, 0]);
});

// every value over its limit and just inside it; nothing is added and the state keeps its digest
test("a water film's arguments are checked and nothing is added on a refusal", () => {
  const w = filmWorld(9.80665);
  const dry = Array.from(w.stateDigest());
  const refused = (o, why) => {
    assert.equal(addFilm(w, o), undefined, why);
    assert.deepEqual(Array.from(w.stateDigest()), dry, why);
  };
  const bad = [NaN, Infinity, -Infinity, 1e19, -1e19, Number.MAX_VALUE];
  for (const v of bad) {
    for (const name of ["cell", "ox", "oz", "rain", "evap"]) refused({ [name]: v }, `${name} ${v}`);
    refused({ heights: [0, 0, 0, 0, 0, v, 0, 0, 0, 0, 0, 0] }, `height ${v}`);
  }
  refused({ nx: 0, heights: [] }, "nx 0");
  refused({ nz: 0, heights: [] }, "nz 0");
  for (const length of [11, 13, 0]) refused({ heights: new Float64Array(length) }, `${length} heights for 12 cells`);
  refused({ nx: 65536, nz: 65536, heights: [] }, "a cell count that is 0 in 32 bits");
  refused({ nx: 128, nz: 65 }, "one row over 65536 cell substeps");
  refused({ nx: 128, nz: 64, cell: 0.001 }, "small cells take more substeps");
  for (const cell of [0, -0.01, 0.00099, 1.001]) refused({ cell }, `cell ${cell}`);
  for (const name of ["rain", "evap"]) {
    for (const v of [-1, 921601, 1e-25]) refused({ [name]: v }, `${name} ${v}`);
  }
  const top = 2 ** 20;
  for (const v of [top + 1, -top - 1, 2 ** 32]) {
    refused({ ox: v }, `originX ${v}`);
    refused({ oz: v }, `originZ ${v}`);
    refused({ heights: [v, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, `height ${v}`);
  }
  for (const g of [[0, 0, 0], [0, 10, 0], [1, -10, 0], [0, -10, 1]]) {
    const tilted = WasmPhysicsWorld.withConfig(...g, 8, 4);
    assert.equal(addFilm(tilted), undefined, `gravity ${g}`);
  }
  // the law's own limits: 65536 substeps of 375 l^2 / g in 1/60 s, and a divisor of 2^98 at 2^-16 s
  for (const [cell, g, taken] of [[0.001, 1474, true], [0.001, 1475, false], [1, 0.0493, true], [1, 0.0491, false]]) {
    const other = filmWorld(g, 1);
    assert.equal(addFilm(other, { nx: 1, nz: 1, cell }), taken ? 0 : undefined, `gravity ${g} at ${cell} m`);
    if (taken) other.step(DT);
  }
  // the last value inside each limit is taken, each in a world of its own: films share the cap
  for (const o of [{ cell: 0.001 }, { cell: 1 }, { rain: 921600 }, { evap: 921600 }, { ox: top, oz: -top }, { heights: new Float64Array(12).fill(top) }, { nx: 128, nz: 64 }]) {
    const fresh = filmWorld(9.80665);
    assert.equal(addFilm(fresh, o), 0, JSON.stringify(Object.keys(o)));
    if (o.nx) assert.equal(addFilm(fresh, { nx: 1, nz: 1 }), undefined, "one cell more in a second film");
  }
});

test("setSubsteps keeps to the films' cap and a world without a film takes any number", () => {
  const w = filmWorld(9.80665);
  w.setSubsteps(4096);
  w.setSubsteps(8);
  assert.equal(addFilm(w, { nx: 32, nz: 32 }), 0);
  w.setSubsteps(64); // 32 * 32 * 64 = 65536
  const before = Array.from(w.stateDigest());
  for (const over of [65, 2 ** 32 - 1]) {
    assert.throws(() => w.setSubsteps(over), (e) => e instanceof Error && e.name === "WorkRefusal", `${over}`);
    assert.deepEqual(Array.from(w.stateDigest()), before);
  }
  // the number set is the one that steps: the twin that was never refused ends on the same bits
  const twin = filmWorld(9.80665);
  assert.equal(addFilm(twin, { nx: 32, nz: 32 }), 0);
  twin.setSubsteps(64);
  for (const x of [w, twin]) {
    assert.ok(x.pourWater(0, 0.105, 0.105, 1e-7) > 0);
    x.step(DT);
  }
  assert.deepEqual(Array.from(w.stateDigest()), Array.from(twin.stateDigest()));
  twin.setSubsteps(8);
  twin.step(DT);
  w.step(DT);
  assert.notDeepEqual(Array.from(w.stateDigest()), Array.from(twin.stateDigest()));
});

test("a snapshot from before the film, with more substeps, does not get past the cap", () => {
  const w = filmWorld(9.80665);
  w.setSubsteps(64);
  const blob = w.snapshotWorld();
  w.setSubsteps(8);
  assert.equal(addFilm(w, { nx: 128, nz: 64 }), 0);
  const before = Array.from(w.stateDigest());
  assert.throws(() => w.restoreWorld(blob));
  assert.deepEqual(Array.from(w.stateDigest()), before);
  assert.throws(() => w.setSubsteps(9), (e) => e.name === "WorkRefusal");
  // at 8 substeps still: a twin that never saw the blob steps to the same bits
  const twin = filmWorld(9.80665);
  assert.equal(addFilm(twin, { nx: 128, nz: 64 }), 0);
  for (const x of [w, twin]) {
    assert.ok(x.pourWater(0, 0.305, 0.305, 1e-7) > 0);
    x.step(DT);
  }
  assert.deepEqual(Array.from(w.stateDigest()), Array.from(twin.stateDigest()));
});

// a trough of 120 cells of 1 cm (one of up to 75 would be levelled as a pool) with a drop at its end: water of depth h that flows needs, in each
// of the eight parts of a substep, the least odd s with s (s + 1) >= 1.5 h^3 g dt / (3 nu l^2)
// passes; 256 in all leave 31 for a part, reached at h = (31 * 32 / 1.5 * 3 nu l^2 / (g dt))^(1/3)
test("water too deep to step throws, and the snapshot from before steps on without the pour", () => {
  const cell = 0.01;
  const n = 120;
  const dt = 1 / 480;
  const heights = new Float64Array(n + 1);
  heights[n] = -0.1;
  const deepest = Math.cbrt((((31 * 32) / 1.5) * 3 * 1e-6 * cell ** 2) / (9.80665 * dt));
  assert.ok(deepest > 0.0213 && deepest < 0.0214, `${deepest}`);
  const run = (h) => {
    const w = filmWorld(9.80665, 1);
    const film = addFilm(w, { nx: n + 1, nz: 1, cell, heights });
    assert.ok(w.pourWater(film, 0.005, 0.005, 0.001 * cell ** 2) > 0);
    w.step(dt);
    const blob = w.snapshotWorld();
    const saved = Array.from(w.stateDigest());
    const depths = w.waterFilmDepths(film);
    for (let i = 0; i < n; i++) {
      const to = h - (i === n / 2 ? 0 : 4e-6); // one cell stands a little higher: a gradient
      assert.ok(w.pourWater(film, (i + 0.5) * cell, 0.005, (to - depths[i]) * cell ** 2) > 0);
    }
    return { w, film, blob, saved };
  };
  run(deepest * 0.998).w.step(dt);
  const { w, film, blob, saved } = run(deepest * 1.03);
  const poor = w.snapshotWorld();
  const why = (e) => e.name === "StepError" && /needs at least \d+ passes in a substep/.test(e.message);
  assert.throws(() => w.step(dt), why);
  assert.deepEqual(w.snapshotWorld(), poor, "the world is as before the step");
  assert.throws(() => w.stepN(dt, 2), why, "the same step again");
  assert.deepEqual(w.snapshotWorld(), poor);
  w.restoreWorld(blob);
  assert.deepEqual(Array.from(w.stateDigest()), saved);
  for (let i = 0; i < 30; i++) w.step(DT);
  const [, poured, , out] = w.waterFilmLedger(film);
  const left = w.waterFilmDepths(film).reduce((a, b) => a + b, 0);
  assert.ok(poured > 0 && Math.abs(left + out - poured) <= Q, `${left} + ${out} of ${poured}`);
});

// a basin of 6 cells spills over its rim into a catch 5 mm lower, which fills past the rim: the water
// then goes on over the drowned rim, and both sides end at one surface with all that was poured.
// 12.6 ml on 12 cells: (0.126 m - 6 cells * 5 mm) / 12 = 8 mm above the basin's floor
test("a catch that fills past the rim of its basin keeps taking water until both are level", () => {
  const w = filmWorld(9.80665);
  const heights = Float64Array.from({ length: 12 }, (_, i) => (i < 6 ? 0 : -0.005));
  const film = addFilm(w, { nx: 12, nz: 1, heights });
  const surface = () => w.waterFilmDepths(film).map((d, i) => d + heights[i]);
  let drowned = 0;
  for (let n = 0; n < 126; n++) {
    assert.ok(w.pourWater(film, 0.005, 0.005, 1e-7) > 0);
    w.step(DT);
    const s = surface();
    drowned += Number(s[6] > 0.001 && s[5] > s[6]);
  }
  assert.ok(drowned > 10, `${drowned} steps with the rim under water and a flow over it`);
  for (let n = 0; n < 240; n++) w.step(DT);
  const s = surface();
  const [, poured] = w.waterFilmLedger(film);
  assert.ok(Math.max(...s) - Math.min(...s) < 1e-4 && Math.abs(s[0] - 0.008) < 1e-4, `${s}`);
  assert.ok(Math.abs(sum(w.waterFilmDepths(film)) - poured) <= Q && Math.abs(poured - 0.126) < 126 * Q);
});

// Newton's attraction and the films draw on one budget: 128 x 63 cells at 8 substeps are 64512
// units, 25 pairs would be 1000, 7 bodies are 21 pairs = 840, and 184 units are left
test("water films and attractions share one budget of work", () => {
  const w = filmWorld(9.80665);
  const ids = Array.from({ length: 8 }, (_, k) => w.addDynamicBody(3 * k, 5, 0, 1));
  assert.equal(addFilm(w, { nx: 128, nz: 63 }), 0);
  const before = Array.from(w.stateDigest());
  assert.equal(w.addNBody(new Uint32Array(ids), new Float64Array(8), 1, 0.1), undefined, "28 pairs are 1120");
  assert.deepEqual(Array.from(w.stateDigest()), before);
  assert.equal(w.addNBody(new Uint32Array(ids.slice(0, 7)), new Float64Array(7), 1, 0.1), 1);
  assert.equal(addFilm(w, { nx: 24, nz: 1 }), undefined, "192 units");
  assert.equal(addFilm(w, { nx: 23, nz: 1 }), 2, "184 units");
  assert.throws(() => w.setSubsteps(9), (e) => e.name === "WorkRefusal" && /73728 units of work/.test(e.message));
  w.setSubsteps(8);
});

// 200 ml/s poured on one cell of a dry floor: the water it piles up is more work than a film may do.
// The step throws and names the work and leaves every byte of the world, a falling body's too; the
// work read from the film is past the limit, and the snapshot of the frame before steps on without
// the pour
test("a pour too strong for the work of a film stops the world by name", () => {
  const w = filmWorld(9.80665);
  const ball = w.addDynamicBody(0, 50, 0, 1);
  const film = addFilm(w, { nx: 40, nz: 40 });
  assert.equal(w.waterFilmWork(film + 1), undefined);
  assert.equal(w.waterFilmWork(film)[0], 0);
  let blob, full, work, limit;
  const pour = () => {
    for (let n = 0; n < 90; n++) {
      blob = w.snapshotWorld();
      assert.ok(w.pourWater(film, 0.205, 0.205, 200e-6 * DT) > 0);
      full = w.snapshotWorld();
      w.step(DT);
      [work, limit] = w.waterFilmWork(film);
      assert.ok(work > 0 && work <= limit, `${work} of ${limit}`);
    }
  };
  const why = (e) => e.name === "StepError" && /at least \d+ units of work/.test(e.message) && e.message.includes("(world written: false)");
  assert.throws(pour, why);
  assert.deepEqual(w.snapshotWorld(), full);
  assert.ok(w.waterFilmWork(film)[0] > limit);
  const y = pos(w, ball)[1];
  assert.ok(y < 50, "the body fell in the steps before");
  assert.throws(() => w.step(DT), why, "the same step again");
  assert.equal(pos(w, ball)[1], y);
  w.restoreWorld(blob);
  w.step(DT);
  const [, poured] = w.waterFilmLedger(film);
  const left = sum(Array.from(w.waterFilmDepths(film)));
  assert.ok(poured > 0 && left === poured, `${left} of ${poured}`);
});

test("a pour's arguments are checked and nothing changes on a refusal", () => {
  const w = filmWorld();
  const f = { ...FILM, ox: 0.5, oz: 2 };
  const film = addFilm(w, f);
  const wind = w.addWindZone(-1, -1, -1, 1, 1, 1, 1, 0, 0, 2, 0, 0, 1.2, 1, 1);
  const rope = w.addRope([0, 2, 0], [1, 2, 0], 2, 1, 1, undefined, [0, 0, 0], undefined, [0, 0, 0]);
  const block = w.addWaterBlock([0, 0, 0], [0.2, 0.2, 0.2], 0.1, [-0.2, 0, -0.2], [0.4, 1, 0.4]);
  const exact = addFilm(w, { ...f, cell: 1 / 64 });
  const before = Array.from(w.stateDigest());
  const [x, z] = centre(f, 2, 1);
  const one = 1e-3 * f.cell * f.cell;
  const refused = (args, why) => {
    assert.equal(w.pourWater(...args), undefined, why);
    assert.deepEqual(Array.from(w.stateDigest()), before, why);
  };
  for (const v of [NaN, Infinity, -Infinity, 1e19, -1e19, Number.MAX_VALUE]) {
    refused([film, v, z, one], `x ${v}`);
    refused([film, x, v, one], `z ${v}`);
    refused([film, x, z, v], `volume ${v}`);
  }
  for (const v of [0, -one, 0.5 * Q * f.cell ** 2]) refused([film, x, z, v], `volume ${v}`);
  refused([film, x, z, 4.001 * f.cell ** 2], "over 4 m deep");
  const far = 2 ** 32 * f.cell;
  const by = 1e-6;
  for (const [px, pz] of [[f.ox - by, z], [f.ox + f.nx * f.cell + by, z], [x, f.oz - by], [x, f.oz + f.nz * f.cell + by]]) {
    refused([film, px, pz, one], `outside at ${px}, ${pz}`);
  }
  // the far sides themselves, on a grid whose sides are exact in binary
  refused([exact, 0.5 + f.nx / 64, 2.01, one], "on the far side in x");
  refused([exact, 0.51, 2 + f.nz / 64, one], "on the far side in z");
  refused([film, x + far, z, one], "2^32 cells away");
  for (const other of [wind, rope, block, 99]) {
    refused([other, x, z, one], `participant ${other} is not a film`);
    assert.equal(w.waterFilmDepths(other), undefined);
    assert.equal(w.waterFilmLedger(other), undefined);
  }
  assert.ok(w.pourWater(exact, 0.5 + f.nx / 64 - 2 ** -50, 2 + f.nz / 64 - 2 ** -50, one) > 0, "just inside both");
  assert.deepEqual(Array.from(w.waterFilmDepths(exact), (h) => h > 0), Array.from({ length: 12 }, (_, c) => c === 11));
  assert.ok(w.pourWater(film, x, z, 3.999 * f.cell ** 2) > 0, "under 4 m is taken");
  const deep = Array.from(w.stateDigest());
  assert.equal(w.pourWater(film, x, z, 0.002 * f.cell ** 2), undefined, "over 4 m with what stands there");
  assert.deepEqual(Array.from(w.stateDigest()), deep);
});

test("each argument of a water film and one quantum poured are part of the digest", () => {
  const f = { nx: 3, nz: 4, ox: 0.1, oz: 0.2, rain: 5, evap: 2 };
  // another world gravity is left out: the world's own part of the digest moves with it
  const digest = (o) => {
    const w = filmWorld();
    assert.equal(addFilm(w, { ...f, ...o }), 0);
    return Array.from(w.stateDigest()).join();
  };
  const raised = new Float64Array(12);
  raised[7] = 0.001;
  const all = [digest({}), ...[{ nx: 4, nz: 3 }, { cell: 0.011 }, { ox: 0.11 }, { oz: 0.21 }, { heights: raised }, { rain: 6 }, { evap: 3 }, { open: true }].map((o) => digest(o))];
  assert.equal(new Set(all).size, all.length, "two of them are the same");
  assert.equal(digest({}), all[0]);
  const w = filmWorld();
  const film = addFilm(w, f);
  assert.ok(w.pourWater(film, 0.105, 0.205, 1.5 * Q * 1e-4) > 0);
  assert.equal(w.waterFilmDepths(film)[0], Q);
  assert.notEqual(Array.from(w.stateDigest()).join(), all[0]);
});

// rain, evaporation, an open edge, a pool and pours in one scene
function mixedFilm() {
  const w = filmWorld(9.80665);
  const f = { ...FILM, nx: 8, nz: 5, ox: -0.04, oz: 0.02, rain: 11, evap: 37, open: true };
  const heights = [];
  for (let k = 0; k < f.nz; k++) for (let i = 0; i < f.nx; i++) heights.push(i >= 4 && i < 6 && k >= 1 && k < 4 ? -0.004 : 0.0005 * i);
  const film = addFilm(w, { ...f, heights });
  return { w, f, film };
}

test("a water film rewinds to the same bits, in its own world and in a fresh one", () => {
  const { w, f, film } = mixedFilm();
  const pour = (i, k, v) => assert.ok(w.pourWater(film, ...centre(f, i, k), v) > 0);
  for (let i = 0; i < 20; i++) {
    if (i < 10) pour(4, 2, 2e-8);
    if (i < 3) pour(0, 1, 4e-8);
    w.step(DT);
  }
  // straight after a pour, with rates that are no whole quantum per substep, and cells that dried
  pour(4, 2, 3.3e-8);
  const blob = w.snapshotWorld();
  for (let i = 0; i < 40; i++) w.step(DT);
  const end = Array.from(w.snapshotWorld());
  const ledger = Array.from(w.waterFilmLedger(film));
  assert.ok(ledger.every((v) => v > 0), `each part of the ledger is used: ${ledger}`);
  const fresh = mixedFilm().w;
  for (const other of [w, fresh]) {
    other.restoreWorld(blob);
    // the water just poured and the age of a dry cell reach the depths late or not at all
    assert.deepEqual(Array.from(other.snapshotWorld()), Array.from(blob), "restored as it was saved");
    for (let i = 0; i < 40; i++) other.step(DT);
    assert.deepEqual(Array.from(other.snapshotWorld()), end);
    assert.deepEqual(Array.from(other.waterFilmLedger(film)), ledger);
  }
});

// golden (changed on purpose only, with its twin a_mixed_water_film_ends_on_the_pinned_digest in
// src/binding_api.rs): the mixed film after 60 steps ends on these bytes in WebAssembly as natively
test("the mixed water film's digest is the golden the native platforms compute", () => {
  const { w, f, film } = mixedFilm();
  for (let i = 0; i < 60; i++) {
    if (i < 10) assert.ok(w.pourWater(film, ...centre(f, 4, 2), 2e-8) > 0);
    if (i < 3) assert.ok(w.pourWater(film, ...centre(f, 0, 1), 4e-8) > 0);
    w.step(DT);
  }
  const hex = Array.from(w.stateDigest(), (x) => x.toString(16).padStart(2, "0")).join("");
  assert.equal(hex, "05f15054edcd063950f19a80daa799f9030b25c8c717031bd9c2eb52978becb7");
});

test("a snapshot of another film, order or length is refused and changes nothing", () => {
  const base = { rain: 5, evap: 2, ox: 0.1, oz: 0.2 };
  const make = (...films) => {
    const w = filmWorld();
    for (const o of films) assert.notEqual(addFilm(w, { ...base, ...o }), undefined);
    return w;
  };
  const blob = make({}, { rain: 9 }).snapshotWorld();
  const raised = new Float64Array(12).fill(0.001);
  const others = [[], [{}], [{ rain: 9 }, {}], ...[{ heights: raised }, { rain: 6 }, { evap: 3 }, { open: true }, { cell: 0.02 }, { ox: 0.3 }, { oz: 0.3 }, { nx: 3, nz: 4 }].map((o) => [o, { rain: 9 }])];
  for (const films of others) {
    const w = make(...films);
    const before = Array.from(w.stateDigest());
    assert.throws(() => w.restoreWorld(blob), JSON.stringify(films.map((o) => Object.keys(o))));
    assert.deepEqual(Array.from(w.stateDigest()), before);
  }
  const same = make({}, { rain: 9 });
  const before = Array.from(same.stateDigest());
  assert.throws(() => same.restoreWorld(blob.slice(0, blob.length - 1)));
  const changed = blob.slice();
  changed[changed.length >> 1] ^= 1;
  assert.throws(() => same.restoreWorld(changed));
  assert.deepEqual(Array.from(same.stateDigest()), before);
  same.restoreWorld(blob);
});

test("a film keeps the gravity it was added with", () => {
  const run = (change) => {
    const w = filmWorld(20);
    const film = addFilm(w, { nx: 6, nz: 1, cell: 0.02, heights: [0.01, 0.008, 0.006, 0.004, 0.002, -0.05], rain: 300 });
    if (change) w.setGravity(0, -5, 0);
    for (let i = 0; i < 60; i++) w.step(DT);
    return Array.from(w.waterFilmDepths(film));
  };
  assert.ok(run(false)[5] > 0);
  assert.deepEqual(run(true), run(false));
});

// 50 ml/s into the middle of a dry floor passes the limit on work within two seconds. A page that
// stops at 0.8 of the limit gets through: no step throws and the water stays to the quantum
test("a pour that stops at 0.8 of the work limit steps on, one that goes on is refused", () => {
  const run = (stops) => {
    const w = filmWorld(9.80665);
    const film = addFilm(w, { nx: 40, nz: 40 });
    let [pouring, stopped, most] = [true, 0, 0];
    for (let n = 0; n < 240; n++) {
      if (pouring) assert.ok(w.pourWater(film, 0.205, 0.205, 50e-6 * DT) > 0);
      w.step(DT);
      const [work, limit] = w.waterFilmWork(film);
      most = Math.max(most, work / limit);
      if (stops && pouring && work > 0.8 * limit) [pouring, stopped] = [false, n];
    }
    const [, poured] = w.waterFilmLedger(film);
    assert.ok(poured > 0 && Math.abs(sum(w.waterFilmDepths(film)) - poured) <= Q);
    return { stopped, most };
  };
  const { stopped, most } = run(true);
  assert.ok(stopped > 0 && most > 0.8 && most <= 1, `stopped at ${stopped}, ${most} of the limit`);
  assert.throws(() => run(false), (e) => e.name === "StepError" && /units of work/.test(e.message));
});

// ---- smoke: warm air and soot in a box (addSmokeBox)

const HEAT_Q = 2 ** -32; // one quantum of heat (K)
const addSmoke = (w, o = {}) => {
  const f = { nx: 4, ny: 8, nz: 4, cell: 0.01, open: false, ...o };
  return w.addSmokeBox(f.nx, f.ny, f.nz, f.cell, f.open);
};
// the balances of a box from the numbers a page reads: what was given less what went is what is there
function smokeBalances(w, box) {
  const [put, sourced, left, walls, sootPut, sootSourced, sootLeft] = w.smokeLedger(box);
  const [heat, soot] = [w.smokeHeat(box), w.smokeSoot(box)];
  assert.equal(sum(heat), put + sourced - left - walls);
  assert.equal(sum(soot), sootPut + sootSourced - sootLeft);
  return { put, sourced, left, walls, sootPut, sootSourced, sootLeft, heat, soot };
}

// oracle: 50 K/s and 1/4 kg/m³/s in 4 cells for 32 steps of 1/64 s are 100 K and 1/2 kg/m³, exact
// in quanta and in doubles
test("a smoke box holds what its source gave less what left and what the walls took", () => {
  for (const open of [false, true]) {
    const w = filmWorld(9.80665);
    const box = addSmoke(w, { ny: 16, open });
    assert.equal(w.addSmokeSource(box, 1, 12, 1, 3, 13, 3, 50, 0.25), true);
    for (let i = 0; i < 32; i++) w.step(1 / 64);
    const b = smokeBalances(w, box);
    assert.deepEqual([b.put, b.sourced, b.sootPut, b.sootSourced], [0, 100, 0, 0.5]);
    assert.equal(b.heat.length, 256);
    assert.equal(b.soot.length, 256);
    assert.ok(b.walls > 0);
    assert.deepEqual([b.left > 0, b.sootLeft > 0], [open, open]);
  }
});

test("a puff fills its cells, adds to them, and leaves the others and the other box alone", () => {
  const w = filmWorld();
  const [first, box] = [addSmoke(w), addSmoke(w)];
  assert.deepEqual([first, box], [0, 1]);
  assert.equal(w.addSmokePuff(box, 1, 2, 2, 3, 5, 3, 7.5, 0.125), true);
  assert.equal(w.addSmokePuff(box, 2, 3, 2, 3, 4, 3, 1, 0.25), true);
  const [heat, soot] = [new Float64Array(128), new Float64Array(128)];
  for (const [i, j] of [[1, 2], [2, 2], [1, 3], [2, 3], [1, 4], [2, 4]]) {
    const twice = i === 2 && j === 3;
    heat[i + 4 * (j + 8 * 2)] = twice ? 8.5 : 7.5;
    soot[i + 4 * (j + 8 * 2)] = twice ? 0.375 : 0.125;
  }
  assert.deepEqual(w.smokeHeat(box), heat);
  assert.deepEqual(w.smokeSoot(box), soot);
  assert.deepEqual(Array.from(w.smokeLedger(box)), [46, 0, 0, 0, 1, 0, 0]);
  assert.ok(w.smokeHeat(first).every((v) => v === 0) && w.smokeSoot(first).every((v) => v === 0));
});

test("heat lifts the soot of a puff, and without heat it stays where it is", () => {
  const height = (heat) => {
    const w = filmWorld(9.80665);
    const box = addSmoke(w);
    assert.equal(w.addSmokePuff(box, 1, 1, 1, 3, 2, 3, heat, 0.5), true);
    for (let i = 0; i < 30; i++) w.step(DT);
    const soot = Array.from(w.smokeSoot(box));
    return sum(soot.map((s, c) => s * (Math.floor(c / 4) % 8))) / sum(soot);
  };
  assert.equal(height(0), 1);
  assert.ok(height(100) > 1.5, `${height(100)}`);
});

test("the arguments of the smoke calls are checked and nothing changes on a refusal", () => {
  const w = filmWorld();
  const film = addFilm(w);
  const box = addSmoke(w);
  const before = Array.from(w.stateDigest());
  let refused = 0;
  const no = (value, why) => {
    assert.equal(value, undefined, why);
    assert.deepEqual(Array.from(w.stateDigest()), before, why);
    refused++;
  };
  for (const o of [{ nx: 5 }, { ny: 2 }, { nz: 0 }, { nx: -4 }, { cell: 0 }, { cell: NaN }, { cell: 1.01 }, { ny: 32 }]) no(addSmoke(w, o), JSON.stringify(o));
  for (const name of ["addSmokeSource", "addSmokePuff"]) {
    const most = name === "addSmokePuff" ? 1000 : 3000;
    const add = (at, heat, soot) => w[name](at, 1, 1, 1, 2, 2, 2, heat, soot);
    for (const [heat, soot] of [[0, 0], [-1, 0.1], [1, -0.1], [NaN, 0.1], [1, Infinity], [most + 0.01, 0], [1, 1.01], [HEAT_Q / 2, 0.1]]) no(add(box, heat, soot), `${name} ${heat} ${soot}`);
    no(add(film, 1, 0.1), `${name} to a film`);
    no(add(box + 1, 1, 0.1), `${name} to nothing`);
    no(w[name](box, 1, 1, 1, 1, 2, 2, 1, 0.1), `${name} no cells`);
    no(w[name](box, 1, 1, 1, 2, 9, 2, 1, 0.1), `${name} outside`);
    no(w[name](box, 1, 1, -1, 2, 2, 2, 1, 0.1), `${name} a negative corner`);
  }
  assert.equal(refused, 8 + 2 * 13);
  for (const read of ["smokeHeat", "smokeSoot", "smokeLedger"]) {
    assert.equal(w[read](film), undefined);
    assert.equal(w[read](box + 1), undefined);
  }
  w.step(DT);
  assert.equal(w.addSmokeSource(box, 1, 1, 1, 2, 2, 2, 1, 0.1), undefined, "the box has stepped");
  assert.equal(w.addSmokePuff(box, 1, 1, 1, 2, 2, 2, 1, 0.1), true, "a puff goes in at any time");
});

// an open box with two sources and a closed one with one, puffs at two of the 60 steps
function mixedSmoke() {
  const w = filmWorld(9.80665);
  const open = addSmoke(w, { nx: 8, open: true });
  const shut = addSmoke(w, { ny: 4, nz: 16, cell: 0.02 });
  assert.equal(w.addSmokeSource(open, 2, 0, 1, 6, 1, 3, 700, 0.05), true);
  assert.equal(w.addSmokeSource(open, 1, 3, 2, 2, 4, 3, 0, 0.3), true);
  assert.equal(w.addSmokeSource(shut, 2, 1, 9, 3, 2, 10, 1500, 0.2), true);
  const frame = (n) => {
    if (n === 7) assert.equal(w.addSmokePuff(open, 5, 2, 0, 7, 4, 2, 35.5, 0.01), true);
    if (n === 20) assert.equal(w.addSmokePuff(shut, 1, 2, 3, 2, 3, 4, 0, 0.7), true);
    w.step(DT);
  };
  return { w, open, shut, frame };
}

test("smoke rewinds to the same bits, in its own world and in a fresh one", () => {
  const { w, open, shut, frame } = mixedSmoke();
  for (let n = 0; n < 15; n++) frame(n);
  const blob = w.snapshotWorld();
  const later = (m) => {
    for (let n = 15; n < 40; n++) m.frame(n);
    return [m.w.snapshotWorld(), ...[open, shut].flatMap((b) => [m.w.smokeLedger(b), m.w.smokeHeat(b), m.w.smokeSoot(b)])].map((a) => Array.from(a));
  };
  const end = later({ w, frame });
  assert.ok(end[1][2] > 0 && end[1][3] > 0 && end[1][6] > 0, "heat and soot left and the walls took heat");
  const fresh = mixedSmoke();
  for (const other of [{ w, frame }, fresh]) {
    other.w.restoreWorld(blob);
    assert.deepEqual(Array.from(other.w.snapshotWorld()), Array.from(blob), "restored as it was saved");
    assert.deepEqual(later(other), end);
  }
});

// golden (changed on purpose only, with its twin a_mixed_smoke_ends_on_the_pinned_digest in
// src/binding_api.rs): the mixed smoke after 60 steps ends on these bytes in WebAssembly as natively
test("the mixed smoke's digest is the golden the native platforms compute", () => {
  const { w, open, shut, frame } = mixedSmoke();
  for (let n = 0; n < 60; n++) frame(n);
  for (const box of [open, shut]) smokeBalances(w, box);
  const hex = Array.from(w.stateDigest(), (x) => x.toString(16).padStart(2, "0")).join("");
  assert.equal(hex, "8aa2dfb234520e3dfad23d1d0536a7ab7f99134a1091f56f34a8fed6e77dece2");
});

test("a snapshot of another smoke is refused and changes nothing", () => {
  const make = (o, heat = 100, late = false) => {
    const w = filmWorld(9.80665);
    const box = addSmoke(w, o);
    const blob = late ? w.snapshotWorld() : undefined;
    if (heat) assert.equal(w.addSmokeSource(box, 1, 1, 1, 3, 2, 3, heat, 0.1), true);
    return { w, blob };
  };
  const blob = make({}).w.snapshotWorld();
  const others = [make({ cell: 0.02 }), make({ open: true }), make({ nx: 8, ny: 4 }), make({}, 101), make({}, 0)];
  for (const [n, { w }] of others.entries()) {
    const before = Array.from(w.stateDigest());
    assert.throws(() => w.restoreWorld(blob), `other ${n}`);
    assert.deepEqual(Array.from(w.stateDigest()), before);
  }
  const { w, blob: bare } = make({}, 100, true);
  assert.throws(() => w.restoreWorld(bare), "taken before the source was added");
  w.restoreWorld(blob);
});

// oracle: the law takes 1024 parts of 1/120 s in one step, 8.53 s; then air of 10^6 K, which a
// part would move further than the transport passes reach
test("a step the smoke refuses throws, leaves the world as it was, and a snapshot goes back", () => {
  const w = filmWorld(9.80665);
  const box = addSmoke(w, { open: true });
  const body = w.addDynamicBody(0, 5, 0, 1);
  assert.equal(w.addSmokePuff(box, 1, 1, 1, 3, 2, 3, 200, 0.1), true);
  w.step(DT);
  const blob = w.snapshotWorld();
  const refuses = (dt) => {
    const [before, at] = [Array.from(w.snapshotWorld()), Array.from(pos(w, body))];
    assert.throws(() => w.step(dt), (e) => e.name === "StepError");
    assert.deepEqual(Array.from(w.snapshotWorld()), before);
    assert.deepEqual(Array.from(pos(w, body)), at);
  };
  refuses(9);
  for (let i = 0; i < 1000; i++) assert.equal(w.addSmokePuff(box, 1, 1, 1, 3, 2, 3, 1000, 0), true);
  refuses(DT);
  refuses(DT);
  w.restoreWorld(blob);
  for (let i = 0; i < 10; i++) w.step(DT);
});

test("a smoke box keeps the gravity it was added with, whatever the substeps", () => {
  const run = (change) => {
    const w = filmWorld(9.80665);
    const box = addSmoke(w);
    assert.equal(w.addSmokeSource(box, 1, 0, 1, 3, 1, 3, 300, 0.1), true);
    change(w);
    for (let i = 0; i < 20; i++) w.step(DT);
    return [w.smokeHeat(box), w.smokeSoot(box)];
  };
  const as = run(() => {});
  assert.deepEqual(run((w) => w.setGravity(0, -3, 0)), as);
  assert.deepEqual(run((w) => w.setSubsteps(3)), as);
});

// ---- water spray: the water over a film's open edge as droplets (addWaterSpray)

const L = 1 / 64; // the cells of these scenes: depths, their sums and volumes stay exact in a double
const SPRAY = { d: 0.002, floor: -1, min: [-1, -1, -1], max: [1, 1, 1] };
function addSpray(w, sources, targets = [], o = {}) {
  const s = { ...SPRAY, ...o };
  return w.addWaterSpray(Uint32Array.from(sources), Uint32Array.from(targets), s.d, s.floor, ...s.min, ...s.max);
}
function parcels(w, spray) {
  const a = w.waterSprayParcels(spray);
  assert.equal(a.length % 7, 0);
  return Array.from({ length: a.length / 7 }, (_, n) => ({ x: a[7 * n], y: a[7 * n + 1], z: a[7 * n + 2], vx: a[7 * n + 3], vy: a[7 * n + 4], vz: a[7 * n + 5], water: a[7 * n + 6] }));
}
const ledgerOf = (w, spray) => {
  const [started, landed, floor, escaped, airborne, waiting] = w.waterSprayLedger(spray);
  return { started, landed, floor, escaped, airborne, waiting };
};
// one cell with four open sides at height top: in steady state each side carries R l / 4
const tap = (w, o) => addFilm(w, { nx: 1, nz: 1, cell: L, open: true, spray: true, heights: [o.top], ...o });
// the brink of a free overfall (Rouse 1936) for a discharge q per width
function brink(q, g) {
  const hc = Math.cbrt((q * q) / g);
  return { hb: 0.715 * hc, u: q / (0.715 * hc) };
}

// oracle: without drag a parcel that has fallen for t = -vy / g is u t from its side and
// h_b / 2 - g t^2 / 2 above the bed of its cell, u and h_b from the rain alone. All four sides, two gravities, two
// rains. With 9.80665 in place of 20 the places are off by a third
test("the water of a film's four sides flies the closed form of a free overfall", () => {
  for (const g of [9.80665, 20]) {
    for (const rain of [36000, 9000]) {
      const w = filmWorld(g);
      const [ox, oz, top] = [0.25, -0.5, 0.5];
      const film = tap(w, { ox, oz, top, rain });
      const spray = addSpray(w, [film], [], { d: 0 });
      assert.deepEqual([film, spray], [0, 1]);
      for (let n = 0; n < 180; n++) w.step(DT);
      const { hb, u } = brink((rain * MMH * L) / 4, g);
      const sides = { "1,0": 0, "-1,0": 0, "0,1": 0, "0,-1": 0 };
      for (const p of parcels(w, spray)) {
        const t = -p.vy / g;
        const [sx, sz] = [Math.sign(p.vx), Math.sign(p.vz)];
        sides[`${sx},${sz}`]++;
        const along = sx ? sx * (p.x - (ox + L / 2)) - L / 2 : sz * (p.z - (oz + L / 2)) - L / 2;
        const across = sx ? p.z - (oz + L / 2) : p.x - (ox + L / 2);
        assert.ok(Math.abs(Math.hypot(p.vx, p.vz) / u - 1) < 0.01, `${p.vx}, ${p.vz} for ${u}`);
        assert.ok(Math.abs(along - u * t) < 0.01 * u * t + 1e-9, `${along} for ${u * t}`);
        assert.ok(Math.abs(across) < 1e-12, `${across} off the middle of its side`);
        const y = top + hb / 2 - (g * t * t) / 2;
        assert.ok(Math.abs(p.y - y) < 0.01 * hb + 1e-6, `${p.y} for ${y}`);
      }
      for (const [side, n] of Object.entries(sides)) assert.ok(n >= 10, `side ${side}: ${n} parcels`);
    }
  }
});

// oracle: with drag k = 3 rho_a C / (4 rho_w d) the fall from rest is v^2 = v_t^2 (1 - exp(-2 k y)),
// v_t = sqrt(g / k); without it v^2 = 2 g y. After 5 v_t^2 / g the two are a factor sqrt(10) apart
test("a droplet falls at the end speed its diameter gives it", () => {
  const g = 9.80665;
  for (const d of [0.001, 0.002]) {
    const k = (3 * 1.204 * 0.47) / (4 * 998.2 * d);
    const vt = Math.sqrt(g / k);
    const deep = 5 / k;
    for (const drag of [true, false]) {
      const w = filmWorld(g, 1);
      const film = tap(w, { top: 0, rain: 9000 });
      const o = { d: drag ? d : 0, floor: -deep - 1, min: [-9, -deep - 1, -9], max: [9, 0.01, 9] };
      const spray = addSpray(w, [film], [], o);
      assert.equal(spray, 1, `${d}`);
      for (let n = 0; n < 420; n++) w.step(DT);
      let compared = 0;
      for (const p of parcels(w, spray)) {
        if (p.y > -0.95 * deep) continue;
        const v = drag ? vt * Math.sqrt(1 - Math.exp(2 * k * p.y)) : Math.sqrt(-2 * g * p.y);
        assert.ok(Math.abs(-p.vy / v - 1) < 0.005, `${d} m, drag ${drag}: ${-p.vy} for ${v}`);
        compared++;
      }
      assert.ok(compared > 0);
    }
  }
});

// Two raised cells with different rain over a target of 8 x 6 cells that is flat but for the five
// cells the closed form names, 10 mm lower, so what lands in them stays. A is all over it, B
// reaches it with one side; of B's others two pass it and one leaves the box
function cascade(w, { order = ["a", "b", "t"], spray = true } = {}) {
  const [ox, oz] = [0.3125, -0.6875];
  const at = (i, k) => ({ ox: ox + i * L, oz: oz + k * L });
  const pits = [[1, 2], [5, 2], [3, 0], [3, 4], [6, 3]];
  const heights = Array(48).fill(0);
  for (const [i, k] of pits) heights[i + 8 * k] = -0.01;
  const make = {
    a: () => tap(w, { ...at(3, 2), top: 0.25, rain: 36000, spray }),
    b: () => tap(w, { ...at(8, 3), top: 0.25, rain: 18000, spray }),
    t: () => addFilm(w, { nx: 8, nz: 6, cell: L, ...at(0, 0), heights, spray }),
  };
  const films = {};
  for (const n of order) films[n] = make[n]();
  return { ...films, ox, oz, pits, box: { d: 0, floor: -0.0625, min: [-1, -0.25, -2], max: [ox + 9.8 * L, 0.5, 1] } };
}

// oracle: which cells get wet from the closed form of the throw. The first water off an edge is
// slower than the steady flow and falls short, so until the flow is steady the cells between an
// edge and its low cell may get some; after that the water grows in the low cells alone
test("the droplets land in the cells the closed form names and in no other", () => {
  const w = filmWorld(9.80665);
  const { a, b, t, pits, box } = cascade(w);
  // the same by hand: how many cells a parcel flies before it is 10 mm under the target's rim
  const cellsFlown = (rain) => {
    const { hb, u } = brink((rain * MMH * L) / 4, 9.80665);
    return (u * Math.sqrt((2 * (0.26 + hb / 2)) / 9.80665)) / L;
  };
  const [flyA, flyB] = [cellsFlown(36000), cellsFlown(18000)];
  const want = [[3 - flyA, 2.5], [4 + flyA, 2.5], [3.5, 2 - flyA], [3.5, 3 + flyA], [8 - flyB, 3.5]];
  assert.deepEqual(want.map((p) => p.map(Math.floor)), pits);
  assert.ok(9 + flyB > 9.8 && 3 - flyB > 0, "B's side to the right leaves the box");
  const spray = addSpray(w, [a, b], [t], box);
  const within = (cells, c) => cells.some(([i, k]) => i + 8 * k === c);
  const short = [[2, 2], [4, 2], [3, 1], [3, 3], [7, 3]];
  for (let n = 0; n < 60; n++) w.step(DT);
  const begun = w.waterFilmDepths(t);
  for (let n = 0; n < 60; n++) w.step(DT);
  w.waterFilmDepths(t).forEach((h, c) => {
    assert.ok(begun[c] === 0 || within([...pits, ...short], c), `cell ${c}: ${begun[c]} at first`);
    assert.equal(h > begun[c], within(pits, c), `cell ${c}: ${h} after ${begun[c]}`);
  });
  const l = ledgerOf(w, spray);
  assert.ok(l.floor > 0 && l.escaped > 0 && l.landed > 0, JSON.stringify(l));
});

// oracle: integers. With one world substep each resident reads the other one step late, so every
// amount under way is known to the quantum; a parcel of A holds A's rain over 1/60 s on a side
test("no quantum of water is lost between films and spray at any step", () => {
  const w = filmWorld(9.80665, 1);
  const { a, b, t, box, ox, oz } = cascade(w);
  const spray = addSpray(w, [a, b], [t], { ...box, d: 0.003 });
  const out = (f) => w.waterFilmLedger(f)[3];
  let before = { out: 0, landed: 0 };
  let given = 0;
  let ofA = 0;
  let ofB = 0;
  for (let n = 1; n <= 240; n++) {
    let pours = 0;
    if (n % 40 === 0) pours = w.pourWater(t, ox + 1.5 * L, oz + 2.5 * L, 3e-8) / (L * L);
    w.step(DT);
    given += pours;
    const l = ledgerOf(w, spray);
    const flying = parcels(w, spray);
    assert.equal(l.started + l.waiting, before.out, `step ${n}: what left the edges`);
    assert.equal(l.started, l.landed + l.floor + l.escaped + l.airborne, `step ${n}`);
    assert.equal(l.airborne, sum(flying.map((p) => p.water)), `step ${n}: the parcels`);
    assert.equal(w.waterFilmLedger(t)[1], before.landed + given, `step ${n}: what the target got`);
    for (const f of [a, b, t]) {
      const [rain, poured, evaporated, outflow] = w.waterFilmLedger(f);
      assert.equal(sum(w.waterFilmDepths(f)), rain + poured - evaporated - outflow, `step ${n}`);
    }
    before = { out: out(a) + out(b), landed: l.landed };
    if (n < 180) continue;
    for (const p of flying) {
      const fromA = Math.abs(p.x - (ox + 3.5 * L)) < 2.4 * L;
      const share = ((fromA ? 36000 : 18000) * MMH * DT) / 4;
      assert.ok(Math.abs(p.water - share) <= 0.001 * share, `${p.water} for ${share}`);
      if (fromA) ofA++;
      else ofB++;
    }
  }
  assert.ok(before.landed > 0 && ofA > 100 && ofB > 100, `${ofA}, ${ofB}`);
});

test("films and spray give the same water in every order the films are added in", () => {
  const run = (order) => {
    const w = filmWorld(9.80665);
    const { a, b, t, box } = cascade(w, { order });
    const spray = addSpray(w, [a, b], [t], box);
    assert.equal(spray, 3);
    for (let n = 0; n < 90; n++) w.step(DT);
    return [a, b, t].map((f) => Array.from(w.waterFilmDepths(f))).concat([Array.from(w.waterSprayParcels(spray)), Array.from(w.waterSprayLedger(spray))]);
  };
  const first = run(["a", "b", "t"]);
  assert.ok(first[3].length > 7 * 20);
  for (const order of [["t", "a", "b"], ["b", "t", "a"], ["t", "b", "a"]]) assert.deepEqual(run(order), first, `${order}`);
});

// films over films: A spills onto B, B onto the closed C; two sprays, drag, a floor, a pour
function mixedSpray() {
  const w = WasmPhysicsWorld.withConfig(0, -9.80665, 0, 8, 4);
  const cell = 0.01;
  const a = addFilm(w, { nx: 2, nz: 1, cell, ox: 0.02, oz: 0.01, heights: [0.2, 0.2005], rain: 9000, open: true, spray: true });
  const b = addFilm(w, { nx: 4, nz: 3, cell, ox: 0.01, oz: 0, heights: Array.from({ length: 12 }, (_, c) => 0.1 + 0.0004 * (c % 4)), rain: 700, evap: 90, open: true, spray: true });
  const c = addFilm(w, { nx: 6, nz: 7, cell, ox: 0, oz: -0.02, heights: new Float64Array(42), evap: 30, spray: true });
  const first = addSpray(w, [a], [b, c], { d: 0.002, floor: -0.05, min: [-0.1, -0.1, -0.1], max: [0.2, 0.25, 0.2] });
  const second = addSpray(w, [b], [c], { d: 0.004, floor: -0.02, min: [-0.02, -0.1, -0.1], max: [0.2, 0.25, 0.2] });
  assert.deepEqual([a, b, c, first, second], [0, 1, 2, 3, 4]);
  const run = (steps) => {
    for (let n = 0; n < steps; n++) w.step(DT);
  };
  return { w, a, b, c, first, second, run };
}

test("a spray rewinds to the same bits, in its own world and in a fresh one", () => {
  const { w, first, second, run } = mixedSpray();
  run(47);
  const blob = w.snapshotWorld();
  assert.ok(parcels(w, first).length > 5 && parcels(w, second).length > 5, "parcels in the air");
  assert.ok(ledgerOf(w, first).waiting > 0, "water waiting at a side");
  const reads = (o) => [first, second].map((s) => [Array.from(o.waterSprayParcels(s)), Array.from(o.waterSprayLedger(s))]);
  const saved = reads(w);
  run(100);
  const [end, last] = [Array.from(w.snapshotWorld()), reads(w)];
  const other = mixedSpray();
  other.run(3);
  for (const o of [w, other.w]) {
    o.restoreWorld(blob);
    assert.deepEqual(reads(o), saved);
    for (let n = 0; n < 100; n++) o.step(DT);
    assert.deepEqual(Array.from(o.snapshotWorld()), end);
    assert.deepEqual(reads(o), last);
  }
});

// golden (changed on purpose only, with its twin a_mixed_water_spray_ends_on_the_pinned_digest in
// src/binding_api.rs): the scene after 90 steps ends on these bytes in WebAssembly as natively
test("the mixed spray's digest is the golden the native platforms compute", () => {
  const { w, c, first, second, run } = mixedSpray();
  run(30);
  assert.ok(w.pourWater(c, 0.035, 0.015, 2e-7) > 0);
  run(60);
  for (const s of [first, second]) {
    const l = ledgerOf(w, s);
    assert.ok(l.landed > 0 && l.airborne > 0, JSON.stringify(l));
  }
  const hex = Array.from(w.stateDigest(), (x) => x.toString(16).padStart(2, "0")).join("");
  assert.equal(hex, "506e6f4b09df1c67c6bdb723ce298479a5fd6e63c2727fc1e078e882b1caf801");
});

test("a spray's arguments are checked and nothing is added on a refusal", () => {
  const w = filmWorld(9.80665);
  const top = { top: 0.5, rain: 100 };
  const [open, second] = [tap(w, top), tap(w, { ...top, ox: 0.5 })];
  const plain = tap(w, { ...top, spray: false });
  const leftOut = tap(w, { ...top, spray: undefined });
  const closed = addFilm(w, { nx: 3, nz: 2, cell: L, spray: true });
  const wide = addFilm(w, { nx: 1, nz: 1, cell: 2 * L, spray: true });
  const taken = tap(w, { ...top, ox: -0.5 });
  const other = addSpray(w, [taken], [closed]);
  assert.equal(other, 7);
  const before = Array.from(w.snapshotWorld());
  const far = 2 ** 20 + 1;
  const bad = {
    "a source twice": [[open, second, open], [closed]],
    "a target twice": [[open], [closed, closed]],
    "a film without spray": [[plain], [closed]],
    "a film with the argument left out": [[leftOut], [closed]],
    "a target without spray": [[open], [plain]],
    "a spray as a source": [[other], []],
    "no such participant": [[open], [99]],
    "a source of another spray": [[open, taken], [closed]],
    "no source": [[], [closed]],
    "no open edge": [[closed], []],
    "cells of another size": [[open], [wide]],
  };
  for (const [why, [sources, targets]] of Object.entries(bad)) assert.equal(addSpray(w, sources, targets), undefined, why);
  for (const d of [NaN, Infinity, -0.002, 0.00099, 0.00501, 1e-300]) assert.equal(addSpray(w, [open], [closed], { d }), undefined, `diameter ${d}`);
  for (const floor of [NaN, -Infinity, far, -far, 1.001, -3.001]) assert.equal(addSpray(w, [open], [closed], { floor }), undefined, `floor ${floor}`);
  for (const corner of ["min", "max"]) {
    for (let axis = 0; axis < 3; axis++) {
      for (const v of [NaN, Infinity, far, -far, corner === "min" ? 1 : -1]) {
        const o = { floor: 0, [corner]: SPRAY[corner].with(axis, v) };
        assert.equal(addSpray(w, [open], [closed], o), undefined, `${corner} ${axis}: ${v}`);
      }
    }
  }
  // 2 mm: a droplet may need more than 8 s from about 30 m on
  assert.equal(addSpray(w, [open], [closed], { floor: 0, max: [1, 31, 1] }), undefined, "too tall");
  for (const g of [[0, -9.8, 0], [0, 9.80665, 0], [0.1, -9.80665, 0], [0, -9.80665, 0.1]]) {
    w.setGravity(...g);
    assert.equal(addSpray(w, [open], [closed]), undefined, `gravity ${g}`);
  }
  w.setGravity(0, -9.80665, 0);
  assert.deepEqual(Array.from(w.snapshotWorld()), before);
  assert.deepEqual([w.waterSprayParcels(open), w.waterSprayLedger(open), w.waterSprayParcels(99), w.waterFilmDepths(other)], [undefined, undefined, undefined, undefined]);
  // the ends of the ranges are taken: each in a world of its own
  for (const o of [{}, { d: 0.001 }, { d: 0.005 }, { d: 0 }, { floor: 1 }, { floor: -3 }, { floor: 0, max: [1, 29, 1] }]) {
    const fresh = filmWorld(9.80665, 1);
    assert.equal(tap(fresh, top), 0);
    assert.equal(addSpray(fresh, [0], [0], o), 1, JSON.stringify(o));
  }
  // a film too large is refused with its spray fields, and the next one finds its ids free
  const films = filmWorld(9.80665);
  const empty = Array.from(films.stateDigest());
  assert.equal(addFilm(films, { nx: 200, nz: 200, open: true, spray: true }), undefined);
  assert.equal(addFilm(films, { cell: 2, open: true, spray: true }), undefined);
  assert.deepEqual(Array.from(films.stateDigest()), empty);
  assert.equal(addFilm(films, { open: true, spray: true }), 0);
});

// 2 mm over a box 1 m high: 34 parcels a side (worked out apart from the code), so 48 sides take
// 48 * 34 * 5 * 8 = 65280, their 23 cells 184, and 9 more cells reach 65536
test("sprays, films and attractions share one budget of work", () => {
  const o = { d: 0.002, floor: 0, min: [-1, 0, -1], max: [1, 1, 1] };
  const w = filmWorld(9.80665);
  const film = addFilm(w, { nx: 1, nz: 23, cell: L, open: true, spray: true });
  assert.equal(addFilm(w, { nx: 9, nz: 1, cell: L }), 1);
  const spray = addSpray(w, [film], [], o);
  assert.equal(spray, 2);
  assert.equal(addFilm(w, { nx: 1, nz: 1, cell: L }), undefined, "one cell more");
  assert.throws(() => w.setSubsteps(9), (e) => e.name === "WorkRefusal" && /73728/.test(e.message));
  w.setSubsteps(8);
  w.step(DT);
  const full = filmWorld(9.80665);
  assert.equal(addFilm(full, { nx: 1, nz: 23, cell: L, open: true, spray: true }), 0);
  assert.equal(addFilm(full, { nx: 10, nz: 1, cell: L }), 1);
  assert.equal(addSpray(full, [0], [], o), undefined, "one cell too many before the spray");
});

test("each argument of a spray is part of the digest", () => {
  const digest = (o = {}, sources = [0], targets = [2]) => {
    const w = filmWorld(9.80665);
    for (const ox of [0, 0.25]) tap(w, { ox, top: 0.5, rain: 100 });
    for (const oz of [-0.5, 0]) addFilm(w, { nx: 3, nz: 2, cell: L, oz, spray: true });
    assert.equal(addSpray(w, sources, targets, o), 4);
    for (let n = 0; n < 2; n++) w.step(DT);
    return Array.from(w.stateDigest()).join();
  };
  const base = digest();
  assert.equal(digest(), base);
  const others = [{ d: 0 }, { d: 0.003 }, { floor: -0.9 }];
  for (const corner of ["min", "max"]) for (let i = 0; i < 3; i++) others.push({ [corner]: SPRAY[corner].with(i, SPRAY[corner][i] * 1.25) });
  const all = [base, ...others.map((o) => digest(o)), digest({}, [1]), digest({}, [0, 1]), digest({}, [0], [3]), digest({}, [0], [2, 3]), digest({}, [0], [])];
  assert.equal(new Set(all).size, all.length);
});

// ---- a car on the surface of a static collider (addVehicle)

const PULL = 9.81;
// the units of work of a wheel in a substep, what a height field adds to it, and of a step of its ray
const [WHEEL_WORK, FIELD_WORK, PROBE_WORK] = [1670, 300, 2];
const MASS = 1000;
// front axle 1.2 m before the centre of mass, rear axle 1.2 m behind it, 0.8 m to each side
const CAR = {
  ground: 0, a: 1.2, b: 1.2, half: 0.8, hang: 0.2, radius: 0.3, rest: 0.3, spring: 50000, damping: 4500, lock: 0.5,
  gears: [12, 7, -10], torque: 100, rpm: 7000, front: 1e5, rear: 1e5, hand: 1e5, roll: 0, along: 80000, across: 60000, drag: 0, weather: 0,
};
const wheelsOf = (c) => [[-c.half, c.a], [c.half, c.a], [-c.half, -c.b], [c.half, -c.b]]
  .flatMap(([x, z]) => [x, -c.hang, z, c.radius, c.rest, c.spring, c.damping, z > 0 ? c.lock : 0, z < 0 ? 1 : 0]);
function addCar(w, body, o = {}) {
  const c = { ...CAR, ...o };
  return w.addVehicle(body, c.ground, Float64Array.from(c.wheels ?? wheelsOf(c)), Float64Array.from(c.gears), c.torque, c.rpm, c.front, c.rear, c.hand, c.roll, c.along, c.across, c.drag, c.weather);
}
// the height of the centre of mass over the road: each spring carries a quarter of the weight
const RIDE = CAR.hang + CAR.radius + CAR.rest * (1 - (MASS * PULL) / (4 * CAR.spring));
// no damping of the world's own, gravity 9.81
function carWorld(substeps = 8, ground = (w) => w.addStaticPlane(0, 1, 0, 0)) {
  const w = new WasmPhysicsWorld();
  w.setGravity(0, -PULL, 0);
  w.setSubsteps(substeps);
  assert.equal(ground(w), 0);
  return w;
}
function carBody(w, x = 0, y = RIDE, z = 0, speed = 0) {
  const body = w.addDynamicBody(x, y, z, MASS);
  assert.equal(w.setBodyInertia(body, 1500, 1800, 500), true);
  w.setVelocity(body, 0, 0, speed);
  return body;
}
const stateOf = (w, car) => {
  const [rpm, gear, ...rest] = w.vehicleState(car);
  assert.equal(rest.length % 8, 0);
  const wheels = Array.from({ length: rest.length / 8 }, (_, i) => {
    const [touching, pressed, load, steer, spin, turned, along, across] = rest.slice(8 * i, 8 * i + 8);
    return { touching, pressed, load, steer, spin, turned, along, across };
  });
  return { rpm, gear, wheels };
};
const yawOf = (w, body) => {
  const [x, y, z, q] = w.getRotations().slice(4 * body, 4 * body + 4);
  return Math.atan2(2 * (q * y + x * z), 1 - 2 * (x * x + y * y));
};

// oracle: k c = M g / 4 on each wheel, so the car stands at RIDE and does not move
test("a car stands on its springs", () => {
  for (const n of [1, 8]) {
    const w = carWorld(n);
    const body = carBody(w, 3, RIDE + 0.05, -2);
    assert.equal(addCar(w, body), 0);
    for (let i = 0; i < 300; i++) w.step(DT);
    const [x, y, z] = pos(w, body);
    assert.ok(Math.abs(y - RIDE) < 1e-6 && Math.abs(x - 3) < 1e-6 && Math.abs(z + 2) < 1e-6, `${x}, ${y}, ${z}`);
    const s = stateOf(w, 0);
    assert.deepEqual([s.rpm, s.gear, s.wheels.length], [800, 0, 4]);
    for (const t of s.wheels) {
      assert.equal(t.touching, 1);
      assert.ok(Math.abs(t.load - (MASS * PULL) / 4) < 0.01, `load ${t.load}`);
      assert.ok(Math.abs(t.pressed - (MASS * PULL) / 4 / CAR.spring) < 1e-6, `pressed ${t.pressed}`);
    }
  }
});

// oracle: the steady yaw rate of the linear bicycle model, v d / (L + K v^2) with
// K = M (b - a) / (L 2 C) for equal tyres. The older resident gives 0 here, forces of the wrong
// size a fifth. 2 %: 1 % from the model's small angles, 1 % from the outer and inner wheels of a
// geometry that turns them apart
test("a steered car turns at the rate of the bicycle model, to both sides", () => {
  const [a, b, d] = [1.0, 1.4, 0.01];
  const K = (MASS * (b - a)) / (2.4 * 2 * CAR.across);
  let compared = 0;
  for (const n of [1, 8]) {
    for (const v0 of [5, 15]) {
      for (const side of [1, -1]) {
        const w = carWorld(n);
        const body = carBody(w, 0, RIDE, 0, v0);
        // neutral: a gear of 0 turns, so the engine does not brake
        assert.equal(addCar(w, body, { a, b, gears: [0] }), 0);
        assert.equal(w.driveVehicle(0, 0, 0, 0, (side * d) / CAR.lock, 0), true);
        for (let i = 0; i < 180; i++) w.step(DT);
        const from = yawOf(w, body);
        const [vx, , vz] = vel(w, body);
        for (let i = 0; i < 30; i++) w.step(DT);
        const rate = (yawOf(w, body) - from) / (30 * DT);
        const v = Math.hypot(vx, vz);
        const want = (side * v * d) / (2.4 + K * v * v);
        assert.ok(Math.abs(rate / want - 1) < 0.02, `${n} substeps, ${v} m/s: ${rate} for ${want}`);
        // towards the body's x axis
        assert.equal(Math.sign(pos(w, body)[0]), side);
        compared++;
      }
    }
  }
  assert.equal(compared, 8);
});

// oracle: all wheels locked, the road takes mu_k g with 0.9 for a sliding tyre along the car, times
// the weather's share, so the way is v^2 / (2 mu g). One frame of travel as the bound
test("locked wheels stop the car after v^2 / (2 mu g), longer on a wet road, snow and ice", () => {
  const v = 10;
  [1, 0.7, 0.24, 0.12].forEach((share, weather) => {
    const w = carWorld();
    const body = carBody(w, 0, RIDE, 0, v);
    addCar(w, body, { weather });
    w.driveVehicle(0, 0, 1, 0, 0, 0);
    const want = (v * v) / (2 * 0.9 * share * PULL);
    for (let i = 0; i < Math.ceil(v / (0.9 * share * PULL) / DT) + 60; i++) w.step(DT);
    assert.ok(Math.abs(pos(w, body)[2] - want) < v * DT, `weather ${weather}: ${pos(w, body)[2]} for ${want}`);
    assert.ok(Math.abs(vel(w, body)[2]) < 1e-3, `still at ${vel(w, body)[2]}`);
  });
});

// oracle: the locked rear wheels carry N = M (g a - A h) / L and slide on mu N, the rolling front
// ones carry the rest and roll on 0.012 of it; together they slow the mass and the two turning
// front wheels by A
test("the handbrake holds the rear wheels only", () => {
  const w = carWorld();
  const body = carBody(w, 0, RIDE, 0, 15);
  addCar(w, body, { gears: [0] });
  w.driveVehicle(0, 0, 0, 1, 0, 0);
  for (let i = 0; i < 60; i++) w.step(DT);
  const before = vel(w, body)[2];
  for (let i = 0; i < 30; i++) w.step(DT);
  const s = stateOf(w, 0).wheels;
  assert.ok(s[0].spin > 10 && s[1].spin > 10, "the front wheels roll");
  assert.deepEqual([s[2].spin, s[3].spin], [0, 0]);
  const more = 0.9 - 0.012;
  const want = (MASS * PULL * (0.012 + (more * CAR.a) / 2.4)) / (MASS + (2 * 1.2) / CAR.radius ** 2 + (more * MASS * RIDE) / 2.4);
  const got = (before - vel(w, body)[2]) / (30 * DT);
  assert.ok(Math.abs(got / want - 1) < 0.02, `${got} for ${want}`);
});

// oracle: T R / r pushes the mass and the four spinning wheels (1.2 kg m^2 each), less the rolling
// resistance 0.012 M g. The slip of the tyre at this force is 0.025 along its 160 kN, so 3 %
test("the engine pushes the car through its gear, and backwards in reverse", () => {
  const heavy = MASS + (4 * 1.2) / CAR.radius ** 2;
  for (const gear of [0, 1, 2]) {
    const w = carWorld();
    const body = carBody(w);
    addCar(w, body);
    assert.equal(w.driveVehicle(0, 1, 0, 0, 0, gear), true);
    for (let i = 0; i < 30; i++) w.step(DT);
    const before = vel(w, body)[2];
    for (let i = 0; i < 60; i++) w.step(DT);
    const push = (CAR.torque * CAR.gears[gear]) / CAR.radius;
    const want = (push - Math.sign(push) * 0.012 * MASS * PULL) / heavy;
    const got = vel(w, body)[2] - before;
    assert.ok(Math.abs(got / want - 1) < 0.03, `gear ${gear}: ${got} for ${want}`);
    const s = stateOf(w, 0);
    assert.equal(s.gear, gear);
    // the engine turns with the rear wheels, but not under idle
    const rpm = (Math.abs(s.wheels[2].spin * CAR.gears[gear]) * 60) / (2 * Math.PI);
    assert.ok(Math.abs(s.rpm - Math.max(800, rpm)) < 0.05 * s.rpm, `${s.rpm} rpm for ${rpm}`);
  }
});

// oracle: half the density of air times the drag area times v^2, against the same car without it
test("the air slows the car by its drag area", () => {
  const run = (drag) => {
    const w = carWorld();
    const body = carBody(w, 0, RIDE, 0, 30);
    addCar(w, body, { drag, gears: [0] });
    for (let i = 0; i < 60; i++) w.step(DT);
    return vel(w, body)[2];
  };
  const [with_, without] = [run(2), run(0)];
  const heavy = MASS + (4 * 1.2) / CAR.radius ** 2;
  const mean = (30 + with_) / 2;
  const want = (0.5 * 1.225 * 2 * mean * mean) / heavy;
  assert.ok(Math.abs((without - with_) / want - 1) < 0.05, `${without - with_} for ${want}`);
});

// oracle: a box of a x b x c has M / 12 (b^2 + c^2) about a. A pair of pushes J at distance r
// gives a spin of 2 J r / I, read here from the turning of a free body held by nothing
test("a body turns by the moments it is given", () => {
  const w = new WasmPhysicsWorld();
  w.setGravity(0, 0, 0);
  const free = w.addDynamicBody(0, 0, 0, 10);
  const wall = w.addStaticBody(0, 0, 0);
  const still = Array.from(w.snapshotWorld());
  for (const m of [[0, 1, 1], [1, -1, 1], [1, 1, NaN], [Infinity, 1, 1], [9e-7, 1, 1], [1, 1.1e12, 1]]) assert.equal(w.setBodyInertia(free, ...m), false, `${m}`);
  assert.deepEqual([w.setBodyInertia(wall, 1, 1, 1), w.setBodyInertia(99, 1, 1, 1)], [false, false]);
  assert.deepEqual(Array.from(w.snapshotWorld()), still);
  for (const m of [[1e-6, 1, 1], [1, 1, 1e12]]) assert.equal(w.setBodyInertia(free, ...m), true);
  // the car's own answer to its moments: a torque step of the same steering, twice the yaw moment
  const first = (yaw) => {
    const c = carWorld(1);
    const body = c.addDynamicBody(0, RIDE, 0, MASS);
    assert.equal(c.setBodyInertia(body, 1500, yaw, 500), true);
    c.setVelocity(body, 0, 0, 15);
    addCar(c, body, { gears: [0] });
    c.driveVehicle(0, 0, 0, 0, 0.001, 0);
    c.step(1 / 1000);
    return yawOf(c, body);
  };
  const ratio = first(1800) / first(3600);
  assert.ok(Math.abs(ratio - 2) < 0.02, `${ratio}`);
});

// oracle: a field of equal heights is the plane at that height; where it ends there is no road
test("a height field is a road, and it ends at its edge", () => {
  const h = 2;
  const field = (w) => w.addStaticHeightField(new Float64Array(21 * 21).fill(h), 21, 21, 1, -10, 0, -10);
  const drive = (ground) => {
    const w = carWorld(8, ground);
    const body = carBody(w, 0, RIDE + h, -5, 8);
    assert.equal(addCar(w, body), 0);
    w.driveVehicle(0, 0.3, 0, 0, 0.02, 0);
    for (let i = 0; i < 60; i++) w.step(DT);
    return { w, body };
  };
  const [f, p] = [drive(field), drive((w) => w.addStaticPlane(0, 1, 0, h))];
  pos(f.w, f.body).forEach((x, i) => assert.ok(Math.abs(x - pos(p.w, p.body)[i]) < 1e-9, `${x}`));
  for (let i = 0; i < 180; i++) for (const o of [f, p]) o.w.step(DT);
  assert.ok(pos(f.w, f.body)[1] < h - 1, `fell to ${pos(f.w, f.body)[1]}`);
  assert.ok(Math.abs(pos(p.w, p.body)[1] - RIDE - h) < 0.05);
  assert.deepEqual(stateOf(f.w, 0).wheels.map((t) => t.touching), [0, 0, 0, 0]);
});

// two cars, one on a hill of heights and one on the plane, driven differently. 4 substeps: with 8 the
// two are past the budget of the residents
function traffic() {
  const w = carWorld(4);
  const heights = Float64Array.from({ length: 30 * 30 }, (_, i) => 0.01 * ((i * 7) % 5));
  assert.equal(w.addStaticHeightField(heights, 30, 30, 2, 100, 0, -20), 1);
  const [near, far] = [carBody(w, 0, RIDE, 0, 12), carBody(w, 130, RIDE + 0.02, 0, 6)];
  const cars = [addCar(w, near, { b: 1.3, roll: 5000, drag: 0.66 }), addCar(w, far, { ground: 1, weather: 1 })];
  assert.deepEqual(cars, [0, 1]);
  let step = 0;
  const run = (n) => {
    for (let k = 0; k < n; k++, step++) {
      if (step % 20 === 0) {
        const u = step / 20;
        assert.ok(w.driveVehicle(0, (u % 3) / 4, u % 4 === 3 ? 1 : 0, 0, ((u % 5) - 2) / 8, u % 2));
        assert.ok(w.driveVehicle(1, 0.5, 0, u % 5 === 4 ? 0.5 : 0, ((u % 3) - 1) / 4, 0));
      }
      w.step(DT);
    }
  };
  return { w, run };
}

test("a drive rewinds to the same bits, in its own world and in a fresh one", () => {
  const { w, run } = traffic();
  run(70); // the brakes are on, the driver was set 10 steps ago
  const blob = w.snapshotWorld();
  const reads = (o) => [0, 1].map((i) => Array.from(o.vehicleState(i)));
  const saved = reads(w);
  assert.ok(saved[0].slice(2).some((x) => x !== 0));
  for (let n = 0; n < 60; n++) w.step(DT);
  const [end, last] = [Array.from(w.snapshotWorld()), reads(w)];
  const other = traffic();
  other.run(3);
  for (const o of [w, other.w]) {
    o.restoreWorld(blob);
    assert.deepEqual(reads(o), saved);
    for (let n = 0; n < 60; n++) o.step(DT);
    assert.deepEqual(Array.from(o.snapshotWorld()), end);
    assert.deepEqual(reads(o), last);
  }
});

test("a world with another car, road or driver is another world", () => {
  const digest = (o = {}, ground = undefined, drive = undefined) => {
    const w = carWorld(8, ground);
    const body = carBody(w);
    if (o !== null) assert.equal(addCar(w, body, o), 0);
    if (drive) assert.equal(w.driveVehicle(0, ...drive), true);
    return Buffer.from(w.stateDigest()).toString("hex");
  };
  const wheel = (i, by) => ({ wheels: wheelsOf(CAR).with(i, by) });
  const all = [
    digest(), digest(null), digest({}, (w) => w.addStaticPlane(0, 1, 0, 0.001)),
    ...[{ gears: [12, 7] }, { gears: [12, 7.5, -10] }, { torque: 101 }, { rpm: 7001 }, { front: 9e4 }, { rear: 9e4 }, { hand: 9e4 }, { roll: 1 }, { along: 80001 }, { across: 60001 }, { drag: 0.1 }, { weather: 1 }, { weather: 2 }, { weather: 3 }].map((o) => digest(o)),
    ...[[0, -0.81], [1, -0.21], [2, 1.21], [3, 0.31], [4, 0.31], [5, 50001], [6, 4501], [7, 0.51], [8, 1]].map(([i, by]) => digest(wheel(i, by))),
    ...[[0.5, 0, 0, 0, 0], [0, 0.5, 0, 0, 0], [0, 0, 0.5, 0, 0], [0, 0, 0, 0.5, 0], [0, 0, 0, 0, 1]].map((d) => digest({}, undefined, d)),
  ];
  assert.equal(all.length, 31);
  assert.equal(new Set(all).size, all.length);
  assert.equal(digest(), all[0]);
});

// golden (changed on purpose only, with its twin two_cars_end_on_the_pinned_digest in
// src/binding_api.rs): the scene after 90 steps ends on these bytes in WebAssembly as natively
test("the traffic's digest is the golden the native platforms compute", () => {
  const { w, run } = traffic();
  run(90);
  for (const i of [0, 1]) assert.ok(stateOf(w, i).wheels.every((t) => t.touching === 1));
  assert.equal(Buffer.from(w.stateDigest()).toString("hex"), "dd88f8eef11c892aee66809ceea1d0ca0bc5a95178ed8e3d0d5c1442cb7122d3");
});

test("a car's arguments are checked and nothing is added on a refusal", () => {
  const w = carWorld(4);
  assert.equal(w.addStaticTriMesh(new Float64Array([0, 0, 0, 0, 0, 1, 1, 0, 0]), new Uint32Array([0, 1, 2])), 1);
  assert.equal(w.addStaticPlane(0, -1, 0, 0), 2);
  const [body, driven] = [carBody(w), carBody(w, 10)];
  const wall = w.addStaticBody(0, 0, 0);
  const [light, heavy] = [w.addDynamicBody(0, 5, 0, 0.99), w.addDynamicBody(0, 5, 0, 1.01e6)];
  const thin = w.addDynamicBody(0, 5, 0, MASS);
  assert.equal(w.setBodyInertia(thin, 1, 0.00099, 1), true);
  const fast = w.addDynamicBody(0, 5, 0, MASS);
  w.setVelocity(fast, 0, 0, 1001);
  const out = w.addDynamicBody(1e6 + 1, 5, 0, MASS);
  assert.equal(addCar(w, driven), 0);
  const before = Array.from(w.snapshotWorld());
  for (const [why, b] of Object.entries({ driven, wall, light, heavy, thin, fast, out, none: 99 })) assert.equal(addCar(w, b), undefined, why);
  const good = wheelsOf(CAR);
  const bad = [
    { ground: 1 }, { ground: 2 }, { ground: 3 }, { weather: 4 }, { gears: [] }, { gears: new Array(17).fill(1) }, { gears: [101] }, { gears: [NaN] },
    // 7000 rpm through 0.01 turns the rim at 22 km/s
    { gears: [0.01] },
    { wheels: [] }, { wheels: good.slice(1) }, { wheels: new Array(33).fill(good.slice(0, 9)).flat() },
    { torque: -1 }, { torque: 1.01e6 }, { rpm: 799 }, { rpm: 1.01e6 }, { drag: -0.1 }, { drag: 1001 },
    ...["front", "rear", "hand"].flatMap((k) => [{ [k]: -1 }, { [k]: 1.01e6 }]),
    ...["roll", "along", "across"].flatMap((k) => [{ [k]: -1 }, { [k]: 1.01e7 }]),
    ...["torque", "rpm", "front", "rear", "hand", "roll", "along", "across", "drag"].flatMap((k) => [{ [k]: NaN }, { [k]: Infinity }]),
    ...[[0, 21], [1, -21], [2, 21], [3, 0], [3, 21], [4, 0], [4, 21], [5, -1], [5, 1.01e7], [6, -1], [6, 1.01e6], [7, 1.51], [8, 2], [8, 0.5]].map(([i, v]) => ({ wheels: good.with(i, v) })),
    ...good.slice(0, 9).flatMap((_, i) => [NaN, Infinity].map((v) => ({ wheels: good.with(i, v) }))),
    // each within its own limits, together a force past what the numbers hold
    { spring: 1e7, damping: 1e6, along: 1e7, across: 1e7, torque: 1e6, gears: [100], rpm: 8000, radius: 20 },
  ];
  for (const o of bad) assert.equal(addCar(w, body, o), undefined, JSON.stringify(o).slice(0, 120));
  // the driver: only a car, only values in range, only a gear it has
  for (const d of [[-0.1, 0, 0, 0, 0], [1.1, 0, 0, 0, 0], [0, 1.1, 0, 0, 0], [0, 0, NaN, 0, 0], [0, 0, 0, 1.01, 0], [0, 0, 0, -1.01, 0], [0, 0, 0, 0, 3]]) assert.equal(w.driveVehicle(0, ...d), false, `${d}`);
  assert.deepEqual([w.driveVehicle(1, 0, 0, 0, 0, 0), w.vehicleState(1)], [false, undefined]);
  assert.deepEqual(Array.from(w.snapshotWorld()), before);
  assert.equal(addCar(w, body), 1);
  // the ends of the ranges are taken: each in a world of its own
  for (const o of [{ gears: [100, -100, 0], rpm: 6000 }, { rpm: 800 }, { drag: 1000 }, { lock: 1.5 }, { roll: 1e7 }, { front: 1e6 }]) {
    const fresh = carWorld();
    assert.equal(addCar(fresh, carBody(fresh), o), 0, JSON.stringify(o));
  }
});

// oracle: the closed count, WHEEL_WORK a wheel and substep, on a field FIELD_WORK more and a march of
// 4 (suspension + radius) / spacing steps and one more, PROBE_WORK each
test("cars share the budget of the other residents", () => {
  const w = carWorld(1);
  const wheels = (n) => ({ wheels: new Array(n).fill(wheelsOf(CAR).slice(0, 9)).flat() });
  const most = Math.floor(65536 / (WHEEL_WORK * 8));
  const at8 = carWorld(8);
  assert.equal(addCar(at8, carBody(at8), wheels(most)), 0);
  assert.equal(addCar(at8, carBody(at8, 9), wheels(1)), undefined);
  const last = Math.floor(65536 / (WHEEL_WORK * most));
  at8.setSubsteps(last);
  assert.throws(() => at8.setSubsteps(last + 1), (e) => e.name === "WorkRefusal");
  at8.setSubsteps(4);
  assert.equal(addCar(at8, 1, wheels(1)), 1);
  const spacing = 0.01;
  const steps = Math.floor((4 * 0.6) / spacing) + 1;
  assert.equal(w.addStaticHeightField(new Float64Array(100 * 100), 100, 100, spacing, 0, 0, 0), 1);
  const fits = Math.floor(65536 / (8 * (WHEEL_WORK + FIELD_WORK + steps * PROBE_WORK)));
  const field = (n) => {
    const o = carWorld(8);
    o.addStaticHeightField(new Float64Array(100 * 100), 100, 100, spacing, 0, 0, 0);
    return addCar(o, carBody(o), { ...wheels(n), ground: 1 });
  };
  assert.deepEqual([field(fits), field(fits + 1)], [0, undefined]);
});

test("a car that leaves its range takes the step back", () => {
  const w = carWorld();
  const body = carBody(w);
  const car = addCar(w, body);
  for (let i = 0; i < 10; i++) w.step(DT);
  w.setVelocity(body, 0, 0, 1001);
  const before = Array.from(w.snapshotWorld());
  assert.throws(() => w.step(DT), (e) => e.name === "StepError" && e.message.includes("(world written: false)"));
  assert.deepEqual(Array.from(w.snapshotWorld()), before);
  w.setVelocity(body, 0, 0, 10);
  w.step(DT);
  assert.equal(stateOf(w, car).wheels.length, 4);
});

test("a car keeps its road when the collider is removed", () => {
  const w = carWorld();
  const body = carBody(w);
  addCar(w, body);
  const ball = w.addDynamicBody(20, 0.5, 0, 1);
  assert.equal(w.removeStaticCollider(0), true);
  for (let i = 0; i < 120; i++) w.step(DT);
  assert.ok(Math.abs(pos(w, body)[1] - RIDE) < 1e-3);
  assert.ok(pos(w, ball)[1] < -10);
});

// ---- waves on a flat field (addWaveField)

// the units of work of WAVE_PARTS steps of tau, of a cell and of a driven node
const [WAVE_CELL_WORK, WAVE_NODE_WORK, WAVE_PARTS] = [51, 18, 64];
// cells of 1 m, 120 m/s: a step of tau lasts 1/240 s, four go into a frame
const TAU = 1 / 240;
const POND = { nx: 24, nz: 24, cell: 1, speed: 120, openX: false, openZ: false, eps: [], sigma: [], sources: [] };
function addWave(w, o = {}) {
  const c = { ...POND, ...o };
  return w.addWaveField(c.nx, c.nz, c.cell, c.speed, c.openX, c.openZ, Float64Array.from(c.eps), Float64Array.from(c.sigma), Float64Array.from(c.sources));
}
const waveWork = (nx, nz, nodes, steps) => Math.ceil((steps * (nx * nz * WAVE_CELL_WORK + nodes * WAVE_NODE_WORK)) / WAVE_PARTS);

// oracle: the outgoing wave of a point source in the plane, (k / 4) H0(k r) for a current of 1 (cell and
// speed 1), H0 from its series for large arguments (Abramowitz and Stegun 9.2.28 to 9.2.31) with the next
// term below 1e-3 here. The phase between two points is compared with the wave number of the lattice,
// sin(k / 2) = 2 sin(pi / P / 2) for steps of half a cell
test("a point source sends the round wave of the plane", () => {
  const P = 20; // steps of tau in a period: 10 cells a wave
  const [n, c] = [96, 48];
  const w = new WasmPhysicsWorld();
  assert.equal(addWave(w, { nx: n, nz: n, openX: true, openZ: true, sources: [c, c, 0, 1, 1, P * TAU] }), 0);
  for (let i = 0; i < 100; i++) w.step(DT);
  const taken = w.waveState(0)[0];
  assert.ok(Math.abs(taken - 400) <= 1, `${taken}`);
  // five samples a period, four steps apart: the sums below pick out the one sine there is
  const seen = Array.from({ length: 5 }, () => {
    w.step(DT);
    return { t: w.waveState(0)[0], f: w.waveField(0) };
  });
  seen.slice(1).forEach((s, i) => assert.equal(s.t - seen[i].t, 4));
  const at = (x, z) => {
    let [re, im] = [0, 0];
    for (const { t, f } of seen) {
      const e = f[x + (n + 1) * z];
      re += (2 / 5) * e * Math.cos((2 * Math.PI * t) / P);
      im += (2 / 5) * e * Math.sin((2 * Math.PI * t) / P);
    }
    return { size: Math.hypot(re, im), angle: Math.atan2(im, re) };
  };
  const hankel = (x) => {
    const [p, q] = [1 - 9 / (128 * x * x), -1 / (8 * x) + 75 / (1024 * x ** 3)];
    return { size: Math.sqrt(2 / (Math.PI * x)) * Math.hypot(p, q), angle: x + Math.atan2(q, p) };
  };
  const plane = (2 * Math.PI) / 10;
  const lattice = 2 * Math.asin(2 * Math.sin(Math.PI / P));
  for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
    const [near, far] = [at(c + 12 * dx, c + 12 * dz), at(c + 28 * dx, c + 28 * dz)];
    for (const [r, s] of [[12, near], [28, far]]) {
      const ratio = s.size / ((plane / 4) * hankel(plane * r).size);
      assert.ok(Math.abs(ratio - 1) < 0.04, `at ${r}: ${ratio}`);
    }
    const turned = far.angle - near.angle;
    const due = hankel(lattice * 28).angle - hankel(lattice * 12).angle;
    const off = turned - due - 2 * Math.PI * Math.round((turned - due) / (2 * Math.PI));
    assert.ok(Math.abs(off) < 0.05, `${off}`);
  }
});

// oracle: between metal walls W apart a wave of period P steps runs only when it is shorter than twice W
// (lowest mode, sin(pi / P) >= sin(pi / 2 / W) / 2): in glass of permittivity e that wave is sqrt(e) times
// shorter. Below that it dies out over 1 / sqrt((pi / W)^2 - e (2 pi / wave)^2) cells
test("glass lets through a wave the empty channel stops, and metal stops it again", () => {
  const [nx, nz, P] = [80, 24, 128]; // 64 cells a wave, 32 in glass of 4, twice the width is 48
  const run = (eps, wall) => {
    const w = new WasmPhysicsWorld();
    const list = (v, from, to) => Array.from({ length: nx * nz }, (_, i) => (i % nx >= from && i % nx < to ? v : 0));
    const o = { nx, nz, openX: true, sources: [16, 1, 1, nz - 1, 1, P * TAU] };
    o.eps = list(eps - 1, 10, nx - 10).map((e) => 1 + e);
    if (wall) o.sigma = list(1000, 40, 46);
    assert.equal(addWave(w, o), 0);
    for (let i = 0; i < 128; i++) w.step(DT);
    let most = 0;
    for (let i = 0; i < 32; i++) {
      w.step(DT);
      const f = w.waveField(0);
      most = Math.max(most, Math.abs(f[64 + (nx + 1) * (nz / 2)]));
    }
    return most;
  };
  const [glass, empty, metal] = [run(4, false), run(1, false), run(4, true)];
  // 48 cells of dying out
  const dies = Math.exp(-48 * Math.sqrt((Math.PI / nz) ** 2 - ((2 * Math.PI) / 64) ** 2));
  assert.ok(glass > 0.1, `${glass}`);
  assert.ok(empty > 0 && empty < 10 * dies * glass, `${empty} of ${glass}, dies ${dies}`);
  assert.ok(metal < 1e-3 * glass, `${metal} of ${glass}`);
});

// glass behind a slit in metal, two sources, one side pair open
function harbour() {
  const [nx, nz] = [48, 40];
  const w = new WasmPhysicsWorld();
  const cells = (value, pick, rest) => Array.from({ length: nx * nz }, (_, i) => (pick(i % nx, Math.floor(i / nx)) ? value : rest));
  const o = {
    nx, nz, cell: 0.5, speed: 60, openX: true,
    eps: cells(2.25, (x, z) => x >= 24 && x < 34 && z >= 12 && z < 28, 1),
    sigma: cells(1000, (x, z) => x === 20 && (z < 16 || z >= 24), 0),
    sources: [12, 1, 1, 39, 0.5, 0.125, 30, 20, 0, 5, -0.25, 0.15],
  };
  assert.equal(addWave(w, o), 0);
  let step = 0;
  const run = (n) => {
    for (let k = 0; k < n; k++, step++) {
      if (step % 20 === 10) assert.equal(w.driveWave(0, (step / 10) % 4 === 1 ? 0 : 1, (step % 3) / 4 - 0.25, 0.125 + (step % 7) / 32), true);
      w.step(DT);
    }
  };
  return { w, run };
}

test("a harbour of waves rewinds to the same bits, in its own world and in a fresh one", () => {
  const { w, run } = harbour();
  run(55); // a source still runs to its new amplitude
  const blob = w.snapshotWorld();
  const reads = (o) => [Array.from(o.waveField(0)), Array.from(o.waveState(0))];
  const saved = reads(w);
  assert.equal(saved[0].length, 49 * 41);
  assert.ok(saved[0].filter((e) => Math.abs(e) > 1e-3).length > 500);
  for (let n = 0; n < 40; n++) w.step(DT);
  const [end, last] = [Array.from(w.snapshotWorld()), reads(w)];
  const other = harbour();
  other.run(3);
  for (const o of [w, other.w]) {
    o.restoreWorld(blob);
    assert.deepEqual(reads(o), saved);
    for (let n = 0; n < 40; n++) o.step(DT);
    assert.deepEqual(Array.from(o.snapshotWorld()), end);
    assert.deepEqual(reads(o), last);
  }
});

// golden (changed on purpose only, with its twin a_harbour_ends_on_the_pinned_digest in
// src/binding_api.rs): the scene after 90 steps ends on these bytes in WebAssembly as natively
test("the harbour's digest is the golden the native platforms compute", () => {
  const { w, run } = harbour();
  run(90);
  assert.equal(Buffer.from(w.stateDigest()).toString("hex"), "2b451da011d8628308d5f14d8016802b3260ce7a331e978f23c7f8bddde17ba7");
});

test("a world with another wave field is another world, and takes no snapshot of this one", () => {
  const n = 24 * 24;
  const one = (at, v, rest) => new Array(n).fill(rest).with(at, v);
  const base = { sources: [5, 6, 0, 4, 0.5, 0.2] };
  const make = (o = {}, act = () => {}) => {
    const w = new WasmPhysicsWorld();
    if (o !== null) assert.equal(addWave(w, { ...base, ...o }), 0, JSON.stringify(o).slice(0, 80));
    act(w);
    w.step(DT);
    return w;
  };
  const source = (i, v) => ({ sources: base.sources.with(i, v) });
  // laid out otherwise: another digest, and the snapshot is refused
  const laid = [{ nx: 25 }, { nz: 25 }, { cell: 1.5 }, { speed: 121 }, { openX: true, ...source(0, 11), }, { eps: one(30, 1.5, 1) }, { eps: one(31, 1.5, 1) }, { sigma: one(30, 1, 0) }, source(0, 6), source(1, 7), source(2, 1), source(3, 5), { sources: [] }, { sources: [...base.sources, 9, 9, 0, 1, 0, 0.2] }];
  // driven otherwise: another digest
  const driven = [source(4, 0.25), source(5, 0.25)];
  const acts = [(w) => w.driveWave(0, 0, -0.3, 0.2), (w) => w.driveWave(0, 0, 0.5, 0.3)].map((f) => (w) => assert.equal(f(w), true));
  const digest = (w) => Buffer.from(w.stateDigest()).toString("hex");
  const all = [digest(make()), digest(make(null)), ...[...laid, ...driven].map((o) => digest(make(o))), ...acts.map((a) => digest(make({}, a)))];
  assert.equal(all.length, 20);
  assert.equal(new Set(all).size, all.length);
  assert.equal(digest(make()), all[0]);
  const blob = make().snapshotWorld();
  for (const o of laid) {
    const w = make(o);
    const before = Array.from(w.snapshotWorld());
    assert.throws(() => w.restoreWorld(blob), undefined, JSON.stringify(o).slice(0, 80));
    assert.deepEqual(Array.from(w.snapshotWorld()), before);
  }
});

test("a wave field's arguments are checked and nothing is added on a refusal", () => {
  const n = 24 * 24;
  const one = (at, v, rest) => new Array(n).fill(rest).with(at, v);
  const w = new WasmPhysicsWorld();
  const src = [5, 6, 0, 4, 0.5, 0.2];
  assert.equal(addWave(w, { sources: src }), 0);
  const before = Array.from(w.snapshotWorld());
  const open = { nx: 30, nz: 30, openX: true };
  const cells = (x, z, v, rest) => new Array(900).fill(rest).with(x + 30 * z, v);
  const bad = [
    { nx: 23 }, { nz: 23 }, { nx: 4097 }, { nx: 65536, nz: 65536 }, { nx: 2 ** 31, nz: 2 },
    ...["cell", "speed"].flatMap((k) => [0, -1, NaN, Infinity].map((v) => ({ [k]: v }))),
    { speed: 0.49 }, { speed: 2 ** 20 },
    { eps: new Array(n - 1).fill(1) }, { eps: new Array(n + 1).fill(1) }, { sigma: [0] },
    ...[0.99, 16.01, NaN, Infinity].map((v) => ({ eps: one(77, v, 1) })),
    ...[-0.01, 1000.1, NaN, Infinity].map((v) => ({ sigma: one(77, v, 0) })),
    { ...open, eps: cells(9, 15, 2, 1) }, { ...open, sigma: cells(20, 15, 1, 0) },
    { sources: src.slice(1) }, { sources: new Array(9).fill(src).flat() },
    ...[[0, 0], [0, 21], [0, 5.5], [0, -1], [1, 0], [1, 24], [2, 2], [2, 0.5], [3, 0], [3, 20], [3, 1.5], [4, 1.01], [4, -1.01], [5, 15.9 * TAU], [5, 0], [5, -1], [5, 4370]].map(([i, v]) => ({ sources: src.with(i, v) })),
    ...src.flatMap((_, i) => [NaN, Infinity].map((v) => ({ sources: src.with(i, v) }))),
    // in glass of 4 the shortest period is 32 tau
    { eps: one(300, 4, 1), sources: src.with(5, 31.9 * TAU) },
    { ...open, sources: src.with(0, 9) }, { ...open, sources: src.with(0, 18) },
  ];
  for (const o of bad) assert.equal(addWave(w, o), undefined, JSON.stringify(o).slice(0, 120));
  for (const d of [[1, 0.5, 0.2], [0, 1.01, 0.2], [0, -1.01, 0.2], [0, NaN, 0.2], [0, 0.5, 15.9 * TAU], [0, 0.5, 4370], [0, 0.5, NaN], [0, 0.5, Infinity]]) assert.equal(w.driveWave(0, ...d), false, `${d}`);
  assert.deepEqual([w.driveWave(1, 0, 0, 0.2), w.waveField(1), w.waveState(1)], [false, undefined, undefined]);
  // the same values again change nothing
  assert.equal(w.driveWave(0, 0, 0.5, 0.2), true);
  assert.deepEqual(Array.from(w.snapshotWorld()), before);
  // the ends of the ranges are taken: each in a world of its own
  for (const o of [{ eps: one(77, 16, 1) }, { sigma: one(77, 1000, 0) }, { sources: src.with(5, 16.01 * TAU) }, { sources: [1, 1, 0, 23, 1, 1] }, { sources: [23, 1, 1, 23, -1, 1] }, { ...open, sources: [10, 1, 0, 11, 1, 1] }, { ...open, eps: cells(10, 15, 2, 1) }, { cell: 1, speed: 0.5, sources: [] }]) {
    assert.equal(addWave(new WasmPhysicsWorld(), o), 0, JSON.stringify(o).slice(0, 120));
  }
});

// oracle: the closed count, floor(frame / tau) + 1 steps when it is added, and at a step the steps it takes
// oracle: 120 x 137 cells and 23 driven nodes are exactly the 65536 units in five steps of tau, 24 nodes one more
test("a plane wave across the largest square fits, and one unit over the budget does not", () => {
  const row = new WasmPhysicsWorld();
  assert.equal(addWave(row, { nx: 128, nz: 128, openX: true, sources: [14, 1, 1, 127, 1, 20 * TAU] }), 0);
  for (let i = 0; i < 60; i++) row.step(DT);
  // the same all along the wave, and it has come to the far side
  const seen = row.waveField(0);
  const at = (x, z) => seen[x + 129 * z];
  assert.ok([40, 80, 110].some((x) => Math.abs(at(x, 64)) > 0.1));
  const edge = { nx: 120, nz: 137 };
  const nodes = (n) => ({ ...edge, sources: [1, 60, 0, n, 1, 0.2] });
  assert.deepEqual([23, 24].map((n) => waveWork(120, 137, n, 5)), [65536, 65537]);
  assert.equal(addWave(new WasmPhysicsWorld(), nodes(23)), 0);
  const w = new WasmPhysicsWorld();
  const before = Array.from(w.snapshotWorld());
  assert.equal(addWave(w, nodes(24)), undefined);
  assert.deepEqual(Array.from(w.snapshotWorld()), before);
  // three steps a frame are counted as four, so both can be added; a step of the world that takes five is
  // the first too long for the one with 24
  const slow = 1 / 180;
  const taken = [23, 24].map((n) => {
    const v = new WasmPhysicsWorld();
    assert.equal(addWave(v, { ...nodes(n), speed: 90 }), 0);
    const still = Array.from(v.snapshotWorld());
    if (n === 23) v.step(5.5 * slow);
    else {
      assert.throws(() => v.step(5.5 * slow), (e) => e.name === "StepError" && e.message.includes("65537 units of work") && e.message.includes("65536") && e.message.includes("(world written: false)"));
      assert.deepEqual(Array.from(v.snapshotWorld()), still);
    }
    return v.waveState(0)[0];
  });
  assert.deepEqual(taken, [5, 0]);
});

test("waves share the budget, and a step too long for them is refused before it begins", () => {
  const w = new WasmPhysicsWorld();
  const big = { nx: 100, nz: 100, sources: [1, 50, 0, 90, 1, 0.2] };
  assert.equal(addWave(w, big), 0);
  let used = waveWork(100, 100, 90, 5);
  const small = waveWork(24, 24, 0, 5);
  let count = 1;
  assert.ok(used + 3 * small <= 65536);
  for (; used + small <= 65536; used += small) assert.equal(addWave(w), count++);
  assert.equal(addWave(w), undefined);
  // the substeps of the world do not count for them
  w.setSubsteps(200);
  w.setSubsteps(1);
  for (let i = 0; i < 30; i++) w.step(DT);
  const before = Array.from(w.snapshotWorld());
  const refused = (dt, says) => {
    assert.throws(() => w.step(dt), (e) => e.name === "StepError" && e.message.includes(says) && e.message.includes("65536") && e.message.includes("(world written: false)"));
    assert.deepEqual(Array.from(w.snapshotWorld()), before);
  };
  const steps = 7;
  const [, owed] = w.waveState(0);
  const long = (steps + 0.5) * TAU - owed;
  refused(long, `${waveWork(100, 100, 90, steps) + (count - 1) * waveWork(24, 24, 0, steps)} units of work`);
  refused(1e9, "units of work");
  refused(9e18, "units of work");
  // the page cuts it and goes on
  const taken = w.waveState(0)[0];
  for (let i = 0; i < 2; i++) w.step(long / 2);
  assert.equal(w.waveState(0)[0], taken + steps);
});

// ---- soft blocks (addSoftBlock)

const FOAM = { nx: 1, ny: 1, nz: 1, cell: 0.05, x: 0, y: 0, z: 0, young: 1e5, poisson: 0.3, density: 1000, damping: 0.005, friction: 0.5 };
function addSoft(w, o = {}) {
  const c = { ...FOAM, ...o };
  return w.addSoftBlock(c.nx, c.ny, c.nz, c.cell, c.x, c.y, c.z, c.young, c.poisson, c.density, c.damping, c.friction);
}
const corners = (w, i = 0) => {
  const list = w.softBlockPositions(i);
  return Array.from({ length: list.length / 3 }, (_, n) => Array.from(list.subarray(3 * n, 3 * n + 3)));
};

// oracle: a fall of n steps of h is g h^2 n (n + 1) / 2, sideways it goes on
test("a poked soft block flies as one and lands on the ground", () => {
  const w = new WasmPhysicsWorld();
  w.setGravity(0, -9.81, 0);
  assert.equal(addSoft(w, { nx: 2, y: 3 }), 0);
  const start = corners(w);
  assert.equal(start.length, 12);
  assert.equal(w.pokeSoftBlock(0, 0, 3, 0, 1, 2, 0, -1), 12);
  for (let n = 1; n <= 30; n++) {
    w.step(DT);
    const fall = (9.81 * DT * DT * n * (n + 1)) / 2;
    corners(w).forEach((p, i) => [2 * n * DT, -fall, -n * DT].forEach((d, c) => {
      assert.ok(Math.abs(p[c] - start[i][c] - d) < 1e-9, `step ${n}, vertex ${i}: ${p}`);
    }));
  }
  let deepest = 0;
  for (let n = 0; n < 240; n++) {
    w.step(DT);
    deepest = Math.min(deepest, ...corners(w).map((p) => p[1]));
  }
  assert.ok(deepest > -0.05 * 0.05, `${deepest}`);
  // it lies there with its shape, a little lower than its height by its weight
  const heights = corners(w).map((p) => p[1]).sort((a, b) => a - b);
  assert.ok(Math.abs(heights[0]) < 1e-6 && heights[11] > 0.049 && heights[11] < 0.1, `${heights}`);
  const lying = corners(w);
  for (let n = 0; n < 60; n++) w.step(DT);
  corners(w).forEach((p, i) => p.forEach((x, c) => assert.ok(Math.abs(x - lying[i][c]) < 1e-6)));
});

// oracle: the volume inside a closed skin, by the divergence theorem
test("the skin of a soft block is closed and faces out", () => {
  const w = new WasmPhysicsWorld();
  assert.equal(addSoft(w, { nx: 2, ny: 1, nz: 3, cell: 0.1, x: 5, y: 1, z: -4 }), 0);
  const p = corners(w);
  const skin = w.softBlockSurface(0);
  assert.equal(skin.length, 3 * 4 * (2 + 3 + 6));
  const edges = new Set();
  let volume = 0;
  for (let t = 0; t < skin.length; t += 3) {
    const [a, b, c] = skin.subarray(t, t + 3);
    for (const [m, n] of [[a, b], [b, c], [c, a]]) if (!edges.delete(`${n} ${m}`)) edges.add(`${m} ${n}`);
    const [u, v, q] = [p[a], p[b], p[c]];
    volume += (u[0] * (v[1] * q[2] - v[2] * q[1]) + u[1] * (v[2] * q[0] - v[0] * q[2]) + u[2] * (v[0] * q[1] - v[1] * q[0])) / 6;
  }
  assert.equal(edges.size, 0);
  assert.ok(Math.abs(volume - 6e-3) < 1e-12, `${volume}`);
});

// two blocks thrown at the ground and poked on the way
function cushions() {
  const w = new WasmPhysicsWorld();
  assert.equal(addSoft(w, { nx: 2, ny: 2, nz: 1, y: 0.3, young: 2e4, density: 300 }), 0);
  assert.equal(addSoft(w, { nx: 3, x: 1, y: 0.1, cell: 0.04, poisson: 0.45, damping: 0.02, friction: 0.8 }), 1);
  let step = 0;
  const run = (n) => {
    for (let k = 0; k < n; k++, step++) {
      if (step % 25 === 5) {
        const i = (step - 5) / 25 % 2;
        const [x, y, z] = corners(w, i)[step % 8];
        assert.ok(w.pokeSoftBlock(i, x, y, z, 0.045, 1.5, -2 + 2 * i, 0.75) >= 1);
      }
      w.step(DT);
    }
  };
  return { w, run };
}

test("soft blocks rewind to the same bits, in their own world and in a fresh one", () => {
  const { w, run } = cushions();
  run(40);
  const blob = w.snapshotWorld();
  const reads = (o) => [0, 1].map((i) => Array.from(o.softBlockPositions(i)));
  const saved = reads(w);
  for (let n = 0; n < 40; n++) w.step(DT);
  const [end, last] = [Array.from(w.snapshotWorld()), reads(w)];
  assert.notDeepEqual(last, saved);
  const other = cushions();
  other.run(3);
  for (const o of [w, other.w]) {
    o.restoreWorld(blob);
    assert.deepEqual(reads(o), saved);
    for (let n = 0; n < 40; n++) o.step(DT);
    assert.deepEqual(Array.from(o.snapshotWorld()), end);
    assert.deepEqual(reads(o), last);
  }
});

// golden (changed on purpose only, with its twin the_cushions_end_on_the_pinned_digest in
// src/binding_api.rs): the scene after 90 steps ends on these bytes in WebAssembly as natively
test("the cushions' digest is the golden the native platforms compute", () => {
  const { w, run } = cushions();
  run(90);
  assert.equal(Buffer.from(w.stateDigest()).toString("hex"), "f8d8d13ba6b02b4da17bab53e59376e54462c5d6f54ae22b80c8596f58d7f777");
});

test("a world with another soft block is another world, and takes no snapshot of this one", () => {
  const make = (o = {}, act = () => {}) => {
    const w = new WasmPhysicsWorld();
    if (o !== null) assert.equal(addSoft(w, { nx: 2, ...o }), 0, JSON.stringify(o));
    act(w);
    w.step(DT);
    return w;
  };
  const laid = [{ nx: 1 }, { nx: 1, ny: 2 }, { nz: 2 }, { cell: 0.06 }, { young: 1.1e5 }, { poisson: 0.2 }, { density: 900 }, { damping: 0 }, { friction: 0.4 }];
  const placed = [{ x: 1 }, { y: 1 }, { z: 1 }];
  const poke = (w) => assert.equal(w.pokeSoftBlock(0, 0, 0, 0, 0, 0, 1, 0), 1);
  const digest = (w) => Buffer.from(w.stateDigest()).toString("hex");
  const all = [digest(make()), digest(make(null)), ...[...laid, ...placed].map((o) => digest(make(o))), digest(make({}, poke))];
  assert.equal(all.length, 15);
  assert.equal(new Set(all).size, all.length);
  assert.equal(digest(make()), all[0]);
  const blob = make().snapshotWorld();
  for (const o of laid) {
    const w = make(o);
    const before = Array.from(w.snapshotWorld());
    assert.throws(() => w.restoreWorld(blob), undefined, JSON.stringify(o));
    assert.deepEqual(Array.from(w.snapshotWorld()), before);
  }
  // where it lies is state: the snapshot brings its place along
  const moved = make({ x: 1 });
  moved.restoreWorld(blob);
  assert.equal(digest(moved), all[0]);
});

test("a soft block's arguments are checked and nothing is added on a refusal", () => {
  const w = new WasmPhysicsWorld();
  assert.equal(addSoft(w), 0);
  const before = Array.from(w.snapshotWorld());
  const odd = [NaN, Infinity, -Infinity];
  const outside = {
    nx: [0, 17, 2 ** 32 - 1], ny: [0, 17], nz: [0, 17],
    cell: [0.0049, 1.01, 0, -0.05, ...odd],
    x: [-1000.1, 1000.1, ...odd], y: [-1e-6, 1000.1, ...odd], z: [-1000.1, 1000.1, ...odd],
    young: [9999, 1.01e7, 0, ...odd], poisson: [-0.01, 0.45000000000000007, ...odd], density: [9.9, 5001, ...odd],
    damping: [-1e-6, 0.10000000000000002, ...odd], friction: [-0.01, 1.01, ...odd],
  };
  assert.deepEqual(Object.keys(outside), Object.keys(FOAM));
  // the next floats above the two ends
  assert.ok(outside.poisson[1] === 0.45 + 2 ** -54 && outside.damping[1] === 0.1 + 2 ** -56);
  for (const [k, list] of Object.entries(outside)) for (const v of list) assert.equal(addSoft(w, { [k]: v }), undefined, `${k} ${v}`);
  const pokes = [[1, 0, 0, 0, 0.1, 1, 0, 0], [0, 9, 0, 0, 0.1, 1, 0, 0], [0, 0, 0, 0, -0.1, 1, 0, 0], [0, 0, 0, 0, 1001, 1, 0, 0], ...[5, 6, 7].flatMap((i) => [10.01, -10.01].map((v) => [0, 0, 0, 0, 0.1, 0, 0, 0].with(i, v))), ...[1, 2, 3, 4, 5, 6, 7].flatMap((i) => odd.map((v) => [0, 0, 0, 0, 0.1, 0, 0, 0].with(i, v)))];
  for (const p of pokes) assert.equal(w.pokeSoftBlock(...p), undefined, `${p}`);
  assert.deepEqual([w.softBlockPositions(1), w.softBlockSurface(1)], [undefined, undefined]);
  assert.deepEqual(Array.from(w.snapshotWorld()), before);
  // the ends of the ranges are taken: each in a world of its own
  const ends = { cell: [0.005, 0.5], x: [-1000, 1000], y: [0, 1000], z: [-1000, 1000], young: [1e4, 1e7], poisson: [0, 0.45], density: [10, 5000], damping: [0, 0.1], friction: [0, 1] };
  for (const [k, list] of Object.entries(ends)) for (const v of list) assert.equal(addSoft(new WasmPhysicsWorld(), { [k]: v }), 0, `${k} ${v}`);
});

// oracle: the numbers of the doc of addSoftBlock, added up here
test("soft blocks share the budget, and a step too long for them is refused before it begins", () => {
  const plate = 60166;
  const cube = 3783;
  for (const o of [{ nx: 8 }, { ny: 5, nz: 2 }, { nx: 3, nz: 3 }, { nx: 2, ny: 5, nz: 2 }, { nx: 3, ny: 2, nz: 3 }]) {
    assert.equal(addSoft(new WasmPhysicsWorld(), { young: 1e6, ...o }), undefined, JSON.stringify(o));
  }
  for (const o of [{ ny: 7 }, { nx: 4, ny: 2, nz: 2 }, { nx: 2, ny: 4, nz: 2 }, { nx: 2, ny: 2, nz: 4 }]) {
    assert.equal(addSoft(new WasmPhysicsWorld(), { young: 1e6, ...o }), 0, JSON.stringify(o));
  }
  const w = new WasmPhysicsWorld();
  assert.equal(addSoft(w, { ny: 4, nz: 2, young: 1e6 }), 0);
  assert.equal(addSoft(w, { x: 1 }), 1);
  assert.ok(plate + cube <= 65536 && plate + 2 * cube > 65536);
  assert.equal(addSoft(w, { x: 2 }), undefined);
  // one step a frame; the substeps of the world do not count for them
  w.setSubsteps(200);
  w.setSubsteps(1);
  for (let i = 0; i < 30; i++) w.step(DT);
  const before = Array.from(w.snapshotWorld());
  const places = corners(w, 1);
  for (const [dt, says] of [[2.5 * DT, `${2 * (plate + cube)} units of work`], [1e9, "units of work"], [9e18, "units of work"]]) {
    assert.throws(() => w.step(dt), (e) => e.name === "StepError" && e.message.includes(says) && e.message.includes("65536") && e.message.includes("(world written: false)"));
    assert.deepEqual(Array.from(w.snapshotWorld()), before);
  }
  w.step(DT);
  assert.notDeepEqual(corners(w, 1), places);
});

// oracle: density * g * longest side against half of young, the longest side whichever way it lies
test("a block too soft for its weight is refused, by the gravity of its world", () => {
  const soft = { young: 1e4, cell: 0.1 };
  // 1000 * g * 0.2 = 5000 at g = 25
  for (const [g, fits] of [[24.9, true], [25.1, false]]) {
    for (const o of [{ nx: 2 }, { ny: 2 }, { nz: 2 }]) {
      const w = WasmPhysicsWorld.withConfig(0, -g, 0, 8, 0);
      assert.equal(addSoft(w, { ...soft, ...o }), fits ? 0 : undefined, `${g} ${JSON.stringify(o)}`);
    }
  }
  assert.equal(addSoft(WasmPhysicsWorld.withConfig(18, 0, 18, 8, 0), { ...soft, nx: 2 }), undefined);
});

// ---- drag media (addDragMedium)

const balls = (w, masses) => masses.map((m, k) => w.addDynamicBody(3 * k, 5, 0, m));
const near = (got, want, tol, what) => assert.ok(Math.abs(got - want) <= tol, `${what}: ${got}, expected ${want}`);

// oracle: the exchange written out here, substep by substep, with the slowing of the world made by
// withConfig (0.99 a frame, bodies only)
test("a ball thrown into a medium drags it along and takes the other ball with it", () => {
  const h = DT / 8;
  for (const [w, keep] of [[new WasmPhysicsWorld(), 1], [WasmPhysicsWorld.withConfig(0, 0, 0, 8, 4), 0.99]]) {
    w.setGravity(0, 0, 0);
    const mass = [1, 3];
    const drag = [30, 60];
    assert.deepEqual(balls(w, mass), [0, 1]);
    w.setVelocity(0, 9, -4, 2);
    assert.equal(w.addDragMedium(5, 0, 0, 1, new Uint32Array([0, 1]), new Float64Array(drag)), 0);
    const v = [[9, -4, 2], [0, 0, 0]];
    const u = [0, 0, 1];
    for (let n = 1; n <= 40; n++) {
      w.step(DT);
      for (let axis = 0; axis < 3; axis++) {
        for (let k = 0; k < 8; k++) {
          const push = drag.map((c, i) => c * (u[axis] - v[i][axis]) * h);
          push.forEach((p, i) => { v[i][axis] += p / mass[i]; });
          u[axis] -= (push[0] + push[1]) / 5;
        }
        v.forEach((x) => { x[axis] *= keep; });
        const p = w.mediumMomentum(0)[axis];
        near(w.mediumVelocity(0)[axis], u[axis], 1e-9, `medium, step ${n}, axis ${axis}`);
        near(p, 5 * u[axis], 1e-9, `momentum, step ${n}, axis ${axis}`);
        v.forEach((x, i) => near(vel(w, i)[axis], x[axis], 1e-9, `ball ${i}, step ${n}, axis ${axis}`));
        // all of it is still there: 9, -4 and 2 + 5
        if (keep === 1) near(p + vel(w, 0)[axis] + 3 * vel(w, 1)[axis], [9, -4, 7][axis], 1e-9, `sum, step ${n}`);
      }
    }
    assert.ok(vel(w, 1)[0] > 0.5, "carried along");
  }
});

// three balls, two media, one ball in both
function bathOfBalls() {
  const w = new WasmPhysicsWorld();
  balls(w, [1, 2.5, 0.3]);
  assert.equal(w.addDragMedium(12, 4, 0, -1.5, new Uint32Array([2, 0]), new Float64Array([0.7, 3])), 0);
  assert.equal(w.addDragMedium(800, 0, 0, 0, new Uint32Array([0, 1]), new Float64Array([20, 45])), 1);
  let step = 0;
  const run = (n) => {
    for (let k = 0; k < n; k++, step++) {
      if (step === 40) w.setVelocity(1, -6, 9.5, 0.1);
      w.step(DT);
    }
  };
  return { w, run, at: (n) => { step = n; } };
}

test("the bath's digest is the golden the native platforms compute", () => {
  const { w, run } = bathOfBalls();
  run(90);
  assert.equal(Buffer.from(w.stateDigest()).toString("hex"), "95879fd36819e1eded0bcd545e660d95e85a24084bc86e6b7fa571f62e802a08");
});

test("drag media rewind to the same bits, in their own world and in a fresh one", () => {
  const { w, run, at } = bathOfBalls();
  run(30);
  const blob = w.snapshotWorld();
  run(60);
  const end = Array.from(w.stateDigest());
  const moving = Array.from(w.mediumVelocity(0));
  w.restoreWorld(blob);
  assert.notDeepEqual(Array.from(w.mediumVelocity(0)), moving);
  at(30);
  run(60);
  assert.deepEqual(Array.from(w.stateDigest()), end);
  const fresh = bathOfBalls();
  fresh.w.restoreWorld(blob);
  fresh.at(30);
  fresh.run(60);
  assert.deepEqual(Array.from(fresh.w.stateDigest()), end);
});

test("a world with another medium is another world, and takes no snapshot of this one", () => {
  const make = (o = {}) => {
    const w = new WasmPhysicsWorld();
    balls(w, [1, 1]);
    const c = { mass: 10, u: [0, 0, 0], bodies: [0], drag: [2], ...o };
    if (o !== null) assert.equal(w.addDragMedium(c.mass, ...c.u, new Uint32Array(c.bodies), new Float64Array(c.drag)), 0, JSON.stringify(o));
    return w;
  };
  const digest = (w) => Buffer.from(w.stateDigest()).toString("hex");
  const laid = [{ mass: 11 }, { bodies: [1] }, { drag: [3] }, { bodies: [0, 1], drag: [2, 2] }, { bodies: [1, 0], drag: [2, 2] }];
  const moving = [{ u: [1, 0, 0] }, { u: [0, 1, 0] }, { u: [0, 0, 1] }];
  const all = [make(), make(null), ...[...laid, ...moving].map(make)].map(digest);
  assert.equal(all.length, 10);
  assert.equal(new Set(all).size, all.length);
  const blob = make().snapshotWorld();
  for (const o of laid) {
    const w = make(o);
    const before = Array.from(w.snapshotWorld());
    assert.throws(() => w.restoreWorld(blob), undefined, JSON.stringify(o));
    assert.deepEqual(Array.from(w.snapshotWorld()), before);
  }
  // how it moves is state: the snapshot brings it along
  const other = make(moving[0]);
  other.restoreWorld(blob);
  assert.equal(digest(other), all[0]);
});

test("a medium's arguments are checked and nothing is added on a refusal", () => {
  const w = new WasmPhysicsWorld();
  balls(w, [1, 1]);
  const still = w.addStaticBody(0, -5, 0);
  const led = w.addKinematicBody(0, -9, 0);
  const add = (world, o) => {
    const c = { mass: 10, x: 0, y: 0, z: 0, bodies: [0], drag: [2], ...o };
    return world.addDragMedium(c.mass, c.x, c.y, c.z, new Uint32Array(c.bodies), new Float64Array(c.drag));
  };
  const before = Array.from(w.snapshotWorld());
  const odd = [NaN, Infinity, -Infinity, 1e300];
  const refused = [
    ...[0, -1, 0.0009, 2 ** 30 + 1, ...odd].map((mass) => ({ mass })),
    ...["x", "y", "z"].flatMap((k) => [1000.1, -1000.1, ...odd].map((v) => ({ [k]: v }))),
    ...[-1e-6, 2 ** 20 + 1, 480.001, ...odd].map((c) => ({ mass: 1e6, drag: [c] })),
    { bodies: [] }, { bodies: [], drag: [] }, { drag: [] }, { drag: [1, 1] }, { bodies: [0, 0], drag: [1, 1] },
    { bodies: [4] }, { bodies: [2 ** 32 - 1] }, { bodies: [still] }, { bodies: [led] }, { bodies: [0, still], drag: [1, 1] },
  ];
  for (const o of refused) assert.equal(add(w, o), undefined, JSON.stringify(o));
  assert.deepEqual([w.mediumVelocity(0), w.mediumMomentum(0)], [undefined, undefined]);
  assert.deepEqual(Array.from(w.snapshotWorld()), before);
  // the ends of the ranges are taken: each in a world of its own
  const taken = [{ mass: 1 / 1024, drag: [0.4] }, { mass: 2 ** 30 }, { x: 1000 }, { y: -1000 }, { z: 1000 }, { drag: [0] }, { mass: 1e6, drag: [480] }];
  for (const o of taken) {
    const fresh = new WasmPhysicsWorld();
    balls(fresh, [1]);
    assert.equal(add(fresh, o), 0, JSON.stringify(o));
  }
  const heavy = new WasmPhysicsWorld();
  balls(heavy, [1e6]);
  assert.equal(add(heavy, { mass: 2 ** 30, drag: [2 ** 20] }), 0);
  const many = new WasmPhysicsWorld();
  const list = balls(many, Array(257).fill(1));
  assert.equal(add(many, { mass: 1e6, bodies: list, drag: Array(257).fill(1) }), undefined);
  assert.equal(add(many, { mass: 1e6, bodies: list.slice(1), drag: Array(256).fill(1) }), 0);
});

// oracle: 0.6 of a body's mass in a substep twice over is 1.2, worked out here
test("a drag that would overshoot is refused at setup, by setSubsteps and by step", () => {
  const w = new WasmPhysicsWorld();
  balls(w, [1]);
  const bath = (c) => w.addDragMedium(1e6, 0, 0, 0, new Uint32Array([0]), new Float64Array([c]));
  const part = 0.6 * 480;
  assert.equal(bath(part), 0);
  assert.equal(bath(part), undefined);
  assert.throws(() => w.setSubsteps(4), (e) => e.name === "drag" && e.message.includes("the drag on body 0 would overshoot"));
  w.setVelocity(0, 1, 0, 0);
  const before = Array.from(w.snapshotWorld());
  assert.throws(() => w.step(2 * DT), (e) => e.name === "StepError" && e.message.includes("the drag on body 0 would overshoot") && e.message.includes("(world written: false)"));
  assert.deepEqual(Array.from(w.snapshotWorld()), before);
  w.setSubsteps(16);
  w.step(2 * DT);
  assert.equal(bath(part), 1);
  assert.throws(() => w.setSubsteps(8), (e) => e.name === "drag");
  w.step(DT);
});

test("a ball held by the page stays while the medium pulls at it", () => {
  const w = new WasmPhysicsWorld();
  w.setGravity(0, 0, 0);
  balls(w, [1]);
  assert.equal(w.addDragMedium(2 ** 20, 2, 0, 0, new Uint32Array([0]), new Float64Array([5])), 0);
  const omega = 20;
  assert.ok(w.holdBody(0, 0, 5, 0, omega));
  for (let i = 0; i < 300; i++) w.step(DT);
  // spring against drag: m omega^2 x = c u
  near(pos(w, 0)[0], (5 * 2) / omega ** 2, 1e-4, "where it is held");
});

// ---- tubes of gas (addGasTube)

const TUBE = { cell: 1 / 64, speed: 1, gamma: 1.4, left: false, right: false };
const addTube = (w, gas, o = {}) => {
  const t = { ...TUBE, ...o };
  return w.addGasTube(t.cell, t.speed, t.gamma, ...[0, 1, 2].map((i) => Float64Array.from(gas, (c) => c[i])), t.left, t.right);
};
const gasOf = (n, at) => Array.from({ length: n }, (_, i) => at((i + 0.5) / n));
const calm = (n) => gasOf(n, () => [1, 0, 1]);
const cellsOf = (w, i) => {
  const v = w.gasTube(i);
  const n = v.length / 3;
  return Array.from({ length: n }, (_, k) => ({ rho: v[k], u: v[n + k], p: v[2 * n + k] }));
};
const gasClock = (w, i) => {
  const [time, owed, next, steps, second, heat] = w.gasState(i);
  return { time, owed, next, steps, second, heat };
};

// oracle: Sod's tube, the pressure and the speed between the waves solved here by bisection, and
// the density on both sides of the contact from the adiabat and from the jump of the shock
test("a shock tube opens with the exact pressure, speed and densities between its waves", () => {
  const g = 1.4;
  const [pr, rr] = [0.1, 0.125];
  const left = (p) => (2 * Math.sqrt(g) / (g - 1)) * (p ** ((g - 1) / (2 * g)) - 1);
  const right = (p) => (p - pr) * Math.sqrt(2 / ((g + 1) * rr) / (p + ((g - 1) / (g + 1)) * pr));
  let [lo, hi] = [pr, 1];
  for (let i = 0; i < 100; i++) {
    const m = (lo + hi) / 2;
    if (left(m) + right(m) < 0) lo = m; else hi = m;
  }
  const [p, u, k] = [lo, right(lo), (g - 1) / (g + 1)];
  const behindFan = p ** (1 / g);
  const behindShock = (rr * (p / pr + k)) / ((k * p) / pr + 1);
  const w = new WasmPhysicsWorld();
  // a quarter of a metre a second: at one the tube would need more steps a frame than it may take
  const speed = 0.25;
  assert.equal(addTube(w, gasOf(128, (x) => (x < 0.5 ? [1, 0, 1] : [rr, 0, pr])), { cell: 1 / 128, speed }), 0);
  for (let i = 0; i < 48; i++) w.step(DT);
  const { time: seconds, second } = gasClock(w, 0);
  const time = speed * seconds;
  assert.ok(time > 0.18 && time <= 0.2 && second === 0);
  const cells = cellsOf(w, 0);
  // the contact is at u t, the shock at 1.752 t, the end of the fan at -0.070 t
  const at = (wave) => cells[Math.floor((0.5 + wave * time) * 128)];
  near(at(0.45).p, p, 0.01 * p, "pressure behind the fan");
  near(at(0.45).u, u, 0.01 * u, "speed behind the fan");
  near(at(0.45).rho, behindFan, 0.01 * behindFan, "density behind the fan");
  near(at(1.4).p, p, 0.01 * p, "pressure behind the shock");
  near(at(1.4).u, u, 0.01 * u, "speed behind the shock");
  near(at(1.4).rho, behindShock, 0.02 * behindShock, "density behind the shock");
  assert.deepEqual([cells[0], cells[127]].map((c) => c.p.toFixed(6)), ["1.000000", "0.100000"]);
});

test("a closed tube keeps its mass and its energy less the heat, and the clock owes what is left", () => {
  const w = new WasmPhysicsWorld();
  assert.equal(addTube(w, gasOf(48, (x) => (x < 0.4 ? [1, 2, 1] : [0.5, 0, 0.3])), { cell: 1 / 24 }), 0);
  const total = () => {
    const c = cellsOf(w, 0);
    return [sum(c.map((x) => x.rho)), sum(c.map((x) => x.p / 0.4 + (x.rho * x.u ** 2) / 2))];
  };
  const [mass, energy] = total();
  let heat = 0;
  let clock = 0;
  for (let i = 0; i < 90; i++) {
    const dt = [1 / 60, 1 / 144, 0.013][i % 3];
    w.step(dt);
    clock += dt;
    if (i % 20 === 7) {
      assert.equal(w.heatGas(0, 5 + i / 2.7 | 0, 12.5), true);
      heat += 12.5;
    }
    const s = gasClock(w, 0);
    near(s.time + s.owed, clock, 1e-12, `clock, step ${i}`);
    assert.equal(s.heat, heat);
    const [m, e] = total();
    near(m, mass, 1e-12 * mass, `mass, step ${i}`);
    near(e - heat, energy, 1e-12 * (energy + heat), `energy, step ${i}`);
  }
  assert.ok(gasClock(w, 0).steps > 90);
});

test("a gas is the same after the same gas steps, whatever the frames", () => {
  const start = gasOf(48, (x) => (x < 0.4 ? [1, 2, 1] : [0.5, 0, 0.3]));
  const seen = new Map();
  let shared = 0;
  for (const dts of [[1 / 60], [1 / 144], [0.004, 0.017, 0.009]]) {
    const w = new WasmPhysicsWorld();
    assert.equal(addTube(w, start, { cell: 1 / 48 }), 0);
    for (let i = 0; i < 100; i++) {
      w.step(dts[i % dts.length]);
      const { steps } = gasClock(w, 0);
      const gas = JSON.stringify(Array.from(w.gasTube(0)));
      if (seen.has(steps)) {
        assert.equal(gas, seen.get(steps), `after ${steps} steps`);
        shared++;
      }
      seen.set(steps, gas);
    }
  }
  assert.ok(shared > 50, `${shared} compared`);
});

test("a heat pulse is refused by name and leaves the gas as it was", () => {
  const w = new WasmPhysicsWorld();
  w.addDynamicBody(0, 5, 0, 1);
  const thin = calm(32);
  thin[9] = [1 / 64, 0, 1];
  assert.equal(addTube(w, thin, { cell: 1 }), 0);
  assert.equal(addTube(w, calm(32), { cell: 1 / 32 }), 1);
  assert.equal(w.heatGas(2, 0, 1), false);
  const refused = (i, cell, energy, name) => {
    const before = Array.from(w.snapshotWorld());
    assert.throws(() => w.heatGas(i, cell, energy), (e) => e instanceof Error && e.name === name, `${cell} ${energy} ${name}`);
    assert.deepEqual(Array.from(w.snapshotWorld()), before);
  };
  refused(0, 32, 1, "cell");
  refused(0, 2 ** 32 - 1, 1, "cell");
  for (const e of [0, -1, NaN, Infinity, -Infinity, 1e300, 2 ** 20 + 1]) refused(0, 3, e, "energy");
  // from pressure 1 a pulse may bring 1023 / 0.4 = 2557.5
  refused(0, 3, 2557.6, "strong");
  assert.equal(w.heatGas(0, 3, 2557.4), true);
  near(cellsOf(w, 0)[3].p, 1 + 0.4 * 2557.4, 1e-9, "pressure of the heated cell");
  assert.equal(w.heatGas(0, 9, 1), true, "1/64 itself is taken");
  // pulse after pulse drives the gas out of the cell
  let pulses = 0;
  for (; pulses < 40; pulses++) {
    w.step(DT);
    const c = cellsOf(w, 0);
    if (c[3].rho < 1 / 64) break;
    const room = (1024 * Math.min(...c.map((x) => x.p)) - c[3].p) / 0.4;
    if (room > 1) assert.equal(w.heatGas(0, 3, room * 0.99), true, `pulse ${pulses}`);
  }
  assert.ok(pulses > 2 && pulses < 40, `${pulses}`);
  refused(0, 3, 1, "thin");
  // sound at the root of 1.4 p / rho: 37.9, with cells of 1/32 s 81 steps a frame at twice the speed
  refused(1, 3, 2557.4, "work");
});

// oracle: two halves that part at 8 each at gamma 3 leave an open tube empty
test("a gas that cannot go on stops by name while the world runs on", () => {
  const w = new WasmPhysicsWorld();
  const alone = new WasmPhysicsWorld();
  for (const x of [w, alone]) x.addDynamicBody(0, 50, 0, 1);
  assert.equal(addTube(w, gasOf(8, (x) => [1, x < 0.5 ? -8 : 8, 1]), { gamma: 3, left: true, right: true, cell: 0.01 }), 0);
  assert.equal(w.gasStopped(0), undefined);
  let stopped = 0;
  let before;
  for (let i = 1; i <= 1500; i++) {
    if (!stopped) before = gasClock(w, 0);
    w.step(DT);
    alone.step(DT);
    if (!stopped && w.gasStopped(0) !== undefined) stopped = i;
  }
  assert.ok(stopped > 0 && stopped < 1400, `${stopped}`);
  assert.equal(w.gasStopped(0), "cold");
  const s = gasClock(w, 0);
  assert.deepEqual([s.owed, s.next], [0, 0]);
  // its clock had kept up until the frame before, and the step that failed doesn't count
  near(before.time + before.owed, (stopped - 1) / 60, 1e-9, "clock before it stopped");
  assert.ok(before.owed < before.next && s.time >= before.time && s.time <= stopped / 60 + 1e-9);
  assert.deepEqual(pos(w, 0), pos(alone, 0));
  assert.throws(() => w.heatGas(0, 3, 1), (e) => e.name === "stopped");
  // it takes no work: the substeps and a step of any length are free again
  const last = Array.from(w.gasTube(0));
  w.step(5);
  assert.deepEqual(Array.from(w.gasTube(0)), last);
  const blob = w.snapshotWorld();
  w.restoreWorld(blob);
  assert.equal(w.gasStopped(0), "cold");
});

const STOPS = ["thin", "cold", "full", "range"];

// 16 cells that part thin out sooner than they cool (8 cells, above, cool first); a hot cell beside
// an open end draws in gas as hot as itself, so the tube gains energy without a pulse
test("a gas stops by the reason that holds, and the page's types name all of them", () => {
  const thin = new WasmPhysicsWorld();
  assert.equal(addTube(thin, gasOf(16, (x) => [1, x < 0.5 ? -8 : 8, 1]), { gamma: 3, left: true, right: true, cell: 0.016 }), 0);
  for (let i = 0; i < 1500 && thin.gasStopped(0) === undefined; i++) thin.step(DT);
  assert.equal(thin.gasStopped(0), "thin");
  assert.ok(Math.min(...cellsOf(thin, 0).map((c) => c.rho)) < 2 ** -19);

  const hot = new WasmPhysicsWorld();
  assert.equal(addTube(hot, gasOf(4, () => [64, 0, 64]), { gamma: 1.05, cell: 1, left: true }), 0);
  const energy = () => sum(cellsOf(hot, 0).map((c) => c.p / 0.05 + (c.rho * c.u ** 2) / 2));
  for (let i = 0; i < 3000 && hot.gasStopped(0) === undefined; i++) {
    const c = cellsOf(hot, 0);
    const e = Math.min((0.99 * (1024 * Math.min(...c.map((x) => x.p)) - c[0].p)) / 0.05, 2 ** 20);
    if (e > 0 && energy() + e < 2 ** 32) assert.equal(hot.heatGas(0, 0, e), true, `pulse ${i}`);
    hot.step(DT);
  }
  assert.equal(hot.gasStopped(0), "full");
  // it keeps the gas from before the step that would have been over
  assert.ok(energy() <= 2 ** 32 && energy() > 0.9 * 2 ** 32);

  const types = readFileSync(path.resolve(pkgDir, "alice_physics.d.ts"), "utf8");
  assert.match(types, /gasStopped\(index: number\): GasStop \| undefined;/);
  const line = types.match(/export type GasStop = (.*);/);
  assert.deepEqual(line?.[1].split(" | "), STOPS.map((n) => `"${n}"`));
});

function organPipes() {
  const w = new WasmPhysicsWorld();
  w.addDynamicBody(0, 5, 0, 2);
  assert.equal(addTube(w, gasOf(40, (x) => (x < 0.3 ? [2, 0.5, 4] : [1, 0, 1])), { cell: 0.05, right: true }), 0);
  assert.equal(addTube(w, gasOf(16, (x) => [1 + x, 1 - 2 * x, 1]), { cell: 0.1, speed: 2, gamma: 1.67 }), 1);
  let step = 0;
  const run = (n) => {
    for (let k = 0; k < n; k++, step++) {
      if (step % 30 === 20) assert.equal(w.heatGas(0, 25, 40), true);
      if (step === 45) assert.equal(w.heatGas(1, 2, 7.5), true);
      w.step(DT);
    }
  };
  return { w, run, at: (n) => { step = n; } };
}

test("the pipes' digest is the golden the native platforms compute", () => {
  const { w, run } = organPipes();
  run(90);
  assert.equal(Buffer.from(w.stateDigest()).toString("hex"), "a95148776f450429380b080882b49ea033b9ff42ee45bd70fd0ffaf0cbea133e");
});

test("tubes of gas rewind to the same bits, in their own world and in a fresh one", () => {
  const { w, run, at } = organPipes();
  // right after the pulse of step 20, before the gas has moved again
  run(20);
  assert.equal(w.heatGas(0, 25, 40), true);
  const blob = w.snapshotWorld();
  const go = (x) => { for (let i = 0; i < 40; i++) x.step(DT); return Array.from(x.snapshotWorld()); };
  const later = go(w);
  assert.notDeepEqual(later, Array.from(blob));
  w.restoreWorld(blob);
  assert.deepEqual(Array.from(w.snapshotWorld()), Array.from(blob));
  assert.deepEqual(go(w), later);
  const fresh = organPipes();
  fresh.w.restoreWorld(blob);
  assert.deepEqual(go(fresh.w), later);
  at(0);
});

test("a world with another tube of gas is another world, and takes no snapshot of this one", () => {
  const start = calm(16);
  const make = (o = {}, gas = start) => {
    const w = new WasmPhysicsWorld();
    if (o !== null) assert.equal(addTube(w, gas, { cell: 1 / 16, ...o }), 0, JSON.stringify(o));
    w.step(DT);
    return w;
  };
  const digest = (w) => Buffer.from(w.stateDigest()).toString("hex");
  const laid = [[{ cell: 1 / 15 }], [{ speed: 1.1 }], [{ gamma: 1.5 }], [{ left: true }], [{ right: true }], [{}, calm(17)]];
  const moving = [0, 1, 2].map((i) => [{}, start.map((c, k) => (k === 7 ? c.with(i, c[i] + 0.25) : c))]);
  const all = [make(), make(null), ...[...laid, ...moving].map((a) => make(...a))].map(digest);
  assert.equal(all.length, 11);
  assert.equal(new Set(all).size, all.length);
  const blob = make().snapshotWorld();
  for (const a of laid) {
    const w = make(...a);
    const before = Array.from(w.snapshotWorld());
    assert.throws(() => w.restoreWorld(blob), undefined, JSON.stringify(a));
    assert.deepEqual(Array.from(w.snapshotWorld()), before);
  }
  // the gas itself is state
  const other = make(...moving[0]);
  other.restoreWorld(blob);
  assert.equal(digest(other), all[0]);
});

test("a gas tube's arguments are checked and nothing is added on a refusal", () => {
  const w = new WasmPhysicsWorld();
  w.addDynamicBody(0, 5, 0, 1);
  const before = Array.from(w.snapshotWorld());
  const odd = [NaN, Infinity, -Infinity, 1e300];
  const one = (i, v) => calm(16).map((c, k) => (k === 11 ? c.with(i, v) : c));
  const outside = [
    ...[0, -1, 1.0001, 2 ** -21, ...odd].map((cell) => [calm(16), { cell }]),
    ...[0, -1, 2 ** 25, ...odd].map((speed) => [calm(16), { cell: 1, speed }]),
    ...[1.04, 3.01, 1, 0, -1.4, ...odd].map((gamma) => [calm(16), { gamma }]),
    ...[0, 2].flatMap((i) => [0, -1, 0.0156, 64.01, ...odd].map((v) => [one(i, v)])),
    ...[8.01, -8.01, ...odd].map((v) => [one(1, v)]),
    [[]], [calm(3)], [calm(513), { cell: 1 }], [calm(4097), { cell: 1 }],
  ];
  for (const a of outside) assert.equal(addTube(w, ...a), undefined, JSON.stringify(a.at(-1)).slice(0, 80));
  const list = (n) => new Float64Array(n).fill(1);
  for (const n of [[16, 15, 16], [15, 16, 16], [16, 16, 15], [16, 16, 0]]) {
    assert.equal(w.addGasTube(1, 1, 1.4, ...n.map(list), false, false), undefined, `${n}`);
  }
  assert.deepEqual(Array.from(w.snapshotWorld()), before);
  // there is no tube, and another resident is none either
  assert.equal(w.addDragMedium(1, 0, 0, 0, Uint32Array.of(0), Float64Array.of(1)), 0);
  const drag = Array.from(w.snapshotWorld());
  for (const i of [0, 1, 2 ** 32 - 1]) {
    assert.deepEqual([w.gasTube(i), w.gasState(i), w.heatGas(i, 0, 1)], [undefined, undefined, false]);
    assert.throws(() => w.gasStopped(i), (e) => e instanceof Error && e.name === "index", `${i}`);
  }
  assert.deepEqual(Array.from(w.snapshotWorld()), drag);
  // the ends of the ranges are taken: each in a world of its own
  const taken = [[calm(4)], [calm(512), { cell: 1 }], [calm(16), { cell: 1 }], [calm(16), { gamma: 1.05 }], [calm(16), { gamma: 3 }], ...[0, 2].flatMap((i) => [1 / 64, 64].map((v) => [one(i, v), { cell: 1 }])), ...[8, -8].map((v) => [one(1, v), { cell: 1 }])];
  for (const a of taken) assert.equal(addTube(new WasmPhysicsWorld(), ...a), 0, JSON.stringify(a.at(-1)).slice(0, 80));
});

// oracle: 361 and 65 a cell for each gas step, the steps of cell / (2 * root of gamma) that fit
test("tubes of gas share the budget, and a step too long for them leaves the world as it was", () => {
  const steps = (cell, dt) => Math.floor((2 * Math.sqrt(1.4) * dt) / cell);
  const cell = 0.05;
  const one = (n) => 361 + 65 * n;
  const left = (...tubes) => 65536 - sum(tubes.map(one)) * (steps(cell, 2 * DT) + 1);
  // the most cells a further tube may have
  const fits = (...tubes) => { let n = 4; while (left(...tubes, n + 1) >= 0) n++; return n; };
  const most = fits();
  assert.ok(most > 300 && most < 512);
  assert.equal(addTube(new WasmPhysicsWorld(), calm(most), { cell }), 0);
  assert.equal(addTube(new WasmPhysicsWorld(), calm(most + 1), { cell }), undefined);
  const w = new WasmPhysicsWorld();
  assert.equal(addTube(w, calm(most - 100), { cell }), 0);
  const rest = fits(most - 100);
  assert.ok(rest < 100 && left(most - 100, rest) >= 0, `${rest}`);
  assert.equal(addTube(w, calm(rest + 1), { cell }), undefined);
  assert.equal(addTube(w, calm(rest), { cell }), 1);
  // the substeps of the world do not count for them
  w.setSubsteps(200);
  w.setSubsteps(1);
  const before = Array.from(w.snapshotWorld());
  const long = 1;
  const all = (one(most - 100) + one(rest)) * steps(cell, long);
  assert.ok(all > 65536);
  for (const [dt, says] of [[long, `${all} units of work`], [1e9, "units of work"], [9e18, "units of work"]]) {
    assert.throws(() => w.step(dt), (e) => e.name === "StepError" && e.message.includes(says) && e.message.includes("65536") && e.message.includes("(world written: false)"), `${dt}`);
    assert.deepEqual(Array.from(w.snapshotWorld()), before);
  }
  for (let i = 0; i < 10; i++) w.step(DT);
  assert.ok(gasClock(w, 0).steps > 5);
});

// two halves that rush together: the waves are faster after they met than any before
test("a step in which the gas gets faster than its waves let expect is taken back", () => {
  const n = 32;
  const w = new WasmPhysicsWorld();
  w.addDynamicBody(0, 5, 0, 1);
  assert.equal(addTube(w, gasOf(n, (x) => [1, x < 0.5 ? 4 : -4, 0.02]), { cell: 0.1 }), 0);
  const { next } = gasClock(w, 0);
  const before = Array.from(w.snapshotWorld());
  // as many steps as the work allows at the present speed
  const dt = next * (Math.floor(65536 / (361 + 65 * n)) + 0.5);
  assert.throws(() => w.step(dt), (e) => e.name === "StepError" && e.message.includes("became faster") && e.message.includes("(world written: false)"));
  assert.deepEqual(Array.from(w.snapshotWorld()), before);
  for (let i = 0; i < 4; i++) w.step(dt / 4);
  assert.ok(gasClock(w, 0).steps > 10);
});

// ---- boxes of atoms (addAtomBox)

const ATOMS = { diameter: 1, speed: 1, sides: [8, 4, 4] };
const addAtoms = (w, places, speeds, o = {}) => {
  const t = { ...ATOMS, ...o };
  const v = speeds ?? places.map(() => [0, 0, 0]);
  return w.addAtomBox(t.diameter, t.speed, ...t.sides, Float64Array.from(places.flat()), Float64Array.from(v.flat()));
};
// n^3 atoms at rest on a cubic lattice, 1.25 diameters apart, and the box they fill
const lattice = (n) => Array.from({ length: n ** 3 }, (_, k) => [k % n, Math.floor(k / n) % n, Math.floor(k / n ** 2)].map((c) => 1.25 * (c + 0.5)));
const cubeOf = (n) => ({ sides: [1.25 * n, 1.25 * n, 1.25 * n] });
const placesOf = (w, i) => {
  const v = w.atomPositions(i);
  return Array.from({ length: v.length / 3 }, (_, k) => Array.from(v.subarray(3 * k, 3 * k + 3)));
};
const atomsOf = (w, i) => {
  const [time, owed, steps, kinetic, potential, temperature, heat] = w.atomState(i);
  return { time, owed, steps, kinetic, potential, temperature, heat };
};
const STEP = 1 / 128;
// the pull between two atoms, cut at 1.8 with its slope taken off, written here a second time
const pairEnergy = (r) => {
  const full = (x) => 4 * (x ** -12 - x ** -6);
  const slope = 4 * (-12 * 1.8 ** -13 + 6 * 1.8 ** -7);
  return r < 1.8 ? full(r) - full(1.8) - (r - 1.8) * slope : 0;
};

// oracle: the period of two atoms let go at rest 1.5 apart, from the energy law: the time from one
// turning point to the other is the integral of dr over the speed, for a reduced mass of 1/2
test("two atoms swing in and out with the period of their energy law", () => {
  let [a, b] = [0.9, 1.1];
  const top = pairEnergy(1.5);
  for (let i = 0; i < 100; i++) {
    const m = (a + b) / 2;
    if (pairEnergy(m) > top) a = m;
    else b = m;
  }
  const [mid, half, n] = [(a + 1.5) / 2, (1.5 - a) / 2, 20000];
  // r = mid - half cos t takes the roots out of the ends; there and back is twice the way
  const period = sum(Array.from({ length: n }, (_, i) => {
    const t = (Math.PI * (i + 0.5)) / n;
    return (half * Math.sin(t)) / Math.sqrt(top - pairEnergy(mid - half * Math.cos(t)));
  })) * (Math.PI / n);
  const w = new WasmPhysicsWorld();
  assert.equal(addAtoms(w, [[3, 2, 2], [4.5, 2, 2]]), 0);
  const apart = () => { const [p, q] = placesOf(w, 0); return q[0] - p[0]; };
  const down = [];
  let last = apart();
  for (let k = 0; k < 6000; k++) {
    w.step(STEP);
    const now = apart();
    if (last > mid && now <= mid) down.push((k + (last - mid) / (last - now)) * STEP);
    last = now;
  }
  assert.ok(down.length > 20, `${down.length} swings`);
  near((down.at(-1) - down[0]) / (down.length - 1) / period, 1, 1e-3, "period");
  const s = atomsOf(w, 0);
  assert.equal(s.steps, 6000);
  near(s.kinetic + s.potential, top / 2, 1e-2, "energy an atom");
});

test("the atoms are the same however the time is cut, and the rest is owed", () => {
  const speeds = lattice(3).map((_, k) => [((k * 7) % 5) - 2, ((k * 3) % 7) / 2 - 1.5, (k % 3) - 1].map((v) => v / 2));
  const run = (dt, n) => {
    const w = new WasmPhysicsWorld();
    assert.equal(addAtoms(w, lattice(3), speeds, cubeOf(3)), 0);
    for (let i = 0; i < n; i++) w.step(dt);
    return [Array.from(w.atomPositions(0)), atomsOf(w, 0)];
  };
  const [places, one] = run(STEP, 96);
  assert.equal(one.steps, 96);
  assert.equal(one.owed, 0);
  for (const [dt, n] of [[4 * STEP, 24], [1.5 * STEP, 64], [STEP / 4, 384]]) {
    const [there, s] = run(dt, n);
    assert.deepEqual(there, places, `${dt}`);
    assert.deepEqual(s, one, `${dt}`);
  }
  // three quarters of a step more: nothing moves, the time is owed
  const [there, s] = run(STEP * (97.75 / 23), 23);
  assert.equal(s.steps, 97);
  near(s.owed, 0.75 * STEP, 1e-12, "owed");
  assert.notDeepEqual(there, places);
});

// oracle: free flight, wrapped by hand
test("an atom that leaves through a side comes in through the opposite one", () => {
  const w = new WasmPhysicsWorld();
  const o = { diameter: 0.5, speed: 2, sides: [2, 2.5, 3] };
  const from = [[0.25, 0.5, 0.5], [1.25, 1.75, 2]];
  const v = [2.25, -1, 2.5];
  assert.equal(addAtoms(w, from, [v, v], o), 0);
  // a step is 0.5 / (128 * 2) s; both move together, further apart than the pull reaches
  for (let i = 0; i < 128; i++) w.step(1 / 64);
  const s = atomsOf(w, 0);
  assert.deepEqual([s.steps, s.time, s.potential], [1024, 2, 0]);
  const wrap = (x, l) => ((x % l) + l) % l;
  placesOf(w, 0).forEach((p, a) => p.forEach((x, c) => near(x, wrap(from[a][c] + 2 * v[c], o.sides[c]), 1e-9, `atom ${a}, ${c}`)));
  // all of the motion is common to both: no temperature, and heating finds nothing to heat
  near(s.temperature, 0, 1e-15, "temperature");
  near(s.kinetic, (5.0625 + 1 + 6.25) / 4 / 2, 1e-12, "kinetic energy in units of the speed");
  assert.equal(w.heatAtoms(0, 2), true);
  near(atomsOf(w, 0).kinetic, s.kinetic, 1e-12, "after heating");
});

// oracle: temperature and energy from the speeds that were put in
test("heating scales the speeds about the common drift, and the ledger holds what it took", () => {
  const speeds = lattice(3).map((_, k) => [1 + ((k * 5) % 7) / 8, ((k * 3) % 5) / 8 - 0.25, ((k * 2) % 9) / 8 - 0.5]);
  const mean = [0, 1, 2].map((c) => sum(speeds.map((v) => v[c])) / 27);
  const about = sum(speeds.map((v) => sum(v.map((x, c) => (x - mean[c]) ** 2))));
  const drift = 27 * sum(mean.map((m) => m ** 2));
  const w = new WasmPhysicsWorld();
  assert.equal(addAtoms(w, lattice(3), speeds, cubeOf(3)), 0);
  const start = atomsOf(w, 0);
  near(start.temperature, about / 78, 1e-12, "temperature");
  near(start.kinetic, (about + drift) / 54, 1e-12, "kinetic");
  let sofar = 1;
  let heat = 0;
  for (const f of [1.25, 0.5, 1, 1.5]) {
    assert.equal(w.heatAtoms(0, f), true);
    heat += (about / 2) * sofar ** 2 * (f ** 2 - 1);
    sofar *= f;
    const s = atomsOf(w, 0);
    near(s.temperature, (about / 78) * sofar ** 2, 1e-12, `temperature after ${f}`);
    near(s.heat, heat, 1e-11, `heat after ${f}`);
    assert.equal(s.potential, start.potential);
  }
  // the energy less the heat stays while it runs, and cooling to nothing leaves the drift
  const kept = (s) => s.kinetic + s.potential - s.heat / 27;
  const before = kept(atomsOf(w, 0));
  for (let i = 0; i < 240; i++) w.step(DT);
  near(kept(atomsOf(w, 0)), before, 0.1, "energy less heat");
  assert.equal(w.heatAtoms(0, 0), true);
  const still = atomsOf(w, 0);
  near(still.temperature, 0, 1e-15, "temperature of nothing");
  near(still.kinetic, drift / 54, 1e-9, "the drift stays");
  near(kept(still), before, 0.1, "energy less heat after cooling");

  // a flat sheet moves in two directions
  const flat = new WasmPhysicsWorld();
  const sheet = lattice(3).slice(0, 9);
  const v = sheet.map((_, k) => [(k % 3) - 1, (k % 2) - 4 / 9, 0]);
  assert.equal(addAtoms(flat, sheet, v, cubeOf(3)), 0);
  const [vx, vy] = [0, 1].map((c) => { const m = sum(v.map((x) => x[c])) / 9; return sum(v.map((x) => (x[c] - m) ** 2)); });
  near(atomsOf(flat, 0).temperature, (vx + vy) / 16, 1e-12, "sheet");
  const deep = sheet[0][2];
  for (let i = 0; i < 120; i++) flat.step(DT);
  assert.ok(placesOf(flat, 0).every((p) => p[2] === deep));
  assert.ok(placesOf(flat, 0).some((p, k) => Math.abs(p[0] - sheet[k][0]) > 0.05));
});

test("heating that is refused says why and leaves the atoms as they were", () => {
  const w = new WasmPhysicsWorld();
  const slow = lattice(3).map((_, k) => [(k % 2 ? 1 : -1) * 2, 0, 0]);
  assert.equal(addAtoms(w, lattice(3), slow, cubeOf(3)), 0);
  // one pair of a gas at 8 each way: 1.5 times that is over 12, 1.4 times is not
  const gas = Array.from({ length: 64 }, (_, k) => [k % 4, Math.floor(k / 4) % 4, Math.floor(k / 16)].map((c) => 2.5 * (c + 0.5)));
  const pair = gas.map((_, k) => (k < 2 ? [k ? 8 : -8, 0, 0] : [0, 0, 0]));
  assert.equal(addAtoms(w, gas, pair, { sides: [10, 10, 10] }), 1);
  const blob = Array.from(w.snapshotWorld());
  const refused = (i, f, name) => {
    assert.throws(() => w.heatAtoms(i, f), (e) => e instanceof Error && e.name === name && e.message.length > 0, `${i} ${f} ${name}`);
    assert.deepEqual(Array.from(w.snapshotWorld()), blob);
  };
  for (const f of [-0.01, 2.01, NaN, Infinity, -Infinity, 1e300]) refused(0, f, "factor");
  refused(0, 1.5, "hot");
  refused(1, 1.51, "fast");
  assert.equal(w.heatAtoms(1, 1.49), true);
  assert.equal(w.heatAtoms(0, 0.5), true);
});

function atomBoxes() {
  const w = new WasmPhysicsWorld();
  w.addDynamicBody(0, 5, 0, 2);
  // speeds in eighths, each up to a half
  const v = (k) => ((k * 7 + 3) % 9) / 8 - 0.5;
  const cube = Array.from({ length: 27 }, (_, k) => [k % 3, Math.floor(k / 3) % 3, Math.floor(k / 9)].map((c) => 0.25 + 0.75 * c));
  const sheet = Array.from({ length: 9 }, (_, k) => [0.5 + 1.25 * (k % 3), 0.5 + 1.25 * Math.floor(k / 3), 2]);
  assert.equal(addAtoms(w, cube, cube.map((_, k) => [0, 1, 2].map((c) => v(3 * k + c))), { diameter: 0.5, speed: 0.75, sides: [2.25, 2.25, 2.25] }), 0);
  assert.equal(addAtoms(w, sheet, sheet.map((_, k) => [2 * v(3 * k), 2 * v(3 * k + 1), 0]), { sides: [3.75, 4, 4.5] }), 1);
  let step = 0;
  const run = (n) => {
    for (let k = 0; k < n; k++, step++) {
      if (step === 20) assert.equal(w.heatAtoms(0, 1.5), true);
      if (step === 50) assert.equal(w.heatAtoms(1, 0.25), true);
      w.step(DT);
    }
  };
  return { w, run };
}

test("the atoms' digest is the golden the native platforms compute", () => {
  const { w, run } = atomBoxes();
  run(90);
  assert.equal(Buffer.from(w.stateDigest()).toString("hex"), "c585c2f8674d29ee959550d2c32fec028552d9ca16208d3d3b16a7ff5b7b6828");
});

test("boxes of atoms rewind to the same bits, in their own world and in a fresh one", () => {
  const { w, run } = atomBoxes();
  // right after the heating of step 20, before the atoms have moved again
  run(20);
  assert.equal(w.heatAtoms(0, 1.5), true);
  const blob = w.snapshotWorld();
  const go = (x) => { for (let i = 0; i < 40; i++) x.step(DT); return Array.from(x.snapshotWorld()); };
  const later = go(w);
  assert.notDeepEqual(later, Array.from(blob));
  w.restoreWorld(blob);
  assert.deepEqual(Array.from(w.snapshotWorld()), Array.from(blob));
  assert.deepEqual(go(w), later);
  const fresh = atomBoxes();
  fresh.w.restoreWorld(blob);
  assert.deepEqual(go(fresh.w), later);
});

test("a world with other atoms is another world, and takes no snapshot of this one", () => {
  const places = [[2, 2, 2], [3.25, 2, 2], [2, 3.25, 2.5]];
  const speeds = [[0.5, 0, 0], [0, 0.25, 0], [0, 0, -0.5]];
  const make = (o = {}, x = places, v = speeds) => {
    const w = new WasmPhysicsWorld();
    if (o !== null) assert.equal(addAtoms(w, x, v, o), 0, JSON.stringify(o));
    w.step(DT);
    return w;
  };
  const digest = (w) => Buffer.from(w.stateDigest()).toString("hex");
  const laid = [
    [{ speed: 1.1 }], [{ sides: [8.25, 4, 4] }], [{ sides: [8, 4.25, 4] }], [{ sides: [8, 4, 4.25] }],
    [{}, places.slice(0, 2), speeds.slice(0, 2)],
    // twice as large and twice as fast: only the diameter tells it from the first
    [{ diameter: 2, speed: 2, sides: [16, 8, 8] }, places.map((p) => p.map((x) => 2 * x)), speeds.map((v) => v.map((x) => 2 * x))],
    // flat, so with another number of directions
    [{}, places.map((p) => p.with(2, 2)), speeds.map((v) => v.with(2, 0))],
  ];
  const moved = [[{}, places.with(1, [3.5, 2, 2])], [{}, places, speeds.with(1, [0, 0.5, 0])]];
  const all = [make(), make(null), ...[...laid, ...moved].map((a) => make(...a))].map(digest);
  assert.equal(all.length, 11);
  assert.equal(new Set(all).size, all.length);
  const blob = make().snapshotWorld();
  for (const a of laid) {
    const w = make(...a);
    const before = Array.from(w.snapshotWorld());
    assert.throws(() => w.restoreWorld(blob), undefined, JSON.stringify(a));
    assert.deepEqual(Array.from(w.snapshotWorld()), before);
  }
  // places and speeds are state
  for (const a of moved) {
    const other = make(...a);
    other.restoreWorld(blob);
    assert.equal(digest(other), all[0]);
  }
});

test("the arguments of a box of atoms are checked and nothing is added on a refusal", () => {
  const w = new WasmPhysicsWorld();
  w.addDynamicBody(0, 5, 0, 1);
  const before = Array.from(w.snapshotWorld());
  const odd = [NaN, Infinity, -Infinity, 1e300];
  const good = [[2, 2, 2], [4, 2, 2], [6, 2, 2]];
  const none = good.map(() => [0, 0, 0]);
  const row = (n, far = 1) => Array.from({ length: n }, (_, k) => [far * (k % 64) + 0.5, far * Math.floor(k / 64) + 0.5, 1]);
  const outside = [
    ...[0, -1, 1025, 1 / 65, ...odd].map((diameter) => [good, none, { diameter, sides: [8, 4, 4].map((l) => l * (diameter > 0 && diameter < 2000 ? diameter : 1)) }]),
    ...[0, -1, 65, 1 / 1025, ...odd].map((speed) => [good, none, { speed }]),
    ...[0, 1, 2].flatMap((c) => [3.59, 64.1, 0, -8, ...odd].map((l) => [good, none, { sides: [8, 4, 4].with(c, l) }])),
    // more than 4096 cells for three atoms
    [good, none, { sides: [31, 31, 31] }],
    ...[0, 1, 2].flatMap((c) => [-0.01, [8, 4, 4][c], ...odd].map((x) => [good.with(1, good[1].with(c, x)), none])),
    ...[0, 1, 2].flatMap((c) => [12.01, -12.01, ...odd].map((v) => [good, none.with(1, none[1].with(c, v))])),
    // too near: beside each other, and through the side
    [[[2, 2, 2], [2.87, 2, 2]], none.slice(1)],
    [[[0.4, 2, 2], [7.53, 2, 2]], none.slice(1)],
    // 3.01 an atom, in motion alone
    [good, none.map((_, k) => [(k % 2 ? 1 : -1) * Math.sqrt(6.02), 0, 0])],
    [[], []], [good.slice(0, 1), none.slice(0, 1)],
    [row(257), row(257).map(() => [0, 0, 0]), { sides: [64, 9, 4], speed: 1 / 1024 }],
  ];
  assert.ok(outside.length > 60);
  for (const a of outside) assert.equal(addAtoms(w, ...a), undefined, JSON.stringify(a).slice(0, 160));
  for (const [n, m] of [[9, 6], [6, 9], [8, 8], [9, 0]]) {
    const list = Float64Array.from(good.flat());
    assert.equal(w.addAtomBox(1, 1, 8, 4, 4, list.slice(0, n), new Float64Array(m)), undefined, `${n} ${m}`);
  }
  assert.deepEqual(Array.from(w.snapshotWorld()), before);
  // there are no atoms, and another resident is none either
  assert.equal(w.addDragMedium(1, 0, 0, 0, Uint32Array.of(0), Float64Array.of(1)), 0);
  const drag = Array.from(w.snapshotWorld());
  for (const i of [0, 1, 2 ** 32 - 1]) {
    assert.deepEqual([w.atomPositions(i), w.atomState(i), w.heatAtoms(i, 1)], [undefined, undefined, false]);
    assert.throws(() => w.atomsStopped(i), (e) => e instanceof Error && e.name === "index", `${i}`);
  }
  assert.deepEqual(Array.from(w.snapshotWorld()), drag);
  // the ends of the ranges are taken: each in a world of its own
  const taken = [
    [good, none, { speed: 1 / 1024 }], [good, none, { speed: 64 }],
    [good, none, { sides: [64, 4, 4] }], [good, none, { sides: [8, 3.6000001, 4] }], [good, none, { sides: [28.8, 28.8, 28.8] }],
    [good.with(1, [0, 0, 0]), none], [good, none.with(1, [2.9, 0, 0])],
    // the pair alone would hold 11.4, and there are five to share it
    [[2, 2.875, 6, 9, 12].map((x) => [x, 2, 2]), [0, 0, 0, 0, 0].map(() => [0, 0, 0]), { sides: [16, 4, 4] }],
    [good, none.map((_, k) => [(k % 2 ? 1 : -1) * Math.sqrt(5.98), 0, 0])],
    [row(256), row(256).map(() => [0, 0, 0]), { sides: [64, 8, 4], speed: 1 / 64 }],
  ];
  for (const a of taken) {
    const own = new WasmPhysicsWorld();
    assert.equal(addAtoms(own, ...a), 0, JSON.stringify(a).slice(0, 160));
    assert.equal(own.atomsStopped(0), undefined);
  }
});

// oracle: the charge of 27 atoms with 351 pairs, all of them near, in 8 cells
test("boxes of atoms share the budget, and a step too long for them leaves the world as it was", () => {
  const step = Math.ceil((27 * 23094 + 351 * 7056 + 351 * 67 + 8 * 26) / 1024);
  const steps = (speed) => Math.floor((speed * 128) / 60) + 1;
  const three = (w, speed) => addAtoms(w, lattice(3), undefined, { ...cubeOf(3), speed });
  // the fastest clock that fits alone, on a grid of a quarter
  let most = 0.25;
  while (step * steps(most + 0.25) <= 65536) most += 0.25;
  assert.ok(most > 1 && most < 64, `${most}`);
  assert.equal(three(new WasmPhysicsWorld(), most), 0);
  assert.equal(three(new WasmPhysicsWorld(), most + 0.25), undefined);
  const w = new WasmPhysicsWorld();
  const boxes = Math.floor(65536 / (step * steps(1)));
  assert.ok(boxes > 1 && boxes < 200, `${boxes}`);
  for (let i = 0; i < boxes; i++) assert.equal(three(w, 1), i);
  assert.equal(three(w, 1), undefined);
  // the substeps of the world do not count for them
  w.setSubsteps(200);
  w.setSubsteps(1);
  const before = Array.from(w.snapshotWorld());
  assert.ok(boxes * step * 128 > 65536);
  for (const [dt, says] of [[1, `${boxes * step * 128} units of work`], [1e9, "units of work"], [9e18, "units of work"]]) {
    assert.throws(() => w.step(dt), (e) => e.name === "StepError" && e.message.includes(says) && e.message.includes("65536") && e.message.includes("(world written: false)"), `${dt}`);
    assert.deepEqual(Array.from(w.snapshotWorld()), before);
  }
  for (let i = 0; i < 10; i++) w.step(DT);
  assert.equal(atomsOf(w, 0).steps, 21);
});

// ---- boxes that melt (addMeltingBox)

// ice and water in cells of 2 mm, closed, a second of the box in a second of the world
const ICE = { cell: 0.002, solid: [2.2, 1.93e6], liquid: [0.6, 4.19e6], latent: 3.06e8, point: 0, pace: 1, walls: [undefined, undefined, undefined, undefined, undefined, undefined] };
const meltCells = (n) => Array.from({ length: n[0] * n[1] * n[2] }, (_, i) => [i % n[0], Math.floor(i / n[0]) % n[1], Math.floor(i / (n[0] * n[1]))]);
const addMelt = (w, n, at, o = {}) => {
  const t = { ...ICE, ...o };
  return w.addMeltingBox(...n, t.cell, ...t.solid, ...t.liquid, t.latent, t.point, t.pace, t.walls, Float64Array.from(meltCells(n).map(at)));
};
const meltOf = (w, i) => {
  const [time, owed, steps, solid, walls, hand] = w.meltState(i);
  return { time, owed, steps, solid, walls, hand };
};
const meltStep = (o = {}) => {
  const t = { ...ICE, ...o };
  return t.cell ** 2 / (10 * Math.max(t.solid[0] / t.solid[1], t.liquid[0] / t.liquid[1]));
};
// the solid part of the cells, out of the lattice with its layer around the box
const solidOf = (w, i, n) => {
  const v = w.meltSolid(i);
  assert.equal(v.length, (n[0] + 2) * (n[1] + 2) * (n[2] + 2));
  return meltCells(n).map(([x, y, z]) => v[((z + 1) * (n[1] + 2) + y + 1) * (n[0] + 2) + x + 1]);
};

// oracle: with nothing left to melt the same heat flows through every face, so conductivity times
// temperature falls along a straight line from one wall to the other, the front where it is 0
test("between a warm and a cold wall the box comes to rest on a straight line", () => {
  const o = { solid: [2.2, 2e6], liquid: [0.6, 2e6], latent: 1e7 };
  for (const axis of [0, 1, 2]) {
    const n = [8, 8, 8].with(axis, 16);
    const walls = ICE.walls.with(2 * axis, 30).with(2 * axis + 1, -20);
    const w = new WasmPhysicsWorld();
    assert.equal(addMelt(w, n, (p) => (p[axis] < 6 ? 10 : -5), { ...o, walls, pace: 30 * meltStep(o) * 60 }), 0);
    for (let i = 0; i < 300; i++) w.step(1 / 60);
    const at = (d) => 18 - (62 / 16) * (d + 0.5);
    const [solid, warm] = [solidOf(w, 0, n), w.meltTemperature(0)];
    meltCells(n).forEach((p, i) => {
      const flow = at(p[axis]);
      near(warm[i], flow / (flow > 0 ? 0.6 : 2.2), 1e-6, `${axis}: ${p}`);
      assert.equal(solid[i], flow > 0 ? 0 : 1);
    });
    near(meltOf(w, 0).solid, 11 * 64 * 0.002 ** 3, 1e-15, "solid volume");
  }
});

// oracle: Neumann's solution of a front that leaves a wall held at 20 in ice at 0. With no heat in
// the cold side the depth is 2 L sqrt(a t), L the root of L sqrt(pi) exp(L^2) erf(L) = heat of the
// melt at the wall / latent heat. Allowed, in cells at the depth x: 1/(8 x) for the melting cell and
// a quarter of that heat for a profile shifted by half a cell
test("a melting front moves away from a warm wall as Neumann's solution says", () => {
  const erf = (x) => { let [t, s] = [x, x]; for (let k = 1; k < 60; k++) { t *= -(x * x) / k; s += t / (2 * k + 1); } return (2 / Math.sqrt(Math.PI)) * s; };
  const heat = (20 * 4.19e6) / 3.06e8;
  let [low, high] = [1e-6, 1];
  for (let k = 0; k < 80; k++) {
    const m = (low + high) / 2;
    if (m * Math.sqrt(Math.PI) * Math.exp(m * m) * erf(m) < heat) low = m;
    else high = m;
  }
  const n = [8, 8, 8];
  const w = new WasmPhysicsWorld();
  const pace = 60 * 60 * meltStep();
  assert.equal(addMelt(w, n, () => 0, { walls: ICE.walls.with(5, 20), pace }), 0);
  let compared = 0;
  for (;;) {
    w.step(1 / 60);
    const s = meltOf(w, 0);
    const x = (2 * low * Math.sqrt((0.6 / 4.19e6) * s.time)) / 0.002;
    if (x > 4) break;
    if (x < 1) continue;
    near(8 - s.solid / (64 * 0.002 ** 3), x, 1 / (8 * x) + heat / 4, `depth at ${s.time}`);
    compared++;
  }
  assert.ok(compared > 30, `${compared}`);
  // it came from the high wall of z
  solidOf(w, 0, n).forEach((s, i) => assert.equal(s < 0.5, Math.floor(i / 64) > 3));
});

// oracle: the heat of the cells, counted from temperatures and solid parts
test("the heat of a melting box is what the walls and the hand gave", () => {
  const n = [9, 8, 10];
  const w = new WasmPhysicsWorld();
  const at = ([x, y, z]) => ((x * 5 + y * 3 + z * 7) % 11) * 3 - 20;
  assert.equal(addMelt(w, n, at, { walls: [25, undefined, undefined, -15, undefined, undefined], pace: 40 }), 0);
  const count = () => {
    const [solid, warm] = [solidOf(w, 0, n), w.meltTemperature(0)];
    return sum(solid.map((s, i) => (warm[i] < 0 ? 1.93e6 * warm[i] : (1 - s) * 3.06e8 + 4.19e6 * warm[i]))) * 0.002 ** 3;
  };
  const start = count();
  // the seven cells whose centres are within a cell of the middle one's
  assert.equal(w.warmMelt(0, 0.009, 0.009, 0.009, 0.0021, 7), true);
  near(count() - start, 7, 1e-9, "after the hand");
  assert.deepEqual([meltOf(w, 0).walls, meltOf(w, 0).steps], [0, 0]);
  near(meltOf(w, 0).hand, 7, 1e-9, "the hand's ledger");
  assert.equal(w.warmMelt(0, 0.009, 0.009, 0.009, 1, -30), true);
  for (let i = 0; i < 200; i++) w.step(DT);
  const s = meltOf(w, 0);
  near(s.hand, -23, 1e-9, "the hand's ledger after taking");
  assert.ok(Math.abs(s.walls) > 1, `${s.walls}`);
  near(count() - start, s.walls + s.hand, 1e-8, "after a run");
  near(s.solid, sum(solidOf(w, 0, n)) * 0.002 ** 3, 1e-15, "solid volume");
});

test("a melting box is the same however the time is cut, and the rest is owed", () => {
  const run = (dt, k) => {
    const w = new WasmPhysicsWorld();
    assert.equal(addMelt(w, [8, 8, 9], ([x, y]) => (x + y) % 5 - 2, { pace: 40.5, walls: ICE.walls.with(2, 12) }), 0);
    for (let i = 0; i < k; i++) w.step(dt);
    return [Array.from(w.meltTemperature(0)), Array.from(w.meltSolid(0)), meltOf(w, 0)];
  };
  const one = run(1 / 128, 96);
  const h = meltStep();
  assert.equal(one[2].steps, Math.floor((0.75 * 40.5) / h));
  near(one[2].time, one[2].steps * h, 1e-9, "time");
  near(one[2].time + one[2].owed, 0.75 * 40.5, 1e-12, "time and owed");
  for (const [dt, k] of [[1 / 32, 24], [1 / 512, 384], [3 / 256, 64]]) assert.deepEqual(run(dt, k), one, `${dt}`);
  // a pace of 0 stands still
  const still = new WasmPhysicsWorld();
  assert.equal(addMelt(still, [8, 8, 8], () => -1, { pace: 0, walls: ICE.walls.with(0, 50) }), 0);
  still.step(1);
  assert.deepEqual([meltOf(still, 0).steps, meltOf(still, 0).owed], [0, 0]);
});

// oracle: the volume inside the triangles against the sum of the solid parts, and the lattice between
// whose points every corner of the surface has to lie at a half
test("the surface of the solid is closed, holds its volume and lies where a cell is half solid", () => {
  const n = [12, 13, 14];
  const ice = ([x, y, z]) => x >= 2 && x < 10 && y >= 2 && y < 10 && z >= 3 && z < 11;
  const make = () => {
    const w = new WasmPhysicsWorld();
    assert.equal(addMelt(w, n, (p) => (ice(p) ? -5 : 18), { pace: 20 * meltStep() * 60 }), 0);
    return w;
  };
  const [w, quiet] = [make(), make()];
  let [compared, worst, left] = [0, 0, 512];
  for (let k = 0; k < 60; k++) {
    const { positions, triangles } = w.meltSurface(0);
    assert.ok(positions instanceof Float64Array && triangles instanceof Uint32Array);
    const edges = new Set();
    const p = (i) => positions.subarray(3 * i, 3 * i + 3);
    let volume = 0;
    for (let t = 0; t < triangles.length; t += 3) {
      const [i, j, l] = triangles.subarray(t, t + 3);
      for (const e of [`${i},${j}`, `${j},${l}`, `${l},${i}`]) {
        assert.ok(!edges.has(e), e);
        edges.add(e);
      }
      const [a, b, c] = [p(i), p(j), p(l)];
      volume += (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6;
    }
    for (const e of edges) assert.ok(edges.has(e.split(",").reverse().join(",")), e);
    const lattice = w.meltSolid(0);
    const part = ([x, y, z]) => lattice[(z * (n[1] + 2) + y) * (n[0] + 2) + x];
    for (let i = 0; i < positions.length / 3; i++) {
      // counted from the first point of the lattice, half a cell outside the box
      const at = Array.from(p(i), (x) => x / 0.002 + 0.5);
      const low = at.map((x) => Math.floor(x + 1e-9));
      const past = at.map((x, c) => x - low[c]);
      const f = Math.max(...past);
      assert.ok(past.every((x) => Math.abs(x) < 1e-9 || Math.abs(x - f) < 1e-9), `${at}`);
      const there = part(low) * (1 - f) + part(low.map((x, c) => x + (past[c] > 1e-9 ? 1 : 0))) * f;
      near(there, 0.5, 1e-6, `${at}`);
    }
    left = sum(solidOf(w, 0, n));
    if (triangles.length > 0) worst = Math.max(worst, Math.abs(volume / 0.002 ** 3 - left) / 512);
    compared += triangles.length;
    for (const x of [w, quiet]) for (let i = 0; i < 5; i++) x.step(1 / 60);
  }
  assert.ok(compared > 10000 && left < 440, `${compared} ${left}`);
  assert.ok(worst > 0 && worst <= 0.06, `${worst}`);
  // looking at it changes nothing
  assert.deepEqual(Array.from(w.snapshotWorld()), Array.from(quiet.snapshotWorld()));
  // nothing solid, no surface; but there is a box
  const none = new WasmPhysicsWorld();
  assert.equal(addMelt(none, [8, 8, 8], () => 1), 0);
  assert.deepEqual([none.meltSurface(0).positions.length, none.meltSurface(0).triangles.length], [0, 0]);
  assert.equal(none.meltSurface(1), undefined);
});

test("warming that is refused says why and leaves the box as it was", () => {
  const w = new WasmPhysicsWorld();
  assert.equal(addMelt(w, [8, 8, 8], () => -10), 0);
  const blob = Array.from(w.snapshotWorld());
  const refused = (a, name) => {
    assert.throws(() => w.warmMelt(0, ...a), (e) => e instanceof Error && e.name === name && e.message.length > 0, `${a} ${name}`);
    assert.deepEqual(Array.from(w.snapshotWorld()), blob);
  };
  const m = 0.009;
  refused([m, m, m, -0.001, 1], "miss");
  refused([-1, m, m, 0.5, 1], "miss");
  refused([0.008, 0.008, 0.008, 0.001, 1], "miss");
  // one cell: 8e-9 m^3 take 36.0 J from -10 to 1000 above the melting point, and give 15.3 J down to 1000 below
  refused([m, m, m, 0, 36.2], "limit");
  refused([m, m, m, 0, -15.4], "limit");
  for (const k of [0, 1, 2, 3, 4]) for (const x of [NaN, Infinity, -Infinity, 1e300]) refused([m, m, m, 0.01, 1].with(k, x), "range");
  refused([2 ** 20 + 1, m, m, 1, 1], "range");
  assert.equal(w.warmMelt(0, m, m, m, 0, 36), true);
  assert.equal(w.warmMelt(0, m, m, m, 0, -51), true);
});

function meltingBoxes() {
  const w = new WasmPhysicsWorld();
  w.addDynamicBody(0, 5, 0, 2);
  const mixed = Float64Array.from({ length: 720 }, (_, i) => ((i * 7 + 3) % 9) * 4 - 20);
  assert.equal(w.addMeltingBox(10, 8, 9, 0.00390625, 2.25, 2e6, 0.625, 4e6, 3e8, 0.25, 64, [20, undefined, undefined, -12.5, undefined, 4], mixed), 0);
  assert.equal(addMelt(w, [8, 8, 8], () => -2, { pace: 16.5 }), 1);
  let step = 0;
  const run = (n) => {
    for (const end = step + n; step < end; step++) {
      if (step === 20) assert.equal(w.warmMelt(0, 0.02, 0.015, 0.017, 0.008, 40), true);
      if (step === 50) assert.equal(w.warmMelt(1, 0.008, 0.008, 0.008, 0.005, 30), true);
      w.step(DT);
    }
  };
  return { w, run };
}

// oracle: binding_api::tests::the_melting_boxes_end_on_the_pinned_digest runs the same scene natively
test("the melting boxes' digest is the golden the native platforms compute", () => {
  const { w, run } = meltingBoxes();
  run(90);
  assert.equal(Buffer.from(w.stateDigest()).toString("hex"), "0c06e4dfcbb8108fe979b6218b08533ce85973b01581361126e44c9eef3b12ba");
});

test("melting boxes rewind to the same bits, in their own world and in a fresh one", () => {
  const { w, run } = meltingBoxes();
  run(20);
  assert.equal(w.warmMelt(0, 0.02, 0.015, 0.017, 0.008, 40), true);
  const blob = w.snapshotWorld();
  const go = (x) => { for (let i = 0; i < 40; i++) x.step(DT); return Array.from(x.snapshotWorld()); };
  const later = go(w);
  assert.notDeepEqual(later, Array.from(blob));
  w.restoreWorld(blob);
  assert.deepEqual(Array.from(w.snapshotWorld()), Array.from(blob));
  assert.deepEqual(go(w), later);
  const fresh = meltingBoxes();
  fresh.w.restoreWorld(blob);
  assert.deepEqual(go(fresh.w), later);
});

test("a world with another melting box is another world, and takes no snapshot of this one", () => {
  const at = ([x, y, z]) => ((x + 2 * y + 3 * z) % 7) * 2 - 8;
  const make = (o = {}, n = [8, 9, 10], start = at) => {
    const w = new WasmPhysicsWorld();
    if (o !== null) assert.equal(addMelt(w, n, start, { pace: 30, walls: [5, undefined, undefined, -5, undefined, undefined], ...o }), 0, JSON.stringify(o));
    w.step(DT);
    return w;
  };
  const digest = (w) => Buffer.from(w.stateDigest()).toString("hex");
  const laid = [
    [{ cell: 0.0021 }], [{ solid: [2.3, 1.93e6] }], [{ solid: [2.2, 1.94e6] }], [{ liquid: [0.7, 4.19e6] }], [{ liquid: [0.6, 4.2e6] }],
    [{ latent: 3.1e8 }], [{ point: 1 }], [{ pace: 31 }], [{ walls: [6, undefined, undefined, -5, undefined, undefined] }],
    [{ walls: [5, undefined, undefined, -5, 5, undefined] }], [{ walls: [undefined, 5, undefined, -5, undefined, undefined] }], [{}, [9, 8, 10]],
  ];
  const moved = [[{}, [8, 9, 10], (p) => at(p) + (p[0] === 3 ? 1 : 0)]];
  const all = [make(), make(null), ...[...laid, ...moved].map((a) => make(...a))].map(digest);
  assert.equal(all.length, 15);
  assert.equal(new Set(all).size, all.length);
  const blob = make().snapshotWorld();
  for (const a of laid) {
    const w = make(...a);
    const before = Array.from(w.snapshotWorld());
    assert.throws(() => w.restoreWorld(blob), undefined, JSON.stringify(a));
    assert.deepEqual(Array.from(w.snapshotWorld()), before);
  }
  // the heat is state
  const other = make(...moved[0]);
  other.restoreWorld(blob);
  assert.equal(digest(other), all[0]);
});

test("the arguments of a melting box are checked and nothing is added on a refusal", () => {
  const w = new WasmPhysicsWorld();
  w.addDynamicBody(0, 5, 0, 1);
  const before = Array.from(w.snapshotWorld());
  const odd = [NaN, Infinity, -Infinity, 1e300];
  const eight = [8, 8, 8];
  const cold = () => -1;
  const pairs = (name) => [0, 1].flatMap((k) => [[0.0099, 1001], [0.99e5, 1.01e7]][k].concat(0, -1, odd).map((v) => [eight, cold, { [name]: ICE[name].with(k, v) }]));
  const outside = [
    ...[0, 1, 2].flatMap((c) => [0, 7, 25].map((n) => [eight.with(c, n), cold])),
    ...[0.99e-4, 1.01, 0, -1, ...odd].map((cell) => [eight, cold, { cell }]),
    ...pairs("solid"), ...pairs("liquid"),
    ...[0.99e6, 1.01e10, 0, -1, ...odd].map((latent) => [eight, cold, { latent }]),
    ...[10001, -10001, ...odd].map((point) => [eight, () => point, { point }]),
    ...[-0.01, 100001, ...odd].map((pace) => [eight, cold, { pace }]),
    ...[0, 1, 2, 3, 4, 5].flatMap((k) => [1000.1, -1000.1, ...odd].map((t) => [eight, cold, { walls: ICE.walls.with(k, t) }])),
    ...[1000.1, -1000.1, ...odd].map((t) => [eight, ([x, y, z]) => (x + y + z === 9 ? t : -1)]),
    // six walls and numbers in them, no more, no less
    ...[[], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6, 7], ICE.walls.with(2, "3"), ICE.walls.with(2, null)].map((walls) => [eight, cold, { walls }]),
  ];
  assert.ok(outside.length > 100);
  for (const a of outside) assert.equal(addMelt(w, ...a), undefined, JSON.stringify([a[0], a[2]]));
  for (const length of [0, 511, 513]) assert.equal(w.addMeltingBox(...eight, 0.002, 2.2, 1.93e6, 0.6, 4.19e6, 3.06e8, 0, 1, ICE.walls, new Float64Array(length).fill(-1)), undefined, `${length}`);
  // a solid of 7 cells along an axis, and a crumb
  for (const start of [([x]) => (x < 7 ? -1 : 1), ([, y]) => (y > 0 ? -1 : 1), ([, , z]) => (z < 7 ? 0 : 1), ([x, y, z]) => (x + y + z ? 1 : -1)]) {
    assert.throws(() => addMelt(w, eight, start), (e) => e instanceof Error && e.name === "small" && e.message.length > 0);
  }
  assert.deepEqual(Array.from(w.snapshotWorld()), before);
  // there is no box, and another resident is none either
  assert.equal(w.addDragMedium(1, 0, 0, 0, Uint32Array.of(0), Float64Array.of(1)), 0);
  const drag = Array.from(w.snapshotWorld());
  for (const i of [0, 1, 2 ** 32 - 1]) {
    assert.deepEqual([w.meltSurface(i), w.meltSolid(i), w.meltTemperature(i), w.meltState(i), w.warmMelt(i, 0, 0, 0, 1, 1)], [undefined, undefined, undefined, undefined, false]);
  }
  assert.deepEqual(Array.from(w.snapshotWorld()), drag);
  // the ends of the ranges are taken: each in a world of its own
  const taken = [
    [[24, 24, 24], cold, { pace: 0 }], [[24, 8, 8], cold], [eight, () => 0], [eight, () => 1],
    [eight, cold, { cell: 1.0001e-4, pace: 0 }], [eight, cold, { cell: 1 }], [eight, cold, { solid: [0.0101, 1e5] }], [eight, cold, { liquid: [1000, 1e7] }],
    [eight, cold, { latent: 1e6 }], [eight, cold, { latent: 1e10 }], [eight, () => 9000, { point: 10000 }], [eight, () => -10000, { point: -10000 }],
    [eight, cold, { pace: 1e5, cell: 1 }], [eight, cold, { walls: [1000, -1000, 1000, -1000, 1000, -1000] }],
  ];
  for (const a of taken) assert.equal(addMelt(new WasmPhysicsWorld(), ...a), 0, JSON.stringify([a[0], a[2]]));
});

// oracle: the charge of a step, from the cells, the cells at held walls and the step itself
test("melting boxes share the budget, and a step too long for them leaves the world as it was", () => {
  const charge = (cells, held) => Math.ceil((cells * 348 + held * 31 + 11719) / 1024);
  const steps = (pace) => Math.floor(pace / 60 / meltStep()) + 1;
  const walls = ICE.walls.with(0, 3).with(3, -3);
  const add = (w, pace, n = [8, 9, 10]) => addMelt(w, n, () => -1, { pace, walls });
  const step = charge(720, 90 + 80);
  // the largest pace that fits alone, in whole numbers
  let most = 1;
  while (step * steps(most + 1) <= 65536) most++;
  assert.ok(most > 100 && most < 100000, `${most}`);
  assert.equal(add(new WasmPhysicsWorld(), most), 0);
  assert.equal(add(new WasmPhysicsWorld(), most + 1), undefined);
  const w = new WasmPhysicsWorld();
  const boxes = Math.floor(65536 / (step * steps(50)));
  assert.ok(boxes > 1 && boxes < 200, `${boxes}`);
  for (let i = 0; i < boxes; i++) assert.equal(add(w, 50), i);
  assert.equal(add(w, 50), undefined);
  // the substeps of the world do not count for them
  w.setSubsteps(200);
  w.setSubsteps(1);
  const before = Array.from(w.snapshotWorld());
  const work = boxes * step * Math.floor(50 / meltStep());
  assert.ok(work > 65536);
  for (const [dt, says] of [[1, `${work} units of work`], [1e9, "units of work"], [9e18, "units of work"]]) {
    assert.throws(() => w.step(dt), (e) => e.name === "StepError" && e.message.includes(says) && e.message.includes("65536") && e.message.includes("(world written: false)"), `${dt}`);
    assert.deepEqual(Array.from(w.snapshotWorld()), before);
  }
  for (let i = 0; i < 10; i++) w.step(DT);
  assert.equal(meltOf(w, 0).steps, Math.floor((10 * 50) / 60 / meltStep()));
});

// ---- strips of two metals (addBimetalStrip)

// brass and steel, half a millimetre each, 100 mm long, bonded at 20, a second of the strip in a
// second of the world; a layer is thickness, modulus, expansion, conductivity, capacity
const STRIP = { left: [0.0005, 1e11, 1.9e-5, 110, 3.2e6], right: [0.0005, 2e11, 1.2e-5, 50, 3.8e6], length: 0.1, coil: 0, loss: 10, bonded: 20, air: 20, pace: 1, first: undefined, last: undefined };
// 2^-30 past a limit: far more than the rounding of a decimal number
const BEYOND = 1 + 2 ** -30;
// strips exactly on a limit that combines two numbers: the refusal, the elements, and the numbers a part past it
const alike = (thickness, conductivity = 50) => ({ left: [thickness, 1e11, 1e-5, conductivity, 3e6], right: [thickness, 1e11, 1e-5, 1000, 3e6] });
const STRIP_LIMITS = [
  ...[[0.0001, 0.0008, 0.009], [0.0003, 0.0004, 0.007], [0.001, 0.001, 0.02]].map(([a, b, length]) => [undefined, 64, (part) => ({ left: STRIP.left.with(0, a), right: STRIP.right.with(0, b), length: length / part })]),
  ...[[2500, 0.001, 50], [700, 0.0015, 21]].map(([loss, each, k]) => ["thick", 64, (part) => ({ ...alike(each, k), loss: loss * part })]),
  ...[[25, 0.001], [50, 0.0005], [100, 0.00025], [-50, 0.0005]].map(([coil, each]) => ["bent", 64, (part) => ({ ...alike(each), coil: coil * part })]),
  ...[[40, 0.1], [100, 0.04]].map(([coil, length]) => ["coarse", 8, (part) => ({ ...alike(0.0001), coil, length: length * part })]),
];
const addStrip = (w, temperatures, o = {}) => {
  const t = { ...STRIP, ...o };
  return w.addBimetalStrip(Float64Array.from(t.left), Float64Array.from(t.right), t.length, t.coil, t.loss, t.bonded, t.air, t.pace, t.first, t.last, Float64Array.from(temperatures));
};
const evenly = (n, t) => new Array(n).fill(t);
const stripOf = (w, i) => {
  const [time, owed, steps, ends, air, hand] = w.stripState(i);
  return { time, owed, steps, ends, air, hand };
};
// heat for a kelvin and conductance along the strip, for a metre of width
const stripSums = (o = {}) => {
  const t = { ...STRIP, ...o };
  return [4, 3].map((k) => t.left[0] * t.left[k] + t.right[0] * t.right[k]);
};
const stripStep = (n, o = {}) => {
  const t = { ...STRIP, ...o };
  const [C, Q] = stripSums(o);
  return Math.min(((t.length / n) ** 2 * C) / (10 * Q), C / (20 * t.loss));
};

// oracle: Timoshenko's curvature of 1925, 6 (a2 - a1) dT (1 + m)^2 / (h (3 (1 + m)^2 + (1 + m n) (m^2 + 1 / (m n))))
// with m and n the ratios of thickness and modulus, h the whole thickness; an arc of that curvature.
// Allowed: straight sides of an arc put a point off by (2/K) (1 / sinc(K ds / 2) - 1) at most
test("an evenly warm strip is the arc of the 1925 formula", () => {
  for (const [o, n] of [[{}, 64], [{ left: [0.0003, 7e10, 2.3e-5, 200, 2.4e6] }, 100], [{ left: STRIP.right, right: STRIP.left }, 64], [{ coil: 4 }, 64]]) {
    const t = { ...STRIP, ...o };
    const [m, e] = [t.left[0] / t.right[0], t.left[1] / t.right[1]];
    const h = t.left[0] + t.right[0];
    const bend = (6 * (t.right[2] - t.left[2]) * 100 * (1 + m) ** 2) / (h * (3 * (1 + m) ** 2 + (1 + m * e) * (m * m + 1 / (m * e))));
    const K = t.coil + bend;
    const w = new WasmPhysicsWorld();
    assert.equal(addStrip(w, evenly(n, 120), o), 0);
    const shape = w.stripShape(0);
    assert.equal(shape.length, 3 * (n + 1));
    assert.deepEqual(Array.from(shape.slice(0, 3)), [0, 0, 0]);
    const turn = (K * t.length) / n / 2;
    const off = Math.abs((2 / K) * (turn / Math.sin(turn) - 1)) + 1e-12;
    for (let k = 1; k <= n; k++) {
      const s = (t.length * k) / n;
      near(shape[3 * k], Math.sin(K * s) / K, off, `x at ${k}`);
      near(shape[3 * k + 1], (1 - Math.cos(K * s)) / K, off, `y at ${k}`);
      near(shape[3 * k + 2], K * s, 1e-11, `angle at ${k}`);
    }
  }
});

// oracle: C dT/dt = -2 h (T - air). Allowed: explicit steps of k = 2 h dt / C lose n k^2 / 2 of the
// excess at most, for k <= 1/10 times 1 / (1 - k)
test("an even strip cools as its two faces let it", () => {
  const w = new WasmPhysicsWorld();
  assert.equal(addStrip(w, evenly(16, 220), { pace: 60, loss: 40, air: 20 }), 0);
  for (let i = 0; i < 60; i++) w.step(DT);
  const { time, steps, air, ends, hand } = stripOf(w, 0);
  assert.ok(steps > 100 && time > 50);
  const [C] = stripSums();
  const k = (2 * 40 * stripStep(16, { loss: 40 })) / C;
  const want = 20 + 200 * Math.exp((-2 * 40 * time) / C);
  for (const t of w.stripTemperature(0)) near(t, want, (200 * steps * k * k) / 2 / (1 - k), "temperature");
  assert.ok(want < 120, `${want}`);
  near(air, C * 0.1 * (w.stripTemperature(0)[0] - 220), 1e-9, "the air's ledger");
  assert.deepEqual([ends, hand], [0, 0]);
});

// oracle: the heat counted from the temperatures
test("the heat of a strip is what the ends, the air and the hand gave", () => {
  const w = new WasmPhysicsWorld();
  const start = evenly(40, 0).map((_, i) => ((i * 7) % 11) * 10);
  assert.equal(addStrip(w, start, { first: 200, last: -30, air: 5, pace: 5 }), 0);
  const [C] = stripSums();
  const heat = (t) => C * (0.1 / 40) * Array.from(t).reduce((a, b) => a + b, 0);
  const before = heat(start);
  // elements 10 to 19 have their middles from 0.02625 to 0.04875
  assert.equal(w.warmStrip(0, 0.025, 0.05, 700), true);
  const warmed = w.stripTemperature(0);
  warmed.forEach((t, i) => near(t - start[i], i >= 10 && i < 20 ? 700 / (C * 0.0025 * 10) : 0, 1e-9, `element ${i}`));
  near(stripOf(w, 0).hand, 700, 1e-9, "the hand's ledger");
  for (let i = 0; i < 30; i++) w.step(DT);
  assert.equal(w.setStripAir(0, 90), true);
  for (let i = 0; i < 30; i++) w.step(DT);
  assert.equal(w.warmStrip(0, 0, 0.01, -40), true);
  const s = stripOf(w, 0);
  assert.ok(s.ends !== 0 && s.air !== 0 && s.steps > 20);
  near(heat(w.stripTemperature(0)) - before, s.ends + s.air + s.hand, 1e-7, "heat");
});

test("a strip is the same however the time is cut, and the rest is owed", () => {
  const run = (frames) => {
    const w = new WasmPhysicsWorld();
    assert.equal(addStrip(w, evenly(64, 20).map((t, i) => t + (i % 5) * 30), { first: 300, pace: 3 }), 0);
    for (const dt of frames) w.step(dt);
    return [Array.from(w.stripTemperature(0)), Array.from(w.stripShape(0)), stripOf(w, 0)];
  };
  // sums of powers of two are exact in both
  const [a, b] = [run(evenly(64, 1 / 64)), run([0.5, 0.25, ...evenly(8, 1 / 32)])];
  assert.deepEqual(a, b);
  const h = stripStep(64);
  assert.equal(a[2].steps, Math.floor(3 / h));
  near(a[2].time + a[2].owed, 3, 1e-12, "time");
  assert.ok(a[2].owed >= 0 && a[2].owed < h);
  // at a pace of 0 the clock stands
  const still = new WasmPhysicsWorld();
  assert.equal(addStrip(still, evenly(64, 120), { pace: 0 }), 0);
  for (let i = 0; i < 10; i++) still.step(DT);
  assert.deepEqual([stripOf(still, 0).steps, stripOf(still, 0).owed], [0, 0]);
});

test("warming and new air that are refused say why and leave the strip as it was", () => {
  const w = new WasmPhysicsWorld();
  assert.equal(addStrip(w, evenly(64, 20)), 0);
  const blob = Array.from(w.snapshotWorld());
  const refused = (name, call) => {
    assert.throws(call, (e) => e instanceof Error && e.name === name && e.message.length > 0, name);
    assert.deepEqual(Array.from(w.snapshotWorld()), blob);
  };
  const warm = (...a) => () => w.warmStrip(0, ...a);
  refused("miss", warm(0.05, 0.04, 1));
  refused("miss", warm(-1, 0, 1));
  refused("miss", warm(0.101, 1, 1));
  // an element holds 3500 * 0.1 / 64 = 5.469 J for a kelvin
  refused("limit", warm(0, 0.0015, 5470));
  refused("limit", warm(0, 0.0015, -5470));
  for (const k of [0, 1, 2]) for (const x of [NaN, Infinity, -Infinity, 1e300]) refused("range", warm(...[0, 0.1, 1].with(k, x)));
  for (const t of [1020.001, -980.001]) refused("limit", () => w.setStripAir(0, t));
  for (const t of [NaN, Infinity, -Infinity, 1e300]) refused("range", () => w.setStripAir(0, t));
  assert.equal(w.warmStrip(0, 0, 0.0015, 5468), true);
  assert.equal(w.setStripAir(0, 1020), true);
  assert.equal(w.setStripAir(0, -980), true);
});

function strips() {
  const w = new WasmPhysicsWorld();
  w.addDynamicBody(0, 5, 0, 2);
  const layer = (expansion) => [0.0001220703125, 1.25e11, expansion, 64, 3.5e6];
  const mixed = Array.from({ length: 160 }, (_, i) => ((i * 7 + 3) % 9) * 4);
  assert.equal(addStrip(w, mixed, { left: layer(1.9073486328125e-6), right: layer(1.9073486328125e-5), length: 0.3125, coil: 64, loss: 12.5, bonded: 16, air: 20, pace: 2.5, first: 90 }), 0);
  assert.equal(addStrip(w, evenly(64, 150), { pace: 3.25 }), 1);
  let step = 0;
  const run = (n) => {
    for (const end = step + n; step < end; step++) {
      if (step === 20) assert.equal(w.warmStrip(0, 0.125, 0.1875, 500), true);
      if (step === 50) assert.equal(w.setStripAir(1, -40), true);
      w.step(DT);
    }
  };
  return { w, run };
}

// oracle: binding_api::tests::the_strips_end_on_the_pinned_digest runs the same scene natively
test("the strips' digest is the golden the native platforms compute", () => {
  const { w, run } = strips();
  run(90);
  assert.equal(Buffer.from(w.stateDigest()).toString("hex"), "0aca36ac1d5a2fd8dc01c99a7f8a44131a42fc100567d57cdb185767d757fcd0");
});

test("strips rewind to the same bits, in their own world and in a fresh one", () => {
  const { w, run } = strips();
  run(20);
  assert.equal(w.warmStrip(0, 0.125, 0.1875, 500), true);
  assert.equal(w.setStripAir(0, -7), true);
  const blob = w.snapshotWorld();
  const go = (x) => { for (let i = 0; i < 40; i++) x.step(DT); return Array.from(x.snapshotWorld()); };
  const later = go(w);
  assert.notDeepEqual(later, Array.from(blob));
  w.restoreWorld(blob);
  assert.deepEqual(Array.from(w.snapshotWorld()), Array.from(blob));
  assert.deepEqual(go(w), later);
  const fresh = strips();
  fresh.w.restoreWorld(blob);
  assert.deepEqual(go(fresh.w), later);
});

test("a world with another strip is another world, and takes no snapshot of this one", () => {
  const at = Array.from({ length: 32 }, (_, i) => 20 + ((i * 5) % 7) * 10);
  const make = (o = {}, start = at) => {
    const w = new WasmPhysicsWorld();
    if (o !== null) assert.equal(addStrip(w, start, { first: 60, pace: 6, ...o }), 0, JSON.stringify(o));
    w.step(DT);
    return w;
  };
  const digest = (w) => Buffer.from(w.stateDigest()).toString("hex");
  const laid = [
    ...["left", "right"].flatMap((side) => [0.0006, 1.5e11, 1.5e-5, 80, 3.5e6].map((v, k) => [{ [side]: STRIP[side].with(k, v) }])),
    [{ length: 0.11 }], [{ coil: 1 }], [{ loss: 11 }], [{ bonded: 21 }], [{ pace: 7 }], [{ first: 61 }], [{ first: undefined }], [{ last: 60 }], [{ first: undefined, last: 60 }],
    [{}, [...at, 20]],
  ];
  const moved = [[{}, at.with(3, 21)], [{ air: 21 }]];
  const all = [make(), make(null), ...[...laid, ...moved].map((a) => make(...a))].map(digest);
  assert.equal(all.length, 24);
  assert.equal(new Set(all).size, all.length);
  const blob = make().snapshotWorld();
  for (const a of laid) {
    const w = make(...a);
    const before = Array.from(w.snapshotWorld());
    assert.throws(() => w.restoreWorld(blob), undefined, JSON.stringify(a));
    assert.deepEqual(Array.from(w.snapshotWorld()), before);
  }
  // the heat and the air are state
  for (const a of moved) {
    const other = make(...a);
    other.restoreWorld(blob);
    assert.equal(digest(other), all[0]);
  }
});

test("the arguments of a strip are checked and nothing is added on a refusal", () => {
  const w = new WasmPhysicsWorld();
  w.addDynamicBody(0, 5, 0, 1);
  const before = Array.from(w.snapshotWorld());
  const odd = [NaN, Infinity, -Infinity, 1e300];
  const warm = evenly(64, 120);
  const layers = [[0.99e-5, 1.01e-2], [0.99e8, 1.01e12], [-1.01e-5, 3.01e-5], [0.0099, 1001], [0.99e5, 1.01e7]];
  const outside = [
    ...["left", "right"].flatMap((side) => layers.flatMap((ends, k) => [...ends, ...odd].map((v) => [warm, { [side]: STRIP[side].with(k, v) }]))),
    ...["left", "right"].flatMap((side) => [[], STRIP[side].slice(1), [...STRIP[side], 1]].map((v) => [warm, { [side]: v }])),
    ...[0.00099, 10.01, 0.0099, 0, -1, ...odd].map((length) => [warm, { length }]),
    // 2^-30 past 0.01
    ...["left", "right"].map((side) => [warm, { length: 1, [side]: STRIP[side].with(0, 0.01 * BEYOND) }]),
    ...STRIP_LIMITS.filter(([name]) => !name).map(([, n, at]) => [evenly(n, 20), at(BEYOND)]),
    ...odd.map((coil) => [warm, { coil }]),
    ...[-0.01, 10001, ...odd].map((loss) => [warm, { loss }]),
    ...[10001, -10001, ...odd].map((bonded) => [evenly(64, bonded), { bonded, air: bonded }]),
    ...[-0.01, 100001, ...odd].map((pace) => [warm, { pace }]),
    ...["air", "first", "last"].flatMap((name) => [1020.1, -980.1, ...odd].map((t) => [warm, { [name]: t }])),
    ...[1020.1, -980.1, ...odd].map((t) => [warm.with(40, t)]),
    ...[0, 7, 257].map((n) => [evenly(n, 120)]),
  ];
  assert.ok(outside.length > 100);
  for (const a of outside) assert.equal(addStrip(w, ...a), undefined, JSON.stringify([a[0].length, a[1]]));
  const refused = [
    // loss times thickness 1 against a tenth of 5
    ["thick", { loss: 1000, right: STRIP.right.with(3, 5) }],
    ["bent", { coil: 60 }], ["bent", { coil: -60 }], ["bent", { coil: 1e17 }],
    // 20 / m and the 10.5 of 1000 kelvins, on elements of 31 mm
    ["coarse", { coil: 20, length: 2 }],
    ...STRIP_LIMITS.filter(([name]) => name).map(([name, n, at]) => [name, at(BEYOND), evenly(n, 20)]),
  ];
  for (const [name, o, temperatures = warm] of refused) {
    assert.throws(() => addStrip(w, temperatures, o), (e) => e instanceof Error && e.name === name && e.message.length > 0, name);
  }
  assert.deepEqual(Array.from(w.snapshotWorld()), before);
  // there is no strip, and another resident is none either
  assert.equal(w.addDragMedium(1, 0, 0, 0, Uint32Array.of(0), Float64Array.of(1)), 0);
  const drag = Array.from(w.snapshotWorld());
  for (const i of [0, 1, 2 ** 32 - 1]) {
    assert.deepEqual([w.stripShape(i), w.stripTemperature(i), w.stripState(i), w.warmStrip(i, 0, 1, 1), w.setStripAir(i, 0)], [undefined, undefined, undefined, false, false]);
  }
  assert.deepEqual(Array.from(w.snapshotWorld()), drag);
  // the ends of the ranges are taken: each in a world of its own
  const taken = [
    [evenly(8, 20)], [evenly(256, 20), { pace: 0 }], [warm, { length: 0.0101 }], [evenly(256, 20), { length: 10 }], [warm, { loss: 0 }], [warm, { loss: 4900 }],
    [evenly(256, 20), { pace: 1e5, length: 10, left: STRIP.left.with(4, 1e7), right: STRIP.right.with(4, 1e7) }],
    [evenly(64, 11000), { bonded: 10000, air: 9000, first: 11000, last: 9000 }], [evenly(64, -11000), { bonded: -10000, air: -9000 }],
    [warm, { left: [1e-5, 1e8, -1e-5, 0.01, 1e5], loss: 0, pace: 0 }], [warm, { right: [1e-3, 1e12, 3e-5, 1000, 1e7] }],
    [warm, { length: 1, left: STRIP.left.with(0, 0.01) }], [warm, { length: 1, right: STRIP.right.with(0, 0.01) }],
    // exactly on the limits that combine two numbers
    ...STRIP_LIMITS.map(([, n, at]) => [evenly(n, 20), at(1)]),
  ];
  for (const a of taken) assert.equal(addStrip(new WasmPhysicsWorld(), ...a), 0, JSON.stringify([a[0].length, a[1]]));
});

// oracle: the charge, from the elements, the steps of the strip and one step of the world
test("strips share the budget, and a step too long for them leaves the world as it was", () => {
  const charge = (n, steps) => Math.ceil(((n * 255 + 805) * steps + 50304) / 1024);
  const steps = (pace) => Math.floor(pace / 60 / stripStep(64)) + 1;
  const add = (w, pace) => addStrip(w, evenly(64, 120), { pace });
  // the largest pace that fits alone, in whole numbers
  let most = 1;
  while (charge(64, steps(most + 1)) <= 65536) most++;
  assert.ok(most > 100 && most < 100000, `${most}`);
  assert.equal(add(new WasmPhysicsWorld(), most), 0);
  assert.equal(add(new WasmPhysicsWorld(), most + 1), undefined);
  const w = new WasmPhysicsWorld();
  const count = Math.floor(65536 / charge(64, steps(100)));
  assert.ok(count > 1 && count < 200, `${count}`);
  for (let i = 0; i < count; i++) assert.equal(add(w, 100), i);
  assert.equal(add(w, 100), undefined);
  // the substeps of the world do not count for them
  w.setSubsteps(200);
  w.setSubsteps(1);
  const before = Array.from(w.snapshotWorld());
  const work = count * charge(64, Math.floor(100 / stripStep(64)));
  assert.ok(work > 65536);
  for (const [dt, says] of [[1, `${work} units of work`], [1e9, "units of work"], [9e18, "units of work"]]) {
    assert.throws(() => w.step(dt), (e) => e.name === "StepError" && e.message.includes(says) && e.message.includes("65536") && e.message.includes("(world written: false)"), `${dt}`);
    assert.deepEqual(Array.from(w.snapshotWorld()), before);
  }
  for (let i = 0; i < 10; i++) w.step(DT);
  assert.equal(stripOf(w, 0).steps, Math.floor((10 * 100) / 60 / stripStep(64)));
});

// ---- lands that rivers cut as they rise (addRiverLand)

// a river 32 cells long in a land one cell wide, out at its lowest x; 1000 years in a step
const LAND = { nx: 32, nz: 1, cell: 100, erodibility: 0.0007, exponent: 0.4, creep: 0, uplift: 0.001, years: 1000, pace: 64000, open: [1, 0, 0, 0], sea: 0 };
const addLand = (w, heights, o = {}) => {
  const t = { ...LAND, ...o };
  return w.addRiverLand(t.nx, t.nz, t.cell, t.erodibility, t.exponent, t.creep, t.uplift, t.years, t.pace, Uint8Array.from(t.open), t.sea, Float64Array.from(heights));
};
const landOf = (w, i) => {
  const [years, owed, steps, start, uplift, rivers, creep, hand] = w.landState(i);
  return { years, owed, steps, start, uplift, rivers, creep, hand };
};
const total = (a) => Array.from(a).reduce((x, y) => x + y, 0);
// a frame of 1/64 s at a pace of 64000 is one step of 1000 years to the last bit
const STILL = 1 / 64;

// oracle: read backwards the implicit cut is a walk to the sea that spends a step in a cell with
// probability 1 / (1 + F) and moves on otherwise, so the height after n steps is U h times the sum
// over k < n of P(more than k steps on the way), worked out here by adding up the chances cell by
// cell; F = K h A^m / l with A the area upstream. Allowed: n + 32 additions of numbers up to 60
const walked = (steps) => {
  const { nx, cell, erodibility, exponent, uplift, years } = LAND;
  let chance = new Float64Array(steps).fill(0).with(0, 1);
  const heights = [];
  const more = [];
  for (let i = 0; i < nx; i++) {
    const F = (erodibility * years * ((nx - i) * cell * cell) ** exponent) / cell;
    const stay = 1 / (1 + F);
    const next = new Float64Array(steps);
    for (let k = 0, on = 0; k < steps; k++) {
      on = on * stay + chance[k];
      next[k] = on * (1 - stay);
    }
    chance = next;
    let seen = 0;
    let mean = 0;
    for (const p of next) {
      seen += p;
      mean += 1 - seen;
    }
    heights.push(uplift * years * mean);
    more.push(1 - seen);
  }
  return { heights, more };
};

test("a river's front walks upstream as the implicit step says, and ends at the slope of its area", () => {
  const w = new WasmPhysicsWorld();
  assert.equal(addLand(w, evenly(32, 0)), 0);
  let done = 0;
  for (const steps of [1, 7, 40, 90, 400]) {
    for (; done < steps; done++) w.step(STILL);
    assert.equal(landOf(w, 0).steps, steps);
    const want = walked(steps).heights;
    w.landHeights(0).forEach((z, i) => near(z, want[i], 1e-10, `cell ${i} after ${steps}`));
  }
  // at rest a cell stands U l / (K A^m) above the next
  const at = w.landHeights(0);
  let sum = 0;
  for (let i = 0; i < 32; i++) {
    sum += (0.001 * 100) / (0.0007 * ((32 - i) * 1e4) ** 0.4);
    near(at[i], sum, 1e-10, `at rest, cell ${i}`);
  }
  assert.ok(sum > 40, `${sum}`);
  // the sea falls by 8: so does the land, by the chance to have come from the sea since
  assert.equal(w.setLandSea(0, -8), true);
  for (let i = 0; i < 40; i++) w.step(STILL);
  const { more } = walked(40);
  w.landHeights(0).forEach((z, i) => near(z, at[i] - 8 * (1 - more[i]), 1e-10, `after the sea fell, cell ${i}`));
  assert.ok(more[31] > 0.5 && more[0] < 1e-3, `${more[0]} ${more[31]}`);
});

// oracle: the ways written out by hand. The outlet of the hollow is the 7 beside the edge
test("a hollow is a lake at its lowest outlet, all its rain passes there, and it runs dry as that is cut", () => {
  const w = new WasmPhysicsWorld();
  const start = [5, 8, 3, 2, 1, 5, 7, 3, 2, 1, 5, 8, 3, 2, 1];
  assert.equal(addLand(w, start, { nx: 5, nz: 3, uplift: 0 }), 0);
  assert.deepEqual(Array.from(w.landHeights(0)), start);
  assert.deepEqual(Array.from(w.landWater(0)), [5, 8, 7, 7, 7, 5, 7, 7, 7, 7, 5, 8, 7, 7, 7]);
  const area = w.landArea(0);
  assert.ok(area instanceof Uint32Array);
  assert.deepEqual([0, 1, 5, 6, 10, 11].map((i) => area[i]), [2, 1, 11, 10, 2, 1]);
  w.step(STILL);
  const cut = w.landHeights(0);
  for (const i of [2, 3, 4, 7, 8, 9, 12, 13, 14]) assert.equal(cut[i], start[i], `under water, cell ${i}`);
  assert.ok(cut[6] < 7 && cut[6] > cut[5] && cut[5] < 5 && cut[5] > 0);
  const lake = w.landWater(0);
  for (const i of [2, 3, 4, 7, 8, 9, 12, 13, 14]) assert.equal(lake[i], cut[6], `level, cell ${i}`);
  for (let i = 0; i < 200; i++) w.step(STILL);
  assert.deepEqual(Array.from(w.landWater(0)), Array.from(w.landHeights(0)));
});

// oracle: with one cell of sea beyond each end, z(i) = U l^2 (i + 1) (n - i) / (2 D) stands still.
// The slowest wave of what is missing keeps 1 - 4 (1/8) sin^2(pi / 18) = 0.9849 of itself a step:
// 1e-11 m are left of 100 after 2000
test("a slope that only creeps ends as a parabola, and an edge under the sea gives nothing", () => {
  const w = new WasmPhysicsWorld();
  const o = { nx: 8, erodibility: 0, creep: 1, years: 1250, pace: 80000, open: [1, 1, 0, 0] };
  assert.equal(addLand(w, evenly(8, 0), o), 0);
  for (let i = 0; i < 2000; i++) w.step(STILL);
  w.landHeights(0).forEach((z, i) => near(z, 5 * (i + 1) * (8 - i), 1e-8, `cell ${i}`));
  const s = landOf(w, 0);
  assert.deepEqual([s.steps, s.rivers], [2000, 0]);
  assert.ok(s.creep > 0);
  const sunk = new WasmPhysicsWorld();
  assert.equal(addLand(sunk, evenly(8, 1), { ...o, uplift: 0, sea: 5 }), 0);
  for (let i = 0; i < 50; i++) sunk.step(STILL);
  assert.deepEqual(Array.from(sunk.landHeights(0)), evenly(8, 1));
  assert.deepEqual(Array.from(sunk.landWater(0)), evenly(8, 5));
  assert.deepEqual([landOf(sunk, 0).steps, landOf(sunk, 0).creep], [50, 0]);
});

const bumps = (n) => Array.from({ length: n }, (_, i) => ((i * i * 37 + i * 11) % 97) / 4);
const WIDE = { nx: 24, nz: 16, cell: 128, erodibility: 0.0009765625, exponent: 0.5, creep: 0.25, uplift: 0.0009765625, years: 1024, pace: 40000, open: [1, 0, 0, 1], sea: 3.5 };

// oracle: the heights added up
test("what the uplift, the rivers, the creep and the hand did adds up to the land", () => {
  const w = new WasmPhysicsWorld();
  const start = bumps(384);
  assert.equal(addLand(w, start, WIDE), 0);
  for (let i = 0; i < 30; i++) w.step(DT);
  const before = w.landHeights(0);
  assert.equal(w.raiseLand(0, 1000, 700, 300, -12), true);
  let hit = 0;
  w.landHeights(0).forEach((z, i) => {
    const [x, y] = [((i % 24) + 0.5) * 128 - 1000, (Math.floor(i / 24) + 0.5) * 128 - 700];
    const inside = x * x + y * y <= 300 * 300;
    hit += inside;
    near(z - before[i], inside ? -12 : 0, 1e-12, `cell ${i}`);
  });
  assert.ok(hit > 10 && hit < 30, `${hit}`);
  near(landOf(w, 0).hand, -12 * hit, 1e-12, "the hand's ledger");
  assert.equal(w.setLandUplift(0, 0.01), true);
  for (let i = 0; i < 30; i++) w.step(DT);
  const s = landOf(w, 0);
  near(s.start, total(start), 0, "the start");
  assert.ok(s.rivers > 0 && s.creep > 0);
  const early = Math.floor((30 * 40000) / 60 / 1024);
  near(s.uplift, 384 * 1024 * (early * 0.0009765625 + (s.steps - early) * 0.01), 1e-6, "the uplift");
  near(total(w.landHeights(0)), s.start + s.uplift - s.rivers - s.creep + s.hand, 1e-8, "heights");
  // the rain of every cell leaves over an open edge
  const area = w.landArea(0);
  assert.ok(Math.max(...area) > 20);
});

test("a land is the same however the time is cut, and the rest is owed", () => {
  const run = (frames) => {
    const w = new WasmPhysicsWorld();
    assert.equal(addLand(w, bumps(384), WIDE), 0);
    for (const dt of frames) w.step(dt);
    return [Array.from(w.landHeights(0)), Array.from(w.landArea(0)), landOf(w, 0)];
  };
  // sums of powers of two are exact in both
  const [a, b] = [run(evenly(64, 1 / 64)), run([0.5, 0.25, ...evenly(8, 1 / 32)])];
  assert.deepEqual(a, b);
  assert.deepEqual([a[2].steps, a[2].years, a[2].owed], [39, 39 * 1024, 64]);
  // at a pace of 0 the clock stands
  const still = new WasmPhysicsWorld();
  assert.equal(addLand(still, bumps(384), { ...WIDE, pace: 0 }), 0);
  for (let i = 0; i < 10; i++) still.step(DT);
  assert.deepEqual([landOf(still, 0).steps, landOf(still, 0).owed], [0, 0]);
});

test("changes to a land that are refused say why and leave it as it was", () => {
  const w = new WasmPhysicsWorld();
  assert.equal(addLand(w, bumps(384), WIDE), 0);
  const blob = Array.from(w.snapshotWorld());
  const refused = (name, call) => {
    assert.throws(call, (e) => e instanceof Error && e.name === name && e.message.length > 0, name);
    assert.deepEqual(Array.from(w.snapshotWorld()), blob);
  };
  const raise = (...a) => () => w.raiseLand(0, ...a);
  refused("miss", raise(-200, 0, 100, 1));
  refused("miss", raise(64, 64, -1, 1));
  // between four middles, 90.5 from each
  refused("miss", raise(128, 128, 90, 1));
  refused("limit", raise(64, 64, 1, 100000.1));
  refused("limit", raise(64, 64, 1, -100024.1));
  refused("range", raise(1e8 + 1, 0, 1e8, 1));
  for (const k of [0, 1, 2, 3]) for (const x of [NaN, Infinity, -Infinity, 1e300]) refused("range", raise(...[64, 64, 1, 1].with(k, x)));
  for (const v of [-0.0001, 0.1001]) refused("limit", () => w.setLandUplift(0, v));
  for (const v of [-100000.1, 100000.1]) refused("limit", () => w.setLandSea(0, v));
  for (const x of [NaN, Infinity, -Infinity, 1e300]) for (const n of ["setLandUplift", "setLandSea"]) refused("range", () => w[n](0, x));
  assert.equal(w.raiseLand(0, 128, 128, 91, 1), true);
  assert.equal(landOf(w, 0).hand, 4);
});

function lands() {
  const w = new WasmPhysicsWorld();
  w.addDynamicBody(0, 5, 0, 2);
  assert.equal(addLand(w, bumps(384), WIDE), 0);
  assert.equal(addLand(w, bumps(30), { ...WIDE, nx: 6, nz: 5, exponent: 0.4, years: 500, open: [1, 1, 1, 1], sea: -2 }), 1);
  let step = 0;
  const run = (n) => {
    for (const end = step + n; step < end; step++) {
      if (step === 20) assert.equal(w.raiseLand(0, 1500, 1000, 400, -30), true);
      if (step === 40) assert.equal(w.setLandUplift(1, 0.015625), true);
      if (step === 60) assert.equal(w.setLandSea(0, -10), true);
      w.step(DT);
    }
  };
  return { w, run };
}

// oracle: binding_api::tests::the_lands_end_on_the_pinned_digest runs the same scene natively
test("the lands' digest is the golden the native platforms compute", () => {
  const { w, run } = lands();
  run(90);
  assert.equal(Buffer.from(w.stateDigest()).toString("hex"), "b6463d7296429c889d019032e55725ef300283d6e13b49a374e3c99bbe961029");
});

test("lands rewind to the same bits, in their own world and in a fresh one", () => {
  const { w, run } = lands();
  run(30);
  assert.equal(w.setLandSea(0, -7), true);
  assert.equal(w.setLandUplift(0, 0.005), true);
  const blob = w.snapshotWorld();
  const go = (x) => { for (let i = 0; i < 40; i++) x.step(DT); return [x.snapshotWorld(), x.landWater(0), x.landArea(0)].map((a) => Array.from(a)); };
  const later = go(w);
  assert.notDeepEqual(later[0], Array.from(blob));
  w.restoreWorld(blob);
  assert.deepEqual(Array.from(w.snapshotWorld()), Array.from(blob));
  assert.deepEqual(go(w), later);
  const fresh = lands();
  // its water was asked for before the other land came in
  fresh.w.landWater(0);
  fresh.w.restoreWorld(blob);
  assert.deepEqual(go(fresh.w), later);
});

test("a world with another land is another world, and takes no snapshot of this one", () => {
  const at = bumps(32);
  const base = { nx: 8, nz: 4, creep: 0.1 };
  const make = (o = {}, start = at) => {
    const w = new WasmPhysicsWorld();
    if (o !== null) assert.equal(addLand(w, start, { ...base, ...o }), 0, JSON.stringify(o));
    w.step(DT);
    return w;
  };
  const digest = (w) => Buffer.from(w.stateDigest()).toString("hex");
  const laid = [
    [{ nx: 4, nz: 8 }], [{ nx: 9 }, bumps(36)], [{ cell: 110 }], [{ erodibility: 0.0008 }], [{ exponent: 0.5 }], [{ creep: 0.2 }], [{ years: 900 }], [{ pace: 65000 }],
    ...[[0, 0, 0, 1], [1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1]].map((open) => [{ open }]),
  ];
  const moved = [[{}, at.with(3, 21)], [{ uplift: 0.002 }], [{ sea: -1 }]];
  const all = [make(), make(null), ...[...laid, ...moved].map((a) => make(...a))].map(digest);
  assert.equal(all.length, 17);
  assert.equal(new Set(all).size, all.length);
  const blob = make().snapshotWorld();
  for (const a of laid) {
    const w = make(...a);
    const before = Array.from(w.snapshotWorld());
    assert.throws(() => w.restoreWorld(blob), undefined, JSON.stringify(a));
    assert.deepEqual(Array.from(w.snapshotWorld()), before);
  }
  // the heights, the uplift and the sea are state
  for (const a of moved) {
    const other = make(...a);
    other.restoreWorld(blob);
    assert.equal(digest(other), all[0]);
  }
});

// lands exactly on a limit that combines numbers: the refusal, the cells, and the numbers a part past it
const LAND_LIMITS = [
  // creep times years an eighth of the area of a cell
  ...[[1.25, 1000, 100], [0.45, 1000, 60], [0.98, 100, 28], [100, 12.5, 100]].map(([creep, years, cell]) => ["loose", [8, 1], (part) => ({ creep, years: years * part, cell })]),
  // 2^40 for the water of 4096 cells of 8192 m
  ...[1, 2, 4, 5, 8, 10, 20, 25].map((k) => ["swift", [64, 64], (part) => ({ exponent: 1, cell: 8192, erodibility: 1 / k, years: 32768 * k * part, pace: 0 })]),
];

test("the arguments of a land are checked and nothing is added on a refusal", () => {
  const w = new WasmPhysicsWorld();
  w.addDynamicBody(0, 5, 0, 1);
  const before = Array.from(w.snapshotWorld());
  const odd = [NaN, Infinity, -Infinity, 1e300];
  const flat = evenly(32, 1);
  const outside = [
    ...[[0, 32], [32, 0], [129, 1], [1, 129], [31, 1], [33, 1], [2 ** 32 - 1, 1], [65536, 65536]].map(([nx, nz]) => [flat, { nx, nz }]),
    [evenly(3, 1), { nx: 3 }], [evenly(129, 1), { nx: 129 }], [evenly(4097, 1), { nx: 17, nz: 241 }], [evenly(8192, 1), { nx: 128, nz: 64 }],
    ...[0.999, 10000.1, 0, -100, ...odd].map((cell) => [flat, { cell }]),
    ...[-0.0001, 1.0001, ...odd].flatMap((v) => [[flat, { erodibility: v }], [flat, { exponent: v }]]),
    ...[-0.0001, 100.01, ...odd].map((creep) => [flat, { creep, years: 1 }]),
    ...[-0.0001, 0.1001, ...odd].map((uplift) => [flat, { uplift }]),
    ...[0.999, 1000001, 0, -1, ...odd].map((years) => [flat, { years, pace: 0 }]),
    ...[-0.1, 10000001, ...odd].map((pace) => [flat, { pace, years: 1e6 }]),
    ...[-100000.1, 100000.1, ...odd].flatMap((v) => [[flat, { sea: v }], [flat.with(20, v)]]),
    ...[[], [1, 0, 0], [1, 0, 0, 0, 0], [2, 0, 0, 0], [1, 0, 255, 0]].map((open) => [flat, { open }]),
  ];
  assert.ok(outside.length > 70);
  for (const a of outside) assert.equal(addLand(w, ...a), undefined, JSON.stringify([a[0].length, a[1]]));
  const refused = [
    ["shut", { open: [0, 0, 0, 0] }],
    ["loose", { creep: 1.26 }],
    ["swift", { exponent: 1, cell: 10000, erodibility: 1, years: 1e6, nx: 64, nz: 64 }, evenly(4096, 1)],
    ...LAND_LIMITS.map(([name, [nx, nz], at]) => [name, { nx, nz, ...at(BEYOND) }, evenly(nx * nz, 1)]),
  ];
  for (const [name, o, heights = flat] of refused) {
    assert.throws(() => addLand(w, heights, o), (e) => e instanceof Error && e.name === name && e.message.length > 0, name);
  }
  assert.deepEqual(Array.from(w.snapshotWorld()), before);
  // there is no land, and another resident is none either
  assert.equal(w.addDragMedium(1, 0, 0, 0, Uint32Array.of(0), Float64Array.of(1)), 0);
  const drag = Array.from(w.snapshotWorld());
  for (const i of [0, 1, 2 ** 32 - 1]) {
    assert.deepEqual([w.landHeights(i), w.landWater(i), w.landArea(i), w.landState(i)], evenly(4, undefined));
    assert.deepEqual([w.raiseLand(i, 0, 0, 1, 1), w.setLandUplift(i, 0), w.setLandSea(i, 0)], evenly(3, false));
  }
  assert.deepEqual(Array.from(w.snapshotWorld()), drag);
  // the ends of the sizes are taken: each in a world of its own
  for (const [nx, nz] of [[2, 2], [4, 1], [1, 4], [128, 1], [1, 128], [64, 64], [128, 32], [32, 128]]) {
    assert.equal(addLand(new WasmPhysicsWorld(), evenly(nx * nz, 1), { nx, nz, pace: 0 }), 0, `${nx} ${nz}`);
  }
  for (const [name, [nx, nz], at] of LAND_LIMITS) assert.equal(addLand(new WasmPhysicsWorld(), evenly(nx * nz, 1), { nx, nz, ...at(1) }), 0, name);
});

test("a land that would rise past its limit leaves the world as it was", () => {
  const w = new WasmPhysicsWorld();
  assert.equal(addLand(w, evenly(32, 99999.5), { erodibility: 0 }), 0);
  const before = Array.from(w.snapshotWorld());
  assert.throws(() => w.step(STILL), (e) => e.name === "StepError" && e.message.includes("(world written: false)"));
  assert.deepEqual(Array.from(w.snapshotWorld()), before);
  assert.equal(w.setLandUplift(0, 0), true);
  w.step(STILL);
  assert.equal(landOf(w, 0).steps, 1);
});

// oracle: the charge, from the cells, the steps of the land and one step of the world
test("lands share the budget, and a step too long for them leaves the world as it was", () => {
  const charge = (n, steps) => Math.ceil((n * 3116 * (steps + 1) + 20569 * steps + 37948) / 1024);
  const steps = (pace) => Math.floor(pace / 60 / 10) + 1;
  const add = (w, pace) => addLand(w, evenly(32, 1), { pace, years: 10 });
  // the largest pace that fits alone, in tens and never a whole number of steps a frame
  const paceOf = (n) => 10 * n + 5;
  let most = 1;
  while (charge(32, steps(paceOf(most + 1))) <= 65536) most++;
  assert.ok(most > 1000 && paceOf(most + 1) <= 1e7, `${most}`);
  assert.equal(add(new WasmPhysicsWorld(), paceOf(most)), 0);
  assert.equal(add(new WasmPhysicsWorld(), paceOf(most + 1)), undefined);
  const w = new WasmPhysicsWorld();
  const count = Math.floor(65536 / charge(32, steps(1e4)));
  assert.ok(count > 1 && count < 200, `${count}`);
  for (let i = 0; i < count; i++) assert.equal(add(w, 1e4), i);
  assert.equal(add(w, 1e4), undefined);
  // the substeps of the world do not count for them
  w.setSubsteps(200);
  w.setSubsteps(1);
  const before = Array.from(w.snapshotWorld());
  const work = count * charge(32, 1000);
  assert.ok(work > 65536);
  for (const [dt, says] of [[1, `${work} units of work`], [1e9, "units of work"], [9e18, "units of work"]]) {
    assert.throws(() => w.step(dt), (e) => e.name === "StepError" && e.message.includes(says) && e.message.includes("65536") && e.message.includes("(world written: false)"), `${dt}`);
    assert.deepEqual(Array.from(w.snapshotWorld()), before);
  }
  for (let i = 0; i < 10; i++) w.step(DT);
  assert.equal(landOf(w, 0).steps, Math.floor((10 * 1e4) / 60 / 10));
});

// ---- blocks that a ball splits (addSplitBlock)

const SPLIT = { x: 0, y: 2, z: 0, arm: 0.01, width: 0.005, height: 0.3, notch: 0.008325, notchDepth: 0.015, cut: 0.19, stiffness: 1.82e9, toughness: 380, density: 1190, strength: 1.6e8, friction: 0.24 };
const addSplit = (w, o = {}) => {
  const t = { ...SPLIT, ...o };
  return w.addSplitBlock(t.x, t.y, t.z, t.arm, t.width, t.height, t.notch, t.notchDepth, t.cut, t.stiffness, t.toughness, t.density, t.strength, t.friction);
};
const BALL = { mass: 0.2082, radius: 0.0185 };
// depth of the centre when the ball touches both edges of the notch: below 0, above the top
const TOUCH = -Math.sqrt(BALL.radius * BALL.radius - SPLIT.notch * SPLIT.notch);
const SPLIT_G = 9.81;
const splitWorld = (substeps = 8) => {
  const w = new WasmPhysicsWorld();
  w.setGravity(0, -SPLIT_G, 0);
  w.setSubsteps(substeps);
  return w;
};
// a ball at rest with its centre `down` under the top
const splitBallAt = (w, down, across = 0, { mass, radius } = BALL) => {
  const ball = w.addDynamicBody(SPLIT.x + across, SPLIT.y - down, SPLIT.z, mass);
  assert.equal(w.setCollisionRadius(ball, radius), true);
  return ball;
};
// a block and a ball let go so high that it touches with `speed`
const splitDrop = (speed, o = {}, substeps = 8) => {
  const w = splitWorld(substeps);
  assert.equal(addSplit(w, o), 0);
  const start = TOUCH - (speed * speed) / (2 * SPLIT_G);
  const ball = splitBallAt(w, start);
  assert.equal(w.listSplitBall(0, ball), true);
  return { w, ball, start };
};
const splitOf = (w, i = 0) => {
  const [tip, split, rubbed, lost, others, held, store] = w.splitBlockState(i);
  const [down, across, along, speedDown, speedAcross, speedAlong] = w.splitBallMotion(i) ?? [];
  const [depth, left, right, length] = w.splitBlockBend(i) ?? [];
  return { tip, split, rubbed, lost, others, held, store, down, across, along, speedDown, speedAcross, speedAlong, depth, left, right, length };
};
const throwsNamed = (name, call) => assert.throws(call, (e) => e instanceof Error && e.name === name && e.message.length > 0, name);

// oracle: thin arms, worked out here from the numbers the page gets. Each is a beam of E I that leans by
// 3 W / (2 C) where the ball pushes it, both hold 3 E I W^2 / C^3, the crack stands where
// C^4 = 9 E I W^2 / (toughness * width), and C reaches 0.677 arms below its tip. The ball touches a
// leaning arm at R / sqrt(1 + lean^2) beside its centre. Motion is counted as the step counts it,
// m (v^2 + g h v) / 2 with h the substep, and starts as nothing but height
test("a ball splits a block as far as thin arms in balance say, and the energies add up in every frame", () => {
  const rigid = (SPLIT.stiffness * SPLIT.width * SPLIT.arm ** 3) / 12;
  const taken = SPLIT.toughness * SPLIT.width;
  let compared = 0;
  const ends = [];
  for (const [friction, speed] of [[0.24, 1.7], [0.26, 1.4], [0.2, 2]]) {
    const { w, ball, start } = splitDrop(speed, { friction });
    assert.equal(w.splitBallPlace(0), "free");
    assert.equal(w.splitBallBody(0), ball);
    assert.deepEqual([w.splitBlockBend(0), w.splitBallOutside(0), w.splitBallCompared(0)], [undefined, undefined, false]);
    for (let frame = 0; frame < 90; frame++) {
      w.step(DT);
      assert.deepEqual(Array.from(w.splitBlockSearches(0)), [0, 0]);
      const at = w.splitBallPlace(0);
      const s = splitOf(w);
      if (at === "free") continue;
      const motion = (BALL.mass * (s.speedDown ** 2 + (SPLIT_G * s.speedDown) / 480)) / 2;
      const sum = motion - BALL.mass * SPLIT_G * (s.down - start) + s.held + s.store + s.split + s.rubbed + s.lost - s.others;
      near(sum, 0, 1e-11, `${friction}, frame ${frame}: the energies`);
      near(s.split, taken * (s.tip - SPLIT.cut), 1e-12, "splitting");
      assert.equal(s.others, 0);
      assert.equal(w.splitBallCompared(0), true);
      assert.equal(w.splitBallOutside(0), undefined);
      if (at === "through") continue;
      near(pos(w, ball)[1], SPLIT.y - s.down, 1e-12, "the body");
      assert.deepEqual([s.across, s.along, s.left], [0, 0, s.right]);
      // below the notch, once the crack runs
      if (s.tip === SPLIT.cut || s.depth <= SPLIT.notchDepth) continue;
      const lean = (3 * s.left) / (2 * s.length);
      const slant = Math.sqrt(1 + lean * lean);
      near(s.left, BALL.radius / slant, 1e-12, "how far aside");
      near(s.depth, s.down + (BALL.radius * lean) / slant, 1e-12, "where it touches");
      near(s.length, ((9 * rigid * s.left ** 2) / taken) ** 0.25, 1e-12, "the crack in balance");
      near(s.tip, s.depth + s.length - 0.677 * SPLIT.arm, 1e-12, "the tip");
      near(s.held, (3 * rigid * s.left ** 2) / s.length ** 3, 1e-11, "what the arms hold");
      compared++;
    }
    ends.push([w.splitBallPlace(0), splitOf(w).tip]);
  }
  assert.ok(compared > 150, `${compared} frames compared`);
  assert.deepEqual(ends.map((e) => e[0]), ["held", "held", "through"]);
  assert.equal(ends[2][1], SPLIT.height);
  // oracle: the same step in a separate program, 241.298214 and 206.552925 mm
  near(ends[0][1], 0.2412982139, 1e-9, "1.7 m/s");
  near(ends[1][1], 0.2065529252, 1e-9, "1.4 m/s");
});

test("a second ball finds the crack of the first one, and a ball in a hand is let go where the hand holds it", () => {
  const { w, ball } = splitDrop(1.7);
  for (let i = 0; i < 90; i++) w.step(DT);
  const before = splitOf(w);
  assert.equal(w.unlistSplitBall(0, ball), true);
  assert.equal(w.unlistSplitBall(0, ball), false);
  const after = splitOf(w);
  assert.equal(after.tip, before.tip);
  near(after.lost - before.lost, before.held + before.store, 1e-15, "what the arms held is lost");
  assert.deepEqual([w.splitBallPlace(0), w.splitBallBody(0), w.splitBallMotion(0), w.splitBlockBend(0), after.held], [undefined, undefined, undefined, undefined, 0]);
  w.setPosition(ball, 1, 5, 0);
  const second = splitBallAt(w, 0.03);
  assert.equal(w.listSplitBall(0, second), true);
  throwsNamed("listed", () => w.listSplitBall(0, ball));
  for (let i = 0; i < 30; i++) w.step(DT);
  const s = splitOf(w);
  assert.deepEqual([w.splitBallPlace(0), w.splitBallBody(0), s.tip, w.splitBallCompared(0)], ["held", second, before.tip, false]);
  assert.ok(s.others > 0, "the hand bent the arms");
});

test("what puts the end of a drop outside the law is said by name", () => {
  const until = (w, place) => {
    for (let i = 0; i < 120 && w.splitBallPlace(0) !== place; i++) w.step(DT);
    assert.equal(w.splitBallPlace(0), place);
  };
  const said = {};
  const end = (what, w) => { w.step(DT); said[what] = [w.splitBallOutside(0), w.splitBallCompared(0)]; };
  const none = splitDrop(1.7);
  until(none.w, "in");
  end("none", none.w);
  const pushed = splitDrop(1.7);
  until(pushed.w, "in");
  pushed.w.applyImpulse(pushed.ball, 0, -0.001, 0);
  end("pushed", pushed.w);
  const cut = splitDrop(1.7);
  until(cut.w, "in");
  cut.w.setSubsteps(6);
  end("substep", cut.w);
  const light = splitDrop(1.7);
  until(light.w, "in");
  light.w.setGravity(0, -5, 0);
  end("gravity", light.w);
  const fast = splitDrop(12);
  for (let i = 0; i < 120 && fast.w.splitBallPlace(0) === "free"; i++) fast.w.step(DT);
  end("fast", fast.w);
  const aside = splitWorld();
  addSplit(aside);
  aside.listSplitBall(0, splitBallAt(aside, TOUCH - 0.1, 0.001));
  for (let i = 0; i < 120 && aside.splitBallPlace(0) === "free"; i++) aside.step(DT);
  end("aside", aside);
  assert.deepEqual(said, { none: [undefined, true], ...Object.fromEntries(["pushed", "substep", "gravity", "fast", "aside"].map((n) => [n, [n, false]])) });
});

test("a step that a split block refuses names the reason, the block and the ball, and leaves the world as it was", () => {
  let all = 0;
  const check = (reason, change, { touching = false, undo } = {}) => {
    // two bodies and a resident first, so that the block's index isn't the ball's, and neither is 0
    const w = splitWorld();
    w.addDynamicBody(50, 0, 0, 1);
    w.addDynamicBody(60, 0, 0, 1);
    assert.equal(w.addDragMedium(1, 0, 0, 0, Uint32Array.of(0), Float64Array.of(1)), 0);
    const block = addSplit(w);
    const ball = splitBallAt(w, TOUCH - 1.7 ** 2 / (2 * SPLIT_G));
    assert.deepEqual([block, ball, w.listSplitBall(block, ball)], [1, 2, true]);
    for (let i = 0; i < 60; i++) {
      w.step(DT);
      if (!touching || w.splitBallPlace(block) === "in") break;
    }
    assert.equal(w.splitBallPlace(block), touching ? "in" : "free");
    const dt = change(w, ball) ?? DT;
    const [bytes, digest] = [Array.from(w.snapshotWorld()), Array.from(w.stateDigest())];
    for (let again = 0; again < 2; again++) {
      assert.throws(() => w.step(dt), (e) => e.name === "StepError" && e.reason === reason && e.block === block && e.ball === ball && e.message.includes("(world written: false)"), reason);
      assert.deepEqual([Array.from(w.snapshotWorld()), Array.from(w.stateDigest())], [bytes, digest]);
    }
    if (undo) {
      undo(w, ball);
      w.step(DT);
    }
    all++;
  };
  check("substep", () => 1 / 29);
  check("gravity", (w) => w.setGravity(0.1, -SPLIT_G, 0), { touching: true, undo: (w) => w.setGravity(0, -SPLIT_G, 0) });
  check("gravity", (w) => w.setGravity(0, 0, 0));
  check("scale", (w, b) => w.setGravityScale(b, 0.5), { undo: (w, b) => w.setGravityScale(b, 1) });
  check("ball", (w, b) => { w.setCollisionRadius(b, 0.019); }, { touching: true, undo: (w, b) => w.setCollisionRadius(b, BALL.radius) });
  check("range", (w, b) => w.setVelocity(b, 0, -1000.5, 0));
  check("moved", (w, b) => w.setPosition(b, 0, SPLIT.y + 0.2, 0), { touching: true });
  check("moved", (w, b) => w.setPosition(b, 0, SPLIT.y - 0.05, 0));
  assert.equal(all, 8);
  // listed above the block and then carried into the slit, before the first step
  for (const [reason, down, across] of [["deep", 0.15, 0], ["aside", 0.05, 0.001]]) {
    const { w, ball } = splitDrop(1.7);
    w.setPosition(ball, across, SPLIT.y - down, 0);
    const before = Array.from(w.snapshotWorld());
    assert.throws(() => w.step(DT), (e) => e.reason === reason && e.block === 0 && e.ball === ball, reason);
    assert.deepEqual(Array.from(w.snapshotWorld()), before);
  }
  // another refusal has no such names on it
  const w = new WasmPhysicsWorld();
  assert.equal(addLand(w, evenly(32, 99999.5), { erodibility: 0 }), 0);
  assert.throws(() => w.step(STILL), (e) => e.name === "StepError" && !("reason" in e) && !("ball" in e) && !("block" in e));
});

test("the arguments of a split block and its ball are checked, and nothing is added on a refusal", () => {
  const w = splitWorld();
  w.addDynamicBody(0, 5, 0, 1);
  const before = Array.from(w.snapshotWorld());
  const odd = [NaN, Infinity, -Infinity, 1e300];
  const outside = [
    ...Object.keys(SPLIT).flatMap((k) => odd.map((v) => ({ [k]: v }))),
    ...["x", "y", "z"].flatMap((k) => [{ [k]: 1000001 }, { [k]: -1000001 }]),
    { arm: 0.0009 }, { arm: 1.001 }, { width: 0.0009 }, { width: 1.001 }, { height: 10.001 }, { notch: 0.00009 }, { notch: 0.01 }, { notchDepth: 0.00009 }, { notchDepth: 0.191 },
    { stiffness: 0.9e6 }, { stiffness: 1.1e12 }, { toughness: 0.09 }, { toughness: 1.1e6 }, { density: 0.9 }, { density: 1.1e5 }, { strength: 900 }, { strength: 1.1e12 }, { friction: -0.01 }, { friction: 10.01 },
  ];
  assert.equal(outside.length, 14 * 4 + 6 + 19);
  for (const o of outside) assert.equal(addSplit(w, o), undefined, JSON.stringify(o));
  throwsNamed("through", () => addSplit(w, { cut: 0.285 }));
  throwsNamed("short", () => addSplit(w, { cut: 0.06 }));
  throwsNamed("weak", () => addSplit(w, { strength: 1e7 }));
  assert.deepEqual(Array.from(w.snapshotWorld()), before);
  // no block there
  for (const i of [0, 1, 2 ** 32 - 1]) {
    assert.deepEqual([w.splitBlockState(i), w.splitBlockBend(i), w.splitBallBody(i), w.splitBallPlace(i), w.splitBallMotion(i), w.splitBallOutside(i), w.splitBlockSearches(i)], evenly(7, undefined));
    assert.deepEqual([w.listSplitBall(i, 0), w.unlistSplitBall(i, 0), w.splitBallCompared(i)], evenly(3, false));
  }
  assert.deepEqual(Array.from(w.snapshotWorld()), before);

  assert.equal(addSplit(w), 0);
  const refused = [
    ["mass", TOUCH - 0.1, 0, { mass: 1e-6, radius: 0.0185 }],
    ["size", TOUCH - 0.1, 0, { mass: 0.2, radius: 0.008 }],
    ["bent", TOUCH - 0.1, 0, { mass: 0.2, radius: 0.05 }],
    ["deep", 0.15, 0, BALL],
    ["range", -4.1e6, 0, BALL],
  ];
  for (const [name, down, across, ball] of refused) {
    const b = splitBallAt(w, down, across, ball);
    const held = Array.from(w.snapshotWorld());
    throwsNamed(name, () => w.listSplitBall(0, b));
    assert.deepEqual(Array.from(w.snapshotWorld()), held);
    assert.equal(w.splitBallBody(0), undefined);
  }
  const still = w.addStaticBody(0, 5, 0);
  for (const b of [still, 1000, 2 ** 32 - 1]) assert.equal(w.listSplitBall(0, b), false);
  // a world that slows every motion down
  const slow = world();
  slow.setGravity(0, -SPLIT_G, 0);
  assert.equal(addSplit(slow), 0);
  const b = splitBallAt(slow, TOUCH - 0.1);
  throwsNamed("damping", () => slow.listSplitBall(0, b));
  assert.equal(slow.splitBallBody(0), undefined);
});

// oracle: the charge, 70 n + 400 searches and 65 n + 90 contacts read off, each at its weight in 1/1024
test("a split block takes its share of the budget, with a ball or without", () => {
  const charge = (n) => Math.ceil((50494 * (70 * n + 400) + 4656 * (65 * n + 90)) / 1024);
  assert.deepEqual([charge(4), charge(8)], [35123, 50112]);
  assert.ok(charge(8) <= 65536 && 2 * charge(8) > 65536);
  const w = splitWorld(8);
  assert.equal(addSplit(w), 0);
  const before = w.stateDigest();
  assert.equal(addSplit(w, { x: 1 }), undefined);
  assert.deepEqual(w.stateDigest(), before);
  // two blocks fit as long as both charges do
  for (const n of [4, 5, 6, 7, 8]) {
    const v = splitWorld(n);
    assert.equal(addSplit(v), 0);
    assert.equal(addSplit(v, { x: 1 }), 2 * charge(n) <= 65536 ? 1 : undefined, `${n}`);
  }
  // as many attractions beside it as there is room for, and not one ball more
  const all = (n) => charge(8) + 5 * ((n * (n - 1)) / 2) * 8;
  let most = 2;
  while (all(most + 1) <= 65536) most += 1;
  assert.ok(most > 2);
  for (const n of [most, most + 1]) {
    const v = splitWorld(8);
    assert.equal(addSplit(v), 0);
    const ids = Array.from({ length: n }, (_, i) => v.addDynamicBody(10 + i, 0, 0, 1));
    assert.equal(v.addNBody(Uint32Array.from(ids), new Float64Array(n), 1, 0.1) !== undefined, n === most, `${n}`);
  }
});

// oracle: 50112 for the block, 5 a pair and substep, 9 a body and 9 more a substep, 361 and 65 a cell in one gas step
test("a split block and others beside it fit to the last unit, and not with one more", () => {
  for (const [gas, pulls, dragged, sum] of [[0, 4, 211, 65536], [15, 3, 193, 65536], [8, 9, 196, 65537], [0, 6, 210, 65544]]) {
    assert.equal(50112 + (gas && 361 + 65 * gas) + 8 * (5 * pulls + 9 * (dragged + 1)), sum);
    for (const blockLast of [false, true]) {
      const w = splitWorld(8);
      const fixed = Array.from({ length: pulls }, (_, i) => w.addStaticBody(i, 50, 0));
      const free = Array.from({ length: dragged }, (_, i) => w.addDynamicBody(i, 20, 0, 1));
      const medium = () => w.addDragMedium(1000, 0, 0, 0, Uint32Array.from(free), new Float64Array(dragged).fill(0.001));
      if (!blockLast) assert.equal(addSplit(w), 0);
      const masses = Float64Array.from([...fixed.map(() => 1), 0]);
      assert.notEqual(w.addNBody(Uint32Array.from([...fixed, free[0]]), masses, 1, 0.5), undefined);
      if (gas) {
        const [ones, still] = [new Float64Array(gas).fill(1), new Float64Array(gas)];
        assert.notEqual(w.addGasTube(1, 1, 1.4, ones, still, ones, false, false), undefined);
      }
      if (blockLast) assert.notEqual(medium(), undefined);
      // refused for the work: `undefined`, and the world is the same to the bit
      const before = [w.stateDigest(), w.snapshotWorld()];
      const taken = blockLast ? addSplit(w) : medium();
      assert.equal(taken !== undefined, sum === 65536, `${[gas, pulls, dragged, blockLast]}`);
      if (taken === undefined) assert.deepEqual([w.stateDigest(), w.snapshotWorld()], before);
    }
  }
});

// the block's work is measured up to 8 substeps
test("a split block refuses more than 8 substeps by name, and a world without one takes them", () => {
  const same = (w, call) => {
    const before = [w.stateDigest(), w.snapshotWorld()];
    call();
    assert.deepEqual([w.stateDigest(), w.snapshotWorld()], before);
  };
  const w = splitWorld(8);
  assert.equal(addSplit(w), 0);
  const says = (call) => assert.throws(call, (e) => e.name === "substeps" && e.message.includes("measured up to 8"));
  for (const n of [9, 64, 2 ** 32 - 1]) same(w, () => says(() => w.setSubsteps(n)));
  for (const n of [4, 7, 8]) w.setSubsteps(n);
  const nine = splitWorld(9);
  same(nine, () => says(() => addSplit(nine)));
  nine.setSubsteps(8);
  assert.equal(addSplit(nine), 0);
});

function splitting() {
  const { w, ball } = splitDrop(1.7);
  w.addDynamicBody(1, 5, 0, 2);
  const run = (n) => { for (let i = 0; i < n; i++) w.step(DT); };
  return { w, ball, run };
}

// oracle: binding_api::tests::a_split_block_ends_on_the_pinned_digest runs the same scene natively
test("a split block's digest is the golden the native platforms compute", () => {
  const { w, run } = splitting();
  run(60);
  assert.equal(Buffer.from(w.stateDigest()).toString("hex"), "86afa59e310b2dcf70ca38810db8c606e1bc5be41ee08aea2161e3a0e1f8d335");
});

test("a split block rewinds to the same bits, in its own world and in a fresh one, and another block takes no snapshot of it", () => {
  const { w, run } = splitting();
  run(13);
  assert.equal(w.splitBallPlace(0), "in");
  const blob = w.snapshotWorld();
  const go = (x) => { for (let i = 0; i < 40; i++) x.step(DT); return [Array.from(x.snapshotWorld()), splitOf(x), x.splitBallCompared(0)]; };
  const later = go(w);
  assert.notDeepEqual(later[0], Array.from(blob));
  w.restoreWorld(blob);
  assert.deepEqual(Array.from(w.snapshotWorld()), Array.from(blob));
  assert.deepEqual(go(w), later);
  const fresh = splitting().w;
  fresh.restoreWorld(blob);
  assert.deepEqual(go(fresh), later);
  let others = 0;
  for (const o of [{ x: 0.5 }, { y: 2.5 }, { z: 0.5 }, { arm: 0.011 }, { width: 0.006 }, { height: 0.31 }, { notch: 0.0083 }, { notchDepth: 0.016 }, { cut: 0.195 }, { stiffness: 1.83e9 }, { toughness: 381 }, { density: 1200 }, { strength: 1.7e8 }, { friction: 0.25 }]) {
    const x = splitWorld();
    assert.equal(addSplit(x, o), 0);
    x.addDynamicBody(0, 9, 0, 1);
    x.addDynamicBody(1, 9, 0, 1);
    const before = Array.from(x.snapshotWorld());
    assert.throws(() => x.restoreWorld(blob), undefined, JSON.stringify(o));
    assert.deepEqual(Array.from(x.snapshotWorld()), before);
    others++;
  }
  assert.equal(others, Object.keys(SPLIT).length);
});
