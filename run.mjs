// The split block from the browser package's own wasm file: one csv row a frame, unrounded, straight from the package's read-outs.
// usage: node run.mjs <nodejs package dir> <out dir>
import { createRequire } from 'node:module'; import fs from 'node:fs'; import path from 'node:path';
const { WasmPhysicsWorld } = createRequire(import.meta.url)(path.resolve(process.argv[2], 'alice_physics.js')); const out = process.argv[3];
const B = { x: 0, y: 2, z: 0, arm: .01, width: .005, height: .3, notch: .008325, notchDepth: .015, cut: .19, stiffness: 1.82e9, toughness: 380, density: 1190, strength: 1.6e8 };
const BALL = { mass: .2082, radius: .0185 }, G = 9.81, SUB = 8, DT = 1 / 60, MOST = 900, AFTER = 30;
const drop = (o) => {
  const w = new WasmPhysicsWorld(); w.setGravity(0, -G, 0); w.setSubsteps(SUB);
  if (w.addSplitBlock(B.x, B.y, B.z, B.arm, B.width, B.height, B.notch, B.notchDepth, B.cut, B.stiffness, B.toughness, B.density, B.strength, o.friction) !== 0) throw new Error('block refused');
  const start = -Math.sqrt(BALL.radius ** 2 - B.notch ** 2) - o.speed ** 2 / (2 * G); const ball = w.addDynamicBody(B.x + o.across, B.y - start, B.z, BALL.mass);
  if (!w.setCollisionRadius(ball, BALL.radius) || !w.listSplitBall(0, ball)) throw new Error('ball refused'); return { w, ball, start };
};
const arr = (v, n) => (v === undefined ? Array(n).fill('') : Array.from(v));
const head = 'frame,time_s,place,down_m,across_m,along_m,speed_down,speed_across,speed_along,body_x,body_y,body_z,turn_x,turn_y,turn_z,turn_w,tip,split,rubbed,lost,others,held,store,bend_depth,bend_left,bend_right,bend_length,outside,compared,search_full,search_halving';
const inputs = [];
const scene = (name, o) => {
  const { w, ball, start } = drop(o); const rows = [head]; let still = 0, f = 0, last = '';
  for (; f < MOST && still < AFTER; f++) {
    const body = [...w.getPositions().slice(3 * ball, 3 * ball + 3), ...w.getRotations().slice(4 * ball, 4 * ball + 4)]; const at = w.splitBallPlace(0);
    rows.push([f, f * DT, at, ...arr(w.splitBallMotion(0), 6), ...body, ...arr(w.splitBlockState(0), 7), ...arr(w.splitBlockBend(0), 4), w.splitBallOutside(0) ?? '', w.splitBallCompared(0), ...arr(w.splitBlockSearches(0), 2)].join(','));
    const now = at === 'through' ? 'through' : rows.at(-1).split(',').slice(2).join(','); still = f && now === last ? still + 1 : 0; last = now; w.step(DT);
  }
  fs.writeFileSync(path.join(out, name + '.csv'), rows.join('\n') + '\n'); const s = w.splitBlockState(0);
  inputs.push({ scene: name, ...B, ...BALL, across: o.across, friction: o.friction, touch_speed: o.speed, start_down: start, gravity: G, substeps: SUB, frame: '1/60 s', substep: '1/480 s' });
  console.log(name, 'friction', o.friction, 'touched at', o.speed, '|', f, 'frames, end:', w.splitBallPlace(0), '| outside', w.splitBallOutside(0), '| tip mm', s[0] * 1e3, still >= AFTER ? '| nothing changed in the last ' + AFTER : '| STILL CHANGING');
};
scene('1-default-block-held', { friction: .24, speed: 1.7, across: 0 });
scene('2-split-through', { friction: .2, speed: 2, across: 0 });
let jam; for (const mu of [.3, .4, .5, .6, .8, 1, 1.5, 2, 2.5]) { let d; try { d = drop({ friction: mu, speed: 1.7, across: 0 }); } catch (e) { console.log('friction', mu, e.reason ?? e.name ?? '', e.message); continue; } for (let i = 0; i < 60; i++) d.w.step(DT); console.log('friction', mu, d.w.splitBallPlace(0)); if (d.w.splitBallPlace(0) === 'jammed') { jam = mu; break; } }
if (jam) scene('3-jammed-at-the-first-touch', { friction: jam, speed: 1.7, across: 0 }); else console.log('NO friction tried jams');
scene('4-touched-off-the-middle', { friction: .24, speed: 1.7, across: .001 });
fs.writeFileSync(path.join(out, 'inputs.json'), JSON.stringify(inputs, null, 1));
