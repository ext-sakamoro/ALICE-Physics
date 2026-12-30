//! Oracles for `melting_box::MeltingBoxParticipant`, the box that melts and freezes as a
//! resident of the world. Every step is made by `PhysicsWorld::step`; what is expected is
//! written here from the formula, in `f64` or in whole numbers.
//!
//! | what | expected from |
//! |---|---|
//! | melting and freezing front | Neumann's solution, its constant found here by bisection |
//! | steady state | `k T` on one straight line from wall to wall |
//! | heat | cells = start + walls + hand, equal bits; joules counted from temperatures |
//! | extremes | the warmest and coldest there were, and the counted units of rounding |
//! | symmetry | the 48 turns and mirrors of a cube, equal bits |
//! | surface | each edge once each way, volume against the solid parts |
//! | clock, restored box | the same bits |
#![cfg(feature = "std")]
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: f64 error function, Neumann's front and straight profiles"
)]

use alice_physics_core::collision_mesh_gen::CollisionMesh;
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::melting_box::{
    HeatProperties, MeltWarmError, MeltingBoxConfig, MeltingBoxError, MeltingBoxParticipant,
    MELTING_BOX_MAX_STEPS, MELTING_BOX_OBS_OWED, MELTING_BOX_OBS_SOLID, MELTING_BOX_OBS_STEPS,
    MELTING_BOX_PARTICIPANT_KIND,
};
use alice_physics_core::world_participant::{
    Observed, Participant, ParticipantFault, StateError, WorldFault,
};
use alice_physics_core::{PhysicsConfig, PhysicsWorld};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

/// Bytes before the cells.
const HEAD: usize = 84;
const ULP: Fix128 = Fix128::from_raw(0, 1);

fn fix(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

fn raw(x: Fix128) -> i128 {
    (i128::from(x.hi) << 64) | i128::from(x.lo)
}

/// Conductivity and capacity of the solid and of the liquid, latent heat.
type Stuff = [f64; 5];

const ICE_AND_WATER: Stuff = [2.2, 1.93e6, 0.6, 4.19e6, 3.06e8];

/// Closed walls, a melting point of 0, cells of 2 mm and one second of the box in a second of
/// the world.
fn config(cells: [usize; 3], stuff: Stuff, at: impl Fn([usize; 3]) -> f64) -> MeltingBoxConfig {
    let [ks, cs, kl, cl, latent] = stuff.map(fix);
    let of = |conductivity, capacity| HeatProperties {
        conductivity,
        capacity,
    };
    MeltingBoxConfig {
        cells,
        cell: fix(0.002),
        solid: of(ks, cs),
        liquid: of(kl, cl),
        latent_heat: latent,
        melting_point: Fix128::ZERO,
        pace: Fix128::ONE,
        walls: [None; 6],
        temperatures: places(cells).into_iter().map(|p| fix(at(p))).collect(),
    }
}

/// The places of all cells, x running fastest, then y.
fn places(n: [usize; 3]) -> Vec<[usize; 3]> {
    (0..n[0] * n[1] * n[2])
        .map(|i| [i % n[0], i / n[0] % n[1], i / (n[0] * n[1])])
        .collect()
}

struct Scene {
    world: PhysicsWorld,
}

impl Scene {
    fn new(config: &MeltingBoxConfig) -> Self {
        Self::of(MeltingBoxParticipant::new(config).expect("a box within its limits"))
    }

    fn of(melting: MeltingBoxParticipant) -> Self {
        let mut world = PhysicsWorld::new(PhysicsConfig::default());
        world.add_participant_typed(melting).expect("register");
        Self { world }
    }

    fn with<R>(&mut self, look: impl FnOnce(&mut MeltingBoxParticipant) -> R) -> R {
        self.world
            .with_participant_mut::<MeltingBoxParticipant, _>(0, look)
            .expect("the box")
    }

    fn step(&mut self, dt: Fix128) {
        self.world.step(dt).expect("nothing here is refused");
    }

    /// World steps of `each` steps of the box, for a pace of 1.
    fn box_steps(&mut self, times: usize, each: i64) {
        let (dt, before) = self.with(|b| (b.step_length(), b.steps()));
        for _ in 0..times {
            self.step(dt * Fix128::from_int(each));
        }
        assert_eq!(
            self.with(|b| b.steps()),
            before + times as u64 * each as u64
        );
    }

    fn solid(&mut self) -> Vec<f64> {
        self.with(|b| b.solid())
            .into_iter()
            .map(Fix128::to_f64)
            .collect()
    }

    fn temperatures(&mut self) -> Vec<f64> {
        self.with(|b| b.temperatures())
            .into_iter()
            .map(Fix128::to_f64)
            .collect()
    }
}

fn payload(b: &MeltingBoxParticipant) -> Vec<u8> {
    let mut out = Vec::new();
    b.write_state(&mut out);
    out
}

/// The numbers of a payload from the byte `at` on.
fn numbers(bytes: &[u8], at: usize) -> Vec<Fix128> {
    bytes[at..]
        .chunks_exact(16)
        .map(|b| {
            let word = |at: usize| u64::from_le_bytes(b[at..at + 8].try_into().expect("8 bytes"));
            Fix128::from_raw(word(0) as i64, word(8))
        })
        .collect()
}

/// Heat of the cells in parts of their latent heat, as the payload holds it.
fn heat(b: &MeltingBoxParticipant) -> Vec<Fix128> {
    numbers(&payload(b), HEAD)
}

/// Numbers in [0, 1), the same on every machine.
struct Dice(u64);

impl Dice {
    fn roll(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 40) as f64 / f64::from(1 << 24)
    }
}

/// The error function by its series: the terms stay under 10⁶ up to 3.8, so its error stays
/// under 1e-9.
fn erf(x: f64) -> f64 {
    assert!((0.0..=3.8).contains(&x), "{x}");
    let (mut term, mut sum) = (x, x);
    for n in 1..80 {
        let n = f64::from(n);
        term *= -x * x / n;
        sum += term / (2.0 * n + 1.0);
    }
    sum * 2.0 / PI.sqrt()
}

/// Neumann's front `x = 2 λ √(a t)`, `a` the diffusivity on the side of the wall. `wall` and
/// `far` are the heats of the two sides against the latent heat, `nu` the root of the ratio of
/// the diffusivities, far side over wall side. Gives `λ` and the part of the heat brought by the
/// side of the wall that the far side takes away.
fn neumann(wall: f64, far: f64, nu: f64) -> (f64, f64) {
    let brought = |l: f64| wall * (-l * l).exp() / erf(l);
    let taken = |l: f64| far * nu * (-(l / nu).powi(2)).exp() / (1.0 - erf(l / nu));
    let (mut low, mut high) = (1e-6, 1.0);
    for _ in 0..80 {
        let l = 0.5 * (low + high);
        if brought(l) - taken(l) > l * PI.sqrt() {
            low = l;
        } else {
            high = l;
        }
    }
    (low, taken(low) / brought(low))
}

/// A front that starts at the wall `wall`, 24 cells from the far one.
struct Front {
    stuff: Stuff,
    /// Temperatures of the wall and of the box at the start
    at: [f64; 2],
    wall: usize,
    /// Depth in cells at the end
    depth: f64,
}

/// oracle: Neumann's solution of the front that leaves a wall held at a temperature. Depth is
/// the sum of the parts that have changed.
///
/// Tolerance in cells at the depth `x`, with the heats `w` of the side of the wall and `f` of the
/// far side against the latent heat: `1 / (8 x)` for the melting cell, whose centre is up to half
/// a cell from the front, `w / 4` and `f / 2` for the heat in profiles shifted by half a cell.
/// That sum is an argument and not a proof: it leaves out that an error in one flow grows by
/// `1 / (1 − share)`. In a float model of 48 scenes with a share under a half the error was at
/// most 0.71 of it. With the wall a whole cell away the front would be off by 0.55. Rounding adds
/// at most `4 k (N + 1) 2⁻⁶⁴`, less than 1e-11 here.
#[test]
fn a_front_leaves_the_wall_as_neumann_says() {
    let poor_solid = [0.2, 2e6, 0.8, 2e6, 3e8];
    let alike = [1.0, 2e6, 1.0, 2e6, 3e8];
    let front = |stuff, at, wall, depth| Front {
        stuff,
        at,
        wall,
        depth,
    };
    for f in [
        front(ICE_AND_WATER, [20.0, 0.0], 0, 4.0),
        front(poor_solid, [75.0, -30.0], 3, 5.0),
        front(alike, [150.0, -30.0], 4, 3.0),
        front(ICE_AND_WATER, [-40.0, 4.0], 5, 6.0),
        front(alike, [-150.0, 15.0], 2, 3.0),
    ] {
        let (axis, freezes) = (f.wall / 2, f.at[0] < 0.0);
        let mut n = [8; 3];
        n[axis] = 24;
        let mut c = config(n, f.stuff, |_| f.at[1]);
        c.walls[f.wall] = Some(fix(f.at[0]));
        let [ks, cs, kl, cl, latent] = f.stuff;
        let (near, far) = if freezes {
            ([ks, cs], [kl, cl])
        } else {
            ([kl, cl], [ks, cs])
        };
        let (a, b) = (near[0] / near[1], far[0] / far[1]);
        let part = |t: f64, side: [f64; 2]| t.abs() * side[1] / latent;
        let (w, s) = (part(f.at[0], near), part(f.at[1], far));
        let nu = (b / a).sqrt();
        let (lambda, share) = neumann(w, s, nu);
        assert!(share < 0.5, "{share}");
        // what the closed far wall sees of the front, at most
        let tail = |cells: f64| 1.0 - erf((cells * lambda / (nu * f.depth)).min(3.8));
        assert!(s <= 0.0 || tail(24.0) / tail(f.depth) < 1e-6);
        let mut scene = Scene::new(&c);
        let step = scene.with(|b| b.step_length().to_f64()) / 0.002_f64.powi(2);
        let (mut compared, mut worst) = (0, 0.0_f64);
        for k in 1.. {
            scene.box_steps(1, 1);
            let x = 2.0 * lambda * (a * step * f64::from(k)).sqrt();
            if x > f.depth {
                break;
            }
            if x < 1.0 {
                continue;
            }
            let solid: f64 = scene.solid().iter().sum::<f64>() / 64.0;
            let depth = if freezes { solid } else { 24.0 - solid };
            let allowed = 1.0 / (8.0 * x) + w / 4.0 + s / 2.0 + 1e-11;
            let off = (depth - x).abs();
            assert!(off <= allowed, "at {x}: {off} against {allowed}");
            worst = worst.max(off / allowed);
            compared += 1;
        }
        println!(
            "wall {}: lambda {lambda:.4}, share {share:.2}, {compared} compared, worst {worst:.2}",
            f.wall
        );
        assert!(compared > 50, "{compared}");
        // the front came from this wall and no other: flat, and changed on its side only
        let solid = scene.solid();
        let mut columns: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
        for (p, s) in places(n).into_iter().zip(solid) {
            let from_wall = if f.wall % 2 == 0 {
                p[axis]
            } else {
                23 - p[axis]
            };
            columns.entry(from_wall).or_default().push(s);
        }
        let start = f64::from(u8::from(!freezes));
        for (k, layer) in columns {
            assert!(layer.iter().all(|s| s.to_bits() == layer[0].to_bits()));
            let changed = (layer[0] - start).abs() > 0.5;
            assert_eq!(changed, (k as f64) + 0.5 < f.depth, "layer {k}");
        }
    }
}

/// oracle: with nothing left to melt, the same heat flows through every face. A flow is a
/// difference of `k T`, so `k T` lies on one straight line from wall to wall and the front where
/// that line passes 0: it divides the box as `k_l T_warm : k_s T_cold`.
#[test]
fn a_warm_and_a_cold_wall_share_the_box() {
    let stuff = [2.0, 2e6, 1.0, 1.25e6, 1e8];
    let (warm, cold) = (90.0, -25.0);
    // solid at the start over 8 cells along y as well
    let mut c = config([8, 9, 10], stuff, |p| if p[1] == 0 { 60.0 } else { -20.0 });
    c.walls[2] = Some(fix(warm));
    c.walls[3] = Some(fix(cold));
    let line = |y: f64| 90.0 - (90.0 + 50.0) * y / 9.0;
    let front = 9.0 * 90.0 / (90.0 + 50.0);
    let mut s = Scene::new(&c);
    // The slowest wave between held walls dies by `π² r / 9²` a step, `r` = 0.08 the smaller
    // `a dt / h²`: e⁻⁹⁷ over 10,000 steps, and the 5 cells that melt before that take
    // `5² / (2 · 0.08 · St)`, about 140 steps at a Stefan number of 1.1.
    s.box_steps(100, 100);
    let (t, solid) = (s.temperatures(), s.solid());
    let mut seen = [0; 2];
    for ((p, t), solid) in places(c.cells).into_iter().zip(t).zip(solid) {
        let y = p[1] as f64 + 0.5;
        let kt = line(y);
        let want = if kt > 0.0 { kt / 1.0 } else { kt / 2.0 };
        assert!((t - want).abs() < 1e-9, "{t} against {want} at {y}");
        assert_eq!(solid.to_bits(), f64::from(u8::from(y > front)).to_bits());
        seen[usize::from(y > front)] += 1;
    }
    // the front at 5.79: six layers of 80 cells on the warm side
    assert_eq!(seen, [480, 240]);
}

/// A box with every kind of cell, walls of all kinds and a pace.
fn mixed() -> MeltingBoxConfig {
    let mut dice = Dice(11);
    let mut c = config([9, 10, 8], [1.6, 2e6, 0.7, 3e6, 2e8], |_| 0.0);
    for t in &mut c.temperatures {
        *t = fix(dice.roll() * 160.0 - 100.0);
    }
    c.melting_point = fix(12.5);
    c.pace = fix(30.25);
    c.walls = [Some(80.0), None, None, Some(-60.0), Some(20.0), None].map(|t| t.map(fix));
    c
}

/// In mid-run, with time owed and heat from walls and hand.
fn mixed_scene() -> Scene {
    let mut s = Scene::new(&mixed());
    for n in 0..40 {
        s.step(Fix128::from_ratio(1, 50));
        if n % 9 == 4 {
            let joules = if n % 2 == 0 { 9.0 } else { -4.0 };
            let at = Vec3Fix::new(fix(0.007), fix(0.012), fix(0.01));
            s.with(|b| b.warm(at, fix(0.004), fix(joules)))
                .expect("within the limits");
        }
    }
    assert!(s.with(|b| b.owed() > Fix128::ZERO
        && b.steps() > 40
        && !b.heat_from_hand().is_zero()
        && !b.heat_from_walls().is_zero()));
    s
}

/// The ledgers hold to the last bit, and in joules against a count from temperatures and solid
/// parts, which know nothing of the ledgers.
#[test]
fn heat_is_what_the_walls_and_the_hand_gave() {
    let c = mixed();
    let joules = |s: &mut Scene| -> f64 {
        let volume = 0.002_f64.powi(3);
        s.temperatures()
            .iter()
            .zip(s.solid())
            .map(|(t, solid)| {
                let above = t - 12.5;
                let own = if above < 0.0 { 2e6 } else { 3e6 } * above;
                (own + 2e8 * (1.0 - solid)) * volume
            })
            .sum()
    };
    let before = joules(&mut Scene::new(&c));
    let mut s = mixed_scene();
    let state = s.with(|b| payload(b));
    let head = numbers(&state[..HEAD], 20);
    let cells: i128 = numbers(&state, HEAD).into_iter().map(raw).sum();
    let ledgers: i128 = head[1..].iter().copied().map(raw).sum();
    assert_eq!((head.len(), cells), (4, ledgers));
    let (walls, hand) = s.with(|b| (b.heat_from_walls().to_f64(), b.heat_from_hand().to_f64()));
    let gained = joules(&mut s) - before;
    println!("gained {gained} J, walls {walls}, hand {hand}");
    assert!(walls.abs() > 1.0 && hand.abs() > 1.0);
    assert!((gained - walls - hand).abs() < 1e-7 * (walls.abs() + hand.abs()));
}

/// oracle: a step gives every cell a mean of old values. A flow is a difference of two products
/// rounded to half a unit each, twice that at a wall, so a cell gets at most 6 faces times
/// 2 units past the extremes in a step.
#[test]
fn no_cell_passes_the_warmest_or_the_coldest() {
    let mut c = mixed();
    c.pace = Fix128::ONE;
    c.melting_point = Fix128::ZERO;
    // the first two cells hold the heat of the warmest and the coldest wall
    c.temperatures[0] = fix(80.0);
    c.temperatures[1] = fix(-100.0);
    let mut s = Scene::new(&c);
    let start = s.with(|b| heat(b));
    let low = start.iter().copied().map(raw).min().expect("cells");
    let high = start.iter().copied().map(raw).max().expect("cells");
    assert_eq!((high, low), (raw(start[0]), raw(start[1])));
    let mut last = start;
    for k in 1..=400 {
        s.box_steps(1, 1);
        let now = s.with(|b| heat(b));
        assert_ne!(now, last);
        assert!(now
            .iter()
            .all(|h| (low - 12 * k..=high + 12 * k).contains(&raw(*h))));
        last = now;
    }
    // against walls at the very limits a box takes its own snapshot back
    for limit in [1000.0, -1000.0] {
        let mut dice = Dice(3);
        let mut c = config([8; 3], ICE_AND_WATER, |_| limit);
        for t in &mut c.temperatures[..200] {
            *t = fix(limit * (0.99 + 0.01 * dice.roll()));
        }
        c.walls = [Some(fix(limit)); 6];
        let mut s = Scene::new(&c);
        for _ in 0..20 {
            s.box_steps(1, 50);
            s.with(|b| b.check_state(&payload(b))).expect("its own");
        }
    }
}

/// The 48 turns and mirrors: an axis for each axis, and which of them run backwards.
fn maps() -> Vec<([usize; 3], [bool; 3])> {
    let mut out = Vec::new();
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        for back in 0..8 {
            out.push((order, [0, 1, 2].map(|k| (back >> k) & 1 == 1)));
        }
    }
    out
}

/// A start turned or mirrored in a cube with six walls alike gives the cells turned or mirrored,
/// bit for bit. A ball in the middle, which is its own image, keeps all 48 images.
#[test]
fn a_turned_start_gives_turned_cells() {
    let n = 9;
    let mut dice = Dice(5);
    let any: Vec<f64> = (0..n * n * n).map(|_| dice.roll() * 90.0 - 50.0).collect();
    let index = |p: [usize; 3]| (p[2] * n + p[1]) * n + p[0];
    let image = |p: [usize; 3], (order, back): ([usize; 3], [bool; 3])| {
        [0, 1, 2].map(|k| {
            let x = p[order[k]];
            if back[k] {
                n - 1 - x
            } else {
                x
            }
        })
    };
    let run = |at: &dyn Fn([usize; 3]) -> f64| {
        let mut c = config([n; 3], ICE_AND_WATER, at);
        c.walls = [Some(fix(35.0)); 6];
        let mut s = Scene::new(&c);
        s.box_steps(1, 60);
        s.with(|b| heat(b))
    };
    let still = run(&|p| any[index(p)]);
    let ball = run(&|p| {
        let r: i64 = p.iter().map(|x| (*x as i64 - 4).pow(2)).sum();
        if r <= 17 {
            -3.0
        } else {
            20.0
        }
    });
    let mut different = BTreeSet::new();
    for map in maps() {
        let turned = run(&|p| any[index(image(p, map))]);
        for p in places([n; 3]) {
            assert_eq!(turned[index(p)], still[index(image(p, map))], "{map:?}");
            assert_eq!(ball[index(p)], ball[index(image(p, map))], "{map:?}");
        }
        different.insert(turned.into_iter().map(raw).collect::<Vec<_>>());
    }
    assert_eq!(different.len(), 48);
}

/// Each edge once each way, so the mesh is closed; the volume by the divergence theorem, above 0
/// when the triangles are turned outward.
fn closed_volume(mesh: &CollisionMesh) -> f64 {
    let mut edges: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for t in &mesh.triangles {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *edges.entry((a, b)).or_default() += 1;
        }
    }
    assert!(edges
        .iter()
        .all(|((a, b), n)| *n == 1 && edges.get(&(*b, *a)) == Some(&1)));
    let v: Vec<[f64; 3]> = mesh
        .vertices
        .iter()
        .map(|v| [v.x, v.y, v.z].map(Fix128::to_f64))
        .collect();
    mesh.triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| v[i]);
            (a[0] * (b[1] * c[2] - b[2] * c[1])
                + a[1] * (b[2] * c[0] - b[0] * c[2])
                + a[2] * (b[0] * c[1] - b[1] * c[0]))
                / 6.0
        })
        .sum()
}

/// oracle: every corner of the surface lies between two centres where the straight line between
/// their solid parts is at a half; what is around the box is not solid.
fn on_the_level(mesh: &CollisionMesh, solid: &[f64], n: [usize; 3]) {
    let part = |p: [f64; 3]| {
        let inside = (0..3).all(|k| p[k] >= 0.0 && p[k] < n[k] as f64);
        if inside {
            solid[(p[2] as usize * n[1] + p[1] as usize) * n[0] + p[0] as usize]
        } else {
            0.0
        }
    };
    for v in &mesh.vertices {
        let at = [v.x, v.y, v.z].map(|x| x.to_f64() / 0.002 - 0.5);
        let low = at.map(|x| (x + 1e-9).floor());
        let past = [0, 1, 2].map(|k| at[k] - low[k]);
        let f = past.into_iter().fold(0.0, f64::max);
        assert!(f > 1e-6 && past.iter().all(|x| x.abs() < 1e-9 || (x - f).abs() < 1e-9));
        let high = [0, 1, 2].map(|k| low[k] + f64::from(u8::from(past[k] > 1e-9)));
        let there = part(low) * (1.0 - f) + part(high) * f;
        assert!((there - 0.5).abs() < 1e-6, "{there} at {at:?}");
    }
}

/// Ice of 8³ cells in warm water. The volume may be off by 6 % of the start: a float model with
/// its own tetrahedra gives 4.2 % here, looked at every 50 steps or every step. Drawn
/// where a cell is 0.4 solid it would be off by 8.4 %; a smaller slip is for `on_the_level`.
#[test]
fn the_surface_is_closed_and_holds_the_solid() {
    let n = [16; 3];
    let ice = |p: [usize; 3]| p.iter().all(|x| (4..12).contains(x));
    let c = config(n, ICE_AND_WATER, |p| if ice(p) { -5.0 } else { 18.0 });
    let (mut s, mut quiet) = (Scene::new(&c), Scene::new(&c));
    let cell = 0.002_f64.powi(3);
    let (mut compared, mut worst) = (0, 0.0_f64);
    let mut left = 512.0;
    while left > 10.0 && compared < 100 {
        let (mesh, volume) = s.with(|b| (b.surface(), b.solid_volume()));
        let solid = s.solid();
        left = solid.iter().sum();
        assert!((volume.to_f64() / cell - left).abs() < 1e-6);
        on_the_level(&mesh, &solid, n);
        if solid.iter().any(|x| *x > 0.5) {
            worst = worst.max((closed_volume(&mesh) / cell - left).abs() / 512.0);
        }
        compared += 1;
        s.box_steps(1, 50);
        quiet.box_steps(1, 50);
    }
    println!("{compared} surfaces, off by at most {worst:.4}, {left} cells left");
    assert!(compared > 20 && left < 400.0);
    assert!(worst <= 0.06, "{worst}");
    assert_eq!(s.world.snapshot_world(), quiet.world.snapshot_world());
}

/// Solid at the walls is closed there too, in a box with three different sides. Along its edges
/// the drawn box is cut off, which is under 1 % of it.
#[test]
fn solid_at_the_walls_is_closed_and_no_solid_has_no_surface() {
    let n = [8, 10, 13];
    let mut full = Scene::new(&config(n, ICE_AND_WATER, |_| -1.0));
    let mesh = full.with(|b| b.surface());
    on_the_level(&mesh, &[1.0; 8 * 10 * 13], n);
    let volume = closed_volume(&mesh) / 0.002_f64.powi(3);
    assert!((0.99..1.0).contains(&(volume / 1040.0)), "{volume}");
    for (k, side) in n.into_iter().enumerate() {
        let along = |v: &Vec3Fix| [v.x, v.y, v.z][k].to_f64();
        let low = mesh.vertices.iter().map(along).fold(1.0, f64::min);
        let high = mesh.vertices.iter().map(along).fold(0.0, f64::max);
        assert!(low.abs() < 1e-12 && (high - 0.002 * side as f64).abs() < 1e-12);
    }
    let mut none = Scene::new(&config(n, ICE_AND_WATER, |_| 1.0));
    let mesh = none.with(|b| b.surface());
    assert!(mesh.vertices.is_empty() && mesh.triangles.is_empty());
    assert!(none.with(|b| b.solid_volume()).is_zero());
}

/// `steps · step + owed` is the sum of all frames times the pace, and the cells after a number
/// of steps are the same whatever the frames were.
#[test]
fn the_clock_owes_what_is_left_and_frames_do_not_matter() {
    let c = mixed();
    let mut seen: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
    let (mut shared, mut steps_of) = (0, Vec::new());
    let uneven: Vec<Fix128> = (0..50)
        .map(|n| Fix128::from_ratio(3 + n * n % 31, 1000))
        .collect();
    for frames in [
        vec![Fix128::from_ratio(1, 60)],
        vec![Fix128::from_ratio(1, 50)],
        uneven,
    ] {
        let mut s = Scene::new(&c);
        let mut sum = Fix128::ZERO;
        for k in 0..100 {
            let dt = frames[k % frames.len()];
            sum = sum + dt * c.pace;
            s.step(dt);
            let (steps, step, owed, state) =
                s.with(|b| (b.steps(), b.step_length(), b.owed(), payload(b)));
            assert_eq!(raw(step) * i128::from(steps) + raw(owed), raw(sum));
            assert!(!owed.is_negative() && owed < step);
            assert_eq!(s.with(|b| b.time() + b.owed()), sum);
            let cells = state[HEAD..].to_vec();
            if let Some(other) = seen.get(&steps) {
                assert_eq!(*other, cells, "after {steps} steps");
                shared += 1;
            }
            seen.insert(steps, cells);
        }
        steps_of.push(s.with(|b| b.steps()));
    }
    println!("{shared} compared, {steps_of:?} steps");
    // each run passes some step counts of the others: they take 0 to 2 steps a frame
    assert!(shared > 50, "{shared}");
}

/// oracle: the step is `h² / (10 a)` of the faster of the two, here the solid: 4e-6 / 8e-6.
#[test]
fn the_faster_side_sets_the_step_and_a_long_frame_is_a_fault() {
    let solid_leads = MeltingBoxParticipant::new(&mixed()).expect("a box");
    assert!((solid_leads.step_length().to_f64() - 0.5).abs() < 1e-12);
    let swapped = config([8; 3], [0.7, 3e6, 1.6, 2e6, 2e8], |_| -1.0);
    let b = MeltingBoxParticipant::new(&swapped).expect("a box");
    assert_eq!(b.step_length(), solid_leads.step_length());
    let step = b.step_length();
    let longest = step * Fix128::from_int(MELTING_BOX_MAX_STEPS) + step - ULP;
    assert_eq!(b.steps_due(longest), Some(1 << 16));
    assert_eq!(b.steps_due(longest + ULP), None);
    assert_eq!(b.steps_due(step - ULP), Some(0));
    assert_eq!(b.steps_due(step), Some(1));
    let before = payload(&b);
    let mut s = Scene::of(b);
    s.world.step(longest + ULP).expect_err("too many steps");
    assert_eq!(
        s.world.fault(),
        Some(WorldFault::Participant {
            index: 0,
            kind: MELTING_BOX_PARTICIPANT_KIND,
            fault: ParticipantFault::OutOfRange,
        })
    );
    s.world.clear_fault();
    assert_eq!(s.with(|b| payload(b)), before);
}

/// oracle: the heat is shared by the cells whose centre lies in the ball, counted here, and warms
/// each by its share over its volume and capacity.
#[test]
fn a_hand_warms_the_cells_in_its_ball() {
    let n = [8, 9, 10];
    let mut s = Scene::new(&config(n, ICE_AND_WATER, |_| -30.0));
    let (centre, radius) = ([0.005, 0.0082, 0.013], 0.0045);
    let before = s.temperatures();
    let at = Vec3Fix::new(fix(centre[0]), fix(centre[1]), fix(centre[2]));
    s.with(|b| b.warm(at, fix(radius), fix(7.5)))
        .expect("within the limits");
    let inside: Vec<bool> = places(n)
        .into_iter()
        .map(|p| {
            let d: f64 = (0..3)
                .map(|k| ((p[k] as f64 + 0.5) * 0.002 - centre[k]).powi(2))
                .sum();
            d.sqrt() < radius
        })
        .collect();
    let count = inside.iter().filter(|x| **x).count();
    // a ball of that radius holds 4/3 π 2.25³ = 47.7 cells
    assert!((40..56).contains(&count), "{count}");
    let warmer = 7.5 / (count as f64 * 8e-9 * 1.93e6);
    for ((old, new), inside) in before.iter().zip(s.temperatures()).zip(&inside) {
        let want = if *inside { warmer } else { 0.0 };
        assert!((new - old - want).abs() < 1e-6, "{old} to {new}");
    }
    let hand = |s: &mut Scene| s.with(|b| b.heat_from_hand().to_f64());
    assert!((hand(&mut s) - 7.5).abs() < 1e-9);
    s.with(|b| b.warm(at, fix(radius), fix(-7.5)))
        .expect("within the limits");
    assert!(hand(&mut s).abs() < 1e-9);
}

#[test]
fn a_hand_past_a_limit_is_refused_by_name_and_changes_nothing() {
    let mut c = config([8; 3], [1.0, 1e7, 1.0, 1e7, 1e10], |_| -10.0);
    c.cell = Fix128::ONE;
    let mut s = Scene::new(&c);
    let far = Fix128::from_int(1 << 20);
    let middle = Vec3Fix::from_int(4, 4, 4);
    let before = s.with(|b| payload(b));
    let mut tried = 0;
    let mut refuse = |at: Vec3Fix, radius: Fix128, heat: Fix128, want: MeltWarmError| {
        assert_eq!(s.with(|b| b.warm(at, radius, heat)), Err(want));
        assert_eq!(s.with(|b| payload(b)), before);
        tried += 1;
    };
    let (one, all) = (Fix128::ONE, Fix128::from_int(20));
    refuse(middle, Fix128::ZERO, one, MeltWarmError::Miss);
    refuse(middle, -one, one, MeltWarmError::Miss);
    refuse(Vec3Fix::from_int(-3, 4, 4), one, one, MeltWarmError::Miss);
    refuse(middle, all, fix(1.1e13), MeltWarmError::Limit);
    refuse(middle, all, fix(-1.1e13), MeltWarmError::Limit);
    refuse(
        middle,
        all,
        Fix128::from_raw(i64::MIN, 0),
        MeltWarmError::Limit,
    );
    refuse(middle, far + ULP, one, MeltWarmError::Range);
    for k in 0..3 {
        for side in [far + ULP, -far - ULP] {
            let mut at = [Fix128::ZERO; 3];
            at[k] = side;
            refuse(
                Vec3Fix::new(at[0], at[1], at[2]),
                all,
                one,
                MeltWarmError::Range,
            );
        }
    }
    assert_eq!(tried, 13);
    // 1.953 parts of the latent heat a cell; 1000 above the melting point are 2
    s.with(|b| b.warm(middle, all, fix(1e13)))
        .expect("within the limits");

    // the ledger of the hand near its end: 2⁶¹ J are 230,584,300.9 cells' latent heat
    let mut state = before.clone();
    let taken = Fix128::from_int(230_584_300);
    let put = |state: &mut Vec<u8>, at: usize, x: Fix128| {
        state[at..at + 16].copy_from_slice(&[x.hi.to_le_bytes(), x.lo.to_le_bytes()].concat());
    };
    put(&mut state, 52, -taken);
    put(&mut state, 68, taken);
    let mut full = MeltingBoxParticipant::new(&c).expect("a box");
    full.check_state(&state).expect("just within");
    full.read_state(&state);
    assert_eq!(full.warm(middle, all, fix(1e13)), Err(MeltWarmError::Range));
    assert_eq!(payload(&full), state);
    full.warm(middle, all, fix(-1e12))
        .expect("away from the end");
    let mut past = state.clone();
    put(&mut past, 52, -taken - Fix128::ONE);
    put(&mut past, 68, taken + Fix128::ONE);
    assert_eq!(full.check_state(&past), Err(StateError::InvalidValue));
    // steps of 10⁶ s, so many that their sum has no number
    state[12..20].copy_from_slice(&(i64::MAX as u64).to_le_bytes());
    assert_eq!(full.check_state(&state), Err(StateError::InvalidValue));
    assert_eq!(
        [
            MeltWarmError::Miss,
            MeltWarmError::Limit,
            MeltWarmError::Range
        ]
        .map(MeltWarmError::word),
        ["miss", "limit", "range"]
    );
}

/// Every cell 1000 from the melting point, built so from decimals or brought there by the hand: the
/// saved state is one the box takes back.
#[test]
fn a_box_wholly_at_its_limit_takes_its_own_state_back() {
    let far = fix(1.0);
    let middle = Vec3Fix::new(fix(0.008), fix(0.008), fix(0.008));
    let [_, cs, _, cl, latent] = ICE_AND_WATER;
    let mut tried = 0;
    for tenths in [1, 2, 3, 4, 7] {
        let point = f64::from(tenths) / 10.0;
        for (side, joules) in [(-1.0, -1000.0 * cs), (1.0, latent + 1000.0 * cl)] {
            let end = f64::from(tenths + side as i32 * 10_000) / 10.0;
            let boxed = |t: f64| {
                let mut c = config([8; 3], ICE_AND_WATER, |_| t);
                c.melting_point = fix(point);
                MeltingBoxParticipant::new(&c).expect("at the limit")
            };
            // 512 cells of 8 mm³ from the melting point to the limit
            let whole = joules * 512.0 * 8e-9;
            let mut warmed = boxed(point);
            warmed
                .warm(middle, far, fix(whole))
                .expect("exactly to the limit");
            assert!((warmed.heat_from_hand().to_f64() - whole).abs() < 1e-9 * whole.abs());
            let mut further = boxed(point);
            assert_eq!(
                further.warm(middle, far, fix(whole * (1.0 + 2f64.powi(-30)))),
                Err(MeltWarmError::Limit)
            );
            for own in [boxed(end), warmed] {
                let state = payload(&own);
                own.check_state(&state).expect("its own state");
                let mut again = own.clone();
                again.read_state(&state);
                assert_eq!(payload(&again), state);
                tried += 1;
            }
        }
    }
    assert_eq!(tried, 20);
}

/// Cells so small that their latent heat is 10⁻⁶ J: there the end of the number range comes before
/// that of the joules. The hand's ledger stays within 2⁶² cells' latent heat, so nothing added to a
/// ledger wraps.
#[test]
fn a_ledger_near_the_end_of_the_range_is_refused() {
    let mut c = config([8; 3], [1.0, 1e6, 1.0, 1e6, 1e6], |_| -1.0);
    c.cell = fix(1e-4);
    let mut own = MeltingBoxParticipant::new(&c).expect("a box");
    let state = payload(&own);
    let with = |walls: Fix128, hand: Fix128| {
        let mut s = state.clone();
        for (at, x) in [(52, walls), (68, hand)] {
            s[at..at + 16].copy_from_slice(&[x.hi.to_le_bytes(), x.lo.to_le_bytes()].concat());
        }
        s
    };
    let most = Fix128::from_raw(1 << 62, 0);
    for sign in [Fix128::ONE, -Fix128::ONE] {
        let end = most * sign;
        own.check_state(&with(-end, end)).expect("just within");
        for past in [end + ULP * sign, Fix128::from_raw(i64::MAX, 0) * sign] {
            assert_eq!(
                own.check_state(&with(-past, past)),
                Err(StateError::InvalidValue)
            );
        }
        let full = with(-end, end);
        own.read_state(&full);
        assert_eq!(payload(&own), full);
        let middle = Vec3Fix::new(fix(4e-4), fix(4e-4), fix(4e-4));
        // half a part of the latent heat for each cell, away from the start and back
        let some = fix(512.0 * 0.5e-6) * sign;
        assert_eq!(
            own.warm(middle, Fix128::ONE, some),
            Err(MeltWarmError::Range)
        );
        assert_eq!(payload(&own), full);
        own.warm(middle, Fix128::ONE, -some)
            .expect("away from the end");
    }
}

#[test]
fn a_box_ends_on_the_pinned_digest() {
    let mut s = mixed_scene();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.with(|b| payload(b)) {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    println!("payload digest {h:#018x}");
    assert_eq!(h, 0x684e_30dd_2f3d_56a8, "{h:#018x}");
}

#[test]
fn a_restored_box_runs_on_bit_for_bit() {
    let mut a = mixed_scene();
    let blob = a.world.snapshot_world();
    let mut b = Scene::new(&mixed());
    b.world.restore_world(&blob).expect("the same box");
    for _ in 0..20 {
        a.step(Fix128::from_ratio(1, 50));
        b.step(Fix128::from_ratio(1, 50));
        assert_eq!(a.world.snapshot_world(), b.world.snapshot_world());
    }
    assert_ne!(a.world.snapshot_world(), blob);
}

#[test]
fn the_observations_are_the_clock_and_the_solid() {
    let mut s = mixed_scene();
    let Some(Observed::Exact(seen)) = s.world.observe_participant(0) else {
        panic!("a box without a fault is observed");
    };
    let of = |channel: u32| {
        let found: Vec<Fix128> = seen
            .values()
            .iter()
            .filter(|o| o.0 == channel)
            .map(|o| o.1)
            .collect();
        assert_eq!(found.len(), 1);
        found[0]
    };
    let (steps, owed, solid) = s.with(|b| (b.steps(), b.owed(), b.solid_volume()));
    assert_eq!(of(MELTING_BOX_OBS_STEPS), Fix128::from_int(steps as i64));
    assert_eq!(of(MELTING_BOX_OBS_OWED), owed);
    assert_eq!(of(MELTING_BOX_OBS_SOLID), solid);
}

/// A payload of another box is refused: one setting changed at a time.
#[test]
fn every_setting_is_in_the_digest() {
    let c = mixed();
    let own = MeltingBoxParticipant::new(&c).expect("a box");
    let state = payload(&own);
    let more = |x: Fix128| x * fix(1.0625);
    let mut others = vec![c.clone(); 19];
    // the same number of cells
    others[0].cells = [10, 9, 8];
    others[1].cells = [9, 8, 10];
    others[2].cell = more(c.cell);
    others[3].solid.conductivity = more(c.solid.conductivity);
    others[4].solid.capacity = more(c.solid.capacity);
    others[5].liquid.conductivity = more(c.liquid.conductivity);
    others[6].liquid.capacity = more(c.liquid.capacity);
    others[7].latent_heat = more(c.latent_heat);
    others[8].melting_point = more(c.melting_point);
    others[9].pace = more(c.pace);
    for k in 0..6 {
        others[10 + k].walls[k] = Some(fix(-5.0));
    }
    // held at 0 is not closed, and closed is not held
    others[16].walls[1] = Some(Fix128::ZERO);
    others[17].walls[0] = None;
    others[18].walls = [Some(80.0), None, Some(-60.0), None, Some(20.0), None].map(|t| t.map(fix));
    for (k, c) in others.iter().enumerate() {
        let other = MeltingBoxParticipant::new(c).expect("a box");
        assert_ne!(payload(&other)[4..12], state[4..12], "{k}");
        assert!(other.check_state(&state).is_err(), "{k}");
    }
    own.check_state(&state).expect("its own");
}

#[test]
fn a_damaged_payload_is_refused() {
    let mut s = mixed_scene();
    let (state, own) = s.with(|b| (payload(b), b.clone()));
    let expected = state.len();
    assert_eq!(expected, HEAD + 16 * 720);
    for len in [0, HEAD, expected - 1, expected + 1] {
        let mut cut = state.clone();
        cut.resize(len, 0);
        assert_eq!(
            own.check_state(&cut),
            Err(StateError::Length {
                expected,
                found: len
            })
        );
    }
    let mut tried = 0;
    let mut refuse = |what: &str, edits: &[(usize, Fix128)]| {
        let mut bad = state.clone();
        for (at, x) in edits {
            bad[*at..at + 16].copy_from_slice(&[x.hi.to_le_bytes(), x.lo.to_le_bytes()].concat());
        }
        assert_ne!(bad, state, "{what}");
        assert_eq!(
            own.check_state(&bad),
            Err(StateError::InvalidValue),
            "{what}"
        );
        tried += 1;
    };
    let head = numbers(&state[..HEAD], 20);
    let cells = numbers(&state, HEAD);
    refuse("owed below 0", &[(20, -ULP)]);
    refuse("a whole step owed", &[(20, own.step_length())]);
    refuse("start", &[(36, head[1] + ULP)]);
    refuse("from the walls", &[(52, head[2] + ULP)]);
    refuse("from the hand", &[(68, head[3] - ULP)]);
    refuse("one bit of a cell", &[(HEAD + 16 * 77, cells[77] + ULP)]);
    // the sums hold in these, so that only the range can refuse them
    let much = Fix128::from_int(1 << 40);
    refuse(
        "start past all cells",
        &[(36, head[1] + much), (52, head[2] - much)],
    );
    let hot = Fix128::from_int(17);
    let last = HEAD + 16 * 719;
    refuse(
        "a cell too hot",
        &[(last, hot), (52, head[2] + hot - cells[719])],
    );
    let cold = Fix128::from_int(-11);
    refuse(
        "a cell too cold",
        &[(last, cold), (52, head[2] + cold - cells[719])],
    );
    let most = Fix128::from_raw(i64::MAX, 0);
    refuse("a sum out of range", &[(52, most), (68, most)]);
    assert_eq!(tried, 10);
    for (at, bytes) in [
        (0, &2_u32.to_le_bytes()[..]),
        (4, &[state[4] ^ 1][..]),
        (12, &u64::MAX.to_le_bytes()[..]),
    ] {
        let mut bad = state.clone();
        bad[at..at + bytes.len()].copy_from_slice(bytes);
        assert_eq!(own.check_state(&bad), Err(StateError::InvalidValue));
        let mut kept = own.clone();
        kept.read_state(&bad);
        assert_eq!(payload(&kept), state);
    }
}

#[test]
fn a_box_outside_its_limits_is_refused_by_the_first_one() {
    let base = || config([8; 3], ICE_AND_WATER, |_| -1.0);
    // how often each loop below runs, for the count at the end
    const AXES: usize = 3;
    // what `both` tries, and on how many numbers
    const ENDS: usize = 4;
    const RANGES: usize = 8;
    const TENTHS: i32 = 40;
    const SIDES: [f64; 2] = [-1.0, 1.0];
    let mut tried = 0;
    let mut check = |edit: &dyn Fn(&mut MeltingBoxConfig), want: Result<(), MeltingBoxError>| {
        let mut c = base();
        edit(&mut c);
        assert_eq!(MeltingBoxParticipant::new(&c).map(|_| ()), want);
        tried += 1;
    };
    let sized = |n: [usize; 3]| {
        move |c: &mut MeltingBoxConfig| {
            c.cells = n;
            c.temperatures = vec![-Fix128::ONE; n[0] * n[1] * n[2]];
        }
    };
    check(&|_| {}, Ok(()));
    check(&sized([24; 3]), Ok(()));
    let wrongs = [0, 7, 25];
    for k in 0..AXES {
        for wrong in wrongs {
            let mut n = [8; 3];
            n[k] = wrong;
            check(&sized(n), Err(MeltingBoxError::Cells));
        }
    }
    check(
        &|c| c.temperatures.truncate(511),
        Err(MeltingBoxError::Count),
    );
    check(
        &|c| c.temperatures.push(Fix128::ZERO),
        Err(MeltingBoxError::Count),
    );
    let mut both = |set: &dyn Fn(&mut MeltingBoxConfig, Fix128),
                    [low, high]: [Fix128; 2],
                    why: MeltingBoxError| {
        check(&|c| set(c, low), Ok(()));
        check(&|c| set(c, high), Ok(()));
        check(&|c| set(c, low - ULP), Err(why));
        check(&|c| set(c, high + ULP), Err(why));
    };
    let int = Fix128::from_int;
    let conducts = [Fix128::from_ratio(1, 100), int(1000)];
    let holds = [int(100_000), int(10_000_000)];
    both(
        &|c, x| c.cell = x,
        [Fix128::from_ratio(1, 10_000), Fix128::ONE],
        MeltingBoxError::Size,
    );
    let material = MeltingBoxError::Material;
    both(&|c, x| c.solid.conductivity = x, conducts, material);
    both(&|c, x| c.liquid.conductivity = x, conducts, material);
    both(&|c, x| c.solid.capacity = x, holds, material);
    both(&|c, x| c.liquid.capacity = x, holds, material);
    both(
        &|c, x| c.latent_heat = x,
        [int(1_000_000), int(10_000_000_000)],
        material,
    );
    both(
        &|c, x| c.pace = x,
        [Fix128::ZERO, int(100_000)],
        MeltingBoxError::Pace,
    );
    let hot = MeltingBoxError::Temperature;
    both(
        &|c, x| {
            c.melting_point = x;
            c.temperatures.fill(x);
        },
        [int(-10_000), int(10_000)],
        hot,
    );
    // 1000 from the melting point: exactly there, also when both are decimals and their
    // difference is off by their rounding, and not a 2⁻³⁰ part further
    let mut beside = 0;
    for tenths in 0..TENTHS {
        let point = f64::from(tenths) / 10.0;
        for side in SIDES {
            let end = f64::from(tenths + side as i32 * 10_000) / 10.0;
            beside += usize::from(fix(end) - fix(point) != fix(side * 1000.0));
            let beyond = end + side * 1000.0 * 2f64.powi(-30);
            for (t, want) in [(end, Ok(())), (beyond, Err(hot))] {
                let k = tenths as usize % 6;
                check(
                    &|c| {
                        c.melting_point = fix(point);
                        c.temperatures.fill(fix(point - 1.0));
                        c.walls[k] = Some(fix(t));
                    },
                    want,
                );
                check(
                    &|c| {
                        c.melting_point = fix(point);
                        c.temperatures.fill(fix(t));
                    },
                    want,
                );
            }
        }
    }
    assert!(beside > 20, "{beside}");
    // far off the scale, where a difference would wrap
    check(
        &|c| c.walls[0] = Some(Fix128::from_raw(i64::MIN, 0)),
        Err(hot),
    );
    check(
        &|c| {
            c.melting_point = Fix128::ONE;
            c.temperatures[9] = Fix128::from_raw(i64::MIN, 0);
        },
        Err(hot),
    );
    // a solid 8 cells across, and 7 along each axis in turn
    let across = |n: [usize; 3]| {
        move |c: &mut MeltingBoxConfig| {
            c.cells = [10; 3];
            c.temperatures = places([10; 3])
                .into_iter()
                .map(|p| {
                    let solid = (0..3).all(|k| (1..=n[k]).contains(&p[k]));
                    // one at the melting point is solid
                    if solid {
                        Fix128::ZERO
                    } else {
                        Fix128::ONE
                    }
                })
                .collect();
        }
    };
    check(&across([8; 3]), Ok(()));
    check(&across([0; 3]), Ok(()));
    for k in 0..AXES {
        let mut n = [8; 3];
        n[k] = 7;
        check(&across(n), Err(MeltingBoxError::Small));
    }
    // one within a limit and one past it, each for a wall and for the cells
    let (pair, places) = (2, 2);
    let alone = 2 // the scene itself and the largest
        + 2 // a temperature too few and one too many
        + 2 // a wall and a cell far off the scale
        + 2; // a solid just wide enough, and none
    let expected = alone
        + AXES * wrongs.len()
        + RANGES * ENDS
        + TENTHS as usize * SIDES.len() * pair * places
        + AXES;
    assert_eq!(tried, expected);
}

/// Every product of the law holds at the corners of the ranges: the box is built, steps, keeps
/// its heat and takes its own snapshot back.
#[test]
fn the_corners_of_the_ranges_can_be_held() {
    let mut built = 0;
    for corner in 0..128_u32 {
        let pick = |bit: u32, low: f64, high: f64| {
            if (corner >> bit) & 1 == 0 {
                low
            } else {
                high
            }
        };
        let stuff = [
            pick(0, 0.01, 1000.0),
            pick(1, 1e5, 1e7),
            pick(2, 0.01, 1000.0),
            pick(3, 1e5, 1e7),
            pick(4, 1e6, 1e10),
        ];
        let mut c = config(
            [8; 3],
            stuff,
            |p| if p[0] % 2 == 0 { -1000.0 } else { 1000.0 },
        );
        c.temperatures[511] = fix(-1000.0);
        c.cell = if (corner >> 5) & 1 == 0 {
            Fix128::from_ratio(1, 10_000)
        } else {
            Fix128::ONE
        };
        c.pace = fix(pick(6, 1.0, 100_000.0));
        c.walls = [Some(1000.0), Some(-1000.0), None, None, None, None].map(|t| t.map(fix));
        let mut s = Scene::new(&c);
        // three steps, whatever they last
        let dt = s.with(|b| b.step_length()) * Fix128::from_int(3) / c.pace;
        s.step(dt + ULP);
        let (steps, state) = s.with(|b| (b.steps(), payload(b)));
        assert!((2..=3).contains(&steps), "{corner}: {steps}");
        s.with(|b| b.check_state(&state)).expect("its own");
        assert!(s
            .temperatures()
            .iter()
            .all(|t| (-1000.001..1000.001).contains(t)));
        built += 1;
    }
    assert_eq!(built, 128);
}
