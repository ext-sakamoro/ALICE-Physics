//! Oracles for `atom_box::AtomBoxParticipant`, the box of atoms as a resident of the world.
//! Every motion is made by `PhysicsWorld::step`; what is expected is written here from the
//! formula, in `f64` or in whole numbers.
//!
//! | what | expected from |
//! |---|---|
//! | two atoms | the period, an integral over the well |
//! | thin gas | energy of the pairs from the second virial term, speeds from Maxwell's law |
//! | crystal | the sum over the shells of its lattice, and the pairs in them |
//! | dense gas | energy within 0.1 an atom, momentum within the rounding of the kicks |
//! | clock, edge, restored box | the same bits |
//! | heating | the square of the factor; the ledger counted from outside |
//! | a box that stops | the same world without the box |
#![cfg(feature = "std")]
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: f64 Lennard-Jones well, its period and second virial integral, lattice shells"
)]

use alice_physics_core::atom_box::{
    AtomBoxConfig, AtomBoxError, AtomBoxParticipant, AtomHeatError, AtomStop, ATOM_BOX_MAX_ATOMS,
    ATOM_BOX_MAX_STEPS, ATOM_BOX_PARTICIPANT_KIND,
};
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::world_participant::{
    Participant, ParticipantFault, StateError, WorldFault,
};
use alice_physics_core::{PhysicsConfig, PhysicsWorld, RigidBody};
use std::collections::BTreeMap;

/// Bytes before the atoms, and of an atom.
const HEAD: usize = 88;
const ATOM: usize = 144;
/// Steps in a unit of the atoms' time.
const UNIT: i64 = 128;
const ULP: Fix128 = Fix128::from_raw(0, 1);

fn fix(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

fn raw(x: Fix128) -> i128 {
    (i128::from(x.hi) << 64) | i128::from(x.lo)
}

fn vec(v: [f64; 3]) -> Vec3Fix {
    Vec3Fix::new(fix(v[0]), fix(v[1]), fix(v[2]))
}

fn arr(v: Vec3Fix) -> [f64; 3] {
    [v.x, v.y, v.z].map(Fix128::to_f64)
}

fn square(v: [f64; 3]) -> f64 {
    v.iter().map(|x| x * x).sum()
}

/// Energy of a pair, `4 (r⁻¹² − r⁻⁶)` less its value and its slope at 1.8.
fn well(r: f64) -> f64 {
    let u = |r: f64| 4.0 * (r.powi(-12) - r.powi(-6));
    let c = 1.8_f64;
    let pull = 24.0 * (2.0 * c.powi(-13) - c.powi(-7));
    if r < c {
        u(r) - u(c) + (r - c) * pull
    } else {
        0.0
    }
}

/// Atoms one metre wide for which a unit of speed is 1 m/s.
fn config(sides: [f64; 3], atoms: &[([f64; 3], [f64; 3])]) -> AtomBoxConfig {
    AtomBoxConfig {
        diameter: Fix128::ONE,
        speed: Fix128::ONE,
        sides: vec(sides),
        places: atoms.iter().map(|a| vec(a.0)).collect(),
        velocities: atoms.iter().map(|a| vec(a.1)).collect(),
    }
}

struct Scene {
    world: PhysicsWorld,
}

impl Scene {
    fn new(config: &AtomBoxConfig) -> Self {
        Self::of(AtomBoxParticipant::new(config).expect("a box within its limits"))
    }

    fn of(atoms: AtomBoxParticipant) -> Self {
        let mut world = PhysicsWorld::new(PhysicsConfig::default());
        world.add_participant_typed(atoms).expect("register");
        Self { world }
    }

    fn with<R>(&mut self, look: impl FnOnce(&mut AtomBoxParticipant) -> R) -> R {
        self.world
            .with_participant_mut::<AtomBoxParticipant, _>(0, look)
            .expect("the atoms")
    }

    fn step(&mut self, dt: Fix128) {
        self.world.step(dt).expect("nothing here is refused");
    }

    /// World steps of one step of the atoms each.
    fn atom_steps(&mut self, n: usize) {
        let (dt, before) = self.with(|a| (a.step_length(), a.steps()));
        for _ in 0..n {
            self.step(dt);
        }
        assert_eq!(
            self.with(|a| (a.steps(), a.stopped())),
            (before + n as u64, None)
        );
    }

    fn places(&mut self) -> Vec<[f64; 3]> {
        self.with(|a| a.places()).into_iter().map(arr).collect()
    }

    fn velocities(&mut self) -> Vec<[f64; 3]> {
        self.with(|a| a.velocities()).into_iter().map(arr).collect()
    }

    /// Kinetic and potential energy an atom, summed here from places and velocities.
    fn energy(&mut self, sides: [f64; 3]) -> [f64; 2] {
        let (x, v) = (self.places(), self.velocities());
        let n = x.len() as f64;
        let pairs: f64 = distances(&x, sides).map(well).sum();
        [
            v.into_iter().map(square).sum::<f64>() / (2.0 * n),
            pairs / n,
        ]
    }
}

/// The distances of all pairs to the nearest image.
fn distances(x: &[[f64; 3]], sides: [f64; 3]) -> impl Iterator<Item = f64> + '_ {
    let apart = move |a: [f64; 3], b: [f64; 3]| {
        square([0, 1, 2].map(|k| {
            let d = a[k] - b[k];
            d - sides[k] * (d / sides[k]).round()
        }))
        .sqrt()
    };
    (0..x.len()).flat_map(move |i| (0..i).map(move |j| apart(x[i], x[j])))
}

fn payload(a: &AtomBoxParticipant) -> Vec<u8> {
    let mut out = Vec::new();
    a.write_state(&mut out);
    out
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

    /// A direction in space.
    fn direction(&mut self) -> [f64; 3] {
        loop {
            let v = [0; 3].map(|_| 2.0 * self.roll() - 1.0);
            let s = square(v);
            if s > 0.01 && s < 1.0 {
                return v.map(|x| x / s.sqrt());
            }
        }
    }
}

/// `n³` atoms on a cubic lattice in a cube of `side`, all with `speed`, in pairs of opposite
/// direction (the last one at rest if their number is odd).
fn gas(n: usize, side: f64, speed: f64, seed: u64) -> AtomBoxConfig {
    let mut dice = Dice(seed);
    let count = n * n * n;
    let mut atoms = Vec::new();
    let mut way = [0.0; 3];
    for k in 0..count {
        let place = [k % n, k / n % n, k / (n * n)].map(|c| (c as f64 + 0.5) * side / n as f64);
        way = if k % 2 == 1 {
            way.map(|x| -x)
        } else if k + 1 == count {
            [0.0; 3]
        } else {
            dice.direction()
        };
        atoms.push((place, way.map(|x| x * speed)));
    }
    config([side; 3], &atoms)
}

/// The closest packing, `n³` cubes of four atoms, nearest distance `1`.
fn crystal(n: usize) -> (AtomBoxConfig, f64) {
    // a little over √2, so that no pair is nearer than 1
    let a = 1.414_25;
    let mut atoms = Vec::new();
    for k in 0..n * n * n {
        for o in [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
        ] {
            let c = [k % n, k / n % n, k / (n * n)];
            atoms.push(([0, 1, 2].map(|i| (c[i] as f64 + o[i] + 0.25) * a), [0.0; 3]));
        }
    }
    let side = a * n as f64;
    (config([side; 3], &atoms), a)
}

/// oracle: at the energy `e = u(1.5)` the distance swings between 1.5 and the other point where
/// the well is `e` deep; the period is the integral of `dr / √(e − u)`, taken here over the angle
/// of `r = middle − half · cos`. Velocity Verlet is off by `(ω h)² / 24`, at the steepest place
/// `ω h` is about 0.1.
#[test]
fn two_atoms_swing_with_the_period_of_the_well() {
    let far = 1.5;
    let e = well(far);
    let (mut lo, mut hi) = (0.9, 1.1);
    for _ in 0..100 {
        let m = f64::midpoint(lo, hi);
        if well(m) > e {
            lo = m;
        } else {
            hi = m;
        }
    }
    let (middle, half) = (f64::midpoint(lo, far), (far - lo) / 2.0);
    let n = 200_000;
    let period: f64 = (0..n)
        .map(|k| {
            let t = std::f64::consts::PI * (f64::from(k) + 0.5) / f64::from(n);
            half * t.sin() / (e - well(middle - half * t.cos())).sqrt()
        })
        .sum::<f64>()
        * std::f64::consts::PI
        / f64::from(n);
    let mut s = Scene::new(&config(
        [8.0, 4.0, 4.0],
        &[([3.0, 2.0, 2.0], [0.0; 3]), ([4.5, 2.0, 2.0], [0.0; 3])],
    ));
    let apart = |s: &mut Scene| s.with(|a| a.places()[1].x - a.places()[0].x).to_f64();
    let mut before = apart(&mut s);
    let mut inward = Vec::new();
    for k in 0..6000 {
        s.atom_steps(1);
        let now = apart(&mut s);
        if before > middle && now <= middle {
            let part = (before - middle) / (before - now);
            inward.push((f64::from(k) + part) / UNIT as f64);
        }
        before = now;
    }
    let swings = inward.len() - 1;
    let seen = (inward[swings] - inward[0]) / swings as f64;
    println!("{swings} swings of {seen}, the integral gives {period}");
    assert!(swings > 10);
    assert!((seen / period - 1.0).abs() < 1.0e-3, "{seen} {period}");
}

/// oracle: a thin gas has the pair energy `2π ρ (N−1)/N ∫ u e^(−u/T) r² dr` an atom, and its
/// speeds, all equal at the start, take Maxwell's law: the mean fourth power over the square of
/// the mean second goes from 1 to `5/3 · f/(f + 2)`, `f = 3N − 3` ways to hold a fixed energy.
/// 5 % and 0.1 were set from a float model before the crate had run this.
#[test]
fn a_thin_gas_has_the_energy_and_the_speeds_of_a_gas() {
    let (side, n) = (2500.0_f64.cbrt(), 125.0);
    let (mut pairs, mut heat, mut fourth, mut looks) = (0.0, 0.0, 0.0, 0.0);
    for seed in 1..5 {
        let mut s = Scene::new(&gas(5, side, 2.36, seed));
        let ratio = |v: &[[f64; 3]]| {
            let two: f64 = v.iter().map(|v| square(*v)).sum::<f64>() / n;
            v.iter().map(|v| square(*v).powi(2)).sum::<f64>() / n / (two * two)
        };
        // the one atom at rest: 124 of 125 have the speed
        assert!((ratio(&s.velocities()) - 125.0 / 124.0).abs() < 1.0e-9);
        for k in 0..600 {
            s.atom_steps(10);
            if k >= 150 {
                let [_, u] = s.energy([side; 3]);
                pairs += u;
                heat += s.with(|a| a.temperature()).to_f64();
                fourth += ratio(&s.velocities());
                looks += 1.0;
            }
        }
    }
    let (u, t, fourth) = (pairs / looks, heat / looks, fourth / looks);
    let m = 20_000;
    let dr = 1.3 / f64::from(m);
    let integral: f64 = (0..m)
        .map(|k| {
            let r = 0.5 + (f64::from(k) + 0.5) * dr;
            well(r) * (-well(r) / t).exp() * r * r * dr
        })
        .sum();
    let want = 2.0 * std::f64::consts::PI * 0.05 * (n - 1.0) / n * integral;
    let law = 5.0 / 3.0 * 372.0 / 374.0;
    println!("T {t}: pairs {u}, expected {want}; fourth moment {fourth}, expected {law}");
    assert!((u / want - 1.0).abs() < 0.05, "{u} {want}");
    assert!((fourth - law).abs() < 0.1, "{fourth} {law}");
}

/// oracle: 12 neighbours at `a/√2`, 6 at `a` and 24 at `a √1.5` within 1.8, each pair counted for
/// half: 21 pairs an atom. By symmetry no atom feels a force.
#[test]
fn a_crystal_has_the_energy_of_its_shells_and_stays_at_rest() {
    let (c, a) = crystal(3);
    let near = a / 2.0_f64.sqrt();
    let shells = [(12.0, near), (6.0, a), (24.0, a * 1.5_f64.sqrt())];
    assert!(near > 1.0 && shells[2].1 < 1.8 && a * 2.0_f64.sqrt() > 1.8);
    let want: f64 = shells.iter().map(|(n, r)| n / 2.0 * well(*r)).sum();
    let mut s = Scene::new(&c);
    let u = s.with(|a| a.potential_energy()).to_f64() / 108.0;
    assert!((u - want).abs() < 1.0e-9, "{u} {want}");
    let side = 3.0 * a;
    let pairs = |s: &mut Scene| {
        distances(&s.places(), [side; 3])
            .filter(|r| *r < 1.8)
            .count()
    };
    assert_eq!(pairs(&mut s), 21 * 108);
    let start = s.places();
    s.atom_steps(300);
    for (x, y) in s.places().iter().zip(&start) {
        for k in 0..3 {
            assert!((x[k] - y[k]).abs() < 1.0e-12, "{x:?} {y:?}");
        }
    }
    // the same crystal shaken as hard as the limits let it: never more than 24 pairs an atom
    let mut hot = c;
    let mut dice = Dice(9);
    let speed = (2.0 * (2.99 - want)).sqrt();
    for pair in hot.velocities.chunks_exact_mut(2) {
        let v = dice.direction().map(|x| x * speed);
        pair[0] = vec(v);
        pair[1] = -pair[0];
    }
    let mut s = Scene::new(&hot);
    let mut most = 0;
    for _ in 0..40 {
        s.atom_steps(8);
        most = most.max(pairs(&mut s));
    }
    println!(
        "most pairs of a shaken crystal: {} an atom",
        most as f64 / 108.0
    );
    assert!(most <= 24 * 108 && most > 15 * 108, "{most}");
}

/// The most crowded and hottest gas the limits take: energy within 0.1 an atom over 20 units of
/// time (0.041 in a float model), momentum within half a unit for each of the two kicks.
#[test]
fn a_dense_gas_keeps_its_energy_and_its_momentum() {
    for seed in [3, 4] {
        // 3 pairs an atom at 1, 6 at √2, 4 at √3
        let u = 3.0 * well(1.0) + 6.0 * well(2.0_f64.sqrt()) + 4.0 * well(3.0_f64.sqrt());
        let kinetic = (3.0 - u).min(3.0) - 0.001;
        let speed = (2.0 * kinetic * 125.0 / 124.0).sqrt();
        let mut s = Scene::new(&gas(5, 5.0, speed, seed));
        let [k, p] = s.energy([5.0; 3]);
        assert!((p - u).abs() < 1.0e-9 && (k - kinetic).abs() < 1.0e-6);
        assert!(k + p > 2.99 || k > 2.99);
        let momentum = |s: &mut Scene| {
            s.with(|a| {
                let v = a.system().velocities();
                let sum = v.iter().fold(Vec3Fix::ZERO, |m, v| m + *v);
                [sum.x, sum.y, sum.z].map(raw)
            })
        };
        let before = momentum(&mut s);
        let (mut off, mut steps) = (0.0_f64, 0);
        while steps < 20 * UNIT {
            s.atom_steps(16);
            steps += 16;
            let now = s.energy([5.0; 3]);
            off = off.max((now[0] + now[1] - k - p).abs());
        }
        println!("seed {seed}: energy off by at most {off} an atom");
        assert!(off < 0.1, "{off}");
        let after = momentum(&mut s);
        for i in 0..3 {
            let most = i128::from(125 * steps);
            assert!((after[i] - before[i]).abs() <= most);
        }
    }
}

/// `steps · step + owed` is the sum of all frames, and the atoms after a number of steps are the
/// same whatever the frames were.
#[test]
fn the_clock_owes_what_is_left_and_frames_do_not_matter() {
    let mut c = gas(3, 4.0, 1.5, 7);
    c.diameter = fix(0.3);
    c.speed = fix(2.7);
    for v in c.places.iter_mut().chain([&mut c.sides]) {
        *v = *v * fix(0.3);
    }
    let mut seen: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
    let mut shared = 0;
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
        for k in 0..200 {
            let dt = frames[k % frames.len()];
            sum = sum + dt;
            s.step(dt);
            let (steps, step, owed, state) =
                s.with(|a| (a.steps(), a.step_length(), a.owed(), payload(a)));
            assert_eq!(raw(step) * i128::from(steps) + raw(owed), raw(sum));
            assert!(!owed.is_negative() && owed < step);
            assert_eq!(s.with(|a| a.time() + a.owed()), sum);
            let atoms = state[HEAD..].to_vec();
            if let Some(other) = seen.get(&steps) {
                assert_eq!(*other, atoms, "after {steps} steps");
                shared += 1;
            }
            seen.insert(steps, atoms);
        }
    }
    println!("{shared} compared");
    // 46 by counting in fractions
    assert_eq!(shared, 46);
}

/// The box moved by half its sides, whose halves are exact: every place moves along, bit for bit.
#[test]
fn the_edge_of_the_box_is_no_place() {
    let c = gas(4, 4.0, 2.0, 5);
    let half = Fix128::from_int(2);
    let along = |x: Fix128| if x >= half { x - half } else { x + half };
    let moved = |v: &Vec3Fix| Vec3Fix::new(along(v.x), along(v.y), along(v.z));
    let mut other = c.clone();
    other.places = c.places.iter().map(moved).collect();
    let (mut a, mut b) = (Scene::new(&c), Scene::new(&other));
    let mut crossed = 0;
    for _ in 0..40 {
        let before = a.places();
        a.atom_steps(10);
        b.atom_steps(10);
        let want: Vec<Vec3Fix> = a.with(|a| a.places()).iter().map(moved).collect();
        assert_eq!(b.with(|b| b.places()), want);
        assert_eq!(a.with(|a| a.velocities()), b.with(|b| b.velocities()));
        let far = |(x, y): (&[f64; 3], [f64; 3])| (0..3).any(|k| (x[k] - y[k]).abs() > 2.0);
        crossed += before
            .iter()
            .zip(a.places())
            .filter(|(x, y)| far((x, *y)))
            .count();
    }
    assert!(crossed > 10, "{crossed} atoms went through a side");
}

/// oracle: relative to the common drift every speed is multiplied, so that energy goes with the
/// square of the factor and the drift stays.
#[test]
fn heating_scales_the_motion_about_the_drift() {
    let mut c = gas(3, 4.5, 1.0, 11);
    for v in &mut c.velocities {
        *v = *v + vec([0.5, -0.25, 0.125]);
    }
    let mut s = Scene::new(&c);
    s.atom_steps(50);
    let mut ledger = 0.0;
    let parts = |s: &mut Scene| {
        let v = s.velocities();
        let n = v.len() as f64;
        let drift = [0, 1, 2].map(|k| v.iter().map(|v| v[k]).sum::<f64>() / n);
        let own: f64 = v
            .iter()
            .map(|v| square([0, 1, 2].map(|k| v[k] - drift[k])))
            .sum();
        (drift, own / 2.0)
    };
    for factor in [1.25, 0.5, 1.0, 2.0, 0.0] {
        let (drift, own) = parts(&mut s);
        let t = s.with(|a| a.temperature()).to_f64();
        assert!((t - 2.0 * own / 78.0).abs() < 1.0e-12, "{t} {own}");
        s.with(|a| a.heat(fix(factor))).expect("within the limits");
        let (after, now) = parts(&mut s);
        for k in 0..3 {
            assert!((after[k] - drift[k]).abs() < 1.0e-12);
        }
        assert!((now - factor * factor * own).abs() < 1.0e-10, "{now} {own}");
        ledger += now - own;
        let heat = s.with(|a| a.heat_added()).to_f64();
        assert!((heat - ledger).abs() < 1.0e-9, "{heat} {ledger}");
        s.atom_steps(20);
    }
    // cooled to a standstill it starts to move again by its own forces, and still runs
    assert!(parts(&mut s).1 > 0.0);
    s.atom_steps(200);
}

#[test]
fn heating_past_a_limit_is_refused_by_name_and_changes_nothing() {
    let mut s = Scene::new(&gas(3, 6.0, 1.5, 2));
    let refused = |s: &mut Scene, factor: Fix128, why: AtomHeatError| {
        let before = s.with(|a| payload(a));
        assert_eq!(s.with(|a| a.heat(factor)), Err(why));
        assert_eq!(s.with(|a| payload(a)), before);
    };
    refused(&mut s, -ULP, AtomHeatError::Factor);
    refused(&mut s, Fix128::from_int(2) + ULP, AtomHeatError::Factor);
    refused(&mut s, Fix128::from_int(2), AtomHeatError::Hot);
    // one atom alone may be fast: 11 of 12 in a box of many
    let mut atoms: Vec<_> = (0..64)
        .map(|k| {
            (
                [k % 4, k / 4 % 4, k / 16].map(|c| 1.0 + 2.0 * f64::from(c)),
                [0.0; 3],
            )
        })
        .collect();
    atoms[0].1[0] = 11.0;
    let mut s = Scene::new(&config([8.0; 3], &atoms));
    refused(&mut s, fix(1.125), AtomHeatError::Fast);
    s.with(|a| a.heat(fix(1.0625))).expect("11.7");
}

/// oracle: cooling raises neither the energy nor the fastest speed, so atoms that the rounding of
/// the steps carried past a limit can be cooled, and not heated further.
#[test]
fn atoms_a_little_past_a_limit_can_be_cooled_but_not_heated() {
    // the gas: 26 of 27 atoms at 2.4 hold 2.77 an atom, a tenth faster 3.36. The other: one
    // atom of 64 at 11, then at 12.375
    let mut one = gas(4, 8.0, 0.0, 1);
    one.velocities[5].x = Fix128::from_int(11);
    let scenes = [
        (gas(3, 6.0, 2.4, 2), 1.1, AtomHeatError::Hot),
        (one, 1.125, AtomHeatError::Fast),
    ];
    for (c, by, why) in scenes {
        let mut s = Scene::new(&c);
        let mut state = s.with(|a| payload(a));
        let speeds = s.with(|a| a.velocities());
        for (atom, v) in state[HEAD..].chunks_exact_mut(ATOM).zip(speeds) {
            for (k, x) in [v.x, v.y, v.z].into_iter().enumerate() {
                let x = x * fix(by);
                let at = 48 + 16 * k;
                atom[at..at + 8].copy_from_slice(&x.hi.to_le_bytes());
                atom[at + 8..at + 16].copy_from_slice(&x.lo.to_le_bytes());
            }
        }
        s.with(|a| {
            a.check_state(&state)
                .expect("within 1 an atom of the start");
            a.read_state(&state);
        });
        assert_eq!(s.with(|a| a.heat(fix(1.01))), Err(why));
        assert_eq!(s.with(|a| payload(a)), state);
        // 1 and 0.99 leave the atoms past the limit, 0.9 brings them back
        for factor in [1.0, 0.99, 0.9] {
            s.with(|a| a.heat(fix(factor))).expect("cooling");
        }
        s.with(|a| a.heat(fix(1.01)))
            .expect("below the limit again");
        s.atom_steps(4);
    }
}

/// Atoms at one depth with no speed along it never leave it: every force along it is 0.
#[test]
fn a_flat_sheet_stays_flat_and_counts_two_directions() {
    let atoms: Vec<_> = (0..25)
        .map(|k| {
            let s = if k % 2 == 0 { 1.5 } else { -1.5 };
            let place = [
                f64::from(k % 5) * 1.1 + 0.3,
                f64::from(k / 5) * 1.1 + 0.3,
                1.7,
            ];
            (place, [s, -s / f64::from(1 + k % 3), 0.0])
        })
        .collect();
    let mut s = Scene::new(&config([5.5, 5.5, 3.6], &atoms));
    assert_eq!(s.with(|a| a.directions()), 2);
    for _ in 0..30 {
        s.atom_steps(20);
        for (x, v) in s.with(|a| {
            a.places()
                .into_iter()
                .zip(a.velocities())
                .collect::<Vec<_>>()
        }) {
            assert_eq!((x.z, v.z), (fix(1.7), Fix128::ZERO));
        }
    }
    // and no payload gives it a speed or a place off its depth
    let (state, own) = s.with(|a| (payload(a), a.clone()));
    own.check_state(&state).expect("its own");
    for (at, x) in [(48 + 32, ULP), (32, fix(1.7) + ULP)] {
        let mut bad = state.clone();
        bad[HEAD + at..HEAD + at + 8].copy_from_slice(&x.hi.to_le_bytes());
        bad[HEAD + at + 8..HEAD + at + 16].copy_from_slice(&x.lo.to_le_bytes());
        assert_eq!(own.check_state(&bad), Err(StateError::InvalidValue), "{at}");
    }
    let v = s.velocities();
    let drift = [0, 1, 2].map(|k| v.iter().map(|v| v[k]).sum::<f64>() / 25.0);
    let own: f64 = v
        .iter()
        .map(|v| square([0, 1, 2].map(|k| v[k] - drift[k])))
        .sum();
    let t = s.with(|a| a.temperature()).to_f64();
    assert!((t - own / (2.0 * 24.0)).abs() < 1.0e-12, "{t}");
    for (atom, k) in [(3, 0), (24, 1)] {
        let mut other = atoms.clone();
        if k == 0 {
            other[atom].0[2] = 1.8;
        } else {
            other[atom].1[2] = 0.1;
        }
        let made = AtomBoxParticipant::new(&config([5.5, 5.5, 3.6], &other)).expect("a box");
        assert_eq!(made.directions(), 3);
    }
}

#[test]
#[ignore = "runtime only: 2.56 million steps of 25 atoms, weekly"]
fn a_hot_crowded_sheet_holds_its_energy_for_a_long_time() {
    let u = 2.0 * well(1.0) + 2.0 * well(2.0_f64.sqrt());
    let speed = (2.0 * ((3.0 - u).min(3.0) - 0.001) * 25.0 / 24.0).sqrt();
    let mut dice = Dice(21);
    let mut way = [0.0; 3];
    let atoms: Vec<_> = (0..25)
        .map(|k| {
            if k % 2 == 1 {
                way = way.map(|x| -x);
            } else {
                let [x, y, _] = dice.direction();
                let s = if k == 24 {
                    0.0
                } else {
                    speed / (x * x + y * y).sqrt()
                };
                way = [x * s, y * s, 0.0];
            }
            ([f64::from(k % 5) + 0.5, f64::from(k / 5) + 0.5, 2.0], way)
        })
        .collect();
    let mut s = Scene::new(&config([5.0, 5.0, 4.0], &atoms));
    let sum = |[k, p]: [f64; 2]| k + p;
    let start = sum(s.energy([5.0, 5.0, 4.0]));
    let mut off = 0.0_f64;
    for _ in 0..20_000 {
        s.atom_steps(UNIT as usize);
        off = off.max((sum(s.energy([5.0, 5.0, 4.0])) - start).abs());
    }
    println!("energy off by at most {off} an atom in 20,000 units of time");
    assert!(off < 1.0);
}

/// Two atoms `apart` on the x axis that come at each other with `speed`, past the limit of the
/// start: a payload brings it about.
fn head_on(apart: f64, speed: f64) -> AtomBoxParticipant {
    let still = config(
        [8.0, 4.0, 4.0],
        &[
            ([3.0, 2.0, 2.0], [0.0; 3]),
            ([3.0 + apart, 2.0, 2.0], [0.0; 3]),
        ],
    );
    let mut a = AtomBoxParticipant::new(&still).expect("a box");
    let mut bytes = payload(&a);
    let put = |bytes: &mut Vec<u8>, at: usize, x: Fix128| {
        bytes[at..at + 8].copy_from_slice(&x.hi.to_le_bytes());
        bytes[at + 8..at + 16].copy_from_slice(&x.lo.to_le_bytes());
    };
    put(&mut bytes, HEAD + 48, fix(speed));
    put(&mut bytes, HEAD + ATOM + 48, fix(-speed));
    let start = a.potential_energy() + fix(speed) * fix(speed);
    put(&mut bytes, 52, start);
    a.check_state(&bytes).expect("a state within its bound");
    a.read_state(&bytes);
    a
}

#[test]
fn a_box_that_cannot_go_on_stops_alone_and_says_why() {
    // after one step the atoms are half a diameter apart: 16,000 units of energy too many. In the
    // second scene 1/500, whose twelfth power is past the number range
    for (apart, why) in [(0.5, AtomStop::Drift), (0.002, AtomStop::OutOfRange)] {
        let a = head_on(1.5, (1.5 - apart) / 2.0 * UNIT as f64);
        let places = a.places();
        let mut s = Scene::of(a);
        let mut alone = PhysicsWorld::new(PhysicsConfig::default());
        for w in [&mut s.world, &mut alone] {
            w.add_body(RigidBody::new_dynamic(
                Vec3Fix::from_int(0, 50, 0),
                Fix128::ONE,
            ));
        }
        for _ in 0..30 {
            s.step(Fix128::from_ratio(1, 60));
            alone
                .step(Fix128::from_ratio(1, 60))
                .expect("a falling ball");
        }
        let state = s.with(|a| (a.stopped(), a.steps(), a.owed(), a.places()));
        assert_eq!(state, (Some(why), 0, Fix128::ZERO, places));
        assert_eq!(s.world.bodies[0].position, alone.bodies[0].position);
        assert!(s.world.bodies[0].position.y < Fix128::from_int(50));
        assert_eq!(s.with(|a| a.steps_due(Fix128::from_int(1 << 40))), Some(0));
        let refused = s.with(|a| a.heat(Fix128::ONE));
        assert_eq!(refused, Err(AtomHeatError::Stopped(why)));
        let state = s.with(|a| payload(a));
        let mut fresh = head_on(1.5, 1.0);
        fresh.check_state(&state).expect("a stopped box is a state");
        fresh.read_state(&state);
        assert_eq!((fresh.stopped(), payload(&fresh)), (Some(why), state));
    }
    assert_eq!(
        AtomStop::ALL.map(|s| (s.name(), s.code())),
        [("drift", 1), ("range", 2)]
    );
}

#[test]
fn a_step_too_long_is_a_fault_and_leaves_the_atoms() {
    let c = gas(2, 4.0, 1.0, 1);
    let step = Fix128::from_ratio(1, UNIT);
    let longest = step * Fix128::from_int(ATOM_BOX_MAX_STEPS) + step - ULP;
    let a = AtomBoxParticipant::new(&c).expect("a box");
    assert_eq!(a.steps_due(longest), Some(1 << 16));
    assert_eq!(a.steps_due(longest + ULP), None);
    assert_eq!(a.steps_due(step - ULP), Some(0));
    assert_eq!(a.steps_due(step), Some(1));
    let before = payload(&a);
    let mut s = Scene::of(a);
    s.world.step(longest + ULP).expect_err("too many steps");
    assert_eq!(
        s.world.fault(),
        Some(WorldFault::Participant {
            index: 0,
            kind: ATOM_BOX_PARTICIPANT_KIND,
            fault: ParticipantFault::OutOfRange,
        })
    );
    s.world.clear_fault();
    assert_eq!(s.with(|a| payload(a)), before);
}

fn mixed() -> AtomBoxConfig {
    let mut c = gas(3, 4.25, 1.75, 13);
    c.diameter = fix(0.4);
    c.speed = fix(1.3);
    c.sides = vec([1.7, 1.9, 1.8]);
    for x in &mut c.places {
        *x = *x * fix(0.4);
    }
    for v in &mut c.velocities {
        *v = *v * fix(1.3) + vec([0.1, 0.0, -0.05]);
    }
    c
}

/// In mid-run, with time owed and heat put in.
fn mixed_scene() -> Scene {
    let mut s = Scene::new(&mixed());
    for n in 0..40 {
        s.step(Fix128::from_ratio(1, 50));
        if n % 9 == 4 {
            let factor = if n % 2 == 0 { 0.75 } else { 1.125 };
            s.with(|a| a.heat(fix(factor))).expect("within the limits");
        }
    }
    assert!(s.with(|a| a.owed() > Fix128::ZERO && !a.heat_added().is_zero()));
    s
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
fn a_box_ends_on_the_pinned_digest() {
    let mut s = mixed_scene();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.with(|a| payload(a)) {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    println!("payload digest {h:#018x}");
    assert_eq!(h, 0x6149_2822_2b61_94fb, "{h:#018x}");
}

/// A payload of another box is refused: one setting changed at a time.
#[test]
fn every_setting_is_in_the_digest() {
    let c = mixed();
    let own = AtomBoxParticipant::new(&c).expect("a box");
    let state = payload(&own);
    let mut others = vec![c.clone(); 7];
    others[0].sides.x = fix(1.71);
    others[1].sides.y = fix(1.91);
    others[2].sides.z = fix(1.81);
    others[3].speed = fix(1.31);
    others[4].places.pop();
    others[4].velocities.pop();
    // flat: every atom of the lowest layer only
    others[5].places.truncate(9);
    others[5].velocities.truncate(9);
    // everything twice as large and twice as fast: the same atoms, places twice as far apart
    let twice = |v: &mut Vec3Fix| *v = *v + *v;
    let large = &mut others[6];
    large.diameter = large.diameter.double();
    large.speed = large.speed.double();
    twice(&mut large.sides);
    large.places.iter_mut().for_each(twice);
    large.velocities.iter_mut().for_each(twice);
    let mut three = others[5].clone();
    for v in &mut others[5].velocities {
        v.z = Fix128::ZERO;
    }
    three.velocities[4].z = fix(0.1);
    let digest = |c: &AtomBoxConfig| {
        let a = AtomBoxParticipant::new(c).expect("a box");
        payload(&a)[4..12].to_vec()
    };
    assert_ne!(digest(&others[5]), digest(&three), "directions");
    for (k, c) in others.iter().enumerate() {
        assert_ne!(digest(c), state[4..12], "{k}");
        let other = AtomBoxParticipant::new(c).expect("a box");
        assert!(other.check_state(&state).is_err(), "{k}");
    }
    own.check_state(&state).expect("its own");
}

#[test]
fn a_damaged_payload_is_refused() {
    let mut s = mixed_scene();
    let (state, own) = s.with(|a| (payload(a), a.clone()));
    let wrong = Err(StateError::InvalidValue);
    for len in [0, HEAD, state.len() - 1, state.len() + 1] {
        let mut cut = state.clone();
        cut.resize(len, 0);
        let expected = state.len();
        assert_eq!(
            own.check_state(&cut),
            Err(StateError::Length {
                expected,
                found: len
            })
        );
    }
    let mut tried = 0;
    let mut refuse = |what: &str, at: usize, bytes: &[u8]| {
        let mut bad = state.clone();
        bad[at..at + bytes.len()].copy_from_slice(bytes);
        assert_ne!(bad, state, "{what}");
        assert_eq!(own.check_state(&bad), wrong, "{what}");
        tried += 1;
    };
    let put = |x: Fix128| [x.hi.to_le_bytes(), x.lo.to_le_bytes()].concat();
    refuse("version", 0, &2_u32.to_le_bytes());
    refuse("steps", 12, &u64::MAX.to_le_bytes());
    refuse("owed below 0", 20, &put(-ULP));
    refuse("a whole step owed", 20, &put(own.step_length()));
    refuse("heat", 36, &put(own.heat_added() + Fix128::from_int(28)));
    refuse("heat out of range", 36, &put(Fix128::from_raw(i64::MIN, 0)));
    refuse("energy at the start", 52, &put(Fix128::from_int(1000)));
    refuse("potential energy", 68, &put(own.potential_energy() + ULP));
    refuse("stopped with time owed", 84, &1_u32.to_le_bytes());
    refuse("unknown stop", 84, &3_u32.to_le_bytes());
    let sides = own.system().periodic_box().lengths();
    refuse("place at the far side", HEAD, &put(sides.x));
    refuse("place below 0", HEAD + ATOM + 16, &put(-ULP));
    refuse(
        "place moved",
        HEAD + 32,
        &put(own.system().positions()[0].z + ULP),
    );
    refuse(
        "two atoms in one place",
        HEAD,
        &state[HEAD + ATOM..HEAD + ATOM + 48],
    );
    refuse("speed", HEAD + 48, &put(Fix128::from_int(40)));
    refuse(
        "speed out of range",
        HEAD + 48,
        &put(Fix128::from_int(1 << 40)),
    );
    for k in 0..3 {
        let f = own.system().forces()[5];
        let f = [f.x, f.y, f.z][k];
        refuse(
            "one bit of a force",
            HEAD + 5 * ATOM + 96 + 16 * k,
            &put(f + ULP),
        );
    }
    assert_eq!(tried, 19);
    let mut kept = own.clone();
    let mut bad = state.clone();
    bad[0] = 9;
    kept.read_state(&bad);
    assert_eq!(payload(&kept), state);
}

#[test]
fn a_box_outside_its_limits_is_refused_by_the_first_one() {
    let base = || {
        config(
            [4.0; 3],
            &[
                ([1.0; 3], [0.0; 3]),
                ([2.0; 3], [0.0; 3]),
                ([3.0, 3.0, 1.0], [0.0; 3]),
            ],
        )
    };
    let made = |c: &AtomBoxConfig| AtomBoxParticipant::new(c).map(|_| ());
    let mut tried = 0;
    let mut check = |edit: &dyn Fn(&mut AtomBoxConfig), want: Result<(), AtomBoxError>| {
        let mut c = base();
        edit(&mut c);
        assert_eq!(made(&c), want);
        tried += 1;
    };
    check(&|_| {}, Ok(()));
    check(&|c| c.places.truncate(1), Err(AtomBoxError::Atoms));
    check(&|c| c.places.clear(), Err(AtomBoxError::Atoms));
    let many = ATOM_BOX_MAX_ATOMS + 1;
    check(
        &|c| c.places.resize(many, Vec3Fix::ZERO),
        Err(AtomBoxError::Atoms),
    );
    check(&|c| c.velocities.truncate(2), Err(AtomBoxError::Velocities));
    check(
        &|c| c.velocities.push(Vec3Fix::ZERO),
        Err(AtomBoxError::Velocities),
    );
    for x in [Fix128::ZERO, -Fix128::ONE] {
        check(&|c| c.diameter = x, Err(AtomBoxError::Clock));
        check(&|c| c.speed = x, Err(AtomBoxError::Clock));
    }
    check(&|c| c.speed = Fix128::from_int(64), Ok(()));
    check(
        &|c| c.speed = Fix128::from_int(64) + ULP,
        Err(AtomBoxError::Clock),
    );
    check(&|c| c.speed = Fix128::from_ratio(1, 1024), Ok(()));
    check(
        &|c| c.speed = Fix128::from_ratio(1, 1024) - ULP,
        Err(AtomBoxError::Clock),
    );
    let least = Fix128::from_ratio(9, 5).double();
    check(&|c| c.sides.x = least, Ok(()));
    // a 2⁻⁴⁰ part past an end is rounding, a 2⁻³⁰ part is not
    let part = Fix128::from_raw(0, 1 << 34);
    check(&|c| c.sides.x = least - ULP, Ok(()));
    check(
        &|c| c.sides.x = least - least * part,
        Err(AtomBoxError::Side),
    );
    check(&|c| c.sides.y = -Fix128::ONE, Err(AtomBoxError::Side));
    check(&|c| c.sides.z = Fix128::from_int(64), Ok(()));
    check(
        &|c| c.sides.z = Fix128::from_int(64) + Fix128::from_int(64) * part,
        Err(AtomBoxError::Side),
    );
    check(&|c| c.sides.z = Fix128::from_int(64) + ULP, Ok(()));
    // 17³ cells of 1.8 are 4,913, 16 · 16 · 16 are 4,096
    let cube =
        |side: i64| move |c: &mut AtomBoxConfig| c.sides = Vec3Fix::from_int(side, side, side);
    check(&cube(30), Ok(()));
    check(&cube(31), Err(AtomBoxError::Room));
    check(
        &|c| c.places[2].x = Fix128::from_int(4),
        Err(AtomBoxError::Place { atom: 2 }),
    );
    check(
        &|c| c.places[1].y = -ULP,
        Err(AtomBoxError::Place { atom: 1 }),
    );
    let near = |x: f64| move |c: &mut AtomBoxConfig| c.places[1] = vec([1.0 + x, 1.0, 1.0]);
    check(&near(0.875), Err(AtomBoxError::Hot));
    check(&near(0.8749), Err(AtomBoxError::Near { a: 0, b: 1 }));
    check(&near(0.0), Err(AtomBoxError::Near { a: 0, b: 1 }));
    // through the side
    let through = |c: &mut AtomBoxConfig| {
        c.places[0] = vec([0.25, 1.0, 1.0]);
        c.places[2] = vec([3.5, 1.0, 1.0]);
    };
    check(&through, Err(AtomBoxError::Near { a: 0, b: 2 }));
    let fast = |v: [f64; 3]| move |c: &mut AtomBoxConfig| c.velocities[1] = vec(v);
    check(&fast([0.0, 13.0, 0.0]), Err(AtomBoxError::Fast { atom: 1 }));
    check(&fast([8.5, 8.5, 0.0]), Err(AtomBoxError::Fast { atom: 1 }));
    check(
        &fast([f64::from(1 << 30); 3]),
        Err(AtomBoxError::Fast { atom: 1 }),
    );
    check(&fast([12.0, 0.0, 0.0]), Err(AtomBoxError::Hot));
    // the pairs hold less than 0 here, so the motion alone breaks the limit: 9 = 18 / 2
    let still = |c: &mut AtomBoxConfig| {
        c.places = vec![vec([1.0; 3]), vec([2.1, 1.0, 1.0]), vec([1.0, 2.1, 1.0])]
    };
    let at = |v: Fix128| {
        move |c: &mut AtomBoxConfig| {
            still(c);
            c.velocities[0].x = v;
        }
    };
    check(&at(fix(4.2426)), Ok(()));
    check(&at(fix(4.2427)), Err(AtomBoxError::Hot));
    assert_eq!(tried, 35);
}
