//! Oracles for `gas_tube::GasTubeParticipant`, the tube of gas as a resident of the world.
//! Every motion is made by `PhysicsWorld::step`; what is expected is written here from the
//! formula, in `f64` or in whole numbers.
//!
//! | what | expected from |
//! |---|---|
//! | Sod's tube | the exact solution, own bisection for the star pressure |
//! | shock on a wall | the jump relations |
//! | sound | `√(γ p / ρ)`, in gas at rest and in moving gas |
//! | heat | the planar blast wave, front at `t^(2/3)` |
//! | closed tube | whole numbers: mass, and energy less the heat |
//! | mirror, clock, restored gas | the same bits |
//! | a gas that stops | the same world without the tube |
#![cfg(feature = "std")]
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: f64 closed forms of shocks, fans and blast waves"
)]

use alice_physics_core::euler_fv::{
    Conserved, EulerConfig, EulerFv1d, Limiter, Primitive, RiemannSolver,
};
use alice_physics_core::gas_tube::{
    GasPulseError, GasStop, GasTubeConfig, GasTubeError, GasTubeParticipant, GAS_TUBE_MAX_CELLS,
    GAS_TUBE_MAX_ENERGY, GAS_TUBE_MAX_PULSE, GAS_TUBE_MAX_START, GAS_TUBE_MAX_START_SPEED,
    GAS_TUBE_MIN_CELLS, GAS_TUBE_PARTICIPANT_KIND,
};
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::world_participant::{
    Participant, ParticipantFault, StateError, WorldFault,
};
use alice_physics_core::{PhysicsConfig, PhysicsWorld, RigidBody, WorldSnapshotError};

/// Bytes before the cells, and of a cell.
const HEAD: usize = 80;
const CELL: usize = 48;
const G: f64 = 1.4;

fn f(x: Fix128) -> f64 {
    if x.is_negative() {
        -(-x).to_f64()
    } else {
        x.to_f64()
    }
}

fn fix(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

fn raw(x: Fix128) -> i128 {
    (i128::from(x.hi) << 64) | i128::from(x.lo)
}

fn frame() -> Fix128 {
    Fix128::from_ratio(1, 60)
}

/// A tube one metre long in which a unit of speed is 1 m/s; `gas(x)` gives density, speed and
/// pressure at the middle of a cell.
fn tube(n: usize, gamma: f64, open: [bool; 2], gas: impl Fn(f64) -> [f64; 3]) -> GasTubeConfig {
    GasTubeConfig {
        cell: Fix128::from_ratio(1, n as i64),
        speed: Fix128::ONE,
        gamma: fix(gamma),
        open_left: open[0],
        open_right: open[1],
        gas: (0..n)
            .map(|i| {
                let [rho, u, p] = gas((i as f64 + 0.5) / n as f64).map(fix);
                Primitive { rho, u, p }
            })
            .collect(),
    }
}

fn rest(n: usize) -> GasTubeConfig {
    tube(n, G, [false; 2], |_| [1.0, 0.0, 1.0])
}

struct Scene {
    world: PhysicsWorld,
}

impl Scene {
    fn new(config: &GasTubeConfig) -> Self {
        let mut world = PhysicsWorld::new(PhysicsConfig::default());
        let gas = GasTubeParticipant::new(config).expect("a tube within its limits");
        world.add_participant_typed(gas).expect("register");
        Self { world }
    }

    fn step(&mut self, dt: Fix128) {
        self.world.step(dt).expect("nothing here is refused");
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.step(frame());
        }
    }

    /// World steps that each last until the next gas step, `n` of them.
    fn gas_steps(&mut self, n: usize) {
        for _ in 0..n {
            let (steps, dt) = self.with(|g| (g.steps(), g.next_step() - g.owed()));
            self.step(dt);
            assert_eq!(self.with(|g| g.steps()), steps + 1);
        }
    }

    fn with<R>(&mut self, look: impl FnOnce(&mut GasTubeParticipant) -> R) -> R {
        self.world
            .with_participant_mut::<GasTubeParticipant, _>(0, look)
            .expect("the gas")
    }

    fn payload(&mut self) -> Vec<u8> {
        self.with(|g| payload(g))
    }

    /// Density, speed and pressure of every cell.
    fn gas(&mut self) -> Vec<[f64; 3]> {
        self.with(|g| g.gas())
            .iter()
            .map(|w| [f(w.rho), f(w.u), f(w.p)])
            .collect()
    }

    /// The pressure of `cell` after a pulse of `energy`, over the lowest in the tube. `heat` takes
    /// it up to 1024.
    fn rise(&mut self, cell: usize, energy: f64, gamma: f64) -> f64 {
        let gas = self.gas();
        let lowest = gas.iter().fold(f64::MAX, |m, w| m.min(w[2]));
        (gas[cell][2] + (gamma - 1.0) * energy) / lowest
    }

    /// The most energy `heat` can take in `cell` by the rule for the pressure.
    fn room(&mut self, cell: usize, gamma: f64) -> f64 {
        let gas = self.gas();
        let lowest = gas.iter().fold(f64::MAX, |m, w| m.min(w[2]));
        (1024.0 * lowest - gas[cell][2]) / (gamma - 1.0)
    }
}

fn payload(g: &GasTubeParticipant) -> Vec<u8> {
    let mut out = Vec::new();
    g.write_state(&mut out);
    out
}

/// Mass, momentum and energy of the stored numbers, added up as whole numbers.
fn sums(cells: &[Conserved]) -> [i128; 3] {
    cells.iter().fold([0; 3], |s, c| {
        [s[0] + raw(c.rho), s[1] + raw(c.mom), s[2] + raw(c.energy)]
    })
}

/// Pressure and speed between the waves of Sod's tube, and the speed of the shock.
fn sod_star() -> (f64, f64, f64) {
    let (a_left, a_right) = (G.sqrt(), (G * 0.1 / 0.125f64).sqrt());
    let left = |p: f64| 2.0 * a_left / (G - 1.0) * (p.powf((G - 1.0) / (2.0 * G)) - 1.0);
    let right =
        |p: f64| (p - 0.1) * (2.0 / ((G + 1.0) * 0.125) / (p + (G - 1.0) / (G + 1.0) * 0.1)).sqrt();
    let (mut low, mut high) = (0.1, 1.0);
    for _ in 0..100 {
        let p = 0.5 * (low + high);
        if left(p) + right(p) < 0.0 {
            low = p;
        } else {
            high = p;
        }
    }
    let shock = a_right * ((G + 1.0) / (2.0 * G) * low / 0.1 + (G - 1.0) / (2.0 * G)).sqrt();
    (low, right(low), shock)
}

/// The density of Sod's tube at the place `x` from the middle after the time `t`.
fn sod_density(x: f64, t: f64) -> f64 {
    let (p, u, shock) = sod_star();
    let (s, a) = (x / t, G.sqrt());
    let a_star = a * p.powf((G - 1.0) / (2.0 * G));
    let k = (G - 1.0) / (G + 1.0);
    if s < -a {
        1.0
    } else if s < u - a_star {
        (2.0 / (G + 1.0) - k * s / a).powf(2.0 / (G - 1.0))
    } else if s < u {
        p.powf(1.0 / G)
    } else if s < shock {
        0.125 * (p / 0.1 + k) / (k * p / 0.1 + 1.0)
    } else {
        0.125
    }
}

#[test]
fn sods_tube_follows_the_exact_solution() {
    let (p, u, shock) = sod_star();
    // the values of the textbooks
    assert!((p - 0.303_130).abs() < 1e-6 && (u - 0.927_453).abs() < 1e-6);
    assert!((shock - 1.752_156).abs() < 1e-6);
    let error = |n: usize| {
        let sod = |x: f64| {
            if x < 0.5 {
                [1.0, 0.0, 1.0]
            } else {
                [0.125, 0.0, 0.1]
            }
        };
        let mut s = Scene::new(&tube(n, G, [false; 2], sod));
        s.frames(12);
        let t = s.with(|g| f(g.time()));
        assert!(t > 0.19 && t <= 0.2, "{t}");
        let sum: f64 = s
            .gas()
            .iter()
            .enumerate()
            .map(|(i, w)| (w[0] - sod_density((i as f64 + 0.5) / n as f64 - 0.5, t)).abs())
            .sum();
        sum / n as f64
    };
    let (coarse, fine) = (error(100), error(200));
    println!("mean error of the density {coarse:.5} and {fine:.5}");
    // written down before the first run, from a separate f64 program (0.0055 and 0.0030);
    // the first-order scheme gives 0.0147 and 0.0093
    assert!(coarse < 0.0070 && fine < 0.0038 && fine < 0.62 * coarse);
}

#[test]
fn a_shock_comes_back_from_a_wall_as_the_jump_relations_say() {
    // a shock of 4 to 1 runs into gas at rest with density and pressure 1
    let (q, k) = (4.0, (G - 1.0) / (G + 1.0));
    let behind = (q + k) / (k * q + 1.0);
    let shock = (G * ((G + 1.0) / (2.0 * G) * q + (G - 1.0) / (2.0 * G))).sqrt();
    let speed = shock * (1.0 - 1.0 / behind);
    let expected = q * ((3.0 * G - 1.0) * q - (G - 1.0)) / ((G - 1.0) * q + G + 1.0);
    let run = |wall: bool| {
        let start = |x: f64| {
            if x < 0.5 {
                [behind, speed, q]
            } else {
                [1.0, 0.0, 1.0]
            }
        };
        let mut s = Scene::new(&tube(80, G, [true, !wall], start));
        while s.with(|g| f(g.time())) < 0.5 / shock + 0.12 {
            s.gas_steps(1);
        }
        let gas = s.gas();
        let last = &gas[74..];
        let mean = |i: usize| last.iter().map(|w| w[i]).sum::<f64>() / last.len() as f64;
        (mean(2), mean(1))
    };
    let (p, u) = run(true);
    println!("pressure {p:.3} for {expected:.3}, speed {u:.4} of {speed:.3}");
    assert!((p / expected - 1.0).abs() < 0.02 && u.abs() < 0.02 * speed);
    let (p, u) = run(false);
    assert!((p / q - 1.0).abs() < 0.02 && (u / speed - 1.0).abs() < 0.02);
}

#[test]
fn sound_moves_at_its_speed_and_with_the_gas() {
    let (n, size) = (200usize, 1e-3);
    let a = G.sqrt();
    for u0 in [0.0, 0.5] {
        let bump = |x: f64| {
            let y = (x - 0.25) / 0.1;
            if y.abs() < 1.0 {
                size * (1.0 - y * y).powi(2)
            } else {
                0.0
            }
        };
        // a wave that runs to the right only
        let wave = |x: f64| [1.0 + bump(x), u0 + a * bump(x), 1.0 + G * bump(x)];
        let mut s = Scene::new(&tube(n, G, [true; 2], wave));
        let centre = |s: &mut Scene| {
            let (mut sum, mut moment) = (0.0, 0.0);
            for (i, w) in s.gas().iter().enumerate() {
                sum += w[2] - 1.0;
                moment += (w[2] - 1.0) * (i as f64 + 0.5) / n as f64;
            }
            moment / sum
        };
        let from = centre(&mut s);
        s.frames(18);
        let speed = (centre(&mut s) - from) / s.with(|g| f(g.time()));
        let expected = u0 + a;
        println!("speed {speed:.5} for {expected:.5}");
        // the crest is faster by (γ + 1)/2 of its size, 1.2e-3 of a; twice that
        assert!((speed / expected - 1.0).abs() < 2.4e-3);
    }
}

#[test]
fn the_front_of_a_heat_pulse_goes_with_the_two_thirds_power_of_time() {
    let mut s = Scene::new(&rest(200));
    let energy = fix(s.room(100, G) * 0.99);
    s.with(|g| g.heat(100, energy)).expect("a pulse");
    // the time at which the front, at half of its height, is so many cells away
    let mut passed = Vec::new();
    for radius in [10.0, 30.0] {
        loop {
            s.gas_steps(1);
            let gas = s.gas();
            let top = gas[100..].iter().fold(0.0f64, |m, w| m.max(w[2]));
            let half = 0.5 * top;
            let j = (100..200).rfind(|&j| gas[j][2] > half).expect("a front");
            let place = j as f64 - 100.0 + (gas[j][2] - half) / (gas[j][2] - gas[j + 1][2]);
            if place >= radius {
                passed.push((place, s.with(|g| f(g.time())), top));
                break;
            }
        }
    }
    let ((r1, t1, _), (r2, t2, top)) = (passed[0], passed[1]);
    let power = (r2 / r1).ln() / (t2 / t1).ln();
    println!("power {power:.4}, pressure at the end {top:.1}");
    assert!(top > 20.0, "still far above the rest");
    assert!((power - 2.0 / 3.0).abs() < 0.02);
}

/// Pieces of a tube that the fine scheme cannot always step: at `γ = 3`, one half blown
/// against the other and away from its wall. Gas follows a wall no faster than `2 c / (γ − 1)`,
/// here 1.73; at 4 it leaves nothing there until the shock comes back from the other wall, and
/// `heat` takes no pulse while the lowest pressure is next to nothing.
fn blown() -> GasTubeConfig {
    tube(32, 3.0, [false; 2], |x| {
        if x < 0.5 {
            [1.0, 4.0, 1.0]
        } else {
            [1.0, 0.0, 1.0]
        }
    })
}

/// Frames of 1/60 s after which the void of `blown` has filled again: the lowest pressure is over
/// 1 from then on till the pulses come, it was under 1e-5 at frame 8.
const FILLED: usize = 16;

#[test]
fn no_pulse_is_taken_while_the_void_is_open() {
    let mut s = Scene::new(&blown());
    s.frames(8);
    assert!(s.with(|g| g.second_tries()) > 0);
    // a dense cell, far from the void
    let gas = s.gas();
    assert!(gas[20][0] > 1.0 && s.rise(20, 2.5, 3.0) > 1024.0);
    let before = s.payload();
    let refused = s.with(|g| g.heat(20, fix(2.5)));
    assert_eq!(refused, Err(GasPulseError::TooStrong));
    assert_eq!(s.payload(), before);
    s.frames(FILLED - 8);
    s.with(|g| g.heat(20, fix(2.5)))
        .expect("the void has filled");
}

#[test]
fn a_closed_tube_keeps_mass_and_energy_less_the_heat_to_the_last_bit() {
    let mut s = Scene::new(&blown());
    let start = s.with(|g| sums(g.cells()));
    let mut heat = 0;
    for n in 0..60 {
        s.frames(1);
        if n >= FILLED && n % 7 == 3 {
            let energy = fix(3.7 + n as f64 / 9.0);
            // at most 23 by the same scheme in f64
            assert!(s.rise(5 + n / 4, f(energy), 3.0) < 1024.0);
            s.with(|g| g.heat(5 + n / 4, energy)).expect("a pulse");
            heat += raw(energy);
        }
        let now = s.with(|g| sums(g.cells()));
        assert_eq!(now[0], start[0], "mass");
        assert_eq!(now[2] - heat, start[2], "energy");
    }
    let (steps, second, added) = s.with(|g| (g.steps(), g.second_tries(), g.heat_added()));
    println!("{steps} steps, {second} of them in the second try");
    assert_eq!(raw(added), heat);
    assert!(heat > 0 && second > 5 && second < steps);
    assert_eq!(s.with(|g| g.stopped()), None);
}

#[test]
fn without_a_second_try_the_cells_are_those_of_the_plain_solver() {
    // the plain solver with the same scheme, given the lengths of the gas steps
    let config = tube(64, G, [true, false], |x| {
        [1.0 + x, 0.7 - x, if x < 0.4 { 3.0 } else { 0.5 }]
    });
    let mut scheme = EulerConfig::muscl(config.gamma, RiemannSolver::Hllc, Limiter::VanLeer);
    scheme.left = alice_physics_core::euler_fv::Boundary::Transmissive;
    scheme.right = alice_physics_core::euler_fv::Boundary::ReflectiveWall;
    let mut plain = EulerFv1d::new(scheme, config.cell, &config.gas).expect("the solver");
    let mut s = Scene::new(&config);
    for n in 0..200 {
        let dt = s.with(|g| g.next_step());
        plain.step_with_dt(dt).expect("a fine step");
        s.gas_steps(1);
        assert!(s.with(|g| g.cells() == plain.cells()), "step {n}");
    }
    assert_eq!(s.with(|g| g.second_tries()), 0);
}

#[test]
fn a_mirrored_tube_gives_the_mirrored_gas() {
    let config = blown();
    let mut turned = config.clone();
    turned.gas.reverse();
    for w in &mut turned.gas {
        w.u = -w.u;
    }
    let (mut a, mut b) = (Scene::new(&config), Scene::new(&turned));
    let e = fix(20.0);
    for n in 0..40 {
        a.frames(1);
        b.frames(1);
        if n < FILLED {
            continue;
        }
        // at most 54 by the same scheme in f64
        assert!(a.rise(9, 20.0, 3.0) < 1024.0);
        a.with(|g| g.heat(9, e)).expect("a pulse");
        b.with(|g| g.heat(22, e)).expect("a pulse");
    }
    let (x, y) = (
        a.with(|g| g.cells().to_vec()),
        b.with(|g| g.cells().to_vec()),
    );
    for (c, d) in x.iter().zip(y.iter().rev()) {
        assert_eq!((c.rho, c.mom, c.energy), (d.rho, -d.mom, d.energy));
    }
    assert!(a.with(|g| g.second_tries()) > 0);
    assert_eq!(a.with(|g| g.heat_added()), e * Fix128::from_int(24));
    assert_ne!(x[3], x[28], "the gas isn't even");
}

#[test]
fn the_clock_takes_any_frame_and_loses_nothing() {
    const PULSE: usize = 120;
    let frames: [(&str, Vec<Fix128>); 4] = [
        ("60 a second", vec![Fix128::from_ratio(1, 60); 24]),
        ("50 a second", vec![Fix128::from_ratio(1, 50); 20]),
        ("240 a second", vec![Fix128::from_ratio(1, 240); 96]),
        (
            "uneven",
            (0..26)
                .map(|n: i64| Fix128::from_ratio(3 + (n * n) % 31, 1000))
                .collect(),
        ),
    ];
    let pulse = |g: &mut GasTubeParticipant| g.heat(7, fix(2.5)).expect("a pulse");
    // the cells after every number of gas steps, the pulse at step 120: the void has filled, and
    // the steps the fine scheme could not take lie before it
    let mut steady = Scene::new(&blown());
    let mut gas = vec![steady.with(|g| g.cells().to_vec())];
    for n in 1..400 {
        steady.gas_steps(1);
        gas.push(steady.with(|g| g.cells().to_vec()));
        if n == PULSE {
            assert!(steady.with(|g| g.second_tries()) > 0);
            assert!(steady.rise(7, 2.5, 3.0) < 1024.0);
            steady.with(pulse);
        }
    }
    for substeps in [1usize, 5] {
        for (name, frames) in &frames {
            let mut s = Scene::new(&blown());
            s.world.config.substeps = substeps;
            let (mut sum, mut pulsed) = (0, false);
            for &whole in frames {
                // a frame that would run past the pulse is cut there
                let mut left = whole;
                while !pulsed && left > Fix128::ZERO {
                    let to_next = s.with(|g| g.next_step() - g.owed());
                    let dt = to_next.min(left);
                    s.step(dt);
                    left = left - dt;
                    if s.with(|g| g.steps()) == PULSE as u64 {
                        s.with(pulse);
                        pulsed = true;
                    }
                }
                if !left.is_zero() {
                    s.step(left);
                }
                sum += raw(whole);
                s.with(|g| {
                    assert_eq!(raw(g.time()) + raw(g.owed()), sum, "{name}: the clock");
                    assert!(g.owed() < g.next_step(), "{name}: a step was left out");
                    let n = usize::try_from(g.steps()).expect("few steps");
                    // at the step of the pulse the cells may already have the heat
                    assert!(n == PULSE || g.cells() == gas[n], "{name}: after {n} steps");
                });
            }
            assert!(pulsed && s.with(|g| g.steps()) > 200, "{name} ran");
        }
    }
}

/// Pulses as strong as allowed into the middle of a tube of `n` cells, one a frame for `pulses`
/// frames, then `after` frames without: each is taken or refused by name, and the gas goes on.
/// The lowest density has to come before the last frame: until then the gas still thins out.
fn hammer(n: usize, pulses: usize, after: usize) {
    let mid = n * 30 / 64;
    for (gamma, cells) in [
        (1.05, vec![mid]),
        (1.4, vec![mid]),
        (1.4, vec![mid, mid + 1]),
        (3.0, vec![mid]),
    ] {
        let mut s = Scene::new(&tube(n, gamma, [false; 2], |_| [1.0, 0.0, 1.0]));
        let (mut taken, mut thin) = (0, 0);
        let (mut lowest, mut at) = (Fix128::ONE, 0);
        for frame in 0..pulses + after {
            if frame < pulses {
                let cell = cells[frame % cells.len()];
                let energy = (s.room(cell, gamma) * 0.999).min(GAS_TUBE_MAX_PULSE as f64);
                let before = s.payload();
                // no room at all: ask for a little, it is refused as well
                match s.with(|g| g.heat(cell, fix(energy.max(1.0)))) {
                    Ok(()) => taken += 1,
                    Err(why) => {
                        assert!(
                            matches!(why, GasPulseError::TooThin | GasPulseError::TooStrong),
                            "{why}"
                        );
                        thin += usize::from(why == GasPulseError::TooThin);
                        assert_eq!(s.payload(), before);
                    }
                }
            }
            s.frames(1);
            for c in s.with(|g| g.cells().to_vec()) {
                if c.rho < lowest {
                    (lowest, at) = (c.rho, frame);
                }
            }
        }
        println!(
            "gamma {gamma}, cells {cells:?}: {taken} taken, {thin} too thin, lowest density {:e} \
             after frame {at}",
            lowest.to_f64()
        );
        assert!(taken > 1 && thin > 0);
        assert!(at + 1 < pulses + after, "the density still falls");
        assert_eq!(s.with(|g| g.stopped()), None);
    }
}

/// 24 frames after the pulses are enough: the density is lowest within the first ten frames and
/// the pressure never falls below that of the start, so later frames bring no harder state.
#[test]
fn hammering_one_place_is_refused_by_name_and_the_gas_goes_on() {
    hammer(32, 16, 24);
}

/// oracle: the same as the short one, on twice the cells and five seconds longer
#[test]
#[ignore = "runtime only: 64 cells for 360 frames in four gases, more than a minute"]
fn hammering_one_place_for_long_leaves_the_gas_running() {
    hammer(64, 60, 300);
}

/// Two halves that part at a speed of 3 each, in a tube open at both ends.
fn parting() -> GasTubeConfig {
    let mut c = tube(16, 3.0, [true; 2], |x| {
        [1.0, if x < 0.5 { -3.0 } else { 3.0 }, 1.0]
    });
    c.cell = Fix128::from_ratio(1, 512);
    c
}

#[test]
fn a_gas_that_stops_leaves_the_world_running() {
    let ball = |w: &mut PhysicsWorld| {
        w.add_body(RigidBody::new(
            Vec3Fix::new(Fix128::ZERO, fix(50.0), Fix128::ZERO),
            Fix128::ONE,
        ))
    };
    let mut s = Scene::new(&parting());
    ball(&mut s.world);
    let mut alone = PhysicsWorld::new(PhysicsConfig::default());
    ball(&mut alone);
    let mut snap = None;
    let mut stopped_at = None;
    for n in 0..600 {
        s.frames(1);
        alone.step(frame()).expect("the ball");
        assert_eq!(s.world.bodies[0].position, alone.bodies[0].position);
        if s.with(|g| g.steps()) > 150 && snap.is_none() {
            assert_eq!(s.with(|g| g.stopped()), None);
            snap = Some((n, s.world.snapshot_world()));
        }
        if stopped_at.is_none() && s.with(|g| g.stopped()).is_some() {
            stopped_at = Some(n);
        }
    }
    let stopped_at = stopped_at.expect("this gas runs empty");
    assert!(stopped_at < 300, "300 frames after the stop, {stopped_at}");
    s.with(|g| {
        assert_eq!(g.stopped(), Some(GasStop::TooCold));
        assert_eq!((g.owed(), g.next_step()), (Fix128::ZERO, Fix128::ZERO));
        assert!(g.time() > Fix128::ZERO && f(g.time()) <= (stopped_at + 1) as f64 / 60.0);
        println!("stopped after {} steps at {:.4} s", g.steps(), f(g.time()));
        // the cells it keeps are valid ones
        assert!(g.gas().iter().all(|w| f(w.p) >= 2f64.powi(-40)));
        assert_eq!(
            g.heat(3, Fix128::ONE),
            Err(GasPulseError::Stopped(GasStop::TooCold))
        );
    });
    // the same end from a snapshot taken on the way, and the end itself comes back
    let (at, snap) = snap.expect("a snapshot on the way");
    let mut other = Scene::new(&parting());
    ball(&mut other.world);
    other.world.restore_world(&snap).expect("on the way");
    other.frames(599 - at);
    assert_eq!(other.world.snapshot_world(), s.world.snapshot_world());
    let end = s.world.snapshot_world();
    let mut third = Scene::new(&parting());
    ball(&mut third.world);
    third.world.restore_world(&end).expect("a gas at its end");
    third.frames(1);
    s.frames(1);
    assert_eq!(third.world.snapshot_world(), s.world.snapshot_world());
}

#[test]
fn a_frame_past_the_limit_is_refused_whole() {
    let config = tube(16, G, [false; 2], |x| {
        [1.0, 0.0, if x < 0.5 { 2.0 } else { 1.0 }]
    });
    let mut world = PhysicsWorld::new(PhysicsConfig::default());
    let gas = GasTubeParticipant::new(&config)
        .expect("gas")
        .with_try_limit(4);
    world.add_participant_typed(gas).expect("register");
    let step = |w: &mut PhysicsWorld| {
        w.with_participant_mut::<GasTubeParticipant, _>(0, |g| g.next_step())
            .expect("gas")
    };
    // the waves of four steps are at most as fast as twice the first ones
    let dt = step(&mut world);
    world.step(dt * Fix128::from_int(2)).expect("within four");
    let state = |w: &mut PhysicsWorld| {
        w.clear_fault();
        w.with_participant_mut::<GasTubeParticipant, _>(0, |p| payload(p))
            .expect("gas")
    };
    let before = state(&mut world);
    for dt in [dt * Fix128::from_int(40), Fix128::from_int(1 << 40)] {
        assert!(world.step(dt).is_err());
        assert!(matches!(
            world.fault(),
            Some(WorldFault::Participant {
                fault: ParticipantFault::OutOfRange,
                ..
            })
        ));
        assert_eq!(state(&mut world), before);
    }
    world.step(dt).expect("and the next frame runs");
}

/// A tube with every kind of number in its state.
fn mixed() -> GasTubeConfig {
    let mut c = tube(24, 2.5, [true, false], |x| {
        [
            0.5 + 3.0 * x,
            if x < 0.6 { 2.5 } else { -1.0 },
            if x < 0.3 { 0.1 } else { 4.0 },
        ]
    });
    c.cell = Fix128::from_ratio(1, 10);
    c.speed = Fix128::from_ratio(3, 2);
    c
}

fn mixed_scene() -> Scene {
    let mut s = Scene::new(&mixed());
    for n in 0..30 {
        s.step(Fix128::from_ratio(1, 50));
        if n % 9 == 4 {
            s.with(|g| g.heat(11, fix(8.25))).expect("a pulse");
        }
    }
    s
}

#[test]
fn a_restored_gas_runs_on_bit_for_bit() {
    let mut a = mixed_scene();
    // right after a pulse the next step is shorter than the one the owed time was held to
    let e = fix(a.room(11, 2.5) * 0.9);
    a.with(|g| g.heat(11, e)).expect("a strong pulse");
    assert!(
        a.with(|g| g.owed() >= g.next_step()),
        "owes more than a step"
    );
    let snap = a.world.snapshot_world();
    let state = a.payload();
    let mut b = Scene::new(&mixed());
    b.world.restore_world(&snap).expect("restore");
    assert_eq!(b.payload(), state);
    for _ in 0..40 {
        a.step(Fix128::from_ratio(1, 50));
        b.step(Fix128::from_ratio(1, 50));
        assert_eq!(a.world.snapshot_world(), b.world.snapshot_world());
    }
    assert_ne!(a.payload(), state);
}

#[test]
fn a_gas_ends_on_the_pinned_digest() {
    let mut s = mixed_scene();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.payload() {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    println!("payload digest {h:#018x}");
    assert_eq!(h, 0x2830_5ee6_6a6f_e11c, "{h:#018x}");
}

#[test]
fn every_setting_is_in_the_digest() {
    let of = |c: &GasTubeConfig| {
        let state = payload(&GasTubeParticipant::new(c).expect("within the limits"));
        u64::from_le_bytes(state[4..12].try_into().expect("eight bytes"))
    };
    type Change = fn(&mut GasTubeConfig);
    let changes: [(&str, Change); 6] = [
        ("cell", |c| c.cell = Fix128::from_ratio(1, 11)),
        ("speed", |c| c.speed = Fix128::from_ratio(8, 5)),
        ("gamma", |c| c.gamma = Fix128::from_ratio(26, 10)),
        ("left end", |c| c.open_left = false),
        ("right end", |c| c.open_right = true),
        ("a cell fewer", |c| {
            c.gas.pop();
        }),
    ];
    let own = mixed();
    let mut seen = vec![of(&own)];
    let mut s = mixed_scene();
    let (state, snap) = (s.payload(), s.world.snapshot_world());
    for (name, change) in changes {
        let mut c = own.clone();
        change(&mut c);
        let d = of(&c);
        assert!(!seen.contains(&d), "{name}");
        seen.push(d);
        let mut other = Scene::new(&c);
        assert!(other.with(|g| g.check_state(&state)).is_err(), "{name}");
        let before = other.world.snapshot_world();
        assert!(
            matches!(
                other.world.restore_world(&snap),
                Err(WorldSnapshotError::ParticipantState { index: 0, .. })
            ),
            "{name}"
        );
        assert_eq!(other.world.snapshot_world(), before, "{name}");
    }
    // cell and speed count by their quotient; the gas itself is state
    let mut c = own.clone();
    (c.cell, c.speed) = (c.cell.double(), c.speed.double());
    c.gas[3].p = Fix128::ONE;
    assert_eq!(of(&c), seen[0]);
}

fn put(state: &mut [u8], at: usize, x: Fix128) {
    state[at..at + 8].copy_from_slice(&x.hi.to_le_bytes());
    state[at + 8..at + 16].copy_from_slice(&x.lo.to_le_bytes());
}

// Two streams of the same density run together at 2^-17. The step is half a cell at that speed, so
// the two cells in the middle gain half of their mass in it: 7/4 of 2^62 becomes 21/8 of it, over
// the 2^63 where the numbers end, in the fine try and in the coarse one alike. No start within the
// limits is that dense, so the state is written by hand. (At 2^-16 the energies pass their limit.)
#[test]
fn a_gas_too_dense_for_the_numbers_stops_as_out_of_range() {
    let mut c = tube(8, 1.4, [false; 2], |_| [1.0, 0.0, 1.0]);
    c.cell = Fix128::from_ratio(1, 1 << 20);
    for (density, want) in [
        (Fix128::from_int(7 << 60), Some(GasStop::OutOfRange)),
        (Fix128::from_int(7 << 40), None),
    ] {
        let mut s = Scene::new(&c);
        let mut state = s.payload();
        let speed = Fix128::from_ratio(1, 1 << 17);
        for k in 0..8 {
            let at = HEAD + CELL * k;
            let mom = density * speed;
            put(&mut state, at, density);
            put(&mut state, at + 16, if k < 4 { mom } else { -mom });
            // pressure 1 at gamma 7/5
            let energy = (mom * speed).half() + Fix128::from_ratio(5, 2);
            put(&mut state, at + 32, energy);
        }
        s.with(|g| {
            assert_eq!(g.check_state(&state), Ok(()));
            g.read_state(&state);
        });
        let dt = s.with(|g| g.next_step());
        s.step(dt);
        s.with(|g| {
            assert_eq!(g.stopped(), want, "{density:?}");
            assert_eq!(g.steps(), u64::from(want.is_none()));
        });
        let after = s.payload();
        assert_eq!(after[HEAD..] == state[HEAD..], want.is_some());
        s.with(|g| assert_eq!(g.check_state(&after), Ok(())));
    }
}

#[test]
fn a_damaged_state_is_refused() {
    let good = mixed_scene().payload();
    let g = GasTubeParticipant::new(&mixed()).expect("gas");
    g.check_state(&good).expect("its own state");
    let bit = Fix128::from_raw(0, 1);
    let keep = |bad: &[u8], name: &str| {
        assert!(g.check_state(bad).is_err(), "{name} must be refused");
        let mut kept = g.clone();
        kept.read_state(bad);
        assert_eq!(payload(&kept), payload(&g), "{name} was read");
    };
    let first = HEAD;
    let rho = f(Fix128 {
        hi: i64::from_le_bytes(good[first..first + 8].try_into().expect("eight")),
        lo: u64::from_le_bytes(good[first + 8..first + 16].try_into().expect("eight")),
    });
    assert!(rho > 0.0);
    // (name, place, a value taken, one refused)
    let limits = [
        ("time", 28, Fix128::ZERO, -bit),
        ("owed", 44, Fix128::ZERO, -bit),
        (
            "owed far too long",
            44,
            Fix128::ONE,
            Fix128::from_int(1 << 20),
        ),
        ("heat", 60, Fix128::ZERO, -bit),
        (
            "density",
            first,
            fix(rho),
            Fix128::from_raw(0, (1 << 44) - 1),
        ),
        ("density below 0", first, fix(rho), -Fix128::ONE),
        (
            "energy",
            first + 32,
            Fix128::from_int(1 << 20),
            Fix128::from_int(GAS_TUBE_MAX_ENERGY),
        ),
        (
            "no pressure",
            first + 32,
            Fix128::from_int(99),
            Fix128::ZERO,
        ),
        (
            "speed",
            good.len() - CELL + 16,
            Fix128::ZERO,
            Fix128::from_raw(i64::MIN, 0),
        ),
    ];
    for (name, at, taken, refused) in limits {
        let mut b = good.clone();
        put(&mut b, at, taken);
        assert_eq!(g.check_state(&b), Ok(()), "{name} at a good value");
        put(&mut b, at, refused);
        assert_eq!(g.check_state(&b), Err(StateError::InvalidValue), "{name}");
        keep(&b, name);
    }
    let with = |at: usize, bytes: &[u8]| {
        let mut b = good.clone();
        b[at..at + bytes.len()].copy_from_slice(bytes);
        b
    };
    keep(&with(0, &2u32.to_le_bytes()), "version");
    keep(&with(4, &[good[4] ^ 1]), "digest");
    keep(&with(12, &u64::MAX.to_le_bytes()), "steps");
    keep(&with(20, &u64::MAX.to_le_bytes()), "second tries");
    keep(&with(76, &5u32.to_le_bytes()), "an unknown stop");
    keep(&with(76, &1u32.to_le_bytes()), "a stop with time owed");
    let mut stopped = with(76, &1u32.to_le_bytes());
    put(&mut stopped, 44, Fix128::ZERO);
    assert_eq!(g.check_state(&stopped), Ok(()));
    keep(&good[..good.len() - 1], "a byte short");
    keep(&[], "nothing");
    keep(&[&good[..], &[0]].concat(), "a byte long");
}

#[test]
fn a_pulse_outside_its_rule_is_refused_by_name() {
    let mut s = Scene::new(&rest(16));
    let most = Fix128::from_int(GAS_TUBE_MAX_PULSE);
    let bit = Fix128::from_raw(0, 1);
    // from rest at pressure 1 the pulse may bring 1023 / 0.4 = 2557.5
    let before = s.payload();
    for (cell, energy, why) in [
        (16, Fix128::ONE, GasPulseError::Cell),
        (usize::MAX, Fix128::ONE, GasPulseError::Cell),
        (3, Fix128::ZERO, GasPulseError::Energy),
        (3, -Fix128::ONE, GasPulseError::Energy),
        (3, most + bit, GasPulseError::Energy),
        (3, most, GasPulseError::TooStrong),
        (3, fix(2557.6), GasPulseError::TooStrong),
    ] {
        assert_eq!(s.with(|g| g.heat(cell, energy)), Err(why));
        assert_eq!(s.payload(), before);
    }
    s.with(|g| g.heat(3, fix(2557.4))).expect("just within");
    let w = s.gas()[3];
    assert!((w[2] - (1.0 + 0.4 * 2557.4)).abs() < 1e-9 && w[0] == 1.0 && w[1] == 0.0);

    // a thin cell
    let mut thin = rest(16);
    thin.gas[5].rho = Fix128::from_ratio(1, 64);
    let mut s = Scene::new(&thin);
    s.with(|g| g.heat(5, Fix128::ONE)).expect("2^-6 itself");
    let mut state = payload(&GasTubeParticipant::new(&thin).expect("gas"));
    put(
        &mut state,
        HEAD + 5 * CELL,
        Fix128::from_raw(0, (1 << 58) - 1),
    );
    s.with(|g| g.read_state(&state));
    assert_eq!(s.payload(), state);
    assert_eq!(
        s.with(|g| g.heat(5, Fix128::ONE)),
        Err(GasPulseError::TooThin)
    );

    // the sum of the energies: 16 cells just below 2^32 together
    let mut state = payload(&GasTubeParticipant::new(&rest(16)).expect("gas"));
    let each = Fix128::from_int(GAS_TUBE_MAX_ENERGY / 16);
    for cell in 0..16 {
        put(&mut state, HEAD + cell * CELL + 32, each);
    }
    let mut s = Scene::new(&rest(16));
    s.with(|g| g.read_state(&state));
    assert_eq!(s.payload(), state, "the limit itself is taken");
    assert_eq!(
        s.with(|g| g.heat(5, bit)),
        Err(GasPulseError::TooMuchEnergy)
    );
}

#[test]
fn what_is_outside_the_limits_is_refused_by_name() {
    let new = |change: &dyn Fn(&mut GasTubeConfig)| {
        let mut c = rest(8);
        change(&mut c);
        GasTubeParticipant::new(&c).map(|g| assert_eq!(g.kind(), GAS_TUBE_PARTICIPANT_KIND))
    };
    let bit = Fix128::from_raw(0, 1);
    let int = Fix128::from_int;
    for (n, fits) in [
        (0, false),
        (GAS_TUBE_MIN_CELLS - 1, false),
        (GAS_TUBE_MIN_CELLS, true),
        (GAS_TUBE_MAX_CELLS, true),
        (GAS_TUBE_MAX_CELLS + 1, false),
    ] {
        let got = new(&|c| c.gas = rest(n.max(1)).gas[..n.min(rest(n.max(1)).gas.len())].to_vec());
        assert_eq!(
            got,
            if fits {
                Ok(())
            } else {
                Err(GasTubeError::Cells)
            },
            "{n}"
        );
    }
    for (gamma, fits) in [
        (Fix128::from_ratio(21, 20) - bit, false),
        (Fix128::from_ratio(21, 20), true),
        (int(3), true),
        (int(3) + bit, false),
        (Fix128::ONE, false),
        (-int(2), false),
    ] {
        let got = new(&|c| c.gamma = gamma);
        assert_eq!(
            got,
            if fits {
                Ok(())
            } else {
                Err(GasTubeError::Gamma)
            }
        );
    }
    for (cell, speed, fits) in [
        (int(1), int(1), true),
        (int(1) + bit, int(1), false),
        (int(1), int(1 << 20), true),
        (int(1), int((1 << 20) + 1), false),
        (Fix128::ZERO, int(1), false),
        (int(1), Fix128::ZERO, false),
        (-int(1), -int(1), false),
        (int(1 << 62), bit, false),
    ] {
        let got = new(&|c| (c.cell, c.speed) = (cell, speed));
        assert_eq!(
            got,
            if fits {
                Ok(())
            } else {
                Err(GasTubeError::CellTime)
            }
        );
    }
    let (low, high) = (
        Fix128::from_ratio(1, GAS_TUBE_MAX_START),
        int(GAS_TUBE_MAX_START),
    );
    let cell = 6;
    for (value, fits) in [
        (low, true),
        (low - bit, false),
        (high, true),
        (high + bit, false),
        (Fix128::ZERO, false),
        (Fix128::from_raw(i64::MIN, 0), false),
        (Fix128::from_raw(i64::MAX, u64::MAX), false),
    ] {
        let got = new(&|c| c.gas[cell].rho = value);
        assert_eq!(
            got,
            if fits {
                Ok(())
            } else {
                Err(GasTubeError::Density { cell })
            }
        );
        let got = new(&|c| c.gas[cell].p = value);
        assert_eq!(
            got,
            if fits {
                Ok(())
            } else {
                Err(GasTubeError::Pressure { cell })
            }
        );
    }
    let fastest = int(GAS_TUBE_MAX_START_SPEED);
    for (value, fits) in [
        (fastest, true),
        (-fastest, true),
        (fastest + bit, false),
        (-fastest - bit, false),
        (Fix128::from_raw(i64::MIN, 0), false),
    ] {
        let got = new(&|c| c.gas[cell].u = value);
        assert_eq!(
            got,
            if fits {
                Ok(())
            } else {
                Err(GasTubeError::Velocity { cell })
            }
        );
    }
}
