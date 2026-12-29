//! Mutual gravity of a world's bodies in ordinary scenes: does the world stop, what does a
//! step cost, and how far do energy and orbital period move? Default solver (8 world substeps
//! per step), steps of 1/60 s, no uniform gravity, no damping, no collision radii. Prints one
//! line per scene:
//!
//!   NBODY|scene=<name>|bodies=<n>|attracting=<a>|g=<G>|softening=<e>|frames=<f>|
//!   stopped=<frame or no>|error=<text>|median_ms=<t>|max_ms=<t>|ns_per_pair=<t>|
//!   energy_drift=<d>|farthest=<r>|period=<t>|period_kepler=<t>|period_error=<d>
//!
//! (on one line). `attracting` counts the bodies the law acts on: static ones are left out.
//! `ns_per_pair` is the median time of a step over pairs times substeps, so it holds the
//! world's own cost per body too, which shows in the scenes with few bodies. `energy_drift` is
//! the largest |E - E0| / |E0| at the end of a step, `farthest` the largest coordinate at the
//! end. The period is the mean time between crossings of the starting axis, `none` when there
//! was no full revolution.
//!
//! A step the world refuses ends the scene. A scene that has run longer than the time budget
//! of this program ends with `cut=<frame>`: that is the program's own limit and no refusal.
//!
//! Run with `cargo run --release --example nbody_step_time [steps per scene] [cost]` (default
//! 1800; the crowds take at most 60, and `cost` runs the crowds alone).
//!
//! Author: Moroya Sakamoto

use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::nbody::{kinetic_energy, DirectSum, NBodyParticipant};
use alice_physics_core::solver::{BodyType, PhysicsWorld, RigidBody, SolverConfig};
use std::time::Instant;

/// Wall-clock limit of one scene (s)
const BUDGET_S: f64 = 60.0;
/// Steps of a crowd
const CROWD_FRAMES: usize = 60;
/// Past this coordinate the energy is not evaluated: its squares would leave the number range
const ENERGY_REACH: f64 = 1.0e9;

/// Two bodies whose period is known: indices of the centre and the orbiter, the semi-major
/// axis and G times the mass that sets the period
#[derive(Clone, Copy)]
struct Orbit {
    centre: usize,
    orbiter: usize,
    axis: f64,
    gm: f64,
}

struct Scene {
    name: String,
    bodies: Vec<RigidBody>,
    g: f64,
    softening: f64,
    frames: usize,
    orbit: Option<Orbit>,
}

fn fx(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

fn v3(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(fx(x), fx(y), fx(z))
}

/// Signed value of `x` (the magnitude is converted, so small negatives keep their digits)
fn value(x: Fix128) -> f64 {
    if x.is_negative() {
        -(-x).to_f64()
    } else {
        x.to_f64()
    }
}

fn body(position: Vec3Fix, velocity: Vec3Fix, mass: f64) -> RigidBody {
    let mut b = RigidBody::new_dynamic(position, fx(mass));
    b.velocity = velocity;
    b
}

/// Two bodies of mass 1/2, G = 1, semi-major axis 1, started at the far point of an orbit of
/// eccentricity `e` on the x axis
fn pair(name: &str, e: f64, softening: f64, frames: usize) -> Scene {
    let r = 1.0 + e;
    let v = (2.0 / r - 1.0).sqrt();
    Scene {
        name: name.to_owned(),
        bodies: vec![
            body(v3(-r / 2.0, 0.0, 0.0), v3(0.0, -v / 2.0, 0.0), 0.5),
            body(v3(r / 2.0, 0.0, 0.0), v3(0.0, v / 2.0, 0.0), 0.5),
        ],
        g: 1.0,
        softening,
        frames,
        orbit: Some(Orbit {
            centre: 0,
            orbiter: 1,
            axis: 1.0,
            gm: 1.0,
        }),
    }
}

/// A sun of mass 1000 and `planets` light bodies on circles around it, G = 1. With
/// `fixed_sun` the sun is a static body, which the law leaves out.
fn planets(name: &str, planets: usize, fixed_sun: bool, softening: f64, frames: usize) -> Scene {
    const SUN: f64 = 1000.0;
    // directions with exact squares: the first on the x axis, whose crossing is timed
    let directions = [
        (1.0, 0.0),
        (-0.6, 0.8),
        (0.0, -1.0),
        (0.8, 0.6),
        (-1.0, 0.0),
        (0.6, -0.8),
        (0.0, 1.0),
        (-0.8, -0.6),
    ];
    let sun = if fixed_sun {
        RigidBody::new_static(Vec3Fix::ZERO)
    } else {
        body(Vec3Fix::ZERO, Vec3Fix::ZERO, SUN)
    };
    let mut bodies = vec![sun];
    for (k, &(c, s)) in directions.iter().take(planets).enumerate() {
        let r = 10.0 + 5.0 * k as f64;
        let v = (SUN / r).sqrt();
        bodies.push(body(v3(r * c, r * s, 0.0), v3(-v * s, v * c, 0.0), 0.0625));
    }
    Scene {
        name: name.to_owned(),
        bodies,
        g: 1.0,
        softening,
        frames,
        orbit: Some(Orbit {
            centre: 0,
            orbiter: 1,
            axis: 10.0,
            gm: SUN + 0.0625,
        }),
    }
}

/// Two bodies of mass 1 at rest, `distance` apart
fn at_rest(name: &str, distance: f64, g: f64, softening: f64, frames: usize) -> Scene {
    Scene {
        name: name.to_owned(),
        bodies: vec![
            body(Vec3Fix::ZERO, Vec3Fix::ZERO, 1.0),
            body(v3(distance, 0.0, 0.0), Vec3Fix::ZERO, 1.0),
        ],
        g,
        softening,
        frames,
        orbit: None,
    }
}

/// `n` bodies of mass 1 at rest at pseudo-random places in a cube of side `10 * scale`. The
/// scale chooses the form of the pair: at 1 every pair is near, at 2^14 almost all are far
/// with a squared distance that fits, at 2^34 almost all need the scaled lengths.
fn crowd(n: usize, scale: f64, softening: f64, frames: usize) -> Scene {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut coordinate = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        // 16 bits, so the place is exact
        ((state >> 48) as f64 / 65_536.0 - 0.5) * 10.0 * scale
    };
    let bodies: Vec<RigidBody> = (0..n)
        .map(|_| {
            let (x, y, z) = (coordinate(), coordinate(), coordinate());
            body(v3(x, y, z), Vec3Fix::ZERO, 1.0)
        })
        .collect();
    Scene {
        name: format!("crowd-{n}-scale-{scale:e}-forms-{}", forms(&bodies)),
        bodies,
        g: 1.0,
        softening,
        frames,
        orbit: None,
    }
}

/// How many pairs lie nearer than 256, between that and 3.04e9, and beyond (G = 1)
fn forms(bodies: &[RigidBody]) -> String {
    let (mut near, mut far, mut scaled) = (0, 0, 0);
    for (i, a) in bodies.iter().enumerate() {
        for b in &bodies[i + 1..] {
            let d = [
                value(a.position.x - b.position.x),
                value(a.position.y - b.position.y),
                value(a.position.z - b.position.z),
            ];
            let r = d.iter().map(|c| c * c).sum::<f64>().sqrt();
            if r < 256.0 {
                near += 1;
            } else if r < 3.04e9 {
                far += 1;
            } else {
                scaled += 1;
            }
        }
    }
    format!("{near}/{far}/{scaled}")
}

/// Bodies the law acts on
fn attracting(world: &PhysicsWorld) -> usize {
    world
        .bodies
        .iter()
        .filter(|b| b.body_type == BodyType::Dynamic && b.inv_mass > Fix128::ZERO)
        .count()
}

/// The largest coordinate of any body
fn farthest(world: &PhysicsWorld) -> f64 {
    world
        .bodies
        .iter()
        .flat_map(|b| [b.position.x, b.position.y, b.position.z])
        .map(|c| value(c).abs())
        .fold(0.0, f64::max)
}

/// Total energy of the bodies the law acts on
fn energy(world: &PhysicsWorld, law: &DirectSum) -> f64 {
    let (mut positions, mut velocities, mut masses) = (Vec::new(), Vec::new(), Vec::new());
    for b in &world.bodies {
        if b.body_type == BodyType::Dynamic && b.inv_mass > Fix128::ZERO {
            positions.push(b.position);
            velocities.push(b.velocity);
            masses.push(Fix128::ONE / b.inv_mass);
        }
    }
    let kinetic = kinetic_energy(&velocities, &masses).expect("equal lengths");
    let potential = law
        .potential_energy(&positions, &masses)
        .expect("equal lengths");
    value(kinetic) + value(potential)
}

/// The middle and the largest of the times, NaN for none
fn median_max(ms: &mut [f64]) -> (f64, f64) {
    ms.sort_by(f64::total_cmp);
    match (ms.get(ms.len() / 2), ms.last()) {
        (Some(a), Some(b)) => (*a, *b),
        _ => (f64::NAN, f64::NAN),
    }
}

/// Orbiter's place across the starting axis, seen from the centre
fn across(world: &PhysicsWorld, orbit: Orbit) -> f64 {
    value(world.bodies[orbit.orbiter].position.y - world.bodies[orbit.centre].position.y)
}

#[expect(
    clippy::disallowed_methods,
    reason = "the measured quantity is wall-clock time; nothing of the simulation reads it"
)]
fn run(scene: Scene) {
    let law = DirectSum::new(fx(scene.g), fx(scene.softening)).expect("a law with G > 0");
    let mut world = PhysicsWorld::new(SolverConfig {
        gravity: Vec3Fix::ZERO,
        damping_rate: Fix128::ZERO,
        ..SolverConfig::default()
    });
    for b in scene.bodies {
        world.add_body(b);
    }
    world
        .add_participant(Box::new(NBodyParticipant::new(law)))
        .expect("registered");
    let n = attracting(&world);
    let substeps = world.config.substeps;
    let dt = Fix128::from_ratio(1, 60);

    let start_energy = if n >= 2 && farthest(&world) < ENERGY_REACH {
        energy(&world, &law)
    } else {
        0.0
    };
    let mut drift = if start_energy == 0.0 { f64::NAN } else { 0.0 };
    let mut before = scene.orbit.map_or(0.0, |o| across(&world, o));
    let mut crossings = 0usize;
    let mut last_crossing = 0.0_f64;
    let mut ms: Vec<f64> = Vec::new();
    let mut stopped = String::from("no");
    let mut error = String::from("none");
    let mut end = String::new();
    let start = Instant::now();
    for frame in 0..scene.frames {
        let t = Instant::now();
        let result = world.step(dt);
        let took = t.elapsed().as_secs_f64() * 1e3;
        if let Err(e) = result {
            stopped = frame.to_string();
            error = e.to_string();
            break;
        }
        ms.push(took);
        if start_energy != 0.0 && farthest(&world) < ENERGY_REACH {
            let off = ((energy(&world, &law) - start_energy) / start_energy).abs();
            drift = drift.max(off);
        }
        if let Some(orbit) = scene.orbit {
            let now = across(&world, orbit);
            if before < 0.0 && now >= 0.0 {
                crossings += 1;
                // straight line between the two steps
                last_crossing = (frame as f64 + before / (before - now)) / 60.0;
            }
            before = now;
        }
        if start.elapsed().as_secs_f64() > BUDGET_S {
            end = format!("|cut={frame}");
            break;
        }
    }

    let period = match scene.orbit {
        Some(o) => {
            let kepler = 2.0 * core::f64::consts::PI * (o.axis * o.axis * o.axis / o.gm).sqrt();
            if crossings > 0 {
                let mean = last_crossing / crossings as f64;
                format!(
                    "period={mean:.6}|period_kepler={kepler:.6}|period_error={:.3e}",
                    mean / kepler - 1.0
                )
            } else {
                format!("period=none|period_kepler={kepler:.6}|period_error=none")
            }
        }
        None => String::from("period=none|period_kepler=none|period_error=none"),
    };
    let frames = ms.len();
    let (median, max) = median_max(&mut ms);
    let pairs = n * n.saturating_sub(1) / 2;
    let per_pair = if pairs == 0 {
        f64::NAN
    } else {
        median * 1e6 / (pairs * substeps) as f64
    };
    println!(
        "NBODY|scene={}|bodies={}|attracting={n}|g={}|softening={}|frames={frames}|stopped={stopped}|error={error}|median_ms={median:.4}|max_ms={max:.4}|ns_per_pair={per_pair:.1}|energy_drift={drift:.3e}|farthest={:.3e}|{period}{end}",
        scene.name,
        world.bodies.len(),
        scene.g,
        scene.softening,
        farthest(&world),
    );
}

fn main() {
    let frames: usize = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(1800);

    // the cost alone, for repeated runs
    if std::env::args().nth(2).is_some_and(|a| a == "cost") {
        cost(frames);
        return;
    }

    // orbits
    run(pair("circle", 0.0, 0.0, frames));
    run(pair("circle-soft", 0.0, 1.0 / 1024.0, frames));
    run(pair("eccentric-0.5", 0.5, 0.0, frames));
    run(pair("eccentric-0.9", 0.9, 0.0, frames));
    run(pair("eccentric-0.9-soft", 0.9, 0.05, frames));
    run(planets("sun-8-planets", 8, false, 0.0, frames));
    run(planets(
        "sun-8-planets-soft",
        8,
        false,
        1.0 / 1024.0,
        frames,
    ));
    run(planets("static-sun-1-planet", 1, true, 0.0, frames));
    run(planets("static-sun-8-planets", 8, true, 0.0, frames));

    // bodies that fall onto each other, and bodies that start (almost) at one place
    for softening in [0.0, 1.0 / 1024.0, 0.05] {
        run(at_rest("fall-1.3", 1.3, 1.0, softening, frames));
        run(at_rest("near-1e-3", 1e-3, 1.0, softening, frames));
        run(at_rest("near-1e-6", 1e-6, 1.0, softening, frames));
        run(at_rest("near-1e-7", 1e-7, 1.0, softening, frames));
        run(at_rest("near-1e-10", 1e-10, 1.0, softening, frames));
        run(at_rest("coincident", 0.0, 1.0, softening, frames));
        run(at_rest("near-1e-5-g-1000", 1e-5, 1000.0, softening, frames));
    }

    // bodies far apart: the square of the distance fits below about 3.04e9
    for distance in [3.0e9, 3.1e9] {
        run(at_rest("far", distance, 1.0, 0.05, 60));
    }

    cost(frames);
}

/// The cost against the number of bodies, for each form of the pair
fn cost(frames: usize) {
    for n in [16, 64, 128] {
        for scale in [1.0, 16_384.0, 17_179_869_184.0] {
            run(crowd(n, scale, 1.0 / 1024.0, frames.min(CROWD_FRAMES)));
        }
    }
}
