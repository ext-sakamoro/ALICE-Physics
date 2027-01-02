//! The speed pass of the XPBD backend: a heavy ball that lands on a light one
//! which lies on the ground.
//!
//! With rebound 0 nearly nothing may come back up. What the place pass pushed apart
//! too far becomes speed; the speed pass has to take it back, and a contact never
//! pulls while it does.
//!
//! oracle: the recurrence of the overlap `o` (over `h`) and the speed `u` of the heavy
//! ball, both in units of the arrival speed, derived from the two momentum equations
//! with the ground holding the light ball. With `r` the mass ratio, `q = r / (1 + r)`
//! and `n` speed passes:
//! `w = u + (1 - q)(o - u)`, `o' = q (o - u)`, `u' = q^n w`, limited by the push the
//! contact has to give back, `(1 - q)(o - u)`. The ceiling of a row is the largest
//! `u'` over the part of a substep's way the ball still had to go before it touched.
//! With a rebound `e` the substep of the hit has one pass and only adds,
//! `u' = w + (1 - q) max(e |u| - w, 0)`. Nothing of the engine is called for it.
//!
//! Every row steps one substep at a time (`substeps = 1`, `dt = h`), so that no
//! substep is hidden; the substep's width goes over 1, 4, 8 and 16 to the frame.

#![cfg(feature = "std")]
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: f64 recurrence of overlap and speed for the speed pass of two balls"
)]

use alice_physics_core::joint::{BallJoint, Joint};
use alice_physics_core::material::{PhysicsMaterial, DEFAULT_MATERIAL};
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::plane_collider::PlaneCollider;
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use alice_physics_core::shape::Shape;
use alice_physics_core::solver::{PhysicsWorld, RigidBody, SolverBackend, SolverConfig};
use alice_physics_core::static_collider::StaticCollider;
use sha2::{Digest, Sha256};

const G: f64 = 9.81;
/// Speed passes of a group without a rebound.
const PASSES: i32 = 8;
const LIGHT: f64 = 0.05;

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}

/// Largest speed back, largest gain of `u²` in one substep, and largest `o - u`.
#[derive(Clone, Copy, Default)]
struct Ceiling {
    back: f64,
    gain: f64,
    lift: f64,
}

fn ceiling(ratio: f64, rebound: f64) -> Ceiling {
    const STARTS: i32 = 400;
    let q = ratio / (1.0 + ratio);
    let qn = q.powi(PASSES);
    let mut most = Ceiling::default();
    for start in 0..STARTS {
        let mut o = -f64::from(start) / f64::from(STARTS);
        let mut u = -1.0_f64;
        for _ in 0..3000 {
            if o - u <= 0.0 && o < 0.0 {
                o -= u;
                continue;
            }
            let d = (o - u).max(0.0);
            let w = u + (1.0 - q) * d;
            let after = if d > 0.0 { q * d } else { o - u };
            let give = (1.0 - q) * d;
            let x = if u < 0.0 && rebound > 0.0 {
                w + (1.0 - q) * (-rebound * u - w).max(0.0)
            } else if w < 0.0 || (1.0 - qn) * w <= give {
                w * qn
            } else {
                w - give
            };
            most.back = most.back.max(x);
            most.gain = most.gain.max(x * x - u * u);
            most.lift = most.lift.max(d);
            u = x;
            o = after;
            if o < -1e-9 && u > 0.0 {
                break;
            }
        }
    }
    most
}

/// A world without damping and friction whose every contact has the rebound `e`.
fn world(g: f64, substeps: usize, iterations: usize, e: f64) -> (PhysicsWorld, u16) {
    rough_world(g, substeps, iterations, 0.0, e)
}

/// [`world`] with the friction `mu` in every contact.
fn rough_world(g: f64, substeps: usize, iterations: usize, mu: f64, e: f64) -> (PhysicsWorld, u16) {
    let mut w = PhysicsWorld::new(SolverConfig {
        gravity: Vec3Fix::new(Fix128::ZERO, fx(-g), Fix128::ZERO),
        solver_backend: SolverBackend::Xpbd,
        substeps,
        iterations,
        damping_rate: Fix128::ZERO,
        ..SolverConfig::default()
    });
    let m = w
        .material_table
        .register(PhysicsMaterial::new(0, fx(mu), fx(e)));
    for other in [m, DEFAULT_MATERIAL] {
        w.material_table.set_pair_override(m, other, fx(mu), fx(e));
    }
    (w, m)
}

/// A ball on the vertical through the origin: mass, radius, height, speed up.
#[derive(Clone, Copy)]
struct Ball {
    mass: f64,
    radius: f64,
    y: f64,
    v: f64,
}

fn add(w: &mut PhysicsWorld, material: u16, b: Ball) -> usize {
    let at = |y: f64| Vec3Fix::new(Fix128::ZERO, fx(y), Fix128::ZERO);
    let mut body = RigidBody::new_dynamic(at(b.y), fx(b.mass));
    body.velocity = at(b.v);
    let id = w.add_body_with_radius(body, fx(b.radius));
    w.set_body_material(id, material);
    id
}

/// The ground: a fixed ball of radius 0.5 with its top at height 0.
fn add_ground(w: &mut PhysicsWorld, material: u16) {
    let at = Vec3Fix::new(Fix128::ZERO, fx(-0.5), Fix128::ZERO);
    let id = w.add_body_with_radius(RigidBody::new_static(at), fx(0.5));
    w.set_body_material(id, material);
}

/// What one fall of the heavy ball gave. Speeds over the arrival speed, energies over
/// the energy of the hit, the push over the heavy ball's momentum.
struct Fall {
    label: String,
    arrival: f64,
    h: f64,
    back: f64,
    gain: f64,
    least_push: f64,
}

/// The heavy ball (mass `ratio`, same density as the light one of 1 kg) comes down on it.
fn fall(ratio: f64, e: f64, v: f64, gap: f64, per_frame: u32) -> Fall {
    let h = 1.0 / 60.0 / f64::from(per_frame);
    let (mut w, m) = world(G, 1, 1, e);
    add_ground(&mut w, m);
    let radius = LIGHT * ratio.cbrt();
    let light = Ball {
        mass: 1.0,
        radius: LIGHT,
        y: LIGHT,
        v: 0.0,
    };
    let heavy = Ball {
        mass: ratio,
        radius,
        y: 2.0 * LIGHT + radius + gap,
        v: -v,
    };
    let ids = [add(&mut w, m, light), add(&mut w, m, heavy)];
    let energy = |w: &PhysicsWorld| -> f64 {
        ids.iter()
            .zip([1.0, ratio])
            .map(|(&i, mass)| {
                let u = w.bodies[i].velocity.y.to_f64();
                mass * (0.5 * u * u + G * w.bodies[i].position.y.to_f64())
            })
            .sum()
    };
    let arrival = (v * v + 2.0 * G * gap).sqrt() + G * h;
    let hit = 0.5 * ratio * arrival * arrival;
    let (mut before, mut speed) = (energy(&w), -v);
    let (mut back, mut gain, mut least_push) = (f64::MIN, f64::MIN, f64::MAX);
    for _ in 0..20 * per_frame {
        w.step(fx(h)).expect("nothing in this scene is refused");
        let now = energy(&w);
        let u = w.bodies[ids[1]].velocity.y.to_f64();
        gain = gain.max(now - before);
        back = back.max(u);
        least_push = least_push.min(u - speed + G * h);
        before = now;
        speed = u;
    }
    Fall {
        label: format!("{ratio}:1 e {e} v {v} gap {gap} per frame {per_frame}"),
        arrival,
        h,
        back: back / arrival,
        gain: gain / hit,
        least_push: least_push / arrival,
    }
}

/// The 48 falls of one mass ratio and rebound.
fn falls(ratio: f64, e: f64) -> Vec<Fall> {
    let mut rows = Vec::new();
    for per_frame in [1, 4, 8, 16] {
        for v in [1.0, 3.0, 5.0] {
            for gap in [1e-4, 1e-3, 3e-3, 7e-3] {
                rows.push(fall(ratio, e, v, gap, per_frame));
            }
        }
    }
    rows
}

/// The recurrence gives the shares worked out apart from this file, so a slip in it
/// can't loosen the bars below.
#[test]
fn the_ceilings_are_the_ones_of_the_law() {
    let want = [(2.0, 0.0, 0.008), (4.0, 0.0, 0.026), (8.0, 0.0, 0.058)];
    let with_rebound = [
        (1.0, 0.3, 0.200),
        (2.0, 0.3, 0.211),
        (4.0, 0.3, 0.197),
        (8.0, 0.3, 0.192),
    ];
    for (ratio, e, share) in want.into_iter().chain(with_rebound) {
        let got = ceiling(ratio, e).back;
        assert!(
            (got - share).abs() < 6e-4,
            "{ratio}:1 e {e}: {got:.4}, worked out {share}"
        );
    }
}

/// Rebound 0: the speed back, the energy a substep gains, and the sign of the push.
#[test]
fn a_heavy_ball_on_a_light_one_stays_down_without_a_rebound() {
    let (mut compared, mut bad) = (0, Vec::new());
    for ratio in [2.0, 4.0, 8.0] {
        let law = ceiling(ratio, 0.0);
        let q = ratio / (1.0 + ratio);
        for f in falls(ratio, 0.0) {
            compared += 1;
            let fallen = G * f.h / f.arrival;
            let back = law.back + fallen;
            let gain = law.gain + 2.0 * fallen * (1.0 - q) * law.lift;
            if f.back > back {
                bad.push(format!("SPEED {}: {:.4} over {back:.4}", f.label, f.back));
            }
            if f.gain > gain {
                bad.push(format!("ENERGY {}: {:.5} over {gain:.5}", f.label, f.gain));
            }
            if f.least_push < -1e-9 {
                bad.push(format!("PULL {}: {:.3e}", f.label, f.least_push));
            }
        }
    }
    assert_eq!(compared, 144);
    assert!(
        bad.is_empty(),
        "{} red of {compared} falls:\n{}",
        bad.len(),
        bad.join("\n")
    );
}

/// Rebound 0.3, the default of a body.
#[test]
fn a_heavy_ball_on_a_light_one_comes_back_slowly_with_the_default_rebound() {
    let (mut compared, mut bad) = (0, Vec::new());
    for ratio in [1.0, 2.0, 4.0, 8.0] {
        let law = ceiling(ratio, 0.3);
        for f in falls(ratio, 0.3) {
            compared += 1;
            let back = law.back + G * f.h / f.arrival;
            if f.back > back {
                bad.push(format!("SPEED {}: {:.4} over {back:.4}", f.label, f.back));
            }
        }
    }
    assert_eq!(compared, 192);
    assert!(
        bad.is_empty(),
        "{} red of {compared} falls:\n{}",
        bad.len(),
        bad.join("\n")
    );
}

/// A named scene and what was read from it.
type Row = (String, Vec<f64>);

/// Two balls on the ground, the upper one at 3 m/s: the largest energy over the start,
/// the largest gain of a step, the end. Over the energy of the hit.
fn hit(upper: f64, g: f64, gap: f64, e: f64, substeps: usize, iterations: usize) -> Row {
    let (mut w, m) = world(g, substeps, iterations, e);
    add_ground(&mut w, m);
    let lower = Ball {
        mass: 2.0,
        radius: 0.5,
        y: 0.5 + gap,
        v: 0.0,
    };
    let top = Ball {
        mass: upper,
        radius: 0.5,
        y: 1.5 + gap,
        v: -3.0,
    };
    let ids = [add(&mut w, m, lower), add(&mut w, m, top)];
    let energy = |w: &PhysicsWorld| -> f64 {
        ids.iter()
            .zip([2.0, upper])
            .map(|(&i, mass)| {
                let u = w.bodies[i].velocity.y.to_f64();
                mass * (0.5 * u * u + g * w.bodies[i].position.y.to_f64())
            })
            .sum()
    };
    let start = energy(&w);
    let (mut most, mut jump, mut before) = (f64::MIN, f64::MIN, start);
    for _ in 0..60 {
        w.step(Fix128::from_ratio(1, 240))
            .expect("nothing in this scene is refused");
        let now = energy(&w);
        most = most.max(now - start);
        jump = jump.max(now - before);
        before = now;
    }
    let of = 4.5 * upper;
    (
        format!(
            "hit upper {upper} g {g} gap {gap} e {e} substeps {substeps} iterations {iterations}"
        ),
        vec![most / of, jump / of, (before - start) / of],
    )
}

fn hits() -> Vec<Row> {
    let mut rows = Vec::new();
    for upper in [3.0, 1.0] {
        for (g, gap) in [(0.0, 0.0), (G, 0.0), (G, 0.01)] {
            for e in [1.0, 0.8, 0.5, 0.2] {
                for substeps in [1, 4, 8] {
                    for iterations in [1, 64] {
                        rows.push(hit(upper, g, gap, e, substeps, iterations));
                    }
                }
            }
        }
    }
    let near: [(f64, &[f64]); 2] = [
        (3.0, &[0.66, 0.67, 0.69, 0.70, 0.73, 0.75, 1.0]),
        (1.0, &[0.83, 0.86, 0.90, 0.92, 1.0]),
    ];
    for (upper, rebounds) in near {
        for &e in rebounds {
            for iterations in [1, 2, 3, 4, 5, 6, 8, 12, 16, 32, 64] {
                // The first list has these already.
                if e >= 1.0 && (iterations == 1 || iterations == 64) {
                    continue;
                }
                rows.push(hit(upper, 0.0, 0.0, e, 1, iterations));
            }
        }
    }
    rows
}

/// A resting column of balls of 1 kg, hit by a ball with a rebound that starts 0.5 m above it. Read: how
/// far the resting balls rise and how fast, the same of the hitting ball over its start,
/// the deepest a ball of the column sinks, the fastest speed of the last second.
fn column(n: u32, mass: f64, v: f64, e: f64, substeps: usize, ground_first: bool) -> Row {
    let (mut w, m) = world(G, substeps, 1, e);
    if ground_first {
        add_ground(&mut w, m);
    }
    let mut rest: Vec<f64> = (0..n).map(|k| 0.5 + f64::from(k)).collect();
    rest.push(1.0 + f64::from(n));
    let mut ids = Vec::new();
    for (k, &y) in rest.iter().enumerate() {
        let hitting = k == rest.len() - 1;
        let (mass, v) = if hitting { (mass, -v) } else { (1.0, 0.0) };
        ids.push(add(
            &mut w,
            m,
            Ball {
                mass,
                radius: 0.5,
                y,
                v,
            },
        ));
    }
    if !ground_first {
        add_ground(&mut w, m);
    }
    let top = ids.len() - 1;
    let mut read = vec![f64::MIN; 5];
    let mut late = 0.0_f64;
    for s in 0..240 {
        w.step(Fix128::from_ratio(1, 60))
            .expect("nothing in this scene is refused");
        for (k, &i) in ids.iter().enumerate() {
            let up = w.bodies[i].position.y.to_f64() - rest[k];
            let u = w.bodies[i].velocity.y.to_f64();
            let at = if k == top { 2 } else { 0 };
            read[at] = read[at].max(up);
            read[at + 1] = read[at + 1].max(u);
            if k != top {
                read[4] = read[4].max(-up);
            }
            if s >= 180 {
                late = late.max(u.abs());
            }
        }
    }
    read.push(late);
    let order = if ground_first {
        "ground first"
    } else {
        "ground last"
    };
    (
        format!("column {n} mass {mass} v {v} e {e} substeps {substeps} {order}"),
        read,
    )
}

fn columns() -> Vec<Row> {
    let mut rows = Vec::new();
    for n in [1, 2, 3] {
        for mass in [1.0, 3.0, 8.0] {
            for v in [1.0, 3.0] {
                for e in [0.3, 0.5, 0.8] {
                    for substeps in [1, 4, 8] {
                        for ground_first in [true, false] {
                            rows.push(column(n, mass, v, e, substeps, ground_first));
                        }
                    }
                }
            }
        }
    }
    rows
}

/// 10 s from rest: the deepest a ball sinks, the farthest one moves from its place, the
/// fastest speed of the last second, over all balls.
fn at_rest(name: String, mut w: PhysicsWorld, ids: &[usize]) -> Row {
    let places: Vec<Vec3Fix> = ids.iter().map(|&i| w.bodies[i].position).collect();
    let (mut deep, mut far, mut late) = (f64::MIN, 0.0_f64, 0.0_f64);
    for s in 0..600 {
        w.step(Fix128::from_ratio(1, 60))
            .expect("nothing in this scene is refused");
        for (&i, &place) in ids.iter().zip(&places) {
            let moved = w.bodies[i].position - place;
            deep = deep.max(-moved.y.to_f64());
            far = far.max(moved.length().to_f64());
            if s >= 540 {
                late = late.max(w.bodies[i].velocity.length().to_f64());
            }
        }
    }
    (name, vec![deep, far, late])
}

/// A flat ground at height 0.
fn add_flat_ground(w: &mut PhysicsWorld) {
    w.add_static_collider(StaticCollider::Plane(PlaneCollider::new(
        Vec3Fix::UNIT_Y,
        Fix128::ZERO,
    )));
}

/// Balls of radius 0.5 at rest in the plane `z = 0`, each `(mass, x, y)`.
fn add_resting(w: &mut PhysicsWorld, material: u16, balls: &[(f64, f64, f64)]) -> Vec<usize> {
    balls
        .iter()
        .map(|&(mass, x, y)| {
            let at = Vec3Fix::new(fx(x), fx(y), Fix128::ZERO);
            let id = w.add_body_with_radius(RigidBody::new_dynamic(at, fx(mass)), fx(0.5));
            w.set_body_material(id, material);
            id
        })
        .collect()
}

/// A ball of 1 kg that hangs on a joint and leans on a second one, which lies between the
/// ground and a wall. The rod runs along `(-0.6, 0.8)` and the contact along `(0.8, 0.6)`,
/// so the contact carries 0.6 of the weight and the rod 0.8.
fn leaning(mu: f64, e: f64, substeps: usize) -> Row {
    let (mut w, m) = rough_world(G, substeps, 1, mu, e);
    add_flat_ground(&mut w);
    w.add_static_collider(StaticCollider::Plane(PlaneCollider::new(
        Vec3Fix::UNIT_X,
        fx(-0.5),
    )));
    let ids = add_resting(&mut w, m, &[(1.0, 0.0, 0.5), (1.0, 0.8, 1.1)]);
    let peg = Vec3Fix::new(fx(0.2), fx(1.9), Fix128::ZERO);
    let peg = w.add_body_with_radius(RigidBody::new_static(peg), fx(0.05));
    w.add_joint(Joint::Ball(BallJoint::new(
        peg,
        ids[1],
        Vec3Fix::ZERO,
        Vec3Fix::new(fx(-0.6), fx(0.8), Fix128::ZERO),
    )));
    at_rest(
        format!("rest leaning mu {mu} e {e} substeps {substeps}"),
        w,
        &ids,
    )
}

fn rests() -> Vec<Row> {
    let columns: [(&str, &[f64]); 4] = [
        ("one", &[1.0]),
        ("heavy on light", &[1.0, 8.0]),
        ("light on heavy", &[8.0, 1.0]),
        ("column of five", &[1.0; 5]),
    ];
    let top = 0.5 + 0.75_f64.sqrt();
    let pyramid = |mass: f64| vec![(1.0, -0.5, 0.5), (1.0, 0.5, 0.5), (mass, 0.0, top)];
    let flat = [
        ("pyramid, 1 kg on top", pyramid(1.0)),
        ("pyramid, 8 kg on top", pyramid(8.0)),
        (
            "row of five",
            (0..5).map(|k| (1.0, f64::from(k), 0.5)).collect(),
        ),
    ];
    let mut rows = Vec::new();
    for e in [0.0, 0.3] {
        for substeps in [1, 4, 8] {
            for (name, masses) in columns {
                let (mut w, m) = world(G, substeps, 1, e);
                add_ground(&mut w, m);
                let mut y = 0.5;
                let mut ids = Vec::new();
                for &mass in masses {
                    let ball = Ball {
                        mass,
                        radius: 0.5,
                        y,
                        v: 0.0,
                    };
                    ids.push(add(&mut w, m, ball));
                    y += 1.0;
                }
                rows.push(at_rest(
                    format!("rest {name} e {e} substeps {substeps}"),
                    w,
                    &ids,
                ));
            }
            for mu in [0.5, 0.8] {
                for (name, balls) in &flat {
                    let (mut w, m) = rough_world(G, substeps, 1, mu, e);
                    add_flat_ground(&mut w);
                    let ids = add_resting(&mut w, m, balls);
                    rows.push(at_rest(
                        format!("rest {name} mu {mu} e {e} substeps {substeps}"),
                        w,
                        &ids,
                    ));
                }
                rows.push(leaning(mu, e, substeps));
            }
        }
    }
    rows
}

/// A ball that comes down aslant on flat ground without gravity: how much of its speed along
/// the ground it loses. Beside it what is right: the smaller of what friction can give,
/// `mu (1 + e) vn` (Coulomb, over the whole push of the hit), and what makes the ball roll,
/// `2/7 vt` (a solid ball, turning about its contact).
struct Aslant {
    label: String,
    down: f64,
    lost: f64,
    slips: f64,
    rolls: f64,
}

fn aslant() -> Vec<Aslant> {
    let mut rows = Vec::new();
    for mu in [0.2, 0.5] {
        for e in [0.0, 0.3, 0.8] {
            for down in [1.0, 3.0] {
                for along in [0.5, 2.0, 5.0] {
                    for gap in [1e-3, 7e-3] {
                        for per_frame in [1, 4, 8] {
                            let (mut w, m) = rough_world(0.0, 1, 1, mu, e);
                            add_flat_ground(&mut w);
                            let ids = add_resting(&mut w, m, &[(1.0, 0.0, 0.5 + gap)]);
                            w.bodies[ids[0]].velocity =
                                Vec3Fix::new(fx(along), fx(-down), Fix128::ZERO);
                            for _ in 0..10 * per_frame {
                                w.step(Fix128::from_ratio(1, 60 * per_frame))
                                    .expect("nothing in this scene is refused");
                            }
                            rows.push(Aslant {
                                label: format!("aslant mu {mu} e {e} down {down} along {along} gap {gap} per frame {per_frame}"),
                                down,
                                lost: along - w.bodies[ids[0]].velocity.x.to_f64(),
                                slips: mu * (1.0 + e) * down,
                                rolls: 2.0 / 7.0 * along,
                            });
                        }
                    }
                }
            }
        }
    }
    rows
}

/// Within 1 % of the speed of the hit.
#[test]
fn a_ball_that_lands_aslant_loses_what_friction_can_take() {
    let (mut compared, mut bad) = (0, Vec::new());
    for a in aslant() {
        compared += 1;
        let want = a.slips.min(a.rolls);
        if (a.lost - want).abs() > 0.01 * a.down {
            bad.push(format!("{}: {:.5}, right {want:.5}", a.label, a.lost));
        }
    }
    assert_eq!(compared, 216);
    assert!(
        bad.is_empty(),
        "{} red of {compared} falls:\n{}",
        bad.len(),
        bad.join("\n")
    );
}

/// Worlds in which every group of touching bodies has a body that is no plain ball (a box, a
/// body that carries a distance field, a body without a radius of its own), run for 10 s: the
/// SHA-256 of all positions, turns and speeds.
fn with_others() -> Vec<(String, String)> {
    let level = Vec3Fix::UNIT_Y;
    let slope = Vec3Fix::new(fx(0.2), Fix128::ONE, Fix128::ZERO);
    let mut rows = Vec::new();
    for name in [
        "box",
        "box on a slope",
        "three boxes",
        "ball on a box",
        "heavy ball falling on a ball on a box",
        "heavy ball falling on a ball with a field",
        "body without a radius",
    ] {
        for e in [0.0, 0.3] {
            for substeps in [1, 4, 8] {
                let (mut w, m) = rough_world(G, substeps, 1, 0.5, e);
                let normal = if name.ends_with("slope") {
                    slope
                } else {
                    level
                };
                w.add_static_collider(StaticCollider::Plane(PlaneCollider::new(
                    normal,
                    Fix128::ZERO,
                )));
                let half = Vec3Fix::new(fx(0.5), fx(0.5), fx(0.5));
                let cube = Shape::Box { half_extents: half };
                let boxes = match name {
                    "three boxes" => 3,
                    _ if name.contains("box") => 1,
                    _ => 0,
                };
                for k in 0..boxes {
                    let at = Vec3Fix::new(Fix128::ZERO, fx(0.65 + f64::from(k)), Fix128::ZERO);
                    let id = w
                        .add_shaped_body(&cube, Fix128::ONE, at)
                        .expect("a solid cube");
                    w.set_body_material(id, m);
                }
                if name.contains("ball on a box") {
                    add_resting(&mut w, m, &[(1.0, 0.0, 1.65)]);
                }
                if name.ends_with("field") {
                    let ids = add_resting(&mut w, m, &[(1.0, 0.0, 0.5)]);
                    let field = ClosureSdf::new(
                        |x, y, z| (x * x + y * y + z * z).sqrt() - 0.5,
                        |x, y, z| {
                            let l = (x * x + y * y + z * z).sqrt().max(1e-6);
                            (x / l, y / l, z / l)
                        },
                    );
                    w.add_sdf_collider(
                        SdfCollider::new_dynamic(Box::new(field), ids[0])
                            .expect("a field without walls"),
                    );
                }
                if name.starts_with("body") {
                    let at = Vec3Fix::new(Fix128::ZERO, fx(1.0), Fix128::ZERO);
                    let id = w.add_body(RigidBody::new_dynamic(at, Fix128::ONE));
                    w.set_body_material(id, m);
                }
                if name.starts_with("heavy") {
                    add_resting(&mut w, m, &[(8.0, 0.0, 3.0)]);
                }
                for _ in 0..600 {
                    w.step(Fix128::from_ratio(1, 60))
                        .expect("nothing in this scene is refused");
                }
                let mut hash = Sha256::new();
                for b in &w.bodies {
                    let q = b.rotation;
                    for v in [b.position, b.velocity, b.angular_velocity] {
                        for x in [v.x, v.y, v.z] {
                            hash.update(x.hi.to_le_bytes());
                            hash.update(x.lo.to_le_bytes());
                        }
                    }
                    for x in [q.x, q.y, q.z, q.w] {
                        hash.update(x.hi.to_le_bytes());
                        hash.update(x.lo.to_le_bytes());
                    }
                }
                let digest = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
                rows.push((format!("{name} e {e} substeps {substeps}"), digest));
            }
        }
    }
    rows
}

/// Prints every row that is held against the engine before the change.
#[test]
fn print_the_rows_held_against_the_engine_before() {
    let mut rows: Vec<Row> = Vec::new();
    for e in [0.3, 0.5, 0.8, 1.0] {
        for ratio in [1.0, 2.0, 4.0, 8.0] {
            for f in falls(ratio, e) {
                rows.push((format!("fall {}", f.label), vec![f.back]));
            }
        }
    }
    rows.extend(hits());
    rows.extend(columns());
    rows.extend(rests());
    rows.extend(aslant().into_iter().map(|a| (a.label, vec![a.lost])));
    for (name, read) in &rows {
        let read: Vec<String> = read.iter().map(|x| format!("{x:.9e}")).collect();
        println!("BEFORE\t{name}\t{}", read.join("\t"));
    }
    assert_eq!(rows.len(), 4 * 192 + 272 + 324 + 72 + 216);
    let others = with_others();
    for (name, digest) in &others {
        println!("BEFORE\tbits {name}\t{digest}");
    }
    assert_eq!(others.len(), 42);
}
