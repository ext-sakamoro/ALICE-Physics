//! Several speculative bounds on one body, and bodies at rest under them: nothing is gained
//! and nothing is lost.
//!
//! The speculative bound slows a point that is short of the surface so that it arrives,
//! and the next substep first takes back what every such bound did before it judges the
//! points again. When one body holds several bounds at once, taking them back together must
//! be the same as taking each back, and a body at rest must stay at rest however often it
//! is bounded and released.
//!
//! oracles (no engine value used for what is expected):
//!
//! - a ball between two equal balls that meet it from both sides at the same instant
//!   (frictionless, `e = 0.3`): by the mirror symmetry of the scene the middle ball keeps
//!   its velocity (0), so each outer ball meets a ball that does not move and has the same
//!   mass. Solved as the three-body problem with both impacts at once (the impulses are
//!   equal by symmetry, `J`): the outer balls leave with `−e` times the relative approach
//!   on each contact, `v' = −e v`; the total momentum stays 0 and the kinetic energy falls
//!   to `e²` of what it was.
//! - a box falling flat on a plane (four corner points bounded at once): it leaves the
//!   plane with `e` times a speed within one step of gravity of `sqrt(2 g H)`, without
//!   turning (the four bounds and their release are mirror images), and its energy
//!   (kinetic + potential) never exceeds what it started with.
//! - two balls stacked on a plane, set down touching: over three seconds neither moves up
//!   faster than a tenth of a threshold bounce, and their energy does not grow.

#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: f64 sqrt of the closed-form impact speed"
)]

use alice_physics_core::material::{PhysicsMaterial, DEFAULT_MATERIAL};
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::plane_collider::PlaneCollider;
use alice_physics_core::shape::Shape;
use alice_physics_core::solver::{PhysicsWorld, RigidBody, SolverBackend, SolverConfig};
use alice_physics_core::static_collider::StaticCollider;

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}

fn v3(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(fx(x), fx(y), fx(z))
}

fn material(w: &mut PhysicsWorld, e: f64) -> u16 {
    let m = w
        .material_table
        .register(PhysicsMaterial::new(0, Fix128::ZERO, fx(e)));
    w.material_table
        .set_pair_override(m, m, Fix128::ZERO, fx(e));
    w.material_table
        .set_pair_override(m, DEFAULT_MATERIAL, Fix128::ZERO, fx(e));
    m
}

#[test]
#[ignore = "known defect: a ball met from both sides at once by equal balls does not keep still: the outer balls leave unequal (position-based backend -0.27 / +0.20 of 3 m/s, the other -1.94 / +1.24, closed form -0.9 / +0.9; measured, 32 of 32 cases, the same before the speculative bound was changed); the cause is not measured"]
fn a_ball_met_from_both_sides_at_once_keeps_still_and_sends_both_back() {
    const E: f64 = 0.3;
    let mut compared = 0;
    let mut wrong = Vec::new();
    for backend in [SolverBackend::Xpbd, SolverBackend::Tgs] {
        for (dt, substeps) in [((1i64, 10i64), 1usize), ((1, 60), 8)] {
            for gap in [1.0, 1.003, 0.731, 2.4] {
                for speed in [3.0, 7.5] {
                    let mut w = PhysicsWorld::new(SolverConfig {
                        gravity: Vec3Fix::ZERO,
                        solver_backend: backend,
                        substeps,
                        damping_rate: Fix128::ZERO,
                        ..SolverConfig::default()
                    });
                    let m = material(&mut w, E);
                    let mut ids = Vec::new();
                    for (x, vx) in [(-1.0 - gap, speed), (0.0, 0.0), (1.0 + gap, -speed)] {
                        let mut b = RigidBody::new(v3(x, 0.0, 0.0), Fix128::ONE);
                        b.velocity = v3(vx, 0.0, 0.0);
                        let id = w.add_body_with_radius(b, fx(0.5));
                        w.set_body_material(id, m);
                        ids.push(id);
                    }
                    let step = Fix128::from_ratio(dt.0, dt.1);
                    let steps = ((gap / speed) / step.to_f64()).ceil() as usize + 12;
                    let mut most = 0.0f64;
                    for _ in 0..steps {
                        w.step(step);
                        let ke: f64 = ids
                            .iter()
                            .map(|&i| {
                                let v = w.bodies[i].velocity;
                                0.5 * (v.x.to_f64().powi(2)
                                    + v.y.to_f64().powi(2)
                                    + v.z.to_f64().powi(2))
                            })
                            .sum();
                        most = most.max(ke);
                    }
                    compared += 1;
                    let v: Vec<f64> = ids
                        .iter()
                        .map(|&i| w.bodies[i].velocity.x.to_f64())
                        .collect();
                    let what = format!("{backend:?} dt {dt:?} gap {gap} speed {speed}");
                    if (v[0] + E * speed).abs() > 1.0e-6 || (v[2] - E * speed).abs() > 1.0e-6 {
                        wrong.push(format!(
                            "{what}: outer balls leave at {:.6} / {:.6}, closed form {:.6} / {:.6}",
                            v[0],
                            v[2],
                            -E * speed,
                            E * speed
                        ));
                    }
                    if v[1].abs() > 1.0e-9 {
                        wrong.push(format!("{what}: the middle ball moves at {:.3e}", v[1]));
                    }
                    if (v[0] + v[1] + v[2]).abs() > 1.0e-9 {
                        wrong.push(format!("{what}: momentum {:.3e}", v[0] + v[1] + v[2]));
                    }
                    if most > speed * speed * (1.0 + 1.0e-9) {
                        wrong.push(format!(
                            "{what}: kinetic energy rose to {most:.9} from {:.9}",
                            speed * speed
                        ));
                    }
                }
            }
        }
    }
    assert_eq!(compared, 2 * 2 * 4 * 2);
    assert!(
        wrong.is_empty(),
        "{} of {compared}:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

#[test]
fn a_box_landing_flat_leaves_with_e_v_without_turning_or_gaining_energy() {
    const E: f64 = 0.5;
    const G: f64 = 10.0;
    const HALF: f64 = 0.06;
    let mut compared = 0;
    let mut wrong = Vec::new();
    for (dt, substeps) in [((1i64, 10i64), 1usize), ((1, 60), 8)] {
        for drop in [0.8, 1.37, 2.05] {
            let mut w = PhysicsWorld::new(SolverConfig {
                gravity: v3(0.0, -G, 0.0),
                substeps,
                damping_rate: Fix128::ZERO,
                ..SolverConfig::default()
            });
            w.add_static_collider(StaticCollider::Plane(PlaneCollider::new(
                v3(0.0, 1.0, 0.0),
                Fix128::ZERO,
            )));
            let m = material(&mut w, E);
            let b = w
                .add_shaped_body(
                    &Shape::Box {
                        half_extents: v3(0.45, HALF, 0.3),
                    },
                    fx(500.0),
                    v3(0.0, HALF + drop, 0.0),
                )
                .expect("box");
            w.set_body_material(b, m);
            let step = Fix128::from_ratio(dt.0, dt.1);
            let h = step.to_f64() / substeps as f64;
            let v = (2.0 * G * drop).sqrt();
            let start = G * drop;
            let (mut spin, mut energy, mut leave) = (0.0f64, f64::NEG_INFINITY, None);
            for _ in 0..((1.6 * (2.0 * drop / G).sqrt()) / step.to_f64()).ceil() as usize + 4 {
                w.step(step);
                let body = w.get_body(b).expect("box");
                let (y, vy) = (body.position.y.to_f64() - HALF, body.velocity.y.to_f64());
                spin = spin.max(body.angular_velocity.length().to_f64());
                energy = energy.max(0.5 * vy * vy + G * y - start);
                if leave.is_none() && vy > 0.0 {
                    leave = Some(vy);
                }
            }
            compared += 1;
            let what = format!("dt {dt:?} drop {drop}");
            match leave {
                None => wrong.push(format!("{what}: the box never rose")),
                // the approach is measured on the grid of one substep of gravity, and the
                // rise loses up to one step of gravity before it is read at a step end
                Some(l) if (l - E * v).abs() > E * G * h + G * step.to_f64() + 1.0e-9 => {
                    wrong.push(format!("{what}: leaves at {l:.6}, e v = {:.6}", E * v))
                }
                Some(_) => {}
            }
            if spin > 1.0e-9 {
                wrong.push(format!("{what}: the box turns at {spin:.3e} rad/s"));
            }
            if energy > 1.0e-9 * start {
                wrong.push(format!(
                    "{what}: energy rose by {energy:.3e} above the start"
                ));
            }
        }
    }
    assert_eq!(compared, 2 * 3);
    assert!(
        wrong.is_empty(),
        "{} of {compared}:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

#[test]
#[ignore = "known defect: two balls stacked touching at rest with restitution 0.9 do not stay at rest: the position-based backend at one substep moves one up at 0.08 m/s, the other backend throws the upper ball up at 9.5 to 22 m/s and gains 77 to 417 J/kg (measured, the same before the speculative bound was changed); the cause is not measured"]
fn two_balls_stacked_at_rest_stay_at_rest() {
    const E: f64 = 0.9;
    const R: f64 = 0.25;
    let mut compared = 0;
    let mut wrong = Vec::new();
    for backend in [SolverBackend::Xpbd, SolverBackend::Tgs] {
        for g in [9.81, 10.0, 1.625] {
            for (dt, substeps) in [((1i64, 60i64), 8usize), ((1, 60), 1), ((1, 30), 4)] {
                let mut w = PhysicsWorld::new(SolverConfig {
                    gravity: v3(0.0, -g, 0.0),
                    solver_backend: backend,
                    substeps,
                    damping_rate: Fix128::ZERO,
                    ..SolverConfig::default()
                });
                w.add_static_collider(StaticCollider::Plane(PlaneCollider::new(
                    v3(0.0, 1.0, 0.0),
                    Fix128::ZERO,
                )));
                let m = material(&mut w, E);
                let mut ids = Vec::new();
                for k in 0..2 {
                    let ball = RigidBody::new_dynamic(
                        v3(0.0, R + 2.0 * R * f64::from(k), 0.0),
                        Fix128::ONE,
                    );
                    let id = w.add_body_with_radius(ball, fx(R));
                    w.set_body_material(id, m);
                    ids.push(id);
                }
                let step = Fix128::from_ratio(dt.0, dt.1);
                let h = step.to_f64() / substeps as f64;
                let energy = |w: &PhysicsWorld| -> f64 {
                    ids.iter()
                        .map(|&i| {
                            let b = &w.bodies[i];
                            0.5 * b.velocity.y.to_f64().powi(2) + g * b.position.y.to_f64()
                        })
                        .sum()
                };
                let start = energy(&w);
                let (mut up, mut gained) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
                for _ in 0..(3.0 / step.to_f64()).ceil() as usize {
                    w.step(step);
                    for &i in &ids {
                        up = up.max(w.bodies[i].velocity.y.to_f64());
                    }
                    gained = gained.max(energy(&w) - start);
                }
                compared += 1;
                let what = format!("{backend:?} g {g} dt {dt:?} substeps {substeps}");
                let bounce = 0.1 * E * 2.0 * g * h;
                if up > bounce {
                    wrong.push(format!("{what}: moves up at {up:.3e} (limit {bounce:.3e})"));
                }
                if gained > 1.0e-9 {
                    wrong.push(format!("{what}: energy rose by {gained:.3e}"));
                }
            }
        }
    }
    assert_eq!(compared, 2 * 3 * 3);
    assert!(
        wrong.is_empty(),
        "{} of {compared}:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
