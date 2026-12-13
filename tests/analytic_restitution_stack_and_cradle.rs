//! Restitution answers impacts, not the load a resting contact carries.
//!
//! Two balls stacked at rest on a plane with restitution 0.9 must stay at rest, under
//! either backend. The
//! temporal Gauss–Seidel backend read each contact's approach after the warm start
//! of the contacts before it had been applied: the load the stack carried from the
//! last tick entered the approach, crossed the resting threshold `2 |g| h`, and was
//! reflected as a bounce; from rest the upper ball was thrown up at 9.5 m/s (1/60 s,
//! 8 sub-steps) to 22 m/s (1 sub-step). Every approach is now read before any warm
//! start.
//!
//! A Newton's cradle checks the other side: an impact must still pass through
//! contacts that touch at rest. With restitution 1 and enough sub-steps the end ball
//! leaves at the incoming speed and the others stay at rest (the closed form of
//! sequential binary impacts between equal masses), momentum and energy conserved.

#![cfg(feature = "std")]

use alice_physics_core::material::{PhysicsMaterial, DEFAULT_MATERIAL};
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::plane_collider::PlaneCollider;
use alice_physics_core::solver::{PhysicsWorld, RigidBody, SolverBackend, SolverConfig};
use alice_physics_core::static_collider::StaticCollider;

const R: f64 = 0.25;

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
fn two_balls_stacked_at_rest_stay_at_rest() {
    const E: f64 = 0.9;
    let mut compared = 0;
    let mut wrong = Vec::new();
    for (backend, g) in [SolverBackend::Tgs, SolverBackend::Xpbd]
        .into_iter()
        .flat_map(|b| [9.81, 10.0, 1.625].map(|g| (b, g)))
    {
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
            let ids: Vec<usize> = (0..2)
                .map(|k| {
                    let id = w.add_body_with_radius(
                        RigidBody::new_dynamic(
                            v3(0.0, R + 2.0 * R * f64::from(k), 0.0),
                            Fix128::ONE,
                        ),
                        fx(R),
                    );
                    w.set_body_material(id, m);
                    id
                })
                .collect();
            let step = Fix128::from_ratio(dt.0, dt.1);
            let h = step.to_f64() / substeps as f64;
            let energy = |w: &PhysicsWorld| -> f64 {
                ids.iter()
                    .map(|&i| {
                        let b = &w.bodies[i];
                        let vy = b.velocity.y.to_f64();
                        0.5 * vy * vy + g * b.position.y.to_f64()
                    })
                    .sum()
            };
            let start = energy(&w);
            let (mut up, mut gained) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
            for _ in 0..(3.0 / step.to_f64()).ceil() as usize {
                w.step(step).expect("nothing in this scene is refused");
                for &i in &ids {
                    up = up.max(w.bodies[i].velocity.y.to_f64());
                }
                gained = gained.max(energy(&w) - start);
            }
            compared += 1;
            let what = format!("{backend:?} g {g} dt {dt:?} substeps {substeps}");
            // half the smallest bounce restitution gives (an approach at the threshold
            // `2 |g| h` leaves at `e` times it); settling from the initial overlap moves
            // the balls up by less (one sub-step: 0.25 |g| h)
            let bounce = 0.5 * E * 2.0 * g * h;
            if up > bounce {
                wrong.push(format!("{what}: moves up at {up:.3e} (limit {bounce:.3e})"));
            }
            if gained > 1.0e-9 {
                wrong.push(format!("{what}: energy rose by {gained:.3e}"));
            }
        }
    }
    assert_eq!(compared, 18);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Final velocities of ideal sequential binary impacts between equal masses on a
/// line, the first moving at `v0` into the rest.
fn sequential(n: usize, e: f64, v0: f64) -> Vec<f64> {
    let mut v = vec![0.0; n];
    v[0] = v0;
    loop {
        let mut hit = false;
        for i in 0..n - 1 {
            if v[i] > v[i + 1] + 1e-15 {
                let (a, b) = (v[i], v[i + 1]);
                v[i] = (a + b) / 2.0 - e * (a - b) / 2.0;
                v[i + 1] = (a + b) / 2.0 + e * (a - b) / 2.0;
                hit = true;
            }
        }
        if !hit {
            return v;
        }
    }
}

#[test]
fn a_newtons_cradle_passes_the_impact_through_contacts_at_rest() {
    let mut compared = 0;
    let mut wrong = Vec::new();
    for backend in [SolverBackend::Xpbd, SolverBackend::Tgs] {
        for n in [3usize, 5] {
            let mut w = PhysicsWorld::new(SolverConfig {
                gravity: Vec3Fix::ZERO,
                solver_backend: backend,
                substeps: 8,
                damping_rate: Fix128::ZERO,
                ..SolverConfig::default()
            });
            let m = material(&mut w, 1.0);
            let ids: Vec<usize> = (0..n)
                .map(|k| {
                    // the first ball 0.1 short of the row, the others touching
                    let x = if k == 0 { -0.1 } else { 2.0 * R * k as f64 };
                    let mut b = RigidBody::new_dynamic(v3(x, 0.0, 0.0), Fix128::ONE);
                    if k == 0 {
                        b.velocity = v3(1.0, 0.0, 0.0);
                    }
                    let id = w.add_body_with_radius(b, fx(R));
                    w.set_body_material(id, m);
                    id
                })
                .collect();
            for _ in 0..60 {
                w.step(Fix128::from_ratio(1, 60))
                    .expect("nothing in this scene is refused");
            }
            let got: Vec<f64> = ids
                .iter()
                .map(|&i| w.bodies[i].velocity.x.to_f64())
                .collect();
            let want = sequential(n, 1.0, 1.0);
            compared += 1;
            let what = format!("{backend:?} {n} balls");
            for (k, (g, e)) in got.iter().zip(&want).enumerate() {
                if (g - e).abs() > 1.0e-6 {
                    wrong.push(format!("{what}: ball {k} at {g:.6}, closed form {e:.6}"));
                }
            }
            let p: f64 = got.iter().sum();
            if (p - 1.0).abs() > 1.0e-9 {
                wrong.push(format!("{what}: momentum {p:.9}"));
            }
        }
    }
    assert_eq!(compared, 4);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
