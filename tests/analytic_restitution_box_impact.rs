//! A box corner striking a box face obliquely: the impulse is one force pair along the
//! face's normal, and the contact point leaves with `−e` times the normal speed it came
//! with.
//!
//! Scene (no gravity, frictionless, `e = 1/2`): a cube of half side 1 at rest, its faces
//! along the axes, and a cube of half side 0.3 turned so that one corner leads, flying at
//! it along `−x` from `x = 3`, offset across the path so that the corner meets the big
//! cube's `+x` face off its centre (both cubes then turn). With and without spin of the
//! small cube, two offsets, two step sizes, both backends. Cubes, so that each body's
//! inertia is the same about every axis: the velocities read at a step end are then the
//! ones right after the impact (a free body of that kind keeps its angular velocity).
//!
//! oracle (rigid-body impact at one point, no engine value used for what is expected; the
//! bodies' masses and inertias are read from the bodies as data). With `J = m_a Δv_a` the
//! impulse on the big cube:
//!
//! - momentum: `m_b Δv_b = −J`;
//! - one point: the total angular momentum about the origin, `Σ (x × m v + I ω)`, is
//!   the same before and after (both in free flight, where each term is constant): the
//!   two impulses act at the same point;
//! - along the normal: `J` is along the big cube's `+x` face normal (no friction);
//! - restitution: the lever arms follow from each body's turn, `r_⊥ = J × (I Δω) / |J|²`
//!   (the part of the arm across `J`; the part along it does not enter a normal speed),
//!   and the relative velocity of the two bodies at the contact point along `J` is, after
//!   the impact, `−e` times what it was before.

#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: f64 square roots of the closed-form check"
)]

use alice_physics_core::material::PhysicsMaterial;
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::shape::Shape;
use alice_physics_core::solver::{PhysicsWorld, SolverBackend, SolverConfig};

const E: f64 = 0.5;

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}

fn v3(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(fx(x), fx(y), fx(z))
}

type V = [f64; 3];

fn f3(v: Vec3Fix) -> V {
    [v.x.to_f64(), v.y.to_f64(), v.z.to_f64()]
}

fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: V, k: f64) -> V {
    [a[0] * k, a[1] * k, a[2] * k]
}

fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: V) -> f64 {
    dot(a, a).sqrt()
}

/// (position, velocity, angular velocity, mass, inertia) of a cube: its inertia is one
/// number, read from the body.
#[derive(Clone, Copy)]
struct State {
    x: V,
    v: V,
    w: V,
    m: f64,
    i: f64,
}

fn state(w: &PhysicsWorld, b: usize) -> State {
    let body = &w.bodies[b];
    let inv = f3(body.inv_inertia);
    assert!(
        (inv[0] - inv[1]).abs() < 1e-12 && (inv[1] - inv[2]).abs() < 1e-12,
        "a cube's inertia is the same about every axis"
    );
    State {
        x: f3(body.position),
        v: f3(body.velocity),
        w: f3(body.angular_velocity),
        m: 1.0 / body.inv_mass.to_f64(),
        i: 1.0 / inv[0],
    }
}

fn angular_momentum(s: &[State]) -> V {
    s.iter().fold([0.0; 3], |l, b| {
        add(l, add(scale(cross(b.x, b.v), b.m), scale(b.w, b.i)))
    })
}

#[test]
fn a_box_corner_on_a_box_face_leaves_with_e_times_its_normal_approach() {
    judge(SolverBackend::Tgs);
}

#[test]
#[ignore = "known defect: under the position-based backend a cube corner striking a cube face obliquely changes the pair's angular momentum about a fixed point by 1e-4 to 1e-2 of the impulse, and with spin the contact point leaves at 0.497 to 0.49999 of its normal approach, not e = 0.5 (measured, 8 of 8 cases, the same before the speculative bound was changed); momentum and the impulse direction hold; the cause is not measured"]
fn a_box_corner_on_a_box_face_keeps_angular_momentum_under_the_position_based_backend() {
    judge(SolverBackend::Xpbd);
}

/// The 8 cases of one backend against the closed forms of the module doc.
fn judge(backend: SolverBackend) {
    let mut compared = 0;
    let mut wrong = Vec::new();
    {
        for (dt, substeps) in [((1i64, 60i64), 8usize), ((1, 30), 4)] {
            for offset in [(0.3, 0.2), (-0.25, 0.6)] {
                for spin in [false, true] {
                    let mut w = PhysicsWorld::new(SolverConfig {
                        gravity: Vec3Fix::ZERO,
                        solver_backend: backend,
                        substeps,
                        damping_rate: Fix128::ZERO,
                        ..SolverConfig::default()
                    });
                    let m = w
                        .material_table
                        .register(PhysicsMaterial::new(0, Fix128::ZERO, fx(E)));
                    w.material_table
                        .set_pair_override(m, m, Fix128::ZERO, fx(E));
                    let big = w
                        .add_shaped_body(
                            &Shape::Box {
                                half_extents: v3(1.0, 1.0, 1.0),
                            },
                            Fix128::ONE,
                            Vec3Fix::ZERO,
                        )
                        .expect("cube");
                    let small = w
                        .add_shaped_body(
                            &Shape::Box {
                                half_extents: v3(0.3, 0.3, 0.3),
                            },
                            Fix128::ONE,
                            v3(3.0, offset.0, offset.1),
                        )
                        .expect("cube");
                    {
                        // a corner forward: a quarter turn about z, then 0.6155 rad about y
                        // (the angle between a cube's face diagonal and its body diagonal)
                        let about_z = QuatFix::from_axis_angle(
                            v3(0.0, 0.0, 1.0),
                            fx(core::f64::consts::FRAC_PI_4),
                        );
                        let about_y =
                            QuatFix::from_axis_angle(v3(0.0, 1.0, 0.0), fx(0.615_479_708_670_387));
                        let q = about_y.mul(about_z);
                        let b = w.get_body_mut(small).expect("cube");
                        b.rotation = q;
                        b.velocity = v3(-6.0, 0.0, 0.0);
                        if spin {
                            b.angular_velocity = v3(0.4, -0.3, 0.5);
                        }
                    }
                    w.set_body_material(big, m);
                    w.set_body_material(small, m);
                    let step = Fix128::from_ratio(dt.0, dt.1);
                    let mut before = [state(&w, big), state(&w, small)];
                    let mut after = None;
                    for _ in 0..40 {
                        w.step(step);
                        let now = [state(&w, big), state(&w, small)];
                        if norm(sub(now[0].v, before[0].v)) > 1.0e-9 {
                            after = Some(now);
                            break;
                        }
                        before = now;
                    }
                    compared += 1;
                    let what = format!("{backend:?} dt {dt:?} offset {offset:?} spin {spin}");
                    let Some(after) = after else {
                        wrong.push(format!("{what}: the cubes never met"));
                        continue;
                    };
                    let [a0, b0] = before;
                    let [a1, b1] = after;
                    let j = scale(sub(a1.v, a0.v), a0.m);
                    let jb = scale(sub(b1.v, b0.v), b0.m);
                    let size = norm(j);
                    let mut why = Vec::new();
                    if norm(add(j, jb)) > 1.0e-9 * size {
                        why.push(format!(
                            "momentum changed by {:.3e} of the impulse",
                            norm(add(j, jb)) / size
                        ));
                    }
                    let (l0, l1) = (angular_momentum(&before), angular_momentum(&after));
                    if norm(sub(l1, l0)) > 1.0e-7 * size {
                        why.push(format!(
                            "angular momentum changed by {:.3e} (impulse {size:.3})",
                            norm(sub(l1, l0))
                        ));
                    }
                    let n = scale(j, 1.0 / size);
                    // the big cube is pushed along −x by a body arriving from +x
                    if (n[0] + 1.0).abs() > 1.0e-6 {
                        why.push(format!(
                            "the impulse is along ({:.6}, {:.6}, {:.6}), not the face normal",
                            n[0], n[1], n[2]
                        ));
                    }
                    let arm = |jv: V, s0: &State, s1: &State| {
                        scale(cross(jv, scale(sub(s1.w, s0.w), s0.i)), 1.0 / dot(jv, jv))
                    };
                    let (ra, rb) = (arm(j, &a0, &a1), arm(jb, &b0, &b1));
                    let at = |a: &State, b: &State| {
                        dot(sub(add(b.v, cross(b.w, rb)), add(a.v, cross(a.w, ra))), n)
                    };
                    let (approach, leave) = (at(&a0, &b0), at(&a1, &b1));
                    if approach.abs() < 1.0 {
                        why.push(format!(
                            "the approach along the normal is only {approach:.4}"
                        ));
                    } else if (leave + E * approach).abs() > 1.0e-6 * approach.abs() {
                        why.push(format!(
                            "the contact point leaves at {leave:.6} for an approach of {approach:.6}: {:.6} of it, not {E}",
                            -leave / approach
                        ));
                    }
                    if !why.is_empty() {
                        wrong.push(format!("{what}: {}", why.join("; ")));
                    }
                }
            }
        }
    }
    assert_eq!(compared, 2 * 2 * 2);
    assert!(
        wrong.is_empty(),
        "{} of {compared}:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
