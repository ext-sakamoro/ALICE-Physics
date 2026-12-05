//! A drop at a coarse step bounces by the law of the physical impact on both backends: a
//! ball that reaches the ground faster than the restitution threshold leaves it at `e v`,
//! one that reaches it slower stays.
//!
//! Scene: a ball of radius 1/4 dropped from rest onto a static plane, restitution `e = 0.5`,
//! gravity 10 m/s², stepped at `h = 0.1 s` with ONE substep. So `g h = 1 m/s`, the
//! restitution threshold `2 |g| h` (derived in `analytic_restitution_threshold.rs`) is
//! 2 m/s, and one step of fall is `g h² = 0.1 m`. Heights are given in that unit, `u`.
//!
//! oracle: the impact speed of a free fall from `u g h²` is `v = sqrt(2 g · u g h²) =
//! g h sqrt(2 u)`, whatever the step. The law:
//!
//! - `v > 3 g h` (`u > 4.5`): the ball leaves at `e v`, the same on both backends;
//! - `v` clearly under the threshold (`u <= 1.5`, `v <= 1.74 g h`): it never rises;
//! - `2 g h < v <= 3 g h` (`2 < u <= 4.5`), the band one `g h` above the threshold: the
//!   outcome is one of two, and nothing else: the ball stays, or it leaves the ground at
//!   `e` times a whole number of `g h` (3 or more).
//!
//! Why the band: a stepped engine measures the approach of the landing step, `n g h` (see
//! the tolerance below), which is within `g h` of `v`. The threshold's own derivation
//! (`analytic_restitution_threshold.rs`) is that a resting contact approaches by up to
//! `2 g h` in one substep; a landing whose measured approach is exactly `2 g h` (`n = 2`)
//! cannot be told from one, whatever `v` was, so it stays. That is a limit of resolution
//! (it shrinks with the substep: at 8 substeps of 1/60 s the band is 4 to 6 cm/s), not a
//! value the law leaves free: inside the band the leaving speed is still 0 or `e` times
//! the measured approach, never something between, and never from above the ground.
//!
//! Tolerance on the leaving speed: `e g h`. A stepped fall (semi-implicit Euler,
//! `v ← v − g h`, `y ← y + v h`) meets the ground in the first step `n` with
//! `n (n + 1) / 2 >= u`, moving at `n g h`; from `n (n − 1) / 2 < u <= n (n + 1) / 2`,
//! `sqrt(2 u)` lies in `(n − 1, n + 1/2]`, so the speed a step-resolved landing can see
//! is within `g h` of `v`, and `e` times that of `e v`. It shrinks with the step.
//!
//! And the rise starts at the ground. A ball that ends a step at height `y0` moving down
//! at `|v0|` approaches at `a = |v0| + g h` in the next step and needs `y0 / a` of it to
//! reach the ground; if it ends that step moving up at `L`, it has risen for at most
//! `h − y0 / a`, so its height is at most `L (h − y0 / a)`, and if `y0 > a h` it cannot be
//! moving up at all. (This reads the engine's own trace, as a statement any motion that
//! touches the ground before reversing satisfies.)
//!
//! Nothing of the engine is called for the expected leaving speed.

use alice_physics_core::material::{PhysicsMaterial, DEFAULT_MATERIAL};
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::plane_collider::PlaneCollider;
use alice_physics_core::solver::{PhysicsWorld, RigidBody, SolverBackend, SolverConfig};
use alice_physics_core::static_collider::StaticCollider;

const G: f64 = 10.0;
const H: f64 = 0.1;
const E: f64 = 0.5;
const R: f64 = 0.25;
const STEPS: usize = 40;

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}

/// The ball's (lowest point, vertical speed) at the start and at the end of each step of
/// a drop of `units` × `g h²`
fn drop_trace(backend: SolverBackend, units: f64) -> Vec<(f64, f64)> {
    let mut w = PhysicsWorld::new(SolverConfig {
        gravity: Vec3Fix::new(Fix128::ZERO, fx(-G), Fix128::ZERO),
        solver_backend: backend,
        substeps: 1,
        damping_rate: Fix128::ZERO,
        ..SolverConfig::default()
    });
    w.add_static_collider(StaticCollider::Plane(PlaneCollider::new(
        Vec3Fix::new(Fix128::ZERO, Fix128::ONE, Fix128::ZERO),
        Fix128::ZERO,
    )));
    let m = w
        .material_table
        .register(PhysicsMaterial::new(0, fx(0.0), fx(E)));
    w.material_table
        .set_pair_override(m, DEFAULT_MATERIAL, fx(0.0), fx(E));
    let start = units * G * H * H;
    let ball = RigidBody::new_dynamic(
        Vec3Fix::new(Fix128::ZERO, fx(R + start), Fix128::ZERO),
        Fix128::ONE,
    );
    let b = w.add_body_with_radius(ball, fx(R));
    w.set_body_material(b, m);
    let mut trace = Vec::with_capacity(STEPS + 1);
    trace.push((start, 0.0));
    for _ in 0..STEPS {
        w.step(fx(H));
        let body = &w.bodies[b];
        trace.push((body.position.y.to_f64() - R, body.velocity.y.to_f64()));
    }
    trace
}

#[test]
fn a_coarse_drop_rests_under_the_threshold_and_leaves_the_ground_at_e_v_above_it() {
    let above: [f64; 10] = [5.2, 5.9, 6.1, 7.0, 8.0, 9.5, 12.5, 14.0, 20.5, 40.3];
    let band: [f64; 6] = [2.1, 2.5, 2.9, 3.1, 3.7, 4.5];
    let under: [f64; 3] = [0.5, 0.9, 1.5];
    // the leaving speed of each drop above the band, per backend, to compare the two
    let mut left: Vec<Vec<f64>> = Vec::new();
    let mut wrong = Vec::new();
    let mut compared = 0;
    for (which, backend) in [SolverBackend::Xpbd, SolverBackend::Tgs]
        .into_iter()
        .enumerate()
    {
        left.push(Vec::new());
        for units in above {
            let v = G * H * (2.0 * units).sqrt();
            assert!(v > 3.0 * G * H);
            let want = E * v;
            let trace = drop_trace(backend, units);
            compared += 1;
            let Some(up) = trace.iter().position(|&(_, v)| v > 1.0e-9) else {
                wrong.push(format!(
                    "{backend:?} {units} units (impact {v:.3} m/s): never rises, want {want:.3}"
                ));
                continue;
            };
            let (y, leaves) = trace[up];
            let (y0, v0) = trace[up - 1];
            let approach = v0.abs() + G * H;
            let reach = (leaves * (H - y0 / approach)).max(0.0);
            left[which].push(leaves);
            if (leaves - want).abs() > E * G * H {
                wrong.push(format!(
                    "{backend:?} {units} units (impact {v:.3} m/s): leaves at {leaves:.4}, want {want:.3} within {}",
                    E * G * H
                ));
            } else if y > reach + 1.0e-9 {
                wrong.push(format!(
                    "{backend:?} {units} units: moving up at {leaves:.4} at {y:+.4} m after a step that began {y0:.4} m up approaching at {approach:.3} (a rise from the ground reaches at most {reach:.4})"
                ));
            }
        }
        for units in band {
            let v = G * H * (2.0 * units).sqrt();
            assert!(v > 2.0 * G * H && v <= 3.0 * G * H);
            let trace = drop_trace(backend, units);
            compared += 1;
            let Some(up) = trace.iter().position(|&(_, v)| v > 1.0e-9) else {
                continue; // it stays
            };
            let (y, leaves) = trace[up];
            let (y0, v0) = trace[up - 1];
            let approach = v0.abs() + G * H;
            let reach = (leaves * (H - y0 / approach)).max(0.0);
            let steps = leaves / (E * G * H);
            if (steps - steps.round()).abs() > 1.0e-6 || steps.round() < 3.0 {
                wrong.push(format!(
                    "{backend:?} {units} units (impact {v:.3} m/s, in the band): leaves at {leaves:.4} = e × {steps:.4} g h, not e × a whole number of g h"
                ));
            } else if y > reach + 1.0e-9 {
                wrong.push(format!(
                    "{backend:?} {units} units (in the band): moving up at {leaves:.4} at {y:+.4} m after a step that began {y0:.4} m up approaching at {approach:.3}"
                ));
            }
        }
        for units in under {
            let v = G * H * (2.0 * units).sqrt();
            assert!(v < 1.75 * G * H);
            let trace = drop_trace(backend, units);
            compared += 1;
            let fastest = trace
                .iter()
                .map(|&(_, v)| v)
                .fold(f64::NEG_INFINITY, f64::max);
            if fastest > 1.0e-9 {
                wrong.push(format!(
                    "{backend:?} {units} units (impact {v:.3} m/s, under the threshold): rises at {fastest:.4}"
                ));
            }
        }
    }
    assert_eq!(compared, 2 * (above.len() + band.len() + under.len()));
    // above the band the two backends leave at the same speed
    if left.len() == 2 && left[0].len() == above.len() && left[1].len() == above.len() {
        for (k, units) in above.iter().enumerate() {
            if (left[0][k] - left[1][k]).abs() > 1.0e-6 {
                wrong.push(format!(
                    "{units} units: the backends leave at {:.6} and {:.6}",
                    left[0][k], left[1][k]
                ));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of {compared}:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// Until the ball has arrived at the ground, the velocity it holds at every step end is
/// its free fall, `−g t`: the solver slows a point that is short of the ground so that it
/// arrives, but that is the solver's own value for the move, and no step end shows it (a
/// reader of the velocity, a snapshot or an event sees the body's own speed; in
/// particular never an upward one before the ball has touched).
///
/// oracle: semi-implicit free fall from rest, `v = −g h k` after `k` steps, exact on this
/// grid.
#[test]
fn a_falling_ball_holds_its_free_fall_velocity_until_it_arrives() {
    let all: [f64; 19] = [
        0.5, 0.9, 1.5, 2.1, 2.5, 2.9, 3.1, 3.7, 4.5, 5.2, 5.9, 6.1, 7.0, 8.0, 9.5, 12.5, 14.0,
        20.5, 40.3,
    ];
    let mut compared = 0;
    let mut wrong = Vec::new();
    for backend in [SolverBackend::Xpbd, SolverBackend::Tgs] {
        for units in all {
            let trace = drop_trace(backend, units);
            for (k, &(y, vy)) in trace.iter().enumerate() {
                if y <= 1.0e-9 {
                    break;
                }
                compared += 1;
                let fall = -G * H * k as f64;
                if (vy - fall).abs() > 1.0e-9 {
                    wrong.push(format!(
                        "{backend:?} {units} units, step {k}: {y:.6} above the ground with vy {vy:.6}, free fall {fall:.6}"
                    ));
                }
            }
        }
    }
    assert!(compared > 2 * 19, "compared {compared}");
    assert!(
        wrong.is_empty(),
        "{} of {compared}:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
