//! A dropped ball rises to `e² h` whatever instant of the frame it lands at.
//!
//! Scene: a ball of radius 1/2 dropped from rest onto a static sphere of radius 1000 (a
//! body, not a static collider), both of one material with restitution `e`, no damping,
//! the default configuration otherwise (8 substeps), stepped at 1/60 s. The drop height
//! `h` (the ball's lowest point above the ground) runs from 0.90 m to 1.10 m in steps of
//! 5 mm, under two gravities (10 and 9.81 m/s²): 41 heights whose landings fall at
//! different instants inside a frame and inside a substep.
//!
//! oracle: free fall reaches the ground at `v = sqrt(2 g h)`, the contact returns `e v`,
//! and the rise is `(e v)² / (2 g) = e² h`. Nothing of the engine is used for the expected
//! value.
//!
//! How the apex is read: the first frame that ends with the ball moving up, then the
//! greatest height while it keeps moving up. Not "the first frame that ends near the
//! ground": the contact is resolved inside a frame, so the frames around the landing end
//! with the ball centimetres above the ground (the last falling frame ends up to 9 cm
//! up), and a height threshold can miss the first landing and find the second or third
//! instead, whose rises are `e⁴ h` and `e⁶ h`.
//!
//! Tolerance on the apex, from the step sizes (`h_s` the substep, `dt` the frame):
//! the landing is resolved to one substep, so the ground is met up to `v h_s` early and
//! the speed is off by at most `g h_s`; the rise then starts up to `e v h_s` off and its
//! apex, `(e v)² / 2g`, moves by `e² v h_s` for that speed error; the apex is sampled at
//! frame ends, `g dt² / 8` under the true one at most. Sum: `(1 + e + e²) v h_s + g dt² / 8`
//! (16 mm of 250 mm at `e = 0.5`, `h = 1 m`).
//!
//! What this file does not reach: a free drop at this step meets the ground through a
//! point detected with a gap, so it takes the rule for such a point; the rule for a point
//! that is already touching when the substep starts (`max(−e v̄ₙ, 0)`) is not on its path
//! (scaling that rule by 0.9 leaves all 246 cases as they are, scaling the other turns 175
//! red). That rule is held by `indep_contact_restitution_friction.rs` (16 touch phases),
//! `analytic_simultaneous_impact.rs` and the impact cases of `analytic_world_step_ccd.rs`,
//! which the same scaling turns red.

use alice_physics_core::material::PhysicsMaterial;
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::solver::{PhysicsConfig, PhysicsWorld, RigidBody};

const DT: f64 = 1.0 / 60.0;
const R: f64 = 0.5;
const GROUND: f64 = 1000.0;
const FRAMES: usize = 180;

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}

/// The ball's (lowest point, vertical speed) at the end of each frame
fn drop_trace(g: f64, e: f64, h: f64) -> Vec<(f64, f64)> {
    let mut w = PhysicsWorld::new(PhysicsConfig {
        gravity: Vec3Fix::new(Fix128::ZERO, fx(-g), Fix128::ZERO),
        damping_rate: Fix128::ZERO,
        ..PhysicsConfig::default()
    });
    let ground = w.add_body_with_radius(
        RigidBody::new_static(Vec3Fix::new(Fix128::ZERO, fx(-GROUND), Fix128::ZERO)),
        fx(GROUND),
    );
    let ball = w.add_body_with_radius(
        RigidBody::new_dynamic(
            Vec3Fix::new(Fix128::ZERO, fx(R + h), Fix128::ZERO),
            Fix128::ONE,
        ),
        fx(R),
    );
    let id = w
        .material_table
        .register(PhysicsMaterial::new(0, fx(0.0), fx(e)));
    w.set_body_material(ground, id);
    w.set_body_material(ball, id);
    let mut trace = Vec::with_capacity(FRAMES);
    for _ in 0..FRAMES {
        w.step(fx(DT)).expect("nothing in this scene is refused");
        let body = &w.bodies[ball];
        trace.push((body.position.y.to_f64() - R, body.velocity.y.to_f64()));
    }
    trace
}

/// (the apex of the first rise, the height the last falling frame ended at)
fn first_rise(trace: &[(f64, f64)]) -> (f64, f64) {
    let up = trace
        .iter()
        .position(|&(_, v)| v > 0.0)
        .expect("the ball never moved up");
    assert!(up > 0, "the ball moved up in the first frame");
    let apex = trace[up..]
        .iter()
        .take_while(|&&(_, v)| v > 0.0)
        .map(|&(y, _)| y)
        .fold(f64::NEG_INFINITY, f64::max);
    (apex, trace[up - 1].0)
}

#[test]
fn a_dropped_ball_rises_to_e_squared_h_at_every_landing_instant() {
    let substep = DT / PhysicsConfig::default().substeps as f64;
    let mut wrong = Vec::new();
    let mut compared = 0;
    // the landing instants are spread over the frame: the frame before the rise ends at
    // different heights
    let (mut lowest, mut highest) = (f64::INFINITY, f64::NEG_INFINITY);
    for g in [10.0, 9.81] {
        for e in [0.25, 0.5, 0.75] {
            for i in 0..=40 {
                let h = 0.90 + 0.005 * f64::from(i);
                let v = (2.0 * g * h).sqrt();
                let budget = (1.0 + e + e * e) * v * substep + g * DT * DT / 8.0;
                let (apex, before) = first_rise(&drop_trace(g, e, h));
                compared += 1;
                lowest = lowest.min(before);
                highest = highest.max(before);
                if (apex - e * e * h).abs() > budget || apex.is_nan() {
                    wrong.push(format!(
                        "g {g} e {e} h {h:.3}: apex {apex:.4}, e² h {:.4}, budget {budget:.4}",
                        e * e * h
                    ));
                }
            }
        }
    }
    assert_eq!(compared, 2 * 3 * 41);
    assert!(
        wrong.is_empty(),
        "{} of {compared}:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
    // the sweep does cover the frame: the height the last falling frame ends at spans
    // most of one frame's travel at the landing speed (about 7.5 cm)
    assert!(
        highest - lowest > 0.05,
        "the landings are not spread over the frame: {lowest}..{highest}"
    );
}
