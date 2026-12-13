//! Determinism golden for bodies in contact with a static plane.
//!
//! Four scenes on the plane `y = 0`: a sphere and a box resting on it at the step
//! products run (`dt = 1/60`, 8 substeps, 2 s), a thin box resting on it at a coarse
//! step (`dt = 1/10`, 1 substep, 2 s), and a thin box crossing the plane within one
//! substep from the front (20 m/s at `dt = 1/10`, 3 s). The golden is the SHA-256
//! of the bodies' states (`serialize_state()[12..12 + n·208)` of each scene in
//! order: position, velocity, rotation, angular velocity and the mass terms, not
//! the state format), so a change of how a body meets a static plane moves it and
//! a change of the blob's format does not.
//!
//! Before this golden no determinism pin had a static plane in it, so the
//! semantics identifier could not see a change there. The solver before the
//! plane contact kept the side it began on (main `4c93b9b3`) gives
//! [`BEFORE_STICKY_SIDE`]: the coarse rest and the crossing scenes fall through.
//! The sphere and box resting at `dt = 1/60` × 8 step to the same bits on both
//! (scenes 0 and 1: `026e9cc8…` and `18ff6585…`), scenes 2 and 3 move.
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::plane_collider::PlaneCollider;
use alice_physics_core::shape::Shape;
use alice_physics_core::solver::{PhysicsWorld, RigidBody, SolverConfig};
use alice_physics_core::static_collider::StaticCollider;
use sha2::{Digest, Sha256};

/// SHA-256 of the four scenes' body states after their runs (this build).
const EXPECTED_SHA256: &str = "1ad9be5bbf60db9782dbcc0a4e8af70112b71934d6d1bdb13905798ebeeafd61";

/// The same digest on the solver before (main `4c93b9b3`), kept to show the move.
const BEFORE_STICKY_SIDE: &str = "63a2fb5b3bb3910f7b4e273a11924655bcc77ff97ea601691bd04dafe1d6cea8";

/// SHA-256 of the coarse thin-rest scene alone on the solver before (main `4c93b9b3`):
/// the box fell through there.
const BEFORE_COARSE_THIN: &str = "b3813c70a9a6574178c62bce6bb2facb9c6876b838b871b1affc6af7a68866ab";

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}
fn v3(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(fx(x), fx(y), fx(z))
}

fn world(substeps: usize) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(SolverConfig {
        gravity: v3(0.0, -9.81, 0.0),
        substeps,
        ..SolverConfig::default()
    });
    w.add_static_collider(StaticCollider::Plane(PlaneCollider::new(
        v3(0.0, 1.0, 0.0),
        Fix128::ZERO,
    )));
    w
}

fn shaped_box(w: &mut PhysicsWorld, half: Vec3Fix, y: f64) {
    w.add_shaped_body(
        &Shape::Box { half_extents: half },
        fx(500.0),
        v3(0.0, y, 0.0),
    )
    .expect("box");
}

fn body_states(w: &PhysicsWorld) -> Vec<u8> {
    let s = w.serialize_state();
    s[12..12 + w.bodies.len() * 208].to_vec()
}

fn scenes() -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    // a sphere resting on the plane, products' step
    let mut w = world(8);
    w.add_body_with_radius(
        RigidBody::new_dynamic(v3(0.0, 0.5, 0.0), Fix128::ONE),
        fx(0.5),
    );
    for _ in 0..120 {
        w.step(Fix128::from_ratio(1, 60))
            .expect("nothing in this scene is refused");
    }
    out.push(body_states(&w));
    // a box resting on the plane, products' step
    let mut w = world(8);
    shaped_box(&mut w, v3(0.45, 0.06, 0.3), 0.06);
    for _ in 0..120 {
        w.step(Fix128::from_ratio(1, 60))
            .expect("nothing in this scene is refused");
    }
    out.push(body_states(&w));
    // a thin box resting on the plane at a coarse step
    let mut w = world(1);
    shaped_box(&mut w, v3(0.45, 0.02, 0.3), 0.02);
    for _ in 0..20 {
        w.step(Fix128::from_ratio(1, 10))
            .expect("nothing in this scene is refused");
    }
    out.push(body_states(&w));
    // a thin box crossing the plane within one substep, from the front
    let mut w = world(1);
    shaped_box(&mut w, v3(0.45, 0.02, 0.3), 6.0);
    w.bodies[0].velocity = v3(0.0, -20.0, 0.0);
    for _ in 0..30 {
        w.step(Fix128::from_ratio(1, 10))
            .expect("nothing in this scene is refused");
    }
    out.push(body_states(&w));
    out
}

fn digest() -> String {
    let mut h = Sha256::new();
    for s in scenes() {
        h.update(&s);
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[test]
fn static_plane_contacts_have_their_pinned_sha256() {
    let got = digest();
    println!("static plane: {got}");
    for (k, s) in scenes().iter().enumerate() {
        println!("static plane scene {k}: {}", sha(s));
    }
    assert_eq!(got, EXPECTED_SHA256);
}

/// The pin sees the change it was added with: the coarse thin-rest scene steps to
/// other bits than on the solver before.
#[test]
fn the_pin_sees_the_sticky_side() {
    let coarse = sha(&scenes()[2]);
    assert_ne!(coarse, BEFORE_COARSE_THIN);
    assert_ne!(digest(), BEFORE_STICKY_SIDE);
}
