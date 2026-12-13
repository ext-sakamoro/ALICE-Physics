//! Determinism golden for spheres stepped against a static SDF collider.
//!
//! The scenes follow the setup a product steps for a pile of stones on ground given
//! as a signed distance field: the default solver with 2 substeps, spheres added
//! with a collision radius (`add_body_with_radius`, so they also touch each other),
//! restitution 22/100, friction 45/100 and damping rates on every sphere, and one
//! static [`SdfCollider`] (a [`ClosureSdf`]) for the ground. Two scenes:
//!
//! * eight spheres dropped onto the flat field `y` in two columns, so they land on
//!   the ground and on each other, 4 s at `dt = 1/60`;
//! * six spheres dropped onto the inclined field `0.6 x + 0.8 y`, 4 s at
//!   `dt = 1/60`.
//!
//! The golden is the SHA-256 of the bodies' states
//! (`serialize_state()[12..12 + n·208)` of each scene in order), as in
//! `tests/determinism_static_plane.rs`. Before this golden no determinism pin
//! stepped a body against an SDF collider, so the semantics identifier could not
//! see a change on that path.
//!
//! The fields are written with `f32` operations that are exact or correctly
//! rounded (`*`, `+`), so they give the same bits on every platform.

use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use alice_physics_core::solver::{PhysicsWorld, RigidBody, SolverConfig};
use sha2::{Digest, Sha256};

/// SHA-256 of the two scenes' body states after their runs (this build).
const EXPECTED_SHA256: &str = "75f67544bb7996d1c9b1a6c0b1fcd0d9c27b16c423443fe647931b64bde3bb90";

/// Sphere radius (m).
const R: (i64, i64) = (1, 4);

fn fr(n: i64, d: i64) -> Fix128 {
    Fix128::from_ratio(n, d)
}

fn v3(x: Fix128, y: Fix128, z: Fix128) -> Vec3Fix {
    Vec3Fix::new(x, y, z)
}

fn world() -> PhysicsWorld {
    PhysicsWorld::new(SolverConfig {
        gravity: v3(Fix128::ZERO, Fix128::from_int(-22), Fix128::ZERO),
        substeps: 2,
        ..SolverConfig::default()
    })
}

fn flat_ground(w: &mut PhysicsWorld) {
    let field = ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0));
    w.add_sdf_collider(
        SdfCollider::new_static(Box::new(field), Vec3Fix::ZERO, QuatFix::IDENTITY)
            .expect("a field without walls or with positive clearance"),
    )
    .expect("no body reads a walled collider beyond its clearance");
}

/// The plane through the origin with unit normal `(0.6, 0.8, 0)`
fn inclined_ground(w: &mut PhysicsWorld) {
    let field = ClosureSdf::new(|x, y, _| 0.6 * x + 0.8 * y, |_, _, _| (0.6, 0.8, 0.0));
    w.add_sdf_collider(
        SdfCollider::new_static(Box::new(field), Vec3Fix::ZERO, QuatFix::IDENTITY)
            .expect("a field without walls or with positive clearance"),
    )
    .expect("no body reads a walled collider beyond its clearance");
}

fn stone(w: &mut PhysicsWorld, pos: Vec3Fix) -> usize {
    let mut body = RigidBody::new(pos, Fix128::ONE);
    body.restitution = fr(22, 100);
    body.friction = fr(45, 100);
    body.linear_damping_rate = fr(8, 10);
    body.angular_damping_rate = Fix128::from_int(7);
    w.add_body_with_radius(body, fr(R.0, R.1))
}

fn body_states(w: &PhysicsWorld) -> Vec<u8> {
    let s = w.serialize_state();
    s[12..12 + w.bodies.len() * 208].to_vec()
}

fn run(w: &mut PhysicsWorld, frames: usize) {
    for _ in 0..frames {
        w.step(fr(1, 60)).expect("nothing in this scene is refused");
    }
}

/// The flat scene's world after its run
fn flat_scene() -> PhysicsWorld {
    let mut w = world();
    flat_ground(&mut w);
    for k in 0..8i64 {
        // two columns 0.3 m apart; the spheres of a column land on each other, each
        // released 0.6 m above the one before
        let x = if k % 2 == 0 { fr(-3, 20) } else { fr(3, 20) };
        let z = fr(k % 3 - 1, 50);
        stone(&mut w, v3(x, fr(1, 1) + fr(3 * (k / 2), 5), z));
    }
    run(&mut w, 240);
    w
}

/// The inclined scene's world after its run
fn inclined_scene() -> PhysicsWorld {
    let mut w = world();
    inclined_ground(&mut w);
    for k in 0..6i64 {
        stone(&mut w, v3(fr(k - 3, 2), fr(2, 1) + fr(k, 4), fr(k % 2, 10)));
    }
    run(&mut w, 240);
    w
}

fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[test]
fn sdf_collider_contacts_have_their_pinned_sha256() {
    let r = R.0 as f64 / R.1 as f64;
    let flat = flat_scene();
    // invariant: every sphere is on the ground or on another sphere, at rest, and none
    // went through the field (signed distance of the centre at least r minus 2 % of r)
    for (i, b) in flat.bodies.iter().enumerate() {
        let y = b.position.y.to_f64();
        let v = b.velocity.length().to_f64();
        println!("flat {i}: y {y:.6} |v| {v:.3e}");
        assert!(y >= r * 0.98, "flat: sphere {i} below the ground: y = {y}");
        assert!(
            v < 0.05,
            "flat: sphere {i} not at rest after 4 s: |v| = {v}"
        );
    }
    let inclined = inclined_scene();
    for (i, b) in inclined.bodies.iter().enumerate() {
        let (x, y) = (b.position.x.to_f64(), b.position.y.to_f64());
        let d = 0.6 * x + 0.8 * y;
        println!("inclined {i}: x {x:.6} y {y:.6} distance {d:.6}");
        assert!(
            d >= r * 0.98,
            "inclined: sphere {i} through the field: d = {d}"
        );
    }
    let mut h = Sha256::new();
    for w in [&flat, &inclined] {
        let s = body_states(w);
        println!("sdf collider scene: {}", sha(&s));
        h.update(&s);
    }
    let got: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    println!("sdf collider: {got}");
    assert_eq!(got, EXPECTED_SHA256);
}
