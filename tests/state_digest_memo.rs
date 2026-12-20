//! `PhysicsWorld::state_digest` keeps the last input and its digest: a change
//! made straight through a public field, never through a method, must still give
//! the digest of the new state, the one a world built in that state gives.

use alice_physics_core::joint::{BallJoint, Joint};
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::solver::{PhysicsWorld, RigidBody, SolverConfig};
use sha2::{Digest as _, Sha256};

fn world() -> PhysicsWorld {
    let mut w = PhysicsWorld::new(SolverConfig::default());
    w.add_body(RigidBody::new_dynamic(
        Vec3Fix::from_f32(0.0, 5.0, 0.0),
        Fix128::ONE,
    ));
    w.add_body(RigidBody::new_dynamic(
        Vec3Fix::from_f32(2.0, 5.0, 0.0),
        Fix128::ONE,
    ));
    w
}

/// The digest by its definition, with no memo: SHA-256(domain ‖ snapshot)
fn by_definition(w: &PhysicsWorld) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(PhysicsWorld::STATE_DIGEST_DOMAIN);
    h.update(w.snapshot_world());
    h.finalize().into()
}

#[test]
fn public_field_position_write_reaches_the_digest() {
    let mut w = world();
    let before = w.state_digest();
    assert_eq!(before, by_definition(&w));
    let touching = Vec3Fix::from_f32(0.0, 1.0, 0.0);
    w.bodies[0].position = touching;
    w.bodies[0].velocity = Vec3Fix::ZERO;
    let after = w.state_digest();
    assert_ne!(after, before, "a stale digest after a public-field write");
    let mut fresh = world();
    fresh.bodies[0].position = touching;
    fresh.bodies[0].velocity = Vec3Fix::ZERO;
    assert_eq!(after, fresh.state_digest());
    assert_eq!(after, by_definition(&w));
}

#[test]
fn public_field_joint_push_reaches_the_digest() {
    let mut w = world();
    let before = w.state_digest();
    let ball = || Joint::Ball(BallJoint::new(0, 1, Vec3Fix::ZERO, Vec3Fix::ZERO));
    w.joints.push(ball());
    let after = w.state_digest();
    assert_ne!(
        after, before,
        "a stale digest after a joint pushed on the public field"
    );
    let mut fresh = world();
    fresh.joints.push(ball());
    assert_eq!(after, fresh.state_digest());
    assert_eq!(after, by_definition(&w));
}

/// The memo is per world: two worlds in different states never share it, and a
/// world returned to an earlier state gives that state's digest again
#[test]
fn back_to_an_earlier_state_gives_its_digest() {
    let mut w = world();
    let a = w.state_digest();
    let start = w.bodies[1].position;
    w.bodies[1].position = Vec3Fix::from_f32(9.0, 9.0, 9.0);
    let b = w.state_digest();
    assert_ne!(a, b);
    w.bodies[1].position = start;
    assert_eq!(w.state_digest(), a);
    let other = world();
    assert_eq!(other.state_digest(), a);
}
