//! The conditions under which sleep skip parks a body, each asserted on the
//! work counters (`StageWork`).
//!
//! Parking does not change a result (`tests/sleep_skip.rs` compares twins
//! with the skip on and off), so a guard that parks too much or too little is
//! invisible to a result comparison: these tests read how many bodies a step
//! parked (`parked`), checked (`sleep_scanned`) and how the parked-body tree
//! changed (`tree_inserts` / `tree_removes`), from the rules in the docs of
//! `PhysicsWorld::set_sleep_skip` and `park_begin`:
//!
//! - nothing is parked with the skip off, with a broad-phase other than the BVH,
//!   when a zero velocity is not idle (`linear_threshold ≤ 0`), or while an SDF
//!   collider is attached to a body; turning the broad-phase away from the BVH
//!   empties the tree and counts each proxy it removes;
//! - a body in a joint or a distance constraint is not parked;
//! - a dynamic body is parked only when the rate the velocity derivation gives
//!   its unchanged rotation is below `angular_threshold`;
//! - a static body is parked (from its second step), keeps its proxy while
//!   its position, radius and (with a collider) rotation are unchanged, and
//!   is re-inserted when one of them changes;
//! - a body added to a world of parked bodies leaves their proxies in place.
//!
//! mutants: covers solver

use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use alice_physics_core::shape::Shape;
use alice_physics_core::sleeping::SleepState;
use alice_physics_core::solver::{Broadphase, DistanceConstraint};
use alice_physics_core::{
    BallJoint, Fix128, Joint, PhysicsConfig, PhysicsWorld, QuatFix, RigidBody, StageWork, Vec3Fix,
};

fn dt() -> Fix128 {
    Fix128::from_ratio(1, 60)
}

fn half() -> Fix128 {
    Fix128::from_ratio(1, 2)
}

/// `n` dynamic bodies of radius 1/2, 4 m apart on a line at `y = 0`, asleep at
/// rest, no gravity (nothing moves them).
fn sleeping_row(n: usize) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(PhysicsConfig {
        gravity: Vec3Fix::ZERO,
        ..PhysicsConfig::default()
    });
    for i in 0..n {
        w.add_body_with_radius(
            RigidBody::new_dynamic(Vec3Fix::from_int(4 * i as i64, 0, 0), Fix128::ONE),
            half(),
        );
        put_to_sleep(&mut w, i);
    }
    w
}

fn put_to_sleep(w: &mut PhysicsWorld, i: usize) {
    w.islands.sleep_data[i].state = SleepState::Sleeping;
    w.islands.sleep_data[i].idle_time = Fix128::from_int(100);
}

fn step(w: &mut PhysicsWorld) -> StageWork {
    w.step(dt()).expect("nothing in this scene is refused");
    w.stage_work()
}

/// Three steps: the first parks and fills the tree, the third is steady.
fn settle(w: &mut PhysicsWorld) -> StageWork {
    step(w);
    step(w);
    step(w)
}

/// The reference the refusals are measured against: the same row is parked
/// in full and keeps its proxies (inserted once, never removed).
#[test]
fn a_sleeping_row_is_parked_and_keeps_its_proxies() {
    let mut w = sleeping_row(6);
    let first = step(&mut w);
    assert_eq!((first.parked, first.tree_inserts), (6, 6));
    let s = settle(&mut w);
    assert_eq!(
        (s.parked, s.sleep_scanned, s.tree_inserts, s.tree_removes),
        (6, 6, 0, 0)
    );
}

#[test]
fn nothing_is_parked_with_the_skip_off() {
    let mut w = sleeping_row(6);
    w.set_sleep_skip(false);
    let s = settle(&mut w);
    assert_eq!((s.parked, s.sleep_scanned), (0, 0));
}

/// The hybrid broad-phase: nothing parked; switching to it from a parked row
/// empties the tree on the next step and counts the 6 proxies removed.
#[test]
fn nothing_is_parked_with_the_hybrid_broadphase() {
    let mut w = sleeping_row(6);
    w.set_broadphase(Broadphase::Hybrid);
    let s = settle(&mut w);
    assert_eq!((s.parked, s.sleep_scanned), (0, 0));

    let mut w = sleeping_row(6);
    settle(&mut w);
    w.set_broadphase(Broadphase::Hybrid);
    let s = step(&mut w);
    assert_eq!((s.parked, s.tree_removes), (0, 6));
    let s = step(&mut w);
    assert_eq!(s.tree_removes, 0, "the tree was emptied once");
}

/// `linear_threshold = 0`: a zero velocity is not below it, so no body can stay
/// asleep through the step and none is parked (the boundary `0 < 0`).
#[test]
fn nothing_is_parked_when_a_zero_velocity_is_not_idle() {
    let mut w = sleeping_row(6);
    w.islands.config.linear_threshold = Fix128::ZERO;
    let s = step(&mut w);
    assert_eq!((s.parked, s.sleep_scanned), (0, 0));
}

fn far_floor(body_index: usize) -> SdfCollider {
    SdfCollider::new_dynamic(
        Box::new(ClosureSdf::new(
            |_x, y, _z| y + 50.0,
            |_x, _y, _z| (0.0, 1.0, 0.0),
        )),
        body_index,
    )
    .expect("a field without walls or with positive clearance")
}

/// An SDF collider carried by body 0 (or by the last body): no body is parked
/// while it is in the world (the collider moves with its body after the
/// parking check). A collider that names a body outside the world does not
/// move (`SdfCollider::new_dynamic`: such an index is left untouched) and
/// does not stop the parking.
#[test]
fn nothing_is_parked_while_an_sdf_collider_is_attached_to_a_body() {
    for carrier in [0, 5] {
        let mut w = sleeping_row(6);
        w.add_sdf_collider(far_floor(carrier))
            .expect("no body reads a walled collider beyond its clearance");
        let s = settle(&mut w);
        assert_eq!((s.parked, s.sleep_scanned), (0, 0), "carried by {carrier}");
    }
    let mut w = sleeping_row(6);
    w.add_sdf_collider(far_floor(6))
        .expect("no body reads a walled collider beyond its clearance");
    let s = settle(&mut w);
    assert_eq!(
        (s.parked, s.sleep_scanned),
        (6, 6),
        "a body index past the world"
    );
}

/// Bodies 1 and 2 in a ball joint, bodies 3 and 4 in a distance constraint:
/// only bodies 0 and 5 are parked.
#[test]
fn a_body_in_a_joint_or_a_distance_constraint_is_not_parked() {
    let mut w = sleeping_row(6);
    w.add_joint(Joint::Ball(BallJoint::new(
        1,
        2,
        Vec3Fix::from_int(2, 0, 0),
        Vec3Fix::from_int(-2, 0, 0),
    )));
    w.add_distance_constraint(DistanceConstraint {
        body_a: 3,
        body_b: 4,
        local_anchor_a: Vec3Fix::ZERO,
        local_anchor_b: Vec3Fix::ZERO,
        target_distance: Fix128::from_int(4),
        compliance: Fix128::ZERO,
        cached_lambda: Fix128::ZERO,
    });
    let s = step(&mut w);
    assert_eq!((s.parked, s.sleep_scanned), (2, 6));
}

/// `angular_threshold = 0`: the derived rate of the identity rotation is
/// exactly zero, which is not below 0, so the body is not parked.
#[test]
fn a_body_is_not_parked_when_its_spin_is_not_below_the_threshold() {
    let mut w = sleeping_row(3);
    w.islands.config.angular_threshold = Fix128::ZERO;
    let s = step(&mut w);
    assert_eq!((s.parked, s.sleep_scanned), (0, 3));
}

/// A static body with a radius: parked, its proxy inserted once and kept.
/// Moving it, or giving it another radius, re-inserts it (1 remove, 1 insert);
/// turning it re-inserts it only when it carries a collider (a sphere's cube
/// does not turn).
#[test]
fn a_static_body_is_parked_and_reinserted_only_when_its_box_changes() {
    let build = |shaped: bool| {
        let mut w = PhysicsWorld::new(PhysicsConfig {
            gravity: Vec3Fix::ZERO,
            ..PhysicsConfig::default()
        });
        w.add_body_with_radius(RigidBody::new_static(Vec3Fix::ZERO), half());
        if shaped {
            assert!(w.set_body_shape(
                0,
                &Shape::Box {
                    half_extents: Vec3Fix::new(
                        Fix128::from_ratio(1, 2),
                        Fix128::from_ratio(1, 4),
                        Fix128::from_ratio(1, 8),
                    ),
                },
            ));
        }
        w
    };
    let turn = QuatFix::new(
        Fix128::ZERO,
        Fix128::from_ratio(3, 5),
        Fix128::ZERO,
        Fix128::from_ratio(4, 5),
    );

    for shaped in [false, true] {
        let mut w = build(shaped);
        // a static body is put to sleep by its first step; it is parked from
        // the second on
        let first = step(&mut w);
        assert_eq!(
            (first.parked, first.sleep_scanned),
            (0, 1),
            "shaped {shaped}"
        );
        let second = step(&mut w);
        assert_eq!(
            (second.parked, second.tree_inserts),
            (1, 1),
            "shaped {shaped}"
        );
        let s = settle(&mut w);
        assert_eq!(
            (s.parked, s.tree_inserts, s.tree_removes),
            (1, 0, 0),
            "shaped {shaped}: kept"
        );

        w.bodies[0].position = Vec3Fix::from_int(1, 0, 0);
        let s = step(&mut w);
        assert_eq!(
            (s.parked, s.tree_inserts, s.tree_removes),
            (1, 1, 1),
            "shaped {shaped}: moved"
        );
        let s = step(&mut w);
        assert_eq!((s.tree_inserts, s.tree_removes), (0, 0), "shaped {shaped}");

        w.bodies[0].rotation = turn;
        let s = step(&mut w);
        let re = u64::from(shaped);
        assert_eq!(
            (s.parked, s.tree_inserts, s.tree_removes),
            (1, re, re),
            "shaped {shaped}: turned"
        );
    }

    let mut w = build(false);
    settle(&mut w);
    w.set_body_collision_radius(0, Fix128::ONE);
    let s = step(&mut w);
    assert_eq!(
        (s.parked, s.tree_inserts, s.tree_removes),
        (1, 1, 1),
        "radius changed"
    );
}

/// A body added far from a parked row: the row stays parked with its proxies
/// (nothing removed or re-inserted), and the new awake body is not parked.
#[test]
fn adding_a_body_leaves_the_parked_proxies_in_place() {
    let mut w = sleeping_row(6);
    settle(&mut w);
    w.add_body_with_radius(
        RigidBody::new_dynamic(Vec3Fix::from_int(0, 100, 0), Fix128::ONE),
        half(),
    );
    let s = step(&mut w);
    assert_eq!(
        (s.parked, s.sleep_scanned, s.tree_inserts, s.tree_removes),
        (6, 7, 0, 0)
    );
}

/// A distance constraint that names a body past the world (index 4 in a world
/// of 4) is passed over by the parking check, as every index past the world is
/// (the joint loop's twin is pinned by `tests/audit_dangling_joint.rs`): the
/// step runs into it where the constraint is solved, after the substep has
/// moved the awake body, and the world is faulted there.
#[test]
fn a_distance_constraint_past_the_world_is_passed_over_by_the_parking_check() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    let mut w = sleeping_row(3);
    let mut b = RigidBody::new_dynamic(Vec3Fix::from_int(0, 100, 0), Fix128::ONE);
    b.velocity = Vec3Fix::from_int(0, -1, 0);
    w.add_body_with_radius(b, half());
    w.add_distance_constraint(DistanceConstraint {
        body_a: 0,
        body_b: 4,
        local_anchor_a: Vec3Fix::ZERO,
        local_anchor_b: Vec3Fix::ZERO,
        target_distance: Fix128::ONE,
        compliance: Fix128::ZERO,
        cached_lambda: Fix128::ZERO,
    });
    let start = w.bodies[3].position;
    let caught = catch_unwind(AssertUnwindSafe(|| w.step(dt())));
    assert!(
        !matches!(caught, Ok(Ok(()))),
        "the dangling constraint is reached in the step"
    );
    assert!(w.fault().is_some(), "the world is faulted");
    assert!(
        w.bodies[3].position.y < start.y,
        "the awake body had moved: the fault came from the constraint solve, not the parking check"
    );
}

/// A rotation times its own conjugate has a vector part of exactly zero: each
/// component is `w·(−x) + x·w + y·(−z) − z·(−y)`, the product is odd and
/// commutative (`tests/fix128_product_rounding.rs`) and the addition exact, so
/// the terms cancel in pairs. The angular velocity the velocity derivation
/// gives an unchanged rotation is then zero whatever the substep width, which
/// is why park_check's comparison does not depend on `1 / h`.
#[test]
fn a_rotation_times_its_conjugate_has_an_exactly_zero_vector_part() {
    let mut seen = 0;
    for a in 1..8i64 {
        for b in 1..8i64 {
            for c in -3..4i64 {
                let q = QuatFix::new(
                    Fix128::from_ratio(a, 7),
                    Fix128::from_ratio(b, 11),
                    Fix128::from_ratio(c, 13),
                    Fix128::from_ratio(5, 9),
                )
                .normalize();
                let d = q.mul(q.conjugate());
                assert_eq!(
                    (d.x, d.y, d.z),
                    (Fix128::ZERO, Fix128::ZERO, Fix128::ZERO),
                    "{q:?}"
                );
                seen += 1;
            }
        }
    }
    assert_eq!(seen, 343);
}
