//! A world restored from a snapshot steps on exactly like the world the snapshot
//! was taken from, with static planes, on both solver backends.
//!
//! MODEL. The side a new plane contact takes is read from the body's centre at
//! the start of the substep that detects it. That centre is the step's own
//! state, so the state a later step depends on is the snapshot plus nothing:
//! a world that stepped before (a rollback reusing its world, a world that ran
//! the other backend) and a fresh world restored from the same snapshot reach
//! the same bits.
//!
//! oracle: twin worlds, one fresh and one that ran its own history first (a body
//! behind the plane), both restored from one snapshot of a box sinking into the
//! plane from the front, step the same frames; their snapshots are equal byte
//! for byte, and the box ends in front of the plane.
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::plane_collider::PlaneCollider;
use alice_physics_core::shape::Shape;
use alice_physics_core::solver::{PhysicsWorld, SolverBackend, SolverConfig};
use alice_physics_core::static_collider::StaticCollider;

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}
fn v3(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(fx(x), fx(y), fx(z))
}

/// a box on the plane `y = 0`, its centre at `y`
fn world(backend: SolverBackend, y: f64) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(SolverConfig {
        gravity: v3(0.0, -10.0, 0.0),
        substeps: 1,
        solver_backend: backend,
        ..SolverConfig::default()
    });
    w.add_static_collider(StaticCollider::Plane(PlaneCollider::new(
        v3(0.0, 1.0, 0.0),
        Fix128::ZERO,
    )));
    w.add_shaped_body(
        &Shape::Box {
            half_extents: v3(0.45, 0.1, 0.3),
        },
        fx(500.0),
        v3(0.0, y, 0.0),
    )
    .expect("box");
    w
}

const BACKENDS: [SolverBackend; 2] = [SolverBackend::Xpbd, SolverBackend::Tgs];
const FRAMES: usize = 10;

/// `(fresh restored, used restored)` after `FRAMES` frames of `backend`, both
/// restored from the snapshot of a box whose centre is 0.05 above the plane
/// (half its thickness inside); the used world first ran `history` with its box
/// 2 m behind the plane
fn twins(backend: SolverBackend, history: SolverBackend) -> (PhysicsWorld, PhysicsWorld) {
    let snapshot = world(backend, 0.05).serialize_state();
    let mut fresh = world(backend, 0.05);
    assert!(fresh.deserialize_state(&snapshot), "fresh restore");
    let mut used = world(history, -2.0);
    for _ in 0..3 {
        used.step(fx(0.1))
            .expect("nothing in this scene is refused");
    }
    used.config.solver_backend = backend;
    assert!(used.deserialize_state(&snapshot), "used restore");
    for _ in 0..FRAMES {
        fresh
            .step(fx(0.1))
            .expect("nothing in this scene is refused");
        used.step(fx(0.1))
            .expect("nothing in this scene is refused");
    }
    (fresh, used)
}

#[test]
fn a_restored_world_steps_like_a_fresh_one_on_a_plane_on_both_backends() {
    let mut wrong = Vec::new();
    let mut compared = 0;
    for backend in BACKENDS {
        for history in BACKENDS {
            let (fresh, used) = twins(backend, history);
            compared += 1;
            let (a, b) = (fresh.serialize_state(), used.serialize_state());
            let (ya, yb) = (
                fresh.bodies[0].position.y.to_f64(),
                used.bodies[0].position.y.to_f64(),
            );
            if a != b || ya <= 0.0 || yb <= 0.0 {
                wrong.push(format!(
                    "{backend:?} after {history:?}: snapshots equal {}, fresh y {ya:.4}, used y {yb:.4}",
                    a == b
                ));
            }
        }
    }
    assert_eq!(compared, 4);
    assert!(wrong.is_empty(), "restored worlds diverge: {wrong:#?}");
}

/// A body that takes the slot of a removed one (`remove_body` swaps the last
/// body into the gap) meets the plane on its own side, not on the side of the
/// body that held the slot before.
///
/// oracle: two boxes, the first 2 m behind the plane, the second high above;
/// the world steps, the first is removed, and the second (now in slot 0) is put
/// half inside the plane from the front and steps on: it ends in front.
#[test]
fn a_body_moved_into_a_removed_slot_meets_the_plane_on_its_own_side() {
    let mut wrong = Vec::new();
    let mut compared = 0;
    for history in BACKENDS {
        for backend in BACKENDS {
            let mut w = world(history, -2.0);
            w.add_shaped_body(
                &Shape::Box {
                    half_extents: v3(0.45, 0.1, 0.3),
                },
                fx(500.0),
                v3(0.0, 5.0, 0.0),
            )
            .expect("box");
            w.step(fx(0.1)).expect("nothing in this scene is refused");
            assert!(w.remove_body(0).is_some(), "remove");
            w.config.solver_backend = backend;
            w.bodies[0].position = v3(0.0, 0.05, 0.0);
            w.bodies[0].prev_position = v3(0.0, 0.05, 0.0);
            w.bodies[0].velocity = Vec3Fix::ZERO;
            for _ in 0..FRAMES {
                w.step(fx(0.1)).expect("nothing in this scene is refused");
            }
            compared += 1;
            let y = w.bodies[0].position.y.to_f64();
            if y <= 0.0 {
                wrong.push(format!("{backend:?} after {history:?}: y {y:.4}"));
            }
        }
    }
    assert_eq!(compared, 4);
    assert!(wrong.is_empty(), "the moved body went through: {wrong:#?}");
}

/// A body put through the plane between steps by a pose setter (no restore, no
/// removal) meets it on the side it was put on.
///
/// oracle: a box behind the plane steps, is put half inside the plane from the
/// front (position, previous position and velocity written between steps), and
/// steps on: it ends in front.
#[test]
fn a_body_put_across_the_plane_between_steps_meets_it_where_it_was_put() {
    let mut wrong = Vec::new();
    let mut compared = 0;
    for history in BACKENDS {
        for backend in BACKENDS {
            let mut w = world(history, -2.0);
            w.step(fx(0.1)).expect("nothing in this scene is refused");
            w.config.solver_backend = backend;
            w.bodies[0].position = v3(0.0, 0.05, 0.0);
            w.bodies[0].prev_position = v3(0.0, 0.05, 0.0);
            w.bodies[0].velocity = Vec3Fix::ZERO;
            for _ in 0..FRAMES {
                w.step(fx(0.1)).expect("nothing in this scene is refused");
            }
            compared += 1;
            let y = w.bodies[0].position.y.to_f64();
            if y <= 0.0 {
                wrong.push(format!("{backend:?} after {history:?}: y {y:.4}"));
            }
        }
    }
    assert_eq!(compared, 4);
    assert!(wrong.is_empty(), "the moved body went through: {wrong:#?}");
}
