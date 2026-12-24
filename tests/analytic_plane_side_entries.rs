//! The sides a world holds for its plane contacts go with the right body and plane.
//!
//! MODEL. A static plane is two-sided. A world keeps one side per (body, plane) in
//! contact, taken when the contact begins and held while it persists. Removing a body
//! moves the last body into its slot, removing a static collider shifts the later ones
//! down by one, and a body moved from outside the step loses its own contact points:
//! in each case every other side stays, under its new index.
//!
//! oracle: the sides expected are the signs of `n · x - d` of the scene, written here
//! from the positions and the planes; they are read back from the end
//! of the bytes `serialize_state` writes (count `u32`, then body `u64`, collider `u64`, front `u8` per
//! entry, in front of the impulse count, which is 0 under the default backend).
//!
//! mutants: covers solver
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::plane_collider::PlaneCollider;
use alice_physics_core::shape::Shape;
use alice_physics_core::solver::{PhysicsWorld, RigidBody, SolverConfig};
use alice_physics_core::static_collider::StaticCollider;

const FRONT: u8 = 1;
const BACK: u8 = 0;
/// bytes of one side entry: body `u64`, collider `u64`, front `u8`
const ENTRY: usize = 17;

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}
fn v3(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(fx(x), fx(y), fx(z))
}

fn world(gravity_y: f64) -> PhysicsWorld {
    PhysicsWorld::new(SolverConfig {
        gravity: v3(0.0, gravity_y, 0.0),
        substeps: 1,
        damping_rate: Fix128::ZERO,
        ..SolverConfig::default()
    })
}

fn plane(w: &mut PhysicsWorld, normal: Vec3Fix, offset: f64) -> usize {
    w.add_static_collider(StaticCollider::Plane(PlaneCollider::new(
        normal,
        fx(offset),
    )))
}

fn ball(w: &mut PhysicsWorld, at: Vec3Fix) -> usize {
    w.add_body_with_radius(RigidBody::new_dynamic(at, Fix128::ONE), fx(0.5))
}

/// Where the side section starts in `state`, when it holds `n` entries
fn section(state: &[u8], n: usize) -> usize {
    let end = state.len() - 4;
    assert_eq!(&state[end..], &0u32.to_le_bytes(), "no impulses");
    let start = end - n * ENTRY;
    let count = u32::try_from(n).expect("a few entries");
    assert_eq!(&state[start - 4..start], &count.to_le_bytes(), "{n} sides");
    start
}

/// The `n` side entries of the world, `(body, plane, side)`
fn sides(w: &PhysicsWorld, n: usize) -> Vec<(u64, u64, u8)> {
    let state = w.serialize_state();
    let start = section(&state, n);
    let word = |at: usize| u64::from_le_bytes(state[at..at + 8].try_into().expect("8 bytes"));
    (0..n)
        .map(|k| start + k * ENTRY)
        .map(|at| (word(at), word(at + 8), state[at + 16]))
        .collect()
}

/// Three balls overlapping the plane `y = 0`, their centres at y = 0.2, -0.2, 0.3:
/// front, back, front.
fn three_balls() -> PhysicsWorld {
    let mut w = world(0.0);
    plane(&mut w, v3(0.0, 1.0, 0.0), 0.0);
    for (x, y) in [(0.0, 0.2), (5.0, -0.2), (10.0, 0.3)] {
        ball(&mut w, v3(x, y, 0.0));
    }
    w.step(fx(0.1)).expect("nothing in this scene is refused");
    assert_eq!(sides(&w, 3), [(0, 0, FRONT), (1, 0, BACK), (2, 0, FRONT)]);
    w
}

#[test]
fn removing_a_body_keeps_the_sides_of_the_others() {
    // the last body (front) takes slot 1; body 0 is not touched
    let mut w = three_balls();
    assert!(w.remove_body(1).is_some());
    assert_eq!(sides(&w, 2), [(0, 0, FRONT), (1, 0, FRONT)]);
    // the last body (front) takes slot 0; body 1 (back) is not touched
    let mut w = three_balls();
    assert!(w.remove_body(0).is_some());
    assert_eq!(sides(&w, 2), [(0, 0, FRONT), (1, 0, BACK)]);
    // the last body itself goes
    let mut w = three_balls();
    assert!(w.remove_body(2).is_some());
    assert_eq!(sides(&w, 2), [(0, 0, FRONT), (1, 0, BACK)]);
}

/// One ball of radius 1/2 at (0.2, 0.2, -0.2) overlapping four planes:
/// `x = 0` front, `y = 0` front, `z = 0` back, `x = 0.3` back.
fn ball_in_four_planes() -> PhysicsWorld {
    let mut w = world(0.0);
    plane(&mut w, v3(1.0, 0.0, 0.0), 0.0);
    plane(&mut w, v3(0.0, 1.0, 0.0), 0.0);
    plane(&mut w, v3(0.0, 0.0, 1.0), 0.0);
    plane(&mut w, v3(1.0, 0.0, 0.0), 0.3);
    ball(&mut w, v3(0.2, 0.2, -0.2));
    w.step(fx(0.1)).expect("nothing in this scene is refused");
    assert_eq!(
        sides(&w, 4),
        [(0, 0, FRONT), (0, 1, FRONT), (0, 2, BACK), (0, 3, BACK)]
    );
    w
}

#[test]
fn removing_a_plane_shifts_the_sides_of_the_later_ones() {
    let mut compared = 0;
    for (removed, expected) in [
        (0, [(0, 0, FRONT), (0, 1, BACK), (0, 2, BACK)]),
        (1, [(0, 0, FRONT), (0, 1, BACK), (0, 2, BACK)]),
        (2, [(0, 0, FRONT), (0, 1, FRONT), (0, 2, BACK)]),
        (3, [(0, 0, FRONT), (0, 1, FRONT), (0, 2, BACK)]),
    ] {
        let mut w = ball_in_four_planes();
        assert!(w.remove_static_collider(removed).is_some());
        assert_eq!(sides(&w, 3), expected, "plane {removed} removed");
        compared += 1;
    }
    assert_eq!(compared, 4);
    // an index past the end removes nothing and moves no side
    let mut w = ball_in_four_planes();
    let before = sides(&w, 4);
    assert!(w.remove_static_collider(4).is_none());
    assert_eq!(sides(&w, 4), before);
}

/// A state whose side names a body or a plane the world does not have is refused,
/// each on its own (the other index and the flag stay valid).
#[test]
fn a_side_of_a_missing_body_or_of_a_missing_plane_is_refused() {
    let w = three_balls();
    let state = w.serialize_state();
    assert!(three_balls().deserialize_state(&state), "the state itself");
    // the last entry, so that the entries stay in ascending order
    let at = section(&state, 3) + 2 * ENTRY;
    let with = |offset: usize, index: u64| {
        let mut s = state.clone();
        s[offset..offset + 8].copy_from_slice(&index.to_le_bytes());
        s
    };
    assert!(
        !three_balls().deserialize_state(&with(at, 3)),
        "body 3 of 0..3"
    );
    assert!(
        !three_balls().deserialize_state(&with(at + 8, 1)),
        "plane 1 of 0..1"
    );
}

/// The header of a state is 12 bytes (magic 4, version `u16`, reserved 2, body count 4):
/// the header alone tells the version, one byte less does not.
#[test]
fn the_header_alone_tells_the_version() {
    let state = three_balls().serialize_state();
    let version = u32::from(u16::from_le_bytes([state[4], state[5]]));
    assert!(version > 0);
    assert_eq!(
        PhysicsWorld::state_version(&state[..12]).map(u32::from),
        Some(version)
    );
    assert_eq!(PhysicsWorld::state_version(&state[..11]), None);
}

const HALF: f64 = 0.06;
const H: f64 = 0.1;

/// `n` flat boxes held by gravity against the back of the plane `y = 0`, 5 m apart
fn boxes_under_the_plane(n: usize) -> PhysicsWorld {
    let mut w = world(10.0);
    plane(&mut w, v3(0.0, 1.0, 0.0), 0.0);
    for k in 0..n {
        w.add_shaped_body(
            &Shape::Box {
                half_extents: v3(0.45, HALF, 0.3),
            },
            fx(500.0),
            v3(5.0 * k as f64, -HALF, 0.0),
        )
        .expect("box");
    }
    w
}

/// The world of `n` boxes in contact and awake, then every centre put 0.01 in front of
/// the plane at rest: its contact persists, so the stored side (back) still holds, while
/// a side taken again from the start position would be the front.
fn boxes_with_their_centres_across(n: usize) -> PhysicsWorld {
    let mut w = boxes_under_the_plane(n);
    for _ in 0..5 {
        w.step(fx(H)).expect("nothing in this scene is refused");
    }
    let back: Vec<_> = (0..n as u64).map(|b| (b, 0, BACK)).collect();
    assert_eq!(sides(&w, n), back);
    let mut state = w.serialize_state();
    // a body is 208 bytes from byte 12 on: position 48, velocity 48, ...
    let mut put = |at: usize, v: Fix128| {
        state[at..at + 8].copy_from_slice(&v.hi.to_le_bytes());
        state[at + 8..at + 16].copy_from_slice(&v.lo.to_le_bytes());
    };
    for b in 0..n {
        put(12 + 208 * b + 16, fx(0.01));
        for axis in 0..3 {
            put(12 + 208 * b + 48 + 16 * axis, Fix128::ZERO);
        }
    }
    let mut across = boxes_under_the_plane(n);
    assert!(across.deserialize_state(&state), "the state reads back");
    for b in &across.bodies {
        assert_eq!(b.position.y, fx(0.01));
    }
    across
}

#[test]
fn every_body_keeps_its_held_side_while_its_contact_persists() {
    let mut w = boxes_with_their_centres_across(3);
    w.step(fx(H)).expect("nothing in this scene is refused");
    assert_eq!(sides(&w, 3), [(0, 0, BACK), (1, 0, BACK), (2, 0, BACK)]);
    for (k, b) in w.bodies.iter().enumerate() {
        let y = b.position.y.to_f64();
        assert!(y < 0.0, "box {k} ends at {y}, not behind the plane");
    }
}

/// A body moved from outside the step takes its side again; the others keep theirs.
#[test]
fn moving_one_body_from_outside_leaves_the_sides_of_the_others() {
    let mut w = boxes_with_their_centres_across(3);
    // the middle box is put across the plane (its centre in front) and slid along it
    w.bodies[1].set_position(v3(6.0, 0.02, 0.0));
    w.step(fx(H)).expect("nothing in this scene is refused");
    assert_eq!(sides(&w, 3), [(0, 0, BACK), (1, 0, FRONT), (2, 0, BACK)]);
    let y: Vec<f64> = w.bodies.iter().map(|b| b.position.y.to_f64()).collect();
    assert!(
        y[0] < 0.0 && y[1] > 0.0 && y[2] < 0.0,
        "the boxes end at {y:?}: behind, in front, behind"
    );
}

/// Without speculative contacts "a contact exists only while two shapes overlap at
/// detection" (`SolverConfig::speculative_contacts`), and an overlapping point has
/// `depth > 0`: a ball whose centre is exactly one radius from the plane has depth 0.
#[test]
fn a_ball_exactly_one_radius_from_a_plane_is_not_in_contact() {
    let ulp = Fix128::from_raw(0, 1);
    let mut compared = 0;
    for side in [Fix128::ONE, -Fix128::ONE] {
        for (inside, contacts) in [(Fix128::ZERO, 0), (ulp, 1)] {
            let mut w = PhysicsWorld::new(SolverConfig {
                gravity: Vec3Fix::ZERO,
                substeps: 1,
                speculative_contacts: false,
                ..SolverConfig::default()
            });
            plane(&mut w, v3(0.0, 1.0, 0.0), 0.0);
            let y = side * (fx(0.5) - inside);
            ball(&mut w, Vec3Fix::new(Fix128::ZERO, y, Fix128::ZERO));
            w.step(fx(H)).expect("nothing in this scene is refused");
            assert_eq!(
                w.contact_constraints.len(),
                contacts,
                "side {side:?}, {inside:?} inside"
            );
            compared += 1;
        }
    }
    assert_eq!(compared, 4);
}
