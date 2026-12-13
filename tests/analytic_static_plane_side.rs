//! A static plane is two-sided, and the side a body is met on is the side its
//! contact began on: one substep of travel past the plane never flips it.
//!
//! MODEL. A plane `n · x = d` pushes a body out along `+n` when the body is in
//! front of it and along `−n` behind it. The side of a contact is taken when the
//! contact begins, from the body's centre at the start of that substep (before
//! the positions are integrated), and kept while the contact persists (it ends
//! when the body is detected clear of the plane, its speculative margin
//! included). A new contact after that takes its side again.
//!
//! Why: the positions are integrated before the contacts are detected, so a body
//! whose centre moves more than its half thickness along `n` in one substep has
//! its centre behind the plane when it is detected. Read from that pose the side
//! is the far one, and the push-out drives the body through. At rest under
//! gravity one substep moves a body `g h²`, so any body thinner than `2 g h²`
//! along `n` was flipped (`h = 0.1 s`, `g = 10`: 0.2 m).
//!
//! oracle: a body resting on the plane stays on it (its centre at its half
//! thickness, within `TOL`); a body that comes from either side ends on that side.
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::plane_collider::PlaneCollider;
use alice_physics_core::shape::Shape;
use alice_physics_core::solver::{PhysicsWorld, RigidBody, SolverConfig};
use alice_physics_core::static_collider::StaticCollider;

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}
fn v3(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(fx(x), fx(y), fx(z))
}

/// how far a body resting on the plane may sit off its half thickness: the
/// position solve leaves the overlap of one substep of gravity at most `g h²`
const G: f64 = 10.0;

fn world(gravity: f64, h: (i64, i64), substeps: usize) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(SolverConfig {
        gravity: v3(0.0, -gravity, 0.0),
        substeps,
        damping_rate: Fix128::ZERO,
        ..SolverConfig::default()
    });
    w.add_static_collider(StaticCollider::Plane(PlaneCollider::new(
        v3(0.0, 1.0, 0.0),
        Fix128::ZERO,
    )));
    let _ = h;
    w
}

fn flat_box(w: &mut PhysicsWorld, half_y: f64, y: f64) -> usize {
    w.add_shaped_body(
        &Shape::Box {
            half_extents: v3(0.45, half_y, 0.3),
        },
        fx(500.0),
        v3(0.0, y, 0.0),
    )
    .expect("box")
}

#[test]
fn bodies_resting_on_a_plane_stay_on_it_at_a_coarse_step() {
    let mut wrong = Vec::new();
    let mut compared = 0;
    let h = 0.1;
    // half thicknesses around g h² = 0.1 (a body thinner than 2 g h² = 0.2 was flipped)
    for half in [0.02, 0.06, 0.09, 0.1, 0.15, 0.3] {
        let mut w = world(G, (1, 10), 1);
        let b = flat_box(&mut w, half, half);
        let tol = G * h * h;
        let mut lowest = f64::INFINITY;
        for _ in 0..20 {
            w.step(fx(h)).expect("nothing in this scene is refused");
            lowest = lowest.min(w.bodies[b].position.y.to_f64());
        }
        compared += 1;
        let end = w.bodies[b].position.y.to_f64();
        if (end - half).abs() > tol || lowest < half - tol {
            wrong.push(format!(
                "half {half}: centre ends at {end:.6}, lowest {lowest:.6}, resting at {half} within {tol}"
            ));
        }
    }
    // a ball resting on the plane (the sphere path)
    let mut w = world(G, (1, 10), 1);
    let ball = w.add_body_with_radius(
        RigidBody::new_dynamic(v3(0.0, 0.04, 0.0), Fix128::ONE),
        fx(0.04),
    );
    for _ in 0..20 {
        w.step(fx(h)).expect("nothing in this scene is refused");
    }
    compared += 1;
    let end = w.bodies[ball].position.y.to_f64();
    if (end - 0.04).abs() > G * h * h {
        wrong.push(format!(
            "ball r 0.04: centre ends at {end:.6}, resting at 0.04"
        ));
    }
    assert_eq!(compared, 7);
    assert!(
        wrong.is_empty(),
        "{} of {compared}:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

#[test]
fn a_thin_body_that_crosses_the_plane_in_one_substep_ends_on_the_side_it_came_from() {
    let mut wrong = Vec::new();
    let mut compared = 0;
    let h = 0.1;
    for (half, speed) in [(0.02, 20.0), (0.02, 50.0), (0.06, 10.0)] {
        // from the front, far enough that it is clear of the plane at the start
        let mut w = world(G, (1, 10), 1);
        let b = flat_box(&mut w, half, 3.0 * speed * h);
        w.bodies[b].velocity = v3(0.0, -speed, 0.0);
        let mut lowest = f64::INFINITY;
        for _ in 0..30 {
            w.step(fx(h)).expect("nothing in this scene is refused");
            lowest = lowest.min(w.bodies[b].position.y.to_f64());
        }
        compared += 1;
        if lowest < 0.0 {
            wrong.push(format!(
                "half {half} at {speed} m/s from the front: its centre went to {lowest:.4}"
            ));
        }
        // from behind, without gravity: it is met on the back side and stays behind
        let mut w = world(0.0, (1, 10), 1);
        let b = flat_box(&mut w, half, -3.0 * speed * h);
        w.bodies[b].velocity = v3(0.0, speed, 0.0);
        let mut highest = f64::NEG_INFINITY;
        for _ in 0..30 {
            w.step(fx(h)).expect("nothing in this scene is refused");
            highest = highest.max(w.bodies[b].position.y.to_f64());
        }
        compared += 1;
        if highest > 0.0 {
            wrong.push(format!(
                "half {half} at {speed} m/s from behind: its centre went to {highest:.4}"
            ));
        }
    }
    assert_eq!(compared, 6);
    assert!(
        wrong.is_empty(),
        "{} of {compared}:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// The sides are part of the rollback state: a world restored from a state
/// saved while a thin body rests on the plane steps on as the world it was
/// saved from, and the state holds one side entry per (body, plane) in contact.
#[test]
fn the_plane_sides_are_in_the_rollback_state() {
    let h = 0.1;
    let build = || {
        let mut w = world(G, (1, 10), 1);
        flat_box(&mut w, 0.02, 0.02);
        w
    };
    let mut a = build();
    for _ in 0..5 {
        a.step(fx(h)).expect("nothing in this scene is refused");
    }
    let saved = a.serialize_state();
    let mut b = build();
    assert!(b.deserialize_state(&saved), "the saved state reads back");
    for _ in 0..10 {
        a.step(fx(h)).expect("nothing in this scene is refused");
        b.step(fx(h)).expect("nothing in this scene is refused");
    }
    assert_eq!(a.bodies[0].position, b.bodies[0].position);
    assert_eq!(a.serialize_state(), b.serialize_state());
    assert!(a.bodies[0].position.y.to_f64() > 0.0, "it rests in front");
    // a side flag other than 0 / 1 is refused: the last 17 bytes before the
    // impulses hold the one entry, its flag the last of them
    let entry_end = saved.len() - 4; // the impulse count u32 follows (0 under XPBD)
    assert_eq!(
        &saved[entry_end..],
        &0u32.to_le_bytes(),
        "no impulses under the default backend"
    );
    assert_eq!(saved[entry_end - 1], 1, "front");
    let mut bad = saved.clone();
    bad[entry_end - 1] = 2;
    assert!(
        !build().deserialize_state(&bad),
        "a side flag of 2 is refused"
    );
}

/// The stored side decides: a box under gravity pointing up rests against the
/// plane on its back side; in the saved state its centre is put a little in
/// front of the plane (its contact still persists, the overlap is less than
/// its half thickness). Stepped once from that state, the box is pushed back
/// behind the plane, as the stored side says, though its centre at the start of
/// the substep is in front. The same state with the stored side flipped to the
/// front ends in front. A restore that drops the sides, or re-derives them from
/// the start pose, ends in front for both and fails the first.
#[test]
fn the_stored_side_decides_the_next_substep() {
    let h = 0.1;
    let half = 0.06;
    // gravity points up, to the plane from below: the box rests on its back side
    let build = || {
        let mut w = world(-G, (1, 10), 1);
        flat_box(&mut w, half, -half);
        w
    };
    // 5 steps (0.5 s): in contact and still awake (a body at rest sleeps after 1 s)
    let mut w = build();
    for _ in 0..5 {
        w.step(fx(h)).expect("nothing in this scene is refused");
    }
    let y = w.bodies[0].position.y.to_f64();
    assert!(
        y < 0.0 && y > -half - 1e-6,
        "it rests against the back of the plane: {y}"
    );
    let mut saved = w.serialize_state();
    // body 0: position at [12..60), velocity at [60..108); y is [28..44)
    let put = |s: &mut [u8], at: usize, v: Fix128| {
        s[at..at + 8].copy_from_slice(&v.hi.to_le_bytes());
        s[at + 8..at + 16].copy_from_slice(&v.lo.to_le_bytes());
    };
    put(&mut saved, 28, fx(0.01));
    for k in 0..3 {
        put(&mut saved, 60 + 16 * k, Fix128::ZERO);
    }
    // the one side entry sits before the impulse count (0 under XPBD)
    let len = saved.len();
    assert_eq!(&saved[len - 4..], &0u32.to_le_bytes(), "no impulses");
    assert_eq!(
        &saved[len - 4 - 17 - 4..len - 4 - 17],
        &1u32.to_le_bytes(),
        "one side entry"
    );
    assert_eq!(saved[len - 5], 0, "stored on the back side");
    let mut back = build();
    assert!(back.deserialize_state(&saved));
    back.step(fx(h)).expect("nothing in this scene is refused");
    let yb = back.bodies[0].position.y.to_f64();
    let mut flipped = saved.clone();
    flipped[len - 5] = 1;
    let mut front = build();
    assert!(front.deserialize_state(&flipped));
    front.step(fx(h)).expect("nothing in this scene is refused");
    let yf = front.bodies[0].position.y.to_f64();
    assert!(
        yb < 0.0,
        "stored back: the centre ends at {yb}, behind the plane"
    );
    assert!(
        yf > 0.0,
        "stored front: the centre ends at {yf}, in front of the plane"
    );
}
