//! Oracle: a body falls asleep after an idle **time**, not after an idle step
//! count.
//!
//! # What is measured
//!
//! Before this rule, `SleepConfig::frames_to_sleep` (default 60, "1 second at
//! 60fps") was compared with a count of idle steps, whatever `dt` was. A
//! simulation stepped at `dt = 1/3000 s` therefore put an idle body to sleep after
//! 0.02 s, fifty times too early, and one stepped at `dt = 1/6 s` after 10 s. The closed form
//! of the intended behaviour is that a body idle from `t = 0` sleeps at the
//! first step whose elapsed time `Σ dt` reaches 1 s, and no earlier.
//!
//! The rule: a body sleeps at the first step whose accumulated idle time
//! reaches `SleepConfig::time_to_sleep` within half a step
//! (`idle + dt / 2 >= time_to_sleep`), so at `dt = 1/60` the default 1 s is
//! still exactly 60 steps (the control), at `dt = 1/3000` it is 3000 and at
//! `dt = 1/6` it is 6; a sequence of mixed steps sleeps when their sum reaches
//! 1 s, wherever the step boundaries fall.
//!
//! Author: Moroya Sakamoto

use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::sleeping::{IslandManager, SleepConfig};
use alice_physics_core::solver::{PhysicsWorld, RigidBody, SolverConfig};
use alice_physics_core::static_collider::StaticCollider;
use alice_physics_core::PlaneCollider;
use sha2::{Digest as _, Sha256};

/// A world with one idle body (no gravity, zero velocity) stepped at `dt`:
/// the first step after which it is asleep (1-based), or `None` within `max`.
fn steps_until_asleep(dt: Fix128, max: usize) -> Option<usize> {
    let mut w = PhysicsWorld::new(SolverConfig {
        gravity: Vec3Fix::ZERO,
        ..SolverConfig::default()
    });
    let i = w.add_body_with_radius(
        RigidBody::new_dynamic(Vec3Fix::ZERO, Fix128::ONE),
        Fix128::ONE,
    );
    for n in 1..=max {
        w.step(dt).expect("nothing in this scene is refused");
        if w.is_sleeping(i) {
            return Some(n);
        }
    }
    None
}

/// Control: at `dt = 1/60` the default (60 frames) is 1 s either way.
#[test]
fn at_one_sixtieth_an_idle_body_sleeps_after_sixty_steps() {
    assert_eq!(steps_until_asleep(Fix128::from_ratio(1, 60), 200), Some(60));
}

/// An idle body sleeps when its idle time reaches 1 s: 3000 steps at
/// `dt = 1/3000`, 6 steps at `dt = 1/6`; never after 60 steps of 1/3000 s
/// (0.02 s) nor before 6 steps of 1/6 s.
#[test]
fn an_idle_body_sleeps_after_one_second_whatever_the_step() {
    let fine = steps_until_asleep(Fix128::from_ratio(1, 3000), 4000);
    assert_eq!(fine, Some(3000), "dt = 1/3000: want asleep at 1 s");
    let coarse = steps_until_asleep(Fix128::from_ratio(1, 6), 100);
    assert_eq!(coarse, Some(6), "dt = 1/6: want asleep at 1 s");
}

/// Mixed steps: 30 steps of 1/60 s (0.5 s), then steps of 1/120 s; the body
/// sleeps at the step whose sum reaches 1 s within half a step: the 60th of
/// the fine ones (0.5 + 60/120 = 1 s), not the 59th (0.9917 + 0.0042 < 1).
#[test]
fn a_sequence_of_mixed_steps_sleeps_when_their_sum_reaches_one_second() {
    let mut w = PhysicsWorld::new(SolverConfig {
        gravity: Vec3Fix::ZERO,
        ..SolverConfig::default()
    });
    let i = w.add_body_with_radius(
        RigidBody::new_dynamic(Vec3Fix::ZERO, Fix128::ONE),
        Fix128::ONE,
    );
    for _ in 0..30 {
        w.step(Fix128::from_ratio(1, 60))
            .expect("nothing in this scene is refused");
    }
    assert!(!w.is_sleeping(i), "0.5 s idle: awake");
    let mut fine = 0;
    while !w.is_sleeping(i) {
        w.step(Fix128::from_ratio(1, 120))
            .expect("nothing in this scene is refused");
        fine += 1;
        assert!(fine <= 120, "never slept");
    }
    assert_eq!(fine, 60, "asleep when the sum of the steps reaches 1 s");
    // a step of 1/2 s after 0.7 s idle reaches 1 s within half a step: asleep
    let mut w = PhysicsWorld::new(SolverConfig {
        gravity: Vec3Fix::ZERO,
        ..SolverConfig::default()
    });
    let j = w.add_body_with_radius(
        RigidBody::new_dynamic(Vec3Fix::ZERO, Fix128::ONE),
        Fix128::ONE,
    );
    for _ in 0..42 {
        w.step(Fix128::from_ratio(1, 60))
            .expect("nothing in this scene is refused");
    }
    assert!(!w.is_sleeping(j), "0.7 s idle: awake");
    w.step(Fix128::from_ratio(1, 2))
        .expect("nothing in this scene is refused");
    assert!(
        w.is_sleeping(j),
        "0.7 + 0.5 s: asleep (1 s reached within half a step)"
    );
}

/// Closed form of the rule for a body idle from `t = 0` at a fixed step `p/q` s and a rule
/// `T = a/b` s: the first `k` with `k·dt + dt/2 >= T`, i.e. the smallest integer `k` with
/// `(2k + 1)·p·b >= 2·a·q`, computed here in integers, apart from the solver.
fn closed_form_steps(p: i64, q: i64, a: i64, b: i64) -> usize {
    let needed = 2 * a * q;
    let mut k = 0i64;
    while (2 * k + 1) * p * b < needed {
        k += 1;
    }
    usize::try_from(k).expect("positive")
}

fn steps_until_asleep_with(dt: Fix128, time_to_sleep: Fix128, max: usize) -> Option<usize> {
    let mut w = PhysicsWorld::new(SolverConfig {
        gravity: Vec3Fix::ZERO,
        ..SolverConfig::default()
    });
    w.set_sleep_config(SleepConfig {
        time_to_sleep,
        ..SleepConfig::default()
    });
    let i = w.add_body_with_radius(
        RigidBody::new_dynamic(Vec3Fix::ZERO, Fix128::ONE),
        Fix128::ONE,
    );
    for n in 1..=max {
        w.step(dt).expect("nothing in this scene is refused");
        if w.is_sleeping(i) {
            return Some(n);
        }
    }
    None
}

/// oracle: at ordinary and odd steps (1/120, 1/30, 1/64, 1/70, 3/10, 1/60 s) and for two
/// rules (1 s and 1/2 s) the body sleeps at exactly the closed-form step, not one earlier.
#[test]
fn the_sleep_step_is_the_closed_form_at_every_step_size() {
    for (p, q) in [(1i64, 120i64), (1, 30), (1, 64), (1, 70), (3, 10), (1, 60)] {
        for (a, b) in [(1i64, 1i64), (1, 2)] {
            let want = closed_form_steps(p, q, a, b);
            let got = steps_until_asleep_with(
                Fix128::from_ratio(p, q),
                Fix128::from_ratio(a, b),
                want + 50,
            );
            assert_eq!(got, Some(want), "dt = {p}/{q} s, T = {a}/{b} s");
        }
    }
    // the closed form itself: 1/120 → 120, 1/30 → 30, 3/10 → 3 (0.9 + 0.15 >= 1);
    // for T = 1/2: 1/120 → 60, 3/10 → 2 (0.6 + 0.15 >= 0.5 while 0.3 + 0.15 < 0.5)
    assert_eq!(closed_form_steps(1, 120, 1, 1), 120);
    assert_eq!(closed_form_steps(1, 30, 1, 1), 30);
    assert_eq!(closed_form_steps(3, 10, 1, 1), 3);
    assert_eq!(closed_form_steps(1, 120, 1, 2), 60);
    assert_eq!(closed_form_steps(3, 10, 1, 2), 2);
}

/// SHA-256 of the pinned scene's body state (`pinned_state_bytes`, no blob format); every
/// CI target agrees. Pinned in `PHYSICS_SEMANTICS_PINS` as "sleep by time": it moves only
/// with the sleep rule or the solver, each an announced change.
const SLEEP_BY_TIME_SHA256: &str =
    "8dc7cac6e1349f31c707b9444ae2750ac1bd2766cb28e215e8d64c2be203f8e3";

/// The pinned scene: four spheres dropped on a plane at `dt = 1/30` s with a 1/2 s rule,
/// 400 steps (13.3 s): they land at different times and sleep at different steps.
fn pinned_scene() -> PhysicsWorld {
    let mut w = PhysicsWorld::new(SolverConfig::default());
    w.set_sleep_config(SleepConfig {
        time_to_sleep: Fix128::from_ratio(1, 2),
        ..SleepConfig::default()
    });
    w.add_static_collider(StaticCollider::Plane(PlaneCollider::new(
        Vec3Fix::new(Fix128::ZERO, Fix128::ONE, Fix128::ZERO),
        Fix128::ZERO,
    )));
    for k in 0..4i64 {
        let x = Fix128::from_int(3 * k);
        let y = Fix128::from_int(2 + 3 * k);
        w.add_body_with_radius(
            RigidBody::new_dynamic(Vec3Fix::new(x, y, Fix128::ZERO), Fix128::ONE),
            Fix128::ONE,
        );
    }
    for _ in 0..400 {
        w.step(Fix128::from_ratio(1, 30))
            .expect("nothing in this scene is refused");
    }
    w
}

/// The pinned scene's state as bytes independent of any blob format: per body position,
/// velocity, angular velocity, rotation (`Fix128` hi / lo little endian), the sleep state
/// (`u8`) and the idle time, in body order.
fn pinned_state_bytes(w: &PhysicsWorld) -> Vec<u8> {
    let mut out = Vec::new();
    let fix = |out: &mut Vec<u8>, f: Fix128| {
        out.extend_from_slice(&f.hi.to_le_bytes());
        out.extend_from_slice(&f.lo.to_le_bytes());
    };
    for (i, b) in w.bodies.iter().enumerate() {
        for v in [b.position, b.velocity, b.angular_velocity] {
            fix(&mut out, v.x);
            fix(&mut out, v.y);
            fix(&mut out, v.z);
        }
        for q in [b.rotation.x, b.rotation.y, b.rotation.z, b.rotation.w] {
            fix(&mut out, q);
        }
        out.push(u8::from(w.is_sleeping(i)));
        fix(&mut out, w.islands.sleep_data[i].idle_time);
    }
    out
}

/// golden (determinism): the pinned scene's bodies (positions, velocities, rotations, sleep
/// states and idle times, not a blob format) hash to the frozen value; all are asleep at the
/// end.
#[test]
fn sleep_by_time_scene_has_its_pinned_sha256() {
    let w = pinned_scene();
    assert!(
        (0..4).all(|i| w.is_sleeping(i)),
        "every sphere sleeps within 13 s"
    );
    let bytes = pinned_state_bytes(&w);
    assert_eq!(bytes.len(), 4 * (13 * 16 + 1 + 16));
    let hex: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    println!("sleep-by-time scene sha256 {hex}");
    assert_eq!(hex, SLEEP_BY_TIME_SHA256);
}

/// The state format moved to version 4 with the sleep rule (each body's sleep record is a
/// state byte and a `Fix128` idle time, 17 bytes, where version 3 held a state byte and a
/// `u32` idle step count, 5 bytes), to version 5 with the cloths and to version 6 with the
/// step memory (the previous poses, the contact points and the TGS impulses): a blob that says an
/// earlier version is refused, not read with the new layout, and the world it was offered
/// to is left as it was. The same blob with its version put back is read, so the refusal
/// is the version's.
#[test]
fn an_earlier_version_state_blob_is_refused_and_leaves_the_world_unchanged() {
    let mut w = pinned_scene();
    for _ in 0..30 {
        w.step(Fix128::from_ratio(1, 60))
            .expect("nothing in this scene is refused");
    }
    let current = w.serialize_state();
    assert_eq!(
        &current[4..6],
        &7u16.to_le_bytes(),
        "the current state version"
    );
    assert_eq!(PhysicsWorld::state_version(&current), Some(7));
    // a short or foreign header has no version
    assert_eq!(PhysicsWorld::state_version(&current[..11]), None);
    assert_eq!(PhysicsWorld::state_version(&[]), None);
    let mut foreign = current.clone();
    foreign[0] ^= 0xff;
    assert_eq!(PhysicsWorld::state_version(&foreign), None);
    for version in [3u16, 4, 5, 6] {
        let mut old = current.clone();
        old[4..6].copy_from_slice(&version.to_le_bytes());
        assert_eq!(PhysicsWorld::state_version(&old), Some(version));
        let mut target = pinned_scene();
        let before = target.serialize_state();
        assert!(
            !target.deserialize_state(&old),
            "a version {version} state blob was read"
        );
        assert_eq!(
            target.serialize_state(),
            before,
            "a refused blob changed the world"
        );
    }
    let mut old = current.clone();
    old[4..6].copy_from_slice(&4u16.to_le_bytes());
    let mut target = pinned_scene();
    let before = target.serialize_state();
    assert!(
        !target.deserialize_state(&old),
        "a version 3 state blob was read"
    );
    assert_eq!(
        target.serialize_state(),
        before,
        "a refused blob changed the world"
    );
    assert!(
        target.deserialize_state(&current),
        "the version 4 blob is read"
    );
    assert_eq!(target.serialize_state(), current);
}

/// oracle: free flight. A body at a constant speed far above the threshold never sleeps and
/// is at `v t` after `t = 2 s`, twice the default time to sleep: at 1e9 m/s, whose square the
/// number format holds, and at `2³²` m/s (its square is `2⁶⁴`, which wraps to 0) and 4e9 m/s
/// (its square wraps to a negative number).
#[test]
fn a_body_too_fast_to_square_its_speed_stays_awake() {
    for v in [1_000_000_000, 1 << 32, 4_000_000_000_i64] {
        let mut w = PhysicsWorld::new(SolverConfig {
            gravity: Vec3Fix::ZERO,
            ..SolverConfig::default()
        });
        let mut body = RigidBody::new_dynamic(Vec3Fix::ZERO, Fix128::ONE);
        body.velocity = Vec3Fix::from_int(v, 0, 0);
        let i = w.add_body_with_radius(body, Fix128::ONE);
        for n in 1..=128 {
            w.step(Fix128::from_ratio(1, 64))
                .expect("nothing in this scene is refused");
            assert!(!w.is_sleeping(i), "{v} m/s: asleep after step {n}");
        }
        let off = (w.bodies[i].position.x - Fix128::from_int(2 * v)).abs();
        assert!(off < Fix128::ONE, "{v} m/s: {} m off", off.to_f64());
    }
}

/// The idle rule alone, for the linear and the angular speed: at the threshold a body is not
/// idle, at half of it and at rest it is; every larger speed keeps it awake, up to the end of
/// the range, where the length itself no longer fits.
#[test]
fn no_speed_above_the_threshold_counts_as_idle() {
    let config = SleepConfig {
        linear_threshold: Fix128::from_ratio(1, 2),
        angular_threshold: Fix128::from_ratio(1, 2),
        time_to_sleep: Fix128::ONE,
    };
    let sleeps = |v: Vec3Fix, angular: bool| {
        let mut body = RigidBody::new_dynamic(Vec3Fix::ZERO, Fix128::ONE);
        if angular {
            body.angular_velocity = v;
        } else {
            body.velocity = v;
        }
        let mut m = IslandManager::new(1, config);
        m.update_sleep(&[body], Fix128::ONE);
        m.is_sleeping(0)
    };
    let mut awake = 0;
    for angular in [false, true] {
        assert!(sleeps(Vec3Fix::ZERO, angular));
        assert!(sleeps(
            Vec3Fix::new(Fix128::from_ratio(1, 4), Fix128::ZERO, Fix128::ZERO),
            angular
        ));
        assert!(!sleeps(
            Vec3Fix::new(Fix128::from_ratio(1, 2), Fix128::ZERO, Fix128::ZERO),
            angular
        ));
        for k in 0..63 {
            let s = 1_i64 << k;
            for v in [
                Vec3Fix::from_int(s, 0, 0),
                Vec3Fix::from_int(0, -s, 0),
                Vec3Fix::from_int(s, s, 0),
                Vec3Fix::from_int(s, -s, s),
            ] {
                assert!(!sleeps(v, angular), "2^{k}, angular {angular}: asleep");
                awake += 1;
            }
        }
        let end = i64::MAX;
        assert!(!sleeps(Vec3Fix::from_int(end, end, end), angular));
    }
    assert_eq!(awake, 504);
}
