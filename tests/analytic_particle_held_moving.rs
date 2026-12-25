//! Oracles for `ParticleSystem::step_with_held_drops` on targets that move, turn, stretch and tear, and for the stored
//! copy of a system.
//!
//! The expected places are the material points of the moved solid, computed by the test in f64; masses are integers.

#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: the closed forms are evaluated in f64 by the test, not by the engine"
)]

#[path = "support/hanging_drops.rs"]
mod support;

use alice_physics_core::hanging_drop::{HoldRefusal, Holding};
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::particle::{HeldEvents, HeldTarget, ParticleEmitter, ParticleSystem};
use std::f64::consts::PI;
use support::*;

const STILL: V = [0.0; 3];

fn level() -> M {
    turn([0.0, 1.0, 0.0], 0.0)
}

/// one step onto `shape` with the motion `to`, drops held from the field
fn carry(s: &mut Scene, shape: &Shape, to: &impl Fn(V) -> Option<V>) -> HeldEvents {
    let to = moved(to);
    let held = HeldTarget {
        holding: Holding::Field,
        motion: Some(&to),
    };
    s.step(&shape.field(), held)
}

fn place(s: &Scene, i: usize) -> V {
    f64s(s.sys.held_drop(i).expect("it hangs").place)
}

/// the radius of a ball of this mass (m)
fn radius(mass: f64) -> f64 {
    (3.0 * mass / (4.0 * PI * RHO)).cbrt()
}

/// oracle: a box carried 1 m and turned once about the vertical in 60 steps has its drops where they were on it, the
/// masses bit for bit
#[test]
fn a_carried_and_turned_box_keeps_its_drops() {
    let block = Shape::block([0.05, 0.01, 0.03], 0);
    let mut s = Scene::new(rule(60.0, 0.005));
    let start = block.placed(level(), STILL).field();
    let mut body = Vec::new();
    for (k, x) in [-0.03, -0.01, 0.01, 0.03].into_iter().enumerate() {
        let m = Fix128::from_f64(1e-6 * (k + 1) as f64);
        s.hang(&start, from_field(), m, [x, -0.01, 0.5 * x]);
        let d = s.sys.held_drop(k).expect("hangs");
        body.push((f64s(d.place), d.mass));
    }
    let pose = |n: u32| {
        let t = f64::from(n) / 60.0;
        (turn([0.0, 1.0, 0.0], 2.0 * PI * t), [t, 0.0, 0.0])
    };
    for n in 0..60 {
        let ((m0, c0), (m1, c1)) = (pose(n), pose(n + 1));
        let e = carry(&mut s, &block.placed(m1, c1), &between(m0, c0, m1, c1));
        assert_eq!(e, HeldEvents::default(), "step {n}");
    }
    let (m, c) = pose(60);
    for (k, (at, mass)) in body.iter().enumerate() {
        let want = add(mul(&m, *at), c, 1.0);
        let off = apart(place(&s, k), want);
        assert!(off < drift(1.1, 60), "drop {k} is {off} m off");
        assert_eq!(s.sys.held_drop(k).expect("hangs").mass, *mass);
    }
}

/// oracle: a box turned about a level axis by 90 or 180 degrees holds the drop again at its new lowest place, with its
/// index and its mass
#[test]
fn after_a_turn_the_drop_hangs_at_the_new_low_side() {
    let half = [0.02, 0.01, 0.03];
    let block = Shape::block(half, 0);
    let mass = Fix128::from_f64(1e-6);
    for (axis, degrees) in [
        ([0.0, 0.0, 1.0], 90.0_f64),
        ([0.0, 0.0, 1.0], 180.0),
        ([1.0, 0.0, 0.0], 90.0),
        ([1.0, 0.0, 0.0], 180.0),
        ([1.0, 0.0, 0.5], 90.0),
        ([1.0, 0.0, 0.5], 180.0),
    ] {
        let mut s = Scene::new(rule(60.0, 0.018));
        s.hang(&block.field(), from_field(), mass, [0.005, -half[1], 0.004]);
        let (mut ran, mut m0) = (0, level());
        for n in 1..=60 {
            let m1 = turn(axis, degrees.to_radians() * f64::from(n) / 60.0);
            let e = carry(
                &mut s,
                &block.placed(m1, STILL),
                &between(m0, STILL, m1, STILL),
            );
            ran += e.running.len();
            m0 = m1;
        }
        let field = block.placed(m0, STILL).field();
        for _ in 0..240 {
            s.step(&field, from_field());
        }
        let name = format!("{axis:?} by {degrees}");
        let mut low = f64::MAX;
        for i in 0..8 {
            let sign = |bit: usize| if i >> bit & 1 == 0 { -1.0 } else { 1.0 };
            let p = [sign(0) * half[0], sign(1) * half[1], sign(2) * half[2]];
            low = low.min(mul(&m0, p)[1]);
        }
        assert!(ran > 0, "{name}: it never ran");
        assert_eq!(s.hanging(), [0], "{name}");
        let up = place(&s, 0)[1] - low;
        assert!(up.abs() < 1e-5, "{name}: {up} m above the lowest place");
        assert_eq!(s.sys.held_drop(0).expect("hangs").mass, mass, "{name}");
    }
}

/// oracle: parcels that lie on a box run, join, hang and fall alike whether it rests or moves evenly at 3 m/s: the same
/// events in the same steps and the same places on the box. A drop that falls from it starts at 3 m/s, and the velocity
/// in the room is 3 m/s with a motion and 0 without
#[test]
fn on_an_evenly_moving_box_everything_happens_as_at_rest() {
    let m = turn([1.0, 0.0, 0.0], 0.35);
    let block = Shape::block([0.06, 0.01, 0.03], 0);
    let at = |x: f64| block.placed(m, [x, 0.0, 0.0]);
    let start = || {
        let mut s = Scene::new(rule(60.0, 0.018));
        for k in 0..60 {
            let (i, j) = (f64::from(k % 10), f64::from(k / 10));
            // no two of them are equally far from a third: the last bit of a place decides nothing
            let uneven = 1e-4 * f64::from(k * k * 3 % 17);
            let p = mul(&m, [0.011 * (i - 4.4) + uneven, 0.0103, 0.009 * (j - 2.4)]);
            s.put(Fix128::from_f64(2.3e-5), p, mul(&m, [0.0, -0.1, 0.0]));
        }
        let landed = s.step(&at(0.0).field(), from_field()).landed.len();
        assert_eq!(landed, 60);
        s
    };
    let (mut rest, mut fast) = (start(), start());
    let (field, step) = (at(0.0).field(), 3.0 / 60.0);
    let (mut falls, mut joins, mut read) = (0, 0, 0);
    for n in 1..=30 {
        let x = step * f64::from(n);
        let a = rest.step(&field, from_field());
        let b = carry(&mut fast, &at(x), &|p| Some([p[0] + step, p[1], p[2]]));
        assert_eq!(a, b, "step {n}");
        falls += a.fallen.len();
        joins += a.joined.len();
        for f in &a.fallen {
            let v = f64s(fast.sys.particles[f.particle].velocity);
            assert!((v[0] - 3.0).abs() < 1e-9, "a fall at {} m/s", v[0]);
        }
        for i in rest.hanging() {
            let (p, q) = (place(&rest, i), place(&fast, i));
            let off = apart(add(p, [x, 0.0, 0.0], 1.0), q);
            assert!(off < drift(1.6, n + 1), "step {n}, drop {i}: {off} m");
            let v = f64s(fast.sys.room_velocity(i).expect("alive"));
            assert!(apart(v, [3.0, 0.0, 0.0]) < 1e-9, "{v:?}");
            read += 1;
        }
    }
    assert!(
        falls > 2 && joins > 20 && read > 30,
        "{falls} falls {joins} joins {read} read"
    );
    fast.step(&at(30.0 * step).field(), from_field());
    for i in fast.hanging() {
        assert_eq!(fast.sys.room_velocity(i), Some(Vec3Fix::ZERO));
    }
}

/// oracle: a bar drawn to 1.5 times its length in 30 steps carries each drop to its material point
#[test]
fn a_stretched_bar_takes_each_drop_along() {
    let bar = |s: f64| Shape::block([0.1 * s, 0.01, 0.01], 0);
    let long = |n: u32| 1.0 + 0.5 * f64::from(n) / 30.0;
    let mut s = Scene::new(rule(60.0, 0.018));
    s.travel = 0.04;
    let mut from = Vec::new();
    for x in [-0.08, -0.03, 0.02, 0.07] {
        s.hang(
            &bar(1.0).field(),
            from_field(),
            Fix128::from_f64(1e-6),
            [x, -0.01, 0.0],
        );
        from.push(place(&s, from.len()));
    }
    for n in 0..30 {
        let ratio = long(n + 1) / long(n);
        carry(&mut s, &bar(long(n + 1)), &|p| {
            Some([p[0] * ratio, p[1], p[2]])
        });
    }
    for (k, p) in from.iter().enumerate() {
        let off = apart(place(&s, k), [1.5 * p[0], p[1], p[2]]);
        assert!(off < 1.5 * drift(0.2, 30), "drop {k} is {off} m off");
    }
}

/// oracle: a motion wrong by 0.9 of the drop's radius puts it back on the surface; by 1.1 radii outwards it is free
/// where the motion took it; by 1.1 radii inwards it is taken out and reported once, with its mass
#[test]
fn a_wrong_motion_is_mended_up_to_the_drops_radius() {
    let plate = Shape::ceiling();
    for grams in [0.0005, 0.012, 0.1] {
        let mass = Fix128::from_f64(grams * 1e-3);
        let r = radius(grams * 1e-3);
        // the solid is above y = 0
        for (share, up) in [(0.9, false), (1.1, false), (0.9, true), (1.1, true)] {
            let mut s = Scene::new(rule(60.0, 0.018));
            s.travel = 0.04;
            s.hang(&plate.field(), from_field(), mass, STILL);
            let dy = if up { share * r } else { -share * r };
            let e = carry(&mut s, &plate, &|p| Some([p[0], p[1] + dy, p[2]]));
            let name = format!("{grams} g, {dy} m");
            if share < 1.0 {
                assert!(place(&s, 0)[1].abs() < PLACE, "{name}");
                assert!(e.set_free.is_empty() && e.enclosed.is_empty(), "{name}");
            } else if up {
                assert_eq!(e.enclosed.len(), 1, "{name}");
                assert_eq!((e.enclosed[0].particle, e.enclosed[0].mass), (0, mass));
                assert!(!s.sys.particles[0].alive);
                let next = s.step(&plate.field(), from_field());
                assert!(next.enclosed.is_empty(), "{name}: reported twice");
            } else {
                assert_eq!(e.set_free, [0], "{name}");
                assert!(s.sys.held_drop(0).is_none() && s.sys.particles[0].alive);
                let y = s.sys.particles[0].position.y.to_f64();
                assert!((y - dy).abs() < PLACE, "{name}: free at {y}");
                assert_eq!(s.sys.particles[0].mass, mass);
            }
        }
    }
}

/// oracle: the smallest mass there is, whose radius is below what the field can be read to, stays on an exact motion
#[test]
fn the_smallest_parcel_stays_on_an_exact_motion() {
    let block = Shape::block([0.05, 0.01, 0.05], 0);
    let mut s = Scene::new(rule(60.0, 0.018));
    s.hang(&block.field(), from_field(), from_raw(1), [0.0, -0.01, 0.0]);
    let pose = |n: u32| {
        let t = f64::from(n) / 60.0;
        (turn([0.0, 1.0, 0.0], t), [0.7 * t, 0.3 * t, 0.0])
    };
    for n in 0..60 {
        let ((m0, c0), (m1, c1)) = (pose(n), pose(n + 1));
        let e = carry(&mut s, &block.placed(m1, c1), &between(m0, c0, m1, c1));
        assert_eq!(e, HeldEvents::default(), "step {n}");
    }
    assert_eq!(raw(s.sys.held_drop(0).expect("hangs").mass), 1);
}

/// oracle: a bar torn in the middle: what lay where nothing is left is free where it was, with the velocity its place
/// had in the step before; the others go with their side; the sum of the masses is the same bit for bit
#[test]
fn a_torn_bar_keeps_both_sides_and_frees_the_middle() {
    let whole = |x: f64| Shape::block([0.1, 0.01, 0.01], 0).placed(level(), [x, 0.0, 0.0]);
    let half = |x: f64| Shape::block([0.04, 0.01, 0.01], 0).placed(level(), [x, 0.0, 0.0]);
    for moving in [true, false] {
        let mut s = Scene::new(rule(60.0, 0.005));
        let at = [-0.08, -0.05, -0.01, 0.01, 0.05, 0.08];
        for x in at {
            s.hang(
                &whole(0.0).field(),
                from_field(),
                Fix128::from_f64(1e-6),
                [x, -0.01, 0.0],
            );
        }
        let given = s.mass();
        let dx = if moving { 0.01 } else { 0.0 };
        let mut c = 0.0;
        if moving {
            for _ in 0..5 {
                c += dx;
                carry(&mut s, &whole(c), &|p| Some([p[0] + dx, p[1], p[2]]));
            }
        }
        let before: Vec<V> = (0..6).map(|i| place(&s, i)).collect();
        let sides = Shape::union(vec![half(c - 0.07), half(c + 0.07)]);
        let e = carry(&mut s, &sides, &|p| {
            let side = p[0] - c;
            (side.abs() > 0.02).then(|| [p[0] + 0.01_f64.copysign(side), p[1], p[2]])
        });
        assert_eq!(e.set_free, [2, 3]);
        assert_eq!(s.hanging(), [0, 1, 4, 5]);
        let u = [60.0 * dx, 0.0, 0.0];
        for (i, &was) in before.iter().enumerate() {
            let p = &s.sys.particles[i];
            if i == 2 || i == 3 {
                assert!(apart(f64s(p.position), was) < PLACE, "{i} is where it was");
                assert!(
                    apart(f64s(p.velocity), u) < 1e-9,
                    "{i} has the velocity before"
                );
            } else {
                let go = 0.01_f64.copysign(was[0] - c);
                let off = apart(place(&s, i), add(was, [go, 0.0, 0.0], 1.0));
                assert!(off < drift(0.2, 1), "{i} is {off} m off");
            }
        }
        assert_eq!(s.mass(), given);
    }
}

/// oracle: a motion does not move a drop that is free: its bits are those beside a target without a motion
#[test]
fn a_motion_leaves_free_drops_alone() {
    let block = Shape::block([0.5, 0.01, 0.5], 0);
    let mut both = [(); 2].map(|()| Scene::new(rule(60.0, 0.018)));
    for (k, s) in both.iter_mut().enumerate() {
        s.put(Fix128::from_f64(1e-6), [0.0, -0.3, 0.0], [0.2, 0.1, 0.0]);
        for n in 1..=10 {
            let x = 0.02 * f64::from(n);
            if k == 0 {
                s.step(&block.field(), from_field());
            } else {
                let shape = block.placed(level(), [x, 0.0, 0.0]);
                carry(s, &shape, &|p| Some([p[0] + 0.02, p[1], p[2]]));
            }
        }
    }
    let [a, b] = both;
    assert_eq!(a.sys.particles[0].position, b.sys.particles[0].position);
    assert_eq!(a.sys.particles[0].velocity, b.sys.particles[0].velocity);
    assert!(b.sys.particles[0].alive);
}

/// oracle: a solid thrown 1 m over a falling drop, so that it lies 0.5 m inside: the drop is reported with its mass,
/// the step is not refused and the other drops go on
#[test]
fn a_drop_deep_under_a_thrown_solid_is_reported() {
    let block = Shape::block([0.5; 3], 0);
    let mut s = Scene::new(rule(60.0, 0.018));
    let mass = Fix128::from_f64(1e-6);
    s.put(mass, STILL, STILL);
    s.put(mass, [2.0, 0.0, 0.0], STILL);
    let e = carry(&mut s, &block, &|p| Some([p[0], p[1] + 1.0, p[2]]));
    assert_eq!(e.enclosed.len(), 1);
    assert_eq!((e.enclosed[0].particle, e.enclosed[0].mass), (0, mass));
    assert!(!s.sys.particles[0].alive && s.sys.particles[1].alive);
}

/// oracle: a refused step and a step of no time change nothing, the motion included
#[test]
fn a_refused_step_and_no_time_carry_nothing() {
    let plate = Shape::ceiling().field();
    let mut s = Scene::new(rule(60.0, 0.018));
    s.hang(&plate, from_field(), Fix128::from_f64(1e-6), STILL);
    let before = s.sys.state_digest(&s.rng);
    let to = |p: V| Some([p[0] + 0.01, p[1], p[2]]);
    let to = moved(&to);
    let of = |holding| HeldTarget {
        holding,
        motion: Some(&to),
    };
    let refused = s.try_step(&plate, of(Holding::Tip(Fix128::ONE)));
    assert_eq!(refused.expect_err("no such tip"), HoldRefusal::Tip(0));
    assert_eq!(s.sys.state_digest(&s.rng), before);
    s.dt = Fix128::ZERO;
    assert_eq!(s.step(&plate, of(Holding::Field)), HeldEvents::default());
    assert_eq!(s.sys.state_digest(&s.rng), before);
}

/// oracle: a stored copy set back gives the same digests and events step by step, into a fresh system and into one that
/// has gone on, over running, held, falling and dead parcels, an emitter part way to its next drop and a moving target;
/// the copy itself does not change
#[test]
fn setting_back_a_stored_copy_repeats_every_step() {
    let block = Shape::block([0.05, 0.01, 0.05], 0);
    let pose = |n: u32| {
        let t = f64::from(n) / 60.0;
        (turn([1.0, 0.0, 0.3], 0.3 + 0.2 * t), [0.01 * t, 0.0, 0.0])
    };
    let go = |s: &mut Scene, n: u32| {
        let ((m0, c0), (m1, c1)) = (pose(n), pose(n + 1));
        carry(s, &block.placed(m1, c1), &between(m0, c0, m1, c1))
    };
    let mut s = Scene::new(rule(60.0, 0.012));
    s.sys.add_emitter(ParticleEmitter::new(
        fix([0.0, 0.1, 0.0]),
        fix([0.0, -1.0, 0.0]),
        Fix128::from_ratio(1, 2),
        Fix128::from_int(137),
        Fix128::ONE,
        Fix128::from_ratio(3, 2),
        Fix128::from_f64(4e-5),
    ));
    let (mut falls, mut lost) = (0, 0);
    for n in 0..120 {
        let e = go(&mut s, n);
        falls += e.fallen.len();
        lost += e.expired.len() + e.joined.len();
    }
    assert!(falls > 0 && lost > 0 && !s.hanging().is_empty());
    assert!(s.sys.particles.iter().any(|p| !p.alive), "a dead slot");
    let (stored, rng) = (s.sys.clone(), s.rng.clone());
    let kept = stored.state_digest(&rng);
    assert_eq!(kept, s.sys.state_digest(&s.rng));
    assert_eq!(stored.particles.len(), s.sys.particles.len());
    let run = |s: &mut Scene| -> Vec<([u8; 32], HeldEvents)> {
        (120..180)
            .map(|n| {
                let e = go(s, n);
                (s.sys.state_digest(&s.rng), e)
            })
            .collect()
    };
    let first = run(&mut s);
    assert!(first.iter().any(|(_, e)| !e.fallen.is_empty()));
    // into the one that has gone on
    s.sys.clone_from(&stored);
    s.rng = rng.clone();
    assert!(run(&mut s) == first, "set back into the same system");
    // into a fresh one
    let mut fresh = Scene::new(rule(60.0, 0.012));
    fresh.sys = ParticleSystem::new(1, Vec3Fix::ZERO);
    fresh.sys.clone_from(&stored);
    fresh.rng = rng.clone();
    assert!(run(&mut fresh) == first, "set into a fresh system");
    assert_eq!(stored.state_digest(&rng), kept, "the copy changed");
}
