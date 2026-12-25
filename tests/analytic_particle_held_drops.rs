//! Oracles for `ParticleSystem::step_with_held_drops` on targets at rest: how much hangs under an edge, how much of it
//! falls, where it hangs, what joins what, and that no mass is lost.
//!
//! Every value enters through the step and is read from the system. The expected values are weighed drops (Harkins and
//! Brown 1919), the Young-Laplace equation integrated by the test (`support/hanging_drops.rs`), the published law of
//! round undersides written out, geometry, and integers counted by the test.

#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: the closed forms are evaluated in f64 by the test, not by the engine"
)]

#[path = "support/hanging_drops.rs"]
mod support;

use alice_physics_core::hanging_drop::{HoldRefusal, Holding, LimitBasis};
use alice_physics_core::math::Fix128;
use alice_physics_core::particle::{
    HeldTarget, LandingRefusal, LandingTarget, Particle, ParticleEmitter, ParticleSystem, RunOff,
};
use alice_physics_core::rng::DeterministicRng;
use alice_physics_core::sdf_collider::{ClosureSdf, SdfField};
use std::f64::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering};
use support::*;

/// radius (cm) and Harkins and Brown's factor f of the drops they weighed with `r / a` from 0.30 to 1.80, water
const WEIGHED_WATER: [(f64, f64); 27] = [
    (0.14769, 0.68076),
    (0.19666, 0.65081),
    (0.23052, 0.63246),
    (0.2379, 0.62944),
    (0.26802, 0.62015),
    (0.27605, 0.61862),
    (0.29423, 0.61383),
    (0.29694, 0.61266),
    (0.31891, 0.60797),
    (0.32362, 0.60676),
    (0.34188, 0.60427),
    (0.34385, 0.60409),
    (0.37964, 0.59971),
    (0.39262, 0.59864),
    (0.44755, 0.59967),
    (0.13062, 0.69483),
    (0.1775, 0.6602),
    (0.25135, 0.61974),
    (0.35022, 0.60388),
    (0.39968, 0.59852),
    (0.42765, 0.59924),
    (0.4498, 0.59921),
    (0.50087, 0.60516),
    (0.55009, 0.61381),
    (0.59703, 0.62474),
    (0.59916, 0.62456),
    (0.65031, 0.63411),
];
/// the same of benzene
const WEIGHED_BENZENE: [(f64, f64); 14] = [
    (0.09946, 0.687_057),
    (0.14769, 0.6404),
    (0.19724, 0.61372),
    (0.23052, 0.60408),
    (0.24456, 0.60078),
    (0.26802, 0.59933),
    (0.27605, 0.59923),
    (0.29694, 0.5991),
    (0.31891, 0.60124),
    (0.32362, 0.602),
    (0.34188, 0.60548),
    (0.34385, 0.60639),
    (0.37964, 0.61541),
    (0.39262, 0.61919),
];

/// feeds a level tip of radius `r` (m) until the first drop falls: its mass; the rest that stays is what was there less
/// that mass, bit for bit
fn first_fall_from_a_tip(gamma: f64, rho: f64, r: f64) -> f64 {
    let field = Shape::ceiling().field();
    let mut s = Scene::new(rule_of(gamma, rho, 60.0, 0.1, 0.018, 8).expect("a rule in range"));
    // a twentieth of Tate's 2 pi r gamma / g a parcel; under a wide tip the pressure holds a little more than that
    let parcel = Fix128::from_f64(2.0 * PI * r * gamma / G / 20.0);
    for given in 1..=40 {
        let falls = s.hang(&field, tip(r), parcel, [0.0; 3]);
        if let [fall] = falls[..] {
            let rest = s
                .sys
                .held_drop(fall.rest.expect("a parcel stays with the rest"));
            let rest = rest.expect("the rest hangs");
            assert_eq!(raw(rest.mass) + raw(fall.mass), given * raw(parcel));
            assert_eq!(rest.limit_basis, LimitBasis::Tip);
            return fall.mass.to_f64();
        }
        assert!(falls.is_empty(), "one fall a step");
    }
    panic!("no drop fell from a tip of {r} m");
}

/// oracle: what falls from a tip is `2 pi r gamma f / g` with the f of each of the 41 drops the authors weighed. The
/// largest gap between their single drops and their smoothed table is 0.93 % (counted outside the repository from the
/// printed tables)
#[test]
fn what_falls_from_a_tip_is_what_was_weighed() {
    let mut read = 0;
    for (a_squared, rho, rows) in [
        (0.148_97e-4, 998.0, &WEIGHED_WATER[..]),
        (0.067_131e-4, 879.0, &WEIGHED_BENZENE[..]),
    ] {
        // their a^2 = 2 gamma / (rho g)
        let gamma = a_squared * rho * G / 2.0;
        for &(r, f) in rows {
            let r = r * 1e-2;
            let got = first_fall_from_a_tip(gamma, rho, r);
            let want = 2.0 * PI * r * gamma * f / G;
            assert!(
                (got / want - 1.0).abs() < 0.0094,
                "r {r}: {got} kg, weighed {want}"
            );
            read += 1;
        }
    }
    assert_eq!(read, 41);
}

/// oracle: half way between two entries of the authors' table (0.7050 at 0.30, 0.6901 at 0.35) the factor is their
/// mean, 0.69755; at five entries, with a liquid of another tension and density, it is the entry
#[test]
fn between_two_entries_of_the_table_the_factor_is_linear() {
    let (gamma, rho) = (0.4865, 13_534.0);
    let their_a = 2.0_f64.sqrt() * capillary(gamma, rho);
    for (x, f) in [
        (0.325, 0.69755),
        (0.35, 0.6901),
        (0.50, 0.6519),
        (1.00, 0.5997),
        (1.40, 0.6116),
        (1.75, 0.6412),
    ] {
        let r = x * their_a;
        let got = first_fall_from_a_tip(gamma, rho, r) * G / (2.0 * PI * r * gamma);
        assert!((got - f).abs() < 1e-8, "r / a {x}: {got}, not {f}");
    }
}

/// the limit (in capillary lengths cubed) and its basis where one small parcel hangs
fn limit_at(shape: &Shape, held: HeldTarget<'_>, angle: f64, at: V) -> (f64, LimitBasis) {
    let a = capillary(GAMMA, RHO);
    let mut s = Scene::new(rule(angle, 0.018));
    let falls = s.hang(&shape.field(), held, Fix128::from_f64(1e-9), at);
    assert!(falls.is_empty());
    let d = s.sys.held_drop(s.only()).expect("it hangs");
    (d.limit.to_f64() / (RHO * a.powi(3)), d.limit_basis)
}

/// oracle: the plate's and the tip's limits are the largest drops of the Young-Laplace equation. The crate's tables are
/// linear between entries, 0.04 % at worst, and the equation's own grid adds 0.03 %
#[test]
fn plate_and_tip_limits_are_the_largest_drops_of_young_and_laplace() {
    let a = capillary(GAMMA, RHO);
    for angle in [3.0, 10.0, 31.0, 45.0, 60.0, 75.0, 89.0] {
        let (got, basis) = limit_at(&Shape::ceiling(), from_field(), angle, [0.0; 3]);
        let want = plate_limit(angle);
        assert!(
            (got / want - 1.0).abs() < 1e-3,
            "plate at {angle} degrees: {got}, not {want}"
        );
        assert_eq!(basis, LimitBasis::Plate);
    }
    for r in [0.44, 0.8, 1.31, 2.0, 2.54] {
        let (got, basis) = limit_at(&Shape::ceiling(), tip(r * a), 60.0, [0.0; 3]);
        let want = tip_limit(r);
        assert!(
            (got / want - 1.0).abs() < 1e-3,
            "tip of {r}: {got}, not {want}"
        );
        assert_eq!(basis, LimitBasis::Tip);
    }
}

/// the radius a drop with a foot of `l` sees across `n` (level, unit) at the origin, by the distances of the shape:
/// `(l^2 - d^2) / (2 d)`, `d` the mean of both sides; `None` for a flat or hollow underside
fn seen_radius(shape: &Shape, l: f64, n: V) -> Option<f64> {
    let side = |s: f64| shape.distance(add([0.0; 3], n, s));
    let d = f64::midpoint(side(l), side(-l));
    (d > 1e-7).then(|| ((l * l - d * d) / (2.0 * d)).max(0.0))
}

/// oracle: the limit follows the radius of the narrow side, whatever way the shape is turned: round bars, a ball, a
/// plate, a hollow, an ellipsoid, flat bars in the middle and at the edge, the edge and the corner of a wide soffit
#[test]
fn the_limit_follows_the_narrow_side_whatever_way_it_is_turned() {
    let a = capillary(GAMMA, RHO);
    let wide = 0.5;
    // a flat bar of width w along z, the origin `from` the middle
    let flat = |w: f64, off: f64| {
        Shape::block([w / 2.0, wide, wide], 0).placed(turn([0.0, 1.0, 0.0], 0.0), [-off, wide, 0.0])
    };
    // a hair inside the rim, so that a parcel thrown straight up meets the soffit
    let hair = 1e-6;
    let mut shapes: Vec<(String, Shape, Option<f64>, Option<LimitBasis>)> = vec![
        (
            "plate".into(),
            Shape::ceiling(),
            None,
            Some(LimitBasis::Plate),
        ),
        (
            "hollow".into(),
            Shape::hollow(10.0 * a),
            None,
            Some(LimitBasis::Plate),
        ),
        (
            "ball".into(),
            Shape::ball(5.0 * a),
            Some(5.0),
            Some(LimitBasis::Round),
        ),
        (
            "ellipsoid".into(),
            Shape::ellipsoid([a, 2.0 * a, 3.0 * a]),
            None,
            Some(LimitBasis::Round),
        ),
        (
            "edge".into(),
            flat(2.0 * wide, wide - hair),
            None,
            Some(LimitBasis::ChosenEdge),
        ),
    ];
    for r in [0.1, 0.3, 1.0, 3.0, 12.55] {
        let round = Some(LimitBasis::Round);
        shapes.push((format!("bar {r}"), Shape::bar(r * a), Some(r), round));
    }
    for w in [0.5, 1.0, 1.5] {
        shapes.push((format!("flat {w} middle"), flat(w * a, 0.0), None, None));
        let edge = flat(w * a, w * a / 2.0 - hair);
        shapes.push((format!("flat {w} edge"), edge, None, None));
    }
    let mut read = 0;
    for (angle, foot) in FOOT {
        let (l, plate) = (foot * a, plate_limit(angle));
        for (name, shape, r, basis) in &shapes {
            let across = [1.0, 0.0, 0.0];
            let seen = seen_radius(shape, l, across);
            if let (Some(r), Some(s)) = (r, seen) {
                assert!(
                    (s / a / r - 1.0).abs() < 1e-3,
                    "{name}: the test's own reading"
                );
            }
            let want = plate * seen.map_or(1.0, |r| round_factor(angle, (r / a).max(0.04)));
            let named =
                basis.unwrap_or_else(|| match (seen, seen_radius(shape, l / 2.0, across)) {
                    (None, _) => LimitBasis::Plate,
                    (Some(r), half) => {
                        let share = half.map_or(f64::INFINITY, |h| h / r);
                        if (0.75..=1.33).contains(&share) {
                            LimitBasis::Round
                        } else {
                            LimitBasis::ChosenEdge
                        }
                    }
                });
            for k in 0..5 {
                let t = turn([0.0, 1.0, 0.0], PI / 16.0 * f64::from(k));
                let (got, basis) =
                    limit_at(&shape.placed(t, [0.0; 3]), from_field(), angle, [0.0; 3]);
                // a foot that reaches past both sides of a flat bar by a tenth only is seen by one of the four directions:
                // the bar's own direction is missed by up to 11 degrees, r reads 4.64 for 3.81 (by hand)
                let barely = angle > 89.0 && name == "flat 1.5 middle";
                let within = if barely { 0.036 } else { 0.01 };
                assert!(
                    (got / want - 1.0).abs() < within,
                    "{name}, turned {k}, {angle} degrees: {got}, not {want}"
                );
                assert_eq!(basis, named, "{name}, turned {k}, {angle} degrees");
                read += 1;
            }
        }
    }
    assert_eq!(read, 3 * 5 * shapes.len());
}

/// oracle: the sharp edge and corner of a wide soffit count as round undersides of 0.75 and 0.35 of the foot. That is
/// the choice the text names, not a measured value: only that the code does what the text says, that the limit is above
/// 0, and that the caller is told
#[test]
fn a_sharp_edge_is_the_named_choice() {
    let a = capillary(GAMMA, RHO);
    let h = 0.5;
    for (angle, foot) in FOOT {
        for (at, share) in [
            ([-1e-6, 0.0, 0.0], 0.75),
            ([-1e-6, 0.0, -1e-6], 0.125_f64.sqrt()),
        ] {
            let corner = share < 0.5;
            let z = if corner { -h } else { 0.0 };
            let soffit = Shape::block([h; 3], 0).placed(turn([0.0, 1.0, 0.0], 0.0), [-h, h, z]);
            let (got, basis) = limit_at(&soffit, from_field(), angle, at);
            let want = plate_limit(angle) * round_factor(angle, share * foot);
            assert!(
                (got / want - 1.0).abs() < 0.01,
                "{share} at {angle}: {got}, not {want}"
            );
            assert_eq!(basis, LimitBasis::ChosenEdge);
            assert!(got > 0.0 && a > 0.0);
        }
    }
}

/// oracle: from a rod of 0.04 a to one of 200 a, and as the rounding of an edge goes to 0, the limit never jumps: a
/// step of 2 % in the radius changes it by less than 3 %
#[test]
fn a_slowly_changing_shape_changes_the_limit_slowly() {
    let a = capillary(GAMMA, RHO);
    let mut last: Option<f64> = None;
    let mut r = 0.04;
    while r < 200.0 {
        let (got, _) = limit_at(&Shape::bar(r * a), from_field(), 60.0, [0.0; 3]);
        if let Some(l) = last {
            assert!((got / l - 1.0).abs() < 0.03, "at r = {r} a: {l} then {got}");
        }
        last = Some(got);
        r *= 1.02;
    }
    // a soffit whose edge is rounded with radius q: the place is where the rounding begins
    let rounded = |q: f64| {
        Shape::new(move |p| {
            let (x, y) = (p[0].max(0.0), (q - p[1]).max(0.0));
            let d = x.hypot(y);
            if d > 0.0 && (x > 0.0 || y > 0.0) {
                (d - q, [x / d, -y / d, 0.0])
            } else {
                (-q, [0.0, -1.0, 0.0])
            }
        })
    };
    let mut last: Option<f64> = None;
    let mut q = 3.0 * a;
    while q > 1e-6 {
        let (got, _) = limit_at(&rounded(q), from_field(), 60.0, [-1e-7, 0.0, 0.0]);
        if let Some(l) = last {
            assert!(
                (got / l - 1.0).abs() < 0.03,
                "at a rounding of {q} m: {l} then {got}"
            );
        }
        last = Some(got);
        q *= 0.98;
    }
    let edge = plate_limit(60.0) * round_factor(60.0, 0.75 * FOOT[1].1);
    let got = last.expect("read");
    assert!(
        (got / edge - 1.0).abs() < 0.01,
        "rounding 0: {got}, the edge {edge}"
    );
}

/// oracle: a mass equal to the limit hangs, one step of the last bit more falls, and the parcel that tipped it stays
/// with the rest
#[test]
fn the_limit_itself_still_hangs() {
    let field = Shape::ceiling().field();
    let mut s = Scene::new(rule(60.0, 0.018));
    let small = Fix128::from_f64(2e-5);
    assert!(s.hang(&field, from_field(), small, [0.0; 3]).is_empty());
    let first = s.only();
    let limit = s.sys.held_drop(first).expect("hangs").limit;
    let falls = s.hang(&field, from_field(), limit - small, [0.0; 3]);
    assert!(falls.is_empty(), "the limit itself hangs");
    assert_eq!(s.sys.held_drop(first).expect("hangs").mass, limit);
    let falls = s.hang(&field, from_field(), from_raw(1), [0.0; 3]);
    let tipped = s.sys.particles.len() - 1;
    assert_eq!(falls.len(), 1);
    assert_eq!((falls[0].particle, falls[0].rest), (first, Some(tipped)));
    assert!(
        s.sys.held_drop(first).is_none(),
        "the particle that hung is free"
    );
    let rest = s.sys.held_drop(tipped).expect("the parcel holds the rest");
    assert_eq!(raw(rest.mass) + raw(falls[0].mass), raw(limit) + 1);
    assert_eq!(s.sys.particles[first].mass, falls[0].mass);
}

/// oracle: of n equal parcels of mass m, `ceil((n m - limit) / m_fall)` drops have fallen once `n m` is above the
/// limit, none before
#[test]
fn drops_fall_as_often_as_the_inflow_says() {
    let field = Shape::ceiling().field();
    let mut s = Scene::new(rule(60.0, 0.018));
    let m = Fix128::from_f64(1.9e-5);
    let (mut fallen, mut one, mut limit) = (0_u32, 0.0, 0.0);
    for n in 1..=90 {
        for fall in s.hang(&field, from_field(), m, [0.0; 3]) {
            assert!(
                fallen == 0 || one == fall.mass.to_f64(),
                "every fall the same"
            );
            one = fall.mass.to_f64();
            fallen += 1;
        }
        if n == 1 {
            limit = s.sys.held_drop(s.only()).expect("hangs").limit.to_f64();
        }
        let over = f64::from(n) * m.to_f64() - limit;
        if over <= 0.0 {
            assert_eq!(fallen, 0, "after {n}");
        } else {
            assert_eq!(f64::from(fallen), (over / one).ceil(), "after {n}");
        }
    }
    assert!(fallen > 10, "only {fallen} falls: nothing was tested");
}

/// oracle: 50 parcels of 1, 2, 4, .. 2^49 steps of the last bit: the bits of each drop name the parcels in it, so one
/// counted twice or lost shows at once
#[test]
fn the_bits_of_each_drop_name_its_parcels() {
    let field = Shape::ceiling().field();
    let mut s = Scene::new(rule(60.0, 0.005));
    let mut rng = 12_345_u64;
    let mut roll = || {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (rng >> 40) as f64 / 16_777_216.0
    };
    let mut owner: Vec<usize> = Vec::new();
    for k in 0..50 {
        let i = s.feed(from_raw(1 << k), [0.03 * roll(), 0.0, 0.03 * roll()]);
        assert_eq!(i, k);
        owner.push(i);
        if k % 7 == 6 || k == 49 {
            for _ in 0..3 {
                for j in s.step(&field, from_field()).joined {
                    assert_eq!(raw(j.mass), 1 << j.from, "a parcel gives what it had");
                    assert_eq!(owner[j.from], j.from, "a parcel joins once");
                    owner[j.from] = j.into;
                }
            }
        }
    }
    let drops = s.hanging();
    assert!(drops.len() > 3 && drops.len() < 40, "{} drops", drops.len());
    let mut all = 0;
    for &d in &drops {
        let want: i128 = (0..50)
            .filter(|&k| owner[k] == d)
            .map(|k| 1_i128 << k)
            .sum();
        assert_eq!(raw(s.sys.held_drop(d).expect("hangs").mass), want);
        assert_eq!(all & want, 0);
        all |= want;
    }
    assert_eq!(all, (1 << 50) - 1);
}

/// steps until the end of `steps`: particle `i` falls once, whole, with the mass `m`
fn falls_whole(
    s: &mut Scene,
    field: &ClosureSdf,
    held: HeldTarget<'_>,
    i: usize,
    m: Fix128,
    steps: usize,
) {
    let mut falls = Vec::new();
    for _ in 0..steps {
        let e = s.step(field, held);
        for f in &e.fallen {
            let age = s.sys.particles[f.particle].age;
            assert_eq!(age, Fix128::ZERO, "a drop's life begins with its fall");
        }
        falls.extend(e.fallen);
    }
    assert_eq!(falls.len(), 1, "one fall");
    assert_eq!(
        (falls[0].particle, falls[0].mass, falls[0].rest),
        (i, m, None)
    );
    assert!(s.sys.held_drop(i).is_none() && s.hanging().is_empty());
    assert_eq!(s.sys.particles[i].mass, m);
}

/// oracle: four ways above the limit with no parcel to stay: the whole drop falls, once, with its exact mass and no
/// rest named, also when every slot is taken
#[test]
fn above_the_limit_with_no_parcel_to_stay_the_whole_drop_falls() {
    let a = capillary(GAMMA, RHO);
    let unit = RHO * a.powi(3);
    let mass = |x: f64| Fix128::from_f64(x * unit);
    let plate = Shape::ceiling().field();
    for full in [false, true] {
        let scene = || {
            let mut s = Scene::new(rule(60.0, 0.018));
            if full {
                s.sys.max_particles = 1;
            }
            s
        };
        // a lone parcel heavier than the limit at an empty place
        let mut s = scene();
        let i = s.feed(mass(10.0), [0.0; 3]);
        falls_whole(&mut s, &plate, from_field(), i, mass(10.0), 3);
        // the declared tip shrinks under a drop
        let mut s = scene();
        assert!(s
            .hang(&plate, tip(2.0 * a), mass(10.0), [0.0; 3])
            .is_empty());
        falls_whole(&mut s, &plate, tip(0.8 * a), 0, mass(10.0), 2);
        // the shape shrinks under a drop: with a motion the limit is read in every step
        let mut s = scene();
        assert!(s.hang(&plate, from_field(), mass(7.0), [0.0; 3]).is_empty());
        let same = |p: V| Some(p);
        let stay = moved(&same);
        let shrinks = HeldTarget {
            holding: Holding::Field,
            motion: Some(&stay),
        };
        let bar = Shape::bar(0.3 * a).field();
        falls_whole(&mut s, &bar, shrinks, 0, mass(7.0), 2);
        // the soffit tilts, the drop runs again and is caught at the low edge, where the limit is lower
        let mut s = scene();
        let block = Shape::block([0.02, 0.01, 0.5], 0);
        let level = block.placed(turn([0.0, 0.0, 1.0], 0.0), [0.0, 0.01, 0.0]);
        let tilted = block.placed(turn([0.0, 0.0, 1.0], 0.5), [0.0, 0.01, 0.0]);
        assert!(s
            .hang(&level.field(), from_field(), mass(7.0), [0.0; 3])
            .is_empty());
        falls_whole(&mut s, &tilted.field(), from_field(), 0, mass(7.0), 120);
        // a parcel of several limits joins: one fall, then the rest, still above the limit, whole
        let mut s = scene();
        assert!(s.hang(&plate, from_field(), mass(1.0), [0.0; 3]).is_empty());
        let falls = s.hang(&plate, from_field(), mass(20.0), [0.0; 3]);
        assert_eq!(falls.len(), 1);
        assert_eq!((falls[0].particle, falls[0].rest), (0, Some(1)));
        let rest = mass(1.0) + mass(20.0) - falls[0].mass;
        falls_whole(&mut s, &plate, from_field(), 1, rest, 2);
    }
}

/// a box 40 x 20 x 40 mm, turned about the vertical and then tilted about x
fn tilted_box(half: V, tilt: f64, pick: usize) -> (Shape, support::M) {
    let (a, b) = (turn([1.0, 0.0, 0.0], tilt), turn([0.0, 1.0, 0.0], 0.5));
    let b = transpose(&b);
    let m = [0, 1, 2].map(|i| mul(&b, a[i]));
    (Shape::block(half, pick).placed(m, [0.0; 3]), m)
}

fn lowest(half: V, m: &support::M) -> f64 {
    let ends = [-1.0, 1.0];
    let mut low = f64::MAX;
    for i in ends {
        for j in ends {
            for k in ends {
                low = low.min(mul(m, [i * half[0], j * half[1], k * half[2]])[1]);
            }
        }
    }
    low
}

/// oracle: parcels sent off in 8 directions from the top of a box, level or tilted, thick or thinner than a drop's
/// foot, all end held at the lowest edge or corner and stay there; the field's normal on an edge does not matter
#[test]
fn water_runs_round_the_edges_to_the_lowest_place() {
    let mut read = 0;
    for thick in [0.01, 0.001] {
        let half = [0.02, thick, 0.02];
        for tilt in [0.0, 20.0_f64, 45.0] {
            for pick in [0, 1] {
                for per_second in [60_u32, 240, 960] {
                    let (shape, m) = tilted_box(half, tilt.to_radians(), pick);
                    let field = shape.field();
                    let mut s = Scene::new(rule(60.0, 1e-4));
                    s.dt = Fix128::from_ratio(1, i64::from(per_second));
                    let from: Vec<usize> = (0..8)
                        .map(|k| {
                            let t = PI / 4.0 * f64::from(k);
                            let start = mul(&m, [0.005 * t.cos(), half[1], 0.005 * t.sin()]);
                            let go = mul(&m, [1.5 * t.cos(), 0.0, 1.5 * t.sin()]);
                            let top = mul(&m, [0.0, 1.0, 0.0]);
                            s.touch(Fix128::from_f64(1e-9), start, top, go)
                        })
                        .collect();
                    // each parcel by itself: the reach is shorter than any way between two of them
                    let mut caught: Vec<Option<V>> = vec![None; 8];
                    let mut inside: Vec<usize> = from.clone();
                    for _ in 0..12 * per_second {
                        for j in s.step(&field, from_field()).joined {
                            inside[j.from] = j.into;
                        }
                    }
                    for (k, place) in caught.iter_mut().enumerate() {
                        let mut at = k;
                        while inside[at] != at {
                            at = inside[at];
                        }
                        *place = s.sys.held_drop(at).map(|d| f64s(d.place));
                    }
                    for _ in 0..200 {
                        assert!(s.step(&field, from_field()).running.is_empty());
                    }
                    for (k, place) in caught.iter().enumerate() {
                        let name = format!(
                            "thick {thick} tilt {tilt} pick {pick} dt 1/{per_second} way {k}"
                        );
                        let place = place.unwrap_or_else(|| panic!("{name}: not held"));
                        let up = place[1] - lowest(half, &m);
                        assert!(up.abs() < 1e-5, "{name}: {up} m above the lowest place");
                        read += 1;
                    }
                }
            }
        }
    }
    assert_eq!(read, 2 * 3 * 2 * 3 * 8);
}

/// oracle: with a normal read by differences over 1 mm to either side a low corner still holds. A difference reads one
/// face alone from `h (1 + cot(corner / 2))` along it on, where the foot of the other face's bisector passes the
/// stencil, so the drop hangs within that of the corner. The walls lean outward and inward
#[test]
fn a_corner_holds_with_a_normal_read_by_differences() {
    const H: f64 = 1e-3;
    let mut judged = 0;
    for corner in [60.0_f64, 90.0, 120.0] {
        let half = (corner / 2.0).to_radians();
        // the axis of the corner leans: at 60 degrees and a lean of 40 and 50 one wall faces up by 10 and 20 degrees
        for lean in [0.0_f64, 10.0, 25.0, 40.0, 50.0] {
            let side = |a: f64| {
                let a = lean.to_radians() + a;
                [0.02 * a.sin(), 0.02 * a.cos()]
            };
            let lowest_wall = (90.0 - corner / 2.0 - lean).to_radians();
            // no wall may be an underside that holds by itself (the held slope is 0.1) or lie below the corner
            if lowest_wall.sin() < 0.15 {
                continue;
            }
            let (right, left) = (side(half), side(-half));
            let top = [right[0] + left[0], right[1] + left[1]];
            let field = Shape::prism(vec![[0.0, 0.0], right, top, left], 0).field_by_differences(H);
            for (wall, out) in [(right, 1.0), (left, -1.0)] {
                let n = [out * wall[1] / 0.02, -out * wall[0] / 0.02, 0.0];
                let mut scene = Scene::new(rule(60.0, 0.018));
                let at = [0.6 * wall[0], 0.6 * wall[1], 0.0];
                scene.touch(Fix128::from_f64(1e-9), at, n, [0.0; 3]);
                let what = format!("corner {corner} lean {lean} wall {out}");
                for _ in 0..720 {
                    scene.step(&field, from_field());
                }
                let d = scene.sys.held_drop(0);
                let d = d.unwrap_or_else(|| panic!("{what}: not held"));
                let off = norm(f64s(d.place));
                let reads_both = H * (1.0 + 1.0 / half.tan());
                assert!(off < reads_both, "{what}: {off} m from the corner");
                for _ in 0..200 {
                    let e = scene.step(&field, from_field());
                    assert!(e.running.is_empty(), "{what}");
                }
                judged += 1;
            }
        }
    }
    // 60 degrees at every lean (the lowest wall at 10 degrees), 90 up to 25, 120 up to 10
    assert_eq!(judged, 2 * (5 + 3 + 2));
}

/// oracle: a low corner of 60 to 135 degrees, tilted, holds what runs down either side, and holds it still 200 steps
/// later; so does a foot narrower or wider than its top
#[test]
fn low_corners_of_every_angle_hold() {
    let mut shapes: Vec<(String, Vec<[f64; 2]>)> = Vec::new();
    for corner in [60.0_f64, 90.0, 120.0, 135.0] {
        let s = (90.0 - corner / 2.0).to_radians();
        let side = [0.015 * s.cos(), -0.015 + 0.015 * s.sin()];
        let p = vec![[0.0, -0.015], side, [0.0, 0.02], [-side[0], side[1]]];
        shapes.push((format!("corner {corner}"), p));
    }
    for lean in [-45.0_f64, -30.0, -10.0, 10.0, 30.0] {
        let w = 0.01 * lean.to_radians().tan();
        let p = vec![
            [-0.03 - w, -0.01],
            [0.03 + w, -0.01],
            [0.03 - w, 0.01],
            [-0.03 + w, 0.01],
        ];
        shapes.push((format!("lean {lean}"), p));
    }
    let (mut read, mut judged) = (0, 0);
    for (name, corners) in &shapes {
        for tilt in [0.0_f64, 2.0, 5.0, 10.0, 20.0] {
            for pick in [0, 1] {
                let (s, c) = tilt.to_radians().sin_cos();
                let p: Vec<[f64; 2]> = corners
                    .iter()
                    .map(|p| [c * p[0] - s * p[1], s * p[0] + c * p[1]])
                    .collect();
                let low = p.iter().map(|p| p[1]).fold(f64::MAX, f64::min);
                let field = Shape::prism(p.clone(), pick).field();
                for side in [1, 3] {
                    // caught beside a corner, a hundredth of the way to the lowest one: on the corner of a level top it would
                    // rightly stay
                    let at = [0, 1].map(|k| p[side][k] + 0.01 * (p[0][k] - p[side][k]));
                    let middle = [0.0, f64::midpoint(p[0][1], p[2][1])];
                    let out = [at[0] - middle[0], at[1] - middle[1]];
                    let l = out[0].hypot(out[1]);
                    let u = [out[0] / l, out[1] / l, 0.0];
                    let mut scene = Scene::new(rule(60.0, 0.018));
                    scene.touch(Fix128::from_f64(1e-9), [at[0], at[1], 0.0], u, [0.0; 3]);
                    let what = format!("{name} tilt {tilt} pick {pick} side {side}");
                    for _ in 0..720 {
                        scene.step(&field, from_field());
                    }
                    let d = scene.sys.held_drop(0);
                    let d = d.unwrap_or_else(|| panic!("{what}: not held"));
                    // on an underside flatter than the held slope (0.1) it may hang anywhere
                    let lowest = (0..4)
                        .min_by(|&a, &b| p[a][1].total_cmp(&p[b][1]))
                        .expect("four corners");
                    let flat = [1, 3].iter().any(|k| {
                        let q = p[(lowest + k) % 4];
                        let way = (q[0] - p[lowest][0]).hypot(q[1] - p[lowest][1]);
                        q[1] - low < 0.1 * way
                    });
                    if !flat {
                        judged += 1;
                        let up = d.place.y.to_f64() - low;
                        assert!(up.abs() < 1e-5, "{what}: {up} m above the corner");
                    }
                    for _ in 0..200 {
                        assert!(
                            scene.step(&field, from_field()).running.is_empty(),
                            "{what}"
                        );
                    }
                    let later = scene.sys.held_drop(0).expect("it still hangs").place;
                    assert!(
                        apart(f64s(later), f64s(d.place)) < PLACE,
                        "{what}: it crept"
                    );
                    read += 1;
                }
            }
        }
    }
    assert_eq!(read, shapes.len() * 5 * 2 * 2);
    assert!(judged > read / 2, "{judged} of {read} places compared");
}

/// oracle: on a slanting edge a parcel runs at `g sin(slope) / drag`, for three slopes and three steps
#[test]
fn along_a_slanting_edge_it_runs_at_the_speed_of_the_slope() {
    for degrees in [10.0_f64, 20.0, 35.0] {
        let t = degrees.to_radians();
        // a long box whose foot is the edge: its wall is z = 0.01, its underside y = -0.01 before the tilt
        let m = turn([0.0, 0.0, 1.0], t);
        let field = Shape::block([0.6, 0.01, 0.01], 0)
            .placed(m, [0.0; 3])
            .field();
        for per_second in [60, 240, 960] {
            let mut s = Scene::new(rule(60.0, 0.018));
            s.dt = Fix128::from_ratio(1, per_second);
            let start = mul(&m, [0.5, -0.009, 0.01]);
            let i = s.touch(Fix128::from_f64(1e-9), start, [0.0, 0.0, 1.0], [0.0; 3]);
            for _ in 0..2 * per_second {
                s.step(&field, from_field());
            }
            let v = f64s(s.sys.particles[i].velocity);
            let want = G * t.sin() / s.drag;
            assert!(
                (norm(v) / want - 1.0).abs() < 1e-3,
                "{degrees} degrees, 1/{per_second} s: {} m/s, not {want}",
                norm(v)
            );
            assert!(v[1] < 0.0, "downhill");
        }
    }
}

/// oracle: parcels caught 1, 2 and 3 mm above a square foot hang at one place, the foot's edge, with one limit; a drop
/// on a slope just below the held slope has not moved after 1,000 steps
#[test]
fn a_drop_hangs_at_the_edge_and_stays() {
    let foot = Shape::block([0.5; 3], 0).placed(turn([0.0, 1.0, 0.0], 0.0), [-0.5, 0.5, 0.0]);
    let field = foot.field();
    let mut found = Vec::new();
    for up in [0.001, 0.002, 0.003] {
        let mut s = Scene::new(rule(60.0, 0.018));
        s.touch(
            Fix128::from_f64(1e-9),
            [0.0, up, 0.0],
            [1.0, 0.0, 0.0],
            [0.0; 3],
        );
        s.step(&field, from_field());
        s.step(&field, from_field());
        let d = s.sys.held_drop(0).expect("it hangs");
        assert!(
            apart(f64s(d.place), [0.0; 3]) < 2.0 * PLACE,
            "{:?}",
            f64s(d.place)
        );
        found.push((f64s(d.place), d.limit.to_f64()));
    }
    for (p, l) in &found[1..] {
        assert!(apart(*p, found[0].0) < 2.0 * PLACE, "{found:?}");
        assert!((l / found[0].1 - 1.0).abs() < 1e-4, "{found:?}");
    }
    let t = 0.0995_f64.asin();
    let slope = Shape::block([0.5; 3], 0).placed(turn([0.0, 0.0, 1.0], t), [0.0, 0.5, 0.0]);
    let field = slope.field();
    let mut s = Scene::new(rule(60.0, 0.018));
    let low = 0.5 - 0.5 / t.cos();
    s.touch(
        Fix128::from_f64(1e-9),
        [0.0, low, 0.0],
        [t.sin(), -t.cos(), 0.0],
        [0.0; 3],
    );
    for _ in 0..3 {
        s.step(&field, from_field());
    }
    let place = f64s(s.sys.held_drop(0).expect("it hangs").place);
    for _ in 0..1000 {
        s.step(&field, from_field());
    }
    let later = f64s(s.sys.held_drop(0).expect("it still hangs").place);
    assert!(
        apart(place, later) < 2.0 * PLACE,
        "it crept {} m",
        apart(place, later)
    );
}

/// oracle: the edge turned up, a wall and a level top hold nothing
#[test]
fn what_does_not_point_down_holds_nothing() {
    let wall = Shape::new(|p| (p[0], [1.0, 0.0, 0.0]));
    let top = Shape::block([0.5; 3], 0).placed(turn([0.0, 1.0, 0.0], 0.0), [0.0, -0.5, 0.0]);
    // a knife's edge upward: two faces meeting at 90 degrees on top
    let knife = Shape::prism(vec![[0.0, 0.0], [-0.5, -0.5], [0.5, -0.5]], 0);
    for (name, shape, at, v) in [
        ("wall", wall, [3e-4, 0.0, 0.0], [-0.5, 0.0, 0.0]),
        ("top", top, [0.1, 3e-4, 0.0], [0.0, -0.1, 0.0]),
        ("knife", knife, [0.0, 3e-4, 0.0], [0.0, -0.1, 0.0]),
    ] {
        let mut s = Scene::new(rule(60.0, 0.018));
        s.put(Fix128::from_f64(1e-3), at, v);
        let field = shape.field();
        let mut landed = 0;
        for _ in 0..120 {
            let e = s.step(&field, from_field());
            landed += e.landed.len();
            assert!(e.held.is_empty() && s.sys.held_drop(0).is_none(), "{name}");
        }
        assert_eq!(landed, 1, "{name}");
    }
}

/// oracle: on the level top of a plate thinner than a drop's foot a parcel at rest stays on top and is not held
#[test]
fn water_on_a_thin_level_plate_stays_on_top() {
    for thick in [0.002, 0.0005] {
        let plate = Shape::block([0.05, thick / 2.0, 0.05], 0);
        let field = plate.field();
        let mut s = Scene::new(rule(60.0, 0.018));
        let top = [0.0, thick / 2.0, 0.0];
        s.touch(Fix128::from_f64(1e-6), top, [0.0, 1.0, 0.0], [0.0; 3]);
        for _ in 0..300 {
            let e = s.step(&field, from_field());
            assert!(e.held.is_empty(), "held through a plate of {thick} m");
        }
        let y = s.sys.particles[0].position.y.to_f64();
        assert!(
            (y - thick / 2.0).abs() < PLACE,
            "{y} on a plate of {thick} m"
        );
    }
}

/// oracle: a drop does not reach through air or through a solid, and does reach along one unbroken bar
#[test]
fn drops_join_only_along_the_solid() {
    let bar = |half: [f64; 2], at: [f64; 2]| {
        Shape::block([half[0], half[1], 0.5], 0)
            .placed(turn([0.0, 1.0, 0.0], 0.0), [at[0], at[1], 0.0])
    };
    let m = Fix128::from_f64(1e-9);
    // (shape, two places, do they join, reach)
    let mut cases = Vec::new();
    for (gap, thick) in [(0.010, 0.010), (0.002, 0.016)] {
        // the upper bar's foot at y = 0, the lower bar's `gap + thick` below it
        let two = Shape::union(vec![
            bar([0.03, 0.005], [0.0, 0.005]),
            bar([0.03, thick / 2.0], [0.0, -gap - thick / 2.0]),
        ]);
        cases.push((two, [0.0; 3], [0.0, -gap - thick, 0.0], false));
    }
    let legs = Shape::union(vec![
        bar([0.003, 0.02], [-0.008, 0.02]),
        bar([0.003, 0.02], [0.008, 0.02]),
    ]);
    cases.push((legs, [-0.0052, 0.0, 0.0], [0.0052, 0.0, 0.0], false));
    let one = bar([0.03, 0.02], [0.0, 0.02]);
    cases.push((one.clone(), [-0.0052, 0.0, 0.0], [0.0052, 0.0, 0.0], true));
    cases.push((one.clone(), [-0.0096, 0.0, 0.0], [0.0096, 0.0, 0.0], true));
    // a slot of 2.4 mm, wider than half a foot: in the middle of the way, and at a quarter of it
    for middle in [0.0, -0.00195] {
        let half = 0.01;
        let slot = Shape::union(vec![
            bar([half, 0.02], [middle - 0.0012 - half, 0.02]),
            bar([half, 0.02], [middle + 0.0012 + half, 0.02]),
        ]);
        cases.push((slot, [-0.0039, 0.0, 0.0], [0.0039, 0.0, 0.0], false));
    }
    // a step of 0.8 mm on a way of 4 mm: steeper than the 0.1 a drop hangs under, though the solid is never far; the
    // upper place is far enough from the step that the point below it is nearer to its own face
    let stair = Shape::union(vec![one, bar([0.015, 0.01], [-0.015, 0.0092])]);
    cases.push((stair, [-0.0008, -0.0008, 0.0], [0.0032, 0.0, 0.0], false));
    for (k, (shape, a, b, join)) in cases.into_iter().enumerate() {
        let field = shape.field();
        let mut s = Scene::new(rule(60.0, 0.025));
        s.hang(&field, from_field(), m, a);
        s.hang(&field, from_field(), m, b);
        assert_eq!(s.hanging().len(), if join { 1 } else { 2 }, "case {k}");
    }
}

/// oracle: parcels arriving evenly at random on a line hang no closer than the reach, and as many as Renyi's constant
/// 0.7476 says: `0.7476 (L + r) / r - 0.2524` on average, with a variance of 0.0382 (L + r) / r
#[test]
fn a_full_line_is_spaced_as_renyi_says() {
    let field = Shape::ceiling().field();
    let reach = 0.0181;
    let mut s = Scene::new(rule(60.0, reach));
    let mut rng = 99_u64;
    for _ in 0..30 {
        for _ in 0..100 {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            s.feed(
                from_raw(1 << 20),
                [(rng >> 40) as f64 / 16_777_216.0, 0.0, 0.0],
            );
        }
        s.step(&field, from_field());
        s.step(&field, from_field());
    }
    s.step(&field, from_field());
    let place = |&i: &usize| s.sys.held_drop(i).expect("hangs").place.x.to_f64();
    let mut x: Vec<f64> = s.hanging().iter().map(place).collect();
    x.sort_by(f64::total_cmp);
    for w in x.windows(2) {
        assert!(w[1] - w[0] >= reach - PLACE, "{} m apart", w[1] - w[0]);
    }
    let cars = (1.0 + reach) / reach;
    let (mean, sd) = (0.7476 * cars - 0.2524, (0.0382 * cars).sqrt());
    assert!(
        (x.len() as f64 - mean).abs() < 3.0 * sd + 1.0,
        "{} drops, {mean} expected",
        x.len()
    );
    assert_eq!(s.mass(), 3000 << 20);
}

/// oracle: the same arrivals listed in three orders give the same places and masses, bit for bit; a parcel exactly
/// between two drops goes to the one with the smaller place
#[test]
fn the_order_of_the_list_does_not_matter() {
    let field = Shape::ceiling().field();
    let run = |order: &[usize]| {
        let mut s = Scene::new(rule(60.0, 0.006));
        for x in [-0.004, 0.004] {
            s.hang(&field, from_field(), from_raw(1 << 40), [x, 0.0, 0.0]);
        }
        for &k in order {
            // the first is half way between the two drops, the others lie in a cluster beyond them
            let x = if k == 0 {
                0.0
            } else {
                0.011 + 0.0011 * k as f64
            };
            s.feed(from_raw(1 << k), [x, 0.0, 0.0]);
        }
        for _ in 0..3 {
            s.step(&field, from_field());
        }
        let mut all: Vec<(i128, i128)> = Vec::new();
        for i in s.hanging() {
            let d = s.sys.held_drop(i).expect("hangs");
            all.push((raw(d.place.x), raw(d.mass)));
        }
        all.sort_unstable();
        all
    };
    let forward: Vec<usize> = (0..12).collect();
    let back: Vec<usize> = (0..12).rev().collect();
    let mixed: Vec<usize> = (0..12).map(|k| (k * 5 + 3) % 12).collect();
    let first = run(&forward);
    assert!(first.len() > 3);
    assert_eq!(
        first[0].1,
        (1 << 40) + 1,
        "the parcel in the middle went to the smaller place"
    );
    assert_eq!(run(&back), first);
    assert_eq!(run(&mixed), first);
}

/// oracle: any other step, a death and a new life in the slot leave the particle free
#[test]
fn a_slot_does_not_keep_an_old_drop() {
    let field = Shape::ceiling().field();
    let m = Fix128::from_f64(1e-9);
    let held = || {
        let mut s = Scene::new(rule(60.0, 0.018));
        s.sys.add_emitter(ParticleEmitter::new(
            fix([0.0, -5.0, 0.0]),
            fix([0.0, -1.0, 0.0]),
            Fix128::ZERO,
            Fix128::ZERO,
            Fix128::ONE,
            Fix128::ONE,
            Fix128::ONE,
        ));
        s.hang(&field, from_field(), m, [0.0; 3]);
        assert!(s.sys.held_drop(0).is_some());
        s
    };
    let mut s = held();
    s.sys.step(s.dt, &mut s.rng);
    assert!(s.sys.held_drop(0).is_none());
    let mut s = held();
    let targets = [LandingTarget::Field(&field)];
    s.sys
        .step_with_landing(s.dt, &mut s.rng, &targets, Fix128::from_f64(TRAVEL), 0)
        .expect("no walls");
    assert!(s.sys.held_drop(0).is_none());
    let mut s = held();
    let place = s.sys.particles[0].position;
    s.sys.particles[0] = Particle::new(place, fix([0.0, -1.0, 0.0]), Fix128::ONE, m);
    assert!(s.sys.held_drop(0).is_none(), "a new life at the same place");
    let mut s = held();
    s.sys.particles[0].alive = false;
    assert!(s.sys.held_drop(0).is_none());
    s.step(&field, from_field());
    s.sys.particles[0].alive = true;
    assert!(s.sys.held_drop(0).is_none(), "revived");
}

/// oracle: over joining, falls, a tilt, a target that goes away, deaths and refused steps, the living mass and what the
/// step reports as lost are what the test gave, bit for bit after every step; a refused step changes nothing
#[test]
fn no_step_loses_mass() {
    let a = capillary(GAMMA, RHO);
    let plate = Shape::ceiling().field();
    let block = Shape::block([0.03, 0.01, 0.5], 0);
    let at = |t: f64| {
        block
            .placed(turn([0.0, 0.0, 1.0], t), [0.0, 0.01, 0.0])
            .field()
    };
    let (level, tilted) = (at(0.0), at(0.4));
    let away = Shape::new(|p| (p[1] + 1000.0, [0.0, 1.0, 0.0])).field();
    let mut s = Scene::new(rule(60.0, 0.008));
    let (mut given, mut lost, mut rng) = (0_i128, 0_i128, 5_u64);
    let (mut falls, mut joins, mut runs, mut refused, mut died) = (0, 0, 0, 0, 0);
    for n in 0..600 {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let m = from_raw(i128::from(rng >> 14));
        if n < 500 {
            let i = s.feed(
                m,
                [((rng >> 40) as f64 / 16_777_216.0 - 0.5) * 0.05, 0.0, 0.0],
            );
            if n % 9 == 0 {
                s.sys.particles[i].lifetime = Fix128::from_ratio(1, 100);
            }
            given += raw(m);
        }
        let field = match n / 100 {
            0 | 1 => &plate,
            2 | 4 => &level,
            3 => &tilted,
            _ => &away,
        };
        if n % 50 == 7 {
            let before = s.sys.state_digest(&s.rng);
            let r = s.try_step(field, tip(10.0 * a));
            assert_eq!(r.expect_err("no such tip"), HoldRefusal::Tip(0));
            assert_eq!(s.sys.state_digest(&s.rng), before);
            refused += 1;
        }
        let e = s.step(field, from_field());
        lost += e
            .expired
            .iter()
            .chain(&e.enclosed)
            .map(|l| raw(l.mass))
            .sum::<i128>();
        assert_eq!(s.mass() + lost, given, "after step {n}");
        falls += e.fallen.len();
        joins += e.joined.len();
        runs += e.running.len();
        died += e.expired.len();
        let mut hanging = s.hanging();
        hanging.dedup();
        for f in &e.fallen {
            assert!(!hanging.contains(&f.particle) && s.sys.particles[f.particle].alive);
        }
    }
    assert!(
        falls > 10 && joins > 100 && runs > 0 && refused == 12 && died > 10,
        "falls {falls} joins {joins} runs {runs} refused {refused} died {died}"
    );
    assert!(s.hanging().is_empty(), "the target went away");
}

/// oracle: with every target set to drip the step is `step_with_run_off`, bit for bit, over a rain on a box
#[test]
fn without_holding_it_is_the_run_off_step() {
    let (shape, _) = tilted_box([0.2, 0.05, 0.2], 0.3, 0);
    let field = shape.field();
    let rain = || {
        let mut sys = ParticleSystem::new(64, fix([0.0, -G, 0.0]));
        sys.add_emitter(ParticleEmitter::new(
            fix([0.0, 0.8, 0.0]),
            fix([0.0, -1.0, 0.0]),
            Fix128::from_ratio(1, 2),
            Fix128::from_int(50),
            Fix128::ONE,
            Fix128::from_int(3),
            Fix128::from_f64(1e-5),
        ));
        (sys, DeterministicRng::new(3))
    };
    let ((mut a, mut ra), (mut b, mut rb)) = (rain(), rain());
    let targets = [LandingTarget::Field(&field)];
    let run_off = RunOff {
        drag: Fix128::from_int(6),
        drip_cos: Fix128::from_ratio(1, 2),
    };
    let (dt, travel) = (Fix128::from_ratio(1, 60), Fix128::from_f64(TRAVEL));
    let (mut landed, mut dripped) = (0, 0);
    for n in 0..600 {
        let x = a
            .step_with_run_off(dt, &mut ra, &targets, travel, run_off)
            .expect("no walls");
        let held = [HeldTarget::default()];
        let y = b
            .step_with_held_drops(
                dt,
                &mut rb,
                &targets,
                &held,
                travel,
                run_off,
                &rule(60.0, 0.018),
            )
            .expect("nothing to refuse");
        assert_eq!((&x.landed, &x.dripped), (&y.landed, &y.dripped), "step {n}");
        assert_eq!(a.state_digest(&ra), b.state_digest(&rb), "step {n}");
        landed += x.landed.len();
        dripped += x.dripped.len();
    }
    assert!(
        landed > 100 && dripped > 50,
        "{landed} landed, {dripped} dripped"
    );
}

/// the state after 300 steps of a rain on two boxes, one of them holding
const HELD_DIGEST: &str = "3b1340ea20a4c776c4f241cb0022a36692ef30001cd7493bbb6f62aa542155e9";

/// the pinned bits of a rain that runs off, joins, hangs and falls, the same on every platform
#[test]
fn held_rain_digest_is_pinned() {
    let (shape, _) = tilted_box([0.05, 0.01, 0.05], 0.3, 0);
    let field = shape.field();
    let mut s = Scene::new(rule(60.0, 0.018));
    s.sys.add_emitter(ParticleEmitter::new(
        fix([0.0, 0.2, 0.0]),
        fix([0.0, -1.0, 0.0]),
        Fix128::from_ratio(1, 2),
        Fix128::from_int(130),
        Fix128::ONE,
        Fix128::from_int(20),
        Fix128::from_f64(1.2e-5),
    ));
    let (mut joined, mut fallen) = (0, 0);
    for _ in 0..300 {
        let e = s.step(&field, from_field());
        joined += e.joined.len();
        fallen += e.fallen.len();
    }
    assert!(joined > 50 && fallen > 3, "{joined} joined, {fallen} fell");
    let hex: String = s
        .sys
        .state_digest(&s.rng)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    println!("held rain digest {hex}");
    assert_eq!(hex, HELD_DIGEST);
}

/// oracle: every value a rule, a target or a step refuses, on both sides of its bound
#[test]
fn values_out_of_range_are_refused() {
    let a = capillary(GAMMA, RHO);
    let of = |g, r, t, h, reach| rule_of(g, r, t, h, reach, 8).map(|_| ());
    assert_eq!(of(GAMMA, RHO, 60.0, 0.1, 0.018), Ok(()));
    for bad in [0.0, -1.0] {
        assert_eq!(
            of(bad, RHO, 60.0, 0.1, 0.018),
            Err(HoldRefusal::SurfaceTension)
        );
        assert_eq!(of(GAMMA, bad, 60.0, 0.1, 0.018), Err(HoldRefusal::Density));
        assert_eq!(of(GAMMA, RHO, 60.0, 0.1, bad), Err(HoldRefusal::Reach));
        assert_eq!(
            of(GAMMA, RHO, 60.0, bad, 0.018),
            Err(HoldRefusal::HeldSlope)
        );
    }
    assert_eq!(
        of(GAMMA, RHO, 60.0, 1.0, 0.018),
        Err(HoldRefusal::HeldSlope)
    );
    for (angle, fits) in [(0.99, false), (1.01, true), (89.99, true), (90.01, false)] {
        let want = if fits {
            Ok(())
        } else {
            Err(HoldRefusal::ContactAngle)
        };
        assert_eq!(of(GAMMA, RHO, angle, 0.1, 0.018), want, "{angle} degrees");
    }
    let field = Shape::ceiling().field();
    for (r, fits) in [
        (0.4242, false),
        (0.4244, true),
        (2.5454, true),
        (2.5457, false),
    ] {
        let got = Scene::new(rule(60.0, 0.018))
            .try_step(&field, tip(r * a))
            .map(|_| ());
        let want = if fits {
            Ok(())
        } else {
            Err(HoldRefusal::Tip(0))
        };
        assert_eq!(got, want, "a tip of {r}");
    }
    // the foot at 30 degrees, 2.301 a, against the reach of the fields: a from the length of gravity
    for (foot, fits) in [(0.999, true), (1.001, false)] {
        let mut s = Scene::new(rule(30.0, 0.018));
        let wanted_a = foot * TRAVEL / FOOT[0].1;
        s.sys.gravity = fix([0.0, -GAMMA / (RHO * wanted_a * wanted_a), 0.0]);
        let got = s.try_step(&field, from_field()).map(|_| ());
        assert_eq!(
            got,
            if fits { Ok(()) } else { Err(HoldRefusal::Foot) },
            "{foot}"
        );
    }
    let mut s = Scene::new(rule(60.0, 0.018));
    s.sys.gravity = fix([0.0; 3]);
    let got = s.try_step(&field, from_field()).map(|_| ());
    assert_eq!(got, Err(HoldRefusal::Gravity));
    let query = |_| None;
    let targets = [LandingTarget::Query(&query)];
    let mut s = Scene::new(rule(60.0, 0.018));
    let mut step_far = |held: &[HeldTarget<'_>], travel: f64| {
        let run_off = RunOff {
            drag: Fix128::ONE,
            drip_cos: Fix128::ONE,
        };
        let travel = Fix128::from_f64(travel);
        s.sys
            .step_with_held_drops(s.dt, &mut s.rng, &targets, held, travel, run_off, &s.rule)
            .map(|_| ())
    };
    // no reach at all or a negative one, whether a target holds or not
    for held in [from_field(), HeldTarget::default()] {
        for travel in [0.0, -TRAVEL] {
            assert_eq!(step_far(&[held], travel), Err(HoldRefusal::MaxTravel));
        }
    }
    let mut step = |held: &[HeldTarget<'_>]| step_far(held, TRAVEL);
    assert_eq!(step(&[from_field()]), Err(HoldRefusal::Query(0)));
    assert_eq!(step(&[tip(a)]), Err(HoldRefusal::Query(0)));
    assert_eq!(step(&[HeldTarget::default()]), Ok(()));
    assert_eq!(step(&[]), Err(HoldRefusal::Targets));
    assert_eq!(step(&[HeldTarget::default(); 2]), Err(HoldRefusal::Targets));
    assert_eq!(HeldTarget::default().holding, Holding::Drips);
}

/// oracle: past the number of drops the caller allows, a parcel drips as without holding
#[test]
fn beyond_the_allowed_number_a_parcel_drips() {
    let field = Shape::ceiling().field();
    let mut s = Scene::new(rule_of(GAMMA, RHO, 60.0, 0.1, 0.005, 2).expect("a rule in range"));
    let mut dripped = 0;
    for x in [0.0, 0.01, 0.02] {
        s.feed(Fix128::from_f64(1e-9), [x, 0.0, 0.0]);
        for _ in 0..3 {
            dripped += s.step(&field, from_field()).dripped.len();
        }
    }
    assert_eq!((s.hanging(), dripped), (vec![0, 1], 1));
}

/// oracle: within the reach means nearer than the reach: a parcel exactly that far away hangs by itself, one 2^-30 m
/// nearer joins
#[test]
fn a_parcel_exactly_at_the_reach_hangs_by_itself() {
    let field = Shape::ceiling().field();
    let reach = 1.0 / 128.0;
    for (x, drops) in [(reach, 2), (reach - 1.0 / f64::from(1 << 30), 1)] {
        let mut s = Scene::new(rule(60.0, reach));
        for at in [0.0, x] {
            s.hang(&field, from_field(), from_raw(1 << 40), [at, 0.0, 0.0]);
        }
        assert_eq!(s.hanging().len(), drops, "{x} m apart");
    }
}

/// oracle: between two drops within its reach a parcel goes to the nearer one, on whichever side that is
#[test]
fn a_parcel_joins_the_nearest_drop() {
    let field = Shape::ceiling().field();
    for (x, nearer) in [(0.001, 1), (-0.001, 0)] {
        let mut s = Scene::new(rule(60.0, 0.008));
        for at in [-0.005, 0.005] {
            s.hang(&field, from_field(), from_raw(1 << 40), [at, 0.0, 0.0]);
        }
        s.hang(&field, from_field(), from_raw(1), [x, 0.0, 0.0]);
        let masses = [0, 1].map(|i| raw(s.sys.held_drop(i).expect("hangs").mass));
        let mut want = [1_i128 << 40; 2];
        want[nearer] += 1;
        assert_eq!(masses, want, "a parcel at {x} m");
    }
}

/// oracle: of two parcels that arrive at one place in one step the lighter one is the drop, whatever their slots and
/// their ages left
#[test]
fn of_two_at_one_place_the_lighter_becomes_the_drop() {
    let field = Shape::ceiling().field();
    for lighter in [0, 1] {
        for long in [0, 1] {
            let mut s = Scene::new(rule(60.0, 0.008));
            for i in 0..2 {
                s.feed(from_raw(if i == lighter { 1 } else { 2 }), [0.0; 3]);
                s.sys.particles[i].lifetime = Fix128::from_int(if i == long { 200 } else { 100 });
            }
            for _ in 0..3 {
                s.step(&field, from_field());
            }
            assert_eq!(s.hanging(), [lighter]);
            assert_eq!(raw(s.sys.held_drop(lighter).expect("hangs").mass), 3);
        }
    }
}

/// oracle: a parcel whose life ends in the step in which it would begin to hang or join is reported as expired, once,
/// and neither hangs nor gives its mass to a drop
#[test]
fn a_parcel_that_dies_on_its_way_does_not_arrive() {
    let field = Shape::ceiling().field();
    let (m, big) = (from_raw(1 << 20), from_raw(1 << 40));
    for beside_a_drop in [false, true] {
        let arrives = |lifetime: Option<Fix128>| {
            let mut s = Scene::new(rule(60.0, 0.008));
            if beside_a_drop {
                s.hang(&field, from_field(), big, [0.0; 3]);
            }
            let i = s.feed(m, [0.001, 0.0, 0.0]);
            if let Some(l) = lifetime {
                s.sys.particles[i].lifetime = l;
            }
            let e = [(); 2].map(|()| s.step(&field, from_field()));
            (s, i, e)
        };
        // left alone it lands in the first step and arrives in the second
        let (s, i, [first, second]) = arrives(None);
        assert_eq!((first.landed.len(), first.expired.len()), (1, 0));
        let came = second.held.contains(&i) || second.joined.iter().any(|j| j.from == i);
        assert!(came, "it arrives in its second step");
        let (one, two) = (s.dt, s.dt + s.dt);
        let (s, i, [first, second]) = arrives(Some(one + (two - one).half()));
        assert_eq!((first.landed.len(), first.expired.len()), (1, 0));
        assert_eq!(second.expired.len(), 1);
        assert_eq!((second.expired[0].particle, second.expired[0].mass), (i, m));
        assert!(second.held.is_empty() && second.joined.is_empty());
        assert!(!s.sys.particles[i].alive && s.sys.held_drop(i).is_none());
        let left = if beside_a_drop { raw(big) } else { 0 };
        assert_eq!(s.mass(), left);
    }
}

/// oracle: beside a target that holds from its field, a declared tip keeps its own limit: the same mass and basis as
/// when the tip is the only target
#[test]
fn each_target_holds_in_its_own_way() {
    let r = 0.8 * capillary(GAMMA, RHO);
    let m = Fix128::from_f64(1e-9);
    let plate = Shape::ceiling();
    let mut alone = Scene::new(rule(60.0, 0.008));
    alone.hang(&plate.field(), tip(r), m, [0.0; 3]);
    let alone = alone.sys.held_drop(0).expect("hangs");
    let far = plate
        .placed(turn([0.0, 1.0, 0.0], 0.0), [0.0, 5.0, 0.0])
        .field();
    let near = plate.field();
    let mut s = Scene::new(rule(60.0, 0.008));
    s.feed(m, [0.0; 3]);
    let run_off = RunOff {
        drag: Fix128::from_int(30),
        drip_cos: Fix128::from_ratio(1, 2),
    };
    let mut hung = 0;
    for _ in 0..3 {
        // the plate 5 m up lies over the tip's: a parcel is inside the near one only
        let (dt, travel) = (s.dt, Fix128::from_f64(TRAVEL));
        s.sys
            .step_with_held_drops(
                dt,
                &mut s.rng,
                &[LandingTarget::Field(&far), LandingTarget::Field(&near)],
                &[from_field(), tip(r)],
                travel,
                run_off,
                &s.rule,
            )
            .expect("nothing is refused");
        // from the step on in which it begins to hang, not only after a tip has been read again
        if let Some(d) = s.sys.held_drop(0) {
            assert_eq!((d.target, d.limit_basis), (1, LimitBasis::Tip));
            assert_eq!(d.limit, alone.limit);
            hung += 1;
        }
    }
    assert!(hung > 1, "it hung in {hung} of the 3 steps");
}

/// a field whose pieces come too near its surface to be read to any depth, from its read number `last` on
struct Closing {
    field: ClosureSdf,
    asked: AtomicUsize,
    last: usize,
}

impl SdfField for Closing {
    fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
        self.field.distance(x, y, z)
    }

    fn normal(&self, x: f32, y: f32, z: f32) -> (f32, f32, f32) {
        self.field.normal(x, y, z)
    }

    fn walled(&self) -> bool {
        true
    }

    fn wall_clearance(&self) -> f32 {
        if self.asked.fetch_add(1, Ordering::Relaxed) < self.last {
            1.0
        } else {
            0.0
        }
    }
}

/// oracle: a field that cannot be trusted any more from its n-th question on: for every n within the step the step is
/// refused, whether a drop hangs, a parcel runs, one lands, one joins or one drips, and not a bit has changed; for every
/// n beyond it the step is the one of the field that stays readable
#[test]
fn a_field_that_stops_being_readable_refuses_the_step_at_every_read() {
    let block = Shape::block([0.03, 0.01, 0.5], 0);
    let of = |last| Closing {
        field: block.field(),
        asked: AtomicUsize::new(0),
        last,
    };
    let m = Fix128::from_f64(1e-6);
    let stay = |p: V| Some(p);
    let stay = moved(&stay);
    let still = HeldTarget {
        holding: Holding::Field,
        motion: Some(&stay),
    };
    // without a landing the parcel that runs is the last one read, and no later one meets the refusal for it
    for (held, lands) in [
        (from_field(), true),
        (still, true),
        (HeldTarget::default(), true),
        (HeldTarget::default(), false),
    ] {
        let run = |s: &mut Scene, field: &Closing| {
            let run_off = RunOff {
                drag: Fix128::from_int(30),
                drip_cos: Fix128::from_ratio(1, 2),
            };
            s.sys.step_with_held_drops(
                s.dt,
                &mut s.rng,
                &[LandingTarget::Field(field)],
                &[held],
                Fix128::from_f64(TRAVEL),
                run_off,
                &s.rule,
            )
        };
        let mut s = Scene::new(rule(60.0, 0.008));
        let holds = held.holding == Holding::Field;
        if holds {
            // two that hang
            for x in [-0.02, 0.0] {
                s.hang(&block.field(), held, m, [x, -0.01, 0.0]);
            }
            // one that joins the first in the step under test, one that begins to hang
            for x in [-0.019, 0.02] {
                s.feed(m, [x, -0.01, 0.0]);
            }
        }
        // one that runs on top, or begins to
        s.touch(m, [0.0, 0.01, 0.0], [0.0, 1.0, 0.0], [0.1, 0.0, 0.0]);
        s.step(&block.field(), held);
        // and one that lands
        if lands {
            s.touch(m, [0.01, 0.01, 0.0], [0.0, 1.0, 0.0], [0.0; 3]);
        }
        let before = s.sys.state_digest(&s.rng);
        let hung = s.hanging();
        let whole = of(usize::MAX);
        let (sys, rng) = (s.sys.clone(), s.rng.clone());
        let want = run(&mut s, &whole).expect("a readable field");
        let after = s.sys.state_digest(&s.rng);
        assert_eq!(want.landed.len(), usize::from(lands));
        if holds {
            assert_eq!((want.held.len(), want.joined.len()), (1, 1));
        }
        let asked = whole.asked.load(Ordering::Relaxed);
        assert!(asked > if lands { 8 } else { 2 }, "{asked} questions");
        let set_back = |s: &mut Scene| {
            s.sys.clone_from(&sys);
            s.rng = rng.clone();
        };
        for last in 0..asked {
            set_back(&mut s);
            let got = run(&mut s, &of(last));
            assert!(
                matches!(
                    got,
                    Err(HoldRefusal::Landing(LandingRefusal::Walled {
                        target: 0,
                        ..
                    }))
                ),
                "refused from question {last} of {asked} on: {got:?}"
            );
            assert_eq!(s.sys.state_digest(&s.rng), before, "question {last}");
            assert_eq!(s.hanging(), hung, "question {last}");
        }
        set_back(&mut s);
        assert_eq!(run(&mut s, &of(asked)), Ok(want));
        assert_eq!(s.sys.state_digest(&s.rng), after);
    }
}
