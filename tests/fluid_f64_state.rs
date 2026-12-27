//! The fluid in doubles as a type: what it refuses, that a refused step leaves the state as it was, how a state is
//! stored and taken again, and how a run goes over from the law in fixed point.
//!
//! oracle: a step taken over from the law in fixed point is compared with `fluid_f64/reference.rs`, which works it out
//! from the equations; every limit is tried from both sides.
//!
//! Author: Moroya Sakamoto
#![cfg(feature = "std")]
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: one step evaluated in f64 with an error bound, outside the engine"
)]

#[path = "fluid_f64/ball.rs"]
#[allow(
    dead_code,
    reason = "shared with tests/analytic_fluid_f64.rs, which reads the rest"
)]
mod ball;
#[path = "fluid_f64/reference.rs"]
#[allow(
    dead_code,
    reason = "shared with tests/analytic_fluid_f64.rs, which reads the rest"
)]
mod reference;

use alice_physics_core::fluid::{
    DampingRate, Fluid, FluidConfig, FrictionCoefficient, PeriodicAxis,
};
use alice_physics_core::fluid_boundary_map::BoundaryMap;
use alice_physics_core::fluid_f64::{
    FluidF64, FluidF64Refusal as Refusal, FluidF64Size as Size, FluidF64Unsupported as Not,
    FLUID_F64_SEMANTICS_ID, FLUID_F64_STATE_MARK,
};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use ball::Ball;
use reference::{holds, Floor, Law, Settings, SPACING, V};

/// The distance a field answers at a place
type Distance = dyn Fn(f32, f32, f32) -> f32 + Send + Sync;

const USUAL: Settings = Settings {
    gravity: -7.6,
    viscosity: 1.0,
    cohesion: 0.01,
    softening: 0.01,
    height: 0.0,
    in_field: false,
};

fn fix(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}
fn vec3(v: V) -> Vec3Fix {
    Vec3Fix::new(fix(v[0]), fix(v[1]), fix(v[2]))
}
fn f64s(v: Vec3Fix) -> V {
    [v.x.to_f64(), v.y.to_f64(), v.z.to_f64()]
}
fn dt() -> Fix128 {
    Fix128::from_ratio(1, 60)
}
fn spacings(n: i64) -> Fix128 {
    Fix128::from_ratio(53 * n, 1000)
}

/// A floor `y = height + slope x`, its height given by the solid's position or written into the field's formula
fn floor_of(height: f64, in_field: bool, slope: f32) -> SdfCollider {
    let inside = if in_field { height as f32 } else { 0.0 };
    let outside = if in_field { 0.0 } else { height };
    let long = (1.0 + slope * slope).sqrt();
    SdfCollider::new_static(
        Box::new(ClosureSdf::new(
            move |x, y, _| (y - inside - slope * x) / long,
            move |_, _, _| (-slope / long, 1.0 / long, 0.0),
        )),
        Vec3Fix::new(Fix128::ZERO, fix(outside), Fix128::ZERO),
        QuatFix::IDENTITY,
    )
    .expect("a field without walls")
}

fn config(of: &Settings) -> FluidConfig {
    let ratio = |x: f64| Fix128::from_ratio((x * 1000.0).round() as i64, 1000);
    FluidConfig {
        kernel_radius: spacings(2),
        rest_spacing: spacings(1),
        particle_mass: FluidConfig::lattice_mass(Fix128::from_int(1000), spacings(2), spacings(1)),
        substeps: 1,
        iterations: 4,
        gravity: Vec3Fix::new(Fix128::ZERO, ratio(of.gravity), Fix128::ZERO),
        viscosity: ratio(of.viscosity),
        surface_tension: ratio(of.cohesion),
        epsilon: ratio(of.softening),
        vorticity_strength: Fix128::ZERO,
        ..FluidConfig::default()
    }
}

fn made(of: &Settings, x: &[V], v: &[V]) -> Result<FluidF64, Refusal> {
    FluidF64::new(
        &config(of),
        &floor_of(of.height, of.in_field, 0.0),
        fix(of.height),
        x,
        v,
    )
}

/// `n` particles near the lattice, 25 to a layer, `low` above the floor, thrown a little
fn body(n: usize, low: f64) -> (Vec<V>, Vec<V>) {
    let mut seed = 11_u64;
    let mut random = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as f64 / (1_u64 << 31) as f64 - 0.5
    };
    (0..n)
        .map(|i| {
            let at = [i % 5, i / 25, i / 5 % 5].map(|k| k as f64 * SPACING);
            (
                [
                    at[0] - 2.0 * SPACING + 1e-3 * random(),
                    at[1] + low + 1e-3 * random(),
                    at[2] - 2.0 * SPACING + 1e-3 * random(),
                ],
                [random(), -1.0 + 0.1 * random(), random()],
            )
        })
        .unzip()
}

fn bits(of: &[V]) -> Vec<u64> {
    of.iter().flatten().map(|c| c.to_bits()).collect()
}

/// Whatever the bound of the momentum was not derived for is refused by its name when the body is made
#[test]
fn what_this_law_does_not_take_is_refused_by_name() {
    let (x, v) = body(60, 0.03);
    let good = config(&USUAL);
    let with = |change: &dyn Fn(&mut FluidConfig)| {
        let mut c = config(&USUAL);
        change(&mut c);
        FluidF64::new(&c, &floor_of(0.0, false, 0.0), Fix128::ZERO, &x, &v).err()
    };
    let tiny = Fix128 { hi: 0, lo: 1 };
    let axis = PeriodicAxis::new(Fix128::ZERO, Fix128::ONE);
    assert!(axis.is_some(), "an axis with a period");
    let rows: Vec<(Not, Option<Refusal>)> = vec![
        (Not::Substeps, with(&|c| c.substeps = 2)),
        (Not::Substeps, with(&|c| c.substeps = 0)),
        (Not::Passes, with(&|c| c.iterations = 5)),
        (Not::Passes, with(&|c| c.iterations = 3)),
        (
            Not::Kernel,
            with(&|c| c.kernel_radius = c.kernel_radius + tiny),
        ),
        (
            Not::Kernel,
            with(&|c| c.rest_spacing = c.rest_spacing + tiny),
        ),
        (
            Not::Density,
            with(&|c| c.rest_density = c.rest_density + tiny),
        ),
        (
            Not::Density,
            with(&|c| c.particle_mass = c.particle_mass + tiny),
        ),
        (Not::Vorticity, with(&|c| c.vorticity_strength = tiny)),
        (
            Not::ArtificialPressure,
            with(&|c| c.artificial_pressure = tiny),
        ),
        (
            Not::Relaxation,
            with(&|c| c.relaxation = c.relaxation + tiny),
        ),
        // it keeps the divisor away from 0: without it the divisor can be as small as one likes
        (Not::Softening, with(&|c| c.epsilon = Fix128::ZERO)),
        (Not::Softening, with(&|c| c.epsilon = Fix128::ZERO - tiny)),
        (Not::SidewaysPull, with(&|c| c.gravity.x = tiny)),
        (Not::SidewaysPull, with(&|c| c.gravity.z = tiny)),
        (Not::Periodic, with(&|c| c.periodic[0] = axis)),
        (Not::Periodic, with(&|c| c.periodic[1] = axis)),
        (Not::Periodic, with(&|c| c.periodic[2] = axis)),
        (
            Not::Damping,
            with(&|c| c.damping_rate = DampingRate::new(Fix128::ONE).expect("not negative")),
        ),
        (
            Not::Particles,
            made(&USUAL, &body(251, 0.03).0, &body(251, 0.03).1).err(),
        ),
        (Not::Speeds, made(&USUAL, &x, &v[1..]).err()),
        (
            Not::NotLevel,
            FluidF64::new(&good, &floor_of(0.0, false, 0.01), Fix128::ZERO, &x, &v).err(),
        ),
        // a tilt of a millimetre in a metre, either way
        (
            Not::NotLevel,
            FluidF64::new(&good, &floor_of(0.0, false, 1e-3), Fix128::ZERO, &x, &v).err(),
        ),
        (
            Not::NotLevel,
            FluidF64::new(&good, &floor_of(0.0, false, -1e-3), Fix128::ZERO, &x, &v).err(),
        ),
        // level, but not at the height given
        (
            Not::NotLevel,
            FluidF64::new(&good, &floor_of(0.0, false, 0.0), fix(-0.01), &x, &v).err(),
        ),
    ];
    for (name, is) in rows {
        assert_eq!(is, Some(Refusal::Unsupported(name)), "{name:?}");
    }
    assert_eq!(
        made(&USUAL, &x, &v).err(),
        None,
        "the same body without a change"
    );
    assert_eq!(
        made(&USUAL, &body(250, 0.03).0, &body(250, 0.03).1).err(),
        None,
        "250 particles"
    );
}

/// The door asks a floor over the middle and 5 m beside it along both level axes, at 17 heights each, for the distance and
/// for the three parts of the normal. Every floor here is wrong in one of these alone, so leaving out any one shows
#[test]
fn a_floor_wrong_in_one_place_or_one_part_is_refused() {
    let (x, v) = body(60, 0.03);
    let with = |distance: Box<Distance>, normal: (f32, f32, f32)| {
        let floor = SdfCollider::new_static(
            Box::new(ClosureSdf::new(distance, move |_, _, _| normal)),
            Vec3Fix::ZERO,
            QuatFix::IDENTITY,
        )
        .expect("a field without walls");
        FluidF64::new(&config(&USUAL), &floor, Fix128::ZERO, &x, &v).err()
    };
    let up = (0.0, 1.0, 0.0);
    let no = Some(Refusal::Unsupported(Not::NotLevel));
    assert_eq!(with(Box::new(|_, y, _| y), up), None, "the level floor");
    // level over the middle and 1 cm off from 2 m on, to one side: two of them lower there, two higher
    let beside: [(&str, Box<Distance>); 4] = [
        (
            "lower towards +x",
            Box::new(|x, y, _| if x > 2.0 { y + 0.01 } else { y }),
        ),
        (
            "higher towards -x",
            Box::new(|x, y, _| if x < -2.0 { y - 0.01 } else { y }),
        ),
        (
            "lower towards +z",
            Box::new(|_, y, z| if z > 2.0 { y + 0.01 } else { y }),
        ),
        (
            "higher towards -z",
            Box::new(|_, y, z| if z < -2.0 { y - 0.01 } else { y }),
        ),
    ];
    for (name, distance) in beside {
        assert_eq!(with(distance, up), no, "{name}");
    }
    // off beside the middle only near one end of the heights, 0.106 m up and down, as under a low ceiling
    let ends: [(&str, Box<Distance>); 2] = [
        (
            "near the top",
            Box::new(|x, y, _| if x > 2.0 && y > 0.09 { y - 0.01 } else { y }),
        ),
        (
            "near the bottom",
            Box::new(|x, y, _| if x > 2.0 && y < -0.09 { y - 0.01 } else { y }),
        ),
    ];
    for (name, distance) in ends {
        assert_eq!(with(distance, up), no, "{name}");
    }
    // the right distance everywhere and one wrong part of the normal. The door brings a normal to length 1 before it
    // asks: 5e-4 to a side then leaves the part upright within 1.3e-7 of 1, inside its bound of 4.8e-7, so only the
    // part to that side is wrong; and the part upright alone is wrong only where the normal points down
    for (name, normal) in [
        ("the part along x", (5e-4, 1.0, 0.0)),
        ("the part along x, the other way", (-5e-4, 1.0, 0.0)),
        ("the part along z", (0.0, 1.0, 5e-4)),
        ("the part along z, the other way", (0.0, 1.0, -5e-4)),
        ("the part upright", (0.0, -1.0, 0.0)),
    ] {
        assert_eq!(with(Box::new(|_, y, _| y), normal), no, "{name}");
    }
}

/// The checks go over all particles: the first and the last of the most there can be, at the door and in a step
#[test]
fn the_first_and_the_last_particle_are_asked_too() {
    let (x, v) = body(250, 0.30);
    for number in [0, 249] {
        let mut out = x.clone();
        out[number][0] = LIMIT + 1.0;
        assert_eq!(
            made(&USUAL, &out, &v).err(),
            Some(Refusal::TooLarge {
                size: Size::Place,
                value: LIMIT + 1.0,
                particle: number,
            }),
            "made with number {number} beyond the limit"
        );
        // 120 times the limit in a second is twice the limit in a step
        let mut fast = v.clone();
        fast[number][0] = 120.0 * LIMIT;
        let mut of = made(&USUAL, &x, &fast).expect("a finite speed");
        let before = of.store();
        match of.step(dt()) {
            Err(Refusal::TooLarge {
                size: Size::Place,
                particle,
                ..
            }) => assert_eq!(particle, number, "the one told"),
            other => panic!("a step that takes number {number} out: {other:?}"),
        }
        assert_eq!(of.store(), before, "the state after the refusal");
    }
}

/// A fluid of the other law with something this one does not take
#[test]
fn a_fluid_with_more_than_a_level_floor_is_not_taken_over() {
    let (x, v) = body(60, 0.03);
    let bare = || {
        let mut f = Fluid::new(x.iter().map(|p| vec3(*p)).collect(), config(&USUAL));
        f.velocities = v.iter().map(|p| vec3(*p)).collect();
        f
    };
    let on = |f: Fluid| {
        f.with_sdf_body(
            floor_of(0.0, false, 0.0),
            Vec3Fix::new(spacings(-3), spacings(-3), spacings(-3)),
            Vec3Fix::new(spacings(3), spacings(3), spacings(3)),
        )
        .expect("a field without walls")
    };
    let take = |f: &Fluid| FluidF64::taking_over(f, Fix128::ZERO).err();
    let no = |n: Not| Some(Refusal::Unsupported(n));
    assert_eq!(take(&bare()), no(Not::Solids), "no floor");
    assert_eq!(take(&on(on(bare()))), no(Not::Solids), "two solids");
    // a solid that carries its own frame can move
    let framed = bare()
        .with_body_in_frame(
            floor_of(0.0, false, 0.0),
            Vec3Fix::new(spacings(-3), spacings(-3), spacings(-3)),
            Vec3Fix::new(spacings(3), spacings(3), spacings(3)),
        )
        .expect("a field without walls");
    assert_eq!(take(&framed), no(Not::Solids), "a solid in its own frame");
    let mut rough = on(bare());
    assert!(rough.set_body_friction(
        0,
        FrictionCoefficient::new(Fix128::from_ratio(1, 2)).expect("not negative")
    ));
    assert_eq!(take(&rough), no(Not::Friction));
    let walled = on(bare()).with_boundary(vec![vec3([0.0, -0.05, 0.0])]);
    assert_eq!(take(&walled), no(Not::BoundaryParticles));
    let tank = on(bare())
        .with_tank(vec3([-1.0; 3]), vec3([1.0; 3]))
        .expect("a tank");
    assert_eq!(take(&tank), no(Not::Tank));
    assert_eq!(take(&on(bare())), None, "the level floor alone");
}

#[test]
fn another_step_and_numbers_that_are_none_are_refused_and_change_nothing() {
    // the pull and the other settings come in fixed point, which has no number that is none; a stored state has
    // its own test
    let (x, v) = body(60, 0.03);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for c in 0..3 {
            let mut other = x.clone();
            other[17][c] = bad;
            let not = Some(Refusal::NotFinite { particle: 17 });
            assert_eq!(made(&USUAL, &other, &v).err(), not, "a place of {bad}");
            let mut other = v.clone();
            other[17][c] = bad;
            assert_eq!(made(&USUAL, &x, &other).err(), not, "a speed of {bad}");
        }
    }
    let mut of = made(&USUAL, &x, &v).expect("a body this law takes");
    of.step(dt()).expect("a step inside every limit");
    let before = of.store();
    let tiny = Fix128 { hi: 0, lo: 1 };
    for other in [Fix128::ZERO, dt() + tiny, dt() - tiny, Fix128::ZERO - dt()] {
        assert_eq!(
            of.step(other),
            Err(Refusal::Unsupported(Not::Step)),
            "a step of {other:?}"
        );
    }
    let mut pull = vec![[0.1, 0.2, 0.3]; 60];
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for c in 0..3 {
            pull[59] = [0.1, 0.2, 0.3];
            pull[59][c] = bad;
            assert_eq!(
                of.add_speeds(&pull),
                Err(Refusal::NotFinite { particle: 59 }),
                "a change by {bad}"
            );
            assert_eq!(of.store(), before, "a refused call changed the state");
        }
    }
    assert_eq!(
        of.add_speeds(&pull[..59]),
        Err(Refusal::Unsupported(Not::Speeds))
    );
    assert_eq!(of.store(), before, "a refused call changed the state");
}

/// A field that answers no number, for its distance or for a part of its normal, is no level floor
#[test]
fn a_floor_that_answers_no_number_is_refused() {
    let (x, v) = body(60, 0.03);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for which in 0..4 {
            let or = move |here: usize, good: f32| if which == here { bad } else { good };
            let floor = SdfCollider::new_static(
                Box::new(ClosureSdf::new(
                    move |_, y, _| or(0, y),
                    move |_, _, _| (or(1, 0.0), or(2, 1.0), or(3, 0.0)),
                )),
                Vec3Fix::ZERO,
                QuatFix::IDENTITY,
            )
            .expect("a field without walls");
            assert_eq!(
                FluidF64::new(&config(&USUAL), &floor, Fix128::ZERO, &x, &v).err(),
                Some(Refusal::Unsupported(Not::NotLevel)),
                "answer {which} is {bad}"
            );
        }
    }
}

/// Finite numbers whose step is none any more: a sum of speeds beyond the largest double, and a step from speeds and
/// places so large that squares overflow. No comparison with a number that is none may let such a step pass
#[test]
fn a_step_that_would_leave_the_finite_numbers_is_refused() {
    let (x, v) = body(60, 0.30);
    let most = f64::MAX;
    let mut of = made(&USUAL, &x, &v).expect("a body this law takes");
    let mut push = vec![[0.0; 3]; 60];
    push[7][0] = most;
    of.add_speeds(&push).expect("still finite");
    let before = of.store();
    assert_eq!(
        of.add_speeds(&push),
        Err(Refusal::NotFinite { particle: 7 }),
        "twice the largest double"
    );
    assert_eq!(of.store(), before, "a refused call changed the state");
    for (axis, by) in [(0, most), (1, -most), (1, 1e200), (2, -1e200)] {
        let mut fast = v.clone();
        fast[7][axis] = by;
        let mut of = made(&USUAL, &x, &fast).expect("a finite speed");
        let before = of.store();
        match of.step(dt()) {
            Err(Refusal::TooLarge {
                size: Size::Place,
                particle: 7,
                ..
            }) => {}
            other => panic!("a speed of {by:e} on axis {axis}: {other:?}"),
        }
        assert_eq!(of.store(), before, "the state after the refusal");
    }
}

/// The limit of a place on one axis (m)
const LIMIT: f64 = 137_438_953_472.0;

fn beyond(value: f64) -> Option<Refusal> {
    Some(Refusal::TooLarge {
        size: Size::Place,
        value,
        particle: 7,
    })
}

/// Far under the floor both names are true, and either is right
fn too_low(is: Option<Refusal>) -> bool {
    matches!(
        is,
        Some(Refusal::TooLarge {
            size: Size::Place | Size::Depth,
            particle: 7,
            ..
        })
    )
}

/// Beginnings of 60 particles, the eighth of them out on one axis, and how far. Upright only upward: a place far under
/// the floor is tried beside them
fn far_out(by: f64) -> impl Iterator<Item = (Vec<V>, f64)> {
    [(0, 1.0), (0, -1.0), (1, 1.0), (2, 1.0), (2, -1.0)]
        .into_iter()
        .map(move |(axis, side)| {
            let mut x = body(60, 0.30).0;
            x[7][axis] = side * by;
            (x, side * by)
        })
}

/// A step begins within 2^37 m too, or its passes could end inside while the speed, a difference of two places, is none.
/// Three ways lead into this law, each has its test: this one a body that is made. Places that are no number are tried
/// above
#[test]
fn a_body_made_beyond_the_limit_of_a_place_is_refused() {
    let v = body(60, 0.30).1;
    for (x, _) in far_out(LIMIT) {
        assert_eq!(made(&USUAL, &x, &v).err(), None, "at the limit");
    }
    for by in [LIMIT + 1.0, 1e306, f64::MAX] {
        for (x, at) in far_out(by) {
            assert_eq!(made(&USUAL, &x, &v).err(), beyond(at));
        }
        let mut x = body(60, 0.30).0;
        x[7][1] = -by;
        assert!(
            too_low(made(&USUAL, &x, &v).err()),
            "{by:e} under the floor"
        );
    }
}

/// The second way in: a body taken over from the law in fixed point, whose numbers are never none, so only places beyond
/// the limit can come
#[test]
fn a_body_taken_over_beyond_the_limit_of_a_place_is_refused() {
    let v = body(60, 0.30).1;
    let take = |x: &[V]| {
        let (lo, hi) = (
            Vec3Fix::new(spacings(-3), spacings(-3), spacings(-3)),
            Vec3Fix::new(spacings(3), spacings(3), spacings(3)),
        );
        let mut other = Fluid::new(x.iter().map(|p| vec3(*p)).collect(), config(&USUAL))
            .with_sdf_body(floor_of(0.0, false, 0.0), lo, hi)
            .expect("a field without walls");
        other.velocities = v.iter().map(|p| vec3(*p)).collect();
        FluidF64::taking_over(&other, Fix128::ZERO).err()
    };
    for (x, _) in far_out(LIMIT) {
        assert_eq!(take(&x), None, "at the limit");
    }
    // the last one is near the largest number of the fixed point
    for by in [LIMIT + 1.0, 9e18] {
        for (x, at) in far_out(by) {
            assert_eq!(take(&x), beyond(at));
        }
        let mut x = body(60, 0.30).0;
        x[7][1] = -by;
        assert!(too_low(take(&x)), "{by:e} under the floor");
    }
}

/// The third way in: a stored state, with places beyond the limit and with places and speeds that are no number
#[test]
fn a_stored_state_beyond_the_limit_of_a_place_is_refused() {
    let (x, v) = body(60, 0.30);
    let good = made(&USUAL, &x, &v).expect("a body this law takes").store();
    let mut of = made(&USUAL, &x, &v).expect("a body this law takes");
    of.step(dt()).expect("a step inside every limit");
    let before = of.store();
    // the mark, the identifier and the number of particles take 48 bytes, then come all places and all speeds
    let with = |number: usize, to: f64| {
        let mut b = good.clone();
        b[48 + 8 * number..56 + 8 * number].copy_from_slice(&to.to_bits().to_le_bytes());
        b
    };
    for by in [LIMIT + 1.0, 1e306, f64::MAX] {
        for (axis, at) in [(0, by), (0, -by), (1, by), (2, by), (2, -by)] {
            assert_eq!(of.load(&with(21 + axis, at)).err(), beyond(at));
            assert_eq!(of.store(), before, "a refused state changed the body");
        }
        assert!(
            too_low(of.load(&with(22, -by)).err()),
            "{by:e} under the floor"
        );
        assert_eq!(of.store(), before, "a refused state changed the body");
    }
    for none in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for axis in 0..3 {
            for number in [21 + axis, 180 + 21 + axis] {
                let not = Some(Refusal::NotFinite { particle: 7 });
                assert_eq!(of.load(&with(number, none)).err(), not, "number {number}");
                assert_eq!(of.store(), before, "a refused state changed the body");
            }
        }
    }
    for (axis, at) in [(0, LIMIT), (0, -LIMIT), (1, LIMIT), (2, LIMIT), (2, -LIMIT)] {
        assert_eq!(of.load(&with(21 + axis, at)), Ok(()), "at the limit");
    }
}

/// A change of the speeds is added to them, each once
#[test]
fn a_change_of_the_speeds_is_added() {
    let (x, v) = body(60, 0.5);
    let mut of = made(&USUAL, &x, &v).expect("a body this law takes");
    let change: Vec<V> = (0..60).map(|i| [0.25, i as f64 / 64.0, -0.5]).collect();
    of.add_speeds(&change).expect("as many as particles");
    let there: Vec<V> = v
        .iter()
        .zip(&change)
        .map(|(v, d)| [v[0] + d[0], v[1] + d[1], v[2] + d[2]])
        .collect();
    assert_eq!(bits(of.speeds()), bits(&there));
    assert_eq!(bits(of.places()), bits(&x));
}

/// A place is taken up to 2^37 m from 0 on every axis, before a centre is stopped at the floor: a step that would carry
/// one farther is refused by name, and the state is then the one before, bit for bit
#[test]
fn a_place_is_taken_up_to_its_limit_and_refused_beyond() {
    // from 60 m inside the limit; down from the floor, whose stop would hide the place
    let rows = [
        (0, 1.0, LIMIT - 60.0, [3540.0, 3660.0]),
        (0, -1.0, 60.0 - LIMIT, [-3540.0, -3660.0]),
        (1, 1.0, LIMIT - 60.0, [3540.0, 3660.0]),
        (1, -1.0, 0.0, [-59.9 * LIMIT, -60.1 * LIMIT]),
        (2, 1.0, LIMIT - 60.0, [3540.0, 3660.0]),
        (2, -1.0, 60.0 - LIMIT, [-3540.0, -3660.0]),
    ];
    for (axis, side, from, [inside, outside]) in rows {
        let one = |c: f64, other: f64| {
            let mut p = [0.0, other, 0.0];
            p[axis] = c;
            vec![p]
        };
        let (x, taken, beyond) = (one(from, 1.0), one(inside, 0.0), one(outside, 0.0));
        let mut body = made(&USUAL, &x, &taken).expect("a place inside the limit");
        assert_eq!(
            body.step(dt()),
            Ok(()),
            "inside on axis {axis}, side {side}"
        );
        let mut body = made(&USUAL, &x, &beyond).expect("a place inside the limit");
        let before = body.store();
        match body.step(dt()) {
            Err(Refusal::TooLarge {
                size: Size::Place,
                value,
                particle: 0,
            }) => assert!(
                value.abs() > LIMIT && value.abs() < 1.01 * LIMIT,
                "the place told: {value:e}"
            ),
            other => panic!("beyond on axis {axis}, side {side}: {other:?}"),
        }
        assert_eq!(body.store(), before, "the state after the refusal");
        assert_eq!(bits(body.places()), bits(&x));
        assert_eq!(bits(body.speeds()), bits(&beyond));
        // slowed down it goes on as a body does that never tried
        let slower: Vec<V> = beyond.iter().map(|v| v.map(|c| -c)).collect();
        let mut fresh = made(&USUAL, &x, &beyond).expect("a place inside the limit");
        body.add_speeds(&slower).expect("finite");
        fresh.add_speeds(&slower).expect("finite");
        assert_eq!(body.step(dt()), Ok(()));
        assert_eq!(fresh.step(dt()), Ok(()));
        assert_eq!(body.store(), fresh.store(), "the state after");
    }
}

/// A whole body straight down at almost the largest double: the floor's stop leaves every place and speed at 0, and only
/// what the floor gave is no number. The places are read before the stop, so it is refused
#[test]
fn a_body_that_the_floor_stops_out_of_all_numbers_is_refused() {
    let (x, _) = body(250, 0.03);
    let v = vec![[0.0, -1.79e308, 0.0]; 250];
    let mut of = made(&USUAL, &x, &v).expect("finite numbers");
    let before = of.store();
    match of.step(dt()) {
        Err(Refusal::TooLarge {
            size: Size::Place, ..
        }) => {}
        other => panic!("{other:?}"),
    }
    assert_eq!(of.store(), before, "the state after the refusal");
}

/// A centre may begin a step up to 1e-6 m under the floor; nothing is moved into the range
#[test]
fn a_beginning_under_the_floor_is_taken_down_to_a_millionth_of_a_metre() {
    for height in [0.0, 1.0] {
        let of = Settings { height, ..USUAL };
        let at = |under: f64| vec![[0.3, height + 0.2, 0.0], [0.0, height - under, 0.0]];
        let still = vec![[0.0; 3]; 2];
        let inside = at(0.99e-6);
        let mut body = made(&of, &inside, &still).expect("less than the limit under the floor");
        assert_eq!(bits(body.places()), bits(&inside), "a place was moved");
        assert_eq!(body.step(dt()), Ok(()));
        assert!(body.places()[1][1] >= height, "the contact did not lift it");
        match made(&of, &at(1.01e-6), &still) {
            Err(Refusal::TooLarge {
                size: Size::Depth,
                value,
                particle: 1,
            }) => {
                let off = (value - 1.01e-6).abs();
                // half a unit of a place just under the height; the difference from the height is exact
                let holds = off <= height * f64::EPSILON / 4.0;
                println!("JUDGED DEPTH: 1 compared, {} outside", usize::from(!holds));
                assert!(holds, "the depth told: {value:e}");
            }
            other => panic!("deeper than the limit: {:?}", other.err()),
        }
    }
}

/// Stored in the middle of a run and taken by a body that has made no step yet: the same bits as without the stop
#[test]
fn a_stored_state_goes_on_with_the_same_bits() {
    let (x, v) = body(250, 0.03);
    let mut through = made(&USUAL, &x, &v).expect("a body this law takes");
    for _ in 0..13 {
        through.step(dt()).expect("a step inside every limit");
    }
    let kept = through.store();
    let lost = through
        .places()
        .iter()
        .chain(through.speeds())
        .flatten()
        .filter(|c| fix(**c).to_f64().to_bits() != c.to_bits())
        .count();
    println!("STORED {lost} of 1500 numbers would lose bits in fixed point");
    assert!(lost > 0, "this state cannot tell a way through fixed point");
    let (x, v) = body(250, 0.40);
    let mut again = made(&USUAL, &x, &v).expect("a body this law takes");
    again.step(dt()).expect("a step inside every limit");
    again.load(&kept).expect("a state of this law");
    // what the last step told belongs to another state
    assert_eq!(
        again.densities(),
        [0.0; 250],
        "densities of the step before"
    );
    assert_eq!(
        again.floor_impulse(),
        [0.0; 3],
        "impulse of the step before"
    );
    assert_eq!(again.pairs(), [0; 5], "pairs of the step before");
    assert_eq!(again.store(), kept, "taken and stored again");
    for n in 0..20 {
        through.step(dt()).expect("a step inside every limit");
        again.step(dt()).expect("a step inside every limit");
        assert_eq!(bits(again.places()), bits(through.places()), "step {n}");
        assert_eq!(bits(again.speeds()), bits(through.speeds()), "step {n}");
    }
}

/// The mark, the identifier, the number of particles in 8 bytes, then the doubles' own bits, all little-endian
#[test]
fn a_state_of_another_law_is_refused_by_name() {
    let (x, v) = body(60, 0.03);
    let mut of = made(&USUAL, &x, &v).expect("a body this law takes");
    of.step(dt()).expect("a step inside every limit");
    let good = of.store();
    assert_ne!(FLUID_F64_SEMANTICS_ID, [0; 32], "no identifier yet");
    assert_ne!(
        FLUID_F64_SEMANTICS_ID,
        alice_physics_core::PHYSICS_SEMANTICS_ID
    );
    let mut there = FLUID_F64_STATE_MARK.to_vec();
    there.extend(FLUID_F64_SEMANTICS_ID);
    there.extend(60_u64.to_le_bytes());
    for c in of.places().iter().chain(of.speeds()).flatten() {
        there.extend(c.to_bits().to_le_bytes());
    }
    assert_eq!(good, there, "the stored form");

    let changed = |at: usize, to: u8| {
        let mut b = good.clone();
        b[at] ^= to;
        b
    };
    let mut other_law = good.clone();
    other_law[8..40].copy_from_slice(&alice_physics_core::PHYSICS_SEMANTICS_ID);
    // the floor stands at 0, and the first particle's height is the second number
    let under = |by: f64| {
        let mut b = good.clone();
        b[56..64].copy_from_slice(&(-by).to_bits().to_le_bytes());
        b
    };
    let mut long = good.clone();
    long.push(0);
    let rows: Vec<(&str, Vec<u8>, Refusal)> = vec![
        ("nothing", Vec::new(), Refusal::NoIdentifier),
        (
            "the numbers alone",
            good[48..].to_vec(),
            Refusal::NoIdentifier,
        ),
        ("the mark alone", good[..8].to_vec(), Refusal::NoIdentifier),
        ("another mark", changed(0, 1), Refusal::NoIdentifier),
        (
            "the law in fixed point",
            other_law,
            Refusal::OtherIdentifier,
        ),
        (
            "one bit of the identifier",
            changed(39, 0x80),
            Refusal::OtherIdentifier,
        ),
        (
            "one byte short",
            good[..good.len() - 1].to_vec(),
            Refusal::Length,
        ),
        ("one byte long", long, Refusal::Length),
        (
            "another number of particles",
            changed(40, 1),
            Refusal::Length,
        ),
        (
            "a huge number of particles",
            changed(47, 0x80),
            Refusal::Length,
        ),
        (
            "a centre too deep under the floor",
            under(1.01e-6),
            Refusal::TooLarge {
                size: Size::Depth,
                value: 1.01e-6,
                particle: 0,
            },
        ),
    ];
    let mut body = made(&USUAL, &x, &v).expect("a body this law takes");
    body.step(dt()).expect("a step inside every limit");
    body.step(dt()).expect("a step inside every limit");
    let before = body.store();
    for (name, bytes, refusal) in rows {
        assert_eq!(body.load(&bytes), Err(refusal), "{name}");
        assert_eq!(body.store(), before, "{name}: the state changed");
    }
    assert_eq!(body.load(&under(0.99e-6)), Ok(()));
    assert_eq!(body.load(&good), Ok(()));
    assert_eq!(body.store(), good);
}

/// No result of the law in fixed point changes: its identifier and the list of earlier ones it accepts are the ones
/// from before this law came
#[test]
fn the_identifier_of_the_law_in_fixed_point_stays() {
    let hex: String = alice_physics_core::PHYSICS_SEMANTICS_ID
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(
        hex,
        "2529705ab014d820216d99c7b1b4335b2a0f29ec11daa1c6144a33cd1f252658"
    );
    assert!(alice_physics_core::semantics::PREVIOUS_PHYSICS_SEMANTICS_IDS.is_empty());
}

#[test]
fn bodies_of_few_particles_and_of_many_on_one_place_step() {
    let run = |x: Vec<V>, v: Vec<V>| {
        let n = x.len();
        let mut body = made(&USUAL, &x, &v).expect("a body this law takes");
        for _ in 0..10 {
            body.step(dt()).expect("a step inside every limit");
        }
        let (x, v) = (body.places().to_vec(), body.speeds().to_vec());
        assert!(x.len() == n && v.len() == n);
        assert!(x.iter().chain(&v).flatten().all(|c| c.is_finite()));
        (x, v)
    };
    assert!(run(Vec::new(), Vec::new()).0.is_empty());
    let one = run(vec![[0.0, 2.0, 0.0]], vec![[0.5, 0.0, 0.0]]);
    // on one place and equally fast nothing between them has a direction: they fall as one does
    for n in [2, 250] {
        let all = run(vec![[0.0, 2.0, 0.0]; n], vec![[0.5, 0.0, 0.0]; n]);
        for (x, v) in all.0.iter().zip(&all.1) {
            assert_eq!(bits(&[*x, *v]), bits(&[one.0[0], one.1[0]]), "one of {n}");
        }
    }
    // sizes whose lists of pairs are longer and shorter one after the other
    for n in [2, 26, 249, 250, 3] {
        let (x, v) = body(n, 0.03);
        run(x, v);
    }
}

/// What the one column stands on: over a level floor the crate's map has the same numbers in every column and no slope
/// sideways. From the kernel radius over the floor on, node 8, everything is zero. The map places a point by a rounded
/// `1 / step`, so what it reads at node 8 may hold one unit of 2^-64 of node 7, and no more; from node 9 on it is
/// exactly zero. From the kernel radius under the floor on, node -8, the nodes are the same, bit for bit, and have no
/// slope, so node -8 stands for all below it. The map here is deeper and higher than the column. A tilted floor shows
/// the first two, a floor two nodes higher the third, one two nodes lower the fourth, and the last bit of a single node
/// shows wherever it is
#[test]
fn the_map_over_a_level_floor_is_one_column() {
    let step = spacings(1) / Fix128::from_int(4);
    let node = |k: i64| step * Fix128::from_int(k);
    // columns compared, numbers that differ, sideways slopes that are not zero, numbers above the kernel that are not,
    // deep nodes that differ from the lowest or have a slope; `off` is the height of a node changed by its last bit
    let count = |slope: f32, height: Fix128, off: Option<i64>| {
        let map = BoundaryMap::from_sdf(
            &floor_of(height.to_f64(), false, slope),
            Vec3Fix::new(node(-4), node(-44), node(-4)),
            Vec3Fix::new(node(4), node(16), node(4)),
            step,
            Fix128::from_int(1000),
            spacings(2),
        )
        .expect("a field without walls");
        let at = |a: i64, b: i64, c: i64| {
            let (rho, grad) = map.sample(Vec3Fix::new(node(a), node(b), node(c)));
            let bit = i64::from(off == Some(b) && (a, c) == (0, 0));
            let bit = Fix128 {
                hi: 0,
                lo: bit as u64,
            };
            (rho + bit, grad)
        };
        let unit = Fix128 { hi: 0, lo: 1 };
        let mut n = [0; 5];
        for a in -4..=4 {
            for c in -4..=4 {
                n[0] += 1;
                let (rho_7, grad_7) = at(a, 7, c);
                let share = (unit * rho_7.abs(), unit * grad_7.y.abs());
                for b in -44..=16 {
                    let (rho, grad) = at(a, b, c);
                    let (rho_0, grad_0) = at(-4, b, -4);
                    n[1] += usize::from(rho != rho_0 || grad != grad_0);
                    n[2] += usize::from(!grad.x.is_zero() || !grad.z.is_zero());
                    let zero = rho.is_zero() && grad == Vec3Fix::ZERO;
                    let end = b == 8
                        && rho.abs() <= share.0
                        && grad.y.abs() <= share.1
                        && grad.x.is_zero()
                        && grad.z.is_zero();
                    n[3] += usize::from(b >= 8 && !zero && !end);
                    let lowest = at(a, -44, c).0;
                    n[4] += usize::from(b <= -8 && (rho != lowest || grad != Vec3Fix::ZERO));
                }
            }
        }
        n
    };
    let zero = Fix128::ZERO;
    let (level, tilted) = (count(0.0, zero, None), count(0.05, zero, None));
    let (higher, lower) = (count(0.0, node(2), None), count(0.0, node(-2), None));
    println!("COLUMN level {level:?}, tilted {tilted:?}, two nodes higher {higher:?}, two lower {lower:?}");
    assert_eq!(level, [81, 0, 0, 0, 0]);
    for (at, there) in [
        (-40, [81, 1, 0, 0, 1]),
        (-8, [81, 1, 0, 0, 1]),
        (0, [81, 1, 0, 0, 0]),
        (8, [81, 1, 0, 1, 0]),
        (12, [81, 1, 0, 1, 0]),
    ] {
        assert_eq!(count(0.0, zero, Some(at)), there, "one bit of node {at}");
    }
    assert!(
        lower[..4] == [81, 0, 0, 0] && lower[4] > 0,
        "a floor two nodes lower must show in the deep nodes"
    );
    assert!(
        tilted[0] == 81 && tilted[1] > 0 && tilted[2] > 0,
        "a tilted floor must show"
    );
    assert!(
        higher[..3] == [81, 0, 0] && higher[3] > 0,
        "a floor two nodes higher must show above the kernel"
    );
}

/// A run of the law in fixed point goes on in doubles without a refusal, over a floor 1 m high, given by the solid's
/// position or written into the field; the first step agrees with the other law's within the roundings of both
#[test]
fn a_run_goes_over_from_the_law_in_fixed_point() {
    for in_field in [false, true] {
        let of = Settings {
            height: 1.0,
            in_field,
            ..USUAL
        };
        let (lo, hi) = (
            Vec3Fix::new(spacings(-15), Fix128::ONE - spacings(3), spacings(-15)),
            Vec3Fix::new(spacings(15), Fix128::ONE + spacings(4), spacings(15)),
        );
        let (x, v) = body(60, 1.03);
        let mut today = Fluid::new(x.iter().map(|p| vec3(*p)).collect(), config(&of))
            .with_sdf_body(floor_of(1.0, in_field, 0.0), lo, hi)
            .expect("a field without walls");
        today.velocities = v.iter().map(|p| vec3(*p)).collect();
        // the numbers both laws read from the map, also where the field rounds the height
        let step = spacings(1) / Fix128::from_int(4);
        let map = BoundaryMap::from_sdf(
            &floor_of(1.0, in_field, 0.0),
            Vec3Fix::new(Fix128::ZERO, Fix128::ONE - spacings(2), Fix128::ZERO),
            Vec3Fix::new(step, Fix128::ONE + spacings(2), step),
            step,
            Fix128::from_int(1000),
            Fix128::from_ratio(106, 1000),
        )
        .expect("a field without walls");
        let floor = Floor {
            rows: (0..=reference::LOW + reference::HIGH)
                .map(|k| {
                    let y = Fix128::ONE - spacings(2) + step * Fix128::from_int(k);
                    let (rho, grad) = map.sample(Vec3Fix::new(Fix128::ZERO, y, Fix128::ZERO));
                    // the crate's own numbers, turned into doubles: the low half is rounded first, by at most 2^-54,
                    // then the sum
                    [rho, grad.y].map(|c| {
                        let c = c.to_f64();
                        Ball::around(c, (c.abs() + 1.0) * ball::U + ball::GRID)
                    })
                })
                .collect(),
        };
        let (mut under, mut judged, mut aside, mut worst) = (0.0_f64, 0, 0, 0.0_f64);
        let (mut compared, mut outside) = (0, 0);
        for n in 0..24 {
            // both laws begin from the same numbers
            for p in today
                .positions
                .iter_mut()
                .chain(today.velocities.iter_mut())
            {
                *p = vec3(f64s(*p));
            }
            let x: Vec<V> = today.positions.iter().map(|p| f64s(*p)).collect();
            let v: Vec<V> = today.velocities.iter().map(|p| f64s(*p)).collect();
            under = x.iter().fold(under, |u, p| u.max(1.0 - p[1]));
            let mut here = FluidF64::taking_over(&today, Fix128::ONE)
                .unwrap_or_else(|e| panic!("step {n}, height in the field {in_field}: {e}"));
            assert_eq!(bits(here.places()), bits(&x));
            assert_eq!(bits(here.speeds()), bits(&v));
            here.step(dt()).expect("a step inside every limit");
            today.step(dt()).expect("a step of the law in fixed point");
            let work = |law| reference::step(law, &x, &v, &of, &floor);
            let (a, b) = match (work(Law::Fixed), work(Law::Doubles)) {
                (Ok(a), Ok(b)) => (a, b),
                (a, b) => {
                    println!(
                        "OVER height in the field {in_field}, left out step {n}: {:?} {:?}",
                        a.err(),
                        b.err()
                    );
                    aside += 1;
                    continue;
                }
            };
            judged += 1;
            for (which, (is, there)) in [
                (here.places(), &today.positions),
                (here.speeds(), &today.velocities),
            ]
            .into_iter()
            .enumerate()
            {
                let bound = reference::between(&a, &b, which == 0);
                for ((is, there), bound) in is.iter().zip(there).zip(bound) {
                    let there = f64s(*there);
                    for c in 0..3 {
                        // the difference against the bound: a share is no number where both are 0
                        let off = (is[c] - there[c]).abs();
                        compared += 1;
                        outside += usize::from(!holds(off, bound[c]));
                        if off > 0.0 {
                            worst = worst.max(off / bound[c]);
                        }
                    }
                }
            }
        }
        println!("OVER height in the field {in_field}: {judged} states judged, {aside} left out, {compared} numbers compared, {outside} outside, deepest beginning {under:e} m, largest share of the bound {worst:e}");
        assert_eq!([judged, aside], [24, 0], "the states judged and left out");
        assert_eq!(compared, 24 * 60 * 6, "the numbers of all states");
        assert_eq!(outside, 0, "numbers outside the bound");
        assert_eq!(
            under > 0.0,
            in_field,
            "a centre under the floor at a beginning"
        );
    }
}
