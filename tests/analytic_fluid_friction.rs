//! Coulomb friction between a fluid and its solids (`Fluid::set_body_friction`): closed forms
//! of a sliding point (stopping distance, slope, moving floor), the bound `mu N` counted again
//! from the reported forces, and the momentum and angular momentum ledgers with friction on.
//!
//! The scheme takes `mu N dt` from the speed once a substep, `N` the solid's whole normal push
//! (density map and contact), and moves the position by the same change, so the speed after `k`
//! substeps of width `dt` on level ground is `v - k mu g dt` until it is 0.
//!
//! Author: Moroya Sakamoto
#![cfg(feature = "std")]

use alice_physics_core::fluid::{Fluid, FluidConfig, FrictionCoefficient, PeriodicAxis};
use alice_physics_core::fluid_boundary_map::BodyFrame;
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider, SdfField};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Gravity of these scenes (m/s^2)
const G: f64 = 9.81;

/// Rounding left in sums over a few hundred `Fix128` products (their step is 2^-64)
const ROUNDING: f64 = 1e-9;

/// One unit in the last place of an `f32` near 1: the fields answer in `f32`
const F32_STEP: f64 = 1.0 / 8_388_608.0;

fn fix(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

fn vec3(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(fix(x), fix(y), fix(z))
}

fn mu(x: f64) -> FrictionCoefficient {
    FrictionCoefficient::new(fix(x)).expect("not negative")
}

fn length(v: Vec3Fix) -> f64 {
    v.dot(v).to_f64().sqrt()
}

/// One substep a step; no term that acts after the friction (viscosity, cohesion, vorticity),
/// so the velocities after a step are those the friction left
fn bare() -> FluidConfig {
    FluidConfig {
        substeps: 1,
        gravity: vec3(0.0, -G, 0.0),
        viscosity: Fix128::ZERO,
        surface_tension: Fix128::ZERO,
        vorticity_strength: Fix128::ZERO,
        ..FluidConfig::default()
    }
}

fn solid(field: impl SdfField + 'static) -> SdfCollider {
    SdfCollider::new_static(Box::new(field), Vec3Fix::ZERO, QuatFix::IDENTITY)
        .expect("a field without walls")
}

/// The solid below the plane through the origin with unit normal `n`
fn half_space(n: [f32; 3]) -> SdfCollider {
    solid(ClosureSdf::new(
        move |x, y, z| n[0] * x + n[1] * y + n[2] * z,
        move |_, _, _| (n[0], n[1], n[2]),
    ))
}

fn floor() -> SdfCollider {
    half_space([0.0, 1.0, 0.0])
}

/// The box a solid's density map covers: the blocks meet their solids inside it (a
/// single point outside it is held by the contact alone, which reads the field itself).
/// Building the map costs in proportion to the solid part of the box, so it is kept small.
fn around() -> (Vec3Fix, Vec3Fix) {
    (vec3(-0.9, -0.3, -0.6), vec3(1.6, 0.7, 1.3))
}

fn with_solid(fluid: Fluid, field: SdfCollider) -> Fluid {
    let (lo, hi) = around();
    fluid
        .with_sdf_body(field, lo, hi)
        .expect("the field has no walls")
}

/// One particle on the origin, moving at `velocity`
fn point(velocity: Vec3Fix, config: FluidConfig) -> Fluid {
    let mut fluid = Fluid::new(vec![Vec3Fix::ZERO], config);
    fluid.velocities[0] = velocity;
    fluid
}

/// `cells` particles on the rest lattice, half a spacing from the planes through `corner`
fn block(cells: [i32; 3], corner: Vec3Fix, velocity: Vec3Fix, config: FluidConfig) -> Fluid {
    let s = config.rest_spacing;
    let at = |k: i32| Fix128::from_int(i64::from(k)) * s + s.half();
    let mut points = Vec::new();
    for x in 0..cells[0] {
        for y in 0..cells[1] {
            for z in 0..cells[2] {
                points.push(corner + Vec3Fix::new(at(x), at(y), at(z)));
            }
        }
    }
    let mut fluid = Fluid::new(points, config);
    fluid.velocities.fill(velocity);
    fluid
}

fn momentum(fluid: &Fluid) -> Vec3Fix {
    fluid
        .velocities
        .iter()
        .fold(Vec3Fix::ZERO, |sum, v| sum + *v)
        * fluid.config.particle_mass
}

/// `sum m N` of solid `k` in the last substep, counted from the force each particle put on it
/// along the solid's outward normal `n` (a plane: the friction force has no part along `n`)
fn push_counted(fluid: &Fluid, k: usize, n: Vec3Fix, dt: Fix128) -> f64 {
    let solids = fluid.body_count();
    fluid
        .body_particle_forces()
        .iter()
        .skip(k)
        .step_by(solids)
        .map(|f| (-(f.dot(n) * dt)).to_f64().max(0.0))
        .sum()
}

#[test]
fn a_point_on_level_ground_stops_after_the_coulomb_distance() {
    let (v, coefficient) = (1.0, 0.5);
    let slowing = coefficient * G;
    let limit = v * v / (2.0 * slowing);
    for rate in [120_i64, 240, 480] {
        let dt = Fix128::from_ratio(1, rate);
        let step = 1.0 / rate as f64;
        let mut fluid = with_solid(point(vec3(v, 0.0, 0.0), bare()), floor());
        assert!(fluid.set_body_friction(0, mu(coefficient)));
        // the speed is v - k a dt for k = 1 ..= n, then 0
        let n = (v / (slowing * step)).floor();
        let expected = step * (n * v - slowing * step * n * (n + 1.0) / 2.0);
        let mut last = Fix128::ZERO;
        for _ in 0..n as i64 + 20 {
            fluid.step(dt).expect("no walls");
            assert!(
                (fluid.positions[0].x - last).to_f64() > -ROUNDING,
                "it went backwards"
            );
            last = fluid.positions[0].x;
        }
        let gone = last.to_f64();
        assert_eq!(fluid.velocities[0].x, Fix128::ZERO, "it still moves");
        assert!(
            (gone - expected).abs() < ROUNDING,
            "1/{rate} s: {gone} m, the sum of the steps is {expected} m"
        );
        // below the continuous distance by v dt / 2, less at most a dt^2 / 8
        let gap = limit - gone;
        let half_step = v * step / 2.0;
        assert!(
            gap <= half_step + ROUNDING
                && gap >= half_step - slowing * step * step / 8.0 - ROUNDING,
            "1/{rate} s: {gap} m short of {limit} m, half a step is {half_step} m"
        );
    }
}

/// A 3-4-5 slope: the friction angle is reached at `mu` = 0.75
const SLOPE: [f32; 3] = [-0.6, 0.8, 0.0];

#[test]
fn a_point_on_a_slope_above_the_friction_angle_slides_at_the_closed_form() {
    let (dt, step, n) = (Fix128::from_ratio(1, 120), 1.0 / 120.0, 60);
    let coefficient = 0.5;
    let mut fluid = with_solid(point(Vec3Fix::ZERO, bare()), half_space(SLOPE));
    assert!(fluid.set_body_friction(0, mu(coefficient)));
    for _ in 0..n {
        fluid.step(dt).expect("no walls");
    }
    // speed k a dt after k steps, each step moves by the new speed
    let steps = f64::from(n * (n + 1) / 2);
    let expected = G * (0.6 - coefficient * 0.8) * step * step * steps;
    let p = fluid.positions[0];
    let downhill = -(0.8 * p.x.to_f64() + 0.6 * p.y.to_f64());
    // the field's normal and distance are f32 answers: a few of their steps of each move
    let allowed = 8.0 * F32_STEP * G * step * step * steps;
    assert!(
        (downhill - expected).abs() < allowed,
        "{downhill} m downhill, expected {expected} m, allowed {allowed} m"
    );
}

#[test]
fn a_point_on_a_slope_below_the_friction_angle_stays() {
    let (dt, step) = (Fix128::from_ratio(1, 120), 1.0 / 120.0);
    let mut fluid = with_solid(point(Vec3Fix::ZERO, bare()), half_space(SLOPE));
    assert!(fluid.set_body_friction(0, mu(0.8)));
    for _ in 0..600 {
        fluid.step(dt).expect("no walls");
    }
    let gone = length(fluid.positions[0]);
    let allowed = 600.0 * 8.0 * F32_STEP * G * step * step;
    assert!(gone < allowed, "{gone} m in 600 steps, allowed {allowed} m");
}

#[test]
fn a_moving_floor_takes_a_point_along_and_not_faster() {
    let dt = Fix128::from_ratio(1, 120);
    let (speed, coefficient) = (1.0, 0.5);
    let (lo, hi) = around();
    let mut fluid = point(Vec3Fix::ZERO, bare())
        .with_body_in_frame(floor(), lo, hi)
        .expect("no walls, no pose");
    assert!(fluid.set_body_friction(0, mu(coefficient)));
    for k in 1..=60 {
        let moved = fluid.set_body_frame(
            0,
            BodyFrame {
                position: vec3(speed, 0.0, 0.0) * dt * Fix128::from_int(k),
                velocity: vec3(speed, 0.0, 0.0),
                ..BodyFrame::AT_ORIGIN
            },
        );
        assert!(moved);
        fluid.step(dt).expect("no walls");
        let expected = (k as f64 * coefficient * G / 120.0).min(speed);
        let got = fluid.velocities[0].x.to_f64();
        assert!(
            (got - expected).abs() < ROUNDING,
            "step {k}: {got} m/s, expected {expected} m/s"
        );
    }
}

/// A step of three substeps reports the friction of all three, not of the last one
#[test]
fn a_step_of_three_substeps_sums_the_friction_of_all() {
    let (dt, step, coefficient) = (Fix128::from_ratio(1, 60), 1.0 / 60.0, 0.5);
    let config = FluidConfig {
        substeps: 3,
        ..bare()
    };
    let mut fluid = with_solid(point(vec3(1.0, 0.0, 0.0), config), floor());
    assert!(fluid.set_body_friction(0, mu(coefficient)));
    let weight = config.particle_mass.to_f64() * G * step;
    let mut x = 0.0;
    for k in 1..=5 {
        let speed = fluid.velocities[0].x.to_f64();
        fluid.step(dt).expect("no walls");
        let friction = fluid.body_friction_impulses()[0];
        let whole = fluid.body_impulses()[0];
        // each substep slows first and moves by the new speed: 1 + 2 + 3 parts of a h^2
        let h = step / 3.0;
        x += speed * step - 6.0 * coefficient * G * h * h;
        for (what, got, expected) in [
            ("push", friction.push, weight),
            ("friction", friction.impulse.x, coefficient * weight),
            ("impulse along", whole.x, coefficient * weight),
            ("impulse down", whole.y, -weight),
            (
                "speed",
                fluid.velocities[0].x,
                speed - coefficient * G * step,
            ),
            ("way", fluid.positions[0].x, x),
        ] {
            let got = got.to_f64();
            assert!(
                (got - expected).abs() < ROUNDING,
                "step {k}, {what}: {got}, expected {expected}"
            );
        }
    }
}

/// A floor turning about a point away from the world origin drags a resting point along
/// `omega x r`, and the torque it takes is about its own centre
#[test]
fn a_turntable_drags_along_omega_cross_r_and_takes_the_torque_about_its_centre() {
    let dt = Fix128::from_ratio(1, 120);
    let (coefficient, r) = (0.5, 0.4);
    let centre = vec3(0.5, 0.0, 0.25);
    let (lo, hi) = around();
    let scene = |friction: f64| {
        let mut fluid = point(Vec3Fix::ZERO, bare());
        fluid.positions[0] = centre + vec3(r, 0.0, 0.0);
        let mut fluid = fluid
            .with_body_in_frame(floor(), lo, hi)
            .expect("no walls, no pose");
        assert!(fluid.set_body_friction(0, mu(friction)));
        assert!(fluid.set_body_frame(
            0,
            BodyFrame {
                position: centre,
                angular_velocity: vec3(0.0, 3.0, 0.0),
                ..BodyFrame::AT_ORIGIN
            },
        ));
        fluid.step(dt).expect("no walls");
        fluid
    };
    let (rough, smooth) = (scene(coefficient), scene(0.0));
    // omega x r = (0, 3, 0) x (r, 0, 0) points along -z
    let dv = coefficient * G / 120.0;
    let v = rough.velocities[0];
    assert!(
        length(v - vec3(0.0, 0.0, -dv)) < ROUNDING,
        "{} {} {} m/s, expected -{dv} along z",
        v.x.to_f64(),
        v.y.to_f64(),
        v.z.to_f64()
    );
    let given = rough.config.particle_mass.to_f64() * dv;
    let on_solid = rough.body_friction_impulses()[0].impulse;
    assert!(length(on_solid - vec3(0.0, 0.0, given)) < ROUNDING);
    // both runs meet the same push before the friction, so the rest is the friction's torque:
    // (r, 0, 0) x (0, 0, given)
    let torque = rough.body_angular_impulses()[0] - smooth.body_angular_impulses()[0];
    assert!(
        length(torque - vec3(0.0, -r * given, 0.0)) < ROUNDING,
        "{} {} {} N m s, expected {} about y",
        torque.x.to_f64(),
        torque.y.to_f64(),
        torque.z.to_f64(),
        -r * given
    );
}

/// Every pushed particle keeps sliding, so the friction is `mu` times the whole normal push,
/// and that push is the weight plus the change of vertical momentum. The upper row presses the
/// lower one onto the density map, whose share a friction from the contact alone would miss.
#[test]
fn a_sliding_layer_is_slowed_by_mu_times_the_whole_normal_push() {
    let dt = Fix128::from_ratio(1, 120);
    let coefficient = 0.3;
    let width = PeriodicAxis::new(Fix128::ZERO, fix(0.6)).expect("a period");
    let config = FluidConfig {
        periodic: [Some(width), None, Some(width)],
        ..bare()
    };
    let mut fluid = with_solid(
        block([6, 2, 6], Vec3Fix::ZERO, vec3(2.0, 0.0, 0.0), config),
        floor(),
    );
    assert!(fluid.set_body_friction(0, mu(coefficient)));
    let weight = config.particle_mass.to_f64() * fluid.particle_count() as f64 * G / 120.0;
    let mut pushed_by_map = 0;
    let mut total = 0.0;
    for k in 0..12 {
        let before = momentum(&fluid);
        fluid.step(dt).expect("no walls");
        let change = momentum(&fluid) - before;
        let friction = fluid.body_friction_impulses()[0];
        let push = friction.push.to_f64();
        assert!(
            (push - (weight + change.y.to_f64())).abs() < ROUNDING,
            "step {k}: push {push} N s, weight {weight} N s, change {} N s",
            change.y.to_f64()
        );
        let along = friction.impulse.x.to_f64();
        assert!(
            (along + change.x.to_f64()).abs() < ROUNDING,
            "step {k}: the layer lost {} N s, the floor took {along} N s",
            -change.x.to_f64()
        );
        // each particle is slowed against its own direction, which friction does not turn
        let mut straightest = 1.0_f64;
        for (v, f) in fluid.velocities.iter().zip(fluid.body_particle_forces()) {
            let (x, z) = (v.x.to_f64(), v.z.to_f64());
            assert!(
                x > 0.0,
                "step {k}: a particle stopped, the scene is too long"
            );
            if f.y < Fix128::ZERO {
                straightest = straightest.min(x / (x * x + z * z).sqrt());
            }
        }
        let most = coefficient * push;
        assert!(
            along <= most + ROUNDING && along >= straightest * most - ROUNDING,
            "step {k}: {along} N s, mu N is {most} N s, straightest {straightest}"
        );
        // a centre above the surface that still pushes was held by the density map
        pushed_by_map += fluid
            .positions
            .iter()
            .zip(fluid.body_particle_forces())
            .filter(|(p, f)| p.y.to_f64() > 1e-6 && f.y < Fix128::ZERO)
            .count();
        total += push;
    }
    assert!(pushed_by_map > 0 && total > 0.0, "the map never pushed");
}

/// The friction of a plane with normal `n` stays inside `mu N`, with `N` counted again from
/// the forces; returns the sums of the friction and of the push over the run (N s)
fn stays_inside_the_bound(
    fluid: &mut Fluid,
    n: [f32; 3],
    coefficient: f64,
    steps: usize,
) -> [f64; 2] {
    let dt = Fix128::from_ratio(1, 120);
    let normal = Vec3Fix::new(
        Fix128::from_f32(n[0]),
        Fix128::from_f32(n[1]),
        Fix128::from_f32(n[2]),
    );
    let mut sums = [0.0; 2];
    for k in 0..steps {
        fluid.step(dt).expect("no walls");
        let friction = fluid.body_friction_impulses()[0];
        let (push, taken) = (friction.push.to_f64(), length(friction.impulse));
        let counted = push_counted(fluid, 0, normal, dt);
        // the shift along an f32 normal may leave a centre a few f32 steps inside, and the
        // contact after it pushes that much once more
        let allowed = 16.0 * F32_STEP * (counted + 1.0);
        assert!(
            (push - counted).abs() < allowed,
            "step {k}: push {push} N s, counted {counted} N s"
        );
        assert!(
            taken <= coefficient * push + ROUNDING,
            "step {k}: friction {taken} N s above mu N = {} N s",
            coefficient * push
        );
        sums[0] += taken;
        sums[1] += push;
    }
    sums
}

#[test]
fn a_free_body_sliding_on_level_ground_loses_exactly_the_friction_impulse() {
    let config = FluidConfig {
        viscosity: Fix128::from_ratio(3, 10),
        ..bare()
    };
    let mut fluid = with_solid(
        block([5, 4, 5], Vec3Fix::ZERO, vec3(3.0, 0.0, 0.0), config),
        floor(),
    );
    assert!(fluid.set_body_friction(0, mu(0.5)));
    let mut taken = 0.0;
    for k in 0..30 {
        let [friction, _] = stays_inside_the_bound(&mut fluid, [0.0, 1.0, 0.0], 0.5, 1);
        let stages = fluid.step_momentum();
        let given = (stages.constraints + stages.contacts) * config.particle_mass;
        let solid = fluid.body_friction_impulses()[0].impulse;
        for (axis, a, b) in [("x", given.x, solid.x), ("z", given.z, solid.z)] {
            assert!(
                (a + b).to_f64().abs() < ROUNDING,
                "step {k}, {axis}: the fluid got {} N s, the floor {} N s",
                a.to_f64(),
                b.to_f64()
            );
        }
        assert!(momentum(&fluid).x > Fix128::ZERO, "step {k}: pushed back");
        taken += friction;
    }
    assert!(taken > 0.0, "the floor never rubbed");
}

#[test]
fn a_body_on_gentle_and_steep_slopes_stays_inside_the_bound() {
    for degrees in [0.6_f64, 3.0, 10.0] {
        let t = fix(degrees.to_radians());
        let (sin, cos) = (t.sin().to_f64(), t.cos().to_f64());
        let n = [-(sin as f32), cos as f32, 0.0];
        // lifted so that no centre starts inside the slope
        let corner = vec3(0.0, 0.5 * sin / cos + 0.01, 0.0);
        let mut fluid = with_solid(
            block([5, 3, 5], corner, Vec3Fix::ZERO, bare()),
            half_space(n),
        );
        assert!(fluid.set_body_friction(0, mu(0.5)));
        let [taken, push] = stays_inside_the_bound(&mut fluid, n, 0.5, 40);
        assert!(
            taken > 0.0 && push > 0.0,
            "{degrees} degrees: nothing compared"
        );
    }
}

#[test]
fn in_a_corner_each_solid_keeps_its_own_bound_and_friction_adds_no_energy() {
    let dt = Fix128::from_ratio(1, 120);
    let config = FluidConfig {
        gravity: vec3(-6.0, -8.0, 0.0),
        ..bare()
    };
    let scene = || {
        let cells = block([3, 3, 4], Vec3Fix::ZERO, vec3(0.0, 0.0, 2.0), config);
        with_solid(with_solid(cells, floor()), half_space([1.0, 0.0, 0.0]))
    };
    let (mut fluid, mut slippery) = (scene(), scene());
    let coefficients = [0.4, 0.7];
    for (k, c) in coefficients.iter().enumerate() {
        assert!(fluid.set_body_friction(k, mu(*c)));
    }
    let energy =
        |f: &Fluid| -> f64 { f.velocities.iter().map(|v| v.dot(*v).to_f64()).sum::<f64>() };
    let mut taken = [0.0; 2];
    let mut lost = 0.0;
    for step in 0..40 {
        // the same start for both, so the difference after the step is the friction's
        slippery.positions.copy_from_slice(&fluid.positions);
        slippery.velocities.copy_from_slice(&fluid.velocities);
        fluid.step(dt).expect("no walls");
        slippery.step(dt).expect("no walls");
        let (with, without) = (energy(&fluid), energy(&slippery));
        assert!(
            with <= without + ROUNDING,
            "step {step}: {with} with friction, {without} without"
        );
        lost += without - with;
        for (k, friction) in fluid.body_friction_impulses().iter().enumerate() {
            let size = length(friction.impulse);
            assert!(
                size <= coefficients[k] * friction.push.to_f64() + ROUNDING,
                "step {step}, solid {k}: {size} N s"
            );
            taken[k] += size;
        }
    }
    assert!(lost > 0.0 && taken[0] > 0.0 && taken[1] > 0.0, "{taken:?}");
}

/// Friction moves a centre along the tangent, which leaves a hollow surface by
/// `(shift)^2 / (2 R)`: the contact after it puts the centre back
#[test]
fn a_point_racing_round_a_hollow_ball_is_never_left_inside_the_wall() {
    let radius = 0.5_f32;
    let hollow = solid(ClosureSdf::new(
        move |x, y, z| radius - (x * x + y * y + z * z).sqrt(),
        |x, y, z| {
            let l = (x * x + y * y + z * z).sqrt().max(1e-12);
            (-x / l, -y / l, -z / l)
        },
    ));
    let mut fluid = point(vec3(5.0, 0.0, 0.0), bare());
    fluid.positions[0] = vec3(0.0, -0.5, 0.0);
    let mut fluid = fluid
        .with_sdf_body(hollow, vec3(-0.6, -0.6, -0.2), vec3(0.6, 0.6, 0.2))
        .expect("the field has no walls");
    assert!(fluid.set_body_friction(0, mu(1.0)));
    let dt = Fix128::from_ratio(1, 120);
    let mut largest_step_out = 0.0_f64;
    for k in 0..20 {
        fluid.step(dt).expect("no walls");
        let r = length(fluid.positions[0]);
        assert!(
            r <= 0.5 + 4.0 * F32_STEP,
            "step {k}: {} m inside the wall",
            r - 0.5
        );
        let mass = fluid.config.particle_mass.to_f64();
        let shift = length(fluid.body_friction_impulses()[0].impulse) / mass / 120.0;
        largest_step_out = largest_step_out.max(shift * shift);
    }
    // 2 R = 1 m: the test sees a missing contact only if the shift leaves by more than the
    // f32 allowance
    assert!(largest_step_out > 40.0 * F32_STEP, "{largest_step_out} m");
}

#[test]
fn momentum_and_angular_momentum_close_with_the_solids() {
    let dt = Fix128::from_ratio(1, 120);
    let ball = solid(ClosureSdf::new(
        |x, y, z| (x * x + y * y + z * z).sqrt() - 0.15,
        |x, y, z| {
            let l = (x * x + y * y + z * z).sqrt().max(1e-12);
            (x / l, y / l, z / l)
        },
    ));
    let mut fluid = with_solid(
        block(
            [3, 3, 3],
            vec3(0.1, 0.0, -0.15),
            vec3(-2.0, 0.0, 0.5),
            bare(),
        ),
        floor(),
    );
    fluid = with_solid(fluid, ball);
    assert!(fluid.set_body_friction(0, mu(0.5)));
    assert!(fluid.set_body_friction(1, mu(0.8)));
    let m = fluid.config.particle_mass;
    let gravity = fluid.config.gravity * (m * dt);
    let angular = |f: &Fluid| {
        f.positions
            .iter()
            .zip(&f.velocities)
            .fold(Vec3Fix::ZERO, |l, (x, v)| l + x.cross(*v * m))
    };
    let mut rubbed = [false; 2];
    for k in 0..40 {
        let (p, l) = (momentum(&fluid), angular(&fluid));
        let weight = gravity * Fix128::from_int(fluid.particle_count() as i64);
        let torque = fluid
            .positions
            .iter()
            .fold(Vec3Fix::ZERO, |t, x| t + x.cross(gravity));
        fluid.step(dt).expect("no walls");
        let on_solids = fluid.body_impulses()[0] + fluid.body_impulses()[1];
        let turned = fluid.body_angular_impulses()[0] + fluid.body_angular_impulses()[1];
        let open = momentum(&fluid) - p - weight + on_solids;
        assert!(length(open) < ROUNDING, "step {k}: {} N s", length(open));
        let force = fluid.boundary_force() * dt + on_solids;
        assert!(
            length(force) < ROUNDING,
            "step {k}: boundary_force differs by {} N s",
            length(force)
        );
        let open =
            angular(&fluid) - l - torque + turned - fluid.contact_jump() - fluid.pair_angular();
        assert!(length(open) < ROUNDING, "step {k}: {} N m s", length(open));
        for (r, f) in rubbed.iter_mut().zip(fluid.body_friction_impulses()) {
            *r |= f.impulse != Vec3Fix::ZERO;
        }
    }
    assert_eq!(rubbed, [true, true], "a solid never rubbed");
}

/// The floor `y = 0`, whose walls lose their clearance once its normal was read
struct RefusedAfterOneContact(Arc<AtomicBool>);

impl SdfField for RefusedAfterOneContact {
    fn distance(&self, _x: f32, y: f32, _z: f32) -> f32 {
        y
    }
    fn normal(&self, _x: f32, _y: f32, _z: f32) -> (f32, f32, f32) {
        self.0.store(true, Ordering::SeqCst);
        (0.0, 1.0, 0.0)
    }
    fn wall_clearance(&self) -> f32 {
        if self.0.load(Ordering::SeqCst) {
            0.0
        } else {
            f32::INFINITY
        }
    }
}

#[test]
fn a_solid_refused_during_the_step_gives_no_friction_and_the_other_still_does() {
    // two points far apart, one on each solid: the floor below x < 1, the wall x = -1
    let config = FluidConfig {
        gravity: vec3(-G, -G, 0.0),
        ..bare()
    };
    let mut fluid = Fluid::new(vec![Vec3Fix::ZERO, vec3(-1.0, 1.0, 0.0)], config);
    fluid.velocities.fill(vec3(0.0, 0.0, 1.0));
    let read = Arc::new(AtomicBool::new(false));
    let fluid = with_solid(fluid, solid(RefusedAfterOneContact(Arc::clone(&read))));
    let wall = solid(ClosureSdf::new(
        |x, _, _| x + 1.0,
        |_, _, _| (1.0, 0.0, 0.0),
    ));
    let mut fluid = with_solid(fluid, wall);
    // the density map may have asked for normals while it was built
    read.store(false, Ordering::SeqCst);
    assert!(fluid.set_body_friction(0, mu(0.5)));
    assert!(fluid.set_body_friction(1, mu(0.5)));
    let refused = fluid.step(Fix128::from_ratio(1, 120));
    assert!(refused.is_err(), "the floor was never refused");
    let friction = fluid.body_friction_impulses();
    assert!(
        fluid.body_forces()[0].y < Fix128::ZERO,
        "the floor's one contact is missing"
    );
    assert_eq!(friction[0].impulse, Vec3Fix::ZERO);
    let kept = fluid.velocities[0].z.to_f64();
    assert!(
        (kept - 1.0).abs() < ROUNDING,
        "a refused solid slowed it to {kept} m/s"
    );
    // The wall x = -1 with h = dt = 1/120 s. Gravity gives the point v = (-g h, -g h, 1); the
    // contact takes the normal part, so N = g h along x and the slip is v_t = (0, -g h, 1).
    // Coulomb: v_t' = v_t (1 - mu N / |v_t|), |v_t| = sqrt(1 + (g h)^2). Along z alone the loss
    // is mu g h / |v_t|, a little less than mu g h.
    let fall = -G / 120.0;
    let slip = (1.0 + fall * fall).sqrt();
    let left = 1.0 - 0.5 * G / 120.0 / slip;
    let v = fluid.velocities[1];
    assert!(
        length(v - vec3(0.0, fall * left, left)) < ROUNDING,
        "the wall left its point {} {} {} m/s, expected 0 {} {left}",
        v.x.to_f64(),
        v.y.to_f64(),
        v.z.to_f64(),
        fall * left
    );
}

#[test]
fn a_removed_solid_takes_its_coefficient_along() {
    let dt = Fix128::from_ratio(1, 120);
    // the first solid is far below; the point slides on the second
    let below = solid(ClosureSdf::new(
        |_, y, _| y + 1.5,
        |_, _, _| (0.0, 1.0, 0.0),
    ));
    let mut fluid = with_solid(
        with_solid(point(vec3(1.0, 0.0, 0.0), bare()), below),
        floor(),
    );
    assert!(fluid.set_body_friction(0, mu(0.9)));
    assert!(fluid.set_body_friction(1, mu(0.2)));
    assert!(fluid.remove_body(0));
    assert_eq!(fluid.body_friction(0), Some(mu(0.2)));
    assert_eq!(fluid.body_friction(1), None);
    fluid.step(dt).expect("no walls");
    let slowed = 1.0 - fluid.velocities[0].x.to_f64();
    assert!((slowed - 0.2 * G / 120.0).abs() < ROUNDING, "{slowed} m/s");
}

/// Compares a scene with `mu` = 1 on its solid to the same scene with none, bit for bit, and
/// returns the lowest height a particle reached
fn is_untouched_by_the_coefficient(scene: impl Fn() -> Fluid, advance: impl Fn(&mut Fluid)) -> f64 {
    let (mut rough, mut plain) = (scene(), scene());
    assert!(rough.set_body_friction(0, mu(1.0)));
    for k in 0..30 {
        advance(&mut rough);
        advance(&mut plain);
        assert_eq!(rough.positions, plain.positions, "step {k}");
        assert_eq!(rough.velocities, plain.velocities, "step {k}");
    }
    rough
        .positions
        .iter()
        .map(|p| p.y.to_f64())
        .fold(f64::INFINITY, f64::min)
}

/// The coefficient belongs to the solids added with `with_sdf_body` and `with_body_in_frame`:
/// the tank, the boundary particles and the containers of `step_with_sdf` do not rub
#[test]
fn the_tank_the_boundary_particles_and_a_container_do_not_rub() {
    let dt = Fix128::from_ratio(1, 120);
    // the fall over 30 steps without anything below, g t^2 / 2 (the scheme falls further)
    let fall = G * 0.25 * 0.25 / 2.0;
    let below = || {
        solid(ClosureSdf::new(
            |_, y, _| y + 1.5,
            |_, _, _| (0.0, 1.0, 0.0),
        ))
    };
    let start = vec3(1.0, 0.0, 0.0);
    let tank = is_untouched_by_the_coefficient(
        || {
            with_solid(block([3, 2, 3], Vec3Fix::ZERO, start, bare()), below())
                .with_tank(Vec3Fix::ZERO, vec3(0.6, 1.0, 0.3))
                .expect("the tank has a volume")
        },
        |f| f.step(dt).expect("no walls"),
    );
    assert!(tank >= 0.0, "the tank did not hold: {tank} m");
    let boundary = is_untouched_by_the_coefficient(
        || {
            let mut wall = Vec::new();
            for layer in [-0.05, -0.15] {
                for x in -4..10 {
                    for z in -4..8 {
                        wall.push(vec3(
                            0.05 + 0.1 * f64::from(x),
                            layer,
                            0.05 + 0.1 * f64::from(z),
                        ));
                    }
                }
            }
            with_solid(
                block([3, 2, 3], Vec3Fix::ZERO, start, bare()).with_boundary(wall),
                below(),
            )
        },
        |f| f.step(dt).expect("no walls"),
    );
    assert!(
        boundary > 0.05 - fall,
        "the boundary did not hold: {boundary} m"
    );
    // a container holds the fluid where its field is negative
    let container = [solid(ClosureSdf::new(
        |_, y, _| -y,
        |_, _, _| (0.0, -1.0, 0.0),
    ))];
    let contained = is_untouched_by_the_coefficient(
        || with_solid(block([3, 2, 3], Vec3Fix::ZERO, start, bare()), below()),
        |f| f.step_with_sdf(dt, &container).expect("no walls"),
    );
    assert!(
        contained > 0.05 - fall,
        "the container did not hold: {contained} m"
    );
}

#[test]
fn a_coefficient_of_zero_changes_no_bit() {
    let dt = Fix128::from_ratio(1, 60);
    let scene = || {
        with_solid(
            block(
                [4, 3, 4],
                Vec3Fix::ZERO,
                vec3(1.0, 0.0, 0.0),
                FluidConfig::default(),
            ),
            floor(),
        )
    };
    let (mut unset, mut zero, mut rough) = (scene(), scene(), scene());
    assert_eq!(unset.body_friction(0), Some(FrictionCoefficient::NONE));
    assert!(zero.set_body_friction(0, mu(0.0)));
    assert!(rough.set_body_friction(0, mu(0.5)));
    for _ in 0..20 {
        for f in [&mut unset, &mut zero, &mut rough] {
            f.step(dt).expect("no walls");
        }
        assert_eq!(unset.positions, zero.positions);
        assert_eq!(unset.velocities, zero.velocities);
        assert_eq!(unset.body_impulses(), zero.body_impulses());
        assert_eq!(zero.body_friction_impulses()[0].impulse, Vec3Fix::ZERO);
    }
    assert_ne!(unset.positions, rough.positions, "the floor never rubbed");
}

#[test]
fn degenerate_coefficients_and_solids() {
    let dt = Fix128::from_ratio(1, 120);
    let refused = FrictionCoefficient::new(fix(-0.1)).expect_err("negative");
    assert_eq!(refused.0, fix(-0.1));
    assert_eq!(
        FrictionCoefficient::new(Fix128::ZERO),
        Ok(FrictionCoefficient::NONE)
    );
    assert_eq!(mu(0.25).value(), fix(0.25));

    // no solid, and an index out of range
    let mut fluid = point(vec3(1.0, 0.0, 0.0), bare());
    assert!(!fluid.set_body_friction(0, mu(0.5)));
    assert_eq!(fluid.body_friction(0), None);
    fluid.step(dt).expect("no solids");
    assert!(fluid.body_friction_impulses().is_empty());
    let mut fluid = with_solid(fluid, floor());
    assert!(!fluid.set_body_friction(1, mu(0.5)));

    // no tangential speed: the point rests and nothing divides by it
    let mut still = with_solid(point(Vec3Fix::ZERO, bare()), floor());
    assert!(still.set_body_friction(0, mu(0.5)));
    still.step(dt).expect("no walls");
    assert_eq!(still.velocities[0], Vec3Fix::ZERO);
    assert_eq!(still.body_friction_impulses()[0].impulse, Vec3Fix::ZERO);
    assert!(still.body_friction_impulses()[0].push > Fix128::ZERO);

    // a coefficient far above what is needed stops the point and does not turn it round
    let mut held = with_solid(point(vec3(1.0, 0.0, 0.0), bare()), floor());
    assert!(held.set_body_friction(0, mu(1.0e6)));
    held.step(dt).expect("no walls");
    assert_eq!(held.velocities[0].x, Fix128::ZERO);
    assert!(held.positions[0].x.to_f64().abs() < ROUNDING);
}
