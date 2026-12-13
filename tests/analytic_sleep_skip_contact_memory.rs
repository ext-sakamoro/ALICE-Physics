//! Sleep skip leaves the step memory as a step without it.
//!
//! `PhysicsWorld::set_sleep_skip` promises that the simulation is bit-identical
//! with the skip on or off. A parked body (asleep, at rest, clear of every collider)
//! is left out of the step's stages, and the contact detection used to skip it too.
//! But detection keeps a point within the speculative margin `(|v| + |ω| R) h + |g| h²`
//! of a collider as a contact with a gap, so a ball asleep a hair above an SDF floor
//! has one contact without the skip and none with it. The bodies stayed bit-identical;
//! the step memory (`sdf_touch` / `static_touch` in `serialize_state`), the constraints
//! and `last_step_sdf_contacts` did not. `step_parallel` never parks, so it showed the
//! same split against `step`. A parked body now replays what detection found for it
//! when it was parked.
//!
//! mutants: covers solver

#![cfg(feature = "std")]

use alice_physics_core::material::{PhysicsMaterial, DEFAULT_MATERIAL};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use alice_physics_core::sleeping::SleepState;
use alice_physics_core::solver::{PhysicsWorld, RigidBody, SolverConfig};
use alice_physics_core::static_collider::StaticCollider;
use alice_physics_core::PlaneCollider;

const G: f64 = 10.0;
const H: f64 = 0.1;
const R: f64 = 0.25;

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}

fn sdf_floor(w: &mut PhysicsWorld) {
    w.add_sdf_collider(
        SdfCollider::new_static(
            Box::new(ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0))),
            Vec3Fix::ZERO,
            QuatFix::IDENTITY,
        )
        .expect("a field without walls or with positive clearance"),
    )
    .expect("no body reads a walled collider beyond its clearance");
}

fn config() -> SolverConfig {
    SolverConfig {
        gravity: Vec3Fix::new(Fix128::ZERO, fx(-G), Fix128::ZERO),
        substeps: 1,
        damping_rate: Fix128::ZERO,
        ..SolverConfig::default()
    }
}

/// A ball (e 0.5) dropped from `R + units · g h²` onto an SDF floor: it bounces,
/// settles and falls asleep a hair above the floor.
fn sdf_drop(units: f64, skip: bool) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(config());
    w.set_sleep_skip(skip);
    w.set_sdf_collision_radius(fx(R));
    sdf_floor(&mut w);
    let m = w
        .material_table
        .register(PhysicsMaterial::new(0, Fix128::ZERO, fx(0.5)));
    w.material_table
        .set_pair_override(m, DEFAULT_MATERIAL, Fix128::ZERO, fx(0.5));
    let b = w.add_body(RigidBody::new_dynamic(
        Vec3Fix::new(Fix128::ZERO, fx(R + units * G * H * H), Fix128::ZERO),
        Fix128::ONE,
    ));
    w.set_body_material(b, m);
    w
}

/// Steps both worlds `frames` times and compares the state bytes and the SDF
/// contacts after every step; returns how many steps had a parked body.
fn twins(on: &mut PhysicsWorld, off: &mut PhysicsWorld, frames: usize, ctx: &str) -> usize {
    twins_dt(on, off, frames, fx(H), ctx)
}

fn twins_dt(
    on: &mut PhysicsWorld,
    off: &mut PhysicsWorld,
    frames: usize,
    dt: Fix128,
    ctx: &str,
) -> usize {
    let mut parked_steps = 0;
    for step in 0..frames {
        on.step(dt).expect("nothing in this scene is refused");
        off.step(dt).expect("nothing in this scene is refused");
        assert_eq!(
            on.last_step_sdf_contacts(),
            off.last_step_sdf_contacts(),
            "{ctx}, step {step}: SDF contacts"
        );
        assert_eq!(
            on.serialize_state(),
            off.serialize_state(),
            "{ctx}, step {step}: state bytes"
        );
        if on.stage_work().parked > 0 {
            parked_steps += 1;
        }
    }
    parked_steps
}

const UNITS: [f64; 6] = [5.2, 6.1, 7.0, 9.5, 12.5, 20.5];

#[test]
fn a_ball_asleep_on_an_sdf_floor_keeps_its_contact_memory_under_sleep_skip() {
    let mut compared = 0;
    for units in UNITS {
        let (mut on, mut off) = (sdf_drop(units, true), sdf_drop(units, false));
        let parked = twins(&mut on, &mut off, 40, &format!("{units} units"));
        // the scene reaches the case: the ball is parked while it holds a contact
        assert!(parked > 0, "{units} units: never parked");
        assert!(
            !on.last_step_sdf_contacts().is_empty(),
            "{units} units: no contact while parked"
        );
        compared += 1;
    }
    assert_eq!(compared, UNITS.len());
}

/// Three-ball columns on an SDF floor at the default solver settings (60 Hz, the
/// default substeps): the bottom ball of each touches the floor, the others rest
/// on it; all fall asleep and park.
#[test]
fn a_stack_asleep_on_an_sdf_floor_keeps_its_contact_memory_under_sleep_skip() {
    let half = Fix128::from_ratio(1, 2);
    let build = |skip: bool| {
        let mut w = PhysicsWorld::new(SolverConfig::default());
        w.set_sleep_skip(skip);
        w.set_sdf_collision_radius(half);
        sdf_floor(&mut w);
        for col in 0..3i64 {
            for layer in 0..3i64 {
                let p = Vec3Fix::new(
                    Fix128::from_int(col * 3),
                    half + Fix128::from_int(layer),
                    Fix128::ZERO,
                );
                w.add_body_with_radius(RigidBody::new_dynamic(p, Fix128::ONE), half);
            }
        }
        w
    };
    let (mut on, mut off) = (build(true), build(false));
    let parked = twins_dt(&mut on, &mut off, 600, Fix128::from_ratio(1, 60), "stack");
    assert!(parked > 0, "the stack never parked");
}

/// A ball held asleep 0.05 above a static plane, inside the speculative margin
/// `|g| h² = 0.1` and clear of the plane: it is parked and holds a gap point.
#[test]
fn a_ball_asleep_inside_the_margin_of_a_static_plane_keeps_its_points_under_sleep_skip() {
    let (mut on, mut off) = (hover(true), hover(false));
    let parked = twins(&mut on, &mut off, 20, "static plane");
    assert!(parked > 0, "the ball was never parked");
}

/// A ball held asleep 0.05 above a static plane (see above).
fn hover(skip: bool) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(config());
    w.set_sleep_skip(skip);
    w.add_static_collider(StaticCollider::Plane(PlaneCollider::new(
        Vec3Fix::UNIT_Y,
        Fix128::ZERO,
    )));
    let b = w.add_body_with_radius(
        RigidBody::new_dynamic(
            Vec3Fix::new(Fix128::ZERO, fx(R + 0.05), Fix128::ZERO),
            Fix128::ONE,
        ),
        fx(R),
    );
    w.islands.sleep_data[b].state = SleepState::Sleeping;
    w.islands.sleep_data[b].idle_time = Fix128::from_int(100);
    w
}

/// The margin reads gravity: with `|g|` cut to a quarter it is `0.025`, short of
/// the ball's `0.05` gap, so detection finds no point any more. The skip must
/// not replay the point recorded under the old gravity.
#[test]
fn a_gravity_change_while_parked_is_seen_by_the_replayed_contacts() {
    let (mut on, mut off) = (hover(true), hover(false));
    let before = twins(&mut on, &mut off, 10, "settle");
    assert!(before > 0, "never parked before the change");
    for w in [&mut on, &mut off] {
        w.config.gravity = Vec3Fix::new(Fix128::ZERO, fx(-G / 4.0), Fix128::ZERO);
    }
    twins(&mut on, &mut off, 10, "after the gravity change");
}

/// A ball asleep on an SDF floor, either inside the speculative margin
/// (`0.05` above, under gravity) or overlapping it (`R / 2` deep, no gravity),
/// as a solid body or as a sensor.
fn asleep_on_sdf(sensor: bool, overlap: bool, skip: bool) -> PhysicsWorld {
    let mut cfg = config();
    if overlap {
        cfg.gravity = Vec3Fix::ZERO;
    }
    let mut w = PhysicsWorld::new(cfg);
    w.set_sleep_skip(skip);
    sdf_floor(&mut w);
    let y = if overlap { R / 2.0 } else { R + 0.05 };
    let b = w.add_body_with_radius(
        RigidBody::new_dynamic(Vec3Fix::new(Fix128::ZERO, fx(y), Fix128::ZERO), Fix128::ONE)
            .with_sensor(sensor),
        fx(R),
    );
    w.islands.sleep_data[b].state = SleepState::Sleeping;
    w.islands.sleep_data[b].idle_time = Fix128::from_int(100);
    w
}

/// Detection never makes an SDF contact for a sensor (it passes through), so
/// a parked sensor must not replay one: the replay of a sensor is empty, as
/// the detection without the skip. In the margin scene a solid ball is parked
/// while it holds a contact, so an empty log for the sensor there is the sensor
/// rule and not a scene without contact. (A solid ball overlapping the floor is
/// pushed out and never parked; a sensor overlapping it is parked.)
#[test]
fn a_parked_sensor_on_an_sdf_floor_replays_no_contact() {
    let (mut on, mut off) = (
        asleep_on_sdf(false, false, true),
        asleep_on_sdf(false, false, false),
    );
    assert!(
        twins(&mut on, &mut off, 10, "solid, in the margin") > 0,
        "solid, in the margin: never parked"
    );
    assert!(
        !on.last_step_sdf_contacts().is_empty(),
        "solid, in the margin: no contact, the scene does not reach one"
    );
    let mut compared = 0;
    for overlap in [false, true] {
        let ctx = if overlap {
            "overlapping"
        } else {
            "in the margin"
        };
        let (mut on, mut off) = (
            asleep_on_sdf(true, overlap, true),
            asleep_on_sdf(true, overlap, false),
        );
        let parked = twins(&mut on, &mut off, 10, &format!("sensor, {ctx}"));
        assert!(parked > 0, "sensor, {ctx}: never parked");
        assert!(
            on.last_step_sdf_contacts().is_empty(),
            "sensor, {ctx}: a sensor has no SDF contact"
        );
        compared += 1;
    }
    assert_eq!(compared, 2);
}

#[cfg(feature = "parallel")]
#[test]
fn the_parallel_step_gives_the_serial_bytes_while_a_ball_sleeps_on_an_sdf_floor() {
    let mut compared = 0;
    for units in UNITS {
        let (mut serial, mut parallel) = (sdf_drop(units, true), sdf_drop(units, true));
        for step in 0..40 {
            serial
                .step(fx(H))
                .expect("nothing in this scene is refused");
            parallel
                .step_parallel(fx(H))
                .expect("nothing in this scene is refused");
            assert_eq!(
                parallel.serialize_state(),
                serial.serialize_state(),
                "{units} units, step {step}"
            );
            compared += 1;
        }
    }
    assert_eq!(compared, UNITS.len() * 40);
}
