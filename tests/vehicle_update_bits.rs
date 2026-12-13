//! The bits of `Vehicle::update` driving a chassis through `PhysicsWorld::step`,
//! pinned so that a refactor of the vehicle step (the force computed by a
//! separate function, applied by `update` as before) is shown to change
//! nothing. The digests were taken before that refactor.
//!
//! Each scene drives the default four-wheel vehicle for 300 frames at 60 Hz
//! with inputs that change over time (throttle, brake, steering, a gear
//! shift) and hashes, every frame, the chassis state and every field of the
//! vehicle state.

use alice_physics_core::anisotropic_friction::AnisotropicFriction;
use alice_physics_core::vehicle::{Vehicle, VehicleConfig};
use alice_physics_core::vehicle_dynamics::surface::{FlatGround, RoadCondition, Weather};
use alice_physics_core::vehicle_dynamics::{
    DriverInput, DynamicVehicle, DynamicVehicleConfig, Environment,
};
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, RigidBody, Vec3Fix};
use sha2::{Digest, Sha256};

fn put(h: &mut Sha256, f: Fix128) {
    h.update(f.hi.to_le_bytes());
    h.update(f.lo.to_le_bytes());
}

fn put3(h: &mut Sha256, v: Vec3Fix) {
    put(h, v.x);
    put(h, v.y);
    put(h, v.z);
}

fn run(start_y: Fix128, steering: Fix128) -> String {
    let mut world = PhysicsWorld::new(PhysicsConfig::default());
    let chassis = world.add_body(RigidBody::new_dynamic(
        Vec3Fix::new(Fix128::ZERO, start_y, Fix128::ZERO),
        Fix128::from_int(1200),
    ));
    let mut v = Vehicle::new(VehicleConfig::default());
    let dt = Fix128::from_ratio(1, 60);
    let mut h = Sha256::new();
    for frame in 0..300 {
        v.throttle = if frame < 150 {
            Fix128::from_ratio(3, 4)
        } else {
            Fix128::ZERO
        };
        v.brake = if frame >= 200 {
            Fix128::from_ratio(1, 2)
        } else {
            Fix128::ZERO
        };
        v.steering = if frame >= 60 { steering } else { Fix128::ZERO };
        if frame == 100 {
            v.shift_up();
        }
        v.update(&mut world.bodies[chassis], dt);
        world.step(dt).expect("nothing in this scene is refused");
        let b = &world.bodies[chassis];
        put3(&mut h, b.position);
        put3(&mut h, b.velocity);
        put(&mut h, b.rotation.w);
        put3(
            &mut h,
            Vec3Fix::new(b.rotation.x, b.rotation.y, b.rotation.z),
        );
        put3(&mut h, b.angular_velocity);
        h.update((v.current_gear as u64).to_le_bytes());
        for f in [v.engine_rpm, v.speed_kmh] {
            put(&mut h, f);
        }
        for w in &v.wheel_states {
            for f in [
                w.compression,
                w.suspension_force,
                w.spin_angle,
                w.spin_speed,
                w.lateral_slip,
                w.longitudinal_slip,
            ] {
                put(&mut h, f);
            }
            h.update([u8::from(w.grounded)]);
            put3(&mut h, w.contact_point);
            put3(&mut h, w.ground_normal);
        }
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

// re-recorded (from 6e8b1dae… / 54630c89…) when damping became a rate per second with default 0:
// `run` uses the default config, which had damped the chassis by a retention 0.99 per step
const DROP_AND_TURN: &str = "49a270e8fbe9fafd822bdd92746b315ef6e2c647d7b71626a0978b86821974c4";
const AIRBORNE_START: &str = "d62b2434b75467e811d61813ca865f964b1ec922095f07ad2ec7dc72fcd2b3f9";

/// golden (refactor guard): a chassis dropped onto its wheels, driven,
/// turned right, shifted up, coasting and braking.
#[test]
fn drop_and_turn_bits_are_pinned() {
    assert_eq!(
        run(Fix128::from_ratio(3, 4), Fix128::from_ratio(1, 2)),
        DROP_AND_TURN
    );
}

/// golden (refactor guard): a chassis starting 3 m up (every wheel off the
/// ground for the first frames, then landing) and turning left.
#[test]
fn airborne_start_bits_are_pinned() {
    assert_eq!(
        run(Fix128::from_int(3), -Fix128::from_ratio(1, 3)),
        AIRBORNE_START
    );
}

/// `DynamicVehicle::passenger_car` (no ABS) sliding at 20 m/s on dry asphalt
/// with its wheels rolling, steered 0.1, then held by `brake` and
/// `handbrake` for 120 frames, every frame hashed: chassis state and every
/// wheel field the update writes.
fn run_locked(brake: Fix128, handbrake: Fix128) -> String {
    run_locked_aero(brake, handbrake, true)
}

/// `run_locked` with the aerodynamics on (`passenger_car`) or with drag and
/// lift areas set to 0.
fn run_locked_aero(brake: Fix128, handbrake: Fix128, aero: bool) -> String {
    let mut world = PhysicsWorld::new(PhysicsConfig::default());
    let speed = Fix128::from_int(20);
    let mut body = RigidBody::new_dynamic(
        Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(785, 1000), Fix128::ZERO),
        Fix128::from_int(1000),
    );
    body.velocity = Vec3Fix::new(Fix128::ZERO, Fix128::ZERO, speed);
    let chassis = world.add_body(body);
    let mut config = DynamicVehicleConfig::passenger_car();
    if !aero {
        config.aero.drag_area = Fix128::ZERO;
        config.aero.lift_area = Fix128::ZERO;
    }
    let mut v = DynamicVehicle::new(config);
    for (w, cfg) in v.wheels.iter_mut().zip(&v.config.base.wheels) {
        w.omega = speed / cfg.radius;
    }
    let road = FlatGround {
        height: Fix128::ZERO,
    };
    let cond = RoadCondition {
        material: AnisotropicFriction::tyre_asphalt(),
        weather: Weather::Dry,
        rolling_resistance: Fix128::ZERO,
    };
    let env = Environment {
        condition: &cond,
        wind: None,
        time: Fix128::ZERO,
    };
    let dt = Fix128::from_ratio(1, 60);
    let mut h = Sha256::new();
    for _ in 0..120 {
        v.input = DriverInput {
            throttle: Fix128::ZERO,
            brake,
            handbrake,
            steering: Fix128::from_ratio(1, 10),
        };
        v.update(&mut world.bodies[chassis], &road, &env, dt)
            .expect("the road does not refuse");
        world.step(dt).expect("nothing in this scene is refused");
        let b = &world.bodies[chassis];
        put3(&mut h, b.position);
        put3(&mut h, b.velocity);
        put(&mut h, b.rotation.w);
        put3(
            &mut h,
            Vec3Fix::new(b.rotation.x, b.rotation.y, b.rotation.z),
        );
        put3(&mut h, b.angular_velocity);
        put(&mut h, v.engine_rpm);
        for w in &v.wheels {
            for f in [
                w.compression,
                w.normal_load,
                w.steer_angle,
                w.omega,
                w.spin_angle,
                w.slip_ratio,
                w.slip_tan_alpha,
                w.longitudinal_force,
                w.lateral_force,
                w.brake_torque,
            ] {
                put(&mut h, f);
            }
            h.update([u8::from(w.grounded), u8::from(w.abs_active)]);
            put3(&mut h, w.contact_point);
            put3(&mut h, w.contact_normal);
        }
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

// Drag and lift are taken on the velocity the frame starts with; the two
// digests above the aerodynamics-off pair moved when that changed (from the
// velocity after the frame's contact and friction impulses), the pair with
// drag and lift areas 0 did not.
const HANDBRAKE_LOCK: &str = "c2ae6fed969016fe79abc3fa139ba23bde08566d8749afd92661fbee69718fd3";
const HARD_BRAKE_NO_ABS: &str = "c3874e8b1e1c5b68ce62e3a50f154ae2704b5bf2c98a8cd8846c31233e6a1f3c";
const HANDBRAKE_LOCK_AERO_OFF: &str =
    "9fd109108b0e98b64bd37a6c500f2fcff0f7a4ddf64d501ddf5593aa4c895d29";
const HARD_BRAKE_NO_ABS_AERO_OFF: &str =
    "fc3789646f27d7a1d93482b7efd0cf85b1d48cab8ac0aae41e93e3347789c499";

/// golden (exact bits): rear wheels locked by the handbrake while the car
/// slides and turns. A held spin does not respond to the friction impulse, so
/// its Newton step carries no `r²/I` term; the force it converges to is the
/// same either way, but the iterate the solve stops at is not, so only an
/// exact-bit comparison sees a wrong step.
#[test]
fn handbrake_lock_bits_are_pinned() {
    assert_eq!(run_locked(Fix128::ZERO, Fix128::ONE), HANDBRAKE_LOCK);
}

/// golden (exact bits): full service brake without ABS, all four wheels
/// held, the car sliding and turning (see `handbrake_lock_bits_are_pinned`);
/// the identifier pin `dynamic vehicle` (aerodynamics on).
#[test]
fn hard_brake_without_abs_bits_are_pinned() {
    assert_eq!(run_locked(Fix128::ONE, Fix128::ZERO), HARD_BRAKE_NO_ABS);
}

/// golden (exact bits): the handbrake scene with drag and lift areas 0. It
/// does not depend on when the aerodynamics reads the velocity, so it pins the
/// rest of the update unchanged across that choice.
#[test]
fn handbrake_lock_without_aerodynamics_bits_are_pinned() {
    assert_eq!(
        run_locked_aero(Fix128::ZERO, Fix128::ONE, false),
        HANDBRAKE_LOCK_AERO_OFF
    );
}

/// golden (exact bits): the hard-brake scene with drag and lift areas 0 (see
/// `handbrake_lock_without_aerodynamics_bits_are_pinned`); the identifier pin
/// `dynamic vehicle without aerodynamics`.
#[test]
fn hard_brake_without_abs_without_aerodynamics_bits_are_pinned() {
    assert_eq!(
        run_locked_aero(Fix128::ONE, Fix128::ZERO, false),
        HARD_BRAKE_NO_ABS_AERO_OFF
    );
}
