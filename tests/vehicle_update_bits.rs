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
        world.step(dt);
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
    let mut world = PhysicsWorld::new(PhysicsConfig::default());
    let speed = Fix128::from_int(20);
    let mut body = RigidBody::new_dynamic(
        Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(785, 1000), Fix128::ZERO),
        Fix128::from_int(1000),
    );
    body.velocity = Vec3Fix::new(Fix128::ZERO, Fix128::ZERO, speed);
    let chassis = world.add_body(body);
    let mut v = DynamicVehicle::new(DynamicVehicleConfig::passenger_car());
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
        v.update(&mut world.bodies[chassis], &road, &env, dt);
        world.step(dt);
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

const HANDBRAKE_LOCK: &str = "cf013bb6bb1210143f4dd4bca1a324be651d416eca602f6c7dc87f324988203f";
const HARD_BRAKE_NO_ABS: &str = "9dff63e3bb637415d68a9341d8b088f941cee2109b624f471fd35c9b41ecd79a";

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
/// held, the car sliding and turning (see `handbrake_lock_bits_are_pinned`).
#[test]
fn hard_brake_without_abs_bits_are_pinned() {
    assert_eq!(run_locked(Fix128::ONE, Fix128::ZERO), HARD_BRAKE_NO_ABS);
}
