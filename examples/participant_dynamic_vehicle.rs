//! A car that steers, as a resident of the world: throttle, brake, handbrake,
//! steering and gear live in a world field the caller writes between frames, and the
//! tyres push the chassis at their contact points in every substep.
//!
//! The road is made from the world's own static plane, so a box dropped next to the
//! car lands on the ground the car drives on.
//!
//! Run with `cargo run --example participant_dynamic_vehicle`.

use alice_physics_core::plane_collider::PlaneCollider;
use alice_physics_core::static_collider::StaticCollider;
use alice_physics_core::vehicle_dynamics::participant::{
    DynamicVehicleParticipant, VehicleRoad, DYNAMIC_VEHICLE_INPUTS, DYNAMIC_VEHICLE_INPUT_BRAKE,
    DYNAMIC_VEHICLE_INPUT_GEAR, DYNAMIC_VEHICLE_INPUT_HANDBRAKE, DYNAMIC_VEHICLE_INPUT_STEERING,
    DYNAMIC_VEHICLE_INPUT_THROTTLE, DYNAMIC_VEHICLE_MAX_WHEELS, DYNAMIC_VEHICLE_OBS_ENGINE_RPM,
    DYNAMIC_VEHICLE_OBS_GEAR, DYNAMIC_VEHICLE_OBS_GROUNDED, DYNAMIC_VEHICLE_OBS_PER_WHEEL,
    DYNAMIC_VEHICLE_OBS_WHEELS,
};
use alice_physics_core::vehicle_dynamics::surface::RoadCondition;
use alice_physics_core::vehicle_dynamics::{DynamicVehicle, DynamicVehicleConfig};
use alice_physics_core::world_participant::{FieldLayout, FieldMode, Observed, PortId};
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, RigidBody, Vec3Fix};

const DRIVER: PortId = PortId::new(1);

fn main() -> Result<(), String> {
    let mut world = PhysicsWorld::new(PhysicsConfig::default());
    let ground = StaticCollider::Plane(PlaneCollider::new(Vec3Fix::UNIT_Y, Fix128::ZERO));
    let road = VehicleRoad::try_from(&ground).map_err(|e| e.to_string())?;
    world.add_static_collider(ground);
    world
        .declare_field(
            DRIVER,
            FieldLayout::Channels {
                count: DYNAMIC_VEHICLE_INPUTS,
            },
            FieldMode::Replace,
        )
        .map_err(|e| e.to_string())?;

    let car = DynamicVehicle::new(DynamicVehicleConfig::passenger_car());
    let wheel = car.config.base.wheels[0];
    let mut body = RigidBody::new_dynamic(
        Vec3Fix::new(
            Fix128::ZERO,
            wheel.suspension_rest + wheel.radius - wheel.local_position.y,
            Fix128::ZERO,
        ),
        Fix128::from_int(1200),
    );
    // a car's own moments of inertia (kg m²): pitch, yaw, roll
    body.inv_inertia = Vec3Fix::new(
        Fix128::from_ratio(1, 1800),
        Fix128::from_ratio(1, 2100),
        Fix128::from_ratio(1, 500),
    );
    let chassis = world.add_body(body);
    let id = world
        .body_stable_id(chassis)
        .ok_or("the body was not added")?;
    let resident = DynamicVehicleParticipant::try_new(car, id, road, RoadCondition::dry_asphalt())
        .map_err(|e| e.to_string())?
        .with_inputs(DRIVER);
    println!(
        "{} of at most {DYNAMIC_VEHICLE_MAX_WHEELS} wheels, road {:?}",
        resident.vehicle().config.base.wheels.len(),
        resident.road()
    );
    let index = world
        .add_participant(Box::new(resident))
        .map_err(|e| format!("{e:?}"))?;

    let dt = Fix128::from_ratio(1, 60);
    for frame in 0..480 {
        // decide the input for the next frame (here: a fixed script)
        let (throttle, brake, steering, handbrake) = match frame {
            0..=59 => (0.0, 0.0, 0.0, 1.0),
            60..=239 => (0.6, 0.0, 0.0, 0.0),
            240..=359 => (0.2, 0.0, 0.2, 0.0),
            _ => (0.0, 0.8, 0.0, 0.0),
        };
        let mut input = [Fix128::ZERO; DYNAMIC_VEHICLE_INPUTS];
        input[DYNAMIC_VEHICLE_INPUT_THROTTLE] = Fix128::from_f64(throttle);
        input[DYNAMIC_VEHICLE_INPUT_BRAKE] = Fix128::from_f64(brake);
        input[DYNAMIC_VEHICLE_INPUT_HANDBRAKE] = Fix128::from_f64(handbrake);
        input[DYNAMIC_VEHICLE_INPUT_STEERING] = Fix128::from_f64(steering);
        input[DYNAMIC_VEHICLE_INPUT_GEAR] = Fix128::from_int(i64::from(frame >= 180));
        world
            .set_field(DRIVER, &input)
            .map_err(|e| format!("{e:?}"))?;
        world.step(dt).map_err(|e| format!("{e:?}"))?;

        if frame % 60 == 59 {
            let Some(Observed::Exact(seen)) = world.observe_participant(index) else {
                return Err("the car is not observable".into());
            };
            let read = |channel: u32| {
                seen.values()
                    .iter()
                    .find(|(c, _)| *c == channel)
                    .map_or(f64::NAN, |(_, v)| v.to_f64())
            };
            let load =
                |i: u32| read(DYNAMIC_VEHICLE_OBS_WHEELS + i * DYNAMIC_VEHICLE_OBS_PER_WHEEL + 2);
            let b = world.bodies[chassis];
            println!(
                "{:4.1} s: {:5.2} m/s, yaw {:6.3} rad/s, gear {}, {:4.0} rpm, {} wheels down, load {:5.0} {:5.0} {:5.0} {:5.0} N",
                f64::from(frame + 1) / 60.0,
                b.velocity.length().to_f64(),
                b.angular_velocity.y.to_f64(),
                read(DYNAMIC_VEHICLE_OBS_GEAR),
                read(DYNAMIC_VEHICLE_OBS_ENGINE_RPM),
                read(DYNAMIC_VEHICLE_OBS_GROUNDED),
                load(0),
                load(1),
                load(2),
                load(3),
            );
        }
    }
    Ok(())
}
