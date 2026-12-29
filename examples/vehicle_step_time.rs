//! Step time of a world with one car, by wheels, road and manoeuvre.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::too_many_lines,
    reason = "a timing run"
)]

use std::time::Instant;

use alice_physics_core::vehicle_dynamics::participant::{
    DynamicVehicleParticipant, VehicleRoad, DYNAMIC_VEHICLE_INPUTS,
};
use alice_physics_core::vehicle_dynamics::surface::{InclinedPlane, RoadCondition};
use alice_physics_core::vehicle_dynamics::{DynamicVehicle, DynamicVehicleConfig};
use alice_physics_core::world_participant::{FieldLayout, FieldMode, PortId};
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, QuatFix, RigidBody, Vec3Fix};

const DRIVER: PortId = PortId::new(1);

fn fx(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

fn plane(slope: f64) -> VehicleRoad {
    let t = slope.atan();
    VehicleRoad::Incline(InclinedPlane {
        point: Vec3Fix::ZERO,
        normal: Vec3Fix::new(Fix128::ZERO, fx(t.cos()), fx(-t.sin())),
    })
}

/// `[throttle, brake, handbrake, steering, gear]` at frame `f`
type Driver = fn(usize) -> [f64; 5];

fn run(name: &str, wheels: usize, road: VehicleRoad, slope: f64, speed: f64, driver: Driver) {
    let substeps = 8;
    let mut w = PhysicsWorld::new(PhysicsConfig {
        substeps,
        ..PhysicsConfig::default()
    });
    w.declare_field(
        DRIVER,
        FieldLayout::Channels {
            count: DYNAMIC_VEHICLE_INPUTS,
        },
        FieldMode::Replace,
    )
    .expect("field");
    let mut config = DynamicVehicleConfig::passenger_car();
    let axles = wheels / 2;
    let first = config.base.wheels.clone();
    config.base.wheels = (0..wheels)
        .map(|i| {
            let axle = i / 2;
            let mut wheel = first[if 2 * axle < axles.max(2) { 0 } else { 2 }];
            let z = 1.2 - 2.4 * axle as f64 / (axles - 1) as f64;
            wheel.local_position =
                Vec3Fix::new(fx(if i % 2 == 0 { -0.8 } else { 0.8 }), fx(-0.2), fx(z));
            wheel
        })
        .collect();
    let mass = 250 * wheels as i64;
    let t = slope.atan();
    let ride = 0.8 - 0.3 * 250.0 * 9.81 * t.cos() / 50_000.0;
    let up = Vec3Fix::new(Fix128::ZERO, fx(t.cos()), fx(-t.sin()));
    let along = Vec3Fix::new(Fix128::ZERO, fx(t.sin()), fx(t.cos()));
    let mut body = RigidBody::new_dynamic(up * fx(ride), Fix128::from_int(mass));
    let m = mass as f64;
    body.inv_inertia = Vec3Fix::new(
        fx(1.0 / (1.5 * m)),
        fx(1.0 / (1.8 * m)),
        fx(1.0 / (0.5 * m)),
    );
    body.rotation = QuatFix::from_axis_angle(Vec3Fix::UNIT_X, fx(-t));
    body.prev_rotation = body.rotation;
    body.velocity = along * fx(speed);
    let mut car = DynamicVehicle::new(config);
    for s in &mut car.wheels {
        s.omega = fx(speed / 0.3);
    }
    let chassis = w.add_body(body);
    let id = w.body_stable_id(chassis).expect("id");
    let resident = DynamicVehicleParticipant::try_new(car, id, road, RoadCondition::dry_asphalt())
        .expect("car")
        .with_inputs(DRIVER);
    w.add_participant(Box::new(resident)).expect("register");
    let dt = Fix128::from_ratio(1, 60);
    let mut times = Vec::new();
    for f in 0..240 {
        w.set_field(DRIVER, &driver(f).map(fx)).expect("inputs");
        let start = Instant::now();
        w.step(dt).expect("step");
        times.push(start.elapsed().as_secs_f64() * 1e6);
    }
    let rows = std::mem::take(
        &mut *alice_physics_core::vehicle_dynamics::TRIAL
            .lock()
            .expect("trial"),
    );
    let n = rows.len().max(1) as f64;
    let mean = |f: &dyn Fn(&[f64; 8]) -> f64| rows.iter().map(f).sum::<f64>() / n;
    let mut last: Vec<f64> = rows.iter().filter(|r| r[0] >= 64.0).map(|r| r[1]).collect();
    last.sort_by(f64::total_cmp);
    let mut hist = [0_u32; 9];
    for r in &rows {
        hist[(r[0] as usize) / 8] += 1;
    }
    println!(
        "SWEEP|{name}|wheels={wheels}|solves={}|per_substep={:.2}|mean={:.1}|at_ceiling={:.3}|last_change median={:.2e} max={:.2e}|came_back={:.3} mean_circle={:.1}|hist_by_8={hist:?}|held={:.2}|mean_change sweep8={:.2e}",
        rows.len(),
        n / (240 * substeps) as f64,
        mean(&|r| r[0]),
        last.len() as f64 / n,
        last.get(last.len() / 2).copied().unwrap_or(0.0),
        last.last().copied().unwrap_or(0.0),
        mean(&|r| f64::from(u8::from(r[4] > 0.0))),
        mean(&|r| r[5]),
        mean(&|r| r[7]),
        mean(&|r| r[2]),
    );
    let long = std::mem::take(
        &mut *alice_physics_core::vehicle_dynamics::LONG
            .lock()
            .expect("long"),
    );
    if !long.is_empty() {
        let q = |k: usize, p: f64| {
            let mut v: Vec<f64> = long.iter().map(|r| r[k]).collect();
            v.sort_by(f64::total_cmp);
            v[((v.len() - 1) as f64 * p) as usize]
        };
        println!(
            "LONG|{name}|wheels={wheels}|at_ceiling={}|settled={}|sweeps p50={} p95={} max={}|end_change max={:.1e}|impulse_Ns p50={:.1e} p95={:.1e} max={:.1e}|over_limit p50={:.1e} p95={:.1e} max={:.1e}|velocity p95={:.1e} max={:.1e}|turn p95={:.1e} max={:.1e}",
            long.len(),
            long.iter().filter(|r| r[6] > 0.0).count(),
            q(0, 0.5), q(0, 0.95), q(0, 1.0), q(1, 1.0),
            q(2, 0.5), q(2, 0.95), q(2, 1.0),
            q(3, 0.5), q(3, 0.95), q(3, 1.0),
            q(4, 0.95), q(4, 1.0), q(5, 0.95), q(5, 1.0),
        );
    }
    times.sort_by(f64::total_cmp);
    let per = |t: f64| t / (wheels * substeps) as f64;
    println!(
        "COST|{name}|wheels={wheels}|median_ms={:.3}|p95_ms={:.3}|max_ms={:.3}|per_wheel_substep_us median={:.2} p95={:.2} max={:.2}|z={:.3}",
        times[120] / 1e3,
        times[227] / 1e3,
        times[239] / 1e3,
        per(times[120]),
        per(times[227]),
        per(times[239]),
        w.bodies[chassis].position.z.to_f64(),
    );
}

fn main() {
    for wheels in [4, 8] {
        run(
            "empty road, coasting",
            wheels,
            plane(0.0),
            0.0,
            10.0,
            |_| [0.0; 5],
        );
        run("parked, brake", wheels, plane(0.0), 0.0, 0.0, |_| {
            [0.0, 1.0, 0.0, 0.0, 0.0]
        });
        run("parked on 0.5, brake", wheels, plane(0.5), 0.5, 0.0, |_| {
            [0.0, 1.0, 0.0, 0.0, 0.0]
        });
        run(
            "rolling back on 0.5, brake",
            wheels,
            plane(0.5),
            0.5,
            -2.0,
            |_| [0.0, 1.0, 0.0, 0.0, 0.0],
        );
        run("braking to rest", wheels, plane(0.0), 0.0, 15.0, |_| {
            [0.0, 1.0, 0.0, 0.0, 0.0]
        });
        run("braking in a bend", wheels, plane(0.0), 0.0, 15.0, |_| {
            [0.0, 1.0, 0.0, 0.5, 0.0]
        });
        run(
            "half brake in a bend",
            wheels,
            plane(0.0),
            0.0,
            15.0,
            |_| [0.0, 0.4, 0.0, 0.5, 0.0],
        );
        run("bend with throttle", wheels, plane(0.0), 0.0, 10.0, |_| {
            [1.0, 0.0, 0.0, 0.7, 0.0]
        });
        run("handbrake turn", wheels, plane(0.0), 0.0, 12.0, |f| {
            [0.0, 0.0, f64::from(u8::from(f > 20)), 1.0, 0.0]
        });
        run("pumped", wheels, plane(0.0), 0.0, 15.0, |f| {
            [0.5, f64::from(u8::from(f % 20 < 10)), 0.0, 0.3, 0.0]
        });
    }
}
