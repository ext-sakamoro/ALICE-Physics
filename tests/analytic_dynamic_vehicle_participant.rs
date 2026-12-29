//! Closed-form oracles for `vehicle_dynamics::participant::DynamicVehicleParticipant`,
//! the per-wheel car as a resident of the world. Everything goes through
//! `PhysicsWorld::step`; expected values are closed forms written here in `f64`.
//!
//! Common car (`config`): 1000 kg, wheelbase `a + b = 2.4` m, track 1.6 m, springs
//! 50 kN per rest length 0.3 m, wheel radius 0.3 m, brush tyre 80 / 60 kN, grip 1.0
//! static and 0.8 kinetic, no aerodynamics, no engine braking, no steering geometry.
//! The world has no velocity damping, `g` is read from it.
//!
//! Every closed form is asked at 1, 4 and 8 substeps: the law runs once per
//! substep, so the answer may not depend on their number.
#![cfg(feature = "std")]
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: f64 closed forms of the bicycle model, slopes and stopping distances"
)]

use alice_physics_core::anisotropic_friction::AnisotropicFriction;
use alice_physics_core::heightfield::HeightField;
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::plane_collider::PlaneCollider;
use alice_physics_core::sleeping::SleepConfig;
use alice_physics_core::static_collider::StaticCollider;
use alice_physics_core::trimesh::TriMesh;
use alice_physics_core::vehicle::{Vehicle, VehicleConfig, VehicleParticipant};
use alice_physics_core::vehicle_dynamics::participant::{
    DynamicVehicleParticipant, VehicleParticipantError, VehicleRoad, DYNAMIC_VEHICLE_INPUTS,
    DYNAMIC_VEHICLE_INPUT_BRAKE, DYNAMIC_VEHICLE_INPUT_GEAR, DYNAMIC_VEHICLE_INPUT_HANDBRAKE,
    DYNAMIC_VEHICLE_INPUT_STEERING, DYNAMIC_VEHICLE_INPUT_THROTTLE, DYNAMIC_VEHICLE_MAX_WHEELS,
    DYNAMIC_VEHICLE_OBS_GEAR, DYNAMIC_VEHICLE_OBS_PER_WHEEL, DYNAMIC_VEHICLE_OBS_WHEELS,
    DYNAMIC_VEHICLE_PARTICIPANT_KIND,
};
use alice_physics_core::vehicle_dynamics::powertrain::Differential;
use alice_physics_core::vehicle_dynamics::surface::{
    FlatGround, InclinedPlane, RoadCondition, RoadSurface, Weather,
};
use alice_physics_core::vehicle_dynamics::tire::{BrushTire, MagicFormulaTire, TireModel};
use alice_physics_core::vehicle_dynamics::{
    AbsConfig, DynamicVehicle, DynamicVehicleConfig, Environment,
};
use alice_physics_core::world_participant::{
    FieldLayout, FieldMode, Observed, Participant, ParticipantFault, PortId, StepError, WorldFault,
};
use alice_physics_core::{
    PhysicsConfig, PhysicsWorld, RigidBody, SolverBackend, WorldSnapshotError,
};
use sha2::{Digest, Sha256};

const M: f64 = 1000.0;
const DT: f64 = 1.0 / 60.0;
const RADIUS: f64 = 0.3;
const REST: f64 = 0.3;
const SPRING: f64 = 50_000.0;
const HANG: f64 = 0.2;
const C_ALPHA: f64 = 60_000.0;
const MU_S: f64 = 1.0;
const MU_K: f64 = 0.8;
/// Steering angle at full lock (rad).
const LOCK: f64 = 0.5;
const SUBSTEPS: [usize; 3] = [1, 4, 8];
const DRIVER: PortId = PortId::new(0x4456_0001);

fn fx(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

fn f(x: Fix128) -> f64 {
    if x.is_negative() {
        -(-x).to_f64()
    } else {
        x.to_f64()
    }
}

fn v3(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(fx(x), fx(y), fx(z))
}

/// The largest difference of a coordinate. Not the length of the difference: its
/// squares round to 0 below 2⁻³², 2.3·10⁻¹⁰, which is more than the bounds here.
fn apart(p: Vec3Fix, q: Vec3Fix) -> f64 {
    let d = p - q;
    f(d.x.abs().max(d.y.abs()).max(d.z.abs()))
}

fn dt() -> Fix128 {
    Fix128::from_ratio(1, 60)
}

fn condition() -> RoadCondition {
    RoadCondition {
        material: AnisotropicFriction {
            longitudinal_static: fx(MU_S),
            longitudinal_kinetic: fx(MU_K),
            transverse_static: fx(MU_S),
            transverse_kinetic: fx(MU_K),
            slip_threshold_m_s: fx(0.05),
        },
        weather: Weather::Dry,
        rolling_resistance: Fix128::ZERO,
    }
}

/// The common car, front axle at `+a`, rear axle at `−b`.
fn config(a: f64, b: f64) -> DynamicVehicleConfig {
    let mut c = DynamicVehicleConfig::passenger_car();
    let places = [(-0.8, a), (0.8, a), (-0.8, -b), (0.8, -b)];
    for (w, (x, z)) in c.base.wheels.iter_mut().zip(places) {
        w.local_position = v3(x, -HANG, z);
        w.radius = fx(RADIUS);
        w.suspension_rest = fx(REST);
        w.spring_stiffness = fx(SPRING);
        w.damping = fx(4500.0);
        w.max_steer_angle = if z > 0.0 { fx(LOCK) } else { Fix128::ZERO };
        w.driven = z < 0.0;
    }
    c.wheel_inertia = Fix128::ONE;
    c.tire = TireModel::Brush(BrushTire::try_new(fx(80_000.0), fx(C_ALPHA)).expect("tyre"));
    c.brakes.max_torque_front = fx(10_000.0);
    c.brakes.max_torque_rear = fx(10_000.0);
    c.powertrain.engine_brake_per_rpm = Fix128::ZERO;
    c.aero.drag_area = Fix128::ZERO;
    c.aero.lift_area = Fix128::ZERO;
    c.ackermann = false;
    c
}

/// Height of the centre of mass over the road, along its normal, at rest under the
/// pull `pull` (m/s²) along that normal: `k c = m · pull / 4`.
fn ride_height(pull: f64) -> f64 {
    HANG + RADIUS + REST * (1.0 - M * pull / (4.0 * SPRING))
}

fn flat() -> VehicleRoad {
    VehicleRoad::Flat(FlatGround {
        height: Fix128::ZERO,
    })
}

/// The plane through the origin rising towards `+z` with `tan θ = slope`.
fn incline(slope: f64) -> VehicleRoad {
    let t = slope.atan();
    VehicleRoad::Incline(InclinedPlane {
        point: Vec3Fix::ZERO,
        normal: v3(0.0, t.cos(), -t.sin()),
    })
}

#[derive(Clone, Copy, Default)]
struct Driver {
    throttle: f64,
    brake: f64,
    handbrake: f64,
    steering: f64,
    gear: f64,
}

impl Driver {
    fn values(self) -> [Fix128; DYNAMIC_VEHICLE_INPUTS] {
        let mut v = [Fix128::ZERO; DYNAMIC_VEHICLE_INPUTS];
        v[DYNAMIC_VEHICLE_INPUT_THROTTLE] = fx(self.throttle);
        v[DYNAMIC_VEHICLE_INPUT_BRAKE] = fx(self.brake);
        v[DYNAMIC_VEHICLE_INPUT_HANDBRAKE] = fx(self.handbrake);
        v[DYNAMIC_VEHICLE_INPUT_STEERING] = fx(self.steering);
        v[DYNAMIC_VEHICLE_INPUT_GEAR] = fx(self.gear);
        v
    }
}

fn empty_world(substeps: usize) -> PhysicsWorld {
    PhysicsWorld::new(PhysicsConfig {
        damping_rate: Fix128::ZERO,
        substeps,
        ..PhysicsConfig::default()
    })
}

fn gravity() -> f64 {
    f(PhysicsConfig::default().gravity.length())
}

fn chassis(position: Vec3Fix, rotation: QuatFix, velocity: Vec3Fix) -> RigidBody {
    let mut b = RigidBody::new_dynamic(position, fx(M));
    b.rotation = rotation;
    b.prev_rotation = rotation;
    b.velocity = velocity;
    b.inv_inertia = v3(1.0 / (1.5 * M), 1.0 / (1.8 * M), 1.0 / (0.5 * M));
    b
}

fn id_of(world: &PhysicsWorld, body: usize) -> u64 {
    world.body_stable_id(body).expect("a body of the world")
}

fn add_driver_field(world: &mut PhysicsWorld, id: PortId) {
    world
        .declare_field(
            id,
            FieldLayout::Channels {
                count: DYNAMIC_VEHICLE_INPUTS,
            },
            FieldMode::Replace,
        )
        .expect("declare");
}

/// A car and its world.
struct Scene {
    world: PhysicsWorld,
}

impl Scene {
    /// The car on `road` at ride height, its wheels rolling with its speed when
    /// `rolling`, standing still in themselves otherwise.
    fn new(
        cfg: DynamicVehicleConfig,
        road: VehicleRoad,
        body: RigidBody,
        rolling: bool,
        substeps: usize,
    ) -> Self {
        Self::on(cfg, road, condition(), body, rolling, substeps)
    }

    /// The same on a road in the state `cond`.
    fn on(
        cfg: DynamicVehicleConfig,
        road: VehicleRoad,
        cond: RoadCondition,
        body: RigidBody,
        rolling: bool,
        substeps: usize,
    ) -> Self {
        let mut world = empty_world(substeps);
        add_driver_field(&mut world, DRIVER);
        let mut car = DynamicVehicle::new(cfg);
        if rolling {
            let along = body.rotation.rotate_vec(Vec3Fix::UNIT_Z);
            for w in &mut car.wheels {
                w.omega = body.velocity.dot(along) / fx(RADIUS);
            }
        }
        let index = world.add_body(body);
        world
            .add_participant(Box::new(
                DynamicVehicleParticipant::try_new(car, id_of(&world, index), road, cond)
                    .expect("a car within its limits")
                    .with_inputs(DRIVER),
            ))
            .expect("register");
        Self { world }
    }

    /// On the flat, moving at `speed` along `+z`.
    fn flat(cfg: DynamicVehicleConfig, speed: f64, rolling: bool, substeps: usize) -> Self {
        let body = chassis(
            v3(0.0, ride_height(gravity()), 0.0),
            QuatFix::IDENTITY,
            v3(0.0, 0.0, speed),
        );
        Self::new(cfg, flat(), body, rolling, substeps)
    }

    /// On a slope, nose uphill, rolling downhill at `speed`.
    fn slope(slope: f64, speed: f64, substeps: usize) -> Self {
        let t = slope.atan();
        let up = v3(0.0, t.cos(), -t.sin());
        let body = chassis(
            up * fx(ride_height(gravity() * t.cos())),
            QuatFix::from_axis_angle(Vec3Fix::UNIT_X, fx(-t)),
            v3(0.0, t.sin(), t.cos()) * fx(-speed),
        );
        Self::new(config(1.2, 1.2), incline(slope), body, true, substeps)
    }

    fn drive(&mut self, d: Driver) {
        self.world.set_field(DRIVER, &d.values()).expect("inputs");
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.world.step(dt()).expect("nothing here is refused");
        }
    }

    fn body(&self) -> &RigidBody {
        &self.world.bodies[0]
    }

    fn state(&self) -> Vec<u8> {
        self.world.participant_state(0).expect("a participant")
    }

    fn observed(&self, channel: u32) -> f64 {
        observed(&self.world, 0, channel)
    }

    /// Channel `k` of wheel `i`.
    fn wheel(&self, i: u32, k: u32) -> f64 {
        self.observed(DYNAMIC_VEHICLE_OBS_WHEELS + i * DYNAMIC_VEHICLE_OBS_PER_WHEEL + k)
    }
}

fn observed(world: &PhysicsWorld, participant: usize, channel: u32) -> f64 {
    match world.observe_participant(participant).expect("participant") {
        Observed::Exact(sink) => sink
            .values()
            .iter()
            .find(|(c, _)| *c == channel)
            .map(|(_, v)| f(*v))
            .expect("channel"),
        Observed::Undecided => panic!("undecided"),
    }
}

// ---------------------------------------------------------------------------
// Steering
// ---------------------------------------------------------------------------

/// O1: linear bicycle model, `r = v δ / (L + K v²)`,
/// `K = M (b C_r − a C_f) / (L C_f C_r)`, at 5 and 15 m/s, to both sides. The
/// tolerance of 1 % is derived in
/// `analytic_vehicle_dynamics.rs::linear_bicycle_model_steady_yaw_rate`.
#[test]
fn steady_yaw_rate_is_the_bicycle_models() {
    let (a, b, l, delta) = (1.0, 1.4, 2.4, 0.01);
    let c = 2.0 * C_ALPHA;
    let k = M * (b * c - a * c) / (l * c * c);
    let mut compared = 0;
    for n in SUBSTEPS {
        for speed in [5.0, 15.0] {
            for side in [1.0, -1.0] {
                let mut s = Scene::flat(config(a, b), speed, true, n);
                s.drive(Driver {
                    steering: side * delta / LOCK,
                    ..Driver::default()
                });
                s.frames(180);
                let (mut r, mut v) = (0.0, 0.0);
                for _ in 0..30 {
                    s.frames(1);
                    r += f(s.body().angular_velocity.y) / 30.0;
                    let u = s.body().velocity;
                    v += f(u.x).hypot(f(u.z)) / 30.0;
                }
                let want = side * v * delta / (l + k * v * v);
                compared += 1;
                assert!(
                    (r - want).abs() <= 0.01 * want.abs(),
                    "{n} substeps, {v} m/s: yaw rate {r}, bicycle model {want}"
                );
            }
        }
    }
    assert_eq!(compared, 12);
}

/// O2: at 2 m/s the centre of the rear axle runs on a circle of radius
/// `L / tan δ` (47.96 m at 0.05 rad). Tolerance 1 %, derived in
/// `analytic_vehicle_dynamics.rs::low_speed_turning_radius_matches_wheelbase_over_tan_delta`.
#[test]
fn slow_turning_circle_is_wheelbase_over_tangent() {
    let delta = 0.05_f64;
    let want = 2.4 / delta.tan();
    for n in SUBSTEPS {
        let mut s = Scene::flat(config(1.2, 1.2), 2.0, true, n);
        s.drive(Driver {
            steering: delta / LOCK,
            ..Driver::default()
        });
        s.frames(180);
        let mut p = [(0.0, 0.0); 3];
        for q in &mut p {
            let b = s.body();
            let rear = b.position + b.rotation.rotate_vec(v3(0.0, 0.0, -1.2));
            *q = (f(rear.x), f(rear.z));
            s.frames(180);
        }
        let d = |i: usize, j: usize| (p[i].0 - p[j].0).hypot(p[i].1 - p[j].1);
        let area2 =
            ((p[1].0 - p[0].0) * (p[2].1 - p[0].1) - (p[1].1 - p[0].1) * (p[2].0 - p[0].0)).abs();
        let r = d(0, 1) * d(1, 2) * d(2, 0) / (2.0 * area2);
        assert!(
            (r - want).abs() <= 0.01 * want,
            "{n} substeps: radius {r} m, {want} m expected"
        );
    }
}

/// What the older resident's documentation says: full steering for 2 s at 15 m/s
/// leaves its chassis without any spin.
#[test]
fn the_older_resident_does_not_turn() {
    let mut world = empty_world(8);
    let y = ride_height(gravity());
    let car = world.add_body(chassis(
        v3(0.0, y, 0.0),
        QuatFix::IDENTITY,
        v3(0.0, 0.0, 15.0),
    ));
    let mut vehicle = Vehicle::new(VehicleConfig::default());
    vehicle.steering = Fix128::ONE;
    world
        .add_participant(Box::new(VehicleParticipant::new(vehicle, car)))
        .expect("register");
    for _ in 0..120 {
        world.step(dt()).expect("step");
        assert_eq!(world.bodies[car].angular_velocity, Vec3Fix::ZERO);
    }
    assert!(f(world.bodies[car].velocity.z) > 1.0, "still driving");
}

// ---------------------------------------------------------------------------
// The same law as the frame path
// ---------------------------------------------------------------------------

/// O3: with one substep the resident is `DynamicVehicle::update` followed by the
/// world's step, up to rounding: the resident adds the impulses up, the frame path
/// applies them one by one. At most 1289 of them fall in a step (4 normal, 4 · 64 · 5
/// friction, 4 rolling, 1 air), each rounding a velocity by 2⁻⁶⁴ m/s: 7·10⁻¹⁷ m/s a
/// step, 4·10⁻¹⁴ m/s after 600, so 2·10⁻¹³ m in place, and 6·10⁻¹² m more from the
/// heading at 15 m/s. Bound 10⁻¹⁰ m. Once with the common car and once with
/// everything the law knows: air drag and lift, rolling resistance, the Magic Formula,
/// ABS, anti-roll bars, a locked differential, Ackermann steering and a wet road.
#[test]
fn one_substep_is_the_frame_path() {
    let mut full = config(1.0, 1.4);
    full.aero.drag_area = fx(0.7);
    full.aero.lift_area = fx(-0.5);
    full.tire = TireModel::MagicFormula(MagicFormulaTire::passenger_car());
    full.brakes.abs = Some(AbsConfig {
        target_slip: fx(0.12),
        min_speed: Fix128::ONE,
    });
    full.brakes.handbrake_torque = fx(500.0);
    full.base.anti_roll_stiffness = fx(5000.0);
    full.powertrain.differential = Differential::Locked;
    full.powertrain.engine_brake_per_rpm = fx(0.01);
    full.ackermann = true;
    let mut wet = condition();
    wet.rolling_resistance = fx(0.015);
    wet.weather = Weather::Wet {
        water_depth_mm: Fix128::ONE,
    };
    for (name, cfg, cond) in [
        ("common", config(1.0, 1.4), condition()),
        ("full", full, wet),
    ] {
        let mut s = Scene::on(
            cfg.clone(),
            flat(),
            cond,
            chassis(
                v3(0.0, ride_height(gravity()), 0.0),
                QuatFix::IDENTITY,
                v3(0.0, 0.0, 15.0),
            ),
            true,
            1,
        );
        let mut world = empty_world(1);
        world.set_sleep_config(SleepConfig {
            time_to_sleep: Fix128::from_int(1_000_000),
            ..SleepConfig::default()
        });
        let car = world.add_body(*s.body());
        let mut v = DynamicVehicle::new(cfg);
        for w in &mut v.wheels {
            w.omega = fx(15.0) / fx(RADIUS);
        }
        let env = Environment {
            condition: &cond,
            wind: None,
            time: Fix128::ZERO,
        };
        let mut largest = 0.0_f64;
        for frame in 0..600 {
            let braking = f64::from(u8::from(frame >= 420));
            let d = Driver {
                throttle: 0.2 * (1.0 - braking),
                brake: 0.3 * braking,
                handbrake: 0.1 * braking,
                steering: 0.06,
                gear: 0.0,
            };
            s.drive(d);
            s.frames(1);
            v.input.throttle = fx(d.throttle);
            v.input.brake = fx(d.brake);
            v.input.handbrake = fx(d.handbrake);
            v.input.steering = fx(d.steering);
            v.update(&mut world.bodies[car], &flat(), &env, dt())
                .expect("road");
            world.step(dt()).expect("step");
            largest = largest.max(apart(s.body().position, world.bodies[car].position));
        }
        let turned = f(s.body().rotation.rotate_vec(Vec3Fix::UNIT_Z).x);
        assert!(
            turned.abs() > 0.1,
            "a straight drive proves nothing: {turned}"
        );
        println!("{name}: the paths part by {largest:e} m");
        assert!(largest < 1e-10, "{name}: the paths part by {largest:e} m");
    }
}

// ---------------------------------------------------------------------------
// Standing, sliding, stopping
// ---------------------------------------------------------------------------

/// O4: a standing car takes the height at which its springs carry it and rests.
/// Dropped from 2 cm above, its heave decays with `c / 2 m = 9 /s`: after 10 s
/// nothing of it is left above the rounding (`e⁻⁹⁰`), bound 10⁻¹² m and m/s.
#[test]
fn a_standing_car_rests_at_its_ride_height() {
    let want = ride_height(gravity());
    for n in SUBSTEPS {
        let body = chassis(v3(0.0, want + 0.02, 0.0), QuatFix::IDENTITY, Vec3Fix::ZERO);
        let mut s = Scene::new(config(1.2, 1.2), flat(), body, false, n);
        s.frames(600);
        let (y, vy) = (f(s.body().position.y), f(s.body().velocity.y));
        assert!(
            (y - want).abs() < 1e-12 && vy.abs() < 1e-12,
            "{n} substeps: {y} m ({want} expected), {vy:e} m/s"
        );
        assert!(!s.world.is_sleeping(0), "a sleeping car proves nothing");
    }
}

/// Way downhill since `p0` on a slope.
fn downhill(s: &Scene, p0: Vec3Fix, slope: f64) -> f64 {
    let t = slope.atan();
    -f((s.body().position - p0).dot(v3(0.0, t.sin(), t.cos())))
}

/// O5: locked wheels hold a car that stands on a 0.3 slope for 10 s: it moves
/// less than `g sin θ h²` (one substep of the slope's pull), and in the second half
/// no further than in the first.
#[test]
fn a_braked_car_holds_on_a_slope() {
    let slope = 0.3_f64;
    for n in SUBSTEPS {
        let h = DT / n as f64;
        let bound = gravity() * slope.atan().sin() * h * h;
        let mut s = Scene::slope(slope, 0.0, n);
        s.drive(Driver {
            brake: 1.0,
            ..Driver::default()
        });
        s.frames(120);
        let p0 = s.body().position;
        let mut half = [0.0_f64; 2];
        for (k, most) in half.iter_mut().enumerate() {
            for _ in 0..300 {
                s.frames(1);
                *most = most.max(downhill(&s, p0, slope).abs());
            }
            assert!(
                *most <= bound,
                "{n} substeps, half {k}: {most:e} > {bound:e}"
            );
        }
        assert!(half[1] <= half[0] + 1e-9, "{n} substeps: {half:?} grows");
        assert!(!s.world.is_sleeping(0), "a sleeping car proves nothing");
    }
}

/// O5b: on a slope of 1.2, above the static coefficient, the locked car slides with
/// `g (sin θ − μ_k cos θ) = 2.561 m/s²`, to 0.5 % as derived in
/// `analytic_vehicle_dynamics.rs::slope_above_static_friction_slides_with_kinetic_deceleration`.
#[test]
fn a_braked_car_slides_on_a_steep_slope() {
    let slope = 1.2_f64;
    let t = slope.atan();
    let want = gravity() * (t.sin() - MU_K * t.cos());
    for n in SUBSTEPS {
        // already faster than ten times the slip floor of 0.5 m/s
        let mut s = Scene::slope(slope, 6.0, n);
        s.drive(Driver {
            brake: 1.0,
            ..Driver::default()
        });
        s.frames(60);
        let speed = |s: &Scene| -f(s.body().velocity.dot(v3(0.0, t.sin(), t.cos())));
        let v = speed(&s);
        s.frames(60);
        let got = speed(&s) - v;
        assert!(
            (got - want).abs() <= 0.005 * want,
            "{n} substeps: {got} m/s², {want} expected"
        );
    }
}

/// O5c: a car braked while it rolls downhill at 2 m/s should stop and stay, on every
/// slope below the kinetic coefficient. The law creeps on instead.
#[test]
#[ignore = "known defect: vehicle locked wheels creep downhill"]
fn a_car_braked_while_rolling_downhill_stays() {
    let mut creeping = Vec::new();
    for slope in [0.3_f64, 0.5, 0.6] {
        for n in SUBSTEPS {
            let h = DT / n as f64;
            let still = gravity() * slope.atan().sin() * h * h;
            let mut s = Scene::slope(slope, 2.0, n);
            s.drive(Driver {
                brake: 1.0,
                ..Driver::default()
            });
            s.frames(480);
            let p0 = s.body().position;
            s.frames(120);
            let way = downhill(&s, p0, slope);
            assert!(!s.world.is_sleeping(0), "a sleeping car proves nothing");
            if way.abs() > still {
                creeping.push((slope, n, way));
            }
        }
    }
    assert!(creeping.is_empty(), "creeping: {creeping:?}");
}

/// The steepest slope the documentation names for it: rolling down 0.2, the
/// braked car stops and stays.
#[test]
fn a_car_braked_on_the_documented_slope_stays() {
    let slope = 0.2_f64;
    for n in SUBSTEPS {
        let h = DT / n as f64;
        let still = gravity() * slope.atan().sin() * h * h;
        let mut s = Scene::slope(slope, 2.0, n);
        s.drive(Driver {
            brake: 1.0,
            ..Driver::default()
        });
        s.frames(300);
        let p0 = s.body().position;
        s.frames(120);
        let way = downhill(&s, p0, slope);
        assert!(!s.world.is_sleeping(0), "a sleeping car proves nothing");
        assert!(way.abs() <= still, "{n} substeps: {way:e} m in 2 s");
    }
}

/// O6: from 20 m/s with locked wheels the car stops after `v² / (2 μ_k g) = 25 m`
/// (at `g = 10`). Tolerance: `v h` for the steps of the integration and
/// `v_floor² / a` for the last stretch below the slip floor of 0.5 m/s. On the
/// way, `M μ_k g y / L` of load moves to the front axle, `y` the height of the
/// centre of mass at that moment, to 2 % (the car pitches about 3 cm over its
/// wheelbase of 2.4 m).
#[test]
fn locked_wheels_stop_the_car_and_load_the_front_axle() {
    let (v, g) = (20.0, gravity());
    let a = MU_K * g;
    let want = v * v / (2.0 * a);
    for n in SUBSTEPS {
        let h = DT / n as f64;
        let mut s = Scene::flat(config(1.2, 1.2), v, false, n);
        s.drive(Driver {
            brake: 1.0,
            ..Driver::default()
        });
        s.frames(90);
        let front = s.wheel(0, 2) + s.wheel(1, 2);
        let rear = s.wheel(2, 2) + s.wheel(3, 2);
        let moved = (front - rear) / 2.0;
        let expected = M * a * f(s.body().position.y) / 2.4;
        assert!(
            (moved - expected).abs() <= 0.02 * expected,
            "{n} substeps: {moved} N moved forward, {expected} expected"
        );
        s.frames(150);
        let way = f(s.body().position.z);
        assert!(
            (way - want).abs() <= v * h + 0.25 / a,
            "{n} substeps: {way} m, {want} expected"
        );
        // heave and pitch die out with about 9 /s: after 5 s more nothing is left
        s.frames(300);
        let rest = f(s.body().velocity.length());
        assert!(rest < 1e-6, "{n} substeps: still {rest:e} m/s");
    }
}

// ---------------------------------------------------------------------------
// State and digest
// ---------------------------------------------------------------------------

/// O7: a snapshot taken in the middle of a held stop, with anchors set, in the
/// middle of a bend and in second gear, restored into a fresh world, runs on
/// bit for bit.
#[test]
fn a_restored_drive_runs_on_bit_for_bit() {
    let held = || {
        let mut s = Scene::slope(0.3, 0.0, 8);
        s.drive(Driver {
            brake: 1.0,
            ..Driver::default()
        });
        s
    };
    let bend = || {
        let mut s = Scene::flat(config(1.0, 1.4), 15.0, true, 8);
        s.drive(Driver {
            throttle: 0.4,
            steering: 0.1,
            gear: 1.0,
            ..Driver::default()
        });
        s
    };
    let scenes: [(&str, &dyn Fn() -> Scene); 2] = [("held", &held), ("bend", &bend)];
    for (name, make) in scenes {
        let mut a = make();
        a.frames(60);
        let snap = a.world.snapshot_world();
        let mut b = make();
        b.world.restore_world(&snap).expect("restore");
        assert_eq!(a.state(), b.state(), "{name}: payload");
        for _ in 0..60 {
            a.frames(1);
            b.frames(1);
            assert_eq!(a.world.snapshot_world(), b.world.snapshot_world(), "{name}");
        }
    }
    let mut s = held();
    s.frames(60);
    let state = s.state();
    for i in 0..4 {
        let flag = HEAD + (i + 1) * WHEEL - 49;
        assert_eq!(state[flag], 1, "wheel {i} is anchored in the held scene");
    }
    let mut s = bend();
    s.frames(1);
    assert!((s.observed(DYNAMIC_VEHICLE_OBS_GEAR) - 1.0).abs() < 1e-12);
}

/// Bytes of the payload before the wheels, and per wheel.
const HEAD: usize = 100;
const WHEEL: usize = 307;

/// A resident with its own inputs.
fn build(
    cfg: DynamicVehicleConfig,
    road: VehicleRoad,
    cond: RoadCondition,
) -> Result<DynamicVehicleParticipant, VehicleParticipantError> {
    DynamicVehicleParticipant::try_new(DynamicVehicle::new(cfg), 0, road, cond)
}

fn payload(p: &DynamicVehicleParticipant) -> Vec<u8> {
    let mut out = Vec::new();
    p.write_state(&mut out);
    out
}

fn hill(edit: impl Fn(&mut HeightField)) -> VehicleRoad {
    let mut field = HeightField::flat(4, 3, Fix128::ONE, Vec3Fix::ZERO, Fix128::ZERO);
    edit(&mut field);
    VehicleRoad::HeightField(field)
}

type EditConfig = (&'static str, fn(&mut DynamicVehicleConfig));
type EditCondition = (&'static str, fn(&mut RoadCondition));

/// O7, digest: every argument alone changes the digest, one height of the field
/// included, and then a snapshot is refused with the state unchanged. The gear of the
/// moment is state and changes nothing.
#[test]
fn every_argument_is_in_the_digest() {
    let one = Fix128::ONE;
    let own = config(1.2, 1.2);
    let base = build(own.clone(), flat(), condition()).expect("car");
    let blob = payload(&base);
    assert_eq!(blob.len(), HEAD + 4 * WHEEL);
    let mut others: Vec<(&str, DynamicVehicleParticipant)> = Vec::new();

    let configs: [EditConfig; 37] = [
        ("position", |c| c.base.wheels[3].local_position.x = fx(0.7)),
        ("rest", |c| c.base.wheels[0].suspension_rest = fx(0.31)),
        ("spring", |c| {
            c.base.wheels[0].spring_stiffness = fx(5e4 + 1.0)
        }),
        ("damping", |c| c.base.wheels[0].damping = fx(4501.0)),
        ("radius", |c| c.base.wheels[0].radius = fx(0.31)),
        ("steer", |c| c.base.wheels[0].max_steer_angle = fx(0.4)),
        ("driven", |c| c.base.wheels[0].driven = true),
        ("has brake", |c| c.base.wheels[0].has_brake = false),
        ("progressive", |c| {
            c.base.wheels[0].progressive_rate = Fix128::ONE
        }),
        ("bump", |c| c.base.wheels[0].bump_damping = Fix128::ONE),
        ("rebound", |c| {
            c.base.wheels[0].rebound_damping = Fix128::ONE
        }),
        ("bump stop", |c| {
            c.base.wheels[0].bump_stop_stiffness = Fix128::ONE
        }),
        ("threshold", |c| {
            c.base.wheels[0].bump_stop_threshold = fx(0.5)
        }),
        ("anti-roll", |c| c.base.anti_roll_stiffness = fx(7.0)),
        ("inertia", |c| c.wheel_inertia = fx(2.0)),
        ("tyre long", |c| {
            c.tire = TireModel::Brush(BrushTire::try_new(fx(8e4 + 1.0), fx(6e4)).expect("tyre"));
        }),
        ("tyre side", |c| {
            c.tire = TireModel::Brush(BrushTire::try_new(fx(8e4), fx(6e4 + 1.0)).expect("tyre"));
        }),
        ("tyre model", |c| {
            c.tire = TireModel::MagicFormula(MagicFormulaTire::passenger_car());
        }),
        ("pressure", |c| c.tyre_pressure_kpa = fx(221.0)),
        ("front brake", |c| c.brakes.max_torque_front = fx(1.0)),
        ("rear brake", |c| c.brakes.max_torque_rear = fx(1.0)),
        ("handbrake", |c| c.brakes.handbrake_torque = fx(1.0)),
        ("abs", |c| {
            c.brakes.abs = Some(AbsConfig {
                target_slip: fx(0.12),
                min_speed: Fix128::ONE,
            });
        }),
        ("abs slip", |c| {
            c.brakes.abs = Some(AbsConfig {
                target_slip: fx(0.13),
                min_speed: Fix128::ONE,
            });
        }),
        ("abs speed", |c| {
            c.brakes.abs = Some(AbsConfig {
                target_slip: fx(0.12),
                min_speed: fx(2.0),
            });
        }),
        ("curve", |c| c.powertrain.curve.points[0].1 = fx(1.0)),
        ("curve speed", |c| c.powertrain.curve.points[0].0 = fx(1.0)),
        ("gears", |c| c.powertrain.gear_ratios[1] = fx(2.0)),
        ("idle", |c| c.powertrain.idle_rpm = fx(700.0)),
        ("limit", |c| c.powertrain.max_rpm = fx(6000.0)),
        ("engine brake", |c| {
            c.powertrain.engine_brake_per_rpm = fx(0.01)
        }),
        ("final drive", |c| c.powertrain.final_drive = fx(1.1)),
        ("differential", |c| {
            c.powertrain.differential = Differential::Locked
        }),
        ("air", |c| c.aero.air_density = Fix128::ONE),
        ("drag", |c| c.aero.drag_area = Fix128::ONE),
        ("lift", |c| c.aero.lift_area = Fix128::ONE),
        ("ackermann", |c| c.ackermann = true),
    ];
    for (name, edit) in configs {
        let mut c = own.clone();
        edit(&mut c);
        others.push((name, build(c, flat(), condition()).expect(name)));
    }
    let mut c = own.clone();
    c.slip_velocity_floor = fx(0.4);
    others.push(("floor", build(c, flat(), condition()).expect("car")));

    let conditions: [EditCondition; 10] = [
        ("mu x s", |c| c.material.longitudinal_static = fx(0.9)),
        ("mu x k", |c| c.material.longitudinal_kinetic = fx(0.7)),
        ("mu y s", |c| c.material.transverse_static = fx(0.9)),
        ("mu y k", |c| c.material.transverse_kinetic = fx(0.7)),
        ("threshold", |c| c.material.slip_threshold_m_s = fx(0.06)),
        ("rolling", |c| c.rolling_resistance = fx(0.01)),
        ("wet", |c| {
            c.weather = Weather::Wet {
                water_depth_mm: Fix128::ONE,
            };
        }),
        ("wetter", |c| {
            c.weather = Weather::Wet {
                water_depth_mm: fx(2.0),
            };
        }),
        ("snow", |c| c.weather = Weather::Snow),
        ("ice", |c| c.weather = Weather::Ice),
    ];
    for (name, edit) in conditions {
        let mut c = condition();
        edit(&mut c);
        others.push((name, build(own.clone(), flat(), c).expect(name)));
    }

    let plane =
        |point: Vec3Fix, normal: Vec3Fix| VehicleRoad::Incline(InclinedPlane { point, normal });
    let roads = [
        ("height", VehicleRoad::Flat(FlatGround { height: one })),
        ("plane", plane(Vec3Fix::ZERO, Vec3Fix::UNIT_Y)),
        ("plane point", plane(Vec3Fix::UNIT_X, Vec3Fix::UNIT_Y)),
        ("plane normal", plane(Vec3Fix::ZERO, v3(0.6, 0.8, 0.0))),
        ("field", hill(|_| ())),
        (
            "one height",
            hill(|h| h.heights[7] = Fix128::from_raw(0, 1)),
        ),
        ("sides", hill(|h| (h.width, h.depth) = (h.depth, h.width))),
        ("spacing", hill(|h| h.spacing = fx(2.0))),
        ("origin", hill(|h| h.origin.z = Fix128::ONE)),
    ];
    for (name, road) in roads {
        others.push((name, build(own.clone(), road, condition()).expect(name)));
    }
    others.push((
        "chassis",
        DynamicVehicleParticipant::try_new(
            DynamicVehicle::new(own.clone()),
            1,
            flat(),
            condition(),
        )
        .expect("car"),
    ));
    others.push(("field id", base.clone().with_inputs(DRIVER)));

    let digest = |p: &DynamicVehicleParticipant| payload(p)[4..12].to_vec();
    let mut seen = vec![digest(&base)];
    for (name, p) in &others {
        let d = digest(p);
        assert!(!seen.contains(&d), "{name} is not in the digest");
        seen.push(d);
        assert!(p.check_state(&blob).is_err(), "{name}: another car's state");
    }
    assert_eq!(others.len(), 37 + 1 + 10 + 9 + 2);

    let mut shifted = own;
    shifted.powertrain.current_gear = 2;
    let shifted = build(shifted, flat(), condition()).expect("car");
    assert_eq!(digest(&shifted), digest(&base), "the gear is state");
    let mut back = base.clone();
    back.check_state(&payload(&shifted)).expect("the same car");
    back.read_state(&payload(&shifted));
    assert_eq!(back.vehicle().config.powertrain.current_gear, 2);
}

/// A payload with one thing wrong is refused, by the check and by the world, and
/// changes nothing.
#[test]
fn a_damaged_state_is_refused() {
    let mut s = Scene::slope(0.3, 0.0, 8);
    s.drive(Driver {
        brake: 1.0,
        ..Driver::default()
    });
    s.frames(30);
    let good = s.state();
    let car = {
        let own = DynamicVehicle::new(config(1.2, 1.2));
        DynamicVehicleParticipant::try_new(own, 0, incline(0.3), condition())
            .expect("car")
            .with_inputs(DRIVER)
    };
    car.check_state(&good).expect("its own state");
    let anchor = HEAD + WHEEL - 48;
    let omega = HEAD + 1 + 6 * 16 + 3 * 16;
    type Edit = Box<dyn Fn(&mut Vec<u8>)>;
    let set = |at: usize, x: f64| -> Edit {
        Box::new(move |b| {
            let x = fx(x);
            b[at..at + 8].copy_from_slice(&x.hi.to_le_bytes());
            b[at + 8..at + 16].copy_from_slice(&x.lo.to_le_bytes());
        })
    };
    let damages: Vec<(&str, Edit)> = vec![
        ("short", Box::new(|b| b.truncate(b.len() - 1))),
        ("long", Box::new(|b| b.push(0))),
        ("empty", Box::new(Vec::clear)),
        ("version", Box::new(|b| b[0] = 2)),
        ("digest", Box::new(|b| b[4] ^= 1)),
        ("gear past the table", Box::new(|b| b[12] = 5)),
        ("gear beyond an index", Box::new(|b| b[19] = 0x80)),
        ("throttle", set(36, 1.5)),
        ("brake", set(52, -0.5)),
        ("handbrake", set(68, 1.5)),
        ("steering", set(84, -1.5)),
        ("grounded flag", Box::new(|b| b[HEAD] = 2)),
        ("abs flag", Box::new(move |b| b[anchor - 2] = 2)),
        ("anchor flag", Box::new(move |b| b[anchor - 1] = 2)),
        ("absent anchor", Box::new(move |b| b[anchor - 1] = 0)),
        ("anchor place", set(anchor, 1.1e6)),
        ("spin", set(omega, 4e4)),
        ("spin beyond the range of its rim", set(omega, 9e18)),
    ];
    for (name, damage) in damages {
        let mut bad = good.clone();
        damage(&mut bad);
        assert_ne!(bad, good, "{name}");
        assert!(car.check_state(&bad).is_err(), "{name} must be refused");
        let mut kept = car.clone();
        kept.read_state(&bad);
        assert_eq!(payload(&kept), payload(&car), "{name} was read");
    }

    let snap = s.world.snapshot_world();
    let mut other = Scene::slope(0.31, 0.0, 8);
    let before = other.world.snapshot_world();
    assert!(matches!(
        other.world.restore_world(&snap),
        Err(WorldSnapshotError::ParticipantState { index: 0, .. })
    ));
    assert_eq!(other.world.snapshot_world(), before);
}

// ---------------------------------------------------------------------------
// Roads
// ---------------------------------------------------------------------------

/// O8: a plane and a height field whose points lie on it are the same road. The
/// field finds its surface by halving a step 64 times, and its heights and normals
/// are rounded at 2⁻⁶⁴; the bound of `one_substep_is_the_frame_path` holds here
/// for the same reason: rounding errors a step, never amplified.
#[test]
fn a_plane_and_its_height_field_are_one_road() {
    let slope = 0.05_f64;
    let t = slope.atan();
    // the slope as the field sees it: exact multiples of one height step
    let step = fx(slope);
    let heights = (0..40_i64)
        .flat_map(|z| (0..40).map(move |_| step * Fix128::from_int(z - 10)))
        .collect();
    let field = HeightField::new(heights, 40, 40, Fix128::ONE, v3(-20.0, 0.0, -10.0));
    let up = Vec3Fix::new(Fix128::ZERO, Fix128::ONE, -step).normalize();
    let plane = InclinedPlane {
        point: Vec3Fix::ZERO,
        normal: up,
    };
    let run = |road: VehicleRoad| {
        let body = chassis(
            up * fx(ride_height(gravity() * t.cos())),
            QuatFix::from_axis_angle(Vec3Fix::UNIT_X, fx(-t)),
            v3(0.0, t.sin(), t.cos()) * fx(8.0),
        );
        let mut s = Scene::new(config(1.2, 1.2), road, body, true, 4);
        s.drive(Driver {
            steering: 0.05,
            ..Driver::default()
        });
        s.frames(120);
        s.body().position
    };
    let (p, q) = (
        run(VehicleRoad::Incline(plane)),
        run(VehicleRoad::HeightField(field)),
    );
    assert!(f(p.z) > 10.0, "it drove over the field: {}", f(p.z));
    let gap = apart(p, q);
    println!("the roads part by {gap:e} m");
    assert!(gap < 1e-10, "the roads part by {gap:e} m");
}

/// O10: the road made from a world's collider has that collider's surface: a probe
/// straight down finds the closed-form height of the plane, and of a surface
/// `x z / 10` (bilinear, so exact between grid points), with the field's origin off
/// zero on all three axes. A mesh is refused by name.
#[test]
fn a_road_is_made_from_a_static_collider() {
    let n = v3(0.6, 0.8, 0.0);
    let plane = StaticCollider::Plane(PlaneCollider::new(n, fx(2.0)));
    let origin = (3.0, -2.0);
    let heights = (0..6)
        .flat_map(|z| {
            (0..6).map(move |x| {
                let (x, z) = (origin.0 + 0.5 * f64::from(x), origin.1 + 0.5 * f64::from(z));
                fx(x * z / 10.0)
            })
        })
        .collect();
    let field = HeightField::new(heights, 6, 6, fx(0.5), v3(origin.0, 5.0, origin.1));
    let bump = field.clone();
    let field = StaticCollider::HeightField(field);
    type Surface = fn(f64, f64) -> f64;
    let cases: [(&StaticCollider, Surface); 2] = [
        (&plane, |x, _| (2.0 - 0.6 * x) / 0.8),
        (&field, |x, z| x * z / 10.0),
    ];
    let down = -Vec3Fix::UNIT_Y;
    let mut compared = 0;
    for (collider, height) in cases {
        let road = VehicleRoad::try_from(collider).expect("a plane or a field");
        for (x, z) in [(3.1, -1.9), (3.7, -0.3), (4.9, 0.2), (5.2, -1.1)] {
            let from = 6.0;
            let hit = road
                .probe(v3(x, from, z), down, fx(20.0))
                .expect("not refused")
                .expect("ground below");
            let want = height(x, z);
            assert!(
                (f(hit.point.y) - want).abs() < 1e-12
                    && (f(hit.distance) - (from - want)).abs() < 1e-12,
                "({x}, {z}): {} m, {want} expected",
                f(hit.point.y)
            );
            compared += 1;
        }
    }
    assert_eq!(compared, 8);
    // neither the collider nor the road adds the field's `origin.y`: a ball of 0.2 m
    // touches with its centre 0.1 m over the closed form and not 0.3 m over it
    let ball = |over: f64| bump.collide_sphere(v3(4.0, -0.4 + over, -1.0), fx(0.2));
    assert!(ball(0.1).is_some() && ball(0.3).is_none());
    let mesh = TriMesh::from_indexed(
        &[Vec3Fix::ZERO, Vec3Fix::UNIT_Z, Vec3Fix::UNIT_X],
        &[0, 1, 2],
    );
    let refused = VehicleRoad::try_from(&StaticCollider::TriMesh(mesh));
    assert_eq!(refused.err(), Some(VehicleParticipantError::Mesh));
}

// ---------------------------------------------------------------------------
// Limits
// ---------------------------------------------------------------------------

type Limit = (&'static str, fn(&mut DynamicVehicleConfig, f64), f64, f64);

/// Every value at its limit is taken and one step beyond is refused by name.
/// The row holds the last value taken and the first value tried beyond it.
#[test]
fn values_at_their_limits_are_taken_and_beyond_them_refused() {
    let rows: [Limit; 40] = [
        (
            "wheel position",
            |c, x| c.base.wheels[0].local_position = v3(x, 0.0, 0.0),
            20.0,
            20.01,
        ),
        (
            "wheel position",
            |c, x| c.base.wheels[0].local_position = v3(0.0, x, 0.0),
            -20.0,
            -4e9,
        ),
        (
            "suspension length",
            |c, x| c.base.wheels[0].suspension_rest = fx(x),
            20.0,
            20.01,
        ),
        (
            "suspension length",
            |c, x| c.base.wheels[0].suspension_rest = fx(x),
            0.0011,
            0.0009,
        ),
        (
            "wheel radius",
            |c, x| c.base.wheels[0].radius = fx(x),
            20.0,
            20.01,
        ),
        (
            "wheel radius",
            |c, x| c.base.wheels[0].radius = fx(x),
            0.0011,
            0.0,
        ),
        (
            "spring stiffness",
            |c, x| c.base.wheels[0].spring_stiffness = fx(x),
            1e7,
            1.1e7,
        ),
        (
            "spring stiffness",
            |c, x| c.base.wheels[0].spring_stiffness = fx(x),
            0.0,
            -1.0,
        ),
        (
            "progressive rate",
            |c, x| c.base.wheels[0].progressive_rate = fx(x),
            10.0,
            10.1,
        ),
        (
            "bump stop stiffness",
            |c, x| c.base.wheels[0].bump_stop_stiffness = fx(x),
            1e8,
            1.1e8,
        ),
        (
            "bump stop threshold",
            |c, x| c.base.wheels[0].bump_stop_threshold = fx(x),
            1.0,
            1.1,
        ),
        (
            "damping",
            |c, x| c.base.wheels[0].damping = fx(x),
            1e6,
            1.1e6,
        ),
        (
            "damping",
            |c, x| c.base.wheels[0].bump_damping = fx(x),
            1e6,
            1.1e6,
        ),
        (
            "damping",
            |c, x| c.base.wheels[0].rebound_damping = fx(x),
            1e6,
            -1.0,
        ),
        (
            "steering angle",
            |c, x| c.base.wheels[0].max_steer_angle = fx(x),
            1.5,
            1.6,
        ),
        (
            "steering angle",
            |c, x| c.base.wheels[0].max_steer_angle = fx(x),
            -1.5,
            -1.6,
        ),
        (
            "anti-roll stiffness",
            |c, x| c.base.anti_roll_stiffness = fx(x),
            1e7,
            1.1e7,
        ),
        (
            "wheel inertia",
            |c, x| c.wheel_inertia = fx(x),
            0.0011,
            0.0009,
        ),
        ("wheel inertia", |c, x| c.wheel_inertia = fx(x), 1e6, 0.0),
        (
            "tyre pressure",
            |c, x| c.tyre_pressure_kpa = fx(x),
            1e6,
            -1.0,
        ),
        (
            "brake torque",
            |c, x| c.brakes.max_torque_front = fx(x),
            1e6,
            1.1e6,
        ),
        (
            "brake torque",
            |c, x| c.brakes.max_torque_rear = fx(x),
            1e6,
            1.1e6,
        ),
        (
            "brake torque",
            |c, x| c.brakes.handbrake_torque = fx(x),
            1e6,
            -1.0,
        ),
        (
            "air density",
            |c, x| c.aero.air_density = fx(x),
            1000.0,
            1001.0,
        ),
        ("drag area", |c, x| c.aero.drag_area = fx(x), 1000.0, -1.0),
        (
            "lift area",
            |c, x| c.aero.lift_area = fx(x),
            -1000.0,
            -1001.0,
        ),
        (
            "slip velocity floor",
            |c, x| c.slip_velocity_floor = fx(x),
            0.011,
            0.009,
        ),
        (
            "engine torque",
            |c, x| c.powertrain.curve.points[0].1 = fx(x),
            1e6,
            1.1e6,
        ),
        (
            "torque curve speed",
            |c, x| c.powertrain.curve.points[0].0 = fx(x),
            0.0,
            -1.0,
        ),
        (
            "engine speed limit",
            |c, x| c.powertrain.max_rpm = fx(x),
            20_000.0,
            1.1e6,
        ),
        ("idle speed", |c, x| c.powertrain.idle_rpm = fx(x), 0.0, 1e5),
        (
            "engine braking",
            |c, x| c.powertrain.engine_brake_per_rpm = fx(x),
            10.0,
            10.1,
        ),
        (
            "final drive",
            |c, x| c.powertrain.final_drive = fx(x),
            28.0,
            101.0,
        ),
        (
            "gear ratio",
            |c, x| c.powertrain.gear_ratios[0] = fx(x),
            100.0,
            100.1,
        ),
        (
            "gear ratio",
            |c, x| c.powertrain.final_drive = fx(x),
            -28.0,
            29.0,
        ),
        // 7000 rpm, two driven wheels of 0.3 m on an open differential:
        // 2 · 7000 · 2π / 60 · 0.3 / 10⁴ = 0.04398
        (
            "wheel speed at the engine's limit",
            |c, x| c.powertrain.gear_ratios[4] = fx(x),
            0.0440,
            0.0439,
        ),
        (
            "tyre stiffness",
            |c, x| c.tire = TireModel::Brush(BrushTire::try_new(fx(x), Fix128::ONE).expect("tyre")),
            1e7,
            1.1e7,
        ),
        (
            "tyre stiffness",
            |c, x| c.tire = TireModel::Brush(BrushTire::try_new(Fix128::ONE, fx(x)).expect("tyre")),
            1e7,
            1.1e7,
        ),
        (
            "target slip",
            |c, x| {
                c.brakes.abs = Some(AbsConfig {
                    target_slip: fx(x),
                    min_speed: Fix128::ZERO,
                })
            },
            1.0,
            1.1,
        ),
        (
            "ABS speed",
            |c, x| {
                c.brakes.abs = Some(AbsConfig {
                    target_slip: Fix128::ZERO,
                    min_speed: fx(x),
                })
            },
            1000.0,
            -1.0,
        ),
    ];
    for (name, edit, taken, refused) in rows {
        let make = |x: f64| {
            let mut c = config(1.2, 1.2);
            edit(&mut c, x);
            build(c, flat(), condition()).map(|_| ())
        };
        assert_eq!(make(taken), Ok(()), "{name} = {taken}");
        assert_eq!(
            make(refused),
            Err(VehicleParticipantError::Limit(name)),
            "{name} = {refused}"
        );
    }
}

/// The refusals that are not a number's limit: the count of wheels, the gear, the
/// Magic Formula's factors, the road's condition and the road itself.
#[test]
fn cars_and_roads_without_sense_are_refused() {
    let with = |edit: &dyn Fn(&mut DynamicVehicleConfig)| {
        let mut c = config(1.2, 1.2);
        edit(&mut c);
        build(c, flat(), condition()).map(|_| ())
    };
    use VehicleParticipantError as E;
    assert_eq!(with(&|c| c.base.wheels.clear()), Err(E::WheelCount));
    let many = |n: usize| {
        with(&move |c| {
            let w = c.base.wheels[0];
            c.base.wheels = vec![w; n];
        })
    };
    assert_eq!(many(DYNAMIC_VEHICLE_MAX_WHEELS), Ok(()));
    assert_eq!(many(DYNAMIC_VEHICLE_MAX_WHEELS + 1), Err(E::WheelCount));
    assert_eq!(with(&|c| c.powertrain.current_gear = 4), Ok(()));
    assert_eq!(with(&|c| c.powertrain.current_gear = 5), Err(E::Gear));
    let no_gears = |gear: usize| {
        with(&move |c| {
            c.powertrain.gear_ratios.clear();
            c.powertrain.current_gear = gear;
        })
    };
    assert_eq!(no_gears(0), Ok(()));
    assert_eq!(no_gears(1), Err(E::Gear));
    // C B E of both axes
    let magic = |b: f64, e: f64| {
        with(&move |c| {
            let (b, e, one) = (fx(b), fx(e), Fix128::ONE);
            c.tire = TireModel::MagicFormula(
                MagicFormulaTire::try_new(one, one, one, b, one, e).expect("tyre"),
            );
        })
    };
    assert_eq!(magic(1000.0, -100.0), Ok(()));
    assert_eq!(magic(1001.0, 0.0), Err(E::Limit("tyre factor B")));
    assert_eq!(magic(1.0, -101.0), Err(E::Limit("tyre factor E")));

    let mut turned = DynamicVehicle::new(config(1.2, 1.2));
    turned.input.steering = fx(1.1);
    let own = |v: DynamicVehicle| {
        DynamicVehicleParticipant::try_new(v, 0, flat(), condition()).map(|_| ())
    };
    assert_eq!(own(turned), Err(E::Limit("driver input")));
    let mut spinning = DynamicVehicle::new(config(1.2, 1.2));
    spinning.wheels[2].omega = fx(-4e4);
    assert_eq!(own(spinning), Err(E::Limit("wheel state")));
    let mut missing = DynamicVehicle::new(config(1.2, 1.2));
    missing.wheels.pop();
    assert_eq!(own(missing), Err(E::WheelCount));

    let on = |edit: &dyn Fn(&mut RoadCondition)| {
        let mut c = condition();
        edit(&mut c);
        build(config(1.2, 1.2), flat(), c).map(|_| ())
    };
    let wet = |x: f64| Weather::Wet {
        water_depth_mm: fx(x),
    };
    assert_eq!(on(&|c| c.material.transverse_static = fx(10.0)), Ok(()));
    for edit in [
        (|c| c.material.longitudinal_static = fx(10.1)) as fn(&mut RoadCondition),
        |c| c.material.longitudinal_kinetic = fx(-0.1),
        |c| c.material.transverse_static = fx(10.1),
        |c| c.material.transverse_kinetic = fx(-0.1),
    ] {
        assert_eq!(on(&edit), Err(E::Limit("grip")));
    }
    assert_eq!(
        on(&|c| c.material.slip_threshold_m_s = fx(-0.1)),
        Err(E::Limit("slip threshold"))
    );
    assert_eq!(on(&|c| c.weather = wet(1000.0)), Ok(()));
    assert_eq!(on(&|c| c.weather = wet(-1.0)), Err(E::Limit("water depth")));
    assert_eq!(
        on(&|c| c.rolling_resistance = fx(10.1)),
        Err(E::Limit("rolling resistance"))
    );

    let road = |r: VehicleRoad| build(config(1.2, 1.2), r, condition()).map(|_| ());
    let plane = |x: f64, normal: Vec3Fix| {
        road(VehicleRoad::Incline(InclinedPlane {
            point: v3(x, 0.0, 0.0),
            normal,
        }))
    };
    assert_eq!(plane(1e6, Vec3Fix::UNIT_Y), Ok(()));
    assert_eq!(plane(1.1e6, Vec3Fix::UNIT_Y), Err(E::Limit("road point")));
    for normal in [
        Vec3Fix::ZERO,
        -Vec3Fix::UNIT_Y,
        Vec3Fix::UNIT_X,
        v3(0.6, 0.81, 0.0),
        v3(0.0, 9e18, 0.0),
    ] {
        assert_eq!(plane(0.0, normal), Err(E::RoadNormal), "{normal:?}");
    }
    // a normal that came out of a normalisation is of length 1 to its rounding
    for n in 1..200 {
        let raw = v3(
            f64::from(n % 7) - 3.0,
            0.01 * f64::from(n),
            f64::from(n % 5),
        );
        assert_eq!(plane(0.0, raw.normalize()), Ok(()), "{n}");
    }
    let level = |height: f64| road(VehicleRoad::Flat(FlatGround { height: fx(height) }));
    assert_eq!(level(-1e6), Ok(()));
    assert_eq!(level(1.1e6), Err(E::Limit("road height")));
    assert_eq!(road(hill(|_| ())), Ok(()));
    let bad = Err(E::HeightField);
    assert_eq!(road(hill(|h| h.heights.clear())), bad);
    assert_eq!(road(hill(|h| h.heights.truncate(11))), bad);
    assert_eq!(road(hill(|h| (h.width, h.depth) = (12, 1))), bad);
    assert_eq!(road(hill(|h| (h.width, h.depth) = (0, 0))), bad);
    assert_eq!(road(hill(|h| (h.width, h.depth) = (1 << 31, 1 << 31))), bad);
    assert_eq!(
        road(hill(|h| h.spacing = Fix128::ZERO)),
        Err(E::Limit("road spacing"))
    );
    assert_eq!(
        road(hill(|h| h.origin.x = fx(-1.1e6))),
        Err(E::Limit("road origin"))
    );
    assert_eq!(
        road(hill(|h| h.heights[11] = fx(1.1e6))),
        Err(E::Limit("road height"))
    );
}

/// The step raises `fault`; the car's state is what it was, and the chassis moves as
/// the same body does in a world without the car: the world runs a step with a fault
/// to its end, without the forces of the participant that failed.
fn assert_fault(s: &mut Scene, fault: ParticipantFault, what: &str) {
    let before = s.state();
    let mut alone = empty_world(s.world.config.substeps);
    alone.add_body(*s.body());
    alone.step(dt()).expect("a body on its own");
    assert_eq!(
        s.world.step(dt()),
        Err(StepError::FaultRaised(WorldFault::Participant {
            index: 0,
            kind: DYNAMIC_VEHICLE_PARTICIPANT_KIND,
            fault,
        })),
        "{what}"
    );
    assert_eq!(s.state(), before, "{what}: the car changed");
    let (body, alone) = (s.body(), &alone.bodies[0]);
    assert_eq!(body.velocity, alone.velocity, "{what}: a force was staged");
    assert_eq!(body.angular_velocity, alone.angular_velocity, "{what}");
    assert_eq!(body.position, alone.position, "{what}");
}

/// Inputs outside their ranges, and gears that are not in the table.
#[test]
fn bad_inputs_are_faults_that_change_nothing() {
    let d = Driver::default();
    for (name, bad) in [
        (
            "throttle",
            Driver {
                throttle: 1.01,
                ..d
            },
        ),
        (
            "negative throttle",
            Driver {
                throttle: -0.01,
                ..d
            },
        ),
        ("brake", Driver { brake: 1.01, ..d }),
        (
            "handbrake",
            Driver {
                handbrake: -0.01,
                ..d
            },
        ),
        (
            "steering",
            Driver {
                steering: 1.01,
                ..d
            },
        ),
        (
            "steering left",
            Driver {
                steering: -1.01,
                ..d
            },
        ),
        ("gear past the table", Driver { gear: 5.0, ..d }),
        ("half a gear", Driver { gear: 1.5, ..d }),
        ("negative gear", Driver { gear: -1.0, ..d }),
    ] {
        let mut s = Scene::flat(config(1.2, 1.2), 5.0, true, 8);
        s.frames(2);
        s.drive(bad);
        assert_fault(&mut s, ParticipantFault::OutOfRange, name);
    }

    let mut w = empty_world(8);
    w.declare_field(
        DRIVER,
        FieldLayout::Channels { count: 4 },
        FieldMode::Replace,
    )
    .expect("declare");
    let car = w.add_body(chassis(Vec3Fix::UNIT_Y, QuatFix::IDENTITY, Vec3Fix::ZERO));
    let p = DynamicVehicleParticipant::try_new(
        DynamicVehicle::new(config(1.2, 1.2)),
        id_of(&w, car),
        flat(),
        condition(),
    )
    .expect("car");
    w.add_participant(Box::new(p.clone().with_inputs(DRIVER)))
        .expect("register");
    let missing = {
        let mut w = empty_world(8);
        w.add_participant(Box::new(p)).expect("register");
        w
    };
    for mut w in [w, missing] {
        assert!(matches!(
            w.step(dt()),
            Err(StepError::FaultRaised(WorldFault::Participant {
                fault: ParticipantFault::InvalidState,
                ..
            }))
        ));
    }
}

type EditBody = (&'static str, fn(&mut RigidBody, f64), f64, f64);

/// Chassis outside the range the law's arithmetic is laid out for: at the limit
/// the step runs, beyond it nothing changes. All in the air, so only the limit
/// itself decides.
#[test]
fn a_chassis_outside_the_range_is_a_fault() {
    let rows: [EditBody; 11] = [
        ("place", |b, x| b.position.x = fx(x), 999_000.0, 1_000_001.0),
        ("depth", |b, x| b.position.y = fx(x), 999_000.0, 9e18),
        ("speed", |b, x| b.velocity.x = fx(x), 999.0, 1000.1),
        (
            "speed of a square past the range",
            |b, x| b.velocity.z = fx(x),
            -999.0,
            -4e9,
        ),
        (
            "speed across",
            |b, x| b.velocity = v3(x, 0.0, x),
            707.0,
            708.0,
        ),
        ("spin", |b, x| b.angular_velocity.y = fx(x), 99.0, 101.0),
        (
            "spin across",
            |b, x| b.angular_velocity = v3(x, x, 0.0),
            70.0,
            71.0,
        ),
        ("heavy", |b, x| b.inv_mass = fx(1.0 / x), 0.99e6, 1.01e6),
        ("light", |b, x| b.inv_mass = fx(1.0 / x), 1.0, 0.99),
        ("inertia", |b, x| b.inv_inertia.x = fx(x), 1000.0, 1001.0),
        (
            "negative inertia",
            |b, x| b.inv_inertia.z = fx(x),
            0.0,
            -0.1,
        ),
    ];
    for (name, edit, taken, refused) in rows {
        let make = |x: f64| {
            let mut body = chassis(v3(0.0, 500.0, 0.0), QuatFix::IDENTITY, Vec3Fix::ZERO);
            edit(&mut body, x);
            // one substep: a free body's spin about one axis grows as it tumbles
            Scene::new(config(1.2, 1.2), flat(), body, false, 1)
        };
        make(taken).frames(1);
        assert_fault(&mut make(refused), ParticipantFault::OutOfRange, name);
    }
    // substeps outside 10⁻⁶ to 1 s
    for h in [fx(9e-7), fx(1.01)] {
        let mut s = Scene::flat(config(1.2, 1.2), 0.0, false, 1);
        let before = s.state();
        assert!(s.world.step(h).is_err(), "{} s", f(h));
        assert_eq!(s.state(), before);
    }
}

/// A wheel whose rim would pass 10⁴ m/s, and a car so stiff on such light wheels
/// that its tyre law's products could leave the range, are faults found inside the
/// substep; the car is put back.
#[test]
fn a_wheel_past_the_rim_limit_and_a_law_past_the_range_are_faults() {
    let mut c = config(1.2, 1.2);
    c.wheel_inertia = fx(0.001);
    for p in &mut c.powertrain.curve.points {
        p.1 = fx(100_000.0);
    }
    let air = chassis(v3(0.0, 500.0, 0.0), QuatFix::IDENTITY, Vec3Fix::ZERO);
    let mut s = Scene::new(c, flat(), air, false, 8);
    s.frames(2);
    s.drive(Driver {
        throttle: 1.0,
        gear: 1.0,
        ..Driver::default()
    });
    assert_fault(&mut s, ParticipantFault::OutOfRange, "rim speed");

    let mut c = config(1.2, 1.2);
    c.wheel_inertia = fx(0.001);
    c.slip_velocity_floor = fx(0.011);
    for w in &mut c.base.wheels {
        w.spring_stiffness = fx(1e7);
        w.bump_stop_stiffness = fx(1e8);
        w.damping = fx(1e6);
        w.radius = fx(20.0);
    }
    c.powertrain.max_rpm = fx(1000.0);
    c.powertrain.idle_rpm = Fix128::ZERO;
    let mut s = Scene::new(c, flat(), air, false, 1);
    assert_fault(&mut s, ParticipantFault::OutOfRange, "products of the law");
}

/// A static chassis gets nothing, and the car's state stays as built.
#[test]
fn a_static_chassis_is_left_alone() {
    let mut body = RigidBody::new_static(v3(0.0, 0.7, 0.0));
    body.velocity = Vec3Fix::ZERO;
    let mut s = Scene::new(config(1.2, 1.2), flat(), body, false, 8);
    s.drive(Driver {
        throttle: 1.0,
        ..Driver::default()
    });
    let before = s.state();
    s.frames(5);
    assert_eq!(s.state(), before);
    assert_eq!(s.body().position, body.position);
}

/// Where a height field ends there is no road: the car driving off it falls freely.
#[test]
fn a_car_falls_where_the_field_ends() {
    let field = HeightField::flat(9, 9, Fix128::ONE, v3(-4.0, 0.0, -4.0), Fix128::ZERO);
    let body = chassis(
        v3(0.0, ride_height(gravity()), 0.0),
        QuatFix::IDENTITY,
        v3(0.0, 0.0, 20.0),
    );
    let road = VehicleRoad::HeightField(field);
    let mut s = Scene::new(config(1.2, 1.2), road, body, true, 8);
    s.frames(30);
    assert!(
        f(s.body().position.z) > 5.3,
        "past the edge with every wheel"
    );
    let v = f(s.body().velocity.y);
    s.frames(30);
    let fell = v - f(s.body().velocity.y);
    assert!(
        (fell - gravity() * 0.5).abs() < 1e-9,
        "{fell} m/s in half a second"
    );
}

// ---------------------------------------------------------------------------
// Several cars, and the pinned drive
// ---------------------------------------------------------------------------

/// O9: two cars with a driver each in one world drive as they do alone.
#[test]
fn two_cars_share_a_world_without_sharing_anything() {
    let second = PortId::new(0x4456_0002);
    let drivers = [
        Driver {
            throttle: 0.5,
            steering: 0.2,
            ..Driver::default()
        },
        Driver {
            brake: 0.3,
            steering: -0.1,
            ..Driver::default()
        },
    ];
    let places = [0.0, 50.0];
    let ids = [DRIVER, second];
    let world = |cars: &[usize]| {
        let mut w = empty_world(8);
        for &k in cars {
            add_driver_field(&mut w, ids[k]);
        }
        for &k in cars {
            let body = w.add_body(chassis(
                v3(places[k], ride_height(gravity()), 0.0),
                QuatFix::IDENTITY,
                v3(0.0, 0.0, 10.0),
            ));
            let own = DynamicVehicle::new(config(1.0 + 0.2 * k as f64, 1.2));
            let p = DynamicVehicleParticipant::try_new(own, id_of(&w, body), flat(), condition())
                .expect("car")
                .with_inputs(ids[k]);
            w.add_participant(Box::new(p)).expect("register");
            w.set_field(ids[k], &drivers[k].values()).expect("inputs");
        }
        for _ in 0..120 {
            w.step(dt()).expect("step");
        }
        w
    };
    let both = world(&[0, 1]);
    for k in 0..2 {
        let alone = world(&[k]);
        assert_eq!(both.bodies[k].position, alone.bodies[0].position, "car {k}");
        assert_eq!(both.bodies[k].rotation, alone.bodies[0].rotation, "car {k}");
        // past the digest, which holds the chassis' id
        let (a, b) = (
            both.participant_state(k).expect("state"),
            alone.participant_state(0).expect("state"),
        );
        assert_eq!(a[12..], b[12..], "car {k}");
    }
    assert_ne!(both.bodies[0].rotation, both.bodies[1].rotation);
}

/// Removing a body moves the last one, here the car, into its place: the car keeps
/// driving its own chassis, as in a world where the other body never was. Removing
/// the chassis itself stops the world with a fault.
#[test]
fn the_car_keeps_its_chassis_when_another_body_is_removed() {
    let drive = |with_box: bool| {
        let mut w = empty_world(8);
        add_driver_field(&mut w, DRIVER);
        if with_box {
            let far = v3(500.0, 500.0, 0.0);
            w.add_body(chassis(far, QuatFix::IDENTITY, Vec3Fix::ZERO));
        }
        let car = w.add_body(chassis(
            v3(0.0, ride_height(gravity()), 0.0),
            QuatFix::IDENTITY,
            v3(0.0, 0.0, 10.0),
        ));
        let own = DynamicVehicle::new(config(1.0, 1.4));
        let p = DynamicVehicleParticipant::try_new(own, id_of(&w, car), flat(), condition())
            .expect("car")
            .with_inputs(DRIVER);
        w.add_participant(Box::new(p)).expect("register");
        let d = Driver {
            throttle: 0.5,
            steering: 0.2,
            ..Driver::default()
        };
        w.set_field(DRIVER, &d.values()).expect("inputs");
        for frame in 0..60 {
            if with_box && frame == 20 {
                assert!(w.remove_body(0).is_some());
            }
            w.step(dt()).expect("step");
        }
        w
    };
    let (mut one, alone) = (drive(true), drive(false));
    assert_eq!(one.bodies.len(), 1);
    assert_eq!(one.bodies[0].position, alone.bodies[0].position);
    assert_eq!(one.bodies[0].rotation, alone.bodies[0].rotation);
    assert!(one.remove_body(0).is_some());
    assert!(matches!(
        one.step(dt()),
        Err(StepError::FaultRaised(WorldFault::Participant {
            fault: ParticipantFault::InvalidState,
            ..
        }))
    ));
}

fn drive_digest(backend: SolverBackend) -> String {
    let mut s = Scene::flat(config(1.0, 1.4), 0.0, false, 8);
    s.world.config.solver_backend = backend;
    let d = Driver::default();
    let mut bytes = Vec::new();
    for frame in 0..240 {
        match frame {
            0 => s.drive(Driver { throttle: 0.8, ..d }),
            90 => s.drive(Driver {
                throttle: 0.5,
                steering: 0.3,
                gear: 1.0,
                ..d
            }),
            150 => s.drive(Driver {
                brake: 1.0,
                steering: 0.3,
                gear: 1.0,
                ..d
            }),
            _ => {}
        }
        s.frames(1);
    }
    // the body and the car, not the world's blob: its header moves with the
    // identifiers of the crate
    let b = s.body();
    let q = b.rotation;
    for x in [
        b.position.x,
        b.position.y,
        b.position.z,
        b.velocity.x,
        b.velocity.y,
        b.velocity.z,
        q.x,
        q.y,
        q.z,
        q.w,
    ] {
        bytes.extend(x.hi.to_le_bytes());
        bytes.extend(x.lo.to_le_bytes());
    }
    bytes.extend(s.state());
    Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

const DRIVE: &str = "ae3865d9dd3fbcd703e18b9161518c75bdb63bd9938d50c054fdfca8b72d6dd6";

/// golden (determinism): launch, bend in second gear, braked bend; the chassis and
/// the car's payload after 240 frames, the same with both solvers, because nothing
/// here touches anything (CI runs it on every operating system).
#[test]
fn a_drive_is_pinned() {
    let (xpbd, tgs) = (
        drive_digest(SolverBackend::Xpbd),
        drive_digest(SolverBackend::Tgs),
    );
    println!("drive digest xpbd {xpbd}, tgs {tgs}");
    assert_eq!(xpbd, DRIVE);
    assert_eq!(tgs, DRIVE);
}

/// `step_parallel` drives the same car as `step`, on 1, 2 and 8 threads.
#[cfg(feature = "parallel")]
#[test]
fn the_parallel_step_drives_the_same_car() {
    let run = |threads: Option<usize>| {
        let mut s = Scene::flat(config(1.0, 1.4), 10.0, true, 8);
        s.drive(Driver {
            throttle: 0.5,
            steering: 0.2,
            ..Driver::default()
        });
        for _ in 0..60 {
            match threads {
                None => s.world.step(dt()).expect("step"),
                Some(n) => rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .build()
                    .expect("pool")
                    .install(|| s.world.step_parallel(dt()).expect("step")),
            };
        }
        (s.body().position, s.state())
    };
    let serial = run(None);
    for n in [1, 2, 8] {
        assert_eq!(run(Some(n)), serial, "{n} threads");
    }
}
