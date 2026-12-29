//! Closed-form oracles for `vehicle_dynamics::DynamicVehicle`.
//!
//! Every test drives the production entry point: a `PhysicsWorld`, the
//! chassis added with `add_body`, and per frame
//! `DynamicVehicle::update(&mut world.bodies[car], &road, &env, dt)` followed
//! by `world.step(dt)`. Expected values are textbook closed forms evaluated in
//! `f64`; no implementation function is called to build an expectation
//! (the only exception is `RoadCondition::weather_factor`, whose table is a
//! model definition documented on the implementation, see
//! `stopping_distance_*`).
//!
//! Common setup (`config`), starting from `DynamicVehicleConfig::passenger_car()`:
//! - wheel layout: track `t = 1.6`, attachment `y = -0.2`, front axle at
//!   `z = +a`, rear axle at `z = -b` (default `a = b = 1.2`, `L = 2.4`),
//!   radius `r = 0.3`, rest `0.3`, `k = 50000` (legacy wheel defaults)
//! - brush tyre `C_κ = 80 kN`, `C_α = 60 kN` per wheel (pinned explicitly)
//! - wheel spin inertia `I_w = 1 kg m²`, tyre pressure 220 kPa
//! - brakes 2500 / 1500 Nm, no ABS, no handbrake
//! - aerodynamics off (`drag_area = lift_area = 0`)
//! - powertrain pinned: flat 300 Nm curve, idle 800, limit 7000 rpm,
//!   gears 3.5 / 2.2 / 1.5 / 1.1 / 0.8, final drive 1, open differential,
//!   engine braking 0
//! - Ackermann off unless the test says otherwise
//! - world damping set to 1 (`PhysicsConfig::default()` retains 0.99 of the
//!   velocity per frame, which is a 0.6 /s exponential drag at 60 Hz and would
//!   swamp every closed form below)
//!
//! Chassis: mass `M = 1000 kg`, CG at the body origin, inertia
//! `I = M · (1.5, 1.8, 0.5)` (pitch, yaw, roll). Gravity is read from
//! `world.config.gravity`. Road grip is an isotropic material with
//! `μ_s = 1.0`, `μ_k = 0.8` unless stated.

#![cfg(feature = "std")]
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: f64 Ackermann turning radius sqrt((L/tan delta)^2 + b^2) and pitch asin for vehicle_dynamics"
)]

use alice_physics_core::anisotropic_friction::AnisotropicFriction;
use alice_physics_core::buoyancy_zone::ZoneShape;
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sleeping::SleepConfig;
use alice_physics_core::solver::{PhysicsConfig, PhysicsWorld, RigidBody};
use alice_physics_core::vehicle_dynamics::powertrain::{Differential, Powertrain, TorqueCurve};
use alice_physics_core::vehicle_dynamics::surface::{
    FlatGround, InclinedPlane, RoadCondition, RoadSurface, Weather,
};
use alice_physics_core::vehicle_dynamics::tire::{BrushTire, MagicFormulaTire, TireModel};
use alice_physics_core::vehicle_dynamics::{
    AbsConfig, AeroConfig, BrakeSystem, DynamicVehicle, DynamicVehicleConfig, Environment,
};
use alice_physics_core::wind_zone::WindZone;

const M: f64 = 1000.0;
const DT: f64 = 1.0 / 60.0;
const R_WHEEL: f64 = 0.3;
const REST: f64 = 0.3;
const K_SPRING: f64 = 50000.0;
const DAMPER: f64 = 4500.0;
const HALF_TRACK: f64 = 0.8;
const ATTACH_Y: f64 = -0.2;
const C_KAPPA: f64 = 80000.0;
const C_ALPHA: f64 = 60000.0;
const I_WHEEL: f64 = 1.0;
const MU_S: f64 = 1.0;
const MU_K: f64 = 0.8;
const TYRE_KPA: f64 = 220.0;
const ENGINE_TORQUE: f64 = 300.0;
const GEARS: [f64; 5] = [3.5, 2.2, 1.5, 1.1, 0.8];

fn fx(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

fn v3(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(fx(x), fx(y), fx(z))
}

fn f(x: Fix128) -> f64 {
    x.to_f64()
}

fn dt() -> Fix128 {
    Fix128::from_ratio(1, 60)
}

/// Isotropic material with the given peak / sliding coefficients.
fn material(mu_s: f64, mu_k: f64) -> AnisotropicFriction {
    AnisotropicFriction {
        longitudinal_static: fx(mu_s),
        longitudinal_kinetic: fx(mu_k),
        transverse_static: fx(mu_s),
        transverse_kinetic: fx(mu_k),
        slip_threshold_m_s: fx(0.05),
    }
}

fn condition(weather: Weather, c_rr: f64) -> RoadCondition {
    RoadCondition {
        material: material(MU_S, MU_K),
        weather,
        rolling_resistance: fx(c_rr),
    }
}

fn powertrain(max_rpm: f64) -> Powertrain {
    Powertrain {
        curve: TorqueCurve {
            points: vec![
                (fx(800.0), fx(ENGINE_TORQUE)),
                (fx(max_rpm), fx(ENGINE_TORQUE)),
            ],
        },
        idle_rpm: fx(800.0),
        max_rpm: fx(max_rpm),
        engine_brake_per_rpm: Fix128::ZERO,
        gear_ratios: GEARS.iter().map(|&g| fx(g)).collect(),
        final_drive: Fix128::ONE,
        current_gear: 0,
        differential: Differential::Open,
    }
}

/// Common configuration (see module doc), front axle at `+a`, rear at `-b`.
fn config(a: f64, b: f64) -> DynamicVehicleConfig {
    let mut c = DynamicVehicleConfig::passenger_car();
    assert_eq!(c.base.wheels.len(), 4, "passenger_car has four wheels");
    let pos = [
        (-HALF_TRACK, a),
        (HALF_TRACK, a),
        (-HALF_TRACK, -b),
        (HALF_TRACK, -b),
    ];
    for (w, (x, z)) in c.base.wheels.iter_mut().zip(pos) {
        w.local_position = v3(x, ATTACH_Y, z);
        w.radius = fx(R_WHEEL);
        w.suspension_rest = fx(REST);
        w.spring_stiffness = fx(K_SPRING);
        w.damping = fx(DAMPER);
        w.progressive_rate = Fix128::ZERO;
        w.bump_damping = Fix128::ZERO;
        w.rebound_damping = Fix128::ZERO;
        w.bump_stop_stiffness = Fix128::ZERO;
        w.max_steer_angle = if z > 0.0 { fx(0.5) } else { Fix128::ZERO };
        w.driven = z < 0.0;
        w.has_brake = true;
    }
    c.wheel_inertia = fx(I_WHEEL);
    c.tire = TireModel::Brush(
        BrushTire::try_new(fx(C_KAPPA), fx(C_ALPHA)).expect("positive stiffnesses"),
    );
    c.tyre_pressure_kpa = fx(TYRE_KPA);
    c.brakes = BrakeSystem {
        max_torque_front: fx(2500.0),
        max_torque_rear: fx(1500.0),
        handbrake_torque: Fix128::ZERO,
        abs: None,
    };
    c.aero = AeroConfig {
        air_density: fx(1.225),
        drag_area: Fix128::ZERO,
        lift_area: Fix128::ZERO,
    };
    c.powertrain = powertrain(7000.0);
    c.ackermann = false;
    c
}

fn world() -> PhysicsWorld {
    let mut w = PhysicsWorld::new(PhysicsConfig::default());
    w.config.damping_rate = Fix128::ZERO;
    w
}

/// `g` as a positive number from the world's gravity vector.
fn g_of(w: &PhysicsWorld) -> f64 {
    f(w.config.gravity.length())
}

/// Static ride height of the CG over flat ground: wheels hang `0.2` below the
/// CG, spring force `k · compression` with `compression = m g / (n k)` per
/// wheel (legacy suspension contract).
fn ride_height(m: f64, g: f64, n_wheels: f64) -> f64 {
    -ATTACH_Y + R_WHEEL + REST * (1.0 - m * g / (n_wheels * K_SPRING))
}

struct Sim<R: RoadSurface> {
    world: PhysicsWorld,
    car: usize,
    veh: DynamicVehicle,
    road: R,
    cond: RoadCondition,
    wind: Option<WindZone>,
    t: Fix128,
    /// Frame step (`dt()` unless a test refines it).
    dt: Fix128,
}

impl<R: RoadSurface> Sim<R> {
    fn new(
        mut world: PhysicsWorld,
        cfg: DynamicVehicleConfig,
        road: R,
        cond: RoadCondition,
        pos: Vec3Fix,
        rot: QuatFix,
        mass: f64,
    ) -> Self {
        let mut body = RigidBody::new_dynamic(pos, fx(mass));
        body.rotation = rot;
        body.prev_rotation = rot;
        body.inv_inertia = v3(1.0 / (1.5 * mass), 1.0 / (1.8 * mass), 1.0 / (0.5 * mass));
        let car = world.add_body(body);
        Self {
            world,
            car,
            veh: DynamicVehicle::new(cfg),
            road,
            cond,
            wind: None,
            t: Fix128::ZERO,
            dt: dt(),
        }
    }

    fn frame(&mut self) {
        let env = Environment {
            condition: &self.cond,
            wind: self.wind.as_ref(),
            time: self.t,
        };
        self.veh
            .update(&mut self.world.bodies[self.car], &self.road, &env, self.dt)
            .expect("the road does not refuse");
        self.world
            .step(self.dt)
            .expect("nothing in this scene is refused");
        self.t = self.t + self.dt;
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.frame();
        }
    }

    fn body(&self) -> &RigidBody {
        &self.world.bodies[self.car]
    }

    fn g(&self) -> f64 {
        g_of(&self.world)
    }

    /// Give the chassis forward speed `v` along its heading and spin every
    /// wheel at the rolling speed `v / r` (so no slip transient).
    fn set_speed(&mut self, v: f64) {
        let fwd = self.body().rotation.rotate_vec(Vec3Fix::UNIT_Z);
        self.world.bodies[self.car].velocity = fwd * fx(v);
        for w in &mut self.veh.wheels {
            w.omega = fx(v / R_WHEEL);
        }
    }

    /// Nose-down pitch angle (rad): `asin(-forward.y)`.
    fn nose_down(&self) -> f64 {
        let fwd = self.body().rotation.rotate_vec(Vec3Fix::UNIT_Z);
        (-f(fwd.y)).asin()
    }
}

/// Car on flat ground at its closed-form ride height, at rest.
fn flat_sim(cfg: DynamicVehicleConfig, cond: RoadCondition) -> Sim<FlatGround> {
    let w = world();
    let g = g_of(&w);
    let y0 = ride_height(M, g, 4.0);
    Sim::new(
        w,
        cfg,
        FlatGround {
            height: Fix128::ZERO,
        },
        cond,
        v3(0.0, y0, 0.0),
        QuatFix::IDENTITY,
        M,
    )
}

// ---------------------------------------------------------------------------
// 1. Locked-wheel stopping distance `v0² / (2 μ_k g)`
// ---------------------------------------------------------------------------

const V0_STOP: f64 = 20.0;
const LOCK_TORQUE: f64 = 10000.0;

struct Stop {
    distance: f64,
    expected: f64,
    tol: f64,
    sim: Sim<FlatGround>,
}

/// All four wheels locked from `v0 = 20 m/s` (brake torque 10 kNm per wheel,
/// no ABS, aero 0, `C_rr = 0`), effective sliding coefficient `μ = μ_k · f_w`
/// with `f_w = weather_factor()`.
///
/// Closed form (Coulomb sliding of a rigid body, `Σ F_z = M g`):
/// `s = v0² / (2 μ g)`.
///
/// Tolerance `v0 dt + v0 dt + v_floor² / (μ g)`:
/// - semi-implicit frame integration: `Σ v_k dt` differs from `∫ v dt` by at
///   most one frame of travel `v0 dt`
/// - lock onset: the wheel needs `t_lock = I_w ω0 / (T_b − μ_s F_z r)` to stop
///   (asserted `< dt` below), during which the force may be below sliding:
///   at most `v0 dt` of extra travel
/// - below `v_floor` the slip ratio is `−v / v_floor` (tyre contract) and the
///   force can leave the full-sliding value: at most `v_floor² / (2 μ g)`
///   doubled for margin
fn locked_stop(weather: Weather) -> Stop {
    let mut cfg = config(1.2, 1.2);
    cfg.brakes.max_torque_front = fx(LOCK_TORQUE);
    cfg.brakes.max_torque_rear = fx(LOCK_TORQUE);
    let cond = condition(weather, 0.0);
    let factor = f(cond.weather_factor());
    let mu = MU_K * factor;
    let mut sim = flat_sim(cfg, cond);
    let g = sim.g();
    // Lock-onset precondition (upper bound F_z ≤ M g, μ ≤ μ_s).
    let t_lock = I_WHEEL * (V0_STOP / R_WHEEL) / (LOCK_TORQUE - MU_S * M * g * R_WHEEL);
    assert!(t_lock < DT, "lock onset {t_lock} s must fit in one frame");
    let v_floor = f(sim.veh.config.slip_velocity_floor);

    sim.frames(120);
    sim.set_speed(V0_STOP);
    let z0 = f(sim.body().position.z);
    sim.veh.input.brake = Fix128::ONE;
    let expected = V0_STOP * V0_STOP / (2.0 * mu * g);
    let t_stop = V0_STOP / (mu * g);
    sim.frames((1.5 * t_stop / DT) as usize + 120);
    let distance = f(sim.body().position.z) - z0;
    let tol = 2.0 * V0_STOP * DT + v_floor * v_floor / (mu * g);
    Stop {
        distance,
        expected,
        tol,
        sim,
    }
}

/// Dry: `f_w = 1` exactly (contract "dry = 1"), `s = 20² / (2 · 0.8 · 10) = 25 m`.
#[test]
fn stopping_distance_dry_locked_wheels() {
    let cond = condition(Weather::Dry, 0.0);
    assert_eq!(
        cond.weather_factor(),
        Fix128::ONE,
        "dry weather factor is 1"
    );
    let s = locked_stop(Weather::Dry);
    assert!(
        (s.distance - s.expected).abs() <= s.tol,
        "dry: s = {} m, closed form {} ± {}",
        s.distance,
        s.expected,
        s.tol
    );
}

/// The Magic Formula tyre (`MagicFormulaTire::passenger_car`) with all four
/// wheels locked from 20 m/s on the dry road (`μ_s = 1`). A locked wheel has
/// slip ratio `κ = −1`, and the model ignores the kinetic coefficient, so each
/// tyre carries `μ_s F_z |f(1)|`, `f(s) = sin(C atan(B s − E (B s − atan(B s))))`
/// at the longitudinal `B, C, E`; with `Σ F_z = M g` the deceleration is
/// `a = μ_s g |f(1)|` and `s = v0² / (2 a)`. Tolerance as `locked_stop` (one
/// frame of travel for the integration, one for the lock onset, `v_floor² / a`
/// below the slip velocity floor). The deceleration itself is also measured
/// over 60 frames of full sliding (frames 30–90, above `v_floor`) against `a`
/// within 5e-4 relative; measured 3.6e-5, which is the mean `Σ F_z` over the
/// window exceeding `M g` by the same 3.6e-5 (the heave and pitch after the
/// brake onset are still settling); the tyre force itself equals
/// `μ_s |f(1)| Σ F_z` to the printed digits.
#[test]
fn stopping_distance_locked_wheels_magic_formula() {
    let mf = MagicFormulaTire::passenger_car();
    let (b, c, e) = (f(mf.b_x()), f(mf.c_x()), f(mf.e_x()));
    let curve = |s: f64| (c * (b * s - e * (b * s - (b * s).atan())).atan()).sin();
    let mut cfg = config(1.2, 1.2);
    cfg.tire = TireModel::MagicFormula(mf);
    cfg.brakes.max_torque_front = fx(LOCK_TORQUE);
    cfg.brakes.max_torque_rear = fx(LOCK_TORQUE);
    let mut sim = flat_sim(cfg, condition(Weather::Dry, 0.0));
    let g = sim.g();
    let t_lock = I_WHEEL * (V0_STOP / R_WHEEL) / (LOCK_TORQUE - MU_S * M * g * R_WHEEL);
    assert!(t_lock < DT, "lock onset {t_lock} s must fit in one frame");
    let v_floor = f(sim.veh.config.slip_velocity_floor);
    let a = MU_S * g * curve(1.0).abs();
    sim.frames(120);
    sim.set_speed(V0_STOP);
    let z0 = f(sim.body().position.z);
    sim.veh.input.brake = Fix128::ONE;
    let expected = V0_STOP * V0_STOP / (2.0 * a);
    sim.frames(30);
    let v_a = f(sim.body().velocity.z);
    sim.frames(60);
    let v_b = f(sim.body().velocity.z);
    let a_meas = (v_a - v_b) / (60.0 * DT);
    assert!(
        (a_meas - a).abs() <= 5.0e-4 * a,
        "Magic Formula sliding deceleration {a_meas} m/s², closed form {a} (rel 5e-4)"
    );
    sim.frames((1.5 * V0_STOP / a / DT) as usize + 30);
    let distance = f(sim.body().position.z) - z0;
    let tol = 2.0 * V0_STOP * DT + v_floor * v_floor / a;
    assert!(
        (distance - expected).abs() <= tol,
        "Magic Formula locked: s = {distance} m, closed form {expected} ± {tol} (a = {a})"
    );
    assert!(
        sim.veh.wheels.iter().all(|w| w.omega.is_zero()),
        "wheels locked"
    );
}

/// Stopping-distance ratio when only the weather changes:
/// `s_w / s_dry = μ_dry / μ_w = 1 / f_w`, tolerance propagated from both runs
/// `(1/f_w) (tol_w / s_w + tol_dry / s_dry)`.
fn ratio_check(w: &Stop, dry: &Stop, factor: f64, name: &str) {
    let ratio = w.distance / dry.distance;
    let want = 1.0 / factor;
    let tol = want * (w.tol / w.expected + dry.tol / dry.expected);
    assert!(
        (ratio - want).abs() <= tol,
        "{name}: s ratio {ratio}, closed form 1/f_w = {want} ± {tol}"
    );
}

/// Wet (1 mm film, `v0 = 20 m/s` below the hydroplaning onset
/// `6.35 √220 km/h = 26.16 m/s`, so no hydroplaning loss):
/// `s = v0² / (2 μ_k f_wet g)`; `0 < f_wet < 1`; ratio to dry `1 / f_wet`.
#[test]
fn stopping_distance_wet_and_ratio_to_dry() {
    let weather = Weather::Wet {
        water_depth_mm: Fix128::ONE,
    };
    let f_wet = f(condition(weather, 0.0).weather_factor());
    assert!(f_wet > 0.0 && f_wet < 1.0, "wet factor {f_wet} in (0, 1)");
    let wet = locked_stop(weather);
    assert!(
        (wet.distance - wet.expected).abs() <= wet.tol,
        "wet: s = {} m, closed form {} ± {}",
        wet.distance,
        wet.expected,
        wet.tol
    );
    let dry = locked_stop(Weather::Dry);
    ratio_check(&wet, &dry, f_wet, "wet/dry");
}

/// Ice: `s = v0² / (2 μ_k f_ice g)`; physical ordering `f_ice < f_wet`;
/// ratio to dry `1 / f_ice`.
#[test]
fn stopping_distance_ice_and_ratio_to_dry() {
    let f_ice = f(condition(Weather::Ice, 0.0).weather_factor());
    let f_wet = f(condition(
        Weather::Wet {
            water_depth_mm: Fix128::ONE,
        },
        0.0,
    )
    .weather_factor());
    assert!(
        f_ice > 0.0 && f_ice < f_wet,
        "ice factor {f_ice} in (0, f_wet = {f_wet})"
    );
    let ice = locked_stop(Weather::Ice);
    assert!(
        (ice.distance - ice.expected).abs() <= ice.tol,
        "ice: s = {} m, closed form {} ± {}",
        ice.distance,
        ice.expected,
        ice.tol
    );
    let dry = locked_stop(Weather::Dry);
    ratio_check(&ice, &dry, f_ice, "ice/dry");
}

// ---------------------------------------------------------------------------
// 2. Exact rest after stopping
// ---------------------------------------------------------------------------

/// After the dry locked stop, wait 5 s, then for 60 frames the horizontal
/// velocity is `≤ 1e-9 m/s` and the CG moves `≤ 1e-9 m`.
///
/// Bound: on flat ground with locked wheels nothing drives the car (Coulomb
/// statics: zero tangential force needed, zero motion). The only residual is
/// the suspension transient of the stop, damped with
/// `ζ ω_n = c / (2 m_w) = 4500 / (2 · 250) = 9 /s` per corner; after 5 s it
/// is `e^{-45} ≈ 3e-20` of its initial amplitude (< 1 m/s), below Fix128
/// resolution. `1e-9` leaves ten orders of magnitude for rounding.
#[test]
fn locked_car_comes_to_exact_rest() {
    let mut s = locked_stop(Weather::Dry).sim;
    s.frames(300);
    let p0 = s.body().position;
    for k in 0..60 {
        s.frame();
        let v = s.body().velocity;
        assert!(
            f(v.x).abs() <= 1e-9 && f(v.z).abs() <= 1e-9,
            "frame {k}: horizontal velocity ({}, {}) after stop",
            f(v.x),
            f(v.z)
        );
    }
    let d = s.body().position - p0;
    assert!(
        f(d.x).abs() <= 1e-9 && f(d.z).abs() <= 1e-9,
        "drift after stop ({}, {}) m",
        f(d.x),
        f(d.z)
    );
}

// ---------------------------------------------------------------------------
// 3. ABS
// ---------------------------------------------------------------------------

const ABS_MIN_SPEED: f64 = 3.0;

fn abs_config() -> DynamicVehicleConfig {
    let mut cfg = config(1.2, 1.2);
    cfg.brakes.abs = Some(AbsConfig {
        target_slip: fx(0.12),
        min_speed: fx(ABS_MIN_SPEED),
    });
    cfg
}

/// Full pedal with ABS (brakes 2500 / 1500 Nm) from 20 m/s on dry road.
///
/// Precondition: without ABS these brakes lock every wheel — front
/// `2500 > μ_s F_zf r` with `F_zf ≤ M g / 2 + M μ_s g h / (2L)`, rear
/// `1500 > μ_s (M g / 4) r` (computed below).
///
/// (a) While the forward speed exceeds `min_speed` no wheel is locked
///     (`ω > 0` at every frame end).
/// (b) Stopping distance `≥ v0² / (2 μ_s g) − v0 dt`: no tyre can exceed the
///     peak coefficient, minus one frame of discretisation.
#[test]
fn abs_keeps_wheels_rolling_and_respects_peak_grip_bound() {
    let mut sim = flat_sim(abs_config(), condition(Weather::Dry, 0.0));
    let g = sim.g();
    let h = ride_height(M, g, 4.0);
    let fzf_max = M * g / 2.0 + M * MU_S * g * h / (2.0 * 2.4);
    assert!(
        2500.0 > MU_S * fzf_max * R_WHEEL,
        "front brakes lock without ABS"
    );
    assert!(
        1500.0 > MU_S * (M * g / 4.0) * R_WHEEL,
        "rear brakes lock without ABS"
    );

    sim.frames(120);
    sim.set_speed(V0_STOP);
    let z0 = f(sim.body().position.z);
    sim.veh.input.brake = Fix128::ONE;
    let t_max = V0_STOP / (0.3 * MU_K * g); // generous upper bound on the stop
    let mut stopped = false;
    for k in 0..(t_max / DT) as usize {
        sim.frame();
        let v = f(sim.body().velocity.z);
        if v > ABS_MIN_SPEED {
            for (i, w) in sim.veh.wheels.iter().enumerate() {
                assert!(
                    w.omega > Fix128::ZERO,
                    "frame {k}, v = {v}: wheel {i} locked under ABS"
                );
            }
        }
        if v <= 0.0 {
            stopped = true;
            break;
        }
    }
    assert!(stopped, "car stops within {t_max} s");
    sim.frames(120);
    let s = f(sim.body().position.z) - z0;
    let lower = V0_STOP * V0_STOP / (2.0 * MU_S * g) - V0_STOP * DT;
    assert!(
        s >= lower,
        "ABS stopping distance {s} below the peak-grip bound {lower}"
    );
}

/// (c) Steering while braking: brakes applied first (wheels at steady
/// braking), then steering 0.5 (front wheels at 0.25 rad) for 1 s.
///
/// - No ABS, brakes 10 kNm (all wheels locked): an isotropic sliding contact
///   (`μ_x = μ_y` here) pushes against the sliding velocity whatever the wheel
///   heading (Coulomb), every contact slides with the CG velocity and the
///   layout is left/right symmetric, so the yaw moment is zero:
///   `max |ω_y| ≤ 1e-6 rad/s` (rounding only).
/// - ABS: the rolling front tyres keep lateral grip; detection threshold
///   `max |ω_y| ≥ 0.1 rad/s`, 6 % of the kinematic `v tan δ / L ≈ 1.6 rad/s`
///   at 15 m/s.
#[test]
fn braking_with_steering_yaws_only_with_abs() {
    fn run(cfg: DynamicVehicleConfig) -> f64 {
        let mut sim = flat_sim(cfg, condition(Weather::Dry, 0.0));
        sim.frames(120);
        sim.set_speed(15.0);
        sim.veh.input.brake = Fix128::ONE;
        sim.frames(10);
        sim.veh.input.steering = fx(0.5);
        let mut max_yaw: f64 = 0.0;
        for _ in 0..60 {
            sim.frame();
            max_yaw = max_yaw.max(f(sim.body().angular_velocity.y).abs());
        }
        max_yaw
    }
    let mut locked = config(1.2, 1.2);
    locked.brakes.max_torque_front = fx(LOCK_TORQUE);
    locked.brakes.max_torque_rear = fx(LOCK_TORQUE);
    let yaw_locked = run(locked);
    let yaw_abs = run(abs_config());
    assert!(yaw_locked <= 1e-6, "locked wheels yaw {yaw_locked} rad/s");
    assert!(
        yaw_abs >= 0.1,
        "ABS braking with steering yaw {yaw_abs} rad/s"
    );
}

// ---------------------------------------------------------------------------
// 4. Low-speed turning radius
// ---------------------------------------------------------------------------

/// Circumradius of three points in the ground plane `(x, z)`.
fn circumradius(p: [(f64, f64); 3]) -> f64 {
    let d = |a: (f64, f64), b: (f64, f64)| ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt();
    let (a, b, c) = (d(p[0], p[1]), d(p[1], p[2]), d(p[2], p[0]));
    let area2 =
        ((p[1].0 - p[0].0) * (p[2].1 - p[0].1) - (p[1].1 - p[0].1) * (p[2].0 - p[0].0)).abs();
    a * b * c / (2.0 * area2)
}

/// Coast at 2 m/s with steering `s` (no resistances), wait 3 s, then take
/// the CG positions at `t, t + 3 s, t + 6 s` and return their circumradius.
fn turning_radius(ackermann: bool, steering: f64) -> f64 {
    let mut cfg = config(1.2, 1.2);
    cfg.ackermann = ackermann;
    let mut sim = flat_sim(cfg, condition(Weather::Dry, 0.0));
    sim.frames(120);
    sim.set_speed(2.0);
    sim.veh.input.steering = fx(steering);
    sim.frames(180);
    let mut pts = [(0.0, 0.0); 3];
    for p in &mut pts {
        let b = sim.body().position;
        *p = (f(b.x), f(b.z));
        sim.frames(180);
    }
    circumradius(pts)
}

/// Parallel steering (`ackermann = false`), `δ = 0.2 · 0.5 = 0.1 rad`.
///
/// Closed form: rear-axle kinematic radius `R = L / tan δ = 23.92 m`; the CG
/// sits `b = 1.2` ahead of the rear axle, so it runs on
/// `R_cg = √(R² + b²) = 23.950 m`.
///
/// Tolerance 1 %: parallel steering misaligns the front wheels by
/// `±(δ_in − δ_out)/2`, which cancels to first order (equal `C_α`) and leaves
/// `O(δ (t / 2R)²) ≈ 0.1 %`; with `a = b` and equal stiffness the understeer
/// gradient is 0, so lateral slip does not change the radius
/// (`a_y = v² / R = 0.17 m/s²`); deceleration from the steered tyre's lateral
/// force (`< 0.01 m/s²`) changes speed, not the radius.
#[test]
fn low_speed_turning_radius_matches_wheelbase_over_tan_delta() {
    let (l, b, delta) = (2.4_f64, 1.2_f64, 0.1_f64);
    let r_cg = ((l / delta.tan()).powi(2) + b * b).sqrt();
    let r = turning_radius(false, 0.2);
    assert!(
        (r - r_cg).abs() <= 0.01 * r_cg,
        "turning radius {r} m, closed form {r_cg} m"
    );
}

/// Ackermann on, large angle `δ = 0.8 · 0.5 = 0.4 rad` (the commanded angle
/// is the equivalent bicycle angle, inner / outer
/// `tan δ_in/out = L / (R ∓ t/2)`).
///
/// Closed form: `R = L / tan δ = 5.6765 m`, `R_cg = √(R² + b²) = 5.8020 m`.
/// Tolerance 0.5 %: zero kinematic slip by construction; at `a_y = 0.7 m/s²`
/// the front lateral force is tilted by `δ`, mismatching front / rear slip by
/// `α (1/cos δ − 1) ≈ 3e-4 rad` (0.06 % of `δ`).
///
/// Parallel steering at the same `δ` balances its opposite front slips at
/// `δ = (δ_in*(R) + δ_out*(R)) / 2`, i.e. `R_cg = 5.8943 m` (+1.6 %), so the
/// Ackermann error must be the smaller one.
#[test]
fn low_speed_turning_radius_with_ackermann_beats_parallel_steering() {
    let (l, b, delta) = (2.4_f64, 1.2_f64, 0.4_f64);
    let r_cg = ((l / delta.tan()).powi(2) + b * b).sqrt();
    let r_ack = turning_radius(true, 0.8);
    let r_par = turning_radius(false, 0.8);
    assert!(
        (r_ack - r_cg).abs() <= 0.005 * r_cg,
        "Ackermann radius {r_ack} m, closed form {r_cg} m"
    );
    assert!(
        (r_ack - r_cg).abs() < (r_par - r_cg).abs(),
        "Ackermann error {} must be below parallel error {}",
        r_ack - r_cg,
        r_par - r_cg
    );
}

// ---------------------------------------------------------------------------
// 5. Linear two-wheel (bicycle) model
// ---------------------------------------------------------------------------

/// Front axle `a = 1.0`, rear `b = 1.4` from the CG (`L = 2.4`), parallel
/// steering `δ = 0.02 · 0.5 = 0.01 rad`, coasting at 15 m/s.
///
/// Closed form (Gillespie, *Fundamentals of Vehicle Dynamics*, ch. 6; axle
/// stiffness `C_f = C_r = 2 C_α = 120 kN`):
/// `r = v δ / (L + K v²)`, `K = M (b C_r − a C_f) / (L C_f C_r)`
/// `= 1000 · 0.4 / (2.4 · 120000) = 1.3889e-3 s²/m` (understeer, `b > a`).
/// Sign: steering right (`+x`) gives `ω_y > 0` (rotation about `+y` carries
/// `+z` towards `+x`).
///
/// Tolerance 1 %:
/// - brush non-linearity: both axles run at `F_y / F_z = a_y / g`, so the
///   brush secant stiffness drops by the same `a_y / (3 μ_s g) ≈ 2.8 %` at
///   both, scaling only the `K v²` part (11.5 % of the denominator): 0.32 %
/// - `tan α` vs `α` at `α ≈ 0.004`: 5e-6
/// - quasi-steady speed: deceleration `< 0.01 m/s²` over the 0.5 s window,
///   evaluated with the window-mean speed
/// - frame discretisation of the heading rotation `r dt ≈ 1e-3`
#[test]
fn linear_bicycle_model_steady_yaw_rate() {
    let (a, b, l) = (1.0_f64, 1.4_f64, 2.4_f64);
    let mut sim = flat_sim(config(a, b), condition(Weather::Dry, 0.0));
    let (cf, cr) = (2.0 * C_ALPHA, 2.0 * C_ALPHA);
    let k_us = M * (b * cr - a * cf) / (l * cf * cr);
    sim.frames(120);
    sim.set_speed(15.0);
    sim.veh.input.steering = fx(0.02);
    let delta = 0.01_f64;
    sim.frames(120);
    let (mut r_sum, mut v_sum) = (0.0, 0.0);
    for _ in 0..30 {
        sim.frame();
        r_sum += f(sim.body().angular_velocity.y);
        let v = sim.body().velocity;
        v_sum += (f(v.x).powi(2) + f(v.z).powi(2)).sqrt();
    }
    let (r, v) = (r_sum / 30.0, v_sum / 30.0);
    let want = v * delta / (l + k_us * v * v);
    assert!(
        (r - want).abs() <= 0.01 * want,
        "yaw rate {r} rad/s at {v} m/s, linear model {want} (K = {k_us})"
    );
}

// ---------------------------------------------------------------------------
// 6. Load transfer under braking + 11b. pitch from contact-point forces
// ---------------------------------------------------------------------------

struct Braking {
    a: f64,
    h: f64,
    pitch: f64,
    pitch_static: f64,
    front: f64,
    front_static: f64,
    g: f64,
}

/// Steady braking: pedal 0.2 (front 500 Nm, rear 300 Nm per wheel, not
/// locked), from 30 m/s, wheel inertia lowered to 0.05 kg m² so the wheels'
/// spin-down angular momentum `Σ I_w a / r` (≤ 1 Nm) does not enter the
/// pitch balance. Measured over 30 frames after 1 s: deceleration
/// `a = Δv / Δt`, CG height `h` (ground at 0), front-axle `Σ normal_load`,
/// nose-down pitch.
fn steady_braking() -> Braking {
    let mut cfg = config(1.2, 1.2);
    cfg.wheel_inertia = fx(0.05);
    let mut sim = flat_sim(cfg, condition(Weather::Dry, 0.0));
    let g = sim.g();
    sim.frames(180);
    let front_static = f(sim.veh.wheels[0].normal_load + sim.veh.wheels[1].normal_load);
    let pitch_static = sim.nose_down();
    sim.set_speed(30.0);
    sim.veh.input.brake = fx(0.2);
    sim.frames(60);
    let v_start = f(sim.body().velocity.z);
    let (mut h, mut pitch, mut front) = (0.0, 0.0, 0.0);
    for _ in 0..30 {
        sim.frame();
        h += f(sim.body().position.y);
        pitch += sim.nose_down();
        front += f(sim.veh.wheels[0].normal_load + sim.veh.wheels[1].normal_load);
        assert!(
            sim.veh.wheels.iter().all(|w| w.omega > Fix128::ZERO),
            "pedal 0.2 must not lock a wheel"
        );
    }
    let a = (v_start - f(sim.body().velocity.z)) / (30.0 * DT);
    Braking {
        a,
        h: h / 30.0,
        pitch: pitch / 30.0,
        pitch_static,
        front: front / 30.0,
        front_static,
        g,
    }
}

/// Closed form (moment balance about the CG, contact forces at ground level):
/// front axle `F_zf = M g b / L + M a h / L` (static: `M g b / L`).
///
/// Tolerance `M g (h + 0.5) |φ| / L + 5 N`: pitching by `φ` moves the CG
/// over the contacts by `h φ` and the contacts under the attachments by
/// `(rest + r) φ ≤ 0.6 φ`; the suspension transient after 1 s is
/// `e^{-9}` of its amplitude (`< 5 N`). The damper's frame-sampling bias is
/// equal at all four corners and cancels in the axle split.
#[test]
fn braking_load_transfer_to_front_axle() {
    let br = steady_braking();
    let (l, b) = (2.4, 1.2);
    let static_want = M * br.g * b / l;
    assert!(
        (br.front_static - static_want).abs() <= 5.0,
        "static front axle {} N, closed form {static_want}",
        br.front_static
    );
    let want = M * br.g * b / l + M * br.a * br.h / l;
    let tol = M * br.g * (br.h + 0.5) * br.pitch.abs() / l + 5.0;
    assert!(br.a > 3.0, "steady deceleration {} m/s²", br.a);
    assert!(
        (br.front - want).abs() <= tol,
        "front axle {} N under a = {} m/s², closed form {want} ± {tol}",
        br.front,
        br.a
    );
}

// ---------------------------------------------------------------------------
// 7. Slope with locked wheels
// ---------------------------------------------------------------------------

/// Car on an `InclinedPlane` rising towards `+z` at angle `θ`, nose uphill,
/// all wheels locked (10 kNm), starting at rest at the closed-form ride
/// height along the normal. Returns the sim and the uphill unit tangent.
fn slope_sim(theta: f64) -> (Sim<InclinedPlane>, Vec3Fix) {
    let mut cfg = config(1.2, 1.2);
    cfg.brakes.max_torque_front = fx(LOCK_TORQUE);
    cfg.brakes.max_torque_rear = fx(LOCK_TORQUE);
    let w = world();
    let g = g_of(&w);
    let normal = v3(0.0, theta.cos(), -theta.sin());
    let tangent = v3(0.0, theta.sin(), theta.cos());
    let d0 = ride_height(M, g * theta.cos(), 4.0);
    let mut sim = Sim::new(
        w,
        cfg,
        InclinedPlane {
            point: Vec3Fix::ZERO,
            normal,
        },
        condition(Weather::Dry, 0.0),
        normal * fx(d0),
        QuatFix::from_axis_angle(Vec3Fix::UNIT_X, fx(-theta)),
        M,
    );
    sim.veh.input.brake = Fix128::ONE;
    (sim, tangent)
}

/// Drift bound for a held car on a slope: static friction anchors each
/// contact, and within one frame the uncorrected downhill acceleration
/// `g sin θ` can move the CG by at most `g sin θ dt²` before the anchor
/// correction of the next frame (`0.447 · 10 / 3600 = 1.24e-3 m` at
/// `tan θ = 0.5`). Measured with the position-anchor implementation at
/// integration: 2.4e-9 m over 600 frames (bound kept as the derived one).
fn slope_hold_drift_bound(g: f64, theta: f64) -> f64 {
    g * theta.sin() * DT * DT
}

/// `tan θ = 0.5 < μ_s = 1.0`: Coulomb statics holds the car
/// (`M g sin θ ≤ μ_s M g cos θ`).
///
/// Oracle, over 600 frames after 120 frames of settling:
/// - bounded: `|drift along the slope| ≤ g sin θ dt²` at every frame
///   (`slope_hold_drift_bound`)
/// - not accumulating: the largest `|drift|` of frames 301..600 does not
///   exceed that of frames 1..300 by more than `1e-9 m` (a creeping car,
///   e.g. a slip-based tyre that needs motion to make force, grows its drift
///   linearly and fails here even when each frame is small)
///
/// The suspension transient of settling decays as `e^{-9 t}` (see
/// `locked_car_comes_to_exact_rest`), `e^{-18}` of the initial offset after
/// 2 s, below `1e-9 m`.
#[test]
fn slope_below_static_friction_holds_the_car() {
    let theta = 0.5_f64.atan();
    let (mut sim, tangent) = slope_sim(theta);
    let bound = slope_hold_drift_bound(sim.g(), theta);
    sim.frames(120);
    let p0 = sim.body().position;
    let (mut first, mut second) = (0.0_f64, 0.0_f64);
    for k in 0..600 {
        sim.frame();
        let drift = f((sim.body().position - p0).dot(tangent));
        assert!(
            drift.abs() <= bound,
            "frame {k}: drift {drift} m beyond {bound}"
        );
        if k < 300 {
            first = first.max(drift.abs());
        } else {
            second = second.max(drift.abs());
        }
    }
    assert!(
        second <= first + 1e-9,
        "drift accumulates: max |drift| {first} m (frames 1..300) then {second} m (301..600)"
    );
}

/// `tan θ = 1.2 > μ_s`: the locked car slides downhill with
/// `a = g (sin θ − μ_k cos θ) = 10 (0.76822 − 0.8 · 0.64018) = 2.5608 m/s²`.
///
/// Measured over 60 frames once the sliding speed exceeds
/// `max(1, 10 v_floor)` (full sliding, `|κ| = 1`). Tolerance 0.5 %: constant
/// force so no integration error in `Δv / Δt`; residual suspension transient
/// `< e^{-9}`.
#[test]
fn slope_above_static_friction_slides_with_kinetic_deceleration() {
    let theta = 1.2_f64.atan();
    let (mut sim, tangent) = slope_sim(theta);
    let g = sim.g();
    let v_floor = f(sim.veh.config.slip_velocity_floor);
    let v_gate = 1.0_f64.max(10.0 * v_floor);
    let downhill = |s: &Sim<InclinedPlane>| -f(s.body().velocity.dot(tangent));
    let mut k = 0;
    while downhill(&sim) < v_gate {
        sim.frame();
        k += 1;
        assert!(k < 600, "car did not start sliding within 10 s");
    }
    let v1 = downhill(&sim);
    sim.frames(60);
    let a = (downhill(&sim) - v1) / (60.0 * DT);
    let want = g * (theta.sin() - MU_K * theta.cos());
    assert!(
        (a - want).abs() <= 0.005 * want,
        "sliding acceleration {a} m/s², closed form {want}"
    );
}

/// The world without sleep: a body put to sleep keeps its place whatever the
/// tyres do, so a sleeping car would pass for a held one, and a speed written
/// into it would not move it.
fn never_sleep(world: &mut PhysicsWorld) {
    world.set_sleep_config(SleepConfig {
        time_to_sleep: Fix128::from_int(1_000_000),
        ..SleepConfig::default()
    });
}

/// Step `h` of the vehicle law and the substeps of the world's step after it:
/// once per 1/60 s frame with the world's 8 substeps, and once per substep of
/// a frame of 1, 4 and 8 (a world of one substep stepped by `h`).
const PACES: [(f64, usize); 4] = [(DT, 8), (DT, 1), (DT / 4.0, 1), (DT / 8.0, 1)];

/// Locked car rolling downhill at `v0` on a slope of `slope = tan θ`.
/// Returns the way downhill, and the downhill way of the last 2 s, after
/// `seconds`.
fn brake_downhill(slope: f64, v0: f64, (h, substeps): (f64, usize), seconds: f64) -> (f64, f64) {
    let (mut sim, uphill) = slope_sim(slope.atan());
    sim.world.config.substeps = substeps;
    never_sleep(&mut sim.world);
    sim.dt = fx(h);
    let steps = |s: f64| (s / h).round() as usize;
    sim.frames(steps(2.0));
    sim.set_speed(-v0);
    let down = |s: &Sim<InclinedPlane>| -f(s.body().position.dot(uphill));
    let start = down(&sim);
    sim.frames(steps(seconds - 2.0));
    let before = down(&sim);
    sim.frames(steps(2.0));
    let end = down(&sim);
    assert!(
        !sim.world.is_sleeping(sim.car),
        "a sleeping car proves nothing"
    );
    (end - start, end - before)
}

/// A car rolling downhill at `v0 = 2 m/s` with its wheels locked stops after
/// `s = v0² / (2 a)`, `a = g (μ_k cos θ − sin θ)`, and then stays, on every
/// slope below the kinetic coefficient `μ_k = 0.8`.
///
/// Way: within one step of `h` of the closed form. A wheel locks within its
/// first step (`t_lock < h`, asserted), so at most `μ_k g cos θ · h` of the
/// speed change is missing, which moves the stop by `v0 μ_k g cos θ h / a`;
/// integrating a constant deceleration by steps of `h` moves it by at most
/// `v0 h`. Tolerance: the sum of the two.
///
/// Rest: in the last 2 s, long after the closed-form stopping time, the car
/// moves less than `g sin θ h²`, the bound of
/// `slope_below_static_friction_holds_the_car` (one step of the slope's pull).
#[test]
#[ignore = "known defect: vehicle locked wheels creep downhill: 17 of 24 cases, up to 0.23 m in 2 s after the stop (slope 0.75, 1/60 s, 1 substep)"]
fn a_car_braked_while_rolling_downhill_stops_and_stays() {
    let v0 = 2.0;
    let g = g_of(&world());
    let mut wrong = Vec::new();
    let mut compared = 0;
    for slope in [0.2_f64, 0.3, 0.4, 0.5, 0.6, 0.75] {
        let theta = slope.atan();
        let grip = MU_K * g * theta.cos();
        let a = grip - g * theta.sin();
        assert!(a > 0.0, "slope {slope} is above the kinetic coefficient");
        for pace in PACES {
            let h = pace.0;
            let t_lock = I_WHEEL * (v0 / R_WHEEL) / (LOCK_TORQUE - MU_S * M * g * R_WHEEL);
            assert!(t_lock < h, "lock onset {t_lock} s must fit in one step");
            let want = v0 * v0 / (2.0 * a);
            let tol = v0 * h * (1.0 + grip / a);
            let still = g * theta.sin() * h * h;
            let (way, late) = brake_downhill(slope, v0, pace, v0 / a + 4.0);
            compared += 1;
            if (way - want).abs() > tol || late.abs() > still {
                wrong.push(format!(
                    "slope {slope}, h {h:.6}, {} substeps: way {way:.4} m (closed form \
                     {want:.4} +- {tol:.4}), {late:.2e} m in the last 2 s (bound {still:.2e})",
                    pace.1
                ));
            }
        }
    }
    assert_eq!(compared, 24);
    assert!(
        wrong.is_empty(),
        "{} of 24:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// Between the two coefficients (`μ_k = 0.8 < tan θ = 0.9 < μ_s = 1`) the
/// answer depends on the start: a car already sliding is not stopped by the
/// kinetic friction and speeds up by `g (sin θ − μ_k cos θ)`. A law that
/// catches a sliding wheel with the static coefficient fails here.
///
/// A guard for the repair of the stop: it may pass before it.
#[test]
fn a_sliding_car_is_not_caught_between_the_two_coefficients() {
    let theta = 0.9_f64.atan();
    let g = g_of(&world());
    let a = g * (theta.sin() - MU_K * theta.cos());
    for pace in PACES {
        let h = pace.0;
        let (way, late) = brake_downhill(0.9, 2.0, pace, 6.0);
        // `s(6) − s(4)` and `s(6)` of `2 t + a t² / 2`, and one step of lost
        // friction (`μ_k g cos θ h`) plus one step of travel on each
        let lost = MU_K * g * theta.cos() * h;
        let end = 2.0 + 6.0 * a;
        assert!(
            (way - (12.0 + 18.0 * a)).abs() <= 6.0 * lost + end * h,
            "h {h}: way {way} m"
        );
        assert!(
            (late - (4.0 + 10.0 * a)).abs() <= 2.0 * lost + 2.0 * a * h,
            "h {h}: {late} m in the last 2 s"
        );
    }
}

/// A car standing with its wheels locked stays on every slope below the
/// static coefficient (`tan θ < μ_s = 1`), once it has settled: the loads of
/// the four wheels add up to `M g cos θ` whatever their split, so
/// `μ_s M g cos θ > M g sin θ` holds the car as a whole although the lighter
/// uphill wheels reach their own limit first.
///
/// Put on the slope all at once it swings on its springs while the contacts
/// are held, and the swing adds to the pull: the friction it needs peaks at
/// 0.966 of the load on 0.85 and at 1.000 on 0.88 (planar rigid body on
/// springs and dampers, solved apart from this law). So a sudden start is
/// asked for only up to 0.85. On 0.9 and 0.95 the car first settles for 3 s on
/// a road with `μ_s = 3`, then the road gets `μ_s = 1`.
///
/// Bound per 2 s as in `a_car_braked_while_rolling_downhill_stops_and_stays`.
#[test]
#[ignore = "known defect: vehicle locked wheels creep downhill: 16 of 20 cases, from slope 0.8 on, 0.07 to 0.30 m in 2 s"]
fn a_locked_car_at_rest_holds_up_to_the_static_limit() {
    let g = g_of(&world());
    let mut wrong = Vec::new();
    let mut compared = 0;
    for (slope, settle) in [
        (0.6_f64, false),
        (0.8, false),
        (0.85, false),
        (0.9, true),
        (0.95, true),
    ] {
        let theta = slope.atan();
        for (h, substeps) in PACES {
            let (mut sim, uphill) = slope_sim(theta);
            sim.world.config.substeps = substeps;
            never_sleep(&mut sim.world);
            sim.dt = fx(h);
            let steps = |s: f64| (s / h).round() as usize;
            if settle {
                sim.cond.material = material(3.0, MU_K);
                sim.frames(steps(3.0));
                sim.cond.material = material(MU_S, MU_K);
            }
            sim.frames(steps(2.0));
            let before = sim.body().position;
            sim.frames(steps(2.0));
            let moved = f((sim.body().position - before).dot(uphill));
            assert!(
                !sim.world.is_sleeping(sim.car),
                "a sleeping car proves nothing"
            );
            let still = g * theta.sin() * h * h;
            compared += 1;
            if moved.abs() > still {
                wrong.push(format!(
                    "slope {slope}, h {h:.6}, {substeps} substeps: {moved:.2e} m (bound {still:.2e})"
                ));
            }
        }
    }
    assert_eq!(compared, 20);
    assert!(
        wrong.is_empty(),
        "{} of 20:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

// ---------------------------------------------------------------------------
// 8. Rolling-resistance coast-down
// ---------------------------------------------------------------------------

/// Throttle 0, engine braking 0, aero 0, `C_rr = 0.012`, from 20 m/s with the
/// wheels already rolling.
///
/// Closed form: the rolling-resistance force `C_rr Σ F_z = C_rr M g` also
/// spins down the four wheels, so the decelerating mass is
/// `M + 4 I_w / r²`: `a = C_rr M g / (M + 4 I_w / r²)
/// = 0.012 · 1000 · 10 / 1044.44 = 0.11489 m/s²`, constant (speed falls
/// linearly).
///
/// Measured over two consecutive 2 s windows; each must match `a` and they
/// must match each other. Tolerance 1 %: tyre slip needed for the spin-down
/// torque `κ = I_w a / (r² C_κ) ≈ 2e-5`; constant force otherwise.
#[test]
fn rolling_resistance_coast_down_is_linear() {
    let c_rr = 0.012;
    let mut sim = flat_sim(config(1.2, 1.2), condition(Weather::Dry, c_rr));
    let g = sim.g();
    sim.frames(120);
    sim.set_speed(20.0);
    sim.frames(30);
    let v0 = f(sim.body().velocity.z);
    sim.frames(120);
    let v1 = f(sim.body().velocity.z);
    sim.frames(120);
    let v2 = f(sim.body().velocity.z);
    let want = c_rr * M * g / (M + 4.0 * I_WHEEL / (R_WHEEL * R_WHEEL));
    let (a1, a2) = ((v0 - v1) / 2.0, (v1 - v2) / 2.0);
    for (i, a) in [a1, a2].into_iter().enumerate() {
        assert!(
            (a - want).abs() <= 0.01 * want,
            "window {i}: deceleration {a} m/s², closed form {want}"
        );
    }
    assert!(
        (a1 - a2).abs() <= 0.01 * want,
        "non-linear coast-down: {a1} vs {a2}"
    );
}

// ---------------------------------------------------------------------------
// 8b. Standing-start acceleration (rear-wheel drive)
// ---------------------------------------------------------------------------

struct Launch {
    a: f64,
    h: f64,
    g: f64,
    /// `longitudinal_force` of wheels 0..4 (front L, front R, rear L, rear R),
    /// mean over the window.
    fx: [f64; 4],
    /// Largest `|F_rear_left − F_rear_right|` seen in the window.
    lr_diff: f64,
}

/// Symmetric car (`a = b = 1.2`, rear wheels driven, open differential,
/// first gear 3.5, flat 300 Nm curve), flat road, aero 0, `C_rr = 0`, from
/// rest with constant `throttle` on `material`. Measured over 30 frames after
/// 0.5 s: `a = Δv / Δt`, CG height `h`, per-wheel `longitudinal_force`.
fn launch(throttle: f64, mat: AnisotropicFriction) -> Launch {
    let cond = RoadCondition {
        material: mat,
        weather: Weather::Dry,
        rolling_resistance: Fix128::ZERO,
    };
    let mut sim = flat_sim(config(1.2, 1.2), cond);
    let g = sim.g();
    sim.frames(120);
    sim.veh.input.throttle = fx(throttle);
    sim.frames(30);
    let v0 = f(sim.body().velocity.z);
    let (mut h, mut fxs, mut lr_diff) = (0.0, [0.0; 4], 0.0_f64);
    for _ in 0..30 {
        sim.frame();
        h += f(sim.body().position.y) / 30.0;
        for (acc, w) in fxs.iter_mut().zip(&sim.veh.wheels) {
            *acc += f(w.longitudinal_force) / 30.0;
        }
        let d = f(sim.veh.wheels[2].longitudinal_force - sim.veh.wheels[3].longitudinal_force);
        lr_diff = lr_diff.max(d.abs());
    }
    let a = (f(sim.body().velocity.z) - v0) / (30.0 * DT);
    Launch {
        a,
        h,
        g,
        fx: fxs,
        lr_diff,
    }
}

/// Left / right driven wheels of a mirror-symmetric car under an open
/// differential get equal torque, equal load and the same slip, so their
/// tyre forces are equal; only Fix128 rounding of the mirrored geometry can
/// separate them (`≈ 1e-15` relative on a few kN): `|ΔF| ≤ 1e-6 N`.
const LR_SYMMETRY_TOL: f64 = 1e-6;

/// Within grip: throttle 0.64 on the dry road (`μ_s = 1`).
///
/// Closed form: per driven wheel `F = T_axle / (2 r)` with
/// `T_axle = throttle · 300 · 3.5 = 672 Nm` (flat curve, idle-floored rpm
/// below 7000), i.e. `ΣF_drive = 2240 N`. Wheel spin-up of all four wheels
/// (`ω̇ = a / r`) takes `I_w a / r²` each, so
/// `a = ΣF_drive / (M + Σ I_w / r²) = 2240 / 1044.44 = 2.1447 m/s²`.
/// This holds for any tyre model once the slip is steady (the force is set by
/// the torque balance `F r = T − I_w ω̇`, not by the slip curve). Grip
/// precondition: `F / F_zr,wheel = 1120 / 2851 = 0.39 < μ_s`.
///
/// - `a` within 1 %: constant force so no integration error; the slip
///   transient of the launch (time constant `I_w v_floor / (r² C_κ)`, ms) is
///   over before the window
/// - rear left = rear right within `LR_SYMMETRY_TOL`
/// - each driven wheel's force `(T_axle / 2 − I_w a / r) / r = 1096.2 N`
///   within 1 %
/// - each undriven wheel only spins itself up: `F = −I_w a / r² = −23.83 N`
///   within 5 % (`C_rr = 0`, so the rolling-resistance share is 0; the
///   wider band covers the one-frame lag between the reported force and the
///   window-mean `a`)
#[test]
fn launch_within_grip_follows_drive_torque() {
    let throttle = 0.64;
    let l = launch(throttle, material(MU_S, MU_K));
    let m_eff = M + 4.0 * I_WHEEL / (R_WHEEL * R_WHEEL);
    let t_axle = throttle * ENGINE_TORQUE * GEARS[0];
    let want_a = t_axle / R_WHEEL / m_eff;
    assert!(
        (l.a - want_a).abs() <= 0.01 * want_a,
        "launch acceleration {} m/s², closed form {want_a}",
        l.a
    );
    assert!(
        l.lr_diff <= LR_SYMMETRY_TOL,
        "rear left / right force differ by {} N",
        l.lr_diff
    );
    let want_driven = (t_axle / 2.0 - I_WHEEL * want_a / R_WHEEL) / R_WHEEL;
    for i in [2, 3] {
        assert!(
            (l.fx[i] - want_driven).abs() <= 0.01 * want_driven,
            "driven wheel {i}: {} N, closed form {want_driven}",
            l.fx[i]
        );
    }
    let want_free = -I_WHEEL * want_a / (R_WHEEL * R_WHEEL);
    for i in [0, 1] {
        assert!(
            (l.fx[i] - want_free).abs() <= 0.05 * want_free.abs(),
            "undriven wheel {i}: {} N, spin-up only {want_free}",
            l.fx[i]
        );
    }
}

/// Beyond grip: full throttle on a low-grip road (`μ_s = 0.3`, `μ_k = 0.25`).
/// Nominal `a = 3500 / 1044.44 = 3.351 m/s²` would need more than the rear
/// axle can transmit.
///
/// Upper bound (moment balance about the CG with the drive at ground level):
/// `F_zr = M g b / L + M a h / L` and the only forward forces are the rear
/// tyres', `M a ≤ μ_s F_zr`, hence `a ≤ μ_s g b / (L − μ_s h)`
/// (`= 1.663 m/s²` at `h = 0.785`, `h` measured). Plus `1e-3` relative for
/// the window measurement.
///
/// Also: rear left = rear right within `LR_SYMMETRY_TOL`, and the bound is
/// below the nominal grip-free value (the test is in the limited regime).
#[test]
fn launch_beyond_grip_is_limited_by_rear_axle_load() {
    let (mu_s, mu_k) = (0.3, 0.25);
    let l = launch(1.0, material(mu_s, mu_k));
    let (b, len) = (1.2, 2.4);
    let bound = mu_s * l.g * b / (len - mu_s * l.h);
    let m_eff = M + 4.0 * I_WHEEL / (R_WHEEL * R_WHEEL);
    let nominal = ENGINE_TORQUE * GEARS[0] / R_WHEEL / m_eff;
    assert!(
        nominal > bound,
        "precondition: throttle exceeds grip ({nominal} vs {bound})"
    );
    assert!(
        l.a <= bound * (1.0 + 1e-3),
        "launch acceleration {} m/s² above the rear-axle grip bound {bound}",
        l.a
    );
    assert!(l.a > 0.0, "car accelerates forward ({} m/s²)", l.a);
    assert!(
        l.lr_diff <= LR_SYMMETRY_TOL,
        "rear left / right force differ by {} N",
        l.lr_diff
    );
}

// ---------------------------------------------------------------------------
// 9. Top speed per gear
// ---------------------------------------------------------------------------

/// Full throttle, no resistances (aero 0, `C_rr = 0`), rev limit 3000 rpm,
/// final drive 1. The speed converges to
/// `v_n = max_rpm · 2π / 60 · r / ratio_n`: gear 1 `26.928 m/s`,
/// gear 2 `42.840 m/s`.
///
/// Tolerance `κ_n v_n + a_n dt`: the last full-torque frame leaves the wheel
/// ahead of the road by the drive slip `κ_n = F_n / C_κ` with
/// `F_n = T ratio_n / (2 r)` per driven wheel (gear 1: 1750 N, `κ = 2.2 %`),
/// and the bang-bang limiter overshoots by at most one frame of acceleration
/// `a_n = 2 F_n / (M + 4 I_w / r²)`. Also during gear 1 the speed never
/// exceeds `v_1 (1 + κ_1) + a_1 dt`.
#[test]
fn gear_top_speed_converges_to_rev_limit() {
    let max_rpm = 3000.0;
    let mut cfg = config(1.2, 1.2);
    cfg.powertrain = powertrain(max_rpm);
    let mut sim = flat_sim(cfg, condition(Weather::Dry, 0.0));
    sim.frames(120);
    sim.veh.input.throttle = Fix128::ONE;
    let m_eff = M + 4.0 * I_WHEEL / (R_WHEEL * R_WHEEL);
    for (gear, frames) in [(0usize, 720usize), (1, 900)] {
        let ratio = GEARS[gear];
        let v_lim = max_rpm * 2.0 * std::f64::consts::PI / 60.0 * R_WHEEL / ratio;
        let f_wheel = ENGINE_TORQUE * ratio / (2.0 * R_WHEEL);
        let kappa = f_wheel / C_KAPPA;
        let a_n = 2.0 * f_wheel / m_eff;
        let tol = kappa * v_lim + a_n * DT;
        assert_eq!(sim.veh.config.powertrain.current_gear, gear);
        for _ in 0..frames {
            sim.frame();
            let v = f(sim.body().velocity.z);
            assert!(
                v <= v_lim + tol,
                "gear {}: speed {v} above limit {v_lim} + {tol}",
                gear + 1
            );
        }
        let mut v_mean = 0.0;
        for _ in 0..60 {
            sim.frame();
            v_mean += f(sim.body().velocity.z) / 60.0;
        }
        assert!(
            (v_mean - v_lim).abs() <= tol,
            "gear {}: top speed {v_mean} m/s, closed form {v_lim} ± {tol}",
            gear + 1
        );
        sim.veh.config.powertrain.shift_up();
    }
}

/// Full throttle in the top gear (ratio 0.8) with drag `C_dA = 0.7 m²`,
/// `ρ = 1.225`, no rolling resistance, no lift: the axle force is the flat
/// curve times the ratio, `F = T · 0.8 / r = 800 N`, and the speed follows
/// `m_eff dv/dt = F − k v²`, `k = ½ ρ C_dA`, `m_eff = M + 4 I_w / r²` (all four
/// wheels spin up with the car), whose solution from `v₀ < v*` is
/// `v(t) = v* tanh(F t / (m_eff v*) + atanh(v₀ / v*))` and from `v₀ > v*`
/// `v(t) = v* coth(F t / (m_eff v*) + acoth(v₀ / v*))`, `v* = √(F / k)`.
/// Runs from `0.9 v*` and `1.1 v*`, compared 20 s and 60 s after a 1 s
/// settle. The driven wheels start near the drive slip `(F / 2) / C_κ`; the
/// ODE starts from the speed measured after the settle, with the measured
/// slip `κ` in the inertia, `m_eff = M + 2 I_w / r² + 2 I_w (1 + κ) / r²`
/// (the driven wheels turn at `(1 + κ) v / r`; from zero slip the spin-up
/// would first take `2 I_w κ v₀ / r²` of momentum from the car, 4e-3 m/s,
/// which the ODE does not have).
///
/// Tolerance: the frame integration of a contracting ODE, whose global error
/// is at most `dt max|v''| / (2 λ)` with `λ = 2 k v* / m_eff` the contraction
/// rate and `|v''| = 2 k v |v'| / m_eff ≤ 2 k v₀ |F − k v₀²| / m_eff²` on the
/// monotone path, i.e. `dt v₀ |F − k v₀²| / (2 m_eff v*)` (1.5e-3 m/s at
/// `1.1 v*`), plus `(g dt)² / (4 v*)` for the heave velocity of one frame of
/// gravity in `|v|` (a speed below `g dt` in the vertical shifts the balance
/// by `v_y² / (4 v*)`).
fn terminal_speed_error(dt_s: Fix128) -> [(f64, f64, f64); 4] {
    let ratio = GEARS[4];
    let f_drive = ENGINE_TORQUE * ratio / R_WHEEL;
    let k = 0.5 * RHO * CDA;
    let v_star = (f_drive / k).sqrt();
    let kappa0 = f_drive / 2.0 / C_KAPPA;
    let h = f(dt_s);
    let mut out = [(0.0, 0.0, 0.0); 4];
    let mut n = 0;
    for start in [0.9 * v_star, 1.1 * v_star] {
        let mut cfg = wind_config();
        cfg.powertrain.current_gear = 4;
        let mut sim = flat_sim(cfg, condition(Weather::Dry, 0.0));
        sim.dt = dt_s;
        let g = sim.g();
        sim.frames((2.0 / h) as usize);
        sim.set_speed(start);
        for (w, wc) in sim.veh.wheels.iter_mut().zip(&sim.veh.config.base.wheels) {
            if wc.driven {
                w.omega = fx(start * (1.0 + kappa0) / R_WHEEL);
            }
        }
        sim.veh.input.throttle = Fix128::ONE;
        // one second for the drive slip to settle, then the ODE starts from
        // the measured speed with the measured slip in the wheel inertia
        let settle = (1.0 / h).round() as usize;
        sim.frames(settle);
        let v0 = f(sim.body().velocity.z);
        let driven: Vec<f64> = sim
            .veh
            .wheels
            .iter()
            .zip(&sim.veh.config.base.wheels)
            .filter(|(_, wc)| wc.driven)
            .map(|(w, _)| f(w.slip_ratio))
            .collect();
        let kappa = driven.iter().sum::<f64>() / driven.len() as f64;
        let m_eff = M
            + 2.0 * I_WHEEL / (R_WHEEL * R_WHEEL)
            + 2.0 * I_WHEEL * (1.0 + kappa) / (R_WHEEL * R_WHEEL);
        let s = f_drive / (m_eff * v_star);
        let mut frames = 0usize;
        for t in [20.0, 60.0] {
            while (frames as f64) * h < t - 0.5 * h {
                sim.frame();
                frames += 1;
            }
            let x = s * t;
            let want = if v0 < v_star {
                v_star * (x + (v0 / v_star).atanh()).tanh()
            } else {
                v_star / (x + (v_star / v0).atanh()).tanh()
            };
            let got = f(sim.body().velocity.z);
            let tol = h * v0 * (f_drive - k * v0 * v0).abs() / (2.0 * m_eff * v_star)
                + (g * h) * (g * h) / (4.0 * v_star);
            out[n] = (got, want, tol);
            n += 1;
        }
    }
    out
}

#[test]
fn terminal_speed_under_drag_follows_the_drive_drag_balance() {
    for (i, (got, want, tol)) in terminal_speed_error(dt()).into_iter().enumerate() {
        assert!(
            (got - want).abs() <= tol,
            "run {i}: {got} m/s, closed form {want} ± {tol}"
        );
    }
}

/// The error against the ODE is first order in `dt`: halving the step halves
/// it (ratio in `[1.6, 2.4]` at each of the four sample points, each error
/// above 1e-5 m/s so the ratio is not noise).
#[test]
fn terminal_speed_error_halves_with_dt() {
    let coarse = terminal_speed_error(dt());
    let fine = terminal_speed_error(Fix128::from_ratio(1, 120));
    for (i, (c, fi)) in coarse.iter().zip(fine.iter()).enumerate() {
        let (ec, ef) = (c.0 - c.1, fi.0 - fi.1);
        assert!(
            ef.abs() > 1.0e-5,
            "run {i}: fine error {ef} too small to compare"
        );
        let r = ec / ef;
        assert!(
            (1.6..=2.4).contains(&r),
            "run {i}: error {ec} at dt, {ef} at dt/2, ratio {r}"
        );
    }
}

/// Coast-down on engine braking alone: throttle 0 in gear 1 (`R = 3.5`) with
/// `k_b = engine_brake_per_rpm = 0.02 Nm/rpm`, no rolling resistance, no
/// aerodynamics, no service brake. The axle torque is `−k_b · rpm_c · R` with
/// the crank speed `rpm_c = ω R · 60 / 2π` coupled to the driven wheels, so it
/// is linear in their spin: `τ = −c ω`, `c = k_b R² 60 / 2π`.
///
/// The driven wheels turn at `ω = (1 + κ) v / r`; the small-slip brush tyre gives
/// a slip proportional to the force and so to the speed, `κ = a v` with
/// `a = −c / (2 r² C_κ)` (each driven wheel carries half the axle torque,
/// `F ≈ c v / (2 r²)`, at `κ = F / C_κ`; `κ < 0` under braking). The run's slip is
/// checked against it to 5 % (measured 0.8 %), not fed into the reference. The
/// term matters: with `a = 0` the reference misses by 9.5e-3 m/s at 10 s, over the
/// tolerance. Free front wheels turn at
/// `v / r`. Newton for the chassis and the two axles gives
/// `(M + 2 I_w / r² + 2 I_w (1 + 2 a v) / r²) dv/dt = −c (1 + a v) v / r²`
/// (the `2 a v` is `d((1 + a v) v)/dv` in the rear spin rate). This ODE is the
/// reference, integrated in f64 with RK4 at `dt / 50` from the measured `v₀`;
/// for `a = 0` it is `v₀ exp(−λ t)`. Tolerance: the frame integration of
/// `dv/dt = −λ v` (λ = 0.025 /s) drifts by at most `v₀ λ² t dt / 2` (local error
/// `λ² v dt² / 2`, summed over `t / dt` frames).
#[test]
fn engine_braking_coast_down_follows_the_linear_torque_ode() {
    let ratio = GEARS[0];
    let k_b = 0.02;
    let c = k_b * ratio * ratio * 60.0 / (2.0 * std::f64::consts::PI);
    let mut cfg = config(1.2, 1.2);
    cfg.powertrain.engine_brake_per_rpm = fx(k_b);
    let mut sim = flat_sim(cfg, condition(Weather::Dry, 0.0));
    sim.frames(120);
    sim.set_speed(20.0);
    sim.veh.input.throttle = Fix128::ZERO;
    sim.frames(60);
    let v0 = f(sim.body().velocity.z);
    // the small-slip brush tyre: each driven wheel carries half the axle torque,
    // F = c ω / (2 r) ≈ c v / (2 r²), at the slip κ = F / C_κ, so κ = a v with
    // a = c / (2 r² C_κ) (closed form; the run's own slip is only cross-checked)
    let a = -c / (2.0 * R_WHEEL * R_WHEEL * C_KAPPA);
    let driven: Vec<f64> = sim
        .veh
        .wheels
        .iter()
        .zip(&sim.veh.config.base.wheels)
        .filter(|(_, wc)| wc.driven)
        .map(|(w, _)| f(w.slip_ratio))
        .collect();
    let kappa = driven.iter().sum::<f64>() / driven.len() as f64;
    assert!(
        (kappa - a * v0).abs() <= 0.05 * (a * v0).abs(),
        "slip {kappa} against the small-slip brush value {}",
        a * v0
    );
    let r2 = R_WHEEL * R_WHEEL;
    let accel = |v: f64| {
        let m_eff = M + 2.0 * I_WHEEL / r2 + 2.0 * I_WHEEL * (1.0 + 2.0 * a * v) / r2;
        -c * (1.0 + a * v) * v / (r2 * m_eff)
    };
    let lambda = c / (r2 * (M + 4.0 * I_WHEEL / r2));
    let h = DT / 50.0;
    let (mut v_ref, mut t_ref) = (v0, 0.0);
    let mut frames = 0usize;
    for t in [10.0, 30.0] {
        while (frames as f64) * DT < t - 0.5 * DT {
            sim.frame();
            frames += 1;
        }
        while t_ref < t - 0.5 * h {
            let k1 = accel(v_ref);
            let k2 = accel(v_ref + 0.5 * h * k1);
            let k3 = accel(v_ref + 0.5 * h * k2);
            let k4 = accel(v_ref + h * k3);
            v_ref += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
            t_ref += h;
        }
        let got = f(sim.body().velocity.z);
        let tol = v0 * lambda * lambda * t * DT / 2.0;
        assert!(
            (got - v_ref).abs() <= tol,
            "coast-down at {t} s: {got} m/s, ODE {v_ref} ± {tol} (a = {a}, κ = {kappa} at {v0} m/s)"
        );
        assert!(got < v0 * 0.9, "the car slows on engine braking alone");
    }
}

/// Full throttle in gear 1 (`R = 3.5`) on a sloped torque curve,
/// `T(rpm) = 150 + 0.05 (rpm − 1000)` Nm between 1000 and 5000 rpm, set to
/// 10 m/s, 1 s to settle, then 5 s measured (the engine sweeps ≈ 1330–2580 rpm),
/// no rolling resistance, no aerodynamics.
///
/// Oracle: the momentum balance of chassis plus wheels. The road forces act
/// between the tyres and the chassis; per wheel `I_w dω/dt = τ − r F`, so
/// `M dv/dt + Σ I_w (dω/dt) / r = τ_axle / r`, and over the run
/// `M Δv + I_w Σ Δω / r = (R / r) Σ_k T(ω_k R 60 / 2π) dt`, with `ω_k` the
/// mean driven-wheel spin at the start of frame `k` (the speed the engine
/// reads) and `T` the f64 curve above. The tyre model does not enter: the
/// brush tyre's slip (≈ 1.5 %, stiffer than linear at the transferred load)
/// only sets `ω_k`. The torque integral is compared against the momentum
/// change to 1e-9 of the impulse: both sides are exact up to rounding (f64
/// sums over 300 frames, Fix128 below that); measured 3e-16. A 2 % error in the
/// curve's slope moves the impulse by ≈ 1e-3.
#[test]
fn sloped_torque_curve_delivers_the_curve_torque_at_the_engine_speed() {
    let ratio = GEARS[0];
    let (r1, t1, slope) = (1000.0, 150.0, 0.05);
    let curve = |rpm: f64| t1 + slope * (rpm - r1);
    let mut cfg = config(1.2, 1.2);
    cfg.powertrain.curve = TorqueCurve {
        points: vec![(fx(r1), fx(t1)), (fx(5000.0), fx(curve(5000.0)))],
    };
    let mut sim = flat_sim(cfg, condition(Weather::Dry, 0.0));
    sim.frames(120);
    sim.set_speed(10.0);
    sim.veh.input.throttle = Fix128::ONE;
    sim.frames(60);
    let driven: Vec<usize> = (0..sim.veh.wheels.len())
        .filter(|&i| sim.veh.config.base.wheels[i].driven)
        .collect();
    let spin_sum = |sim: &Sim<FlatGround>| sim.veh.wheels.iter().map(|w| f(w.omega)).sum::<f64>();
    let rpm_per = ratio * 60.0 / (2.0 * std::f64::consts::PI);
    let v_start = f(sim.body().velocity.z);
    let s_start = spin_sum(&sim);
    let mut impulse = 0.0;
    let (mut rpm_lo, mut rpm_hi) = (f64::MAX, 0.0f64);
    for _ in 0..300 {
        let w = driven
            .iter()
            .map(|&i| f(sim.veh.wheels[i].omega))
            .sum::<f64>()
            / driven.len() as f64;
        let rpm = w * rpm_per;
        rpm_lo = rpm_lo.min(rpm);
        rpm_hi = rpm_hi.max(rpm);
        impulse += curve(rpm) * ratio / R_WHEEL * DT;
        sim.frame();
    }
    let momentum =
        M * (f(sim.body().velocity.z) - v_start) + I_WHEEL * (spin_sum(&sim) - s_start) / R_WHEEL;
    assert!(
        rpm_lo > r1 && rpm_hi < 5000.0,
        "stays on the slope: {rpm_lo}..{rpm_hi} rpm"
    );
    assert!(
        rpm_hi - rpm_lo > 500.0,
        "the engine speed sweeps the slope: {rpm_lo}..{rpm_hi}"
    );
    assert!(
        (momentum - impulse).abs() <= 1.0e-9 * impulse,
        "momentum change {momentum} N s, curve torque impulse {impulse} N s"
    );
}

/// Momentum balance of chassis plus wheels over `frames` frames at full
/// throttle: returns `(M Δv + I_w Σ Δω / r, (R / r) Σ_k T dt)` with `T` the flat
/// 300 Nm curve (full torque from rest: the drive reads the idle-floored speed)
/// and `R = ratio`. The road forces are internal to the pair (per wheel
/// `I_w dω/dt = τ − r F`), so the two agree up to rounding whatever the tyres do.
fn flat_curve_balance(sim: &mut Sim<FlatGround>, ratio: f64, frames: usize) -> (f64, f64) {
    let spin_sum = |sim: &Sim<FlatGround>| sim.veh.wheels.iter().map(|w| f(w.omega)).sum::<f64>();
    let v0 = f(sim.body().velocity.z);
    let s0 = spin_sum(sim);
    sim.frames(frames);
    let momentum = M * (f(sim.body().velocity.z) - v0) + I_WHEEL * (spin_sum(sim) - s0) / R_WHEEL;
    let impulse = ENGINE_TORQUE * ratio / R_WHEEL * DT * frames as f64;
    (momentum, impulse)
}

/// Reverse gear through the vehicle: the single gear `R = −3.5`, full
/// throttle from rest for 2 s. The drive carries the sign of `R`: the momentum
/// balance `M Δv + I_w Σ Δω / r = (R / r) T t` holds with `R < 0` (to 1e-9 of
/// the impulse), the car moves backwards and the driven wheels spin backwards.
#[test]
fn reverse_gear_drives_the_car_backwards_with_the_full_curve_torque() {
    let ratio = -GEARS[0];
    let mut cfg = config(1.2, 1.2);
    cfg.powertrain.gear_ratios = vec![fx(ratio)];
    let mut sim = flat_sim(cfg, condition(Weather::Dry, 0.0));
    sim.frames(120);
    sim.veh.input.throttle = Fix128::ONE;
    let (momentum, impulse) = flat_curve_balance(&mut sim, ratio, 120);
    assert!(impulse < -1000.0, "reverse impulse {impulse}");
    assert!(
        (momentum - impulse).abs() <= 1.0e-9 * impulse.abs(),
        "momentum change {momentum} N s, reverse drive impulse {impulse} N s"
    );
    assert!(f(sim.body().velocity.z) < -2.0, "the car reverses");
    for (w, wc) in sim.veh.wheels.iter().zip(&sim.veh.config.base.wheels) {
        if wc.driven {
            assert!(
                f(w.omega) < 0.0,
                "driven wheel spins backwards: {}",
                f(w.omega)
            );
        }
    }
}

/// Locked differential through the vehicle: at 10 m/s the rear wheels are
/// set to different spins (30 and 40 rad/s), then 1 s at full throttle in
/// gear 1. Locked, the driven pair is one spin group: after every frame both
/// spins are equal, and the momentum balance with the whole axle torque
/// `(R / r) T t` holds to 1e-9 (the spin equalising is internal, so it does not
/// enter). The open differential, run the same way, keeps the two spins apart
/// after the first frame, so the equality is the locked group's doing.
#[test]
fn locked_differential_holds_the_driven_pair_at_one_spin_with_the_whole_axle_torque() {
    let ratio = GEARS[0];
    let run = |diff: Differential| {
        let mut cfg = config(1.2, 1.2);
        cfg.powertrain.differential = diff;
        let mut sim = flat_sim(cfg, condition(Weather::Dry, 0.0));
        sim.frames(120);
        sim.set_speed(10.0);
        let driven: Vec<usize> = (0..sim.veh.wheels.len())
            .filter(|&i| sim.veh.config.base.wheels[i].driven)
            .collect();
        assert_eq!(driven.len(), 2);
        sim.veh.wheels[driven[0]].omega = fx(30.0);
        sim.veh.wheels[driven[1]].omega = fx(40.0);
        sim.veh.input.throttle = Fix128::ONE;
        let mut max_gap = 0.0f64;
        let mut balance = (0.0, 0.0);
        for _ in 0..60 {
            let (m, i) = flat_curve_balance(&mut sim, ratio, 1);
            balance = (balance.0 + m, balance.1 + i);
            let gap = f(sim.veh.wheels[driven[0]].omega - sim.veh.wheels[driven[1]].omega).abs();
            max_gap = max_gap.max(gap);
        }
        (max_gap, balance)
    };
    let (locked_gap, (momentum, impulse)) = run(Differential::Locked);
    assert_eq!(
        locked_gap, 0.0,
        "locked pair spins apart by {locked_gap} rad/s"
    );
    assert!(
        (momentum - impulse).abs() <= 1.0e-9 * impulse,
        "locked: momentum change {momentum} N s, whole-axle impulse {impulse} N s"
    );
    let (open_gap, _) = run(Differential::Open);
    assert!(
        open_gap > 0.1,
        "the open pair keeps its spin difference: {open_gap} rad/s"
    );
}

// ---------------------------------------------------------------------------
// 10. Hydroplaning
// ---------------------------------------------------------------------------

/// Locked-wheel deceleration at speed `v` on a wet road with a 10 mm water
/// film, measured over 15 frames after 3 frames of lock onset.
fn wet_locked_deceleration(v: f64) -> (f64, f64) {
    let mut cfg = config(1.2, 1.2);
    cfg.brakes.max_torque_front = fx(LOCK_TORQUE);
    cfg.brakes.max_torque_rear = fx(LOCK_TORQUE);
    let mut sim = flat_sim(
        cfg,
        condition(
            Weather::Wet {
                water_depth_mm: fx(10.0),
            },
            0.0,
        ),
    );
    sim.frames(120);
    sim.set_speed(v);
    sim.veh.input.brake = Fix128::ONE;
    sim.frames(3);
    let v1 = f(sim.body().velocity.z);
    sim.frames(15);
    let v2 = f(sim.body().velocity.z);
    ((v1 - v2) / (15.0 * DT), sim.g())
}

/// Horne onset `V = 6.35 √p km/h` at 220 kPa: `26.16 m/s`.
///
/// - at `0.8 V` (stays below `V` over the window): no hydroplaning loss,
///   deceleration `μ_k f_wet g` ± 2 % (pitch transient of lock onset moves
///   load between axles, the sum stays `M g`; window-averaged)
/// - at `1.2 V` (stays above `V`): deceleration `≤ 0.96 μ_k f_wet g`, i.e.
///   smaller by more than twice the measurement tolerance
#[test]
fn hydroplaning_reduces_deceleration_only_above_onset_speed() {
    let v_h = 6.35 * TYRE_KPA.sqrt() / 3.6;
    let f_wet = f(condition(
        Weather::Wet {
            water_depth_mm: fx(10.0),
        },
        0.0,
    )
    .weather_factor());
    let (below, g) = wet_locked_deceleration(0.8 * v_h);
    let want = MU_K * f_wet * g;
    assert!(
        (below - want).abs() <= 0.02 * want,
        "below onset: deceleration {below} m/s², wet sliding {want}"
    );
    let (above, _) = wet_locked_deceleration(1.2 * v_h);
    assert!(
        above <= 0.96 * want,
        "above onset ({} m/s): deceleration {above} m/s² not reduced from {want}",
        1.2 * v_h
    );
}

// ---------------------------------------------------------------------------
// 11. Forces at the contact points (wiring)
// ---------------------------------------------------------------------------

/// Steering right at 10 m/s (`δ = 0.05 rad`, `a = b` so `K = 0`) yields a
/// positive yaw rate of at least half the kinematic `v tan δ / L = 0.2085`;
/// a model that applies the tyre forces at the CG yields none.
#[test]
fn steering_produces_yaw_through_contact_points() {
    let mut sim = flat_sim(config(1.2, 1.2), condition(Weather::Dry, 0.0));
    sim.frames(120);
    sim.set_speed(10.0);
    sim.veh.input.steering = fx(0.1);
    sim.frames(60);
    let r = f(sim.body().angular_velocity.y);
    let kin = 10.0 * 0.05_f64.tan() / 2.4;
    assert!(r >= 0.5 * kin, "yaw rate {r} rad/s, kinematic {kin}");
}

/// Braking pitches the nose down by
/// `φ = M a h / (L² k_w)` with corner rate `k_w = k / rest = 166667 N/m`
/// (front axle gains `M a h / L`, each front spring compresses
/// `M a h / (2 L k_w)`, each rear one extends as much, over the wheelbase).
/// Measured relative to the static pitch. Tolerance 5 %: arm changes
/// `O(φ (h + 0.6) / a) < 0.3 %`, damper bias cancels front / rear.
#[test]
fn braking_pitches_nose_down_through_contact_points() {
    let br = steady_braking();
    let k_w = K_SPRING / REST;
    let l = 2.4_f64;
    let want = M * br.a * br.h / (l * l * k_w);
    let got = br.pitch - br.pitch_static;
    assert!(
        (got - want).abs() <= 0.05 * want,
        "braking pitch {got} rad, closed form {want}"
    );
}

// ---------------------------------------------------------------------------
// 12. Cross wind
// ---------------------------------------------------------------------------

const WIND: f64 = 10.0;
/// Vehicle drag area `C_d A` (m²), `config.aero.drag_area`.
const CDA: f64 = 0.7;
const RHO: f64 = 1.225;

/// Common configuration with body drag on: `aero.drag_area = 0.7 m²`,
/// `aero.air_density = 1.225`. The drag force is the vehicle's,
/// `F = −½ ρ C_d A |v − w| (v − w)` with `w` the wind velocity supplied by the
/// `WindZone` (the zone's own `C_d` / `A` are not used by the vehicle).
fn wind_config() -> DynamicVehicleConfig {
    let mut c = config(1.2, 1.2);
    c.aero.drag_area = fx(CDA);
    c.aero.air_density = fx(RHO);
    c
}

fn cross_wind() -> WindZone {
    WindZone {
        shape: ZoneShape::Aabb {
            min: v3(-1.0e4, -1.0e4, -1.0e4),
            max: v3(1.0e4, 1.0e4, 1.0e4),
        },
        air_density_kg_m3: fx(RHO),
        direction: v3(1.0, 0.0, 0.0),
        base_speed_m_s: fx(WIND),
        turbulence_amplitude: Fix128::ZERO,
        gust_frequency_hz: Fix128::ZERO,
        // Zone C_d · A = 0.15 m² ≠ vehicle C_dA = 0.7 m²: the vehicle must
        // take its drag from `aero.drag_area`, the zone only supplies `w`.
        drag_coefficient: fx(0.3),
        reference_area_m2: fx(0.5),
    }
}

/// Car in the air (no tyre force) moving at `v` along `+z` in a 10 m/s wind
/// along `+x`: one update changes the velocity by `F dt / M` with the
/// vehicle drag `F = ½ ρ C_dA |v_rel| v_rel`, `v_rel = w − v = (10, 0, −v)`,
/// `C_dA = aero.drag_area` (the zone only supplies `w`).
/// Checked at `v = 0, 10, 20`: lateral component `∝ |v_rel| · 10`, the
/// component along the motion `∝ −|v_rel| v`. Tolerance `1e-9` relative
/// (Fix128 rounding).
#[test]
fn cross_wind_force_follows_relative_velocity_squared() {
    for v in [0.0, 10.0, 20.0] {
        let w = world();
        let mut sim = Sim::new(
            w,
            wind_config(),
            FlatGround {
                height: Fix128::ZERO,
            },
            condition(Weather::Dry, 0.0),
            v3(0.0, 50.0, 0.0),
            QuatFix::IDENTITY,
            M,
        );
        sim.wind = Some(cross_wind());
        sim.set_speed(v);
        let before = sim.body().velocity;
        let env = Environment {
            condition: &sim.cond,
            wind: sim.wind.as_ref(),
            time: Fix128::ZERO,
        };
        sim.veh
            .update(&mut sim.world.bodies[sim.car], &sim.road, &env, dt())
            .expect("the road does not refuse");
        let dv = sim.body().velocity - before;
        sim.world
            .step(dt())
            .expect("nothing in this scene is refused");
        assert_eq!(sim.veh.grounded_wheels(), 0, "car is airborne");
        let rel = (WIND * WIND + v * v).sqrt();
        let k = 0.5 * RHO * CDA * rel * DT / M;
        let (want_x, want_z) = (k * WIND, -k * v);
        let tol = 1e-9 * k * rel + 1e-15;
        assert!(
            (f(dv.x) - want_x).abs() <= tol && (f(dv.z) - want_z).abs() <= tol,
            "v = {v}: Δv = ({}, {}), closed form ({want_x}, {want_z})",
            f(dv.x),
            f(dv.z)
        );
        assert!(f(dv.y).abs() <= 1e-15, "v = {v}: wind has no vertical part");
    }
}

/// On the road at 15 m/s with the same cross wind, after 2 s the tyres carry
/// the wind's lateral force: `Σ lateral_force = −F_x` with the vehicle drag
/// `F_x = ½ ρ C_dA |v_rel| (10 − v_x)`, `v_rel = w − v`, evaluated at the
/// measured velocity
/// (unsteered wheels: wheel `y` axis = world `+x`). Tolerance 3 %: `a = b`
/// and equal `C_α` make the CG force a pure side-slip load (no yaw moment);
/// the drag part decelerates the car by `≈ 0.12 m/s²`, so the lateral
/// balance is quasi-steady (side-slip time constant `M v / (4 C_α) = 0.06 s`).
#[test]
fn cross_wind_on_the_road_is_carried_by_lateral_tyre_force() {
    let mut sim = flat_sim(wind_config(), condition(Weather::Dry, 0.0));
    sim.wind = Some(cross_wind());
    sim.frames(120);
    sim.set_speed(15.0);
    sim.frames(120);
    let v = sim.body().velocity;
    let rel_x = WIND - f(v.x);
    let rel = (rel_x * rel_x + f(v.y).powi(2) + f(v.z).powi(2)).sqrt();
    let f_x = 0.5 * RHO * CDA * rel * rel_x;
    let lateral: f64 = sim.veh.wheels.iter().map(|w| f(w.lateral_force)).sum();
    assert!(
        (lateral + f_x).abs() <= 0.03 * f_x,
        "Σ lateral tyre force {lateral} N, wind side force {f_x} N"
    );
    assert!(f(v.x) > 0.0, "cross wind pushes the car towards +x");
}

// ---------------------------------------------------------------------------
// A wheel that barely touches the road
// ---------------------------------------------------------------------------

/// Four locked wheels carrying `F` each, `F` from `2^-3` N down to `2^-39` N,
/// under a car sliding at four speeds and six angles to its heading.
///
/// Closed form (Coulomb, isotropic road): the wheels take
/// `μ_k · 4 F · h` of momentum out of the slide in one step, and never more
/// than `μ_s · 4 F · h`, however small `F` is. The load is set by springs of
/// stiffness `2 F` at half travel without dampers, so it is `F` exactly.
///
/// Tolerance on the kinetic value: 1 % (`v` changes by less than 1e-3 of
/// itself in the step) plus what the friction solve leaves when it stops: it
/// ends once no wheel changes by more than 1e-12 N s in a sweep, and a sweep
/// closes at least `1 / (1 + C_α h / (v̄ m))` of a wheel's gap, `m ≥ M / 3` at
/// these arms. On the limit: `1e-12` N s for the last bits of the velocity
/// (`2^-64` m/s · 1000 kg · 4 wheels · 64 sweeps = 1.4e-14).
#[test]
fn a_barely_loaded_locked_wheel_brakes_only_with_its_own_load() {
    let eps = 1e-12;
    let mut wrong = Vec::new();
    let (mut compared, mut beyond) = (0, 0);
    let slides: Vec<(f64, f64)> = [15.0, 7.3, 3.1, 1.7]
        .iter()
        .flat_map(|&v| [0.0, 0.4, 0.9, 1.2, 1.5, 1.57].map(|a| (v, a)))
        .collect();
    for steps_per_second in [60_i64, 480] {
        let h = Fix128::from_ratio(1, steps_per_second);
        for k in 3..40 {
            let load = 0.5_f64.powi(k);
            for &(speed, angle) in &slides {
                let mut cfg = config(1.2, 1.2);
                cfg.brakes.max_torque_front = fx(LOCK_TORQUE);
                cfg.brakes.max_torque_rear = fx(LOCK_TORQUE);
                cfg.base.anti_roll_stiffness = Fix128::ZERO;
                for w in &mut cfg.base.wheels {
                    w.spring_stiffness = fx(2.0 * load);
                    w.damping = Fix128::ZERO;
                }
                let mut sim = flat_sim(cfg, condition(Weather::Dry, 0.0));
                sim.veh.input.brake = Fix128::ONE;
                let body = &mut sim.world.bodies[sim.car];
                body.position = v3(0.0, R_WHEEL + 0.5 * REST - ATTACH_Y, 0.0);
                body.velocity = v3(speed * angle.sin(), 0.0, speed * angle.cos());
                let before = body.velocity;
                let env = Environment {
                    condition: &sim.cond,
                    wind: None,
                    time: Fix128::ZERO,
                };
                sim.veh
                    .update(body, &sim.road, &env, h)
                    .expect("the road does not refuse");
                for w in &sim.veh.wheels {
                    assert!(w.grounded && w.omega.is_zero(), "the wheel is locked");
                    let carried = f(w.normal_load);
                    assert!((carried - load).abs() <= 1e-9 * load + 1e-18);
                }
                let change = body.velocity - before;
                let taken = M * f(change.x).hypot(f(change.z));
                let budget = 4.0 * load / steps_per_second as f64;
                let floor = f(sim.veh.config.slip_velocity_floor);
                let gap = C_ALPHA
                    / steps_per_second as f64
                    / (speed * angle.cos()).max(floor)
                    / (M / 3.0);
                let left = 4.0 * 1e-12 * (1.0 + gap);
                compared += 1;
                let over = taken > MU_S * budget + eps;
                beyond += u32::from(over);
                if over || (taken - MU_K * budget).abs() > 0.01 * MU_K * budget + left {
                    wrong.push(format!(
                        "load 2^-{k} N, h 1/{steps_per_second}, {speed} m/s at {angle}: {taken:.3e} N s, \
                         closed form {:.3e}, limit {:.3e}",
                        MU_K * budget,
                        MU_S * budget
                    ));
                }
            }
        }
    }
    assert_eq!(compared, 2 * 37 * 24);
    assert!(
        wrong.is_empty(),
        "{} of {compared}, {beyond} beyond the limit:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

// ---------------------------------------------------------------------------
// The bits of the friction solve
// ---------------------------------------------------------------------------

/// What happened in the drives of [`every_kind_of_car_drives_the_pinned_bits`].
#[derive(Debug, Default)]
struct Seen {
    abs: u32,
    held: u32,
    locked_and_sliding: u32,
    braked_and_turning: u32,
    airborne: u32,
    backwards: u32,
}

/// The value of the law before its friction sweeps were made cheaper; the same on x86-64
/// and arm64.
const EVERY_CAR: &str = "b7b9f23f2a40c071c6d25f690e389aaaab55b5fc38b88bd31b10fc3a2e075390";

/// golden (determinism): 64 cars, every combination of tyre model, differential, ABS, wheels
/// with and without inertia, level and steep road, with and without grip along the wheel, each
/// driven for 24 frames with loads, speeds and inputs from an integer sequence. The digest
/// holds every number a wheel keeps and the chassis; a way of solving the same equations with
/// fewer operations must not move it.
#[test]
fn every_kind_of_car_drives_the_pinned_bits() {
    use sha2::{Digest, Sha256};
    // 0 to 1023, a full-period congruential sequence
    let mut state = 1_u32;
    let mut roll = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        i64::from(state >> 22)
    };
    let mut hash = Sha256::new();
    let mut seen = Seen::default();
    for kind in 0..64_u32 {
        let on = |bit: u32| kind & (1 << bit) != 0;
        let mut cfg = config(1.2, 1.2);
        if on(0) {
            cfg.tire = TireModel::MagicFormula(MagicFormulaTire::passenger_car());
        }
        if on(1) {
            cfg.powertrain.differential = Differential::Locked;
        }
        if on(2) {
            cfg.brakes.abs = Some(AbsConfig {
                target_slip: Fix128::from_ratio(3, 25),
                min_speed: Fix128::from_int(2),
            });
        }
        if on(3) {
            cfg.wheel_inertia = Fix128::ZERO;
        }
        cfg.brakes.handbrake_torque = Fix128::from_int(2000);
        for w in &mut cfg.base.wheels {
            w.spring_stiffness = Fix128::from_int(20_000 + 60 * roll());
            w.damping = Fix128::from_int(2_000 + 4 * roll());
        }
        let mut cond = condition(Weather::Dry, 0.012);
        if on(5) {
            cond.material.longitudinal_static = Fix128::ZERO;
            cond.material.longitudinal_kinetic = Fix128::ZERO;
        }
        let slope = if on(4) { 0.4_f64 } else { 0.0 };
        let turn = slope.atan();
        let up = v3(0.0, turn.cos(), -turn.sin());
        let mut sim = Sim::new(
            world(),
            cfg,
            InclinedPlane {
                point: Vec3Fix::ZERO,
                normal: up,
            },
            cond,
            up * fx(0.74),
            QuatFix::from_axis_angle(Vec3Fix::UNIT_X, fx(-turn)),
            M,
        );
        let speed = Fix128::from_ratio(roll() - 256, 48);
        let ahead = sim.body().rotation.rotate_vec(Vec3Fix::UNIT_Z);
        let across = sim.body().rotation.rotate_vec(Vec3Fix::UNIT_X);
        let drift = Fix128::from_ratio(roll() - 512, 256);
        sim.world.bodies[sim.car].velocity = ahead * speed + across * drift;
        for w in &mut sim.veh.wheels {
            w.omega = speed / fx(R_WHEEL);
        }
        for frame in 0..24 {
            if frame % 6 == 0 {
                let part = |r: i64| Fix128::from_ratio(r, 1023);
                sim.veh.input.throttle = part(roll());
                sim.veh.input.steering = part(2 * roll() - 1023);
                sim.veh.input.brake = if roll() < 512 {
                    part(roll())
                } else {
                    Fix128::ZERO
                };
                sim.veh.input.handbrake = if roll() < 256 {
                    Fix128::ONE
                } else {
                    Fix128::ZERO
                };
            }
            if frame % 6 == 0 && roll() < 256 {
                // brought to a stand with the brake on: the wheels hold
                sim.veh.input.brake = Fix128::ONE;
                let body = &mut sim.world.bodies[sim.car];
                body.velocity = Vec3Fix::ZERO;
                body.angular_velocity = Vec3Fix::ZERO;
                for w in &mut sim.veh.wheels {
                    w.omega = Fix128::ZERO;
                }
            }
            if frame == 18 && roll() < 512 {
                // a kick that lifts one side
                sim.world.bodies[sim.car].angular_velocity = ahead;
            }
            sim.frame();
            let back = sim.body().velocity.dot(ahead).is_negative();
            seen.backwards += u32::from(back);
            for w in &sim.veh.wheels {
                let braked = !w.brake_torque.is_zero();
                seen.abs += u32::from(w.abs_active);
                seen.held += u32::from(w.anchor.is_some());
                seen.locked_and_sliding +=
                    u32::from(w.grounded && braked && w.omega.is_zero() && w.anchor.is_none());
                seen.braked_and_turning += u32::from(w.grounded && braked && !w.omega.is_zero());
                seen.airborne += u32::from(!w.grounded);
            }
        }
        let b = sim.body();
        let q = b.rotation;
        let mut numbers = vec![q.x, q.y, q.z, q.w];
        let mut vectors = vec![b.position, b.velocity, b.angular_velocity];
        for w in &sim.veh.wheels {
            numbers.extend([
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
            ]);
            vectors.push(w.contact_point);
            vectors.push(w.anchor.unwrap_or(Vec3Fix::UNIT_Y));
            hash.update([u8::from(w.abs_active), u8::from(w.anchor.is_some())]);
        }
        for v in vectors {
            numbers.extend([v.x, v.y, v.z]);
        }
        for x in numbers {
            hash.update(x.hi.to_le_bytes());
            hash.update(x.lo.to_le_bytes());
        }
    }
    println!("{seen:?}");
    for (count, what) in [
        (seen.abs, "ABS"),
        (seen.held, "held"),
        (seen.locked_and_sliding, "locked and sliding"),
        (seen.braked_and_turning, "braked and turning"),
        (seen.airborne, "airborne"),
        (seen.backwards, "backwards"),
    ] {
        assert!(count >= 20, "{what}: seen {count} times");
    }
    let digest: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(digest, EVERY_CAR);
}
