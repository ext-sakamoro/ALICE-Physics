//! [`DynamicVehicle`] as a participant of a [`crate::PhysicsWorld`]: a car that
//! steers, brakes and leans on the forces of its own tyres.
//!
//! # MODEL: the per-wheel car in the substep loop
//!
//! - **方程式 (equations)**: in every substep of width `h` the law of
//!   [`DynamicVehicle::update`] runs with `dt = h` on a copy of the chassis as it
//!   stands at the head of the substep. It adds up its impulses `J_k` and
//!   their moments; the chassis gets the force `F = Σ J_k / h` and the
//!   torque `τ = Σ r_k × J_k / h` about its centre of mass, `r_k` from there to
//!   the contact point. No tyre, spin or brake law is written here.
//! - **単位 (units)**: SI, as in [`super`]; the engine in rpm, the tyre pressure
//!   in kPa, the water depth in mm.
//! - **保存則 (conservation)**: none of its own. The road is not a body, so the
//!   impulse it takes is not handed to anything.
//! - **適用範囲 (range)**: the limits of [`VehicleParticipantError`] at building
//!   and of the section "Faults" in a substep. The largest product of the law,
//!   three times the load times the slip times the square of the grip, then stays
//!   below `2⁶¹`.
//! - **近似 (approximations)**: the road's condition is fixed while the car drives,
//!   and the air is still. The friction solve stops after 64 sweeps, and a solve
//!   that has not converged by then is not reported (what it leaves is measured
//!   at [`DynamicVehicleParticipant`]). A height field ends at its
//!   edge, where the car falls. Known defect `vehicle locked wheels creep
//!   downhill`: on a dry road (grip 1.0 static, 0.8 kinetic) a car braked while it
//!   rolls down a slope can go on creeping; the steepest slope tried on which it
//!   stops at every step width is 0.2 (rise over run). A car standing with locked
//!   wheels holds on 0.6 and creeps from 0.8 on. On the flat it stops. Wet, snowy
//!   and icy slopes were not measured.
//! - **検証 (validation)**: `tests/analytic_dynamic_vehicle_participant.rs`: the yaw
//!   rate and the turning circle of the bicycle model, ride height and rest,
//!   stopping distance and load transfer, hold and slide on a slope, one substep
//!   against the frame path, snapshot and fork, digest, limits and refusals.
//! - **段 (tiers)**: L0 only.
//!
//! # The road is the car's own
//!
//! The car drives on the [`VehicleRoad`] it was built with, not on the world's
//! static colliders: a participant cannot see those. [`VehicleRoad`] converts from a
//! [`StaticCollider`], so both can start out the same. If the world's collider is
//! removed later, the car still drives on its road, through which other bodies
//! fall.

use super::powertrain::Differential;
use super::scenario::{put_input, put_wheel, Reader};
use super::surface::{
    FlatGround, GroundHit, HeightFieldRoad, InclinedPlane, RoadCondition, RoadSurface, Weather,
};
use super::tire::TireModel;
use super::{
    AbsConfig, AeroConfig, BrakeSystem, DriverInput, DynamicVehicle, DynamicVehicleConfig,
    Environment, WheelDynamicsState,
};
use crate::anisotropic_friction::AnisotropicFriction;
use crate::heightfield::HeightField;
use crate::math::{Fix128, Vec3Fix};
use crate::sdf_collider::WalledFieldRefusal;
use crate::solver::RigidBody;
use crate::static_collider::StaticCollider;
use crate::vehicle::{Fnv, VehicleConfig, WheelConfig};
use crate::world_participant::{
    ObservationSink, Participant, ParticipantFault, ParticipantKind, Port, PortId, StateError,
    SubstepCtx,
};

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

/// Snapshot tag of [`DynamicVehicleParticipant`]: the ASCII code `DVEH`, big
/// endian.
pub const DYNAMIC_VEHICLE_PARTICIPANT_KIND: ParticipantKind =
    ParticipantKind::new(u32::from_be_bytes(*b"DVEH"));

/// Number of values in the field a [`DynamicVehicleParticipant`] reads its driver
/// from ([`crate::world_participant::FieldLayout::Channels`] with this count).
pub const DYNAMIC_VEHICLE_INPUTS: usize = 5;
/// Index of the throttle (`0..=1`) in the input field.
pub const DYNAMIC_VEHICLE_INPUT_THROTTLE: usize = 0;
/// Index of the brake pedal (`0..=1`) in the input field.
pub const DYNAMIC_VEHICLE_INPUT_BRAKE: usize = 1;
/// Index of the handbrake (`0..=1`) in the input field.
pub const DYNAMIC_VEHICLE_INPUT_HANDBRAKE: usize = 2;
/// Index of the steering (`−1..=1`, positive towards the chassis' local `+x`) in the
/// input field.
pub const DYNAMIC_VEHICLE_INPUT_STEERING: usize = 3;
/// Index of the wished gear in the input field: a whole number, 0 the first gear.
pub const DYNAMIC_VEHICLE_INPUT_GEAR: usize = 4;

/// Observation channel: engine speed (rpm).
pub const DYNAMIC_VEHICLE_OBS_ENGINE_RPM: u32 = 0;
/// Observation channel: the current gear (0 = first).
pub const DYNAMIC_VEHICLE_OBS_GEAR: u32 = 1;
/// Observation channel: how many wheels touch the road.
pub const DYNAMIC_VEHICLE_OBS_GROUNDED: u32 = 2;
/// First observation channel of wheel 0.
pub const DYNAMIC_VEHICLE_OBS_WHEELS: u32 = 16;
/// Observation channels per wheel, in this order: grounded (0 or 1), suspension
/// compression (0 to 1), normal load (N), steering angle (rad), spin (rad/s), angle
/// turned (rad), longitudinal and lateral tyre force (N). Wheel `i` starts at
/// `DYNAMIC_VEHICLE_OBS_WHEELS + i · DYNAMIC_VEHICLE_OBS_PER_WHEEL`.
pub const DYNAMIC_VEHICLE_OBS_PER_WHEEL: u32 = 8;

/// The most wheels a [`DynamicVehicleParticipant`] takes.
pub const DYNAMIC_VEHICLE_MAX_WHEELS: usize = 32;

/// Payload layout version.
const STATE_VERSION: u32 = 1;
/// Bytes before the wheels: version, digest, gear, engine speed, four inputs.
const STATE_HEAD: usize = 4 + 8 + 8 + 5 * 16;
/// Bytes of one wheel (`put_wheel`): three flags and nineteen numbers.
const STATE_WHEEL: usize = 3 + 19 * 16;

/// Lengths of the car (m).
const MAX_LENGTH: i64 = 20;
/// Coordinates of the road and of the chassis (m).
const MAX_PLACE: i64 = 1_000_000;
/// Chassis speed (m/s).
const MAX_SPEED: i64 = 1000;
/// Chassis spin (rad/s).
const MAX_SPIN: i64 = 100;
/// Rim speed `|ω| r` (m/s).
const MAX_RIM: i64 = 10_000;
/// The largest speed of a contact point: `MAX_SPEED + MAX_LENGTH · MAX_SPIN`, the
/// arm to the contact being the attachment, the rest length and the radius, each
/// up to `MAX_LENGTH`.
const MAX_CONTACT_SPEED: i64 = MAX_SPEED + 3 * MAX_LENGTH * MAX_SPIN;

/// Why a [`DynamicVehicleParticipant`] was not built, or a road not made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum VehicleParticipantError {
    /// The car has no wheel, or more than [`DYNAMIC_VEHICLE_MAX_WHEELS`], or its
    /// state holds another number of wheels than its configuration.
    WheelCount,
    /// The current gear is past the gear table.
    Gear,
    /// A value outside its limits, by name.
    Limit(&'static str),
    /// The road's normal is not of length 1 (to `2⁻⁴⁰` in its square) or does not
    /// point upwards (`y > 0`).
    RoadNormal,
    /// The height field has fewer than two points on a side, or another number of
    /// heights than its sides say.
    HeightField,
    /// A triangle mesh is no road for this car.
    Mesh,
}

impl core::fmt::Display for VehicleParticipantError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::WheelCount => write!(
                f,
                "the car needs 1 to {DYNAMIC_VEHICLE_MAX_WHEELS} wheels and one state for each"
            ),
            Self::Gear => f.write_str("the current gear is past the gear table"),
            Self::Limit(what) => write!(f, "{what} is outside its limits"),
            Self::RoadNormal => {
                f.write_str("the road's normal must have length 1 and point upwards")
            }
            Self::HeightField => f.write_str(
                "the height field needs two points on each side and one height for each point",
            ),
            Self::Mesh => f.write_str("a triangle mesh cannot be the car's road"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for VehicleParticipantError {}

/// The road a [`DynamicVehicleParticipant`] owns.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum VehicleRoad {
    /// A horizontal plane.
    Flat(FlatGround),
    /// A plane in any direction that faces up.
    Incline(InclinedPlane),
    /// A height field; the car falls where it ends. Like the static collider, it
    /// does not add `origin.y` to the heights.
    HeightField(HeightField),
}

impl RoadSurface for VehicleRoad {
    fn probe(
        &self,
        origin: Vec3Fix,
        dir: Vec3Fix,
        max_dist: Fix128,
    ) -> Result<Option<GroundHit>, WalledFieldRefusal> {
        match self {
            Self::Flat(road) => road.probe(origin, dir, max_dist),
            Self::Incline(road) => road.probe(origin, dir, max_dist),
            Self::HeightField(field) => HeightFieldRoad { field }.probe(origin, dir, max_dist),
        }
    }
}

impl TryFrom<&StaticCollider> for VehicleRoad {
    type Error = VehicleParticipantError;

    /// The road with the surface of a static collider: a plane or a height field.
    ///
    /// # Errors
    ///
    /// [`VehicleParticipantError::Mesh`] for a triangle mesh.
    fn try_from(collider: &StaticCollider) -> Result<Self, Self::Error> {
        match collider {
            StaticCollider::Plane(plane) => Ok(Self::Incline(InclinedPlane {
                point: plane.normal * plane.offset,
                normal: plane.normal,
            })),
            StaticCollider::HeightField(field) => Ok(Self::HeightField(field.clone())),
            StaticCollider::TriMesh(_) => Err(VehicleParticipantError::Mesh),
        }
    }
}

/// `Ok` when `lo ≤ x ≤ hi`.
fn within(
    what: &'static str,
    x: Fix128,
    lo: Fix128,
    hi: i64,
) -> Result<(), VehicleParticipantError> {
    if (lo..=Fix128::from_int(hi)).contains(&x) {
        Ok(())
    } else {
        Err(VehicleParticipantError::Limit(what))
    }
}

/// `Ok` when `0 ≤ x ≤ hi`.
fn up_to(what: &'static str, x: Fix128, hi: i64) -> Result<(), VehicleParticipantError> {
    within(what, x, Fix128::ZERO, hi)
}

/// `Ok` when `|x| ≤ hi`.
fn both_ways(what: &'static str, x: Fix128, hi: i64) -> Result<(), VehicleParticipantError> {
    within(what, x, Fix128::from_int(-hi), hi)
}

/// Whether every component of `v` is within `±hi`.
fn vec_within(v: Vec3Fix, hi: i64) -> bool {
    let hi = Fix128::from_int(hi);
    [v.x, v.y, v.z].iter().all(|c| (-hi..=hi).contains(c))
}

/// Whether `|v| ≤ hi`; the components are compared before anything is squared.
fn length_within(v: Vec3Fix, hi: i64) -> bool {
    vec_within(v, hi) && v.length_squared() <= Fix128::from_int(hi * hi)
}

impl VehicleRoad {
    /// # Errors
    ///
    /// A coordinate or spacing outside its limits, a normal that is not of length 1
    /// or does not face up, a height field without a surface.
    fn check(&self) -> Result<(), VehicleParticipantError> {
        match self {
            Self::Flat(FlatGround { height }) => both_ways("road height", *height, MAX_PLACE),
            Self::Incline(InclinedPlane { point, normal }) => {
                if !vec_within(*point, MAX_PLACE) {
                    return Err(VehicleParticipantError::Limit("road point"));
                }
                // squares only of components that cannot leave the range
                let off = Fix128::from_raw(0, 1 << 24);
                if !vec_within(*normal, 2)
                    || normal.y <= Fix128::ZERO
                    || (normal.length_squared() - Fix128::ONE).abs() > off
                {
                    return Err(VehicleParticipantError::RoadNormal);
                }
                Ok(())
            }
            Self::HeightField(HeightField {
                heights,
                width,
                depth,
                spacing,
                origin,
            }) => {
                let points = u64::from(*width) * u64::from(*depth);
                if *width < 2 || *depth < 2 || u64::try_from(heights.len()) != Ok(points) {
                    return Err(VehicleParticipantError::HeightField);
                }
                within(
                    "road spacing",
                    *spacing,
                    Fix128::from_ratio(1, 100),
                    MAX_PLACE,
                )?;
                if !vec_within(*origin, MAX_PLACE) {
                    return Err(VehicleParticipantError::Limit("road origin"));
                }
                for h in heights {
                    both_ways("road height", *h, MAX_PLACE)?;
                }
                Ok(())
            }
        }
    }

    fn hash(&self, h: &mut Fnv) {
        match self {
            Self::Flat(FlatGround { height }) => {
                h.word(0);
                h.fix(*height);
            }
            Self::Incline(InclinedPlane { point, normal }) => {
                h.word(1);
                h.vec(*point);
                h.vec(*normal);
            }
            Self::HeightField(HeightField {
                heights,
                width,
                depth,
                spacing,
                origin,
            }) => {
                h.word(2);
                h.word(u64::from(*width));
                h.word(u64::from(*depth));
                h.fix(*spacing);
                h.vec(*origin);
                for &y in heights {
                    h.fix(y);
                }
            }
        }
    }
}

fn check_condition(condition: &RoadCondition) -> Result<(), VehicleParticipantError> {
    let RoadCondition {
        material,
        weather,
        rolling_resistance,
    } = condition;
    let AnisotropicFriction {
        longitudinal_static,
        longitudinal_kinetic,
        transverse_static,
        transverse_kinetic,
        slip_threshold_m_s,
    } = material;
    for mu in [
        longitudinal_static,
        longitudinal_kinetic,
        transverse_static,
        transverse_kinetic,
    ] {
        up_to("grip", *mu, 10)?;
    }
    up_to("slip threshold", *slip_threshold_m_s, MAX_SPEED)?;
    if let Weather::Wet { water_depth_mm } = weather {
        up_to("water depth", *water_depth_mm, 1000)?;
    }
    up_to("rolling resistance", *rolling_resistance, 10)
}

fn check_wheel(wheel: &WheelConfig) -> Result<(), VehicleParticipantError> {
    let WheelConfig {
        local_position,
        suspension_rest,
        spring_stiffness,
        damping,
        radius,
        max_steer_angle,
        driven: _,
        has_brake: _,
        progressive_rate,
        bump_damping,
        rebound_damping,
        bump_stop_stiffness,
        bump_stop_threshold,
    } = wheel;
    let short = Fix128::from_ratio(1, 1000);
    if !length_within(*local_position, MAX_LENGTH) {
        return Err(VehicleParticipantError::Limit("wheel position"));
    }
    within("suspension length", *suspension_rest, short, MAX_LENGTH)?;
    within("wheel radius", *radius, short, MAX_LENGTH)?;
    up_to("spring stiffness", *spring_stiffness, 10_000_000)?;
    up_to("progressive rate", *progressive_rate, 10)?;
    up_to("bump stop stiffness", *bump_stop_stiffness, 100_000_000)?;
    up_to("bump stop threshold", *bump_stop_threshold, 1)?;
    for c in [damping, bump_damping, rebound_damping] {
        up_to("damping", *c, 1_000_000)?;
    }
    // below a right angle, where the tangent of Ackermann steering ends
    let steer = Fix128::from_ratio(3, 2);
    if !(-steer..=steer).contains(max_steer_angle) {
        return Err(VehicleParticipantError::Limit("steering angle"));
    }
    Ok(())
}

fn check_tire(tire: &TireModel) -> Result<(), VehicleParticipantError> {
    match tire {
        TireModel::Brush(t) => {
            for c in [t.longitudinal_stiffness(), t.cornering_stiffness()] {
                up_to("tyre stiffness", c, 10_000_000)?;
            }
        }
        // C and the upper limit of E are checked where the tyre is built
        TireModel::MagicFormula(t) => {
            for b in [t.b_x(), t.b_y()] {
                up_to("tyre factor B", b, 1000)?;
            }
            for e in [t.e_x(), t.e_y()] {
                within("tyre factor E", e, Fix128::from_int(-100), 1)?;
            }
        }
    }
    Ok(())
}

fn check_powertrain(config: &DynamicVehicleConfig) -> Result<(), VehicleParticipantError> {
    let p = &config.powertrain;
    if p.current_gear > 0 && p.current_gear >= p.gear_ratios.len() {
        return Err(VehicleParticipantError::Gear);
    }
    let mut last = Fix128::ZERO;
    for &(rpm, torque) in &p.curve.points {
        within("torque curve speed", rpm, last, 1_000_000)?;
        last = rpm;
        both_ways("engine torque", torque, 1_000_000)?;
    }
    up_to("engine speed limit", p.max_rpm, 1_000_000)?;
    if !(Fix128::ZERO..=p.max_rpm).contains(&p.idle_rpm) {
        return Err(VehicleParticipantError::Limit("idle speed"));
    }
    up_to("engine braking", p.engine_brake_per_rpm, 10)?;
    both_ways("final drive", p.final_drive, 100)?;
    // the fastest rim the engine can reach before the limiter cuts: on an open
    // differential one wheel may carry the speed of all
    let driven = || config.base.wheels.iter().filter(|w| w.driven);
    let share = match p.differential {
        Differential::Open => driven().count(),
        Differential::Locked => 1,
    };
    let radius = driven().fold(Fix128::ZERO, |r, w| r.max(w.radius));
    let top =
        p.max_rpm * Fix128::PI * radius * Fix128::from_int(share as i64) / Fix128::from_int(30);
    for &gear in &p.gear_ratios {
        both_ways("gear ratio", gear, 100)?;
        let ratio = (gear * p.final_drive).abs();
        up_to("gear ratio", ratio, 100)?;
        if !gear.is_zero() && top > ratio * Fix128::from_int(MAX_RIM) {
            return Err(VehicleParticipantError::Limit(
                "wheel speed at the engine's limit",
            ));
        }
    }
    Ok(())
}

/// # Errors
///
/// The first value outside its limits, by name.
fn check_vehicle(vehicle: &DynamicVehicle) -> Result<(), VehicleParticipantError> {
    let c = &vehicle.config;
    let n = c.base.wheels.len();
    if n == 0 || n > DYNAMIC_VEHICLE_MAX_WHEELS || vehicle.wheels.len() != n {
        return Err(VehicleParticipantError::WheelCount);
    }
    for wheel in &c.base.wheels {
        check_wheel(wheel)?;
    }
    up_to(
        "anti-roll stiffness",
        c.base.anti_roll_stiffness,
        10_000_000,
    )?;
    // The spin of a wheel without inertia is a quotient of the torques and the tyre's
    // slope: in the air, or on a tyre without a slope, it has no bound.
    within(
        "wheel inertia",
        c.wheel_inertia,
        Fix128::from_ratio(1, 1000),
        1_000_000,
    )?;
    check_tire(&c.tire)?;
    up_to("tyre pressure", c.tyre_pressure_kpa, 1_000_000)?;
    let BrakeSystem {
        max_torque_front,
        max_torque_rear,
        handbrake_torque,
        abs,
    } = c.brakes;
    for t in [max_torque_front, max_torque_rear, handbrake_torque] {
        up_to("brake torque", t, 1_000_000)?;
    }
    if let Some(AbsConfig {
        target_slip,
        min_speed,
    }) = abs
    {
        up_to("target slip", target_slip, 1)?;
        up_to("ABS speed", min_speed, MAX_SPEED)?;
    }
    let AeroConfig {
        air_density,
        drag_area,
        lift_area,
    } = c.aero;
    up_to("air density", air_density, 1000)?;
    up_to("drag area", drag_area, 1000)?;
    both_ways("lift area", lift_area, 1000)?;
    within(
        "slip velocity floor",
        c.slip_velocity_floor,
        Fix128::from_ratio(1, 100),
        MAX_SPEED,
    )?;
    check_powertrain(c)?;
    if !input_in_range(&vehicle.input) {
        return Err(VehicleParticipantError::Limit("driver input"));
    }
    if !wheels_in_range(&vehicle.wheels, &c.base) {
        return Err(VehicleParticipantError::Limit("wheel state"));
    }
    Ok(())
}

fn input_in_range(input: &DriverInput) -> bool {
    let (zero, one) = (Fix128::ZERO, Fix128::ONE);
    [input.throttle, input.brake, input.handbrake]
        .iter()
        .all(|x| (zero..=one).contains(x))
        && (-one..=one).contains(&input.steering)
}

/// Whether every rim is within [`MAX_RIM`] and every anchor on the ground a car
/// can stand on.
fn wheels_in_range(wheels: &[WheelDynamicsState], base: &VehicleConfig) -> bool {
    let rim = Fix128::from_int(MAX_RIM);
    // the radius is 1 mm or more, so a spin past this is past the rim limit
    // for every radius, and below it the product cannot leave the range
    let spin = Fix128::from_int(MAX_RIM * 1000);
    wheels.iter().zip(&base.wheels).all(|(w, c)| {
        (-spin..=spin).contains(&w.omega)
            && (-rim..=rim).contains(&(w.omega * c.radius))
            && w.anchor
                .is_none_or(|a| vec_within(a, MAX_PLACE + 3 * MAX_LENGTH))
    })
}

/// The largest values of one car, from which a substep's largest products follow.
#[derive(Clone, Copy, Debug)]
struct Largest {
    /// Load on one wheel (N).
    load: Fix128,
    /// Grip coefficient.
    grip: Fix128,
    /// Slope of the tyre force over the slip (N).
    slope: Fix128,
    /// Wheel radius (m).
    radius: Fix128,
    /// Drive torque on the axle (N m).
    torque: Fix128,
}

impl Largest {
    /// Every factor is within the limits checked before, so nothing here can leave
    /// the range: the load stays below 6·10⁹ N, the torque below 10¹⁶ N m.
    fn of(config: &DynamicVehicleConfig, condition: &RoadCondition) -> Self {
        let speed = Fix128::from_int(MAX_CONTACT_SPEED);
        let (mut load, mut radius) = (Fix128::ZERO, Fix128::ZERO);
        let mut thinnest = Fix128::from_int(MAX_LENGTH);
        for w in &config.base.wheels {
            let damping = w.damping.max(w.bump_damping).max(w.rebound_damping);
            load = load.max(
                w.spring_stiffness * (Fix128::ONE + w.progressive_rate)
                    + w.bump_stop_stiffness
                    + damping * speed,
            );
            radius = radius.max(w.radius);
            thinnest = thinnest.min(w.radius);
        }
        let load = load + config.base.anti_roll_stiffness;
        let m = &condition.material;
        let grip = m
            .longitudinal_static
            .max(m.longitudinal_kinetic)
            .max(m.transverse_static)
            .max(m.transverse_kinetic);
        let slope = match &config.tire {
            TireModel::Brush(t) => t.longitudinal_stiffness().max(t.cornering_stiffness()),
            TireModel::MagicFormula(t) => (t.b_x() * t.c_x()).max(t.b_y() * t.c_y()) * grip * load,
        };
        let p = &config.powertrain;
        let ratio = p
            .gear_ratios
            .iter()
            .fold(Fix128::ZERO, |m, &g| m.max((g * p.final_drive).abs()));
        let curve = p
            .curve
            .points
            .iter()
            .fold(Fix128::ZERO, |m, &(_, t)| m.max(t.abs()));
        // rpm of the engine turned by the fastest rim: 60 / 2π < 10
        let rpm = Fix128::from_int(10 * MAX_RIM) / thinnest * ratio;
        let torque = (curve + p.engine_brake_per_rpm * rpm.max(p.idle_rpm)) * ratio;
        Self {
            load,
            grip,
            slope,
            radius,
            torque,
        }
    }

    /// Whether the largest products of the tyre law stay below `2⁶¹` in a substep of
    /// width `h`. Inside the friction solve a wheel can turn faster than the rim
    /// limit, by what the engine and the road give it in one substep.
    fn fits(&self, config: &DynamicVehicleConfig, h: Fix128) -> bool {
        let products = || {
            let one = Fix128::ONE;
            let (r, inertia) = (self.radius, config.wheel_inertia);
            let floor = config.slip_velocity_floor;
            let road = self.grip.checked_mul(self.load)?.checked_mul(r)?;
            let gained = self
                .torque
                .checked_add(road)?
                .checked_mul(h)?
                .checked_mul(r)?
                .checked_div(inertia)?;
            let slip = Fix128::from_int(MAX_RIM + MAX_CONTACT_SPEED)
                .checked_add(gained)?
                .checked_div(floor)?
                .checked_add(one)?;
            // the brush tyre's `3 F (1 + κ) μ_x μ_y`
            let brush = Fix128::from_int(3)
                .checked_mul(self.load)?
                .checked_mul(slip)?
                .checked_mul(self.grip.max(one))?
                .checked_mul(self.grip.max(one))?;
            // the linear range's `C κ`
            let linear = self.slope.checked_mul(slip)?;
            // the Newton step's `c h (1/m + r²/I) / v`
            let give = r.checked_mul(r)?.checked_div(inertia)?.checked_add(one)?;
            let newton = self
                .slope
                .checked_mul(h)?
                .checked_mul(give)?
                .checked_div(floor)?;
            Some(brush.max(linear).max(newton))
        };
        products().is_some_and(|p| p <= Fix128::from_int(1 << 61))
    }
}

/// Whether the law can run on this chassis (see "Faults").
pub(crate) fn chassis_in_range(body: &RigidBody) -> bool {
    let inertia = Fix128::ZERO..=Fix128::from_int(1000);
    (Fix128::from_ratio(1, 1_000_000)..=Fix128::ONE).contains(&body.inv_mass)
        && [body.inv_inertia.x, body.inv_inertia.y, body.inv_inertia.z]
            .iter()
            .all(|i| inertia.contains(i))
        && vec_within(body.position, MAX_PLACE)
        && length_within(body.velocity, MAX_SPEED)
        && length_within(body.angular_velocity, MAX_SPIN)
}

fn digest_of(
    config: &DynamicVehicleConfig,
    road: &VehicleRoad,
    condition: &RoadCondition,
    chassis: u64,
    inputs: Option<PortId>,
) -> u64 {
    let mut h = Fnv::new();
    road.hash(&mut h);
    hash_condition(&mut h, condition);
    let DynamicVehicleConfig {
        base,
        wheel_inertia,
        tire,
        tyre_pressure_kpa,
        brakes,
        powertrain,
        aero,
        ackermann,
        slip_velocity_floor,
    } = config;
    h.word(base.wheels.len() as u64);
    for w in &base.wheels {
        h.vec(w.local_position);
        for x in [
            w.suspension_rest,
            w.spring_stiffness,
            w.damping,
            w.radius,
            w.max_steer_angle,
            w.progressive_rate,
            w.bump_damping,
            w.rebound_damping,
            w.bump_stop_stiffness,
            w.bump_stop_threshold,
        ] {
            h.fix(x);
        }
        h.word(u64::from(w.driven) | (u64::from(w.has_brake) << 1));
    }
    h.fix(base.anti_roll_stiffness);
    match tire {
        TireModel::Brush(t) => {
            h.word(0);
            h.fix(t.longitudinal_stiffness());
            h.fix(t.cornering_stiffness());
        }
        TireModel::MagicFormula(t) => {
            h.word(1);
            for x in [t.b_x(), t.c_x(), t.e_x(), t.b_y(), t.c_y(), t.e_y()] {
                h.fix(x);
            }
        }
    }
    let BrakeSystem {
        max_torque_front,
        max_torque_rear,
        handbrake_torque,
        abs,
    } = brakes;
    let AeroConfig {
        air_density,
        drag_area,
        lift_area,
    } = aero;
    for x in [
        wheel_inertia,
        tyre_pressure_kpa,
        slip_velocity_floor,
        max_torque_front,
        max_torque_rear,
        handbrake_torque,
        air_density,
        drag_area,
        lift_area,
    ] {
        h.fix(*x);
    }
    h.word(u64::from(*ackermann) | (u64::from(abs.is_some()) << 1));
    if let Some(AbsConfig {
        target_slip,
        min_speed,
    }) = abs
    {
        h.fix(*target_slip);
        h.fix(*min_speed);
    }
    h.word(powertrain.curve.points.len() as u64);
    for &(rpm, torque) in &powertrain.curve.points {
        h.fix(rpm);
        h.fix(torque);
    }
    h.word(powertrain.gear_ratios.len() as u64);
    for &g in &powertrain.gear_ratios {
        h.fix(g);
    }
    for x in [
        powertrain.idle_rpm,
        powertrain.max_rpm,
        powertrain.engine_brake_per_rpm,
        powertrain.final_drive,
    ] {
        h.fix(x);
    }
    h.word(match powertrain.differential {
        Differential::Open => 0,
        Differential::Locked => 1,
    });
    h.word(chassis);
    h.word(inputs.map_or(u64::MAX, |p| u64::from(p.get())));
    h.0
}

fn hash_condition(h: &mut Fnv, condition: &RoadCondition) {
    let m = &condition.material;
    for x in [
        m.longitudinal_static,
        m.longitudinal_kinetic,
        m.transverse_static,
        m.transverse_kinetic,
        m.slip_threshold_m_s,
        condition.rolling_resistance,
    ] {
        h.fix(x);
    }
    match condition.weather {
        Weather::Dry => h.word(0),
        Weather::Wet { water_depth_mm } => {
            h.word(1);
            h.fix(water_depth_mm);
        }
        Weather::Snow => h.word(2),
        Weather::Ice => h.word(3),
    }
}

/// A [`DynamicVehicle`] driving one body of a [`crate::PhysicsWorld`],
/// on a road of its own.
///
/// The tyre forces act at the contact points, so steering turns the car, braking
/// loads the front axle and a slope can slide it away. They are staged in
/// every substep, like gravity, so a standing car rests.
///
/// # Inputs as world state
///
/// With [`Self::with_inputs`] the driver is a world field declared
/// [`crate::world_participant::FieldLayout::Channels`] `{ count: DYNAMIC_VEHICLE_INPUTS }`,
/// read committed in every substep: throttle, brake and handbrake in `0..=1`,
/// steering in `−1..=1` and the wished gear, a whole number inside the gear table (0
/// for a car without one). The caller writes it between steps. Snapshots carry it,
/// and a drive replays bit for bit. Without a field the car keeps the inputs and the
/// gear it was built with.
///
/// # Faults
///
/// [`ParticipantFault::InvalidState`]: no body with the chassis' id (it was removed), or an input field
/// of another length. [`ParticipantFault::OutOfRange`]: an input outside its range; a
/// substep outside 10⁻⁶ to 1 s; a chassis outside 1 to 10⁶ kg, with an inverse
/// inertia above 1000 /(kg m²), further than 10⁶ m from the origin on an axis,
/// faster than 1000 m/s or turning faster than 100 rad/s; a wheel whose rim would
/// pass 10⁴ m/s; a car so stiff and light-wheeled that a product of its tyre law could
/// leave the range in a substep of this width. In every case nothing is staged and the
/// participant is unchanged. A static chassis gets no force and the car's state stays
/// as it is.
///
/// # Wheels need inertia
///
/// A wheel inertia under 0.001 kg m² is refused, though [`DynamicVehicle`] takes 0 for
/// a wheel that follows its torques at once. Such a wheel in the air, or on a tyre
/// without stiffness, has no speed at which it settles, and no limit on its rim could
/// be kept.
///
/// # A parked car
///
/// The car holds its weight by a staged force in every substep, so its body never
/// falls asleep and a parked car goes on taking time in every step.
///
/// # How many cars fit
///
/// Through the WebAssembly bindings the residents of a world share one budget of 65,536
/// units a step. A wheel counts 1670 a substep on a plane, 1970 and 2 more for each step
/// of its ray on a height field. One car of four wheels on a plane therefore fits with up
/// to 9 substeps, two with up to 4, nine with 1. The weight is the measured median of the
/// dearest manoeuvre (a bend at full throttle, 199 µs a wheel and substep on an x86-64
/// server). Most of it is the friction solve: cars of four and eight wheels took 37 and 40
/// sweeps there on average, 57 and 48 in a turn with the handbrake, which often ran to the
/// ceiling of 64, and 8 when coasting. From Rust there is no such limit.
///
/// # What the friction solve leaves
///
/// Ten manoeuvres of 240 steps, cars of four and eight wheels, 8 substeps: 2,070 solves
/// ended at the ceiling of 64 sweeps, and each was run on until no impulse changed by
/// more than `1e-12` N s, which took at most 626 sweeps. Against that answer the largest
/// difference of an impulse, as a share of what the wheel can hold at rest, was 6.6e-5
/// with four wheels and 8.7e-2 with eight (0.64 N s); 95 of 100 stayed below 2.2e-5 and
/// 2.4e-4 in every manoeuvre. The body's velocity differed by at most 2.0e-7 m/s with four
/// wheels and 3.3e-4 m/s with eight. Other cars and roads were not measured.
///
/// # Snapshot payload
///
/// Little endian: `version: u32` (1), `digest: u64`, the gear (`u64`), the engine
/// speed, throttle, brake, handbrake and steering (`Fix128` each, `hi: i64`,
/// `lo: u64`), then every field of each wheel as a [`super::scenario::Recording`]
/// writes it. The digest is FNV-1a 64 over the road with every height, its
/// condition, the configuration without the gear of the moment, the chassis' id and
/// the input field. The engine, gears, brake force, drag, downforce and ground
/// height of `config.base` belong to the older model, are not read and are not in it.
/// [`Participant::check_state`] refuses a payload of another length, version or
/// digest, a gear past the table, a flag byte other than 0 or 1, an absent anchor
/// whose bytes are not 0, and an input, wheel speed or anchor outside the limits.
#[derive(Clone, Debug)]
pub struct DynamicVehicleParticipant {
    vehicle: DynamicVehicle,
    /// Stable id of the chassis body.
    chassis: u64,
    road: VehicleRoad,
    condition: RoadCondition,
    inputs: Option<PortId>,
    ports: Vec<Port>,
    digest: u64,
    largest: Largest,
    /// The wheels at the head of the substep, to put back on a fault.
    before: Vec<WheelDynamicsState>,
}

impl DynamicVehicleParticipant {
    /// The participant driving the body with the stable id `chassis`
    /// ([`crate::PhysicsWorld::body_stable_id`]) with `vehicle` on `road`, whose
    /// surface is in the state `condition` throughout. The id, unlike the index, stays
    /// with the body when another one is removed.
    ///
    /// # Errors
    ///
    /// [`VehicleParticipantError`]: no wheels or too many, a gear past the table, a
    /// road without a surface or facing down, a value outside its limits.
    pub fn try_new(
        vehicle: DynamicVehicle,
        chassis: u64,
        road: VehicleRoad,
        condition: RoadCondition,
    ) -> Result<Self, VehicleParticipantError> {
        road.check()?;
        check_condition(&condition)?;
        check_vehicle(&vehicle)?;
        let digest = digest_of(&vehicle.config, &road, &condition, chassis, None);
        let largest = Largest::of(&vehicle.config, &condition);
        let before = vehicle.wheels.clone();
        Ok(Self {
            vehicle,
            chassis,
            road,
            condition,
            inputs: None,
            ports: Vec::new(),
            digest,
            largest,
            before,
        })
    }

    /// Read the driver from the world field `field`, declared
    /// [`crate::world_participant::FieldLayout::Channels`]
    /// `{ count: DYNAMIC_VEHICLE_INPUTS }` before this participant is registered.
    #[must_use]
    pub fn with_inputs(mut self, field: PortId) -> Self {
        self.inputs = Some(field);
        self.ports = vec![Port::reads_committed(field)];
        self.digest = digest_of(
            &self.vehicle.config,
            &self.road,
            &self.condition,
            self.chassis,
            Some(field),
        );
        self
    }

    /// The car and its state.
    #[must_use]
    pub fn vehicle(&self) -> &DynamicVehicle {
        &self.vehicle
    }

    /// The road the car drives on.
    #[must_use]
    pub fn road(&self) -> &VehicleRoad {
        &self.road
    }

    /// Stable id of the body it drives.
    #[cfg(any(feature = "wasm", test))]
    pub(crate) fn chassis(&self) -> u64 {
        self.chassis
    }

    /// Whether no product of the tyre law can leave the range in a substep of `h` or a
    /// shorter one.
    #[cfg(any(feature = "wasm", test))]
    pub(crate) fn fits(&self, h: Fix128) -> bool {
        self.largest.fits(&self.vehicle.config, h)
    }

    /// The most steps along a height field all wheels together march in one substep; 0
    /// on a plane. `None` when the number does not fit.
    #[cfg(any(feature = "wasm", test))]
    pub(crate) fn probe_steps(&self) -> Option<usize> {
        let VehicleRoad::HeightField(field) = &self.road else {
            return Some(0);
        };
        let across = 4 * (u64::from(field.width) + u64::from(field.depth));
        let wheels = &self.vehicle.config.base.wheels;
        wheels.iter().try_fold(0_usize, |sum, w| {
            // lengths up to 40 m over a spacing of 1 cm or more
            let ray = (w.suspension_rest + w.radius) * Fix128::from_int(4) / field.spacing;
            let steps = u64::try_from(ray.hi).ok()?.checked_add(1)?.min(across);
            sum.checked_add(usize::try_from(steps).ok()?)
        })
    }

    /// The driver and the gear for this substep, checked.
    fn driver(&self, ctx: &SubstepCtx<'_>) -> Result<(DriverInput, usize), ParticipantFault> {
        let Some(id) = self.inputs else {
            let gear = self.vehicle.config.powertrain.current_gear;
            return Ok((self.vehicle.input, gear));
        };
        let values = ctx.field(id).map_err(|_| ParticipantFault::InvalidState)?;
        if values.len() != DYNAMIC_VEHICLE_INPUTS {
            return Err(ParticipantFault::InvalidState);
        }
        let input = DriverInput {
            throttle: values[DYNAMIC_VEHICLE_INPUT_THROTTLE],
            brake: values[DYNAMIC_VEHICLE_INPUT_BRAKE],
            handbrake: values[DYNAMIC_VEHICLE_INPUT_HANDBRAKE],
            steering: values[DYNAMIC_VEHICLE_INPUT_STEERING],
        };
        let wished = values[DYNAMIC_VEHICLE_INPUT_GEAR];
        let gear = usize::try_from(wished.hi)
            .ok()
            .filter(|&g| wished.lo == 0 && self.gear_exists(g));
        match gear {
            Some(gear) if input_in_range(&input) => Ok((input, gear)),
            _ => Err(ParticipantFault::OutOfRange),
        }
    }

    fn gear_exists(&self, gear: usize) -> bool {
        gear < self.vehicle.config.powertrain.gear_ratios.len().max(1)
    }

    /// The state in `bytes`, or why it is refused.
    fn decode(
        &self,
        bytes: &[u8],
    ) -> Result<(usize, Fix128, DriverInput, Vec<WheelDynamicsState>), StateError> {
        let n = self.vehicle.config.base.wheels.len();
        let expected = STATE_HEAD + STATE_WHEEL * n;
        if bytes.len() != expected {
            return Err(StateError::Length {
                expected,
                found: bytes.len(),
            });
        }
        let invalid = |_| StateError::InvalidValue;
        let mut r = Reader { bytes, pos: 0 };
        let version = r.u32().map_err(invalid)?;
        let digest = r.u64().map_err(invalid)?;
        let gear = usize::try_from(r.u64().map_err(invalid)?)
            .ok()
            .filter(|&g| self.gear_exists(g))
            .ok_or(StateError::InvalidValue)?;
        let engine_rpm = r.fix().map_err(invalid)?;
        let input = r.input().map_err(invalid)?;
        let mut wheels = Vec::with_capacity(n);
        for _ in 0..n {
            wheels.push(r.wheel().map_err(invalid)?);
        }
        if version != STATE_VERSION
            || digest != self.digest
            || !input_in_range(&input)
            || !wheels_in_range(&wheels, &self.vehicle.config.base)
        {
            return Err(StateError::InvalidValue);
        }
        // the one form this state is written in: an absent anchor holds zeros
        let mut again = Vec::with_capacity(STATE_WHEEL * n);
        for w in &wheels {
            put_wheel(&mut again, w);
        }
        if again != bytes[STATE_HEAD..] {
            return Err(StateError::InvalidValue);
        }
        Ok((gear, engine_rpm, input, wheels))
    }
}

impl Participant for DynamicVehicleParticipant {
    fn kind(&self) -> ParticipantKind {
        DYNAMIC_VEHICLE_PARTICIPANT_KIND
    }

    fn ports(&self) -> &[Port] {
        &self.ports
    }

    fn substep(&mut self, ctx: &mut SubstepCtx<'_>, h: Fix128) -> Result<(), ParticipantFault> {
        let (input, gear) = self.driver(ctx)?;
        let chassis = ctx
            .body_index_of(self.chassis)
            .ok_or(ParticipantFault::InvalidState)?;
        let mut body = *ctx
            .bodies()
            .get(chassis)
            .ok_or(ParticipantFault::InvalidState)?;
        if body.is_static() {
            return Ok(());
        }
        if !(Fix128::from_ratio(1, 1_000_000)..=Fix128::ONE).contains(&h)
            || !chassis_in_range(&body)
            || !self.largest.fits(&self.vehicle.config, h)
        {
            return Err(ParticipantFault::OutOfRange);
        }
        let ground = self
            .vehicle
            .probe_ground(&body, &self.road, h)
            .map_err(|_| ParticipantFault::Walled)?;
        let Some(ground) = ground else {
            return Ok(());
        };
        self.before.clear();
        self.before.extend_from_slice(&self.vehicle.wheels);
        let old = (
            self.vehicle.input,
            self.vehicle.config.powertrain.current_gear,
            self.vehicle.engine_rpm,
        );
        self.vehicle.input = input;
        self.vehicle.config.powertrain.current_gear = gear;
        let env = Environment {
            condition: &self.condition,
            wind: None,
            time: Fix128::ZERO,
        };
        let sum = self.vehicle.apply_ground(&mut body, ground, &env, h);
        let staged = if wheels_in_range(&self.vehicle.wheels, &self.vehicle.config.base) {
            ctx.add_force(chassis, sum.linear / h)
                .and_then(|()| ctx.add_torque(chassis, sum.angular / h))
                .map_err(|_| ParticipantFault::InvalidState)
        } else {
            Err(ParticipantFault::OutOfRange)
        };
        if staged.is_err() {
            self.vehicle.wheels.copy_from_slice(&self.before);
            (
                self.vehicle.input,
                self.vehicle.config.powertrain.current_gear,
                self.vehicle.engine_rpm,
            ) = old;
        }
        staged
    }

    fn observe(&self, out: &mut ObservationSink) {
        let v = &self.vehicle;
        let count = |n: usize| Fix128::from_int(n as i64);
        out.push(DYNAMIC_VEHICLE_OBS_ENGINE_RPM, v.engine_rpm);
        out.push(
            DYNAMIC_VEHICLE_OBS_GEAR,
            count(v.config.powertrain.current_gear),
        );
        out.push(DYNAMIC_VEHICLE_OBS_GROUNDED, count(v.grounded_wheels()));
        let mut channel = DYNAMIC_VEHICLE_OBS_WHEELS;
        for w in &v.wheels {
            for x in [
                count(usize::from(w.grounded)),
                w.compression,
                w.normal_load,
                w.steer_angle,
                w.omega,
                w.spin_angle,
                w.longitudinal_force,
                w.lateral_force,
            ] {
                out.push(channel, x);
                channel += 1;
            }
        }
    }

    fn write_state(&self, out: &mut Vec<u8>) {
        let v = &self.vehicle;
        out.extend_from_slice(&STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.digest.to_le_bytes());
        out.extend_from_slice(&(v.config.powertrain.current_gear as u64).to_le_bytes());
        out.extend_from_slice(&v.engine_rpm.hi.to_le_bytes());
        out.extend_from_slice(&v.engine_rpm.lo.to_le_bytes());
        put_input(out, &v.input);
        for w in &v.wheels {
            put_wheel(out, w);
        }
    }

    fn check_state(&self, bytes: &[u8]) -> Result<(), StateError> {
        self.decode(bytes).map(|_| ())
    }

    fn read_state(&mut self, bytes: &[u8]) {
        if let Ok((gear, engine_rpm, input, wheels)) = self.decode(bytes) {
            self.vehicle.config.powertrain.current_gear = gear;
            self.vehicle.engine_rpm = engine_rpm;
            self.vehicle.input = input;
            self.vehicle.wheels = wheels;
        }
    }
}

// The resident's oracles compile as lib tests too, so its lines count in the `--lib` coverage
// (the same file runs as the integration test `analytic_dynamic_vehicle_participant`).
#[cfg(test)]
#[path = "../../tests/analytic_dynamic_vehicle_participant.rs"]
mod analytic_dynamic_vehicle_participant_oracle;
