//! Argument checking shared by the C ABI, WebAssembly and Python bindings.
//!
//! The bindings take plain `f64` / `u32` arguments from a host that cannot
//! see Rust's types. Every check lives here once, so the three bindings agree
//! on what they accept: a non-finite or non-positive size, an out-of-range
//! body id or index, a joint between a body and itself, or a malformed mesh
//! is refused (`None` / `false`) instead of reaching a `PhysicsWorld` method
//! that would panic (`add_joint`) or quietly store an unusable value.

#[cfg(any(feature = "wasm", test))]
use crate::atom_box::{
    AtomBoxConfig, AtomBoxParticipant, AtomHeatError, ATOM_BOX_MAX_ATOMS, ATOM_BOX_MIN_ATOMS,
    ATOM_BOX_PARTICIPANT_KIND,
};
#[cfg(any(feature = "wasm", test))]
use crate::bimetal_strip::{
    BimetalStripConfig, BimetalStripError, BimetalStripParticipant, StripLayer, StripPoint,
    StripWarmError, BIMETAL_STRIP_MAX_ELEMENTS, BIMETAL_STRIP_MIN_ELEMENTS,
    BIMETAL_STRIP_PARTICIPANT_KIND,
};
#[cfg(feature = "std")]
use crate::buoyancy_zone::{BuoyancyZone, BuoyancyZoneParticipant, ZoneShape};
#[cfg(any(feature = "wasm", test))]
use crate::coupling_medium::{DragMedium, DragOvershoot, DRAG_MEDIUM_KIND};
use crate::electromagnetic::MagneticResponse;
#[cfg(any(feature = "wasm", test))]
use crate::euler_fv::Primitive;
#[cfg(any(feature = "wasm", test))]
use crate::fluid::{Fluid, FluidConfig};
#[cfg(any(feature = "wasm", test))]
use crate::fluid_participant::{FluidParticipant, FLUID_PARTICIPANT_KIND};
use crate::force::{ForceField, ForceFieldInstance};
#[cfg(any(feature = "wasm", test))]
use crate::gas_tube::{
    GasPulseError, GasTubeConfig, GasTubeParticipant, GAS_TUBE_MIN_CELLS, GAS_TUBE_PARTICIPANT_KIND,
};
use crate::heightfield::HeightField;
use crate::joint::Joint;
use crate::material::{MaterialId, PhysicsMaterial};
use crate::math::{Fix128, QuatFix, Vec3Fix};
#[cfg(any(feature = "wasm", test))]
use crate::melting_box::{
    HeatProperties, MeltWarmError, MeltingBoxConfig, MeltingBoxError, MeltingBoxParticipant,
    MELTING_BOX_MAX_CELLS, MELTING_BOX_MIN_CELLS, MELTING_BOX_PARTICIPANT_KIND,
};
#[cfg(any(feature = "wasm", test))]
use crate::nbody::{
    DirectSum, NBodyMember, NBodyParticipant, NBODY_OBS_POTENTIAL, NBODY_PARTICIPANT_KIND,
};
use crate::plane_collider::PlaneCollider;
#[cfg(any(feature = "wasm", test))]
use crate::river_land::{
    LandChangeError, RiverLandConfig, RiverLandError, RiverLandParticipant, RIVER_LAND_MAX_CELLS,
    RIVER_LAND_PARTICIPANT_KIND,
};
use crate::rope::Rope;
use crate::rope_participant::{RopeAnchor, RopeParticipant, ROPE_PARTICIPANT_KIND};
#[cfg(any(feature = "wasm", test))]
use crate::sdf_collider::{ClosureSdf, SdfCollider};
use crate::shape::Shape;
use crate::shape_raycast::{RayFilter, RayTarget};
#[cfg(any(feature = "wasm", test))]
use crate::smoke_plume::{
    from_quanta, CellBox, SmokeConfig, SmokePlume, SmokeSource, SourceKind, HEAT_QUANTUM_BITS,
    MAX_CELL_QUANTA, SMOKE_PLUME_PARTICIPANT_KIND, SOOT_QUANTUM_BITS,
};
#[cfg(any(feature = "wasm", test))]
use crate::soft_block::{
    Layout, SoftBlockConfig, SoftBlockParticipant, SOFT_BLOCK_MAX_SIDE, SOFT_BLOCK_PARTICIPANT_KIND,
};
#[cfg(any(feature = "wasm", test))]
use crate::solver::BodyType;
use crate::solver::PhysicsWorld;
#[cfg(any(feature = "wasm", test))]
use crate::split_block::{
    looks_paid, reads_paid, SplitBend, SplitBlockConfig, SplitBlockError, SplitBlockParticipant,
    SplitRefusal, SPLIT_BLOCK_PARTICIPANT_KIND,
};
use crate::static_collider::StaticCollider;
use crate::trimesh::TriMesh;
#[cfg(any(feature = "wasm", test))]
use crate::vehicle::{EngineConfig, WheelConfig};
#[cfg(any(feature = "wasm", test))]
use crate::vehicle_dynamics::participant::{
    chassis_in_range, DynamicVehicleParticipant, VehicleRoad, DYNAMIC_VEHICLE_INPUTS,
    DYNAMIC_VEHICLE_INPUT_BRAKE, DYNAMIC_VEHICLE_INPUT_GEAR, DYNAMIC_VEHICLE_INPUT_HANDBRAKE,
    DYNAMIC_VEHICLE_INPUT_STEERING, DYNAMIC_VEHICLE_INPUT_THROTTLE, DYNAMIC_VEHICLE_MAX_WHEELS,
    DYNAMIC_VEHICLE_PARTICIPANT_KIND,
};
#[cfg(any(feature = "wasm", test))]
use crate::vehicle_dynamics::powertrain::Powertrain;
#[cfg(any(feature = "wasm", test))]
use crate::vehicle_dynamics::surface::{RoadCondition, Weather};
#[cfg(any(feature = "wasm", test))]
use crate::vehicle_dynamics::tire::{BrushTire, TireModel};
#[cfg(any(feature = "wasm", test))]
use crate::vehicle_dynamics::{DynamicVehicle, DynamicVehicleConfig};
#[cfg(any(feature = "wasm", test))]
use crate::water_film::{
    cell_index, metres_to_quanta, quanta_to_metres, FilmBed, FilmConfig, FilmEdge, FilmRefusal,
    FilmScheme, FilmSprayPorts, FluxConstants, WaterFilm, MAX_FACE_DEPTH,
    WATER_FILM_PARTICIPANT_KIND,
};
#[cfg(any(feature = "wasm", test))]
use crate::water_spray::{
    SprayConfig, SpraySource, SprayTarget, WaterSpray, WATER_SPRAY_PARTICIPANT_KIND,
};
#[cfg(any(feature = "wasm", test))]
use crate::wave_field::{
    WaveAxis, WaveFieldConfig, WaveFieldParticipant, WaveSource, WAVE_FIELD_MAX_SIDE,
    WAVE_FIELD_MAX_SOURCES, WAVE_FIELD_PARTICIPANT_KIND,
};
#[cfg(feature = "std")]
use crate::wind_zone::{WindZone, WindZoneParticipant};
#[cfg(any(feature = "wasm", test))]
use crate::world_participant::{
    FieldLayout, FieldMode, Observed, ParticipantKind, PortId, StepError, WorldFault,
};
use crate::world_shape_query::WorldShapeHit;

/// Shape kind codes used by every binding (`AlicePhysicsShape::kind` in C).
pub(crate) const SHAPE_BOX: u32 = 0;
pub(crate) const SHAPE_CYLINDER: u32 = 1;
pub(crate) const SHAPE_CONE: u32 = 2;
pub(crate) const SHAPE_ELLIPSOID: u32 = 3;
pub(crate) const SHAPE_WEDGE: u32 = 4;
pub(crate) const SHAPE_TORUS: u32 = 5;

/// The kinds of walled query refusal the bindings report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RefusalKind {
    /// A shape query found an admitted SDF collider with walls (any radius).
    Walled,
    /// A query read an SDF collider within a reach larger than its positive
    /// wall clearance.
    ReachOverClearance,
    /// A ray found an SDF collider with walls and no positive clearance.
    NoClearance,
    /// A ray's march read a step limit that is not positive or not a number
    /// (`available` is that limit in world units: the field's answer times
    /// the collider's scale).
    StepLimit,
    /// A read was made through the check of another collider or at another
    /// scale: a bug of this crate, reported instead of reading (`available`
    /// is 0).
    TokenMismatch,
}

/// A walled query refusal in the bindings' units: `required` is the reach
/// the query reads the field with (the radius; 0 for a ray), `available` the
/// clearance in world units (clearance times the collider's scale), and
/// `body` the body the collider is attached to (`None` for a static one).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RefusalDetail {
    pub kind: RefusalKind,
    pub collider: usize,
    pub body: Option<usize>,
    pub required: f64,
    pub available: f64,
    pub radius: f64,
}

/// The detail of `e`, refused for a query of `radius` (0 for a ray).
pub(crate) fn refusal_detail(
    w: &PhysicsWorld,
    e: &crate::world_shape_query::WalledQueryRefusal,
    radius: f64,
) -> RefusalDetail {
    use crate::sdf_collider::WalledFieldRefusal;
    let (kind, clearance, required) = match e.refusal {
        WalledFieldRefusal::Walled { clearance } => (RefusalKind::Walled, clearance, radius),
        WalledFieldRefusal::ReachOverClearance { reach, clearance } => {
            (RefusalKind::ReachOverClearance, clearance, f64::from(reach))
        }
        WalledFieldRefusal::StepLimit { limit } => (RefusalKind::StepLimit, limit, radius),
        WalledFieldRefusal::NoClearance { clearance } => {
            (RefusalKind::NoClearance, clearance, radius)
        }
        WalledFieldRefusal::TokenCollider | WalledFieldRefusal::TokenScale { .. } => {
            (RefusalKind::TokenMismatch, 0.0, radius)
        }
    };
    let collider = w.sdf_colliders.get(e.collider);
    RefusalDetail {
        kind,
        collider: e.collider,
        body: collider
            .map(|c| c.body_index)
            .filter(|&b| b < w.bodies.len()),
        required,
        available: f64::from(clearance) * collider.map_or(1.0, |c| f64::from(c.scale_f32)),
        radius,
    }
}

/// `x` as a [`Fix128`], or `None` when it is not one: not a number, or outside
/// `-2^63 <= x < 2^63`, the range of the integer part. Past that range
/// `Fix128::from_f64` has no right answer to give, so a binding refuses the value
/// instead of working with another one.
pub(crate) fn finite(x: f64) -> Option<Fix128> {
    const LIMIT: f64 = 9_223_372_036_854_775_808.0;
    (-LIMIT..LIMIT).contains(&x).then(|| Fix128::from_f64(x))
}

/// [`finite`], and greater than zero.
pub(crate) fn positive(x: f64) -> Option<Fix128> {
    finite(x).filter(|_| x > 0.0)
}

/// [`finite`], and not negative.
pub(crate) fn non_negative(x: f64) -> Option<Fix128> {
    finite(x).filter(|_| x >= 0.0)
}

/// A finite vector.
pub(crate) fn vec3(x: f64, y: f64, z: f64) -> Option<Vec3Fix> {
    Some(Vec3Fix::new(finite(x)?, finite(y)?, finite(z)?))
}

/// Two finite vectors from six values `[ax, ay, az, bx, by, bz]`.
#[cfg(feature = "wasm")]
pub(crate) fn two_vec3(v: &[f64]) -> Option<(Vec3Fix, Vec3Fix)> {
    let [ax, ay, az, bx, by, bz] = <[f64; 6]>::try_from(v).ok()?;
    Some((vec3(ax, ay, az)?, vec3(bx, by, bz)?))
}

/// A finite vector from exactly three values `[x, y, z]`.
#[cfg(feature = "wasm")]
pub(crate) fn vec3_slice(v: &[f64]) -> Option<Vec3Fix> {
    let [x, y, z] = <[f64; 3]>::try_from(v).ok()?;
    vec3(x, y, z)
}

/// The smallest and largest size of the largest component that [`unit_quat`] takes as it is
const UNIT_QUAT_SMALLEST: f64 = 1.0 / 65_536.0;
const UNIT_QUAT_LARGEST: f64 = 1_073_741_824.0;

/// A finite, non-zero quaternion, normalised.
pub(crate) fn unit_quat(x: f64, y: f64, z: f64, w: f64) -> Option<QuatFix> {
    // the largest size, by comparison only, so no value is chosen by a max of equal zeros; a NaN
    // component leaves a NaN or a finite size that its own division then refuses
    let mut largest = x.abs();
    for c in [y.abs(), z.abs(), w.abs()] {
        if c > largest {
            largest = c;
        }
    }
    // Inside these sizes the squared length of four components is a `Fix128` with digits to spare.
    // Outside, it overflows or rounds to zero, and a rotation does not depend on the scale.
    // The zero quaternion and a component that is not finite give NaN here, which `finite` refuses.
    let divisor = if (UNIT_QUAT_SMALLEST..=UNIT_QUAT_LARGEST).contains(&largest) {
        1.0
    } else {
        largest
    };
    let q = QuatFix::new(
        finite(x / divisor)?,
        finite(y / divisor)?,
        finite(z / divisor)?,
        finite(w / divisor)?,
    );
    Some(q.normalize())
}

/// The shape `kind` with sizes `a`, `b`, `c` (see the `SHAPE_*` codes):
/// box half extents `a, b, c`; cylinder / cone radius `a`, half height `b`;
/// ellipsoid radii `a, b, c`; wedge width `a`, height `b`, depth `c`; torus
/// major radius `a`, minor radius `b`. Unused sizes are ignored. Every used
/// size must be finite and positive, and a torus needs `minor < major`.
pub(crate) fn shape(kind: u32, a: f64, b: f64, c: f64) -> Option<Shape> {
    Some(match kind {
        SHAPE_BOX => Shape::Box {
            half_extents: Vec3Fix::new(positive(a)?, positive(b)?, positive(c)?),
        },
        SHAPE_CYLINDER => Shape::Cylinder {
            radius: positive(a)?,
            half_height: positive(b)?,
        },
        SHAPE_CONE => Shape::Cone {
            radius: positive(a)?,
            half_height: positive(b)?,
        },
        SHAPE_ELLIPSOID => Shape::Ellipsoid {
            radii: Vec3Fix::new(positive(a)?, positive(b)?, positive(c)?),
        },
        SHAPE_WEDGE => Shape::Wedge {
            width: positive(a)?,
            height: positive(b)?,
            depth: positive(c)?,
        },
        SHAPE_TORUS => {
            let (major, minor) = (positive(a)?, positive(b)?);
            if minor >= major {
                return None;
            }
            Shape::Torus {
                major_radius: major,
                minor_radius: minor,
            }
        }
        _ => return None,
    })
}

/// Set a body's collision sphere radius. `false` for an unknown body or a
/// radius that is not finite and positive.
pub(crate) fn set_collision_radius(w: &mut PhysicsWorld, body: usize, radius: f64) -> bool {
    match positive(radius) {
        Some(r) if body < w.bodies.len() => {
            w.set_body_collision_radius(body, r);
            true
        }
        _ => false,
    }
}

/// Set a body's orientation to the quaternion `(x, y, z, w)`, normalised, through
/// [`RigidBody::set_rotation`] (which also sets the previous orientation the parking
/// check and continuous collision read, so the change is not a motion). `false` for an
/// unknown body, a non-finite component or the zero quaternion.
///
/// [`RigidBody::set_rotation`]: crate::solver::RigidBody::set_rotation
pub(crate) fn set_rotation(
    w: &mut PhysicsWorld,
    body: usize,
    x: f64,
    y: f64,
    z: f64,
    qw: f64,
) -> bool {
    match (unit_quat(x, y, z, qw), w.bodies.get_mut(body)) {
        (Some(q), Some(b)) => {
            b.set_rotation(q);
            // a sleeping body would stay as it was set, with nothing to move it
            if b.is_dynamic() {
                w.wake_body(body);
            }
            true
        }
        _ => false,
    }
}

/// Set a body's angular velocity (world frame, radians per second). `false`
/// for an unknown body or a non-finite component.
pub(crate) fn set_angular_velocity(
    w: &mut PhysicsWorld,
    body: usize,
    x: f64,
    y: f64,
    z: f64,
) -> bool {
    match (vec3(x, y, z), w.bodies.get_mut(body)) {
        (Some(v), Some(b)) => {
            b.angular_velocity = v;
            // a sleeping body would not spin; a zero spin leaves it, so a caller that stops a body
            // every frame still lets it sleep (the rule of `PhysicsWorld::set_body_velocity`)
            if b.is_dynamic() && v != Vec3Fix::ZERO {
                w.wake_body(body);
            }
            true
        }
        _ => false,
    }
}

/// Drop a body's own collision radius (it falls back to the world default).
pub(crate) fn clear_collision_radius(w: &mut PhysicsWorld, body: usize) -> bool {
    if body >= w.bodies.len() {
        return false;
    }
    w.clear_body_collision_radius(body);
    true
}

/// A material id from a host integer (`MaterialId` is 16 bits); `None` above `u16::MAX`.
pub(crate) fn material_id(material: u32) -> Option<MaterialId> {
    MaterialId::try_from(material).ok()
}

/// Set the material of a body. `false` for an unknown body or a material id that does not
/// fit `MaterialId`.
/// Lock the world axes of body `body`: `bits` is the mask of
/// [`crate::axis_lock::AxisLock`] (1, 2, 4 the x, y, z position, 8, 16, 32 the
/// x, y, z rotation, 0 none). `false` for an unknown body or a bit above the
/// sixth.
pub(crate) fn set_body_axis_lock(w: &mut PhysicsWorld, body: usize, bits: u32) -> bool {
    match u8::try_from(bits)
        .ok()
        .and_then(crate::axis_lock::AxisLock::from_bits)
    {
        Some(lock) => w.set_body_axis_lock(body, lock),
        None => false,
    }
}

/// The axis-lock mask of body `body` (see [`set_body_axis_lock`]), `None` for an
/// unknown body.
pub(crate) fn body_axis_lock(w: &PhysicsWorld, body: usize) -> Option<u32> {
    w.body_axis_lock(body).map(|l| u32::from(l.bits()))
}

pub(crate) fn set_body_material(w: &mut PhysicsWorld, body: usize, material: u32) -> bool {
    match material_id(material) {
        Some(m) if body < w.bodies.len() => {
            w.set_body_material(body, m);
            true
        }
        _ => false,
    }
}

/// Register a material with `friction` and `restitution` (both finite and not negative; the
/// average combine rule of the default material) and return its id. A body given this id with
/// `set_body_material` meets others with these values instead of its own; `None` for a bad value
/// or when every id is in use.
pub(crate) fn register_material(
    w: &mut PhysicsWorld,
    friction: f64,
    restitution: f64,
) -> Option<usize> {
    let m = PhysicsMaterial::new(0, non_negative(friction)?, non_negative(restitution)?);
    w.material_table.try_register(m).ok().map(usize::from)
}

/// The magnetic part of a magnet: the material it pulls and that material's magnetic
/// properties (see [`ForceField::InducedDipole`]).
pub(crate) struct MagnetMaterial {
    /// The material whose bodies are pulled (host integer, checked against `MaterialId`)
    pub material: u32,
    /// Effective susceptibility (dimensionless), finite and not negative
    pub chi_eff: f64,
    /// Saturation magnetisation (A/m), finite and not negative
    pub saturation: f64,
    /// Density of the material (kg/m³), finite and positive
    pub density: f64,
}

/// A blow from a point: a finite centre and strength, a positive radius.
#[cfg(feature = "wasm")]
pub(crate) fn radial_impulse(
    w: &mut PhysicsWorld,
    center: Vec3Fix,
    radius: f64,
    strength: f64,
) -> Option<usize> {
    Some(w.apply_radial_impulse(center, positive(radius)?, finite(strength)?))
}

/// Add a permanent magnet ([`ForceField::InducedDipole`]) at `position` with dipole `moment`
/// and its own `radius`; returns the field index. `None` for a radius or density that is not
/// finite and positive, a susceptibility or saturation that is negative or not finite, a
/// material id that does not fit `MaterialId`, or a material another magnet already names with
/// different magnetic properties (the world keeps its fields unchanged).
pub(crate) fn add_magnet(
    w: &mut PhysicsWorld,
    position: Vec3Fix,
    moment: Vec3Fix,
    radius: f64,
    m: &MagnetMaterial,
) -> Option<usize> {
    // positive after the conversion too (1e-300 would become a fixed-point zero)
    let radius = positive(radius).filter(|r| *r > Fix128::ZERO)?;
    let density = positive(m.density).filter(|d| *d > Fix128::ZERO)?;
    let field = ForceField::InducedDipole {
        position,
        moment,
        radius,
        material: material_id(m.material)?,
        response: MagneticResponse {
            chi_eff: non_negative(m.chi_eff)?,
            saturation_magnetization: non_negative(m.saturation)?,
        },
        density,
    };
    w.try_add_force_field(ForceFieldInstance::new(field)).ok()
}

/// The pull (N) the world's magnets naming `material` would exert on a body of that material with
/// collision radius `body_radius` (m) and mass `mass` (kg) centred at `position`:
/// [`crate::force`]'s `magnet_force_at`, the same function a step applies, for drawing a magnet's
/// reach from the law itself. `None` for a radius that is negative or not finite, a mass that is
/// not finite and positive, a material id that does not fit `MaterialId`, or a material no magnet
/// names.
// built for the lib tests in every feature set too: its oracles below must run wherever the
// mutation tests do, not only in a wasm build
#[cfg(any(feature = "wasm", test))]
pub(crate) fn magnet_force_at(
    w: &PhysicsWorld,
    material: u32,
    position: Vec3Fix,
    body_radius: f64,
    mass: f64,
) -> Option<Vec3Fix> {
    let material = material_id(material)?;
    let body_radius = non_negative(body_radius)?;
    let mass = positive(mass).filter(|m| *m > Fix128::ZERO)?;
    let named = w
        .force_fields
        .iter()
        .any(|f| matches!(f.field, ForceField::InducedDipole { material: m, .. } if m == material));
    if !named {
        return None;
    }
    Some(crate::force::magnet_force_at(
        &w.force_fields,
        material,
        body_radius,
        mass,
        position,
    ))
}

/// The numbers of a box-shaped wind zone, in the units of [`WindZone`].
#[cfg(feature = "std")]
pub(crate) struct WindZoneArgs {
    pub(crate) min: Vec3Fix,
    pub(crate) max: Vec3Fix,
    pub(crate) direction: Vec3Fix,
    pub(crate) base_speed: f64,
    pub(crate) gust_amplitude: f64,
    pub(crate) gust_hz: f64,
    pub(crate) air_density: f64,
    pub(crate) drag_coefficient: f64,
    pub(crate) area: f64,
}

/// Register a wind zone as a resident of the world and return its participant
/// index. The box must not be inside out and the direction is normalised and
/// must not be zero; the speeds and the frequency must not be negative, and
/// the density, drag coefficient and area must be greater than zero.
#[cfg(feature = "std")]
pub(crate) fn add_wind_zone(w: &mut PhysicsWorld, a: &WindZoneArgs) -> Option<usize> {
    if a.min.x > a.max.x || a.min.y > a.max.y || a.min.z > a.max.z {
        return None;
    }
    let zone = WindZone {
        shape: ZoneShape::Aabb {
            min: a.min,
            max: a.max,
        },
        // positive after the conversion too (1e-300 would become a fixed-point zero)
        air_density_kg_m3: positive(a.air_density).filter(|v| *v > Fix128::ZERO)?,
        direction: a.direction.try_normalize()?,
        base_speed_m_s: non_negative(a.base_speed)?,
        turbulence_amplitude: non_negative(a.gust_amplitude)?,
        gust_frequency_hz: non_negative(a.gust_hz)?,
        drag_coefficient: positive(a.drag_coefficient).filter(|v| *v > Fix128::ZERO)?,
        reference_area_m2: positive(a.area).filter(|v| *v > Fix128::ZERO)?,
    };
    w.add_participant(Box::new(WindZoneParticipant::new(zone)))
        .ok()
}

/// The numbers of a box-shaped fluid, in the units of [`BuoyancyZone`].
#[cfg(feature = "std")]
pub(crate) struct BuoyancyZoneArgs {
    pub(crate) min: Vec3Fix,
    pub(crate) max: Vec3Fix,
    pub(crate) density: f64,
    pub(crate) gravity: f64,
    pub(crate) drag_linear: f64,
    pub(crate) drag_quadratic: f64,
}

/// Register a box of fluid as a resident of the world and return its
/// participant index. The box must not be inside out; the density and the
/// gravity must be greater than zero and the drag coefficients not negative.
#[cfg(feature = "std")]
pub(crate) fn add_buoyancy_zone(w: &mut PhysicsWorld, a: &BuoyancyZoneArgs) -> Option<usize> {
    if a.min.x > a.max.x || a.min.y > a.max.y || a.min.z > a.max.z {
        return None;
    }
    let zone = BuoyancyZone {
        shape: ZoneShape::Aabb {
            min: a.min,
            max: a.max,
        },
        // positive after the conversion too (1e-300 would become a fixed-point zero)
        density_kg_m3: positive(a.density).filter(|v| *v > Fix128::ZERO)?,
        gravity: positive(a.gravity).filter(|v| *v > Fix128::ZERO)?,
        drag_linear: non_negative(a.drag_linear)?,
        drag_quadratic: non_negative(a.drag_quadratic)?,
    };
    w.add_participant(Box::new(BuoyancyZoneParticipant::new(zone)))
        .ok()
}

/// One end of a rope tied to a body.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RopeTie {
    pub(crate) body: usize,
    pub(crate) local: Vec3Fix,
}

/// The arguments of [`add_rope`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct RopeArgs {
    pub(crate) start: Vec3Fix,
    pub(crate) end: Vec3Fix,
    pub(crate) segments: u32,
    pub(crate) mass: f64,
    pub(crate) damping: f64,
    pub(crate) start_tie: Option<RopeTie>,
    pub(crate) end_tie: Option<RopeTie>,
}

/// The most segments one rope may have: a substep costs `iterations * segments`
/// constraint solves.
pub(crate) const ROPE_MAX_SEGMENTS: u32 = 1024;

/// Add a rope as a resident of the world, falling under the world's gravity.
/// `None` for a bad value: no segments or too many, ends that coincide, a span
/// out of range, a mass that is not positive after the conversion, a velocity
/// retention outside `0..=1`, a tie on a body that does not exist, or both ends on
/// one body at the same anchor.
pub(crate) fn add_rope(w: &mut PhysicsWorld, a: &RopeArgs) -> Option<usize> {
    if a.segments == 0 || a.segments > ROPE_MAX_SEGMENTS {
        return None;
    }
    let length = a.end.checked_sub(a.start)?.checked_length()?;
    let segments = Fix128::from_int(i64::from(a.segments));
    let segment = length.checked_div(segments)?;
    if segment.is_zero() {
        return None;
    }
    let mass = positive(a.mass).filter(|m| *m > Fix128::ZERO)?;
    let per_unit = mass.checked_div(length)?;
    let particle = per_unit.checked_mul(segment)?;
    if particle.is_zero() {
        return None;
    }
    Fix128::ONE.checked_div(particle)?;
    let damping = non_negative(a.damping).filter(|d| *d <= Fix128::ONE)?;
    let mut anchors = Vec::new();
    let last = a.segments as usize;
    for (particle, tie) in [(0, a.start_tie), (last, a.end_tie)] {
        if let Some(t) = tie {
            if t.body >= w.bodies.len() {
                return None;
            }
            anchors.push(RopeAnchor {
                particle,
                body: t.body,
                local_anchor: t.local,
            });
        }
    }
    let mut rope = Rope::new(a.start, a.end, last, per_unit);
    rope.config.damping = damping;
    let resident = RopeParticipant::new(rope, anchors).ok()?;
    w.add_participant(Box::new(resident)).ok()
}

/// The particles of the rope at participant `index` as `(position, velocity)`,
/// `None` when that participant is not a rope.
pub(crate) fn rope_particles(w: &PhysicsWorld, index: usize) -> Option<Vec<(Vec3Fix, Vec3Fix)>> {
    if *w.participant_kinds().get(index)? != ROPE_PARTICIPANT_KIND {
        return None;
    }
    RopeParticipant::particles(&w.participant_state(index)?)
}

/// The most work the counted residents of one world may take in one step, summed over all of
/// them ([`residents_work`]). It bounds work, not time.
#[cfg(any(feature = "wasm", test))]
pub(crate) const RESIDENT_MAX_WORK: usize = 65_536;

/// Units of work of one attracting pair in one substep. One number for the three forms of the
/// pull, set for the dearest. Measured in WebAssembly on an x86-64 server, 64 bodies with 8
/// substeps, median time of a pair in a substep: 452 ns near, 532 ns far apart, 598 ns beyond
/// 3.04e9 units. A whole step of the built package on such a server, in another run, with 57 near
/// bodies and 8 substeps (the most the cap lets through): 9.2 ms median, 10.7 ms slowest.
#[cfg(any(feature = "wasm", test))]
pub(crate) const NBODY_PAIR_WORK: usize = 5;

/// Set the world's substeps. `false`, and nothing changes, when the counted residents of the
/// world would then take more than [`RESIDENT_MAX_WORK`] together, or when there are such
/// residents and the world has a fault recorded (they cannot be asked). A world without a
/// counted resident takes any number. `false` too when the drag of a medium would then
/// overshoot in a frame ([`frame_overshoot`]), and for more than [`SPLIT_MOST_SUBSTEPS`] with a block
/// that a ball splits.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn set_substeps(w: &mut PhysicsWorld, substeps: usize) -> bool {
    if split_past_measured(w, substeps) {
        return false;
    }
    match residents_work(w, substeps) {
        Some(work) if work <= RESIDENT_MAX_WORK && frame_overshoot(w, substeps).is_none() => {
            w.config.substeps = substeps;
            true
        }
        _ => false,
    }
}

/// The work of the world's counted residents in one step of `substeps` substeps, `None` when it
/// does not fit or a resident cannot be asked. Counted: the mutual attraction (`NBDY`), the water
/// sprays ([`spray_work`]), the cars ([`vehicle_work`]), the wave fields ([`wave_field_work`], in a
/// frame of [`WAVE_FIELD_FRAME`]), the soft blocks ([`soft_block_work`], one step), the drag media
/// ([`medium_work`]), the gas tubes ([`gas_work`]), the boxes of atoms ([`atom_work`]), the melting
/// boxes ([`melt_work`]), the strips of two metals ([`strip_work`]), the lands with rivers
/// ([`river_work`]), the blocks that a ball splits ([`split_block_work`]) and the water films
/// ([`film_work`], one unit a cell and substep of the film;
/// the count of cells alone does not bound their time, a film of 1 mm cells takes a hundred times
/// the substeps of one of 1 cm cells). The passes over deep water depend on the state and are not
/// in it: they have a limit of their own ([`FILM_MAX_DEEP_WORK`]). Wind, buoyancy, ropes, cloth and
/// water blocks are not counted.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn residents_work(w: &mut PhysicsWorld, substeps: usize) -> Option<usize> {
    residents_work_in(w, substeps, None)
}

/// [`residents_work`] with the steps the wave fields and the soft blocks take in a world step of
/// `dt` as they stand, instead of those of a frame of [`WAVE_FIELD_FRAME`].
#[cfg(any(feature = "wasm", test))]
fn residents_work_in(w: &mut PhysicsWorld, substeps: usize, dt: Option<Fix128>) -> Option<usize> {
    let mut work = 0_usize;
    for (index, kind) in w.participant_kinds().into_iter().enumerate() {
        if kind == NBODY_PARTICIPANT_KIND {
            let bodies = w
                .bodies
                .iter()
                .filter(|b| b.body_type == BodyType::Dynamic && b.inv_mass > Fix128::ZERO)
                .count();
            let pairs = w
                .with_participant_mut::<NBodyParticipant, _>(index, |n| n.pairs(bodies))
                .ok()??;
            work = work.checked_add(nbody_work(pairs, substeps)?)?;
        } else if kind == WATER_FILM_PARTICIPANT_KIND {
            let film = w.with_participant_mut::<WaterFilm, _>(index, |f| film_work(f, substeps));
            work = work.checked_add(film.ok()??)?;
        } else if kind == WATER_SPRAY_PARTICIPANT_KIND {
            let spray = w.with_participant_mut::<WaterSpray, _>(index, |s| spray_work(s, substeps));
            work = work.checked_add(spray.ok()??)?;
        } else if kind == DYNAMIC_VEHICLE_PARTICIPANT_KIND {
            let car = w.with_participant_mut::<DynamicVehicleParticipant, _>(index, |c| {
                vehicle_work(c, substeps)
            });
            work = work.checked_add(car.ok()??)?;
        } else if kind == WAVE_FIELD_PARTICIPANT_KIND {
            let field = w
                .with_participant_mut::<WaveFieldParticipant, _>(index, |f| wave_field_work(f, dt));
            work = work.checked_add(field.ok()??)?;
        } else if kind == SOFT_BLOCK_PARTICIPANT_KIND {
            let block = w.with_participant_mut::<SoftBlockParticipant, _>(index, |b| {
                // a frame of 1/60 s is one step, whatever is owed
                let steps = dt.map_or(Some(1), |dt| usize::try_from(b.steps_due(dt)?).ok())?;
                soft_block_work(b.config().cubes)?.checked_mul(steps)
            });
            work = work.checked_add(block.ok()??)?;
        } else if kind == DRAG_MEDIUM_KIND {
            if w.fault().is_some() {
                return None;
            }
            let bodies = w.participant_as::<DragMedium, _>(index, |m| m.couplings().len())?;
            work = work.checked_add(medium_work(bodies, substeps)?)?;
        } else if kind == GAS_TUBE_PARTICIPANT_KIND {
            if w.fault().is_some() {
                return None;
            }
            let tube = w.participant_as::<GasTubeParticipant, _>(index, |g| gas_work(g, dt))??;
            work = work.checked_add(tube)?;
        } else if kind == ATOM_BOX_PARTICIPANT_KIND {
            if w.fault().is_some() {
                return None;
            }
            let atoms =
                w.participant_as::<AtomBoxParticipant, _>(index, |a| atom_work(a, dt))??;
            work = work.checked_add(atoms)?;
        } else if kind == MELTING_BOX_PARTICIPANT_KIND {
            if w.fault().is_some() {
                return None;
            }
            let melting =
                w.participant_as::<MeltingBoxParticipant, _>(index, |b| melt_work(b, dt))??;
            work = work.checked_add(melting)?;
        } else if kind == BIMETAL_STRIP_PARTICIPANT_KIND {
            if w.fault().is_some() {
                return None;
            }
            let strip =
                w.participant_as::<BimetalStripParticipant, _>(index, |s| strip_work(s, dt))??;
            work = work.checked_add(strip)?;
        } else if kind == RIVER_LAND_PARTICIPANT_KIND {
            if w.fault().is_some() {
                return None;
            }
            let land =
                w.participant_as::<RiverLandParticipant, _>(index, |l| river_work(l, dt))??;
            work = work.checked_add(land)?;
        } else if kind == SPLIT_BLOCK_PARTICIPANT_KIND {
            work = work.checked_add(split_block_work(substeps)?)?;
        }
    }
    Some(work)
}

/// The work of `pairs` attracting pairs in a step of `substeps` substeps.
#[cfg(any(feature = "wasm", test))]
fn nbody_work(pairs: usize, substeps: usize) -> Option<usize> {
    pairs
        .checked_mul(NBODY_PAIR_WORK)?
        .checked_mul(substeps.max(1))
}

/// The arguments of [`add_nbody`].
#[derive(Clone, Copy, Debug)]
#[cfg(any(feature = "wasm", test))]
pub(crate) struct NBodyArgs<'a> {
    pub(crate) bodies: &'a [u32],
    /// 0 for a dynamic body, the attracting mass of a static or kinematic one
    pub(crate) fixed_masses: &'a [f64],
    pub(crate) g: f64,
    pub(crate) softening: f64,
}

/// The largest coordinate of a listed body when it is added (`2⁴⁰`)
#[cfg(any(feature = "wasm", test))]
const NBODY_MAX_START: Fix128 = Fix128::from_int(1 << 40);
/// The largest velocity and angular velocity of a listed body along an axis when it is added
/// (`2²⁰`)
#[cfg(any(feature = "wasm", test))]
const NBODY_MAX_START_SPEED: Fix128 = Fix128::from_int(1 << 20);
/// The largest `G` (`2³²`)
#[cfg(any(feature = "wasm", test))]
const NBODY_MAX_G: Fix128 = Fix128::from_int(1 << 32);
/// The largest pull per unit mass on one body, `G · Σm / ε²` (`2³⁰`)
#[cfg(any(feature = "wasm", test))]
const NBODY_MAX_PULL: Fix128 = Fix128::from_int(1 << 30);
/// The largest product of the pair law and the largest sum of energies (`2⁶²`)
#[cfg(any(feature = "wasm", test))]
const NBODY_MAX_PRODUCT: Fix128 = Fix128::from_int(1 << 62);

/// Add the mutual attraction of the listed bodies (their indices now) as a resident of the
/// world. `None`, and nothing changes, when the lists differ in length, a body does not exist or
/// is listed twice, a dynamic body has a mass given or none of its own, a static or kinematic
/// one has no mass given, no pair has a dynamic body, a value is out of range, a body starts
/// past [`NBODY_MAX_START`] or faster than [`NBODY_MAX_START_SPEED`], the softening is under
/// 1/1024, two bodies of the list already attract each other in another resident, the residents
/// would take more than [`RESIDENT_MAX_WORK`] together, or the world has a fault recorded.
///
/// The bounds on `G`, the masses and the softening keep every force and energy of the law in
/// range however close two bodies come: `G ≤ 2³²`, `G · m ≤ 2⁶²`, `G · Σm / ε² ≤ 2³⁰`, that
/// times the largest mass `≤ 2⁶²`, `G · mᵢ · mⱼ ≤ 2⁶²` for each pair, and
/// `Σ G · mᵢ · mⱼ / ε ≤ 2⁶²` over the pairs.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn add_nbody(w: &mut PhysicsWorld, a: &NBodyArgs<'_>) -> Option<usize> {
    if a.bodies.len() != a.fixed_masses.len() {
        return None;
    }
    // the work first: it needs the two lists only, and bounds everything below
    let fixed = a.fixed_masses.iter().filter(|m| **m != 0.0).count();
    let free = a.bodies.len() - fixed;
    let pairs = free
        .checked_mul(free.saturating_sub(1))?
        .checked_div(2)?
        .checked_add(free.checked_mul(fixed)?)?;
    let substeps = w.config.substeps;
    let work = nbody_work(pairs, substeps)?.checked_add(residents_work(w, substeps)?)?;
    if pairs == 0 || work > RESIDENT_MAX_WORK || w.fault().is_some() {
        return None;
    }

    let g = positive(a.g).filter(|g| *g > Fix128::ZERO && *g <= NBODY_MAX_G)?;
    let softening = positive(a.softening).filter(|e| *e >= Fix128::from_ratio(1, 1024))?;
    let mut members = Vec::with_capacity(a.bodies.len());
    let mut masses = Vec::with_capacity(a.bodies.len());
    for (&body, &given) in a.bodies.iter().zip(a.fixed_masses) {
        let index = usize::try_from(body).ok()?;
        let id = w.body_stable_id(index)?;
        let b = w.bodies.get(index)?;
        let within =
            |v: Vec3Fix, most: Fix128| [v.x, v.y, v.z].iter().all(|c| *c <= most && *c >= -most);
        if !within(b.position, NBODY_MAX_START)
            || !within(b.velocity, NBODY_MAX_START_SPEED)
            || !within(b.angular_velocity, NBODY_MAX_START_SPEED)
        {
            return None;
        }
        let given = non_negative(given)?;
        if b.body_type == BodyType::Dynamic {
            if !given.is_zero() || b.inv_mass <= Fix128::ZERO {
                return None;
            }
            masses.push(Fix128::ONE.checked_div(b.inv_mass)?);
            members.push(NBodyMember::dynamic(id));
        } else {
            if given.is_zero() {
                return None;
            }
            masses.push(given);
            members.push(NBodyMember::fixed(id, given));
        }
    }
    if !nbody_stays_in_range(g, softening, &masses, &members) || shares_a_pair(w, &members)? {
        return None;
    }
    let law = DirectSum::new(g, softening).ok()?;
    let resident = NBodyParticipant::with_members(law, members).ok()?;
    w.add_participant_typed(resident).ok()
}

/// The bounds of [`add_nbody`] on `G`, the softening and the masses.
#[cfg(any(feature = "wasm", test))]
fn nbody_stays_in_range(
    g: Fix128,
    softening: Fix128,
    masses: &[Fix128],
    members: &[NBodyMember],
) -> bool {
    let up_to = |x: Option<Fix128>, most: Fix128| x.filter(|x| *x <= most);
    let check = || {
        let mut total = Fix128::ZERO;
        let mut largest = Fix128::ZERO;
        for &m in masses {
            up_to(g.checked_mul(m), NBODY_MAX_PRODUCT)?;
            total = total.checked_add(m)?;
            largest = largest.max(m);
        }
        let pull = g
            .checked_mul(total)?
            .checked_div(softening)?
            .checked_div(softening);
        let pull = up_to(pull, NBODY_MAX_PULL)?;
        up_to(pull.checked_mul(largest), NBODY_MAX_PRODUCT)?;
        let mut energy = Fix128::ZERO;
        for (i, &a) in masses.iter().enumerate() {
            // a body that is not pulled has no pair with another one
            if members[i].fixed_mass().is_some() {
                continue;
            }
            for (j, &b) in masses.iter().enumerate() {
                if j == i || (j < i && members[j].fixed_mass().is_none()) {
                    continue;
                }
                let strength = g.checked_mul(a.max(b))?.checked_mul(a.min(b));
                let strength = up_to(strength, NBODY_MAX_PRODUCT)?;
                energy = energy.checked_add(strength.checked_div(softening)?)?;
                up_to(Some(energy), NBODY_MAX_PRODUCT)?;
            }
        }
        Some(())
    };
    check().is_some()
}

/// Whether two of `members` already attract each other in another resident; `None` when a
/// resident cannot be asked. One without a list takes every dynamic body.
#[cfg(any(feature = "wasm", test))]
fn shares_a_pair(w: &mut PhysicsWorld, members: &[NBodyMember]) -> Option<bool> {
    for (index, kind) in w.participant_kinds().into_iter().enumerate() {
        if kind != NBODY_PARTICIPANT_KIND {
            continue;
        }
        let shared = w
            .with_participant_mut::<NBodyParticipant, _>(index, |n| {
                let theirs = n.members();
                let common: Vec<bool> = members
                    .iter()
                    .filter(|m| {
                        theirs.map_or(m.fixed_mass().is_none(), |t| {
                            t.iter().any(|o| o.stable_id() == m.stable_id())
                        })
                    })
                    .map(|m| m.fixed_mass().is_none())
                    .collect();
                common.len() >= 2 && common.contains(&true)
            })
            .ok()?;
        if shared {
            return Some(true);
        }
    }
    Some(false)
}

/// The potential energy the attraction at participant `index` found at the head of the last
/// substep it ran, 0 before the first. `None` when that participant is not an attraction or the
/// world has a fault recorded.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn nbody_potential(w: &PhysicsWorld, index: usize) -> Option<f64> {
    if *w.participant_kinds().get(index)? != NBODY_PARTICIPANT_KIND {
        return None;
    }
    let Observed::Exact(seen) = w.observe_participant(index)? else {
        return None;
    };
    let (_, u) = seen
        .values()
        .iter()
        .find(|(channel, _)| *channel == NBODY_OBS_POTENTIAL)?;
    // the magnitude is converted, so a small negative value keeps its digits
    Some(if u.is_negative() {
        -(-*u).to_f64()
    } else {
        u.to_f64()
    })
}

/// The arguments of [`add_water_block`].
#[derive(Clone, Copy, Debug)]
#[cfg(any(feature = "wasm", test))]
pub(crate) struct WaterBlockArgs {
    pub(crate) min: Vec3Fix,
    pub(crate) max: Vec3Fix,
    pub(crate) spacing: f64,
    pub(crate) tank_min: Vec3Fix,
    pub(crate) tank_max: Vec3Fix,
}

/// The most particles one block of water may have in all: the water's and its tank's
/// boundary particles together (a tank is laid for the block, and its particles are
/// stepped with the water's in every density iteration).
///
/// Measured step time (`examples/water_block_step_time.rs`, release build, arm64 10
/// core, default `SolverConfig`: 8 world substeps per step, so 8 water steps of `dt / 8`,
/// each with the water's own 2 substeps of 10 iterations; spacing 0.1 m, a tank of 2
/// boundary shells; median of 20 world steps of 1/60 s after 3 warm-up steps):
///
/// | particles | boundary particles | in all | ms per world step | ms per water step |
/// |---|---|---|---|---|
/// | 256 | 928 | 1184 | 475 | 59 |
/// | 512 | 1568 | 2080 | 970 | 121 |
/// | 1024 | 1952 | 2976 | 2172 | 271 |
/// | 2048 | 3104 | 5152 | 3779 - 4692 (two runs) | 472 - 587 |
/// | 8464 | 7858 | 16322 | 17276 (max 91980), measured under load avg 16-34: an upper bound | 2160 (same) |
/// | 16384 | 11296 | 27680 | 36229 | 4529 (over the cap) |
///
/// The 16322 row, the largest within the cap, is from a second run on the same machine
/// while another build ran beside it (load average 16 to 34); that run gave 633, 979,
/// 1820 and 4002 ms per world step for the four smaller sizes, so its figures are up to
/// a third above the first run's.
///
/// None of these is real time at 60 Hz (16.7 ms per step): the water is for scenes that
/// step slower than real time, or small blocks. With 1 world substep instead of 8, 2048
/// particles took 475 ms per world step (the water steps once per world substep). A
/// wasm build is slower than these release figures (not measured).
#[cfg(any(feature = "wasm", test))]
pub(crate) const WATER_MAX_PARTICLES: usize = 16_384;

/// Water at rest density (kg/m³) for a block added through the bindings.
#[cfg(any(feature = "wasm", test))]
const WATER_REST_DENSITY: i64 = 1000;

/// Add a block of water as a resident of the world: particles on the lattice
/// `min + (i + 1/2) spacing` filling `[min, max]`, held by an open-topped tank of
/// fixed boundary particles around `[tank_min, tank_max]` ([`Fluid::box_boundary`],
/// two layers). The water falls under the world's gravity, with kernel radius
/// `2 spacing` and rest density 1000 kg/m³. The water sees only its tank and the
/// bodies coupled to it, not the world's static colliders. `None` for a bad value:
/// a spacing that is not positive, a box with no lattice cell on some axis, a
/// block not inside the tank, or more than [`WATER_MAX_PARTICLES`] particles in all,
/// the water's and the tank's together. The count is taken before anything is laid
/// ([`Fluid::box_boundary_count`]), so a refused block allocates nothing.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn add_water_block(w: &mut PhysicsWorld, a: &WaterBlockArgs) -> Option<usize> {
    let s = positive(a.spacing).filter(|v| *v > Fix128::ZERO)?;
    let inside = |lo: Vec3Fix, hi: Vec3Fix| lo.x <= hi.x && lo.y <= hi.y && lo.z <= hi.z;
    if !inside(a.tank_min, a.min) || !inside(a.max, a.tank_max) || !inside(a.min, a.max) {
        return None;
    }
    // the cells are counted one step each: a side longer than the cap is refused at
    // the cap, not counted to its end
    let cap = i64::try_from(WATER_MAX_PARTICLES).ok()?;
    let cells = |lo: Fix128, hi: Fix128| {
        Fluid::lattice_cells_up_to(lo, hi, s, cap).and_then(|c| usize::try_from(c).ok())
    };
    let (nx, ny, nz) = (
        cells(a.min.x, a.max.x)?,
        cells(a.min.y, a.max.y)?,
        cells(a.min.z, a.max.z)?,
    );
    let n = nx.checked_mul(ny)?.checked_mul(nz)?;
    if n == 0 || n > WATER_MAX_PARTICLES {
        return None;
    }
    let walls = Fluid::box_boundary_count(a.tank_min, a.tank_max, s, 2, WATER_MAX_PARTICLES - n)?;
    if walls == 0 {
        return None;
    }
    let half = s / Fix128::from_int(2);
    let at = |lo: Fix128, i: usize| lo + Fix128::from_int(i as i64) * s + half;
    let mut positions = Vec::with_capacity(n);
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                positions.push(Vec3Fix::new(at(a.min.x, i), at(a.min.y, j), at(a.min.z, k)));
            }
        }
    }
    let rest_density = Fix128::from_int(WATER_REST_DENSITY);
    let kernel_radius = s * Fix128::from_int(2);
    let config = FluidConfig {
        rest_density,
        kernel_radius,
        rest_spacing: s,
        particle_mass: FluidConfig::lattice_mass(rest_density, kernel_radius, s),
        gravity: w.config.gravity,
        ..FluidConfig::default()
    };
    let tank = Fluid::box_boundary(a.tank_min, a.tank_max, s, 2);
    debug_assert_eq!(
        tank.len(),
        walls,
        "the count is the closed form of the laying"
    );
    // the boundary particles give the density support at the walls; the tank keeps the
    // water in (`Fluid::with_tank`)
    let fluid = Fluid::new(positions, config)
        .with_boundary(tank)
        .with_tank(a.tank_min, a.tank_max)?;
    let resident = FluidParticipant::new(fluid).ok()?;
    w.add_participant_typed(resident).ok()
}

/// The solid of a body coupled to water, in the body frame: the shapes the
/// bindings couple, with sizes in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg(any(feature = "wasm", test))]
pub(crate) enum WaterSolid {
    /// A ball of radius `r` about the body centre.
    Sphere { r: f32 },
    /// A box of half extents `h` about the body centre, along the body axes.
    Cuboid { h: [f32; 3] },
    /// A capsule of radius `r` whose segment runs from `-half` to `+half` on the
    /// body's y axis.
    Capsule { r: f32, half: f32 },
}

#[cfg(any(feature = "wasm", test))]
impl WaterSolid {
    /// Shape `kind` (0 sphere `a`; 1 box of half extents `a b c`; 2 capsule of
    /// radius `a` and half length `b` on y) with sizes that are finite and
    /// greater than zero (zero for the capsule's half length), or `None`.
    pub(crate) fn new(kind: u32, a: f64, b: f64, c: f64) -> Option<Self> {
        let size = |x: f64| {
            let v = x as f32;
            (x.is_finite() && x > 0.0 && v.is_finite() && v > 0.0).then_some(v)
        };
        match kind {
            0 => Some(Self::Sphere { r: size(a)? }),
            1 => Some(Self::Cuboid {
                h: [size(a)?, size(b)?, size(c)?],
            }),
            2 => {
                let half = if b == 0.0 { 0.0 } else { size(b)? };
                Some(Self::Capsule { r: size(a)?, half })
            }
            _ => None,
        }
    }

    /// The half extents of its bounding box about the body centre.
    fn bound(self) -> [f32; 3] {
        match self {
            Self::Sphere { r } => [r; 3],
            Self::Cuboid { h } => h,
            Self::Capsule { r, half } => [r, r + half, r],
        }
    }

    /// The solid as a field in the body frame, with no pose of its own.
    fn collider(self) -> Option<SdfCollider> {
        let field = match self {
            Self::Sphere { r } => ClosureSdf::new(
                move |x, y, z| z.mul_add(z, x.mul_add(x, y * y)).sqrt() - r,
                unit_or_up,
            ),
            Self::Cuboid { h } => ClosureSdf::new(
                move |x, y, z| box_distance([x, y, z], h),
                move |x, y, z| box_normal([x, y, z], h),
            ),
            Self::Capsule { r, half } => ClosureSdf::new(
                move |x, y, z| {
                    let dy = y - crate::det_math::clamp(y, -half, half);
                    z.mul_add(z, x.mul_add(x, dy * dy)).sqrt() - r
                },
                move |x, y, z| unit_or_up(x, y - crate::det_math::clamp(y, -half, half), z),
            ),
        };
        SdfCollider::new_static(Box::new(field), Vec3Fix::ZERO, QuatFix::IDENTITY).ok()
    }
}

/// `(x, y, z)` normalised, or up when it is (nearly) zero.
#[cfg(any(feature = "wasm", test))]
fn unit_or_up(x: f32, y: f32, z: f32) -> (f32, f32, f32) {
    let len = z.mul_add(z, x.mul_add(x, y * y)).sqrt();
    if len < 1e-10 {
        (0.0, 1.0, 0.0)
    } else {
        (x / len, y / len, z / len)
    }
}

/// The signed distance from `p` to the box of half extents `h`.
#[cfg(any(feature = "wasm", test))]
fn box_distance(p: [f32; 3], h: [f32; 3]) -> f32 {
    let q = [p[0].abs() - h[0], p[1].abs() - h[1], p[2].abs() - h[2]];
    use crate::det_math::{max, min};
    let o = [max(q[0], 0.0), max(q[1], 0.0), max(q[2], 0.0)];
    let outside = o[2].mul_add(o[2], o[0].mul_add(o[0], o[1] * o[1])).sqrt();
    outside + min(max(q[0], max(q[1], q[2])), 0.0)
}

/// The outward normal of the box of half extents `h` at `p`: towards the nearest
/// point outside, along the axis of the nearest face inside.
#[cfg(any(feature = "wasm", test))]
fn box_normal(p: [f32; 3], h: [f32; 3]) -> (f32, f32, f32) {
    let q = [p[0].abs() - h[0], p[1].abs() - h[1], p[2].abs() - h[2]];
    let s = |v: f32| if v < 0.0 { -1.0 } else { 1.0 };
    if q.iter().any(|v| *v > 0.0) {
        let max = crate::det_math::max;
        let o = [max(q[0], 0.0), max(q[1], 0.0), max(q[2], 0.0)];
        return unit_or_up(o[0] * s(p[0]), o[1] * s(p[1]), o[2] * s(p[2]));
    }
    let axis = if q[0] >= q[1] && q[0] >= q[2] {
        0
    } else if q[1] >= q[2] {
        1
    } else {
        2
    };
    let mut n = [0.0; 3];
    n[axis] = s(p[axis]);
    (n[0], n[1], n[2])
}

/// Why [`couple_water_body`] or [`decouple_water_body`] refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(any(feature = "wasm", test))]
pub(crate) enum WaterCoupleError {
    /// No body has that index.
    NoBody,
    /// The participant is not water, or the world refused the access.
    Access(crate::world_participant::ParticipantAccessError),
    /// The water refused the body (already coupled, or its field).
    Refused,
    /// The body is not coupled to that water.
    NotCoupled,
}

/// Couple body `body` (its index now) to the water at participant `water`, with
/// `solid` as its shape in the body frame. The body must exist; nothing changes
/// on a refusal (a faulted world refuses as [`decouple_water_body`] does).
#[cfg(any(feature = "wasm", test))]
pub(crate) fn couple_water_body(
    w: &mut PhysicsWorld,
    water: usize,
    body: usize,
    solid: WaterSolid,
) -> Result<(), WaterCoupleError> {
    let id = w.body_stable_id(body).ok_or(WaterCoupleError::NoBody)?;
    let collider = solid.collider().ok_or(WaterCoupleError::Refused)?;
    let b = solid.bound();
    w.with_participant_mut::<FluidParticipant, _>(water, |f| {
        let reach = f.kernel_radius();
        let r = |x: f32| Fix128::from_f32(x) + reach;
        let hi = Vec3Fix::new(r(b[0]), r(b[1]), r(b[2]));
        f.couple(id, collider, -hi, hi)
    })
    .map_err(WaterCoupleError::Access)?
    .map_err(|_| WaterCoupleError::Refused)
}

/// Stop coupling body `body` (its index now) to the water at participant
/// `water`. Nothing changes on a refusal; while the world has a fault recorded the
/// refusal is [`WaterCoupleError::Access`] with
/// [`crate::world_participant::ParticipantAccessError::Faulted`], before the water is
/// reached.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn decouple_water_body(
    w: &mut PhysicsWorld,
    water: usize,
    body: usize,
) -> Result<(), WaterCoupleError> {
    let id = w.body_stable_id(body).ok_or(WaterCoupleError::NoBody)?;
    let done = w
        .with_participant_mut::<FluidParticipant, _>(water, |f| f.decouple(id))
        .map_err(WaterCoupleError::Access)?;
    if done {
        Ok(())
    } else {
        Err(WaterCoupleError::NotCoupled)
    }
}

/// The particles of the water at participant `index` as `(position, velocity)`,
/// `None` when that participant is not water.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn fluid_particles(w: &PhysicsWorld, index: usize) -> Option<Vec<(Vec3Fix, Vec3Fix)>> {
    if *w.participant_kinds().get(index)? != FLUID_PARTICIPANT_KIND {
        return None;
    }
    FluidParticipant::particles(&w.participant_state(index)?)
}

/// The arguments of [`add_water_film`].
#[derive(Clone, Copy, Debug)]
#[cfg(any(feature = "wasm", test))]
pub(crate) struct WaterFilmArgs<'a> {
    pub(crate) nx: usize,
    pub(crate) nz: usize,
    pub(crate) cell: f64,
    pub(crate) origin_x: f64,
    pub(crate) origin_z: f64,
    pub(crate) heights: &'a [f64],
    pub(crate) rain_mm_per_hour: f64,
    pub(crate) evaporation_mm_per_hour: f64,
    pub(crate) open_edge: bool,
    /// Whether a spray may take water from it and land on it ([`add_water_spray`])
    pub(crate) spray: bool,
}

/// The fields of the film added as participant `index` ([`FilmSprayPorts`]): three ids of its
/// own, from a range the bindings use for nothing else. They follow from the index alone, so
/// two worlds built by the same calls have the same ids and the same digest.
#[cfg(any(feature = "wasm", test))]
fn film_spray_ports(index: usize) -> Option<FilmSprayPorts> {
    let base = u32::try_from(index)
        .ok()?
        .checked_mul(3)?
        .checked_add(u32::from_be_bytes(*b"SP\0\0"))?;
    Some(FilmSprayPorts {
        emit: PortId::new(base),
        surface: PortId::new(base.checked_add(1)?),
        land: PortId::new(base.checked_add(2)?),
    })
}

/// The fields `film` needs in the world for its `ports`, as [`FilmSprayPorts`] names them: a
/// film without an open edge gives off nothing and has no field for it.
#[cfg(any(feature = "wasm", test))]
fn film_spray_fields(
    film: &WaterFilm,
    ports: FilmSprayPorts,
) -> Vec<(PortId, FieldLayout, FieldMode)> {
    let channels = |count| FieldLayout::Channels { count };
    let cells = film.depths().len();
    let faces = film.edge_faces().len();
    let mut fields = Vec::with_capacity(3);
    if faces > 0 {
        fields.push((ports.emit, channels(faces), FieldMode::Replace));
    }
    fields.push((ports.surface, channels(2 * cells), FieldMode::Replace));
    fields.push((ports.land, channels(cells), FieldMode::Sum));
    fields
}

/// The world's gravity (m/s²) when it points straight down.
#[cfg(any(feature = "wasm", test))]
fn straight_down(w: &PhysicsWorld) -> Option<Fix128> {
    let g = w.config.gravity;
    (g.x.is_zero() && g.z.is_zero() && g.y.is_negative()).then(|| -g.y)
}

/// The most local substeps ([`FilmConfig::max_local_substeps`]) one substep of a film added
/// through the bindings may take. They grow with the cube of the depth of water that flows
/// (`8 h³ g Δt / (3 ν l²)`); past this the law takes the substep in stages, and where those
/// pass it too the step is refused. Lower than the law's own default, which a native
/// caller can wait for. It bounds the passes, not the time: [`FILM_MAX_DEEP_WORK`] does that.
#[cfg(any(feature = "wasm", test))]
const FILM_MAX_LOCAL_SUBSTEPS: u32 = 256;

/// The most work ([`WaterFilm::with_work_limit`]) one film added through the bindings may do in
/// a step of the world: past it the step is refused.
///
/// It is one frame at 60 Hz, 16.7 ms. The example `water_film_step_time` stepped rain, pours,
/// outlets, channels and grooves on cells of 1 cm in WebAssembly, three times on each of three
/// x86-64 servers. The least work of a frame whose median passed 16.7 ms was 4,373,312,
/// 2,869,632 and 2,157,312; the limit is one less than the least. Two grids near the most cells
/// the entrance takes, 90 x 90 and 117 x 70, and one of 50 x 50 were not used to set it, and no
/// median under the limit passed 16.7 ms there either. Single frames can.
#[cfg(any(feature = "wasm", test))]
pub(crate) const FILM_MAX_DEEP_WORK: u64 = 2_157_311;

/// The longest world step (s) a film's gravity and its work are checked for, 1/60.
#[cfg(any(feature = "wasm", test))]
const FILM_LONGEST_STEP: (i64, i64) = (1, 60);

/// The shortest world substep (s) a film's gravity is checked for, 2⁻¹⁶.
#[cfg(any(feature = "wasm", test))]
const FILM_SHORTEST_SUBSTEP: (i64, i64) = (1, 65_536);

/// The largest bed height and grid origin (m, either sign), 2²⁰: with the deepest water on it
/// a surface stays under 2⁵³ quanta of 2⁻³² m, inside the film's integers (which wrap from
/// 2³¹ m) and exact in an `f64`.
#[cfg(any(feature = "wasm", test))]
const FILM_MAX_LEVEL: f64 = 1_048_576.0;

/// The largest coordinate a pour may name (m, either sign): twice [`FILM_MAX_LEVEL`]. Every
/// grid ends before it, and the distance to the origin in cells stays under 2³².
#[cfg(any(feature = "wasm", test))]
const FILM_MAX_POINT: f64 = 2.0 * FILM_MAX_LEVEL;

/// The largest rain and evaporation (mm/h): 1 mm, the deepest film the law is written for, in
/// one longest substep of 1/256 s.
#[cfg(any(feature = "wasm", test))]
const FILM_MAX_RATE: f64 = 921_600.0;

/// `x` in fixed point when it is a number of size at most `limit`.
#[cfg(any(feature = "wasm", test))]
fn within(x: f64, limit: f64) -> Option<Fix128> {
    (x.abs() <= limit).then(|| Fix128::from_f64(x))
}

/// A rate given in mm/h, in m/s. `None` when it is past [`FILM_MAX_RATE`], or not 0
/// but 0 in fixed point. Any other negative one is refused by [`WaterFilm::new`].
#[cfg(any(feature = "wasm", test))]
fn film_rate(mm_per_hour: f64) -> Option<Fix128> {
    let rate = FilmConfig::rain_mm_per_hour(within(mm_per_hour, FILM_MAX_RATE)?);
    (mm_per_hour == 0.0 || !rate.is_zero()).then_some(rate)
}

/// Add a dry film of water as a resident of the world, over a bed of `nx × nz` heights
/// (`heights[i + k nx]`, m) of square cells of side `cell` (m), the lower corner of cell
/// `(0, 0)` at `(origin_x, origin_z)`. Its constants are [`FilmConfig::water`]'s, with the
/// diffusion-wave scheme and the gravity of the world as it is now, which must point straight
/// down. `None` for a bad value: a side of 0, a list of another length than `nx nz`, more work
/// than [`RESIDENT_MAX_WORK`] with the residents already there ([`residents_work`]), a cell
/// outside 1 mm to 1 m, a height or an origin past [`FILM_MAX_LEVEL`], a rate [`film_rate`]
/// refuses, or another gravity. The cells are counted
/// before the heights are read, so a grid over the cap takes no memory.
///
/// Gravity `g` is accepted where the law can step this cell side `l`, asked of the law itself:
/// - its film substeps of `3 ν l² / (8 g h³)` are part of the work: a single cell takes at most
///   [`RESIDENT_MAX_WORK`] of them in a step of [`FILM_LONGEST_STEP`], `g ≤ 65536 · 60 · 375 l²`,
///   1474.56 m/s² at 1 mm, and `n` cells the `n`-th part of that. The law's own limit
///   ([`FilmConfig::max_subcycles`]) is the same number, so it is never met first;
/// - a lubrication divisor of at most [`crate::water_film::MAX_LUBRICATION_DIVISOR`] at
///   [`FILM_SHORTEST_SUBSTEP`]: `g ≥ 65536 · 3 ν l² / 4`, 0.0492 m/s² at 1 m.
///
/// Outside either one the film would be added and its first step would stop the world.
///
/// With `spray` the film gets the fields a spray reads and writes ([`film_spray_fields`]); they
/// are declared with the film or not at all.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn add_water_film(w: &mut PhysicsWorld, a: &WaterFilmArgs<'_>) -> Option<usize> {
    let n = a.nx.checked_mul(a.nz)?;
    if n == 0 || n > RESIDENT_MAX_WORK {
        return None;
    }
    let gravity = straight_down(w)?;
    let level = |x: f64| within(x, FILM_MAX_LEVEL);
    let heights = a
        .heights
        .iter()
        .map(|h| level(*h))
        .collect::<Option<Vec<_>>>()?;
    let bed = FilmBed::from_heights(
        a.nx,
        a.nz,
        within(a.cell, 1.0)?,
        (level(a.origin_x)?, level(a.origin_z)?),
        &heights,
        1,
    )
    .ok()?;
    let edge = if a.open_edge {
        FilmEdge::Open
    } else {
        FilmEdge::Closed
    };
    let config = FilmConfig {
        gravity,
        rain: film_rate(a.rain_mm_per_hour)?,
        evaporation: film_rate(a.evaporation_mm_per_hour)?,
        max_local_substeps: FILM_MAX_LOCAL_SUBSTEPS,
        ..FilmConfig::water(FilmScheme::DiffusionWave, edge)
    };
    let ratio = |(p, q): (i64, i64)| Fix128::from_ratio(p, q);
    let cell = bed.cell();
    let film = WaterFilm::new(config, bed)
        .ok()?
        .with_work_limit(FILM_MAX_DEEP_WORK);
    FluxConstants::new(
        cell,
        ratio(FILM_SHORTEST_SUBSTEP),
        config.gravity,
        config.viscosity,
    )?;
    let substeps = w.config.substeps;
    let work = film_work(&film, substeps)?.checked_add(residents_work(w, substeps)?)?;
    if work > RESIDENT_MAX_WORK {
        return None;
    }
    if !a.spray {
        return w.add_participant_typed(film).ok();
    }
    let ports = film_spray_ports(w.participant_kinds().len())?;
    let fields = film_spray_fields(&film, ports);
    let film = film.with_spray_ports(ports).ok()?;
    w.add_participant_with_fields(film, fields)
}

/// The arguments of [`add_water_spray`].
#[derive(Clone, Copy, Debug)]
#[cfg(any(feature = "wasm", test))]
pub(crate) struct WaterSprayArgs<'a> {
    pub(crate) sources: &'a [u32],
    pub(crate) targets: &'a [u32],
    pub(crate) droplet_diameter: f64,
    pub(crate) floor_y: f64,
    pub(crate) min: [f64; 3],
    pub(crate) max: [f64; 3],
}

/// What one parcel costs in a substep, in the work of a film's cell ([`residents_work`]).
/// Measured in WebAssembly on an x86-64 server, droplets of 1 mm, 8 substeps: a parcel in a
/// substep takes 575 ns (28 open faces, the step over 1 m of fall less the one over 0.1 m),
/// where [`NBODY_PAIR_WORK`] gives 5 to 598 ns: 4 % to spare, on one kind of machine. The cost of
/// the fields a film gets for a spray is not measured apart from it. The budget keeps scenes
/// from running away and is no promise of a frame's time.
#[cfg(any(feature = "wasm", test))]
pub(crate) const SPRAY_PARCEL_WORK: usize = 5;

/// The droplet diameters (m) with drag, 1 to 5 mm: below, the law's one drag coefficient makes
/// a droplet fall more than a fifth too fast; above, drops break up.
#[cfg(any(feature = "wasm", test))]
const SPRAY_DIAMETERS: core::ops::RangeInclusive<f64> = 0.001..=0.005;

/// The work of `spray` in a step of `substeps` substeps: its parcels at the most
/// ([`WaterSpray::parcel_bound`]) times those. `None` for a box too tall for that bound.
#[cfg(any(feature = "wasm", test))]
fn spray_work(spray: &WaterSpray, substeps: usize) -> Option<usize> {
    usize::try_from(spray.parcel_bound().ok()?)
        .ok()?
        .checked_mul(SPRAY_PARCEL_WORK)?
        .checked_mul(substeps.max(1))
}

/// Add the spray that carries the water leaving the films `sources` over their open edges down
/// to the films `targets`, the floor or out of the box ([`WaterSpray`]). `None`, and nothing
/// changes, for: a film named twice in a list; an index that is no film added with
/// [`WaterFilmArgs::spray`]; a source that another spray already takes water from (it would turn
/// the same water into parcels twice); no source with an open edge; films of different cell
/// sizes; a gravity that is not straight down or not the one of every film; a droplet diameter
/// that is neither 0 (no drag) nor in [`SPRAY_DIAMETERS`]; a floor or a box past
/// [`FILM_MAX_LEVEL`]; a box without a volume; a floor above its top, or under its bottom by more
/// than its height; a droplet that may need more than 8 s to fall through it; more work than
/// [`RESIDENT_MAX_WORK`] with the residents already there; or a world with a fault recorded.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn add_water_spray(w: &mut PhysicsWorld, a: &WaterSprayArgs<'_>) -> Option<usize> {
    let gravity = straight_down(w)?;
    let corner = |p: [f64; 3]| -> Option<[Fix128; 3]> {
        let level = |x: f64| within(x, FILM_MAX_LEVEL);
        Some([level(p[0])?, level(p[1])?, level(p[2])?])
    };
    let (min, max) = (corner(a.min)?, corner(a.max)?);
    let floor = within(a.floor_y, FILM_MAX_LEVEL)?;
    if floor > max[1] || floor < min[1] - (max[1] - min[1]) {
        return None;
    }
    let drag = a.droplet_diameter != 0.0;
    if drag && !SPRAY_DIAMETERS.contains(&a.droplet_diameter) {
        return None;
    }
    let mut config =
        SprayConfig::water_in_air(Fix128::from_f64(a.droplet_diameter), floor, min, max);
    config.gravity = gravity;
    if !drag {
        config.drag_coefficient = Fix128::ZERO;
    }
    let residents = w.participant_kinds();
    let film = |index: &u32| -> Option<(FilmSprayPorts, SpraySource, SprayTarget)> {
        w.participant_as::<WaterFilm, _>(usize::try_from(*index).ok()?, |f| {
            let ports = f.spray_coupling()?;
            (f.config().gravity == gravity).then(|| {
                (
                    ports,
                    SpraySource::from_film(f, ports),
                    SprayTarget::from_film(f, ports),
                )
            })
        })?
    };
    for list in [a.sources, a.targets] {
        // no longer than the residents of the world, so the search for a repeat stays short
        let repeated = |(n, index): (usize, &u32)| list[..n].contains(index);
        if list.len() > residents.len() || list.iter().enumerate().any(repeated) {
            return None;
        }
    }
    let sources = a.sources.iter().map(film).collect::<Option<Vec<_>>>()?;
    let targets = a.targets.iter().map(film).collect::<Option<Vec<_>>>()?;
    let taken = |ports: FilmSprayPorts| {
        (0..residents.len()).any(|i| {
            w.participant_as::<WaterSpray, _>(i, |s| s.takes_from(ports.emit)) == Some(true)
        })
    };
    if sources.iter().any(|(ports, ..)| taken(*ports)) {
        return None;
    }
    let spray = WaterSpray::new(
        config,
        sources.into_iter().map(|(_, source, _)| source).collect(),
        targets.into_iter().map(|(.., target)| target).collect(),
    )
    .ok()?;
    let substeps = w.config.substeps;
    let work = spray_work(&spray, substeps)?.checked_add(residents_work(w, substeps)?)?;
    if work > RESIDENT_MAX_WORK {
        return None;
    }
    w.add_participant_typed(spray).ok()
}

/// The parcels in the air of the spray at participant `index`, seven numbers each: position (m),
/// velocity (m/s) and the water it carries as the depth over one cell of its films (m). `None`
/// when that participant is not a spray.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn water_spray_parcels(w: &PhysicsWorld, index: usize) -> Option<Vec<f64>> {
    w.participant_as::<WaterSpray, _>(index, |s| {
        let numbers = |p: &crate::water_spray::Parcel| {
            let ([x, y, z], [vx, vy, vz]) = (p.pos, p.vel);
            [x, y, z, vx, vy, vz, quanta_to_metres(p.quanta)].map(|v| v.to_f64())
        };
        s.parcels().iter().flat_map(numbers).collect()
    })
}

/// Where the water of the spray at participant `index` is, as `[started, landed, floor, escaped,
/// airborne, waiting]`, each as the depth over one cell of its films (m). `None` when that
/// participant is not a spray. Started = landed + floor + escaped + airborne; what the open edges
/// gave off until the substep before = started + waiting.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn water_spray_ledger(w: &PhysicsWorld, index: usize) -> Option<[f64; 6]> {
    w.participant_as::<WaterSpray, _>(index, |s| {
        let l = s.ledger();
        [
            l.emitted,
            l.landed,
            l.floor,
            l.escaped,
            l.airborne(),
            s.gathered(),
        ]
        .map(|q| quanta_to_metres(q).to_f64())
    })
}

/// Numbers a wheel of [`VehicleArgs::wheels`] takes.
#[cfg(any(feature = "wasm", test))]
pub(crate) const VEHICLE_WHEEL_VALUES: usize = 9;

/// Numbers a wheel has in [`vehicle_state`].
#[cfg(any(feature = "wasm", test))]
const VEHICLE_WHEEL_READS: usize = 8;

/// Units of work of one wheel in one substep on a plane. Measured in WebAssembly on an x86-64
/// server, 8 substeps, 4 to 32 wheels, ten manoeuvres of 240 steps, median time of a wheel in a
/// substep: 5 µs parked on the flat, 28 to 36 µs coasting, 187 µs in a turn with the handbrake,
/// 199 µs in the dearest (32 wheels, a bend at full throttle). The time goes with the sweeps
/// of the friction solve, 8 when coasting, about 40 in that bend (counted with 4 and 8 wheels).
/// The unit is that of [`NBODY_PAIR_WORK`], 598 / 5 ns. Single steps take longer: with four
/// wheels, 95 of 100 steps of every manoeuvre took at most 9 ms, the slowest 14.2 ms.
#[cfg(any(feature = "wasm", test))]
pub(crate) const VEHICLE_WHEEL_WORK: usize = 1670;

/// Units of work a height field adds to one wheel in one substep, whatever its spacing: 35 µs
/// more than on the plane, in the measurement of [`VEHICLE_WHEEL_WORK`].
#[cfg(any(feature = "wasm", test))]
const VEHICLE_FIELD_WORK: usize = 300;

/// Units of work of one step of a wheel's ray over a height field: 0.15 µs, from spacings of
/// 2 m to 1 cm in the same measurement.
#[cfg(any(feature = "wasm", test))]
pub(crate) const VEHICLE_PROBE_WORK: usize = 2;

/// The longest world step (s) a car's stiffness and masses are checked for, 1/30, taken in one
/// substep.
#[cfg(any(feature = "wasm", test))]
const VEHICLE_LONGEST_STEP: (i64, i64) = (1, 30);

/// The largest number of a car's settings; the car has limits of its own below it
/// ([`crate::vehicle_dynamics::participant::VehicleParticipantError`]).
#[cfg(any(feature = "wasm", test))]
const VEHICLE_MAX_VALUE: f64 = 1e8;

/// The arguments of [`add_vehicle`].
#[derive(Clone, Copy, Debug)]
#[cfg(any(feature = "wasm", test))]
pub(crate) struct VehicleArgs<'a> {
    /// Index of the chassis body now
    pub(crate) body: usize,
    /// Index of the static collider whose surface is the road
    pub(crate) ground: usize,
    /// [`VEHICLE_WHEEL_VALUES`] numbers a wheel: where its suspension is attached (y up,
    /// z forward from the centre of mass, m), radius (m), suspension length (m),
    /// spring (N for the whole length), damping (N s/m), largest steering angle (rad), driven
    /// (0 or 1)
    pub(crate) wheels: &'a [f64],
    /// Turns of the engine for one of the wheels, a gear each
    pub(crate) gears: &'a [f64],
    /// Torque of the engine at full throttle (N m)
    pub(crate) engine_torque: f64,
    /// Speed at which the engine cuts out (rpm)
    pub(crate) engine_rpm: f64,
    /// Brake torque on each wheel in front, on each behind, and of the handbrake on each
    /// behind (N m)
    pub(crate) brakes: [f64; 3],
    /// Anti-roll stiffness between the wheels of a pair (N)
    pub(crate) anti_roll: f64,
    /// Tyre force per slip, along and across (N)
    pub(crate) tyre: [f64; 2],
    /// Drag coefficient times frontal area (m²)
    pub(crate) drag_area: f64,
    /// 0 dry, 1 wet, 2 snow, 3 ice
    pub(crate) weather: u32,
}

/// The field a car added as participant `index` reads its driver from: one id of its own, from a
/// range the bindings use for nothing else. It follows from the index alone, so two worlds built
/// by the same calls have the same ids and the same digest.
#[cfg(any(feature = "wasm", test))]
fn vehicle_field(index: usize) -> Option<PortId> {
    let index = u32::try_from(index).ok()?;
    u32::from_be_bytes(*b"DV\0\0")
        .checked_add(index)
        .map(PortId::new)
}

/// The settings of the car `a` describes; what it leaves out is
/// [`DynamicVehicleConfig::passenger_car`]'s. `None` when a list has another length, a number
/// is not finite or past [`VEHICLE_MAX_VALUE`], the engine pulls backwards, or the law refuses
/// the tyre.
#[cfg(any(feature = "wasm", test))]
fn vehicle_config(a: &VehicleArgs<'_>) -> Option<DynamicVehicleConfig> {
    let n = a.wheels.len() / VEHICLE_WHEEL_VALUES;
    if a.wheels.len() % VEHICLE_WHEEL_VALUES != 0
        || !(1..=DYNAMIC_VEHICLE_MAX_WHEELS).contains(&n)
        || !(1..=VEHICLE_MAX_GEARS).contains(&a.gears.len())
    {
        return None;
    }
    let value = |x: f64| within(x, VEHICLE_MAX_VALUE);
    let mut wheels = Vec::with_capacity(n);
    for w in a.wheels.chunks_exact(VEHICLE_WHEEL_VALUES) {
        let driven = match w[8] {
            0.0 => false,
            1.0 => true,
            _ => return None,
        };
        wheels.push(WheelConfig {
            local_position: Vec3Fix::new(value(w[0])?, value(w[1])?, value(w[2])?),
            radius: value(w[3])?,
            suspension_rest: value(w[4])?,
            spring_stiffness: value(w[5])?,
            damping: value(w[6])?,
            max_steer_angle: value(w[7])?,
            driven,
            ..WheelConfig::default()
        });
    }
    let gears = a
        .gears
        .iter()
        .map(|g| value(*g))
        .collect::<Option<Vec<_>>>()?;
    let mut config = DynamicVehicleConfig::passenger_car();
    config.base.wheels = wheels;
    config.base.anti_roll_stiffness = value(a.anti_roll)?;
    let max_torque = value(a.engine_torque).filter(|t| !t.is_negative())?;
    let engine = EngineConfig {
        max_torque,
        max_rpm: value(a.engine_rpm)?,
        num_gears: gears.len(),
        ..EngineConfig::default()
    };
    config.powertrain = Powertrain::from_engine_config(&engine, &gears);
    config.brakes.max_torque_front = value(a.brakes[0])?;
    config.brakes.max_torque_rear = value(a.brakes[1])?;
    config.brakes.handbrake_torque = value(a.brakes[2])?;
    config.tire = TireModel::Brush(BrushTire::try_new(value(a.tyre[0])?, value(a.tyre[1])?).ok()?);
    config.aero.drag_area = value(a.drag_area)?;
    Some(config)
}

/// The most gears of a car added through the bindings.
#[cfg(any(feature = "wasm", test))]
const VEHICLE_MAX_GEARS: usize = 16;

/// The work of `car` in a step of `substeps` substeps.
#[cfg(any(feature = "wasm", test))]
fn vehicle_work(car: &DynamicVehicleParticipant, substeps: usize) -> Option<usize> {
    let wheels = car.vehicle().wheels.len();
    let road = match car.probe_steps()? {
        0 => 0,
        steps => steps
            .checked_mul(VEHICLE_PROBE_WORK)?
            .checked_add(wheels.checked_mul(VEHICLE_FIELD_WORK)?)?,
    };
    wheels
        .checked_mul(VEHICLE_WHEEL_WORK)?
        .checked_add(road)?
        .checked_mul(substeps.max(1))
}

/// Make the body `a.body` the chassis of a car on the surface of the static collider `a.ground`
/// ([`DynamicVehicleParticipant`]), standing at rest in first gear with nobody at the wheel.
/// `None`, and nothing changes, for: a body that does not exist, is not dynamic, already is the
/// chassis of a car or is outside the law's range; a collider that does not exist, is a triangle
/// mesh or a plane that does not face up; a list of a wrong length; a value outside the law's
/// limits, or so stiff and light a car that its tyre law could leave the range in a step of
/// [`VEHICLE_LONGEST_STEP`]; an unknown weather; more work than [`RESIDENT_MAX_WORK`] with the
/// residents already there; or a world with a fault recorded.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn add_vehicle(w: &mut PhysicsWorld, a: &VehicleArgs<'_>) -> Option<usize> {
    let body = w.bodies.get(a.body)?;
    if !body.is_dynamic() || !chassis_in_range(body) {
        return None;
    }
    let chassis = w.body_stable_id(a.body)?;
    let driven =
        |i| w.participant_as::<DynamicVehicleParticipant, _>(i, DynamicVehicleParticipant::chassis);
    if (0..w.participant_count()).any(|i| driven(i) == Some(chassis)) {
        return None;
    }
    let road = VehicleRoad::try_from(w.static_colliders_slice().get(a.ground)?).ok()?;
    let condition = RoadCondition {
        weather: match a.weather {
            0 => Weather::Dry,
            1 => Weather::Wet {
                water_depth_mm: Fix128::ZERO,
            },
            2 => Weather::Snow,
            3 => Weather::Ice,
            _ => return None,
        },
        ..RoadCondition::dry_asphalt()
    };
    let car = DynamicVehicle::new(vehicle_config(a)?);
    let field = vehicle_field(w.participant_count())?;
    let car = DynamicVehicleParticipant::try_new(car, chassis, road, condition)
        .ok()?
        .with_inputs(field);
    if !car.fits(Fix128::from_ratio(
        VEHICLE_LONGEST_STEP.0,
        VEHICLE_LONGEST_STEP.1,
    )) {
        return None;
    }
    let substeps = w.config.substeps;
    let work = vehicle_work(&car, substeps)?.checked_add(residents_work(w, substeps)?)?;
    if work > RESIDENT_MAX_WORK {
        return None;
    }
    let layout = FieldLayout::Channels {
        count: DYNAMIC_VEHICLE_INPUTS,
    };
    w.add_participant_with_fields(car, vec![(field, layout, FieldMode::Replace)])
}

/// Set what the driver of the car at participant `index` does, from the next step on: throttle,
/// brake and handbrake (0 to 1), steering (-1 to 1, positive towards the body's x axis) and the gear (0 the
/// first). `false`, and nothing changes, when that participant is not a car, a value is out of
/// its range or the car has no such gear.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn drive_vehicle(
    w: &mut PhysicsWorld,
    index: usize,
    pedals: [f64; 3],
    steering: f64,
    gear: u32,
) -> bool {
    let gears = w.participant_as::<DynamicVehicleParticipant, _>(index, |car| {
        car.vehicle().config.powertrain.gear_ratios.len()
    });
    if !gears.is_some_and(|n| usize::try_from(gear).is_ok_and(|g| g < n))
        || !pedals.iter().all(|p| (0.0..=1.0).contains(p))
        || !(-1.0..=1.0).contains(&steering)
    {
        return false;
    }
    let mut values = [Fix128::ZERO; DYNAMIC_VEHICLE_INPUTS];
    values[DYNAMIC_VEHICLE_INPUT_THROTTLE] = Fix128::from_f64(pedals[0]);
    values[DYNAMIC_VEHICLE_INPUT_BRAKE] = Fix128::from_f64(pedals[1]);
    values[DYNAMIC_VEHICLE_INPUT_HANDBRAKE] = Fix128::from_f64(pedals[2]);
    values[DYNAMIC_VEHICLE_INPUT_STEERING] = Fix128::from_f64(steering);
    values[DYNAMIC_VEHICLE_INPUT_GEAR] = Fix128::from_int(i64::from(gear));
    vehicle_field(index).is_some_and(|field| w.set_field(field, &values).is_ok())
}

/// The car at participant `index` as the last substep left it: engine speed (rpm) and gear, then
/// for every wheel whether it touches the road (0 or 1), how far its suspension is pressed (0 to
/// 1), its load (N), steering angle (rad), spin (rad/s), angle turned (rad) and tyre force along
/// and across (N). `None` when that participant is not a car.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn vehicle_state(w: &PhysicsWorld, index: usize) -> Option<Vec<f64>> {
    w.participant_as::<DynamicVehicleParticipant, _>(index, |car| {
        let v = car.vehicle();
        let mut out = Vec::with_capacity(2 + VEHICLE_WHEEL_READS * v.wheels.len());
        out.push(v.engine_rpm.to_f64());
        out.push(v.config.powertrain.current_gear as f64);
        for s in &v.wheels {
            let numbers: [f64; VEHICLE_WHEEL_READS] = [
                f64::from(u8::from(s.grounded)),
                s.compression.to_f64(),
                s.normal_load.to_f64(),
                s.steer_angle.to_f64(),
                s.omega.to_f64(),
                s.spin_angle.to_f64(),
                s.longitudinal_force.to_f64(),
                s.lateral_force.to_f64(),
            ];
            out.extend_from_slice(&numbers);
        }
        out
    })
}

/// The moments of inertia (kg m²) a body may be given, 10⁻⁶ to 10¹².
#[cfg(any(feature = "wasm", test))]
const BODY_INERTIAS: core::ops::RangeInclusive<f64> = 1e-6..=1e12;

/// Set the moments of inertia of a body about its own x, y and z axes (kg m²). `false`, and
/// nothing changes, for a body that does not exist or has no mass to move, or a moment outside
/// [`BODY_INERTIAS`].
#[cfg(any(feature = "wasm", test))]
pub(crate) fn set_body_inertia(w: &mut PhysicsWorld, body: usize, moments: [f64; 3]) -> bool {
    let Some(b) = w.bodies.get_mut(body) else {
        return false;
    };
    if !b.is_dynamic() || b.inv_mass.is_zero() || !moments.iter().all(|m| BODY_INERTIAS.contains(m))
    {
        return false;
    }
    let [x, y, z] = moments.map(|m| Fix128::ONE / Fix128::from_f64(m));
    b.inv_inertia = Vec3Fix::new(x, y, z);
    true
}

/// What [`WAVE_FIELD_WORK_DIVISOR`] lattice steps of one cell cost, in the work of
/// [`RESIDENT_MAX_WORK`]: 51/64 of a unit is 95 ns. In WebAssembly on a 2.8 GHz x86-64 server a
/// cell takes 54 ns in an empty closed field, 77 ns in one of 128 by 128 with glass, metal and
/// open edges, and 95 ns in a narrow one (1024 by 24), where the open edges are most of it
/// (medians of 240 frames of `examples/wave_field_step_time.rs`, the highest of three rounds).
#[cfg(any(feature = "wasm", test))]
pub(crate) const WAVE_FIELD_CELL_WORK: usize = 51;

/// What [`WAVE_FIELD_WORK_DIVISOR`] lattice steps of one driven node cost, beside its cell:
/// 34 ns. A node takes 32 to 54 ns; only the narrow fields, at 32 and 33 ns, leave no room under
/// the charge for their cells. Over the 30 measured fields the median is at most 1.0004 of the
/// charge for cells and nodes together.
#[cfg(any(feature = "wasm", test))]
pub(crate) const WAVE_FIELD_NODE_WORK: usize = 18;

/// The weights of a wave field are fractions: a cell costs less than one unit a lattice step.
/// Only the sum over a field is rounded, up.
#[cfg(any(feature = "wasm", test))]
pub(crate) const WAVE_FIELD_WORK_DIVISOR: usize = 64;

/// The frame (s) a wave field is counted for when it is added.
#[cfg(any(feature = "wasm", test))]
const WAVE_FIELD_FRAME: (i64, i64) = (1, 60);

/// The work of `field` in a world step: in one of `dt` as the field stands, or with `None` the
/// most a frame of [`WAVE_FIELD_FRAME`] can take, one lattice step more than fit into it,
/// because the field may owe nearly a whole one from the frame before.
#[cfg(any(feature = "wasm", test))]
fn wave_field_work(field: &WaveFieldParticipant, dt: Option<Fix128>) -> Option<usize> {
    let steps = match dt {
        Some(dt) => usize::try_from(field.steps_due(dt)?).ok()?,
        None => {
            let frame = Fix128::from_ratio(WAVE_FIELD_FRAME.0, WAVE_FIELD_FRAME.1);
            usize::try_from((frame / field.lattice_step()).hi)
                .ok()?
                .checked_add(1)?
        }
    };
    let (nx, nz, _) = field.grid().dims();
    let nodes: usize = field.sources().iter().map(|s| s.nodes).sum();
    let step = nx
        .checked_mul(nz)?
        .checked_mul(WAVE_FIELD_CELL_WORK)?
        .checked_add(nodes.checked_mul(WAVE_FIELD_NODE_WORK)?)?;
    Some(step.checked_mul(steps)?.div_ceil(WAVE_FIELD_WORK_DIVISOR))
}

/// The arguments of [`add_wave_field`].
#[derive(Clone, Copy, Debug)]
#[cfg(any(feature = "wasm", test))]
pub(crate) struct WaveFieldArgs<'a> {
    pub(crate) nx: usize,
    pub(crate) nz: usize,
    pub(crate) cell: f64,
    pub(crate) speed: f64,
    pub(crate) open: [bool; 2],
    pub(crate) eps: &'a [f64],
    pub(crate) sigma: &'a [f64],
    /// [`WAVE_SOURCE_VALUES`] numbers a source: first node along x and z, axis, nodes,
    /// amplitude, period
    pub(crate) sources: &'a [f64],
}

/// The numbers a source of a wave field takes in [`WaveFieldArgs::sources`].
#[cfg(any(feature = "wasm", test))]
const WAVE_SOURCE_VALUES: usize = 6;

/// The largest number a wave field reads, 2⁴⁰; its own limits are narrower.
#[cfg(any(feature = "wasm", test))]
const WAVE_MAX_VALUE: f64 = 1_099_511_627_776.0;

/// Add a flat field of waves at rest as a resident of the world ([`WaveFieldParticipant`]).
/// `None`, and nothing changes, for what [`WaveFieldParticipant::new`] refuses, a list of a wrong
/// length, a number that is not finite, a node number or an axis that is no whole number in its
/// range; more work than [`RESIDENT_MAX_WORK`] with the residents already there; or a world with
/// a fault recorded.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn add_wave_field(w: &mut PhysicsWorld, a: &WaveFieldArgs<'_>) -> Option<usize> {
    let cells = a.nx.checked_mul(a.nz)?;
    // one lattice step at the least, before anything is copied
    let least = cells.checked_mul(WAVE_FIELD_CELL_WORK)? / WAVE_FIELD_WORK_DIVISOR;
    let whole = |list: &[f64]| list.is_empty() || list.len() == cells;
    if least > RESIDENT_MAX_WORK
        || !whole(a.eps)
        || !whole(a.sigma)
        || a.sources.len() % WAVE_SOURCE_VALUES != 0
        || a.sources.len() / WAVE_SOURCE_VALUES > WAVE_FIELD_MAX_SOURCES
    {
        return None;
    }
    let value = |x: f64| within(x, WAVE_MAX_VALUE);
    let list = |l: &[f64]| l.iter().map(|x| value(*x)).collect::<Option<Vec<_>>>();
    let count = |x: f64| {
        ((0.0..=WAVE_FIELD_MAX_SIDE as f64).contains(&x) && x.fract() == 0.0).then_some(x as usize)
    };
    let mut sources = Vec::with_capacity(a.sources.len() / WAVE_SOURCE_VALUES);
    for s in a.sources.chunks_exact(WAVE_SOURCE_VALUES) {
        sources.push(WaveSource {
            x: count(s[0])?,
            z: count(s[1])?,
            along: match count(s[2])? {
                0 => WaveAxis::X,
                1 => WaveAxis::Z,
                _ => return None,
            },
            nodes: count(s[3])?,
            amplitude: value(s[4])?,
            period: value(s[5])?,
        });
    }
    let field = WaveFieldParticipant::new(&WaveFieldConfig {
        nx: a.nx,
        nz: a.nz,
        cell: value(a.cell)?,
        speed: value(a.speed)?,
        open_x: a.open[0],
        open_z: a.open[1],
        eps: list(a.eps)?,
        sigma: list(a.sigma)?,
        sources,
    })
    .ok()?;
    let substeps = w.config.substeps;
    let work = wave_field_work(&field, None)?.checked_add(residents_work(w, substeps)?)?;
    if work > RESIDENT_MAX_WORK {
        return None;
    }
    w.add_participant_typed(field).ok()
}

/// Give source `source` of the wave field at participant `index` another amplitude and period
/// ([`WaveFieldParticipant::drive`]). `false`, and nothing changes, when it refuses, that
/// participant is not a wave field or the world has a fault recorded.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn drive_wave(
    w: &mut PhysicsWorld,
    index: usize,
    source: usize,
    amplitude: f64,
    period: f64,
) -> bool {
    let value = |x: f64| within(x, WAVE_MAX_VALUE);
    let Some((amplitude, period)) = value(amplitude).zip(value(period)) else {
        return false;
    };
    w.with_participant_mut::<WaveFieldParticipant, _>(index, |f| {
        f.drive(source, amplitude, period).is_ok()
    })
    .unwrap_or(false)
}

/// The field at every node of the wave field at participant `index`, `(nx + 1)(nz + 1)` values,
/// node `(x, z)` at `x + (nx + 1) z`. `None` when that participant is not a wave field.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn wave_field(w: &PhysicsWorld, index: usize) -> Option<Vec<f64>> {
    w.participant_as::<WaveFieldParticipant, _>(index, |f| {
        let (nx, nz, _) = f.grid().dims();
        (0..=nz)
            .flat_map(|z| (0..=nx).map(move |x| (x, z)))
            .map(|(x, z)| f.field(x, z).map(Fix128::to_f64))
            .collect()
    })?
}

/// Lattice steps taken, time owed (s) and time of a lattice step (s) of the wave field at
/// participant `index`, `None` when that participant is not a wave field.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn wave_state(w: &PhysicsWorld, index: usize) -> Option<[f64; 3]> {
    w.participant_as::<WaveFieldParticipant, _>(index, |f| {
        [
            f.steps() as f64,
            f.owed().to_f64(),
            f.lattice_step().to_f64(),
        ]
    })
}

/// What [`SOFT_BLOCK_WORK_DIVISOR`] of each count of [`Layout::most_work`] cost, in the work of
/// [`RESIDENT_MAX_WORK`]: fitted to the median step in WebAssembly of 24 shapes in the air, lying
/// on a large side and standing on the smallest (`examples/soft_block_step_time.rs`, 82 medians
/// from two kinds of processor), so that none is charged less than it measured; the charge is
/// 1.00 to 1.15 times the time.
#[cfg(any(feature = "wasm", test))]
const SOFT_BLOCK_WEIGHTS: [u64; 5] = [112_684, 101, 67, 117, 123];

/// The weights of a soft block are fractions; only the sum over a block is rounded, up.
#[cfg(any(feature = "wasm", test))]
const SOFT_BLOCK_WORK_DIVISOR: u64 = 1024;

/// The work of one step of a soft block of `cubes`, `None` for sides it does not take. Counted
/// with as many touching vertices as the step may take, whatever the block does.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn soft_block_work(cubes: [usize; 3]) -> Option<usize> {
    if !cubes.iter().all(|n| (1..=SOFT_BLOCK_MAX_SIDE).contains(n)) {
        return None;
    }
    let counts = Layout::of(cubes).most_work();
    let sum: u64 = counts
        .iter()
        .zip(SOFT_BLOCK_WEIGHTS)
        .map(|(n, w)| n * w)
        .sum();
    usize::try_from(sum.div_ceil(SOFT_BLOCK_WORK_DIVISOR)).ok()
}

/// The arguments of [`add_soft_block`].
#[derive(Clone, Copy, Debug)]
#[cfg(any(feature = "wasm", test))]
pub(crate) struct SoftBlockArgs {
    pub(crate) cubes: [usize; 3],
    pub(crate) cell: f64,
    pub(crate) corner: [f64; 3],
    pub(crate) young: f64,
    pub(crate) poisson: f64,
    pub(crate) density: f64,
    pub(crate) damping: f64,
    pub(crate) friction: f64,
}

/// The largest number a soft block reads, 2⁴⁰; its own limits are narrower.
#[cfg(any(feature = "wasm", test))]
const SOFT_MAX_VALUE: f64 = 1_099_511_627_776.0;

#[cfg(any(feature = "wasm", test))]
fn soft_vector(v: [f64; 3]) -> Option<Vec3Fix> {
    let [x, y, z] = v.map(|x| within(x, SOFT_MAX_VALUE));
    Some(Vec3Fix::new(x?, y?, z?))
}

/// Add a soft block at rest over a ground at height 0 as a resident of the world
/// ([`SoftBlockParticipant`]). `None`, and nothing changes, for what
/// [`SoftBlockParticipant::new`] refuses, a number that is not finite, a block the world's
/// gravity would press flat, more work than [`RESIDENT_MAX_WORK`] with the residents already
/// there, or a world with a fault recorded.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn add_soft_block(w: &mut PhysicsWorld, a: &SoftBlockArgs) -> Option<usize> {
    // before anything is built
    let substeps = w.config.substeps;
    let work = soft_block_work(a.cubes)?.checked_add(residents_work(w, substeps)?)?;
    if work > RESIDENT_MAX_WORK {
        return None;
    }
    let value = |x: f64| within(x, SOFT_MAX_VALUE);
    let block = SoftBlockParticipant::new(&SoftBlockConfig {
        cubes: a.cubes,
        cell: value(a.cell)?,
        corner: soft_vector(a.corner)?,
        ground: Fix128::ZERO,
        young: value(a.young)?,
        poisson: value(a.poisson)?,
        density: value(a.density)?,
        damping: value(a.damping)?,
        friction: value(a.friction)?,
    })
    .ok()?;
    block.check_weight(w.config.gravity).ok()?;
    w.add_participant_typed(block).ok()
}

/// The places of the vertices of the soft block at participant `index`, x, y and z of one after
/// the other (m). `None` when that participant is not a soft block.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn soft_block_positions(w: &PhysicsWorld, index: usize) -> Option<Vec<f64>> {
    w.participant_as::<SoftBlockParticipant, _>(index, |b| {
        b.places()
            .flat_map(|p| [p.x, p.y, p.z].map(Fix128::to_f64))
            .collect()
    })
}

/// The outer triangles of the soft block at participant `index`, three vertex numbers each.
/// `None` when that participant is not a soft block.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn soft_block_surface(w: &PhysicsWorld, index: usize) -> Option<Vec<u32>> {
    w.participant_as::<SoftBlockParticipant, _>(index, |b| {
        let corners = b.surface();
        corners.iter().flatten().map(|&n| n as u32).collect()
    })
}

/// Add `velocity` to the vertices of the soft block at participant `index` within `radius` of
/// `centre` ([`SoftBlockParticipant::poke`]); gives their number. `None`, and nothing changes,
/// when it refuses, that participant is not a soft block or the world has a fault recorded.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn poke_soft_block(
    w: &mut PhysicsWorld,
    index: usize,
    centre: [f64; 3],
    radius: f64,
    velocity: [f64; 3],
) -> Option<usize> {
    let (centre, velocity) = (soft_vector(centre)?, soft_vector(velocity)?);
    let radius = within(radius, SOFT_MAX_VALUE)?;
    w.with_participant_mut::<SoftBlockParticipant, _>(index, |b| {
        b.poke(centre, radius, velocity).ok()
    })
    .ok()?
}

/// The heaviest drag medium (kg)
#[cfg(any(feature = "wasm", test))]
const MEDIUM_MAX_MASS: f64 = 1_073_741_824.0;
/// The lightest drag medium (kg)
#[cfg(any(feature = "wasm", test))]
const MEDIUM_MIN_MASS: f64 = 1.0 / 1024.0;
/// The largest speed of a drag medium along an axis when it is added (m/s)
#[cfg(any(feature = "wasm", test))]
const MEDIUM_MAX_SPEED: f64 = 1000.0;
/// The largest drag coefficient (kg/s)
#[cfg(any(feature = "wasm", test))]
const MEDIUM_MAX_COEFFICIENT: f64 = 1_048_576.0;
/// The most bodies one drag medium reaches
#[cfg(any(feature = "wasm", test))]
const MEDIUM_MAX_BODIES: usize = 256;
/// The frame the drag is checked for when a medium is added or the substeps change (s)
#[cfg(any(feature = "wasm", test))]
const MEDIUM_FRAME: (i64, i64) = (1, 60);
/// Units of work of one coupled body of a drag medium in one substep. In WebAssembly on an
/// x86-64 server a body takes 612 to 963 ns, the medium counted as one body more, the most with
/// 16 media of 16 bodies each (medians of 200 frames, `examples/drag_medium_step_time.rs`); 9
/// units are 1076 ns, 1.12 to 1.76 times that.
#[cfg(any(feature = "wasm", test))]
const MEDIUM_COUPLING_WORK: usize = 9;
/// Units of work of the medium itself in one substep: one body more
#[cfg(any(feature = "wasm", test))]
const MEDIUM_WORK: usize = MEDIUM_COUPLING_WORK;

/// The work of a drag medium that reaches `bodies` bodies in a step of `substeps` substeps.
#[cfg(any(feature = "wasm", test))]
fn medium_work(bodies: usize, substeps: usize) -> Option<usize> {
    bodies
        .checked_mul(MEDIUM_COUPLING_WORK)?
        .checked_add(MEDIUM_WORK)?
        .checked_mul(substeps.max(1))
}

/// Why the drag media of the world, and `new` with them, can't take a step of `dt` in
/// `substeps` substeps ([`DragMedium::check_step`]). `None` when they can.
#[cfg(any(feature = "wasm", test))]
fn media_overshoot(
    w: &PhysicsWorld,
    dt: Fix128,
    substeps: usize,
    new: Option<&DragMedium>,
) -> Option<DragOvershoot> {
    let media: Vec<usize> = (0_usize..)
        .zip(w.participant_kinds())
        .filter_map(|(i, kind)| (kind == DRAG_MEDIUM_KIND).then_some(i))
        .collect();
    if media.is_empty() && new.is_none() {
        return None;
    }
    // the substep as the world forms it
    let h = dt / Fix128::from_int(i64::try_from(substeps.max(1)).unwrap_or(i64::MAX));
    let mut shares = vec![Fix128::ZERO; w.bodies.len()];
    let mut check = |m: &DragMedium| m.check_step(&w.bodies, h, &mut shares).err();
    media
        .into_iter()
        .find_map(|i| w.participant_as::<DragMedium, _>(i, &mut check)?)
        .or_else(|| check(new?))
}

/// [`media_overshoot`] of the world as it is, in a frame of [`MEDIUM_FRAME`] with `substeps`.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn frame_overshoot(w: &PhysicsWorld, substeps: usize) -> Option<DragOvershoot> {
    let frame = Fix128::from_ratio(MEDIUM_FRAME.0, MEDIUM_FRAME.1);
    media_overshoot(w, frame, substeps, None)
}

/// Units of work of one gas step whatever the tube, and of each of its cells: at or over the
/// largest median of every length measured, 4 to [`GAS_PAGE_MAX_CELLS`] cells
/// (`examples/gas_tube_step_time.rs`). Single steps can take longer: medians are charged
#[cfg(any(feature = "wasm", test))]
const GAS_STEP_WORK: usize = 361;
#[cfg(any(feature = "wasm", test))]
const GAS_CELL_WORK: usize = 65;
/// The most cells of a tube added here: longer ones weren't timed
#[cfg(any(feature = "wasm", test))]
const GAS_PAGE_MAX_CELLS: usize = 512;
/// The work of one gas step of `tube`.
#[cfg(any(feature = "wasm", test))]
fn gas_step_work(tube: &GasTubeParticipant) -> usize {
    GAS_STEP_WORK + tube.cells().len() * GAS_CELL_WORK
}
/// The frame the work of a gas tube is counted for when one is added, heated or the substeps
/// change (s), and how many times faster than now its waves are taken to be in it
#[cfg(any(feature = "wasm", test))]
const GAS_FRAME: (i64, i64) = (1, 60);
#[cfg(any(feature = "wasm", test))]
const GAS_FASTER: i64 = 2;
/// The largest number a gas tube is given: past every limit of [`GasTubeParticipant`]
#[cfg(any(feature = "wasm", test))]
const GAS_MAX_VALUE: f64 = 1_073_741_824.0;

/// The gas steps `tube` would take in a step of `dt` if its waves kept their speed, `None` for
/// the frame of [`GAS_FRAME`] with waves [`GAS_FASTER`] times as fast. 0 for a gas that stopped.
#[cfg(any(feature = "wasm", test))]
fn gas_steps(tube: &GasTubeParticipant, dt: Option<Fix128>) -> Option<usize> {
    if tube.stopped().is_some() {
        return Some(0);
    }
    let steps = match dt {
        Some(dt) => (tube.owed().checked_add(dt)? / tube.next_step()).hi,
        None => {
            let frame = Fix128::from_ratio(GAS_FRAME.0 * GAS_FASTER, GAS_FRAME.1);
            (frame / tube.next_step()).hi.checked_add(1)?
        }
    };
    usize::try_from(steps).ok()
}

/// The work of [`gas_steps`].
#[cfg(any(feature = "wasm", test))]
fn gas_work(tube: &GasTubeParticipant, dt: Option<Fix128>) -> Option<usize> {
    gas_steps(tube, dt)?.checked_mul(gas_step_work(tube))
}

/// Give each gas tube the gas steps it may try in a step of `dt`: how many it needs is known
/// only while it runs, since the waves change their speed and a step may need a second try.
/// Each tube may try the steps it takes at its present speed, and what the residents' work then
/// leaves is split among the tubes by those steps (a tube that takes none counts as one step).
/// Only for a step [`too_long_for_clocks`] let pass.
#[cfg(any(feature = "wasm", test))]
fn limit_gas_tubes(w: &mut PhysicsWorld, dt: Fix128) -> Option<()> {
    let mut tubes = Vec::new();
    for (index, kind) in w.participant_kinds().into_iter().enumerate() {
        if kind == GAS_TUBE_PARTICIPANT_KIND {
            let (own, step) = w.participant_as::<GasTubeParticipant, _>(index, |g| {
                Some((gas_work(g, Some(dt))?, gas_step_work(g)))
            })??;
            tubes.push((index, own, step));
        }
    }
    if tubes.is_empty() {
        return Some(());
    }
    let substeps = w.config.substeps;
    let all = residents_work_in(w, substeps, Some(dt))?;
    let spare = RESIDENT_MAX_WORK.checked_sub(all)?;
    let shares: usize = tubes.iter().map(|t| t.1.max(t.2)).sum();
    for (index, own, step) in tubes {
        // both factors are at most the budget or a tube's one step, far inside 64 bits
        let share = spare as u64 * own.max(step) as u64 / shares as u64;
        let tries = (own as u64 + share) / step as u64;
        w.with_participant_mut::<GasTubeParticipant, _>(index, |g| g.set_try_limit(tries))
            .ok()?;
    }
    Some(())
}

/// The arguments of [`add_gas_tube`].
#[derive(Clone, Copy, Debug)]
#[cfg(any(feature = "wasm", test))]
pub(crate) struct GasTubeArgs<'a> {
    pub(crate) cell: f64,
    pub(crate) speed: f64,
    pub(crate) gamma: f64,
    pub(crate) density: &'a [f64],
    pub(crate) velocity: &'a [f64],
    pub(crate) pressure: &'a [f64],
    pub(crate) open: [bool; 2],
}

/// Add a tube of gas ([`GasTubeParticipant`]). `None`, and nothing changes, for lists that
/// differ in length or name more than [`GAS_PAGE_MAX_CELLS`] cells, what
/// [`GasTubeParticipant::new`] refuses, a number that is not finite, more work than
/// [`RESIDENT_MAX_WORK`] in a frame of [`GAS_FRAME`] with the residents already there, or a world
/// with a fault recorded.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn add_gas_tube(w: &mut PhysicsWorld, a: &GasTubeArgs<'_>) -> Option<usize> {
    let n = a.density.len();
    if w.fault().is_some()
        || a.velocity.len() != n
        || a.pressure.len() != n
        || !(GAS_TUBE_MIN_CELLS..=GAS_PAGE_MAX_CELLS).contains(&n)
    {
        return None;
    }
    let value = |x: f64| within(x, GAS_MAX_VALUE);
    let gas = a.density.iter().zip(a.velocity).zip(a.pressure);
    let gas = gas
        .map(|((&rho, &u), &p)| {
            Some(Primitive {
                rho: value(rho)?,
                u: value(u)?,
                p: value(p)?,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    let tube = GasTubeParticipant::new(&GasTubeConfig {
        cell: value(a.cell)?,
        speed: value(a.speed)?,
        gamma: value(a.gamma)?,
        open_left: a.open[0],
        open_right: a.open[1],
        gas,
    })
    .ok()?;
    let substeps = w.config.substeps;
    let work = gas_work(&tube, None)?.checked_add(residents_work(w, substeps)?)?;
    if work > RESIDENT_MAX_WORK {
        return None;
    }
    w.add_participant_typed(tube).ok()
}

/// Why a heat pulse was not taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(any(feature = "wasm", test))]
pub(crate) enum HeatRefusal {
    /// By the rule of the gas
    Gas(GasPulseError),
    /// The gas would then take more work than the residents may
    Work,
}

#[cfg(any(feature = "wasm", test))]
impl HeatRefusal {
    /// The word a page can compare, plain lower case as [`GasStop::name`](crate::gas_tube::GasStop::name)
    /// and with its meanings.
    pub(crate) const fn kind(self) -> &'static str {
        match self {
            Self::Gas(GasPulseError::Cell) => "cell",
            Self::Gas(GasPulseError::Energy) => "energy",
            Self::Gas(GasPulseError::TooThin) => "thin",
            Self::Gas(GasPulseError::TooStrong) => "strong",
            Self::Gas(GasPulseError::TooMuchEnergy) => "full",
            Self::Gas(GasPulseError::OutOfRange) => "range",
            Self::Gas(GasPulseError::Stopped(_)) => "stopped",
            Self::Work => "work",
        }
    }
}

#[cfg(any(feature = "wasm", test))]
impl core::fmt::Display for HeatRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Gas(why) => why.fmt(f),
            Self::Work => write!(
                f,
                "the gas would then need too many steps, the residents may take at most {RESIDENT_MAX_WORK} units of work"
            ),
        }
    }
}

/// Put `energy` into cell `cell` of the gas tube at participant `index`
/// ([`GasTubeParticipant::heat`]). `None` when that participant is not one or the world has a
/// fault recorded; on a refusal the gas is as it was.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn heat_gas(
    w: &mut PhysicsWorld,
    index: usize,
    cell: usize,
    energy: f64,
) -> Option<Result<(), HeatRefusal>> {
    if w.fault().is_some() {
        return None;
    }
    let mut hot = w.participant_as::<GasTubeParticipant, _>(index, Clone::clone)?;
    let Some(energy) = within(energy, GAS_MAX_VALUE) else {
        return Some(Err(HeatRefusal::Gas(GasPulseError::Energy)));
    };
    let before = gas_work(&hot, None);
    if let Err(why) = hot.heat(cell, energy) {
        return Some(Err(HeatRefusal::Gas(why)));
    }
    let substeps = w.config.substeps;
    let work = residents_work(w, substeps)
        .zip(before)
        .and_then(|(all, before)| (all - before).checked_add(gas_work(&hot, None)?));
    if work.is_none_or(|n| n > RESIDENT_MAX_WORK) {
        return Some(Err(HeatRefusal::Work));
    }
    w.with_participant_mut::<GasTubeParticipant, _>(index, |g| *g = hot)
        .ok()?;
    Some(Ok(()))
}

/// The density of every cell of the gas tube at participant `index` from left to right, then
/// every speed, then every pressure. `None` when that participant is not one.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn gas_tube(w: &PhysicsWorld, index: usize) -> Option<Vec<f64>> {
    let gas = w.participant_as::<GasTubeParticipant, _>(index, GasTubeParticipant::gas)?;
    let list = |of: fn(&Primitive) -> Fix128| gas.iter().map(move |w| of(w).to_f64());
    Some(
        list(|w| w.rho)
            .chain(list(|w| w.u))
            .chain(list(|w| w.p))
            .collect(),
    )
}

/// Clock (s), time owed (s), length of the next gas step (s), gas steps, second tries and heat
/// added of the gas tube at participant `index`, and why it stopped. `None` when that
/// participant is not one.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn gas_state(
    w: &PhysicsWorld,
    index: usize,
) -> Option<([f64; 6], Option<crate::gas_tube::GasStop>)> {
    w.participant_as::<GasTubeParticipant, _>(index, |g| {
        let numbers = [
            g.time().to_f64(),
            g.owed().to_f64(),
            g.next_step().to_f64(),
            g.steps() as f64,
            g.second_tries() as f64,
            g.heat_added().to_f64(),
        ];
        (numbers, g.stopped())
    })
}

/// Units of work, in 1/1024, of a step of a melting box: for each cell, for each cell at a held
/// wall, once for each such wall, and for the step itself. The least that no time measured is
/// above, a time being the middle one of three rounds (`examples/melting_box_step_time.rs`), in
/// six runs on four kinds of processor, and 10 % more, since machines differ
#[cfg(any(feature = "wasm", test))]
const MELT_STEP_WEIGHTS: [usize; 3] = [348, 31, 11_719];
/// The frame the steps of a melting box are counted for when one is added or the substeps
/// change (s)
#[cfg(any(feature = "wasm", test))]
const MELT_FRAME: (i64, i64) = (1, 60);
/// The largest number a melting box is given: past every limit of [`MeltingBoxParticipant`]
/// but that of the heat put in, which it takes up to this
#[cfg(any(feature = "wasm", test))]
const MELT_MAX_VALUE: f64 = 1_152_921_504_606_846_976.0;

/// The work of one step of a box with `cells`, `held` telling which walls are held.
#[cfg(any(feature = "wasm", test))]
fn melt_step_work(cells: [usize; 3], held: [bool; 6]) -> Option<usize> {
    let all = cells
        .into_iter()
        .try_fold(1_usize, |all, n| all.checked_mul(n))?;
    let at_walls: usize = held
        .into_iter()
        .enumerate()
        .filter(|(_, held)| *held)
        .map(|(wall, _)| all / cells[wall / 2].max(1))
        .sum();
    let sum = [all, at_walls, 1]
        .into_iter()
        .zip(MELT_STEP_WEIGHTS)
        .try_fold(0_usize, |sum, (n, w)| sum.checked_add(n.checked_mul(w)?))?;
    Some(sum.div_ceil(1024))
}

/// The work of the steps `melting` takes in a step of `dt`, `None` for the most a frame of
/// [`MELT_FRAME`] can take.
#[cfg(any(feature = "wasm", test))]
fn melt_work(melting: &MeltingBoxParticipant, dt: Option<Fix128>) -> Option<usize> {
    let steps = match dt {
        Some(dt) => usize::try_from(melting.steps_due(dt)?).ok()?,
        None => {
            // in seconds of the box, and one step that may be owed from the frame before
            let frame = melting.pace() * Fix128::from_ratio(MELT_FRAME.0, MELT_FRAME.1);
            usize::try_from((frame / melting.step_length()).hi.checked_add(1)?).ok()?
        }
    };
    let held = melting.walls().map(|wall| wall.is_some());
    melt_step_work(melting.cells(), held)?.checked_mul(steps)
}

/// The arguments of [`add_melting_box`].
#[derive(Clone, Copy, Debug)]
#[cfg(any(feature = "wasm", test))]
pub(crate) struct MeltingBoxArgs<'a> {
    pub(crate) cells: [usize; 3],
    pub(crate) cell: f64,
    /// Conductivity and capacity
    pub(crate) solid: [f64; 2],
    pub(crate) liquid: [f64; 2],
    pub(crate) latent_heat: f64,
    pub(crate) melting_point: f64,
    pub(crate) pace: f64,
    pub(crate) walls: [Option<f64>; 6],
    pub(crate) temperatures: &'a [f64],
}

/// Add a melting box ([`MeltingBoxParticipant`]). `Ok(None)`, and nothing changes, for what
/// [`MeltingBoxParticipant::new`] refuses, a number that is not finite, more work than
/// [`RESIDENT_MAX_WORK`] in a frame of [`MELT_FRAME`] with the residents already there, or a
/// world with a fault recorded.
///
/// # Errors
///
/// [`MeltingBoxError::Small`] for too little solid at the start; nothing changes.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn add_melting_box(
    w: &mut PhysicsWorld,
    a: &MeltingBoxArgs<'_>,
) -> Result<Option<usize>, MeltingBoxError> {
    let axis = MELTING_BOX_MIN_CELLS..=MELTING_BOX_MAX_CELLS;
    if w.fault().is_some()
        || !a.cells.iter().all(|n| axis.contains(n))
        || a.temperatures.len() != a.cells.iter().product::<usize>()
    {
        return Ok(None);
    }
    let Some(config) = melting_box_config(a) else {
        return Ok(None);
    };
    let melting = match MeltingBoxParticipant::new(&config) {
        Err(why @ MeltingBoxError::Small) => return Err(why),
        Err(_) => return Ok(None),
        Ok(melting) => melting,
    };
    let substeps = w.config.substeps;
    let work = residents_work(w, substeps)
        .zip(melt_work(&melting, None))
        .and_then(|(all, own)| all.checked_add(own));
    if work.is_none_or(|n| n > RESIDENT_MAX_WORK) {
        return Ok(None);
    }
    Ok(w.add_participant_typed(melting).ok())
}

/// The arguments in fixed point, `None` when one of them is not a number it can hold.
#[cfg(any(feature = "wasm", test))]
fn melting_box_config(a: &MeltingBoxArgs<'_>) -> Option<MeltingBoxConfig> {
    let value = |x: f64| within(x, MELT_MAX_VALUE);
    let of = |[conductivity, capacity]: [f64; 2]| {
        Some(HeatProperties {
            conductivity: value(conductivity)?,
            capacity: value(capacity)?,
        })
    };
    let mut walls = [None; 6];
    for (wall, held) in walls.iter_mut().zip(a.walls) {
        if let Some(t) = held {
            *wall = Some(value(t)?);
        }
    }
    Some(MeltingBoxConfig {
        cells: a.cells,
        cell: value(a.cell)?,
        solid: of(a.solid)?,
        liquid: of(a.liquid)?,
        latent_heat: value(a.latent_heat)?,
        melting_point: value(a.melting_point)?,
        pace: value(a.pace)?,
        walls,
        temperatures: a
            .temperatures
            .iter()
            .map(|t| value(*t))
            .collect::<Option<_>>()?,
    })
}

/// Put `heat` (J) into the cells of the melting box at participant `index` whose centre lies in a
/// ball ([`MeltingBoxParticipant::warm`]). `None` when that participant is no melting box or the
/// world has a fault recorded; on a refusal the box is as it was.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn warm_melt(
    w: &mut PhysicsWorld,
    index: usize,
    centre: [f64; 3],
    radius: f64,
    heat: f64,
) -> Option<Result<(), MeltWarmError>> {
    if w.fault().is_some() {
        return None;
    }
    w.participant_as::<MeltingBoxParticipant, _>(index, |_| ())?;
    let value = |x: f64| within(x, MELT_MAX_VALUE);
    let numbers = || {
        let centre = Vec3Fix::new(value(centre[0])?, value(centre[1])?, value(centre[2])?);
        Some((centre, value(radius)?, value(heat)?))
    };
    let Some((centre, radius, heat)) = numbers() else {
        return Some(Err(MeltWarmError::Range));
    };
    w.with_participant_mut::<MeltingBoxParticipant, _>(index, |b| b.warm(centre, radius, heat))
        .ok()
}

/// The surface of the solid of the melting box at participant `index`: places (m), three numbers
/// a corner, counted from the low corner of the box, and three corner numbers a triangle,
/// anticlockwise seen from outside. `None` when that participant is no melting box.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn melt_surface(w: &PhysicsWorld, index: usize) -> Option<(Vec<f64>, Vec<u32>)> {
    let mesh =
        w.participant_as::<MeltingBoxParticipant, _>(index, MeltingBoxParticipant::surface)?;
    let numbers = |v: &Vec3Fix| [v.x, v.y, v.z].map(Fix128::to_f64);
    let corners = mesh
        .triangles
        .iter()
        .flatten()
        .map(|i| u32::try_from(*i).ok())
        .collect::<Option<Vec<u32>>>()?;
    Some((mesh.vertices.iter().flat_map(numbers).collect(), corners))
}

/// The solid part of each cell of the melting box at participant `index`, x running fastest,
/// then y, with a layer of zeros around the box. `None` when that participant is no melting box.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn melt_solid(w: &PhysicsWorld, index: usize) -> Option<Vec<f64>> {
    w.participant_as::<MeltingBoxParticipant, _>(index, |b| {
        let [nx, ny, nz] = b.cells();
        let solid = b.solid();
        let mut out = vec![0.0; (nx + 2) * (ny + 2) * (nz + 2)];
        for (i, s) in solid.iter().enumerate() {
            let (x, y, z) = (i % nx, i / nx % ny, i / (nx * ny));
            out[((z + 1) * (ny + 2) + y + 1) * (nx + 2) + x + 1] = s.to_f64();
        }
        out
    })
}

/// The temperature of each cell of the melting box at participant `index`, x running fastest,
/// then y. `None` when that participant is no melting box.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn melt_temperature(w: &PhysicsWorld, index: usize) -> Option<Vec<f64>> {
    w.participant_as::<MeltingBoxParticipant, _>(index, |b| {
        b.temperatures().into_iter().map(Fix128::to_f64).collect()
    })
}

/// Clock (s of the box), time owed (s of the box), steps, volume of the solid (m³) and the heat
/// (J) from the walls and from the hand of the melting box at participant `index`. `None` when
/// that participant is not one.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn melt_state(w: &PhysicsWorld, index: usize) -> Option<[f64; 6]> {
    w.participant_as::<MeltingBoxParticipant, _>(index, |b| {
        [
            b.time().to_f64(),
            b.owed().to_f64(),
            b.steps() as f64,
            b.solid_volume().to_f64(),
            b.heat_from_walls().to_f64(),
            b.heat_from_hand().to_f64(),
        ]
    })
}

/// Units of work, in 1/1024, of a strip of two metals: for each element in each of its steps, for
/// each of its steps, and once for a step of the world, however many of its own it takes in it.
/// The least that no time measured is above, a time being the middle one of three rounds
/// (`examples/bimetal_strip_step_time.rs`), in six runs on three kinds of processor, and 15 %
/// more, since machines differ
#[cfg(any(feature = "wasm", test))]
const STRIP_STEP_WEIGHTS: [usize; 3] = [255, 805, 50_304];
/// The frame the steps of a strip are counted for when one is added or the substeps change (s)
#[cfg(any(feature = "wasm", test))]
const STRIP_FRAME: (i64, i64) = (1, 60);
/// The largest number a strip is given: past every limit of [`BimetalStripParticipant`] but that
/// of the heat put in, which it takes up to this
#[cfg(any(feature = "wasm", test))]
const STRIP_MAX_VALUE: f64 = 1_152_921_504_606_846_976.0;

/// The work of `steps` steps of a strip of `elements` in one step of the world.
#[cfg(any(feature = "wasm", test))]
fn strip_step_work(elements: usize, steps: usize) -> Option<usize> {
    let [element, step, once] = STRIP_STEP_WEIGHTS;
    let each = elements.checked_mul(element)?.checked_add(step)?;
    let sum = each.checked_mul(steps)?.checked_add(once)?;
    Some(sum.div_ceil(1024))
}

/// The work of the steps `strip` takes in a step of `dt`, `None` for the most a frame of
/// [`STRIP_FRAME`] can take.
#[cfg(any(feature = "wasm", test))]
fn strip_work(strip: &BimetalStripParticipant, dt: Option<Fix128>) -> Option<usize> {
    let steps = match dt {
        Some(dt) => usize::try_from(strip.steps_due(dt)?).ok()?,
        None => {
            // in seconds of the strip, and one step that may be owed from the frame before
            let frame = strip.pace() * Fix128::from_ratio(STRIP_FRAME.0, STRIP_FRAME.1);
            usize::try_from((frame / strip.step_length()).hi.checked_add(1)?).ok()?
        }
    };
    strip_step_work(strip.elements(), steps)
}

/// The arguments of [`add_bimetal_strip`].
#[derive(Clone, Copy, Debug)]
#[cfg(any(feature = "wasm", test))]
pub(crate) struct BimetalStripArgs<'a> {
    /// Thickness, modulus, expansion, conductivity and capacity, of the left and the right layer
    pub(crate) layers: [[f64; 5]; 2],
    pub(crate) length: f64,
    pub(crate) coil: f64,
    pub(crate) loss: f64,
    pub(crate) bonded_at: f64,
    pub(crate) air: f64,
    pub(crate) pace: f64,
    pub(crate) ends: [Option<f64>; 2],
    pub(crate) temperatures: &'a [f64],
}

/// Add a strip of two metals ([`BimetalStripParticipant`]). `Ok(None)`, and nothing changes, for
/// a number out of its range or not finite, more work than [`RESIDENT_MAX_WORK`] in a frame of
/// [`STRIP_FRAME`] with the residents already there, or a world with a fault recorded.
///
/// # Errors
///
/// The reasons with a [`BimetalStripError::word`]; nothing changes.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn add_bimetal_strip(
    w: &mut PhysicsWorld,
    a: &BimetalStripArgs<'_>,
) -> Result<Option<usize>, BimetalStripError> {
    let elements = BIMETAL_STRIP_MIN_ELEMENTS..=BIMETAL_STRIP_MAX_ELEMENTS;
    if w.fault().is_some() || !elements.contains(&a.temperatures.len()) {
        return Ok(None);
    }
    let Some(config) = bimetal_strip_config(a) else {
        return Ok(None);
    };
    let strip = match BimetalStripParticipant::new(&config) {
        Err(why) if why.word().is_some() => return Err(why),
        Err(_) => return Ok(None),
        Ok(strip) => strip,
    };
    let substeps = w.config.substeps;
    let work = residents_work(w, substeps)
        .zip(strip_work(&strip, None))
        .and_then(|(all, own)| all.checked_add(own));
    if work.is_none_or(|n| n > RESIDENT_MAX_WORK) {
        return Ok(None);
    }
    Ok(w.add_participant_typed(strip).ok())
}

/// The arguments in fixed point, `None` when one of them is not a number it can hold.
#[cfg(any(feature = "wasm", test))]
fn bimetal_strip_config(a: &BimetalStripArgs<'_>) -> Option<BimetalStripConfig> {
    let value = |x: f64| within(x, STRIP_MAX_VALUE);
    let layer = |[thickness, modulus, expansion, conductivity, capacity]: [f64; 5]| {
        Some(StripLayer {
            thickness: value(thickness)?,
            modulus: value(modulus)?,
            expansion: value(expansion)?,
            conductivity: value(conductivity)?,
            capacity: value(capacity)?,
        })
    };
    let mut ends = [None; 2];
    for (end, held) in ends.iter_mut().zip(a.ends) {
        if let Some(t) = held {
            *end = Some(value(t)?);
        }
    }
    Some(BimetalStripConfig {
        layers: [layer(a.layers[0])?, layer(a.layers[1])?],
        length: value(a.length)?,
        coil: value(a.coil)?,
        loss: value(a.loss)?,
        bonded_at: value(a.bonded_at)?,
        air: value(a.air)?,
        pace: value(a.pace)?,
        ends,
        temperatures: a
            .temperatures
            .iter()
            .map(|t| value(*t))
            .collect::<Option<_>>()?,
    })
}

/// Let `change` act on the strip at participant `index` with `numbers` in fixed point. `None`
/// when that participant is no strip or the world has a fault recorded,
/// [`StripWarmError::Range`] for a number it cannot hold.
#[cfg(any(feature = "wasm", test))]
fn change_strip<const N: usize>(
    w: &mut PhysicsWorld,
    index: usize,
    numbers: [f64; N],
    change: impl FnOnce(&mut BimetalStripParticipant, [Fix128; N]) -> Result<(), StripWarmError>,
) -> Option<Result<(), StripWarmError>> {
    if w.fault().is_some() {
        return None;
    }
    w.participant_as::<BimetalStripParticipant, _>(index, |_| ())?;
    let mut fixed = [Fix128::ZERO; N];
    for (to, x) in fixed.iter_mut().zip(numbers) {
        let Some(x) = within(x, STRIP_MAX_VALUE) else {
            return Some(Err(StripWarmError::Range));
        };
        *to = x;
    }
    w.with_participant_mut::<BimetalStripParticipant, _>(index, |s| change(s, fixed))
        .ok()
}

/// Spread `heat` (J for a metre of width) over the elements of the strip at participant `index`
/// whose middle lies from `from` to `to` ([`BimetalStripParticipant::warm`]). `None` when that
/// participant is no strip or the world has a fault recorded; on a refusal the strip is as it was.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn warm_strip(
    w: &mut PhysicsWorld,
    index: usize,
    from: f64,
    to: f64,
    heat: f64,
) -> Option<Result<(), StripWarmError>> {
    change_strip(w, index, [from, to, heat], |s, [from, to, heat]| {
        s.warm(from, to, heat)
    })
}

/// Give the air at the strip at participant `index` a new temperature
/// ([`BimetalStripParticipant::set_air`]). `None` and refusals as [`warm_strip`].
#[cfg(any(feature = "wasm", test))]
pub(crate) fn set_strip_air(
    w: &mut PhysicsWorld,
    index: usize,
    temperature: f64,
) -> Option<Result<(), StripWarmError>> {
    change_strip(w, index, [temperature], |s, [t]| s.set_air(t))
}

/// Both ends of every element of the strip at participant `index`: place along the first end's
/// direction and to the left of it (m) and direction there (rad), three numbers a point. `None`
/// when that participant is no strip.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn strip_shape(w: &PhysicsWorld, index: usize) -> Option<Vec<f64>> {
    let points =
        w.participant_as::<BimetalStripParticipant, _>(index, BimetalStripParticipant::shape)?;
    let numbers = |p: &StripPoint| [p.x, p.y, p.angle].map(Fix128::to_f64);
    Some(points.iter().flat_map(numbers).collect())
}

/// The temperature of each element of the strip at participant `index`, from the first end on.
/// `None` when that participant is no strip.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn strip_temperature(w: &PhysicsWorld, index: usize) -> Option<Vec<f64>> {
    w.participant_as::<BimetalStripParticipant, _>(index, |s| {
        s.temperatures().into_iter().map(Fix128::to_f64).collect()
    })
}

/// Clock (s of the strip), time owed (s of the strip), steps and the heat (J for a metre of
/// width) from the ends, the air and the hand of the strip at participant `index`. `None` when
/// that participant is not one.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn strip_state(w: &PhysicsWorld, index: usize) -> Option<[f64; 6]> {
    w.participant_as::<BimetalStripParticipant, _>(index, |s| {
        [
            s.time().to_f64(),
            s.owed().to_f64(),
            s.steps() as f64,
            s.heat_from_ends().to_f64(),
            s.heat_from_air().to_f64(),
            s.heat_from_hand().to_f64(),
        ]
    })
}

/// Units of work, in 1/1024, of a block that a ball splits: for a search for the place where the ball
/// touches, and for a contact that is read off. The least for a frame of 8 substeps that no time
/// measured is above, a time being the middle one of five rounds
/// (`examples/split_block_step_time.rs`), in eight runs on four kinds of processor, and 30 % more, since
/// machines differ
#[cfg(any(feature = "wasm", test))]
const SPLIT_STEP_WEIGHTS: [usize; 2] = [50_494, 4656];

/// The most substeps a world with a block that a ball splits may have: its work is measured up to here
#[cfg(any(feature = "wasm", test))]
pub(crate) const SPLIT_MOST_SUBSTEPS: usize = 8;

/// The work of a block that a ball splits in a step of `substeps` substeps, whether it has a ball or
/// not: one may come at any time. It pays for [`looks_paid`] searches and [`reads_paid`] contacts.
#[cfg(any(feature = "wasm", test))]
fn split_block_work(substeps: usize) -> Option<usize> {
    let [look, read] = SPLIT_STEP_WEIGHTS;
    let n = substeps.max(1);
    let looks = looks_paid(n).checked_mul(look)?;
    let sum = looks.checked_add(reads_paid(n).checked_mul(read)?)?;
    Some(sum.div_ceil(1024))
}

/// Whether `substeps` are more than a block that a ball splits is measured for, and there is one.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn split_past_measured(w: &PhysicsWorld, substeps: usize) -> bool {
    substeps > SPLIT_MOST_SUBSTEPS
        && w.participant_kinds()
            .contains(&SPLIT_BLOCK_PARTICIPANT_KIND)
}

/// The largest number a split block is given: past every limit of [`SplitBlockParticipant`]
#[cfg(any(feature = "wasm", test))]
const SPLIT_MAX_VALUE: f64 = 1_152_921_504_606_846_976.0;

/// The arguments of [`add_split_block`].
#[derive(Clone, Copy, Debug)]
#[cfg(any(feature = "wasm", test))]
pub(crate) struct SplitBlockArgs {
    pub(crate) top: [f64; 3],
    pub(crate) arm: f64,
    pub(crate) width: f64,
    pub(crate) height: f64,
    pub(crate) notch: f64,
    pub(crate) notch_depth: f64,
    pub(crate) cut: f64,
    pub(crate) stiffness: f64,
    pub(crate) toughness: f64,
    pub(crate) density: f64,
    pub(crate) strength: f64,
    pub(crate) friction: f64,
}

/// Why a block isn't added, or the substeps of a world with one aren't changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(any(feature = "wasm", test))]
pub(crate) enum SplitAddError {
    /// The block itself can't be
    Block(SplitBlockError),
    /// More than [`SPLIT_MOST_SUBSTEPS`]
    Substeps,
}

#[cfg(any(feature = "wasm", test))]
impl SplitAddError {
    /// The one word a page tells it by.
    pub(crate) fn word(self) -> &'static str {
        match self {
            Self::Block(why) => why.word().unwrap_or("range"),
            Self::Substeps => "substeps",
        }
    }
}

#[cfg(any(feature = "wasm", test))]
impl core::fmt::Display for SplitAddError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Block(why) => why.fmt(f),
            Self::Substeps => write!(
                f,
                "the work of a split block is measured up to {SPLIT_MOST_SUBSTEPS} substeps: take no more than that"
            ),
        }
    }
}

/// Add a block that a ball splits ([`SplitBlockParticipant`]), without a ball. `Ok(None)`, and
/// nothing changes, for a number out of its range or not finite, more work than
/// [`RESIDENT_MAX_WORK`] with the residents already there, or a world with a fault recorded.
///
/// # Errors
///
/// The reasons with a [`SplitBlockError::word`], and a world with more than [`SPLIT_MOST_SUBSTEPS`];
/// nothing changes.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn add_split_block(
    w: &mut PhysicsWorld,
    a: &SplitBlockArgs,
) -> Result<Option<usize>, SplitAddError> {
    if w.fault().is_some() {
        return Ok(None);
    }
    let Some((config, top)) = split_block_config(a) else {
        return Ok(None);
    };
    let block = match SplitBlockParticipant::new(&config, top) {
        Err(why) if why.word().is_some() => return Err(SplitAddError::Block(why)),
        Err(_) => return Ok(None),
        Ok(block) => block,
    };
    let substeps = w.config.substeps;
    if substeps > SPLIT_MOST_SUBSTEPS {
        return Err(SplitAddError::Substeps);
    }
    let work = residents_work(w, substeps)
        .zip(split_block_work(substeps))
        .and_then(|(all, own)| all.checked_add(own));
    if work.is_none_or(|n| n > RESIDENT_MAX_WORK) {
        return Ok(None);
    }
    Ok(w.add_participant_typed(block).ok())
}

/// The arguments in fixed point, `None` when one of them is not a number it can hold.
#[cfg(any(feature = "wasm", test))]
fn split_block_config(a: &SplitBlockArgs) -> Option<(SplitBlockConfig, Vec3Fix)> {
    let value = |x: f64| within(x, SPLIT_MAX_VALUE);
    let [x, y, z] = a.top;
    let config = SplitBlockConfig {
        arm: value(a.arm)?,
        width: value(a.width)?,
        height: value(a.height)?,
        notch: value(a.notch)?,
        notch_depth: value(a.notch_depth)?,
        cut: value(a.cut)?,
        stiffness: value(a.stiffness)?,
        toughness: value(a.toughness)?,
        density: value(a.density)?,
        strength: value(a.strength)?,
        friction: value(a.friction)?,
    };
    Some((config, Vec3Fix::new(value(x)?, value(y)?, value(z)?)))
}

/// Why a ball wasn't put on a block's list.
#[cfg(any(feature = "wasm", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SplitListError {
    /// The block's own reason
    Block(SplitBlockError),
    /// The world slows the ball down by itself: to the law that is a push in every frame
    Damping,
}

#[cfg(any(feature = "wasm", test))]
impl SplitListError {
    /// A word for the reason.
    pub(crate) const fn word(self) -> &'static str {
        match self {
            Self::Damping => "damping",
            Self::Block(why) => match why.word() {
                Some(word) => word,
                None => "range",
            },
        }
    }
}

#[cfg(any(feature = "wasm", test))]
impl core::fmt::Display for SplitListError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Damping => f.write_str("this world slows the ball down in every frame: make the world with `new` and set its gravity afterwards"),
            Self::Block(why) => why.fmt(f),
        }
    }
}

/// Put body `body` on the list of the split block at participant `index`, with the mass and the
/// collision radius it has now. `None` when that participant is no split block, the body isn't there
/// or doesn't move by forces, or the world has a fault recorded; on a refusal nothing changes.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn list_split_ball(
    w: &mut PhysicsWorld,
    index: usize,
    body: usize,
) -> Option<Result<(), SplitListError>> {
    if w.fault().is_some() {
        return None;
    }
    w.participant_as::<SplitBlockParticipant, _>(index, |_| ())?;
    let b = *w.bodies.get(body)?;
    if b.body_type != BodyType::Dynamic || b.inv_mass <= Fix128::ZERO {
        return None;
    }
    // as the world's damping of a frame counts them: at 0 it multiplies by exactly 1
    if !(w.config.damping_rate + b.linear_damping_rate).is_zero() {
        return Some(Err(SplitListError::Damping));
    }
    let (id, radius) = (w.body_stable_id(body)?, w.radius_in_use(body)?);
    let mass = Fix128::ONE / b.inv_mass;
    w.with_participant_mut::<SplitBlockParticipant, _>(index, |s| {
        s.add_ball(id, mass, radius, b.position)
            .map_err(SplitListError::Block)
    })
    .ok()
}

/// Take body `body` off the list of the split block at participant `index`
/// ([`SplitBlockParticipant::remove_ball`]). `false`, and nothing changes, when it isn't on it or the
/// world has a fault recorded.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn unlist_split_ball(w: &mut PhysicsWorld, index: usize, body: usize) -> bool {
    let Some(id) = w.body_stable_id(body).filter(|_| w.fault().is_none()) else {
        return false;
    };
    w.with_participant_mut::<SplitBlockParticipant, _>(index, |s| s.remove_ball(id))
        .unwrap_or(false)
}

/// Depth of the crack's tip (m), and in joules what splitting took, what rubbed away, what was lost
/// otherwise, what others gave, what the arms hold and what is set aside of the ball's motion, of the
/// split block at participant `index`. `None` when that participant is not one.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn split_block_state(w: &PhysicsWorld, index: usize) -> Option<[f64; 7]> {
    w.participant_as::<SplitBlockParticipant, _>(index, |s| {
        let l = s.ledger();
        let store = s.ball().map_or(Fix128::ZERO, |b| b.store);
        let all = [
            s.tip(),
            l.split,
            l.rubbed,
            l.lost,
            l.others,
            s.held_energy(),
            store,
        ];
        all.map(Fix128::to_f64)
    })
}

/// How often the split block at participant `index` took its long searches since it was added:
/// `[in_full, by_halving]` of [`SplitBlockParticipant::searched_in_full`] and
/// [`SplitBlockParticipant::searched_by_halving`]. `None` when that participant is not one.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn split_block_searches(w: &PhysicsWorld, index: usize) -> Option<[f64; 2]> {
    w.participant_as::<SplitBlockParticipant, _>(index, |s| {
        [s.searched_in_full() as f64, s.searched_by_halving() as f64]
    })
}

/// How the arms of the split block at participant `index` are bent, as `[depth, left, right, length]`
/// of [`SplitBend`]. `None` when that participant is not one or no ball touches it.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn split_block_bend(w: &PhysicsWorld, index: usize) -> Option<[f64; 4]> {
    let SplitBend {
        depth,
        left,
        right,
        length,
    } = w.participant_as::<SplitBlockParticipant, _>(index, SplitBlockParticipant::bend)??;
    Some([depth, left, right, length].map(Fix128::to_f64))
}

/// The ball of a split block: its body, where it is, its depth, its places across and along (m) and
/// its speeds in the same order (m/s), what puts its end outside the law, and whether the law was held
/// against arms with mass for this drop.
#[cfg(any(feature = "wasm", test))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SplitBallSeen {
    pub(crate) body: usize,
    pub(crate) at: &'static str,
    pub(crate) motion: [f64; 6],
    pub(crate) outside: Option<&'static str>,
    pub(crate) compared: bool,
}

/// The ball of the split block at participant `index`. `None` when that participant is not one, has
/// no ball, or its ball has left the world.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn split_ball(w: &PhysicsWorld, index: usize) -> Option<SplitBallSeen> {
    w.participant_as::<SplitBlockParticipant, _>(index, |s| {
        let b = s.ball()?;
        Some(SplitBallSeen {
            body: body_with_id(w, s.listed()?)?,
            at: b.at.word(),
            motion: [
                b.down,
                b.across,
                b.along,
                b.speed_down,
                b.speed_across,
                b.speed_along,
            ]
            .map(Fix128::to_f64),
            outside: s.outside().map(|mark| mark.word()),
            compared: s.compared(),
        })
    })?
}

/// The index now of the body with the stable id `id`.
#[cfg(any(feature = "wasm", test))]
fn body_with_id(w: &PhysicsWorld, id: u64) -> Option<usize> {
    (0..w.bodies.len()).find(|i| w.body_stable_id(*i) == Some(id))
}

/// Which split block refused a step, and its ball.
#[cfg(any(feature = "wasm", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SplitStop {
    pub(crate) index: usize,
    pub(crate) body: usize,
    pub(crate) refusal: SplitRefusal,
}

/// Why the split block a step's fault names refused, `None` when the fault names none. To be asked
/// before the world is taken back: the block forgets it with that.
#[cfg(any(feature = "wasm", test))]
fn split_refusal(w: &PhysicsWorld, e: &StepError) -> Option<SplitStop> {
    let (StepError::FaultRaised(fault) | StepError::Faulted(fault)) = e else {
        return None;
    };
    let WorldFault::Participant { index, .. } = fault else {
        return None;
    };
    let refusal =
        w.participant_as::<SplitBlockParticipant, _>(*index, |s| s.last_refusal().copied())??;
    Some(SplitStop {
        index: *index,
        body: body_with_id(w, refusal.ball)?,
        refusal,
    })
}

/// Units of work, in 1/1024, of a land with rivers: for each cell in each of its steps, for each of
/// its steps, and once for a step of the world, however many of its own it takes in it. The least
/// that no time measured of the dearest of four kinds of land is above, a time being the middle
/// one of three rounds (`examples/river_land_step_time.rs`), in six runs on four kinds of
/// processor, and 10 % more, since machines differ
#[cfg(any(feature = "wasm", test))]
const RIVER_STEP_WEIGHTS: [usize; 3] = [3116, 20_569, 37_948];
/// The frame the steps of a land are counted for when one is added or the substeps change (s)
#[cfg(any(feature = "wasm", test))]
const RIVER_FRAME: (i64, i64) = (1, 60);
/// The largest number a land is given: past every limit of [`RiverLandParticipant`]
#[cfg(any(feature = "wasm", test))]
const RIVER_MAX_VALUE: f64 = 1_152_921_504_606_846_976.0;

/// The work of `steps` steps of a land of `cells` in one step of the world. The way of the water is
/// counted once more than there are steps, for a page that asks for it after the last one.
#[cfg(any(feature = "wasm", test))]
fn river_step_work(cells: usize, steps: usize) -> Option<usize> {
    let [cell, step, once] = RIVER_STEP_WEIGHTS;
    let ways = cells
        .checked_mul(cell)?
        .checked_mul(steps.checked_add(1)?)?;
    let sum = ways
        .checked_add(steps.checked_mul(step)?)?
        .checked_add(once)?;
    Some(sum.div_ceil(1024))
}

/// The work of the steps `land` takes in a step of `dt`, `None` for the most a frame of
/// [`RIVER_FRAME`] can take.
#[cfg(any(feature = "wasm", test))]
fn river_work(land: &RiverLandParticipant, dt: Option<Fix128>) -> Option<usize> {
    let steps = match dt {
        Some(dt) => usize::try_from(land.steps_due(dt)?).ok()?,
        None => {
            // in years, and one step that may be owed from the frame before
            let frame = land.pace() * Fix128::from_ratio(RIVER_FRAME.0, RIVER_FRAME.1);
            usize::try_from((frame / land.step_length()).hi.checked_add(1)?).ok()?
        }
    };
    river_step_work(land.heights().len(), steps)
}

/// The arguments of [`add_river_land`].
#[derive(Clone, Copy, Debug)]
#[cfg(any(feature = "wasm", test))]
pub(crate) struct RiverLandArgs<'a> {
    pub(crate) cells: [usize; 2],
    pub(crate) cell: f64,
    pub(crate) erodibility: f64,
    pub(crate) area_exponent: f64,
    pub(crate) creep: f64,
    pub(crate) uplift: f64,
    pub(crate) years_per_step: f64,
    pub(crate) pace: f64,
    pub(crate) open: [bool; 4],
    pub(crate) sea: f64,
    pub(crate) heights: &'a [f64],
}

/// Add a land with rivers ([`RiverLandParticipant`]). `Ok(None)`, and nothing changes, for a number
/// out of its range or not finite, more work than [`RESIDENT_MAX_WORK`] in a frame of
/// [`RIVER_FRAME`] with the residents already there, or a world with a fault recorded.
///
/// # Errors
///
/// The reasons with a [`RiverLandError::word`]; nothing changes.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn add_river_land(
    w: &mut PhysicsWorld,
    a: &RiverLandArgs<'_>,
) -> Result<Option<usize>, RiverLandError> {
    if w.fault().is_some() || a.heights.len() > RIVER_LAND_MAX_CELLS {
        return Ok(None);
    }
    let Some(config) = river_land_config(a) else {
        return Ok(None);
    };
    let land = match RiverLandParticipant::new(&config) {
        Err(why) if why.word().is_some() => return Err(why),
        Err(_) => return Ok(None),
        Ok(land) => land,
    };
    let substeps = w.config.substeps;
    let work = residents_work(w, substeps)
        .zip(river_work(&land, None))
        .and_then(|(all, own)| all.checked_add(own));
    if work.is_none_or(|n| n > RESIDENT_MAX_WORK) {
        return Ok(None);
    }
    Ok(w.add_participant_typed(land).ok())
}

/// The arguments in fixed point, `None` when one of them is not a number it can hold.
#[cfg(any(feature = "wasm", test))]
fn river_land_config(a: &RiverLandArgs<'_>) -> Option<RiverLandConfig> {
    let value = |x: f64| within(x, RIVER_MAX_VALUE);
    Some(RiverLandConfig {
        cells: a.cells,
        cell: value(a.cell)?,
        erodibility: value(a.erodibility)?,
        area_exponent: value(a.area_exponent)?,
        creep: value(a.creep)?,
        uplift: value(a.uplift)?,
        years_per_step: value(a.years_per_step)?,
        pace: value(a.pace)?,
        open: a.open,
        sea: value(a.sea)?,
        heights: a.heights.iter().map(|z| value(*z)).collect::<Option<_>>()?,
    })
}

/// Let `change` act on the land at participant `index` with `numbers` in fixed point. `None` when
/// that participant is no land or the world has a fault recorded, [`LandChangeError::Range`] for a
/// number it cannot hold.
#[cfg(any(feature = "wasm", test))]
fn change_land<const N: usize>(
    w: &mut PhysicsWorld,
    index: usize,
    numbers: [f64; N],
    change: impl FnOnce(&mut RiverLandParticipant, [Fix128; N]) -> Result<(), LandChangeError>,
) -> Option<Result<(), LandChangeError>> {
    if w.fault().is_some() {
        return None;
    }
    w.participant_as::<RiverLandParticipant, _>(index, |_| ())?;
    let mut fixed = [Fix128::ZERO; N];
    for (to, x) in fixed.iter_mut().zip(numbers) {
        let Some(x) = within(x, RIVER_MAX_VALUE) else {
            return Some(Err(LandChangeError::Range));
        };
        *to = x;
    }
    w.with_participant_mut::<RiverLandParticipant, _>(index, |l| change(l, fixed))
        .ok()
}

/// Raise the cells of the land at participant `index` whose middle lies within `radius` of
/// (`x`, `z`) by `metres` ([`RiverLandParticipant::raise`]). `None` when that participant is no land
/// or the world has a fault recorded; on a refusal the land is as it was.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn raise_land(
    w: &mut PhysicsWorld,
    index: usize,
    [x, z]: [f64; 2],
    radius: f64,
    metres: f64,
) -> Option<Result<(), LandChangeError>> {
    change_land(w, index, [x, z, radius, metres], |l, [x, z, radius, up]| {
        l.raise(x, z, radius, up)
    })
}

/// Let the land at participant `index` rise by `rate` metres a year from now on
/// ([`RiverLandParticipant::set_uplift`]). `None` and refusals as [`raise_land`].
#[cfg(any(feature = "wasm", test))]
pub(crate) fn set_land_uplift(
    w: &mut PhysicsWorld,
    index: usize,
    rate: f64,
) -> Option<Result<(), LandChangeError>> {
    change_land(w, index, [rate], |l, [rate]| l.set_uplift(rate))
}

/// Put the sea of the land at participant `index` at `height`
/// ([`RiverLandParticipant::set_sea`]). `None` and refusals as [`raise_land`].
#[cfg(any(feature = "wasm", test))]
pub(crate) fn set_land_sea(
    w: &mut PhysicsWorld,
    index: usize,
    height: f64,
) -> Option<Result<(), LandChangeError>> {
    change_land(w, index, [height], |l, [height]| l.set_sea(height))
}

/// The height of each cell (m) of the land at participant `index`, those along x together. `None`
/// when that participant is no land.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn land_heights(w: &PhysicsWorld, index: usize) -> Option<Vec<f64>> {
    w.participant_as::<RiverLandParticipant, _>(index, |l| {
        l.heights().iter().map(|z| z.to_f64()).collect()
    })
}

/// The water level of each cell (m) of the land at participant `index`. `None` when that
/// participant is no land.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn land_water(w: &PhysicsWorld, index: usize) -> Option<Vec<f64>> {
    w.participant_as::<RiverLandParticipant, _>(index, |l| {
        l.water_levels().iter().map(|z| z.to_f64()).collect()
    })
}

/// The number of cells whose rain passes each cell of the land at participant `index`. `None` when
/// that participant is no land.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn land_area(w: &PhysicsWorld, index: usize) -> Option<Vec<u32>> {
    w.participant_as::<RiverLandParticipant, _>(index, |l| l.areas().to_vec())
}

/// Years passed, years owed, steps, and in metres summed over cells the heights at the start, the
/// uplift, the cut of the rivers, the creep over the open edges and what the hand heaped, of the land
/// at participant `index`. `None` when that participant is not one.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn land_state(w: &PhysicsWorld, index: usize) -> Option<[f64; 8]> {
    w.participant_as::<RiverLandParticipant, _>(index, |l| {
        [
            l.years().to_f64(),
            l.owed().to_f64(),
            l.steps() as f64,
            l.at_start().to_f64(),
            l.from_uplift().to_f64(),
            l.cut_by_rivers().to_f64(),
            l.crept_out().to_f64(),
            l.from_hand().to_f64(),
        ]
    })
}

/// Units of work, in 1/1024, of one step of a box of atoms: for each atom, for each pair inside
/// the cutoff, for each pair looked at and for each cell of its list. No median measured of the
/// box itself is above it (`examples/atom_box_step_time.rs`)
#[cfg(any(feature = "wasm", test))]
const ATOM_STEP_WEIGHTS: [usize; 4] = [23_094, 7_056, 67, 26];
/// The most pairs an atom has inside the cutoff: the closest packing has 21
#[cfg(any(feature = "wasm", test))]
const ATOM_MAX_PAIRS: usize = 24;
/// The frame the steps of a box of atoms are counted for when one is added or the substeps
/// change (s)
#[cfg(any(feature = "wasm", test))]
const ATOM_FRAME: (i64, i64) = (1, 60);
/// The largest number a box of atoms is given: past every limit of [`AtomBoxParticipant`]
#[cfg(any(feature = "wasm", test))]
const ATOM_MAX_VALUE: f64 = 1_073_741_824.0;

/// The work of one step of `n` atoms whose list has `cells` cells. Every pair may be looked at,
/// at most once, wherever the atoms are.
#[cfg(any(feature = "wasm", test))]
fn atom_step_work(n: usize, cells: usize) -> Option<usize> {
    let looked_at = n.checked_mul(n.checked_sub(1)?)? / 2;
    let near = looked_at.min(n.checked_mul(ATOM_MAX_PAIRS)?);
    let parts = [n, near, looked_at, cells];
    let sum = parts
        .into_iter()
        .zip(ATOM_STEP_WEIGHTS)
        .try_fold(0_usize, |sum, (n, w)| sum.checked_add(n.checked_mul(w)?))?;
    Some(sum.div_ceil(1024))
}

/// The work of the steps `atoms` takes in a step of `dt`, `None` for the most a frame of
/// [`ATOM_FRAME`] can take. 0 for a box that has stopped.
#[cfg(any(feature = "wasm", test))]
fn atom_work(atoms: &AtomBoxParticipant, dt: Option<Fix128>) -> Option<usize> {
    if atoms.stopped().is_some() {
        return Some(0);
    }
    let steps = match dt {
        Some(dt) => usize::try_from(atoms.steps_due(dt)?).ok()?,
        None => {
            let frame = Fix128::from_ratio(ATOM_FRAME.0, ATOM_FRAME.1);
            usize::try_from((frame / atoms.step_length()).hi.checked_add(1)?).ok()?
        }
    };
    let system = atoms.system();
    let cells = system.periodic_box().cells(system.potential().cutoff());
    let step = atom_step_work(system.positions().len(), cells.iter().product())?;
    step.checked_mul(steps)
}

/// The arguments of [`add_atom_box`]: metres and metres a second, three numbers an atom.
#[derive(Clone, Copy, Debug)]
#[cfg(any(feature = "wasm", test))]
pub(crate) struct AtomBoxArgs<'a> {
    pub(crate) diameter: f64,
    pub(crate) speed: f64,
    pub(crate) sides: [f64; 3],
    pub(crate) positions: &'a [f64],
    pub(crate) velocities: &'a [f64],
}

/// Add a box of atoms ([`AtomBoxParticipant`]). `None`, and nothing changes, for lists of
/// different length or not three numbers an atom, what [`AtomBoxParticipant::new`] refuses, a
/// number that is not finite, more work than [`RESIDENT_MAX_WORK`] in a frame of [`ATOM_FRAME`]
/// with the residents already there, or a world with a fault recorded.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn add_atom_box(w: &mut PhysicsWorld, a: &AtomBoxArgs<'_>) -> Option<usize> {
    let n = a.positions.len();
    if w.fault().is_some()
        || a.velocities.len() != n
        || n % 3 != 0
        || !(ATOM_BOX_MIN_ATOMS..=ATOM_BOX_MAX_ATOMS).contains(&(n / 3))
    {
        return None;
    }
    let value = |x: f64| within(x, ATOM_MAX_VALUE);
    let vector = |v: &[f64]| Some(Vec3Fix::new(value(v[0])?, value(v[1])?, value(v[2])?));
    let list = |v: &[f64]| v.chunks_exact(3).map(vector).collect::<Option<Vec<_>>>();
    let atoms = AtomBoxParticipant::new(&AtomBoxConfig {
        diameter: value(a.diameter)?,
        speed: value(a.speed)?,
        sides: vector(&a.sides)?,
        places: list(a.positions)?,
        velocities: list(a.velocities)?,
    })
    .ok()?;
    let substeps = w.config.substeps;
    let work = atom_work(&atoms, None)?.checked_add(residents_work(w, substeps)?)?;
    if work > RESIDENT_MAX_WORK {
        return None;
    }
    w.add_participant_typed(atoms).ok()
}

/// Multiply the speeds of the atoms at participant `index` relative to their common drift by
/// `factor` ([`AtomBoxParticipant::heat`]). `None` when that participant is no box of atoms or
/// the world has a fault recorded; on a refusal the atoms are as they were.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn heat_atoms(
    w: &mut PhysicsWorld,
    index: usize,
    factor: f64,
) -> Option<Result<(), AtomHeatError>> {
    if w.fault().is_some() {
        return None;
    }
    w.participant_as::<AtomBoxParticipant, _>(index, |_| ())?;
    let Some(factor) = within(factor, ATOM_MAX_VALUE) else {
        return Some(Err(AtomHeatError::Factor));
    };
    w.with_participant_mut::<AtomBoxParticipant, _>(index, |a| a.heat(factor))
        .ok()
}

/// The places of the atoms at participant `index` (m), three numbers an atom, counted from the
/// corner of their box. `None` when that participant is no box of atoms.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn atom_positions(w: &PhysicsWorld, index: usize) -> Option<Vec<f64>> {
    let places = w.participant_as::<AtomBoxParticipant, _>(index, AtomBoxParticipant::places)?;
    let numbers = |v: &Vec3Fix| [v.x, v.y, v.z].map(Fix128::to_f64);
    Some(places.iter().flat_map(numbers).collect())
}

/// Clock (s), time owed (s), steps, kinetic and potential energy an atom, temperature and heat
/// added of the box of atoms at participant `index`, and why it stopped. `None` when that
/// participant is not one.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn atom_state(
    w: &PhysicsWorld,
    index: usize,
) -> Option<([f64; 7], Option<crate::atom_box::AtomStop>)> {
    w.participant_as::<AtomBoxParticipant, _>(index, |a| {
        let n = Fix128::from_int(a.system().positions().len() as i64);
        let numbers = [
            a.time().to_f64(),
            a.owed().to_f64(),
            a.steps() as f64,
            (a.kinetic_energy() / n).to_f64(),
            (a.potential_energy() / n).to_f64(),
            a.temperature().to_f64(),
            a.heat_added().to_f64(),
        ];
        (numbers, a.stopped())
    })
}

/// The arguments of [`add_drag_medium`].
#[derive(Clone, Copy, Debug)]
#[cfg(any(feature = "wasm", test))]
pub(crate) struct DragMediumArgs<'a> {
    pub(crate) mass: f64,
    pub(crate) velocity: [f64; 3],
    pub(crate) bodies: &'a [u32],
    pub(crate) coefficients: &'a [f64],
}

/// Add a stirred medium that drags the listed bodies along and is dragged by them
/// ([`DragMedium`]). `None`, and nothing changes, for lists that differ in length, are empty or
/// longer than [`MEDIUM_MAX_BODIES`], a body that does not exist, is not dynamic or is listed
/// twice, a value outside the limits above, a drag that would overshoot in a frame of
/// [`MEDIUM_FRAME`] (with that of the media already there), more work than
/// [`RESIDENT_MAX_WORK`] with the residents already there, or a world with a fault recorded.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn add_drag_medium(w: &mut PhysicsWorld, a: &DragMediumArgs<'_>) -> Option<usize> {
    let count = a.bodies.len();
    if w.fault().is_some()
        || count != a.coefficients.len()
        || !(1..=MEDIUM_MAX_BODIES).contains(&count)
        || !(MEDIUM_MIN_MASS..=MEDIUM_MAX_MASS).contains(&a.mass)
    {
        return None;
    }
    let substeps = w.config.substeps;
    let work = medium_work(count, substeps)?.checked_add(residents_work(w, substeps)?)?;
    if work > RESIDENT_MAX_WORK {
        return None;
    }
    let [x, y, z] = a.velocity.map(|v| within(v, MEDIUM_MAX_SPEED));
    let mut medium = DragMedium::new(Fix128::from_f64(a.mass), Vec3Fix::new(x?, y?, z?)).ok()?;
    for (&body, &c) in a.bodies.iter().zip(a.coefficients) {
        let index = usize::try_from(body).ok()?;
        let b = w.bodies.get(index)?;
        if b.body_type != BodyType::Dynamic || b.inv_mass <= Fix128::ZERO {
            return None;
        }
        // refuses a negative one and a body already there
        medium
            .couple(index, within(c, MEDIUM_MAX_COEFFICIENT)?)
            .ok()?;
    }
    let frame = Fix128::from_ratio(MEDIUM_FRAME.0, MEDIUM_FRAME.1);
    if media_overshoot(w, frame, substeps, Some(&medium)).is_some() {
        return None;
    }
    w.add_participant_typed(medium).ok()
}

/// The velocity (m/s) of the drag medium at participant `index`, `None` when that participant
/// is not one.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn medium_velocity(w: &PhysicsWorld, index: usize) -> Option<[f64; 3]> {
    let v = w.participant_as::<DragMedium, _>(index, DragMedium::velocity)??;
    Some([v.x, v.y, v.z].map(Fix128::to_f64))
}

/// The momentum (kg m/s) of the drag medium at participant `index` alone, without that of the
/// bodies. `None` when that participant is not one.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn medium_momentum(w: &PhysicsWorld, index: usize) -> Option<[f64; 3]> {
    let p = w.participant_as::<DragMedium, _>(index, DragMedium::momentum)?;
    Some([p.x, p.y, p.z].map(Fix128::to_f64))
}

/// The cell substeps `film` takes in one world step of [`FILM_LONGEST_STEP`] with `substeps`
/// world substeps: its cells, times those, times its own substeps in each.
#[cfg(any(feature = "wasm", test))]
fn film_work(film: &WaterFilm, substeps: usize) -> Option<usize> {
    let (_, (nx, nz)) = film.grid();
    let world = substeps.max(1);
    let h = Fix128::from_ratio(FILM_LONGEST_STEP.0, FILM_LONGEST_STEP.1)
        .div_int(i64::try_from(world).ok()?);
    let own = usize::try_from(film.subcycles(h)?).ok()?;
    nx.checked_mul(nz)?.checked_mul(world)?.checked_mul(own)
}

/// Pour `volume` (m³) into the cell of the film at participant `index` that `(x, z)` (m) lies
/// in; the volume added (m³), whole quanta of depth over the cell, so less than one quantum
/// under `volume`. `None`, and nothing changes, when the point is outside the grid, the volume
/// is not positive or under one quantum, the cell would then be deeper than
/// [`MAX_FACE_DEPTH`] (4 m, past which the next step stops the world), the participant is not
/// a film, or the world has a fault recorded.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn pour_water(
    w: &mut PhysicsWorld,
    index: usize,
    x: f64,
    z: f64,
    volume: f64,
) -> Option<f64> {
    let (x, z) = (within(x, FILM_MAX_POINT)?, within(z, FILM_MAX_POINT)?);
    let volume = positive(volume)?;
    let deepest = i64::try_from(MAX_FACE_DEPTH).ok()?;
    w.with_participant_mut::<WaterFilm, _>(index, |f| {
        let ((cell, origin_x, origin_z), (nx, nz)) = f.grid();
        let i = cell_index((x - origin_x) / cell, nx)?;
        let k = cell_index((z - origin_z) / cell, nz)?;
        let area = cell * cell;
        // compared as a volume first: the depth of a far larger one does not fit the integers
        if volume > area * quanta_to_metres(deepest) {
            return None;
        }
        let quanta = metres_to_quanta(volume / area);
        if quanta <= 0 || f.depths()[i + k * nx] + quanta > deepest {
            return None;
        }
        Some((quanta_to_metres(f.deposit(x, z, volume)) * area).to_f64())
    })
    .ok()?
}

/// The state of the film at participant `index`, `None` when that participant is not a film.
#[cfg(any(feature = "wasm", test))]
fn film_state(w: &PhysicsWorld, index: usize) -> Option<Vec<u8>> {
    if *w.participant_kinds().get(index)? != WATER_FILM_PARTICIPANT_KIND {
        return None;
    }
    w.participant_state(index)
}

/// Why the film a step's fault names refused, `None` when the fault names no film or the film
/// has no report. The film keeps the report while the world is stopped, so a later step's
/// refusal has it too.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn film_refusal(w: &PhysicsWorld, e: &StepError) -> Option<FilmRefusal> {
    let (StepError::FaultRaised(fault) | StepError::Faulted(fault)) = e else {
        return None;
    };
    let WorldFault::Participant { index, .. } = fault else {
        return None;
    };
    w.participant_as::<WaterFilm, _>(*index, WaterFilm::last_refusal)?
}

/// The work of the last step of the film at participant `index` ([`WaterFilm::last_step_work`])
/// and the most a step may take, `None` when that participant is not a film.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn water_film_work(w: &PhysicsWorld, index: usize) -> Option<[u64; 2]> {
    let work = w.participant_as::<WaterFilm, _>(index, WaterFilm::last_step_work)?;
    Some([work, FILM_MAX_DEEP_WORK])
}

/// What stopped a step.
#[cfg(any(feature = "wasm", test))]
#[derive(Debug)]
pub(crate) enum StepStop {
    /// The world itself, or a resident of it
    World(StepError),
    /// The wave fields, soft blocks, gas tubes, boxes of atoms, melting boxes, strips and lands
    /// would take more steps in it than the residents' work allows: the work, `None` past counting.
    /// Found before the world was touched.
    Work(Option<usize>),
    /// A gas tube had taken the steps the residents' work leaves it ([`limit_gas_tubes`]). Found
    /// while the world was stepping.
    Gas,
    /// The drag of a medium would overshoot. Found before the world was touched.
    Drag(DragOvershoot),
}

#[cfg(any(feature = "wasm", test))]
impl StepStop {
    /// Whether the step had written to the world when it stopped.
    pub(crate) const fn wrote_world(&self) -> bool {
        match self {
            Self::World(e) => e.wrote_world(),
            Self::Gas => true,
            Self::Work(_) | Self::Drag(_) => false,
        }
    }
}

#[cfg(any(feature = "wasm", test))]
impl core::fmt::Display for StepStop {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let most = RESIDENT_MAX_WORK;
        match self {
            Self::World(e) => e.fmt(f),
            Self::Work(Some(work)) => write!(
                f,
                "it is too long for the wave fields, soft blocks, gas tubes, boxes of atoms, melting boxes, strips of two metals and lands with rivers, the residents would take {work} units of work and at most {most} are allowed: cut it into shorter steps"
            ),
            Self::Drag(why) => write!(
                f,
                "it is too long for a drag medium: {why}; take a shorter step or more substeps"
            ),
            Self::Gas => write!(
                f,
                "it is too long for a gas tube, whose waves became faster in it, the residents may take at most {most} units of work: cut it into shorter steps"
            ),
            Self::Work(None) => write!(
                f,
                "it is far too long for the wave fields, soft blocks, gas tubes, boxes of atoms, melting boxes, strips of two metals and lands with rivers, the residents may take at most {most} units of work: cut it into shorter steps"
            ),
        }
    }
}

/// The residents whose work grows with the step
#[cfg(any(feature = "wasm", test))]
const CLOCKED: [ParticipantKind; 7] = [
    RIVER_LAND_PARTICIPANT_KIND,
    ATOM_BOX_PARTICIPANT_KIND,
    BIMETAL_STRIP_PARTICIPANT_KIND,
    MELTING_BOX_PARTICIPANT_KIND,
    WAVE_FIELD_PARTICIPANT_KIND,
    SOFT_BLOCK_PARTICIPANT_KIND,
    GAS_TUBE_PARTICIPANT_KIND,
];

/// The work a step of `dt` would take, when it is too much for a world with a wave field, a soft
/// block, a gas tube, a box of atoms, a melting box, a strip of two metals or a land with rivers:
/// the residents whose work grows with the step. `None` for a step that may run, and for one
/// [`PhysicsWorld::step`] refuses by itself.
#[cfg(any(feature = "wasm", test))]
fn too_long_for_clocks(w: &mut PhysicsWorld, dt: Fix128) -> Option<StepStop> {
    if dt <= Fix128::ZERO
        || w.fault().is_some()
        || !w.participant_kinds().iter().any(|k| CLOCKED.contains(k))
    {
        return None;
    }
    let substeps = w.config.substeps;
    let work = residents_work_in(w, substeps, Some(dt));
    let fits = work.is_some_and(|n| n <= RESIDENT_MAX_WORK);
    (!fits).then_some(StepStop::Work(work))
}

/// A step that did not run normally: the error, why a film refused, and whether the world is
/// as it was before the step.
#[cfg(any(feature = "wasm", test))]
pub(crate) struct StepRefusal {
    pub(crate) error: StepStop,
    pub(crate) film: Option<FilmRefusal>,
    pub(crate) split: Option<SplitStop>,
    pub(crate) unchanged: bool,
}

/// The residents whose fault takes the whole step back ([`step_world`])
#[cfg(any(feature = "wasm", test))]
const TAKEN_BACK: [ParticipantKind; 11] = [
    SPLIT_BLOCK_PARTICIPANT_KIND,
    RIVER_LAND_PARTICIPANT_KIND,
    ATOM_BOX_PARTICIPANT_KIND,
    BIMETAL_STRIP_PARTICIPANT_KIND,
    MELTING_BOX_PARTICIPANT_KIND,
    WATER_FILM_PARTICIPANT_KIND,
    SMOKE_PLUME_PARTICIPANT_KIND,
    DYNAMIC_VEHICLE_PARTICIPANT_KIND,
    SOFT_BLOCK_PARTICIPANT_KIND,
    DRAG_MEDIUM_KIND,
    GAS_TUBE_PARTICIPANT_KIND,
];

/// Step the world by `dt`. In a world with a water film, a smoke box, a car, a soft block, a drag
/// medium, a gas tube, a box of atoms, a melting box, a strip of two metals, a land with rivers or a
/// block that a ball splits a step that ran into a fault is taken back: the world is written to bytes before the step and read
/// back from them, so a film that refuses its work, or another of them that leaves its range,
/// leaves nothing half stepped and no fault recorded. A step too long for a wave field, a soft
/// block, a gas tube, a box of atoms, a melting box, a strip of two metals or a land with rivers
/// ([`too_long_for_clocks`]) or for the drag of a medium ([`media_overshoot`]) is refused before it
/// begins; one in which a gas needs more steps than its waves let expect ([`limit_gas_tubes`]) is
/// taken back. Other worlds step as [`PhysicsWorld::step`] does, without that copy.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn step_world(w: &mut PhysicsWorld, dt: Fix128) -> Result<(), Box<StepRefusal>> {
    let too_long = too_long_for_clocks(w, dt).or_else(|| {
        // the world refuses those by itself
        let runs = dt > Fix128::ZERO && w.fault().is_none();
        let why = runs.then(|| media_overshoot(w, dt, w.config.substeps, None))??;
        Some(StepStop::Drag(why))
    });
    if let Some(error) = too_long {
        return Err(Box::new(StepRefusal {
            error,
            film: None,
            split: None,
            unchanged: true,
        }));
    }
    if dt > Fix128::ZERO && w.fault().is_none() {
        // what it could not count was refused just above
        let _ = limit_gas_tubes(w, dt);
    }
    let before = w
        .participant_kinds()
        .iter()
        .any(|k| TAKEN_BACK.contains(k))
        .then(|| w.snapshot_world());
    let Err(error) = w.step(dt) else {
        return Ok(());
    };
    let film = film_refusal(w, &error);
    let split = split_refusal(w, &error);
    let error = match error {
        // its one fault in a step of positive length is the limit it was given
        StepError::FaultRaised(WorldFault::Participant { kind, .. })
            if kind == GAS_TUBE_PARTICIPANT_KIND =>
        {
            StepStop::Gas
        }
        other => StepStop::World(other),
    };
    let back = || w.restore_world(&before?).ok();
    let unchanged = !error.wrote_world() || back().is_some();
    Err(Box::new(StepRefusal {
        error,
        film,
        split,
        unchanged,
    }))
}

/// The depth of every cell (m, `[i + k nx]`) of the film at participant `index`, `None` when
/// that participant is not a film. Exact: a depth has at most 35 significant bits.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn water_film_depths(w: &PhysicsWorld, index: usize) -> Option<Vec<f64>> {
    let depths = WaterFilm::state_depths(&film_state(w, index)?)?;
    Some(
        depths
            .iter()
            .map(|q| quanta_to_metres(*q).to_f64())
            .collect(),
    )
}

/// What the film at participant `index` took in and gave off since it was added, as
/// `[rain, poured, evaporated, outflow]`, each the depth summed over the cells (m; times the
/// area of a cell it is a volume). `None` when that participant is not a film.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn water_film_ledger(w: &PhysicsWorld, index: usize) -> Option<[f64; 4]> {
    let l = WaterFilm::state_ledger(&film_state(w, index)?)?;
    Some([l.rain, l.deposits, l.evaporated, l.outflow].map(|q| quanta_to_metres(q).to_f64()))
}

/// The most cells all smoke boxes of a world may have together, checked before one is allocated.
///
/// The rule: in WebAssembly the median over a whole run stays under a frame of 16.7 ms in the
/// heaviest scene measured, a source of 3000 K/s over the whole floor, 30 m/s², an open top,
/// 10 mm cells (`examples/smoke_step_time.rs`): 10.7 ms at most. With 1,024 cells it took up to
/// 21.5 ms. That the cost of several boxes goes with the sum of their cells is assumed. The time
/// goes into 128-bit velocities; a faster machine is no reason to raise it.
#[cfg(any(feature = "wasm", test))]
pub(crate) const SMOKE_MAX_CELLS: usize = 512;

/// The gravity (m/s²) a smoke box takes: 2⁻¹⁶, as a film, to 30, the highest one stepped with
/// the heaviest sources.
#[cfg(any(feature = "wasm", test))]
const SMOKE_GRAVITY: ((i64, i64), i64) = ((1, 65_536), 30);

/// The most a cell may be heated (K/s) by all sources over it, the most one was measured with.
#[cfg(any(feature = "wasm", test))]
const SMOKE_MAX_HEATING: f64 = 3000.0;

/// The most soot (kg/(m³·s)) a cell may get from all sources over it.
#[cfg(any(feature = "wasm", test))]
const SMOKE_MAX_SOOTING: f64 = 1.0;

/// The most heat (K) and soot (kg/m³) one puff adds to a cell.
#[cfg(any(feature = "wasm", test))]
const SMOKE_MAX_PUFF: (f64, f64) = (1000.0, 1.0);

/// Add a still box of air at rest as a resident of the world, `cells` = `[nx, ny, nz]` cubic
/// cells of side `cell` (m), its top open or closed. Its constants are [`SmokeConfig::air`]'s
/// with the gravity of the world as it is now, which must point straight down and lie in
/// [`SMOKE_GRAVITY`]; it steps once a frame ([`SmokePlume::set_one_call_a_frame`]) and its walls
/// take heat ([`SmokePlume::set_wall_heat_loss`]). `None`, and nothing changes, for an extent
/// that is no power of two from 4 to 256 (none is rounded), a cell outside 1 mm to 1 m, more
/// than [`SMOKE_MAX_CELLS`] with the boxes already there, another gravity, or a world with a
/// fault recorded.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn add_smoke_box(
    w: &mut PhysicsWorld,
    cells: [usize; 3],
    cell: f64,
    open_top: bool,
) -> Option<usize> {
    let [nx, ny, nz] = cells;
    let own = nx.checked_mul(ny)?.checked_mul(nz)?;
    if w.fault().is_some() || own.checked_add(smoke_cells(w)?)? > SMOKE_MAX_CELLS {
        return None;
    }
    let g = w.config.gravity;
    let ((p, q), most) = SMOKE_GRAVITY;
    let taken = Fix128::from_ratio(p, q)..=Fix128::from_int(most);
    if !g.x.is_zero() || !g.z.is_zero() || !taken.contains(&-g.y) {
        return None;
    }
    let config = SmokeConfig {
        gravity_m_s2: -g.y,
        ..SmokeConfig::air()
    };
    let mut smoke = SmokePlume::new(nx, ny, nz, within(cell, 1.0)?, config).ok()?;
    smoke.set_one_call_a_frame().ok()?;
    smoke.set_wall_heat_loss().ok()?;
    if open_top {
        smoke.set_open_top().ok()?;
    }
    w.add_participant_typed(smoke).ok()
}

/// The cells of all smoke boxes of the world.
#[cfg(any(feature = "wasm", test))]
fn smoke_cells(w: &PhysicsWorld) -> Option<usize> {
    let own = |i| w.participant_as::<SmokePlume, _>(i, |s| s.heat().quanta().len());
    (0..w.participant_count()).try_fold(0_usize, |sum, i| sum.checked_add(own(i).unwrap_or(0)))
}

/// An amount or a rate as a value and in whole quanta of `2^-bits`. `None` when it is negative,
/// past `limit`, not a number, or above 0 but under one quantum.
#[cfg(any(feature = "wasm", test))]
fn smoke_amount(x: f64, limit: f64, bits: u32) -> Option<(Fix128, i64)> {
    let v = within(x, limit)?;
    // a negative one gives a negative count or 0
    let quanta = (v.hi << bits) | i64::try_from(v.lo >> (64 - bits)).ok()?;
    (quanta > 0 || x.abs().to_bits() == 0).then_some((v, quanta))
}

/// The number of cells of a box `lo..hi`, `None` when it is empty or leaves the grid of `smoke`.
#[cfg(any(feature = "wasm", test))]
fn cells_inside(smoke: &SmokePlume, b: &CellBox) -> Option<usize> {
    let g = smoke.velocity();
    let extents = [g.nx, g.ny, g.nz];
    (0..3).try_fold(1, |n, a| {
        (b.lo[a] < b.hi[a] && b.hi[a] <= extents[a]).then(|| n * (b.hi[a] - b.lo[a]))
    })
}

/// Every cell of a box, x fastest, then y, then z.
#[cfg(any(feature = "wasm", test))]
fn cells_of(b: CellBox) -> impl Iterator<Item = [usize; 3]> {
    let CellBox { lo, hi } = b;
    (lo[2]..hi[2])
        .flat_map(move |k| (lo[1]..hi[1]).flat_map(move |j| (lo[0]..hi[0]).map(move |i| [i, j, k])))
}

/// Add a source to the smoke box at participant `index`: `heat` (K/s) and `soot` (kg/(m³·s)) in
/// every cell of `cells`, for good. `None`, and nothing changes:
/// - once the box has stepped (a source changes what a snapshot is of: older ones would be
///   refused);
/// - for a box of cells that is empty or leaves the grid;
/// - for a rate that is negative, not a number or above 0 but under one quantum a second, for two
///   rates of 0, and where the sources over a cell would together pass [`SMOKE_MAX_HEATING`] or
///   [`SMOKE_MAX_SOOTING`];
/// - when the sources would together cover more cells than the box has (each keeps two carried
///   fractions a cell in the state);
/// - for another participant, or a world with a fault recorded.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn add_smoke_source(
    w: &mut PhysicsWorld,
    index: usize,
    cells: CellBox,
    heat: f64,
    soot: f64,
) -> Option<()> {
    let (heat_k_per_s, h) = smoke_amount(heat, SMOKE_MAX_HEATING, HEAT_QUANTUM_BITS)?;
    let (soot_kg_m3_s, s) = smoke_amount(soot, SMOKE_MAX_SOOTING, SOOT_QUANTUM_BITS)?;
    if h == 0 && s == 0 {
        return None;
    }
    let (most_heat, most_soot) = (
        Fix128::from_f64(SMOKE_MAX_HEATING),
        Fix128::from_f64(SMOKE_MAX_SOOTING),
    );
    w.with_participant_mut::<SmokePlume, _>(index, |smoke| {
        let own = cells_inside(smoke, &cells)?;
        if smoke.steps() > 0 {
            return None;
        }
        let covered = smoke
            .sources()
            .iter()
            .try_fold(own, |n, s| n.checked_add(cells_inside(smoke, &s.cells)?))?;
        if covered > smoke.heat().quanta().len() {
            return None;
        }
        let over = |at: [usize; 3]| {
            let (mut heat, mut soot) = (heat_k_per_s, soot_kg_m3_s);
            for s in smoke.sources() {
                let holds = (0..3).all(|a| (s.cells.lo[a]..s.cells.hi[a]).contains(&at[a]));
                if let (
                    true,
                    SourceKind::Rates {
                        heat_k_per_s,
                        soot_kg_m3_s,
                    },
                ) = (holds, s.kind)
                {
                    heat = heat + heat_k_per_s;
                    soot = soot + soot_kg_m3_s;
                }
            }
            heat > most_heat || soot > most_soot
        };
        if cells_of(cells).any(over) {
            return None;
        }
        let kind = SourceKind::Rates {
            heat_k_per_s,
            soot_kg_m3_s,
        };
        smoke.add_source(SmokeSource { cells, kind }).ok()
    })
    .ok()?
}

/// Add `heat` (K) and `soot` (kg/m³) to every cell of `cells` in the smoke box at participant
/// `index`, at any time, whole quanta of each. All or nothing: `None`, and nothing changes, for a
/// box of cells that is empty or leaves the grid, an amount that is negative, not a number, past
/// [`SMOKE_MAX_PUFF`] or above 0 but under one quantum, two amounts of 0, a cell or a total that
/// would leave the integers, another participant, or a world with a fault recorded.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn add_smoke_puff(
    w: &mut PhysicsWorld,
    index: usize,
    cells: CellBox,
    heat: f64,
    soot: f64,
) -> Option<()> {
    let (_, heat) = smoke_amount(heat, SMOKE_MAX_PUFF.0, HEAT_QUANTUM_BITS)?;
    let (_, soot) = smoke_amount(soot, SMOKE_MAX_PUFF.1, SOOT_QUANTUM_BITS)?;
    if heat == 0 && soot == 0 {
        return None;
    }
    w.with_participant_mut::<SmokePlume, _>(index, |smoke| {
        let n = i64::try_from(cells_inside(smoke, &cells)?).ok()?;
        let total = smoke.ledger();
        total.heat_initial.checked_add(heat.checked_mul(n)?)?;
        total.soot_initial.checked_add(soot.checked_mul(n)?)?;
        let held = |[i, j, k]: [usize; 3]| {
            let c = smoke.heat().index(i, j, k);
            let of = |f: &crate::smoke_plume::QuantaField, more: i64| {
                f.quanta()[c]
                    .checked_add(more)
                    .filter(|q| *q <= MAX_CELL_QUANTA)
            };
            Some(([i, j, k], of(smoke.heat(), heat)?, of(smoke.soot(), soot)?))
        };
        let filled = cells_of(cells).map(held).collect::<Option<Vec<_>>>()?;
        for ([i, j, k], heat, soot) in filled {
            smoke.set_initial(i, j, k, heat, soot).ok()?;
        }
        Some(())
    })
    .ok()?
}

/// The heat (K above the air) and the soot (kg/m³) of every cell, x fastest, then y, then z, of
/// the smoke box at participant `index`, `None` when that participant is none.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn smoke_cells_of(w: &PhysicsWorld, index: usize) -> Option<[Vec<f64>; 2]> {
    w.participant_as::<SmokePlume, _>(index, |s| {
        [(s.heat(), HEAT_QUANTUM_BITS), (s.soot(), SOOT_QUANTUM_BITS)].map(|(f, bits)| {
            f.quanta()
                .iter()
                .map(|q| from_quanta(*q, bits).to_f64())
                .collect()
        })
    })
}

/// What the smoke box at participant `index` was given and gave off, summed over its cells:
/// `[heat put in, heat from sources, heat left, heat to the walls, soot put in, soot from
/// sources, soot left]` (K and kg/m³; times the volume of a cell K·m³ and kg), `None` when that
/// participant is none.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn smoke_ledger(w: &PhysicsWorld, index: usize) -> Option<[f64; 7]> {
    w.participant_as::<SmokePlume, _>(index, |s| {
        let (given, left) = (s.ledger(), s.outflow());
        let heat = |q| from_quanta(q, HEAT_QUANTUM_BITS).to_f64();
        let soot = |q| from_quanta(q, SOOT_QUANTUM_BITS).to_f64();
        [
            heat(given.heat_initial),
            heat(given.heat_added),
            heat(left.heat_left),
            heat(s.heat_to_walls()),
            soot(given.soot_initial),
            soot(given.soot_added),
            soot(left.soot_left),
        ]
    })
}

/// Add a dynamic body with `shape`, its mass and inertia from `density`.
pub(crate) fn add_shaped_body(
    w: &mut PhysicsWorld,
    shape: Shape,
    density: f64,
    position: Vec3Fix,
) -> Option<usize> {
    w.add_shaped_body(&shape, positive(density)?, position).ok()
}

/// Give an existing body a collision shape (its mass is unchanged).
pub(crate) fn set_body_shape(w: &mut PhysicsWorld, body: usize, shape: Shape) -> bool {
    body < w.bodies.len() && w.set_body_shape(body, &shape)
}

/// Add the plane `normal · p = offset`; the normal is normalised and must
/// not be zero.
pub(crate) fn add_static_plane(
    w: &mut PhysicsWorld,
    normal: Vec3Fix,
    offset: f64,
) -> Option<usize> {
    let n = normal.try_normalize()?;
    Some(
        w.add_static_collider(StaticCollider::Plane(PlaneCollider::new(
            n,
            finite(offset)?,
        ))),
    )
}

/// Add a height field of `width × depth` heights (row-major, `x` fastest)
/// spaced `spacing` apart from the min corner `origin`.
pub(crate) fn add_static_heightfield(
    w: &mut PhysicsWorld,
    heights: &[f64],
    width: u32,
    depth: u32,
    spacing: f64,
    origin: Vec3Fix,
) -> Option<usize> {
    if width < 2 || depth < 2 {
        return None;
    }
    let count = (width as usize).checked_mul(depth as usize)?;
    if heights.len() != count {
        return None;
    }
    let spacing = positive(spacing)?;
    let heights: Option<Vec<Fix128>> = heights.iter().map(|&h| finite(h)).collect();
    Some(
        w.add_static_collider(StaticCollider::HeightField(HeightField::new(
            heights?, width, depth, spacing, origin,
        ))),
    )
}

/// Add a triangle mesh: `vertices` holds `x, y, z` triples, `indices` holds
/// three vertex indices per triangle.
pub(crate) fn add_static_trimesh(
    w: &mut PhysicsWorld,
    vertices: &[f64],
    indices: &[u32],
) -> Option<usize> {
    if vertices.is_empty()
        || vertices.len() % 3 != 0
        || indices.is_empty()
        || indices.len() % 3 != 0
    {
        return None;
    }
    let verts: Option<Vec<Vec3Fix>> = vertices
        .chunks_exact(3)
        .map(|v| vec3(v[0], v[1], v[2]))
        .collect();
    let verts = verts?;
    if indices.iter().any(|&i| i as usize >= verts.len()) {
        return None;
    }
    Some(
        w.add_static_collider(StaticCollider::TriMesh(TriMesh::from_indexed(
            &verts, indices,
        ))),
    )
}

/// Remove static collider `index` (later colliders shift down by one).
pub(crate) fn remove_static_collider(w: &mut PhysicsWorld, index: usize) -> bool {
    w.remove_static_collider(index).is_some()
}

/// Add `joint` after checking its bodies: both must exist and differ (a
/// joint between a body and itself injects velocity, AUD-A-S34-010).
pub(crate) fn add_joint(w: &mut PhysicsWorld, joint: Joint) -> Option<usize> {
    let (a, b) = joint.bodies();
    if a >= w.bodies.len() || b >= w.bodies.len() || a == b {
        return None;
    }
    Some(w.add_joint(joint))
}

/// Remove joint `index`. The last joint moves into `index` (`swap_remove`).
pub(crate) fn remove_joint(w: &mut PhysicsWorld, index: usize) -> bool {
    w.remove_joint(index).is_some()
}

// ============================================================================
// World queries and body observation
// ============================================================================

/// Target kind codes of a query result, used by every binding: a body, a
/// static collider or an SDF collider (each with its index).
pub(crate) const TARGET_BODY: u32 = 0;
pub(crate) const TARGET_STATIC: u32 = 1;
pub(crate) const TARGET_SDF: u32 = 2;

/// A query hit as the bindings return it: every value of the Rust hit
/// through [`Fix128::to_f64`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct QueryHit {
    pub t: f64,
    pub point: [f64; 3],
    pub normal: [f64; 3],
    /// `(TARGET_*, index)`.
    pub target: (u32, usize),
    /// The body the hit belongs to (`None` for a static collider or an SDF
    /// collider attached to no body).
    pub body: Option<usize>,
}

/// A body observation as the bindings return it (see
/// [`PhysicsWorld::observe_body`]), every value through [`Fix128::to_f64`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Observation {
    pub body_index: usize,
    pub position: [f64; 3],
    pub velocity: [f64; 3],
    /// `[x, y, z, w]`.
    pub rotation: [f64; 4],
    pub angular_velocity: [f64; 3],
    pub sleeping: bool,
    pub in_contact: bool,
}

fn f64x3(v: Vec3Fix) -> [f64; 3] {
    [v.x.to_f64(), v.y.to_f64(), v.z.to_f64()]
}

/// `(TARGET_*, index)` of a query target.
pub(crate) fn target_code(t: RayTarget) -> (u32, usize) {
    match t {
        RayTarget::Body(i) => (TARGET_BODY, i),
        RayTarget::StaticCollider(i) => (TARGET_STATIC, i),
        RayTarget::Sdf(i) => (TARGET_SDF, i),
    }
}

fn shape_hit(h: WorldShapeHit) -> QueryHit {
    QueryHit {
        t: h.t.to_f64(),
        point: f64x3(h.point),
        normal: f64x3(h.normal),
        target: target_code(h.target),
        body: h.body,
    }
}

/// The filter of a binding query: the default [`RayFilter`], ignoring
/// `exclude_body` when given. `None` when `exclude_body` is not a body of `w`.
pub(crate) fn query_filter(w: &PhysicsWorld, exclude_body: Option<usize>) -> Option<RayFilter> {
    match exclude_body {
        None => Some(RayFilter::default()),
        Some(b) if b < w.bodies.len() => Some(RayFilter::default().excluding_body(b)),
        Some(_) => None,
    }
}

/// [`PhysicsWorld::cast_ray`] in f64.
pub(crate) fn cast_ray(
    w: &PhysicsWorld,
    origin: Vec3Fix,
    direction: Vec3Fix,
    max_t: Fix128,
    filter: &RayFilter,
) -> Result<Option<QueryHit>, crate::world_shape_query::WalledQueryRefusal> {
    Ok(w.cast_ray(origin, direction, max_t, filter)?
        .map(|h| QueryHit {
            t: h.t.to_f64(),
            point: f64x3(h.point),
            normal: f64x3(h.normal),
            target: target_code(h.target),
            body: h.body,
        }))
}

/// [`PhysicsWorld::cast_sphere`] in f64.
pub(crate) fn cast_sphere(
    w: &PhysicsWorld,
    center: Vec3Fix,
    radius: Fix128,
    direction: Vec3Fix,
    max_t: Fix128,
    filter: &RayFilter,
) -> Result<Option<QueryHit>, crate::world_shape_query::WalledQueryRefusal> {
    Ok(w.cast_sphere(center, radius, direction, max_t, filter)?
        .map(shape_hit))
}

/// [`PhysicsWorld::cast_capsule`] in f64.
pub(crate) fn cast_capsule(
    w: &PhysicsWorld,
    a: Vec3Fix,
    b: Vec3Fix,
    radius: Fix128,
    direction: Vec3Fix,
    max_t: Fix128,
    filter: &RayFilter,
) -> Result<Option<QueryHit>, crate::world_shape_query::WalledQueryRefusal> {
    Ok(w.cast_capsule(a, b, radius, direction, max_t, filter)?
        .map(shape_hit))
}

/// [`PhysicsWorld::overlap_sphere`] as `(TARGET_*, index)` pairs, sorted.
pub(crate) fn overlap_sphere(
    w: &PhysicsWorld,
    center: Vec3Fix,
    radius: Fix128,
    filter: &RayFilter,
) -> Result<Vec<(u32, usize)>, crate::world_shape_query::WalledQueryRefusal> {
    Ok(w.overlap_sphere(center, radius, filter)?
        .into_iter()
        .map(target_code)
        .collect())
}

/// [`PhysicsWorld::observe_body`] in f64; `None` for an unknown body.
pub(crate) fn observe_body(w: &PhysicsWorld, body: usize) -> Option<Observation> {
    let o = w.observe_body(body)?;
    Some(Observation {
        body_index: o.body_index,
        position: f64x3(o.position),
        velocity: f64x3(o.velocity),
        rotation: [
            o.rotation.x.to_f64(),
            o.rotation.y.to_f64(),
            o.rotation.z.to_f64(),
            o.rotation.w.to_f64(),
        ],
        angular_velocity: f64x3(o.angular_velocity),
        sleeping: o.sleeping,
        in_contact: o.in_contact,
    })
}

/// The contacts of the last step, flat for a host that sees only numbers:
/// `[bodyA, bodyB, kind, speed, px, py, pz, nx, ny, nz]` per contact. `kind` is 0 begin,
/// 1 persist, 2 end, 3 a static collider (`bodyB` is then the collider's index, negated
/// and less one, so it cannot be taken for a body). `speed` is the speed of approach.
#[cfg(feature = "wasm")]
#[must_use]
pub(crate) fn contact_events(world: &PhysicsWorld) -> Vec<f64> {
    use crate::event::ContactEventType;

    let mut out = Vec::new();
    for e in world.contact_events() {
        let kind = match e.event_type {
            ContactEventType::Begin => 0.0,
            ContactEventType::Persist => 1.0,
            ContactEventType::End => 2.0,
        };
        // `relative_velocity` is `(v_a - v_b) . normal` with the normal from b to a, so
        // approaching is negative.
        let speed = (-e.relative_velocity).max(Fix128::ZERO).to_f64();
        out.extend_from_slice(&[e.body_a as f64, e.body_b as f64, kind, speed]);
        out.extend_from_slice(&[e.point.x.to_f64(), e.point.y.to_f64(), e.point.z.to_f64()]);
        out.extend_from_slice(&[
            e.normal.x.to_f64(),
            e.normal.y.to_f64(),
            e.normal.z.to_f64(),
        ]);
    }
    for h in world.static_hits() {
        out.extend_from_slice(&[
            h.body as f64,
            -(h.collider as f64) - 1.0,
            3.0,
            h.speed.to_f64(),
        ]);
        out.extend_from_slice(&[h.point.x.to_f64(), h.point.y.to_f64(), h.point.z.to_f64()]);
        out.extend_from_slice(&[
            h.normal.x.to_f64(),
            h.normal.y.to_f64(),
            h.normal.z.to_f64(),
        ]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::water_film::FilmRefusalCause;
    use crate::world_participant::Participant;

    /// The coupled solids' distances and normals as they were written with `f32::max` /
    /// `f32::min` / `f32::clamp`, the reference for the move to `det_math`
    mod std_minmax {
        pub fn unit_or_up(x: f32, y: f32, z: f32) -> (f32, f32, f32) {
            let len = z.mul_add(z, x.mul_add(x, y * y)).sqrt();
            if len < 1e-10 {
                (0.0, 1.0, 0.0)
            } else {
                (x / len, y / len, z / len)
            }
        }
        pub fn box_distance(p: [f32; 3], h: [f32; 3]) -> f32 {
            let q = [p[0].abs() - h[0], p[1].abs() - h[1], p[2].abs() - h[2]];
            let o = [q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)];
            let outside = o[2].mul_add(o[2], o[0].mul_add(o[0], o[1] * o[1])).sqrt();
            outside + q[0].max(q[1].max(q[2])).min(0.0)
        }
        pub fn box_normal(p: [f32; 3], h: [f32; 3]) -> (f32, f32, f32) {
            let q = [p[0].abs() - h[0], p[1].abs() - h[1], p[2].abs() - h[2]];
            let s = |v: f32| if v < 0.0 { -1.0 } else { 1.0 };
            if q.iter().any(|v| *v > 0.0) {
                let o = [q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)];
                return unit_or_up(o[0] * s(p[0]), o[1] * s(p[1]), o[2] * s(p[2]));
            }
            super::box_normal(p, h)
        }
        pub fn capsule_distance(p: [f32; 3], r: f32, half: f32) -> f32 {
            let dy = p[1] - p[1].clamp(-half, half);
            p[2].mul_add(p[2], p[0].mul_add(p[0], dy * dy)).sqrt() - r
        }
        pub fn capsule_normal(p: [f32; 3], half: f32) -> (f32, f32, f32) {
            unit_or_up(p[0], p[1] - p[1].clamp(-half, half), p[2])
        }
    }

    /// The next `f32` above `x` (`f32::next_up`, written with bits so the crate's minimum
    /// Rust version builds the tests): NaN and `+inf` are kept, both zeros step to the
    /// smallest positive subnormal, a positive value steps its bits up and a negative one
    /// steps them down (towards zero)
    fn next_up(x: f32) -> f32 {
        if x.is_nan() || x == f32::INFINITY {
            return x;
        }
        if x == 0.0 {
            return f32::from_bits(1);
        }
        let b = x.to_bits();
        f32::from_bits(if x > 0.0 { b + 1 } else { b - 1 })
    }

    /// The next `f32` below `x` (`f32::next_down`): the mirror of [`next_up`]
    fn next_down(x: f32) -> f32 {
        -next_up(-x)
    }

    /// Values derived by hand from the IEEE 754 single format: the ulp of 1.0 is
    /// `EPSILON` above it and `EPSILON / 2` below it (the binade changes at 1.0), the
    /// smallest subnormal is bits 1, and the step past `MAX` is `inf`
    #[test]
    fn the_bit_step_helpers_give_the_hand_derived_neighbours() {
        let mut compared = 0;
        let mut eq = |got: f32, want: f32| {
            assert_eq!(got.to_bits(), want.to_bits(), "{got:e} vs {want:e}");
            compared += 1;
        };
        let tiny = f32::from_bits(1);
        eq(next_up(1.0), 1.0 + f32::EPSILON);
        eq(next_down(1.0), 1.0 - f32::EPSILON / 2.0);
        eq(next_up(-1.0), -1.0 + f32::EPSILON / 2.0);
        eq(next_down(-1.0), -1.0 - f32::EPSILON);
        eq(next_up(-0.0), tiny);
        eq(next_up(0.0), tiny);
        eq(next_down(0.0), -tiny);
        eq(next_down(-0.0), -tiny);
        eq(next_up(-tiny), -0.0);
        eq(next_down(tiny), 0.0);
        eq(next_up(f32::MAX), f32::INFINITY);
        eq(next_down(f32::MIN), f32::NEG_INFINITY);
        eq(next_up(f32::INFINITY), f32::INFINITY);
        eq(next_down(f32::NEG_INFINITY), f32::NEG_INFINITY);
        eq(next_up(f32::NEG_INFINITY), f32::MIN);
        eq(next_down(f32::INFINITY), f32::MAX);
        assert!(next_up(f32::NAN).is_nan() && next_down(f32::NAN).is_nan());
        assert_eq!(compared, 16);
    }

    /// The axis values of the parity grid: both zeros, each face of the solids below and
    /// one ulp either side of it, points inside and outside
    fn parity_axis() -> Vec<f32> {
        let mut v = vec![-0.0f32, 0.0, 0.05, 0.37, 1.2];
        for f in [0.1f32, 0.2, 0.25, 0.3, 0.35] {
            v.extend([f, next_up(f), next_down(f)]);
        }
        let neg: Vec<f32> = v.iter().map(|a| -a).collect();
        v.extend(neg);
        v
    }

    fn bits3(n: (f32, f32, f32)) -> [u32; 3] {
        [n.0.to_bits(), n.1.to_bits(), n.2.to_bits()]
    }

    /// The move from `f32::max` / `min` / `clamp` to `det_math`'s keeps every distance and
    /// normal of the coupled solids bit for bit, through the collider the binding builds,
    /// at every point of a grid with both zeros and both sides of each face. The two
    /// differ only on an equal pair of zeros of opposite sign (std's max / min leave the
    /// sign to the target) and on a NaN payload. Neither reaches these forms:
    /// `q = |p| - h` with `h > 0` is never `-0` (an exact `|p| - h` rounds to `+0`), so
    /// `max(q, 0)` / `min(.., 0)` never see a mixed pair; `f32::clamp` is two
    /// comparisons and returns `y` itself on a tie, as `min(max(y, lo), hi)` does for
    /// `y = ±0` against the bounds `-0 / +0` of a capsule with `half = 0`; and the
    /// points come from finite body positions
    #[test]
    fn the_solid_distances_are_bit_identical_to_the_std_min_max_forms() {
        let axis = parity_axis();
        let cube_h = [0.1f32, 0.2, 0.3];
        let cube = WaterSolid::Cuboid { h: cube_h }.collider().expect("cuboid");
        let caps = [(0.1f32, 0.25f32), (0.1, 0.0)];
        let capsules: Vec<_> = caps
            .iter()
            .map(|&(r, half)| WaterSolid::Capsule { r, half }.collider().expect("capsule"))
            .collect();
        let mut compared = 0usize;
        let mut zero_half_zero_y = 0usize;
        for &x in &axis {
            for &y in &axis {
                for &z in &axis {
                    let p = [x, y, z];
                    assert_eq!(
                        cube.field.distance(x, y, z).to_bits(),
                        std_minmax::box_distance(p, cube_h).to_bits(),
                        "box distance at {p:?}"
                    );
                    assert_eq!(
                        bits3(cube.field.normal(x, y, z)),
                        bits3(std_minmax::box_normal(p, cube_h)),
                        "box normal at {p:?}"
                    );
                    for (c, &(r, half)) in capsules.iter().zip(&caps) {
                        assert_eq!(
                            c.field.distance(x, y, z).to_bits(),
                            std_minmax::capsule_distance(p, r, half).to_bits(),
                            "capsule ({r}, {half}) distance at {p:?}"
                        );
                        assert_eq!(
                            bits3(c.field.normal(x, y, z)),
                            bits3(std_minmax::capsule_normal(p, half)),
                            "capsule ({r}, {half}) normal at {p:?}"
                        );
                        if half == 0.0 && y == 0.0 {
                            zero_half_zero_y += 1;
                        }
                    }
                    compared += 1;
                }
            }
        }
        let n = axis.len();
        assert_eq!(compared, n * n * n, "compared every point");
        assert!(compared > 0);
        // the clamp's tie against the bounds -0 / +0 is reached, with both zeros of y
        let zeros = axis.iter().filter(|v| **v == 0.0).count();
        assert!(axis.iter().any(|v| v.to_bits() == (-0.0f32).to_bits()));
        assert!(axis.iter().any(|v| v.to_bits() == 0.0f32.to_bits()));
        assert_eq!(zero_half_zero_y, zeros * n * n, "y = ±0 at every (x, z)");
    }

    /// A NaN coordinate, which the binding's entries cannot pass (they read finite body
    /// and particle positions), gets the Law's answer: `max` / `min` with one NaN operand
    /// give the other operand, and `clamp` of a NaN gives NaN. Expected values derived by
    /// hand for the box of half extents (0.1, 0.2, 0.3): with `x` NaN, `q = (NaN, -0.2,
    /// -0.3)`, every `max(q, 0)` is 0, the inside term is `min(max(NaN, -0.2), 0) = -0.2`,
    /// so the distance is `0 + (-0.2)`; with `y` or `z` NaN the largest finite `q` is
    /// `-0.1`. The normal with `x` NaN: no `q > 0`, the comparisons with NaN are false, so
    /// the nearest face is y's, `(0, 1, 0)` for `y = +0`. The capsule with `y` NaN: the
    /// clamp gives NaN, so the distance and every normal component are NaN (their sign is
    /// not fixed by the Law, only that they are NaN)
    #[test]
    fn a_nan_coordinate_gets_the_law_max_min_clamp_answer() {
        let nan = f32::NAN;
        let cube = WaterSolid::Cuboid { h: [0.1, 0.2, 0.3] }
            .collider()
            .expect("cuboid");
        let minus = |h: f32| (0.0f32 - h).to_bits();
        let cases = [
            ([nan, 0.0, 0.0], minus(0.2)),
            ([0.0, nan, 0.0], minus(0.1)),
            ([0.0, 0.0, nan], minus(0.1)),
        ];
        for (p, want) in cases {
            assert_eq!(
                cube.field.distance(p[0], p[1], p[2]).to_bits(),
                want,
                "box at {p:?}"
            );
        }
        assert_eq!(
            bits3(cube.field.normal(nan, 0.0, 0.0)),
            bits3((0.0, 1.0, 0.0)),
            "box normal with x NaN"
        );
        let mut compared = cases.len() + 1;
        for (r, half) in [(0.1f32, 0.25f32), (0.1, 0.0)] {
            let c = WaterSolid::Capsule { r, half }.collider().expect("capsule");
            assert!(
                c.field.distance(0.0, nan, 0.0).is_nan(),
                "capsule ({r}, {half})"
            );
            let n = c.field.normal(0.5, nan, 0.0);
            assert!(
                n.0.is_nan() && n.1.is_nan() && n.2.is_nan(),
                "capsule ({r}, {half}) normal {n:?}"
            );
            compared += 2;
        }
        assert_eq!(compared, 8);
    }

    /// A world of `n` dynamic bodies in a row with `residents` mutual attractions
    fn attracting_row(n: usize, residents: usize) -> PhysicsWorld {
        use crate::solver::{RigidBody, SolverConfig};
        let mut w = PhysicsWorld::new(SolverConfig::default());
        for i in 0..n {
            let x = Fix128::from_int(i64::try_from(i).unwrap());
            w.add_body(RigidBody::new_dynamic(
                Vec3Fix::new(x, Fix128::ZERO, Fix128::ZERO),
                Fix128::ONE,
            ));
        }
        for _ in 0..residents {
            let law = DirectSum::new(Fix128::ONE, Fix128::ONE).unwrap();
            w.add_participant_typed(NBodyParticipant::new(law)).unwrap();
        }
        w
    }

    /// The work of a world is the sum over its attractions of pairs, substeps and the units of
    /// a pair: the number of substeps that meets the cap exactly is taken, one more is refused
    /// and leaves the old number, and with two residents the same number is refused.
    #[test]
    fn substeps_are_refused_past_the_work_of_the_residents() {
        let most = RESIDENT_MAX_WORK / NBODY_PAIR_WORK;
        assert!((most + 1) * NBODY_PAIR_WORK > RESIDENT_MAX_WORK);
        // one pair
        let mut w = attracting_row(2, 1);
        assert!(set_substeps(&mut w, most));
        assert_eq!(w.config.substeps, most);
        for over in [most + 1, 1 << (usize::BITS / 8 * 5), usize::MAX] {
            assert!(!set_substeps(&mut w, over), "{over}");
            assert_eq!(w.config.substeps, most);
        }
        let mut two = attracting_row(2, 2);
        let before = two.config.substeps;
        assert!(!set_substeps(&mut two, most));
        assert_eq!(two.config.substeps, before);
        assert!(set_substeps(&mut two, most / 2));
        // 33 bodies are 528 pairs
        let mut row = attracting_row(33, 1);
        assert!(set_substeps(&mut row, most / 528));
        assert!(!set_substeps(&mut row, most / 528 + 1));
        // none, or a single body: no work, any number
        for mut free in [attracting_row(40, 0), attracting_row(1, 1)] {
            for any in [0, 1, usize::MAX] {
                assert!(set_substeps(&mut free, any));
                assert_eq!(free.config.substeps, any);
            }
        }
    }

    /// A world of dynamic bodies of the masses `free` and static bodies in a row, 8 apart, with
    /// the ids and the given masses (0 for the dynamic ones) for [`add_nbody`]
    fn row_of(free: &[f64], fixed: &[f64]) -> (PhysicsWorld, Vec<u32>, Vec<f64>) {
        use crate::solver::{RigidBody, SolverConfig};
        let mut w = PhysicsWorld::new(SolverConfig::default());
        let mut given = Vec::new();
        for (i, &m) in free.iter().chain(fixed).enumerate() {
            let x = Fix128::from_int(8 * i64::try_from(i).unwrap());
            let place = Vec3Fix::new(x, Fix128::ZERO, Fix128::ZERO);
            if i < free.len() {
                w.add_body(RigidBody::new_dynamic(place, Fix128::from_f64(m)));
                given.push(0.0);
            } else {
                w.add_body(RigidBody::new_static(place));
                given.push(m);
            }
        }
        let ids = (0..u32::try_from(given.len()).unwrap()).collect();
        (w, ids, given)
    }

    /// Add the attraction and check that a refusal changed nothing
    fn attract(
        w: &mut PhysicsWorld,
        bodies: &[u32],
        fixed_masses: &[f64],
        g: f64,
        softening: f64,
    ) -> bool {
        let before = w.state_digest();
        let count = w.participant_kinds().len();
        let args = NBodyArgs {
            bodies,
            fixed_masses,
            g,
            softening,
        };
        let index = add_nbody(w, &args);
        match index {
            Some(i) => assert_eq!((i, w.participant_kinds().len()), (count, count + 1)),
            None => {
                assert_eq!(w.participant_kinds().len(), count);
                assert_eq!(w.state_digest(), before, "a refusal changed the world");
            }
        }
        index.is_some()
    }

    #[test]
    fn an_attractions_arguments_are_checked() {
        let scene = || row_of(&[1.0, 2.0], &[3.0]);
        let (mut w, ids, given) = scene();
        assert!(attract(&mut w, &ids, &given, 1.0, 0.5), "the scene itself");
        let refused = |what: &str, ids: &[u32], given: &[f64], g: f64, softening: f64| {
            let (mut w, _, _) = scene();
            assert!(!attract(&mut w, ids, given, g, softening), "{what}");
        };
        refused("lengths", &ids, &given[..2], 1.0, 0.5);
        refused("empty", &[], &[], 1.0, 0.5);
        refused("one body", &[0], &[0.0], 1.0, 0.5);
        refused("no such body", &[0, 1, 3], &[0.0; 3], 1.0, 0.5);
        refused("listed twice", &[0, 1, 0], &[0.0; 3], 1.0, 0.5);
        refused("a mass for a dynamic one", &[0, 1], &[0.0, 1.0], 1.0, 0.5);
        refused("no mass for a static one", &ids, &[0.0; 3], 1.0, 0.5);
        for bad in [-1.0, f64::NAN, f64::INFINITY, 1e30, 1e-30] {
            refused("a bad mass", &ids, &[0.0, 0.0, bad], 1.0, 0.5);
        }
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e30, 1e-30] {
            refused("a bad g", &ids, &given, bad, 0.5);
            refused("a bad softening", &ids, &given, 1.0, bad);
        }
        let (mut fixed, ids, given) = row_of(&[], &[1.0, 1.0]);
        assert!(!attract(&mut fixed, &ids, &given, 1.0, 0.5), "all fixed");
    }

    /// Each bound at its value and just past it, in scenes that meet the other bounds. The
    /// numbers are powers of two and are worked out in the comments.
    #[test]
    fn an_attraction_stays_in_range() {
        let two = |e: i64| f64::from_bits(u64::try_from(1023 + e).unwrap() << 52);
        let up = |x: f64| x * (1.0 + two(-52));
        // softening 2^-10 and the largest G, 2^32
        for (g, softening, taken) in [
            (1.0, two(-10), true),
            (1.0, two(-10) * (1.0 - two(-53)), false),
            (two(32), two(10), true),
            (up(two(32)), two(10), false),
        ] {
            let (mut w, ids, given) = row_of(&[1.0, 1.0], &[]);
            assert_eq!(
                attract(&mut w, &ids, &given, g, softening),
                taken,
                "{g} {softening}"
            );
        }
        for (what, g, softening, free, fixed, taken) in [
            // G·Σm/ε² = 2^29 + 2^29 = 2^30
            ("pull", 1.0, 1.0, vec![two(29)], vec![two(29)], true),
            ("pull", 1.0, 1.0, vec![two(29)], vec![two(29) + 1.0], false),
            // that times the largest mass: 2^30 · 2^32 = 2^62, 2^30 · 2^33 = 2^63
            ("force", two(-3), 1.0, vec![two(32)], vec![two(32)], true),
            ("force", two(-4), 1.0, vec![two(33)], vec![two(33)], false),
            // G·m = 2^62, and with one more in m
            (
                "product",
                two(32),
                two(17),
                vec![two(-10)],
                vec![two(30)],
                true,
            ),
            (
                "product",
                two(32),
                two(17),
                vec![two(-10)],
                vec![two(30) + 1.0],
                false,
            ),
            // G·m·m = 2^62, and with one more in m
            ("pair", 1.0, 4.0, vec![two(31)], vec![two(31)], true),
            ("pair", 1.0, 4.0, vec![two(31)], vec![two(31) + 1.0], false),
            // G·m·m/ε = 2^60 a pair: 3 pairs of 3 bodies, 6 of 4 (their pull is 2^30)
            ("energy", two(-4), 1.0, vec![two(32); 3], vec![], true),
            ("energy", two(-4), 1.0, vec![two(32); 4], vec![], false),
        ] {
            let (mut w, ids, given) = row_of(&free, &fixed);
            assert_eq!(
                attract(&mut w, &ids, &given, g, softening),
                taken,
                "{what}: {free:?} {fixed:?}"
            );
        }
        // where a body starts, how fast it moves and turns; the smallest number of the format
        // is as far out as it gets
        let ulp = Fix128::from_raw(0, 1);
        let least = Fix128::from_raw(i64::MIN, 0);
        let (far, fast) = (Fix128::from_int(1 << 40), Fix128::from_int(1 << 20));
        let mut compared = 0;
        for body in 0..3 {
            for field in 0..3 {
                let most = if field == 0 { far } else { fast };
                for axis in 0..3 {
                    for (value, taken) in [
                        (most, true),
                        (-most, true),
                        (most + ulp, false),
                        (-most - ulp, false),
                        (least, false),
                    ] {
                        let (mut w, ids, given) = row_of(&[1.0, 1.0], &[1.0]);
                        let b = &mut w.bodies[body];
                        let v = match field {
                            0 => &mut b.position,
                            1 => &mut b.velocity,
                            _ => &mut b.angular_velocity,
                        };
                        *[&mut v.x, &mut v.y, &mut v.z][axis] = value;
                        assert_eq!(
                            attract(&mut w, &ids, &given, 1.0, 0.5),
                            taken,
                            "body {body}, field {field}, axis {axis}, {value:?}"
                        );
                        compared += 1;
                    }
                }
            }
        }
        assert_eq!(compared, 135);
    }

    /// The cap is on pairs times substeps, summed over the attractions of a world. Pairs of
    /// two fixed bodies do not count, and the list is measured before it is read.
    #[test]
    fn the_attractions_of_a_world_share_one_cap() {
        let most = RESIDENT_MAX_WORK / NBODY_PAIR_WORK;
        // 8 substeps: the largest crowd that fits, and one body more
        let n = (2..)
            .take_while(|n| n * (n - 1) / 2 * 8 <= most)
            .last()
            .unwrap();
        assert_eq!(n, 57, "the crowd the documentation names");
        for (n, taken) in [(n, true), (n + 1, false)] {
            let (mut w, ids, given) = row_of(&vec![1.0; n], &[]);
            assert_eq!(w.config.substeps, 8);
            assert_eq!(attract(&mut w, &ids, &given, 1.0, 1.0), taken, "{n} bodies");
        }
        // one dynamic body and `most / 8` fixed ones: that many pairs
        for (fixed, taken) in [(most / 8, true), (most / 8 + 1, false)] {
            let (mut w, ids, given) = row_of(&[1.0], &vec![1.0; fixed]);
            assert_eq!(
                attract(&mut w, &ids, &given, 1.0, 1.0),
                taken,
                "{fixed} fixed"
            );
        }
        // two attractions share it: one pair each
        let (mut w, _, _) = row_of(&[1.0; 6], &[]);
        assert!(set_substeps(&mut w, most / 2));
        assert!(attract(&mut w, &[0, 1], &[0.0; 2], 1.0, 1.0));
        assert!(attract(&mut w, &[2, 3], &[0.0; 2], 1.0, 1.0));
        assert!(!attract(&mut w, &[4, 5], &[0.0; 2], 1.0, 1.0), "the third");
        assert!(!set_substeps(&mut w, most / 2 + 1));
        assert_eq!(w.config.substeps, most / 2);
        assert!(set_substeps(&mut w, most / 3));
        assert!(attract(&mut w, &[4, 5], &[0.0; 2], 1.0, 1.0));
        // a list far past the cap, of bodies that do not exist
        let (mut w, _, _) = row_of(&[1.0; 2], &[]);
        let long = vec![u32::MAX; 1 << 20];
        assert!(!attract(&mut w, &long, &vec![0.0; 1 << 20], 1.0, 1.0));
    }

    /// Two attractions may share a body, but no pair that attracts: a pair of two fixed bodies
    /// does not. One without a list holds every dynamic body.
    #[test]
    fn no_pair_attracts_twice() {
        let world = || row_of(&[1.0; 4], &[1.0; 2]).0;
        let given = |ids: &[u32]| -> Vec<f64> {
            ids.iter().map(|&i| f64::from(u8::from(i >= 4))).collect()
        };
        for (first, second, taken) in [
            (vec![0, 1], vec![2, 3], true),
            (vec![0, 1], vec![1, 2], true),
            (vec![0, 1], vec![2, 1, 0], false),
            (vec![0, 4], vec![1, 4], true),
            (vec![0, 4], vec![4, 0], false),
            (vec![0, 4, 5], vec![1, 4, 5], true),
        ] {
            let mut w = world();
            assert!(attract(&mut w, &first, &given(&first), 1.0, 1.0));
            assert_eq!(
                attract(&mut w, &second, &given(&second), 2.0, 1.0),
                taken,
                "{first:?} then {second:?}"
            );
        }
        let mut w = world();
        let law = DirectSum::new(Fix128::ONE, Fix128::ONE).unwrap();
        w.add_participant_typed(NBodyParticipant::new(law)).unwrap();
        assert!(!attract(&mut w, &[0, 1], &[0.0; 2], 1.0, 1.0));
        assert!(attract(&mut w, &[0, 4], &[0.0, 1.0], 1.0, 1.0));
    }

    /// Golden, changed on purpose only, together with its twin in `tests/js/bindings.test.mjs`
    /// (the mixed attractions' digest): a fixed sun, three bodies around it, two of which
    /// collide, a softened pair of its own and a body outside both lists, for 120 steps, end on
    /// these bytes on every platform, through the calls the page makes
    #[test]
    fn mixed_attractions_end_on_the_pinned_digest() {
        use crate::solver::{RigidBody, SolverConfig};
        let mut w = PhysicsWorld::new(SolverConfig::default());
        w.config.gravity = Vec3Fix::ZERO;
        let at = |p: [f64; 3]| {
            let [x, y, z] = p.map(Fix128::from_f64);
            Vec3Fix::new(x, y, z)
        };
        let sun = w.add_body(RigidBody::new_static(at([0.0; 3])));
        let mut ids = vec![u32::try_from(sun).unwrap()];
        for (p, v, mass) in [
            ([8.0, 0.0, 0.0], [0.0, 3.0, 0.0], 1.0),
            ([8.0, 1.5, 0.25], [0.0, 1.0, 0.0], 0.5),
            ([0.0, -12.0, 1.0], [2.5, 0.0, 0.25], 2.0),
            ([40.0, 0.0, 0.0], [0.0, 0.5, 0.0], 3.0),
            ([42.0, 0.0, 0.0], [0.0, -0.5, 0.0], 3.0),
            ([4.0, 4.0, 4.0], [0.25, 0.0, 0.0], 1.0),
        ] {
            let mut body = RigidBody::new_dynamic(at(p), Fix128::from_f64(mass));
            body.velocity = at(v);
            ids.push(u32::try_from(w.add_body(body)).unwrap());
        }
        for id in [1, 2] {
            assert!(set_collision_radius(&mut w, id, 0.5));
        }
        assert!(attract(
            &mut w,
            &ids[..4],
            &[64.0, 0.0, 0.0, 0.0],
            1.0,
            0.25
        ));
        assert!(attract(&mut w, &ids[4..6], &[0.0; 2], 2.0, 0.5));
        for _ in 0..120 {
            w.step(Fix128::from_f64(1.0 / 60.0)).expect("a step");
        }
        let hex: String = w
            .state_digest()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            hex,
            "be4dd677fa4766ac8259d9c753743fdfa2d0de33b55e195f80b20ccc8dcfc5bb"
        );
    }

    /// The potential is `-G·m·m/sqrt(r² + ε²)`, 0 before the first step; there is none for
    /// another resident, past the last one and in a faulted world, where nothing can be added
    /// and the substeps stay.
    #[test]
    fn an_attractions_potential_is_read_and_a_fault_closes_it() {
        let mut w = attracting_row(2, 0);
        w.config.gravity = Vec3Fix::ZERO;
        assert!(attract(&mut w, &[0, 1], &[0.0; 2], 3.0, 0.75));
        assert_eq!(nbody_potential(&w, 0), Some(0.0));
        assert_eq!(nbody_potential(&w, 1), None);
        w.config.substeps = 1;
        w.step(Fix128::from_ratio(1, 64)).unwrap();
        // 1 apart: sqrt(1 + 9/16) = 5/4
        let u = nbody_potential(&w, 0).unwrap();
        assert!((u + 2.4).abs() < 1e-15, "{u}");
        let zone = BuoyancyZoneArgs {
            min: Vec3Fix::ZERO,
            max: Vec3Fix::new(Fix128::ONE, Fix128::ONE, Fix128::ONE),
            density: 1.0,
            gravity: 1.0,
            drag_linear: 0.0,
            drag_quadratic: 0.0,
        };
        assert_eq!(add_buoyancy_zone(&mut w, &zone), Some(1));
        assert_eq!(nbody_potential(&w, 1), None, "a buoyancy zone");

        w.bodies[0].velocity.x = Fix128::from_int(1 << 30);
        assert!(w.step(Fix128::from_ratio(1, 64)).is_err());
        assert!(w.fault().is_some());
        assert_eq!(nbody_potential(&w, 0), None);
        assert!(!set_substeps(&mut w, 2));
        assert_eq!(w.config.substeps, 1);
        let args = NBodyArgs {
            bodies: &[0, 1],
            fixed_masses: &[0.0, 0.0],
            g: 1.0,
            softening: 1.0,
        };
        assert_eq!(add_nbody(&mut w, &args), None);
    }

    fn block_of(cells: [i64; 3]) -> WaterBlockArgs {
        block_in(cells, cells[1] + 1)
    }

    /// A block of `cells` lattice cells at 0.1 m from the origin, in a tank as wide and
    /// deep as the block and `tank_y` cells tall
    fn block_in(cells: [i64; 3], tank_y: i64) -> WaterBlockArgs {
        let v = |c: [i64; 3]| {
            Vec3Fix::new(
                Fix128::from_ratio(c[0], 10),
                Fix128::from_ratio(c[1], 10),
                Fix128::from_ratio(c[2], 10),
            )
        };
        WaterBlockArgs {
            min: Vec3Fix::ZERO,
            max: v(cells),
            spacing: 0.1,
            tank_min: Vec3Fix::ZERO,
            tank_max: v([cells[0], tank_y, cells[2]]),
        }
    }

    /// The cap counts the water and its tank together. The totals are the closed form
    /// `n + (nx + 4)(ty + 2)(nz + 4) - nx ty nz` for a block of `nx ny nz` cells in a tank
    /// `ty` cells tall (2 shells): 12 x 30 x 28 in a tank of 30 is 10080 + 6304 = 16384,
    /// exactly the cap, and is added; 13 x 33 x 23 in a tank of 35 is 9867 + 6518 = 16385
    /// and is refused with nothing added.
    #[test]
    fn a_water_block_at_the_total_cap_is_added_and_one_past_it_is_refused() {
        assert_eq!(WATER_MAX_PARTICLES, 16_384);
        let mut w = PhysicsWorld::new(crate::solver::SolverConfig::default());
        let over = block_in([13, 33, 23], 35);
        let s = Fix128::from_f64(over.spacing);
        assert_eq!(
            Fluid::box_boundary(over.tank_min, over.tank_max, s, 2).len(),
            6518,
            "the closed form above"
        );
        assert_eq!(add_water_block(&mut w, &over), None);
        assert_eq!(w.participant_count(), 0);
        let at = block_in([12, 30, 28], 30);
        assert_eq!(add_water_block(&mut w, &at), Some(0));
        assert_eq!(fluid_particles(&w, 0).map(|p| p.len()), Some(10_080));
        assert_eq!(
            Fluid::box_boundary(at.tank_min, at.tank_max, s, 2).len(),
            16_384 - 10_080
        );
    }

    /// A tiny block in a tank of 100 x 5 x 100 m at spacing 0.01 m would lay about 2e8
    /// boundary particles: the count stops at the cap on the first side (10000 cells), so the
    /// block is refused before anything is laid or allocated. A count without the per-side
    /// stops steps once per cell (about 1e14 steps for the side of 2^40 m) and does not end,
    /// so the refusals run on a thread and are waited for: past the bound the test fails with
    /// its own message instead of running on.
    #[test]
    fn a_tank_far_past_the_cap_is_refused_before_it_is_laid() {
        let a = WaterBlockArgs {
            min: Vec3Fix::ZERO,
            max: Vec3Fix::new(
                Fix128::from_ratio(1, 50),
                Fix128::from_ratio(1, 50),
                Fix128::from_ratio(1, 50),
            ),
            spacing: 0.01,
            tank_min: Vec3Fix::ZERO,
            tank_max: Vec3Fix::new(
                Fix128::from_int(100),
                Fix128::from_int(5),
                Fix128::from_int(100),
            ),
        };
        // a side of more cells than any count can hold is refused by the same stop
        let far = WaterBlockArgs {
            tank_max: Vec3Fix::new(
                Fix128::from_int(1 << 40),
                Fix128::from_int(5),
                Fix128::from_int(100),
            ),
            ..a
        };
        // and a block of that size in it: its own cells are counted up to the cap only
        let huge = WaterBlockArgs {
            max: Vec3Fix::new(Fix128::from_int(1 << 40), Fix128::ONE, Fix128::ONE),
            ..far
        };
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let s = Fix128::from_f64(a.spacing);
            let counted =
                Fluid::box_boundary_count(a.tank_min, a.tank_max, s, 2, WATER_MAX_PARTICLES);
            let mut w = PhysicsWorld::new(crate::solver::SolverConfig::default());
            let first = add_water_block(&mut w, &a);
            let first_count = w.participant_count();
            let far_added = add_water_block(&mut w, &far);
            let huge_added = add_water_block(&mut w, &huge);
            let _ = tx.send((
                counted,
                first,
                first_count,
                far_added,
                huge_added,
                w.participant_count(),
            ));
        });
        let (counted, first, first_count, far_added, huge_added, count) = rx
            .recv_timeout(std::time::Duration::from_secs(20))
            .expect("the tanks past the cap were not refused within 20 s");
        assert_eq!(counted, None);
        assert_eq!(first, None);
        assert_eq!(first_count, 0);
        assert_eq!(far_added, None);
        assert_eq!(huge_added, None);
        assert_eq!(count, 0);
    }

    /// A block that is not inside its tank on any one side is refused with nothing added.
    #[test]
    fn a_water_block_outside_its_tank_is_refused() {
        let mut w = PhysicsWorld::new(crate::solver::SolverConfig::default());
        let tenth = Fix128::from_ratio(1, 10);
        let inside = block_of([4, 4, 4]);
        let shifts = [
            (Vec3Fix::new(-tenth, Fix128::ZERO, Fix128::ZERO), true),
            (Vec3Fix::new(Fix128::ZERO, -tenth, Fix128::ZERO), true),
            (Vec3Fix::new(Fix128::ZERO, Fix128::ZERO, -tenth), true),
            (Vec3Fix::new(tenth, Fix128::ZERO, Fix128::ZERO), false),
            (
                Vec3Fix::new(Fix128::ZERO, Fix128::from_int(1), Fix128::ZERO),
                false,
            ),
            (Vec3Fix::new(Fix128::ZERO, Fix128::ZERO, tenth), false),
        ];
        for (d, low) in shifts {
            // `low`: the block's lower corner leaves the tank; otherwise its upper one does
            let a = WaterBlockArgs {
                min: if low { inside.min + d } else { inside.min },
                max: if low { inside.max } else { inside.max + d },
                ..inside
            };
            assert_eq!(add_water_block(&mut w, &a), None, "{d:?} low {low}");
        }
        assert_eq!(w.participant_count(), 0);
        assert_eq!(add_water_block(&mut w, &inside), Some(0));
    }
    /// oracle: the closed forms of the shapes (distance `|p| - r` for the ball, the box
    /// distance `|max(q, 0)| + min(max q, 0)` with `q = |p| - h`, the capsule's segment
    /// distance), the bounding half extents, and the refusals of each size.
    #[test]
    fn water_solids_follow_their_closed_forms_and_refuse_bad_sizes() {
        assert_eq!(
            WaterSolid::new(0, 0.5, 0.0, 0.0),
            Some(WaterSolid::Sphere { r: 0.5 })
        );
        assert_eq!(
            WaterSolid::new(1, 0.1, 0.2, 0.3),
            Some(WaterSolid::Cuboid { h: [0.1, 0.2, 0.3] })
        );
        assert_eq!(
            WaterSolid::new(2, 0.1, 0.0, 0.0),
            Some(WaterSolid::Capsule { r: 0.1, half: 0.0 })
        );
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e300] {
            assert_eq!(WaterSolid::new(0, bad, 0.0, 0.0), None, "{bad}");
            assert_eq!(WaterSolid::new(1, 0.1, bad, 0.1), None, "{bad}");
            assert_eq!(WaterSolid::new(2, bad, 0.1, 0.0), None, "{bad}");
        }
        assert_eq!(WaterSolid::new(2, 0.1, -0.1, 0.0), None);
        assert_eq!(WaterSolid::new(3, 0.1, 0.1, 0.1), None);
        assert_eq!(WaterSolid::Sphere { r: 0.5 }.bound(), [0.5; 3]);
        assert_eq!(
            WaterSolid::Cuboid { h: [0.1, 0.2, 0.3] }.bound(),
            [0.1, 0.2, 0.3]
        );
        assert_eq!(
            WaterSolid::Capsule { r: 0.1, half: 0.4 }.bound(),
            [0.1, 0.5, 0.1]
        );
        let h = [0.1, 0.2, 0.3];
        assert_eq!(box_distance([0.0; 3], h), -0.1);
        assert_eq!(box_distance([0.4, 0.6, 0.3], h), 0.5);
        assert_eq!(box_normal([0.09, 0.0, 0.0], h), (1.0, 0.0, 0.0));
        assert_eq!(box_normal([0.0, -0.19, 0.0], h), (0.0, -1.0, 0.0));
        assert_eq!(box_normal([0.0, 0.0, 0.5], h), (0.0, 0.0, 1.0));
        assert_eq!(unit_or_up(0.0, 0.0, 0.0), (0.0, 1.0, 0.0));
        assert_eq!(unit_or_up(0.0, 0.0, -2.0), (0.0, 0.0, -1.0));
        for solid in [
            WaterSolid::Sphere { r: 0.5 },
            WaterSolid::Cuboid { h },
            WaterSolid::Capsule { r: 0.1, half: 0.4 },
        ] {
            assert!(solid.collider().is_some(), "{solid:?}");
        }
    }

    // ---- water film (add_water_film): the oracles are written out here, not read from the film

    /// One quantum of depth (m)
    const FILM_Q: f64 = 1.0 / 4_294_967_296.0;
    /// 1 mm/h in m/s
    const FILM_MMH: f64 = 1.0 / 3.6e6;

    fn film_world(g: f64, substeps: usize) -> PhysicsWorld {
        PhysicsWorld::new(crate::solver::SolverConfig {
            gravity: Vec3Fix::new(Fix128::ZERO, Fix128::from_f64(-g), Fix128::ZERO),
            substeps,
            ..Default::default()
        })
    }

    /// A film of 6 x 3 cells of 2 cm, off the origin, no two values alike
    fn film_args(heights: &[f64]) -> WaterFilmArgs<'_> {
        WaterFilmArgs {
            nx: 6,
            nz: 3,
            cell: 0.02,
            origin_x: 1.5,
            origin_z: -0.25,
            heights,
            rain_mm_per_hour: 0.0,
            evaporation_mm_per_hour: 0.0,
            open_edge: false,
            spray: false,
        }
    }

    /// Rain less evaporation on a level bed with walls: `(r - e) t` in every cell, with the
    /// evaporation late by the time the rain takes to lay down the wet threshold (1 µm) and one
    /// world substep; and the ledger's parts are the rates' own closed forms
    #[test]
    fn a_water_film_takes_its_rain_and_its_evaporation() {
        let mut w = film_world(20.0, 8);
        let (r, e, steps) = (400.0, 150.0, 240);
        let film = add_water_film(
            &mut w,
            &WaterFilmArgs {
                rain_mm_per_hour: r,
                evaporation_mm_per_hour: e,
                ..film_args(&[0.0; 18])
            },
        )
        .expect("film");
        for _ in 0..steps {
            w.step(Fix128::from_ratio(1, 60)).expect("step");
        }
        let t = f64::from(steps) / 60.0;
        let slack = 2.0 * FILM_Q + e * FILM_MMH * (1e-6 / (r * FILM_MMH) + 1.0 / 480.0);
        let depths = water_film_depths(&w, film).expect("depths");
        assert_eq!(depths.len(), 18);
        for h in &depths {
            assert!((h - (r - e) * FILM_MMH * t).abs() <= slack, "{h}");
        }
        let [rain, poured, evaporated, outflow] = water_film_ledger(&w, film).expect("ledger");
        assert!(
            (rain - 18.0 * r * FILM_MMH * t).abs() <= 36.0 * FILM_Q,
            "{rain}"
        );
        assert!(
            (evaporated - 18.0 * e * FILM_MMH * t).abs() <= 18.0 * slack,
            "{evaporated}"
        );
        assert_eq!((poured, outflow), (0.0, 0.0));
        assert_eq!(rain - evaporated, depths.iter().sum::<f64>());
    }

    /// One open cell drains over its four edges at the critical flux:
    /// `h(t) = (h0^(-1/2) + 2 sqrt(g) t / l)^(-2)`, first order in the step
    #[test]
    fn a_water_film_drains_over_its_open_edge_under_the_worlds_gravity() {
        let (g, l, h0, dt) = (20.0_f64, 0.01, 0.9e-3_f64, 1.0 / 3840.0);
        let depth_after = |open_edge: bool| {
            let mut w = film_world(g, 1);
            let args = WaterFilmArgs {
                nx: 1,
                nz: 1,
                cell: l,
                open_edge,
                ..film_args(&[0.0])
            };
            let film = add_water_film(&mut w, &args).expect("film");
            pour_water(&mut w, film, 1.505, -0.245, h0 * l * l).expect("poured");
            for _ in 0..19 {
                w.step(Fix128::from_ratio(1, 3840)).expect("step");
            }
            water_film_depths(&w, film).expect("depths")[0]
        };
        let root = 1.0 / h0.sqrt() + 2.0 * g.sqrt() * 19.0 * dt / l;
        let expected = 1.0 / (root * root);
        let off = depth_after(true) / expected - 1.0;
        assert!(off.abs() <= 4.0 * (g * h0).sqrt() * dt / l, "{off}");
        assert!((depth_after(false) - h0).abs() <= FILM_Q, "walls hold it");
    }

    /// A pour wets the cell under its point alone, by the volume over the cell's area rounded
    /// down to a whole quantum, and says how much that was; the bed heights are read
    /// `[i + k nx]`, so water put on the one high cell runs off it
    #[test]
    fn a_pour_goes_into_the_cell_under_its_point() {
        let mut w = film_world(20.0, 8);
        let mut heights = [0.0; 18];
        heights[10] = 0.01;
        let args = film_args(&heights);
        let dry = add_water_film(&mut w, &args).expect("first film");
        let film = add_water_film(&mut w, &args).expect("second film");
        assert_eq!((dry, film), (0, 1));
        let (area, volume) = (4e-4, 1.23e-7);
        // the middle of cell (4, 1)
        let got = pour_water(&mut w, film, 1.59, -0.22, volume).expect("poured");
        assert!(
            got <= volume && got > volume - 1.001 * FILM_Q * area,
            "{got}"
        );
        let depths = water_film_depths(&w, film).expect("depths");
        for (c, h) in depths.iter().enumerate() {
            assert_eq!(*h > 0.0, c == 10, "cell {c}: {h}");
        }
        assert!((depths[10] * area - got).abs() <= 1e-12 * got);
        assert_eq!(
            water_film_ledger(&w, film),
            Some([0.0, depths[10], 0.0, 0.0])
        );
        assert_eq!(water_film_depths(&w, dry), Some(vec![0.0; 18]));
        for _ in 0..60 {
            w.step(Fix128::from_ratio(1, 60)).expect("step");
        }
        let after = water_film_depths(&w, film).expect("depths");
        assert!(after[10] < 0.5 * depths[10], "it ran off the high cell");
        assert_eq!(after.iter().sum::<f64>(), depths[10], "none is lost");
    }

    /// Every refusal of a film leaves the world as it was, and the last value inside each
    /// limit is taken
    #[test]
    fn a_water_films_arguments_are_checked() {
        let mut w = film_world(9.80665, 8);
        let dry = w.state_digest();
        let flat = [0.0; 18];
        let good = film_args(&flat);
        let level = |h: f64| {
            let mut heights = [0.0; 18];
            heights[7] = h;
            heights
        };
        let mut bad: Vec<(&str, WaterFilmArgs<'_>)> = Vec::new();
        let beyond = 1_048_577.0;
        for x in [
            f64::NAN,
            f64::INFINITY,
            -1e19,
            4_294_967_296.0,
            beyond,
            -beyond,
        ] {
            bad.push((
                "origin x",
                WaterFilmArgs {
                    origin_x: x,
                    ..good
                },
            ));
            bad.push((
                "origin z",
                WaterFilmArgs {
                    origin_z: x,
                    ..good
                },
            ));
        }
        for x in [f64::NAN, f64::INFINITY, -1.0, 921_601.0, 1e-25, -1e-25] {
            let (rain_mm_per_hour, evaporation_mm_per_hour) = (x, x);
            bad.push((
                "rain",
                WaterFilmArgs {
                    rain_mm_per_hour,
                    ..good
                },
            ));
            bad.push((
                "evaporation",
                WaterFilmArgs {
                    evaporation_mm_per_hour,
                    ..good
                },
            ));
        }
        for cell in [f64::NAN, 0.0, -0.01, 0.00099, 1.001] {
            bad.push(("cell", WaterFilmArgs { cell, ..good }));
        }
        bad.push((
            "one height short",
            WaterFilmArgs {
                heights: &flat[1..],
                ..good
            },
        ));
        bad.push((
            "no cells",
            WaterFilmArgs {
                nx: 0,
                heights: &[],
                ..good
            },
        ));
        let (nx, nz) = (usize::MAX / 2 + 1, 2);
        bad.push((
            "a count that wraps",
            WaterFilmArgs {
                nx,
                nz,
                heights: &[],
                ..good
            },
        ));
        for (what, a) in &bad {
            assert_eq!(add_water_film(&mut w, a), None, "{what}: {a:?}");
        }
        for h in [f64::NAN, f64::INFINITY, 4_294_967_296.0, beyond, -beyond] {
            assert_eq!(add_water_film(&mut w, &film_args(&level(h))), None, "{h}");
        }
        assert_eq!(w.state_digest(), dry, "a refusal changes nothing");
        assert_eq!(w.participant_count(), 0);
        let top = 1_048_576.0;
        let taken = [
            WaterFilmArgs {
                cell: 0.001,
                ..good
            },
            WaterFilmArgs { cell: 1.0, ..good },
            WaterFilmArgs {
                origin_x: top,
                origin_z: -top,
                ..good
            },
            WaterFilmArgs {
                rain_mm_per_hour: 921_600.0,
                ..good
            },
            WaterFilmArgs {
                evaporation_mm_per_hour: 921_600.0,
                ..good
            },
        ];
        for (i, a) in taken.iter().enumerate() {
            assert_eq!(add_water_film(&mut w, a), Some(i), "{a:?}");
        }
        assert!(add_water_film(&mut w, &film_args(&level(top))).is_some());
    }

    /// The cap is on cells times substeps of one world step: at 1 cm and the standard gravity
    /// a film takes one substep of its own in each of the world's 8; at 1 mm it takes
    /// `ceil(8 g h^3 / (3 nu l^2) / 480)` = 55 of them
    #[test]
    fn the_water_films_cap_is_on_the_work_of_a_step() {
        let zeros = vec![0.0; RESIDENT_MAX_WORK / 8 + 128];
        let add = |nx: usize, nz: usize, cell: f64, substeps: usize| {
            let args = WaterFilmArgs {
                nx,
                nz,
                cell,
                heights: &zeros[..nx * nz],
                ..film_args(&[])
            };
            add_water_film(&mut film_world(9.80665, substeps), &args).is_some()
        };
        let rows = RESIDENT_MAX_WORK / 8 / 128;
        assert!(add(128, rows, 0.01, 8));
        assert!(!add(128, rows + 1, 0.01, 8));
        assert!(!add(128, rows, 0.01, 9));
        let cells = RESIDENT_MAX_WORK / (8 * 55);
        assert!(add(cells, 1, 0.001, 8));
        assert!(!add(cells + 1, 1, 0.001, 8));
    }

    /// Films and attractions draw on one budget, whichever comes first: 1024 cells at 8
    /// substeps are 8192 units, 4 bodies are 6 pairs times 8 times 5 = 240, and a film of 7138
    /// cells (57,104) fills what is left exactly. Then neither gets one more unit in, and
    /// `setSubsteps` refuses a ninth substep.
    #[test]
    fn films_and_attractions_share_one_budget() {
        let zeros = vec![0.0; 8192];
        let film = |w: &mut PhysicsWorld, nx: usize| {
            let args = WaterFilmArgs {
                nx,
                nz: 1,
                cell: 0.01,
                heights: &zeros[..nx],
                ..film_args(&[])
            };
            add_water_film(w, &args)
        };
        let pull = |w: &mut PhysicsWorld, bodies: &[u32]| {
            let args = NBodyArgs {
                bodies,
                fixed_masses: &zeros[..bodies.len()],
                g: 1.0,
                softening: 0.1,
            };
            add_nbody(w, &args)
        };
        for film_first in [true, false] {
            let mut w = film_world(9.80665, 8);
            for k in 0..6 {
                let at = Vec3Fix::from_int(3 * k, 5, 0);
                w.add_body(RigidBody::new_dynamic(at, Fix128::ONE));
            }
            if film_first {
                assert_eq!(film(&mut w, 1024), Some(0));
                assert_eq!(pull(&mut w, &[0, 1, 2, 3]), Some(1));
            } else {
                assert_eq!(pull(&mut w, &[0, 1, 2, 3]), Some(0));
                assert_eq!(film(&mut w, 1024), Some(1));
            }
            let before = w.state_digest();
            assert_eq!(film(&mut w, 7139), None);
            assert_eq!(w.state_digest(), before);
            assert_eq!(film(&mut w, 7138), Some(2));
            assert_eq!(residents_work(&mut w, 8), Some(RESIDENT_MAX_WORK));
            assert_eq!(pull(&mut w, &[4, 5]), None);
            assert_eq!(film(&mut w, 1), None);
            assert!(!set_substeps(&mut w, 9) && set_substeps(&mut w, 8));
        }
    }

    /// The cap is on all films of the world together, with the world's substeps at the call:
    /// a second film gets what the first left, to the cell; a world brought over the cap (as a
    /// snapshot can) still steps and lets no other in
    #[test]
    fn the_films_of_a_world_share_the_cap() {
        let zeros = vec![0.0; RESIDENT_MAX_WORK / 8];
        let all = RESIDENT_MAX_WORK / 8;
        let add = |w: &mut PhysicsWorld, nx: usize| {
            let args = WaterFilmArgs {
                nx,
                nz: 1,
                cell: 0.01,
                heights: &zeros[..nx],
                ..film_args(&[])
            };
            add_water_film(w, &args)
        };
        let mut w = film_world(9.80665, 8);
        assert_eq!(add(&mut w, all - 100), Some(0));
        let before = w.state_digest();
        assert_eq!(add(&mut w, 101), None);
        assert_eq!(w.state_digest(), before);
        assert_eq!(add(&mut w, 60), Some(1));
        assert_eq!(add(&mut w, 41), None);
        assert_eq!(add(&mut w, 40), Some(2));
        assert_eq!(add(&mut w, 1), None);
        w.config.substeps = 16;
        w.step(Fix128::from_ratio(1, 60))
            .expect("the films there still step");
        assert_eq!(add(&mut w, 1), None);
        // at 4 a substep of 1/240 s is over the film's longest, 1/256 s: two of its own in each,
        // the same work as at 8; at 5 one is enough
        w.config.substeps = 4;
        assert_eq!(add(&mut w, 1), None);
        w.config.substeps = 5;
        assert_eq!(add(&mut w, 1), Some(3));
    }

    /// The world's substeps with films in it: the number that meets the cap exactly is taken,
    /// one more is refused with the number and the state as they were; without a film any
    /// number is taken
    #[test]
    fn the_worlds_substeps_stay_inside_the_films_cap() {
        let mut w = film_world(9.80665, 8);
        assert!(set_substeps(&mut w, 4096));
        assert!(set_substeps(&mut w, 8));
        let nx = RESIDENT_MAX_WORK / 64;
        let heights = vec![0.0; nx];
        for part in [nx / 4, nx - nx / 4] {
            let args = WaterFilmArgs {
                nx: part,
                nz: 1,
                cell: 0.01,
                heights: &heights[..part],
                ..film_args(&[])
            };
            assert!(add_water_film(&mut w, &args).is_some());
        }
        assert!(set_substeps(&mut w, 64));
        assert_eq!(w.config.substeps, 64);
        let before = w.state_digest();
        for over in [65, 4096, u32::MAX as usize] {
            assert!(!set_substeps(&mut w, over), "{over}");
            assert_eq!(w.config.substeps, 64);
            assert_eq!(w.state_digest(), before);
        }
        assert!(set_substeps(&mut w, 8));
        assert_eq!(w.config.substeps, 8);
    }

    /// Rain on a cell 4 m deep: the film names the cell and the depth, not the passes. A
    /// world stopped by another participant, and one that stepped, have no such report.
    #[test]
    fn a_film_too_deep_to_step_says_so() {
        let dt = Fix128::from_ratio(1, 60);
        let mut w = film_world(9.80665, 8);
        let args = WaterFilmArgs {
            nx: 1,
            nz: 1,
            rain_mm_per_hour: 921_600.0,
            ..film_args(&[0.0])
        };
        let film = add_water_film(&mut w, &args).expect("film");
        let (x, z, area) = (
            args.origin_x + args.cell / 2.0,
            args.origin_z + args.cell / 2.0,
            args.cell * args.cell,
        );
        assert!(pour_water(&mut w, film, x, z, 3.9999 * area).is_some());
        let e = w.step(dt).expect_err("over 4 m");
        let why = film_refusal(&w, &e).expect("the film says why");
        assert_eq!(why.cause, FilmRefusalCause::TooDeep);
        assert_eq!(why.cells.0, Some(0));
        assert!(why.to_string().contains("deeper than"), "{why}");
        let other = StepError::FaultRaised(WorldFault::RigidOverflow);
        assert_eq!(film_refusal(&w, &other), None);
        let past = StepError::FaultRaised(WorldFault::Participant {
            index: 7,
            kind: WATER_FILM_PARTICIPANT_KIND,
            fault: crate::world_participant::ParticipantFault::OutOfRange,
        });
        assert_eq!(film_refusal(&w, &past), None);
    }

    /// The report of a refusal belongs to the last advance and to nothing else: it is not in the
    /// film's state, an advance that is accepted clears it, and so does a restored state. Two
    /// cells of 1 cm hold 20 mm and 20.9 mm (too far apart for one pool). With `h³` of 20.9 mm
    /// the critical flux needs `8 √(g h³) Δt / (l E)` local substeps: 18 at `Δt` = 1/480 s, over
    /// the ceiling of 8 set here, and 2 at a sixteenth of it. In stages the first eighth needs
    /// the least odd `s` with `s (s + 1) ≥ 1.5 g Δt h³ / (3 ν l²)` = 932, so 31, and the other
    /// seven at least 3 each: 52 passes.
    #[test]
    fn a_films_refusal_is_forgotten_by_the_next_step() {
        let bed = FilmBed::from_heights(
            2,
            1,
            Fix128::from_ratio(1, 100),
            (Fix128::ZERO, Fix128::ZERO),
            &[Fix128::ZERO; 2],
            1,
        )
        .expect("bed");
        let config = FilmConfig {
            max_local_substeps: 8,
            ..FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed)
        };
        let mut f = WaterFilm::new(config, bed).expect("film");
        assert!(f.set_initial_depth(0, 0, metres_to_quanta(Fix128::from_ratio(20, 1000))));
        assert!(f.set_initial_depth(1, 0, metres_to_quanta(Fix128::from_ratio(209, 10_000))));
        let state = |f: &WaterFilm| {
            let mut out = Vec::new();
            f.write_state(&mut out);
            out
        };
        let h = Fix128::from_ratio(1, 480);
        let before = state(&f);
        let refused = |f: &mut WaterFilm| {
            assert!(f.advance(h).is_err());
            let why = f.last_refusal().expect("a report");
            assert_eq!(why.cause, FilmRefusalCause::Passes(52), "{why}");
        };
        assert_eq!(f.last_refusal(), None);
        refused(&mut f);
        assert_eq!(state(&f), before);

        assert_eq!(f.check_state(&before), Ok(()));
        f.read_state(&before);
        assert_eq!(f.last_refusal(), None, "after a restored state");

        refused(&mut f);
        assert_eq!(f.advance(h.div_int(16)), Ok(1));
        assert_eq!(f.last_refusal(), None, "after an accepted step");
        assert_ne!(state(&f), before, "the step moved water");
    }

    /// A step a film refuses leaves every byte of the world, bodies and other films included, and
    /// no fault: with a smaller step after it the world goes on as one that never tried. The same
    /// world without the way back is written (the step of [`PhysicsWorld::step`]), and a step
    /// refused in a world without a film is reported as written. Pour: 20 mm on
    /// 20 x 20 cells of a dry floor.
    #[test]
    fn a_step_a_film_refuses_is_taken_back() {
        let dt = Fix128::from_ratio(1, 60);
        let build = || {
            let mut w = film_world(9.80665, 8);
            w.add_body(RigidBody::new_dynamic(
                Vec3Fix::from_int(0, 50, 0),
                Fix128::ONE,
            ));
            let zeros = vec![0.0; 40 * 40];
            let args = WaterFilmArgs {
                nx: 40,
                nz: 40,
                cell: 0.01,
                heights: &zeros,
                rain_mm_per_hour: 100.0,
                ..film_args(&[])
            };
            let other = add_water_film(&mut w, &args).expect("a film");
            let film = add_water_film(&mut w, &args).expect("a second film");
            assert!(step_world(&mut w, dt).is_ok());
            for c in 0..400 {
                let at = |o: f64, i: usize| o + (10.5 + i as f64) * 0.01;
                let (x, z) = (at(args.origin_x, c % 20), at(args.origin_z, c / 20));
                pour_water(&mut w, film, x, z, 0.02 * 1e-4).expect("poured");
            }
            (w, other, film)
        };
        let (mut w, other, film) = build();
        let before = w.snapshot_world();
        let e = step_world(&mut w, dt).expect_err("too much work");
        assert!(e.unchanged && e.error.wrote_world());
        let cause = e.film.expect("the film says why").cause;
        let FilmRefusalCause::Work(reached) = cause else {
            panic!("{cause:?}");
        };
        assert_eq!(w.snapshot_world(), before);
        assert_eq!(w.fault(), None);
        assert_eq!(
            water_film_work(&w, film),
            Some([reached, FILM_MAX_DEEP_WORK])
        );
        assert!(water_film_work(&w, other).is_some_and(|[n, most]| n <= most));
        let (mut plain, _, _) = build();
        assert!(plain.step(dt).is_err());
        assert_ne!(
            plain.snapshot_world(),
            before,
            "written without the way back"
        );
        // a short step fits, and is the one of a world that never tried the long one
        let (mut twin, _, _) = build();
        let short = Fix128::from_ratio(1, 60_000);
        assert!(step_world(&mut w, short).is_ok() && step_world(&mut twin, short).is_ok());
        assert_eq!(w.snapshot_world(), twin.snapshot_world());
        assert_ne!(w.snapshot_world(), before);
    }

    /// The ceiling of the local substeps, to the last quantum of depth. A trough of 24 cells of
    /// 1 cm, poured to the depth `d` in one go and open to a drop at its end, carries a flow, so
    /// its faces step on their own; one cell stands `2⁻¹⁸` m higher, a gradient under the critical
    /// flux, and its face needs `8 h³ / D` local substeps with `D = 3 ν l² / (g Δt)` and
    /// `h = d + 2⁻¹⁸`. The deepest `h` that steps takes exactly the ceiling, 256, and sits on
    /// `(32 D)^(1/3)` = 7.774 mm; with one quantum more the substep is taken in stages. The flux is cut to whole
    /// quanta over the `2¹⁴` of the gradient, which can only let `h` a little past: `8 / 2¹⁴`
    /// of 256 in the count, a third of that in the depth, 6.4e-7 of it
    #[test]
    fn a_films_ceiling_selects_the_stages() {
        const Q: f64 = 1.0 / 4_294_967_296.0;
        let (n, bump) = (24_usize, 16_384_i64);
        let mut heights = vec![0.0; n + 1];
        heights[n] = -0.05;
        let local = |d: i64| {
            let mut w = film_world(9.80665, 1);
            let args = WaterFilmArgs {
                nx: n + 1,
                nz: 1,
                cell: 0.01,
                heights: &heights,
                ..film_args(&[])
            };
            let film = add_water_film(&mut w, &args).expect("film");
            w.with_participant_mut::<WaterFilm, _>(film, |f| {
                let ((cell, x, z), _) = f.grid();
                let half = cell.div_int(2);
                for i in 0..n {
                    let quanta = d + if i == n / 2 { bump } else { 0 };
                    // half a quantum over, so that the division by the area lands on `quanta`
                    let depth = Fix128::from_ratio(2 * quanta + 1, 1 << 33);
                    let at = x + cell * Fix128::from_int(i as i64) + half;
                    assert_eq!(f.deposit(at, z + half, depth * cell * cell), quanta);
                }
            })
            .expect("the film");
            w.step(Fix128::from_ratio(1, 480))
                .expect("either way it steps");
            let (count, deep) = w
                .with_participant_mut::<WaterFilm, _>(film, |f| {
                    (f.last_local_substeps(), f.last_deep_work())
                })
                .expect("the film");
            assert_eq!(deep.local + deep.staged, 1);
            (deep.staged == 0).then_some(count)
        };
        let metres = |h: f64| (h / Q) as i64;
        let (mut steps, mut stops) = (metres(0.006), metres(0.009));
        assert!(local(steps).is_some_and(|c| c > 100) && local(stops).is_none());
        while stops - steps > 1 {
            let mid = steps + (stops - steps) / 2;
            if local(mid).is_some() {
                steps = mid;
            } else {
                stops = mid;
            }
        }
        assert_eq!(local(steps), Some(256));
        let h = (steps + bump) as f64 * Q;
        let d = 3.0 * 1e-6 * 1e-4 * 480.0 / 9.80665;
        // relative to the closed form: the cube is compared, no root is taken
        let over = h * h * h / (32.0 * d) - 1.0;
        let quantum = 3.0 * Q / h;
        assert!(
            over >= -2.0 * quantum && over <= 8.0 / 16_384.0 / 256.0 + 2.0 * quantum,
            "{h} m, {over:e} over in the cube"
        );
    }

    /// The 256 passes from both sides: the trough of `a_films_ceiling_selects_the_stages`, 120
    /// cells long, needs as many stages in each of the eight parts of a substep, so at most 31 of them
    /// (the odd number under 256 / 8), and `s (s + 1) ≥ 1.5 h³ / D_l` with
    /// `D_l = 3 ν l² / (g Δt)` lets the water flow up to `(992 D_l / 1.5)^(1/3)` = 21.3 mm deep.
    /// The water falls as it runs out, by far less than 3 % in a substep: 3 % deeper than that
    /// every part asks for 33, the eighth would make 264, and the world stops there. The report
    /// names the passes, stays while the world is stopped, and the film keeps its water.
    ///
    /// The trough has to be long. A pool is levelled, and has no deep faces, while the slope its
    /// throughflow `Q` needs over it, `3 ν Q L² / (g h³ A)`, is within 1 % of its depth. The
    /// water leaves over the drop at the critical flux `√(g h³)`, so with `L = n l`, `A = n l²`
    /// that is `n ≤ 0.01 h √(g h³) / (3 ν l)`, 75 cells here; the test asserts that 120 are more.
    #[test]
    fn a_film_deeper_than_its_passes_stops_and_says_so() {
        let d = 3.0 * 1e-6 * 1e-4 * 480.0 / 9.80665;
        let deepest: f64 = 0.021_334_8;
        let cube = 992.0 * d / 1.5;
        assert!((deepest * deepest * deepest / cube - 1.0).abs() < 1e-4);
        const N: usize = 120;
        let most = 1.03 * deepest;
        let level = 0.01 * most * most * most.sqrt() * 9.80665_f64.sqrt() / (3e-6 * 0.01);
        assert!(1.25 * level < N as f64, "a pool of up to {level} cells");
        let mut heights = [0.0; N + 1];
        heights[N] = -0.1;
        let step = |deep: f64| {
            let mut w = film_world(9.80665, 1);
            let args = WaterFilmArgs {
                nx: N + 1,
                nz: 1,
                cell: 0.01,
                heights: &heights,
                ..film_args(&[])
            };
            let film = add_water_film(&mut w, &args).expect("film");
            for i in 0..N {
                let to = deep - if i == N / 2 { 0.0 } else { 4e-6 };
                let x = args.origin_x + (i as f64 + 0.5) * 0.01;
                pour_water(&mut w, film, x, args.origin_z + 0.005, to * 1e-4).expect("poured");
            }
            let before = water_film_depths(&w, film);
            let ran = w.step(Fix128::from_ratio(1, 480));
            (w, film, before, ran)
        };
        let (w, _, _, ran) = step(deepest * 0.998);
        assert_eq!(ran, Ok(()));
        assert_eq!(w.fault(), None);
        let (mut w, film, before, ran) = step(deepest * 1.03);
        let e = ran.expect_err("too deep");
        let why = film_refusal(&w, &e).expect("the film says why");
        assert_eq!(why.cause, FilmRefusalCause::Passes(264), "{why}");
        assert!(why.to_string().contains("passes in a substep"), "{why}");
        assert_eq!(water_film_depths(&w, film), before);
        let again = w.step(Fix128::from_ratio(1, 480)).expect_err("stopped");
        assert_eq!(film_refusal(&w, &again), Some(why));
    }

    /// The limit on the work on deep water, from both sides: a film of the bindings steps
    /// where the same film without a limit counts at most [`FILM_MAX_DEEP_WORK`] in the step,
    /// and stops, named, where it counts more. Rain of 36 m/h on a trough `cells` long, 7 mm
    /// deep, that spills over a drop at its end: the throughflow is the rain on the trough, so it
    /// slopes too much to be levelled (`3 ν r n² l² / (g h³)` is over 1 % of its depth from 9
    /// cells on), and each substep takes about `8 h³ / D_l` = 187 passes over every face.
    #[test]
    fn a_films_work_on_deep_water_has_a_limit() {
        let step = Fix128::from_ratio(1, 60);
        let run = |cells: usize, limited: bool| {
            let mut w = film_world(9.80665, 8);
            let mut heights = vec![0.0; cells + 1];
            heights[cells] = -0.1;
            let args = WaterFilmArgs {
                nx: cells + 1,
                nz: 1,
                cell: 0.01,
                heights: &heights,
                rain_mm_per_hour: 36_000.0,
                ..film_args(&[])
            };
            let film = add_water_film(&mut w, &args).expect("film");
            for i in 0..cells {
                let x = args.origin_x + (i as f64 + 0.5) * 0.01;
                let deep = 0.007 + 4e-6 * (i % 2) as f64;
                pour_water(&mut w, film, x, args.origin_z + 0.005, deep * 1e-4).expect("poured");
            }
            if limited {
                return w.step(step).map(|()| 0).map_err(|e| {
                    let why = film_refusal(&w, &e).expect("the film says why");
                    assert!(why.to_string().contains("units of work"), "{why}");
                    why.cause
                });
            }
            // the limit the film was given, to the unit (the scenes meet it only to a cell's work)
            let has = w
                .with_participant_mut::<WaterFilm, _>(film, |f| format!("{f:?}"))
                .expect("film");
            assert!(has.contains("work_limit: 2157311,"), "another limit");
            // the same film as eight steps of an eighth, each counted, without a limit
            let mut free = film_world(9.80665, 1);
            let of = |f: &mut WaterFilm| f.clone().with_work_limit(u64::MAX);
            let f = w
                .with_participant_mut::<WaterFilm, _>(film, of)
                .expect("film");
            let at = free.add_participant_typed(f).expect("registered");
            let mut work = 0;
            for _ in 0..8 {
                free.step(step.div_int(8)).expect("no limit");
                work += free
                    .with_participant_mut::<WaterFilm, _>(at, |f| f.last_deep_work().work)
                    .expect("film");
            }
            Ok(work)
        };
        let count = |cells: usize| run(cells, false).expect("a count");
        let (mut under, mut over) = (12, 200);
        let ends = (count(under), count(over));
        println!("work of 12 cells {}, of 200 cells {}", ends.0, ends.1);
        assert!(
            ends.0 <= FILM_MAX_DEEP_WORK && ends.1 > FILM_MAX_DEEP_WORK,
            "{ends:?}"
        );
        while over - under > 1 {
            let mid = under + (over - under) / 2;
            if count(mid) <= FILM_MAX_DEEP_WORK {
                under = mid;
            } else {
                over = mid;
            }
        }
        println!("{under} cells step, {over} do not");
        assert_eq!(run(under, true), Ok(0), "{under} cells");
        let refused = run(over, true);
        assert!(
            matches!(refused, Err(FilmRefusalCause::Work(n)) if n > FILM_MAX_DEEP_WORK),
            "{over} cells: {refused:?}"
        );
    }

    /// The gravities at both ends, to the last bit of the fixed point: the last one that is
    /// taken steps the deepest water a pour can stand (4 m), the next is refused. Both ends sit
    /// on their closed forms, `65536 · 60 · 375 l²` and `65536 · 3 ν l² / 4`, the upper one
    /// shared by the cells of the grid ([`RESIDENT_MAX_WORK`]: half of it for two cells), or
    /// under them by what the fixed point cuts off: at most one quantum 2⁻⁶⁴ of `3 ν l²`, the
    /// smallest number on the way (3e-12 at 1 mm: 1.81e-8 of it), and far smaller cuts
    #[test]
    fn a_water_films_gravity_has_two_ends() {
        let with = |g: Fix128, cell: f64, nx: usize| {
            let mut w = film_world(1.0, 1);
            w.config.gravity.y = -g;
            let args = WaterFilmArgs {
                nx,
                nz: 1,
                cell,
                ..film_args(&[0.0, 0.0][..nx])
            };
            add_water_film(&mut w, &args).map(|film| (w, film))
        };
        let raw = |g: Fix128| (i128::from(g.hi) << 64) | i128::from(g.lo);
        let fix = |r: i128| Fix128::from_raw((r >> 64) as i64, r as u64);
        for (nx, cell, inside, outside, closed) in [
            (1, 0.001, 1474.0, 1475.0, 65_536.0 * 60.0 * 375e-6),
            (2, 0.001, 737.0, 738.0, 32_768.0 * 60.0 * 375e-6),
            (2, 1.0, 0.0493, 0.0491, 65_536.0 * 3e-6 / 4.0),
        ] {
            let mut yes = raw(Fix128::from_f64(inside));
            let mut no = raw(Fix128::from_f64(outside));
            assert!(with(fix(yes), cell, nx).is_some() && with(fix(no), cell, nx).is_none());
            while (yes - no).abs() > 1 {
                let mid = yes + (no - yes) / 2;
                if with(fix(mid), cell, nx).is_some() {
                    yes = mid;
                } else {
                    no = mid;
                }
            }
            let end = fix(yes).to_f64();
            assert!(
                end <= closed && end >= closed * (1.0 - 1.9e-8),
                "{end} against {closed}"
            );
            let (mut w, film) = with(fix(yes), cell, nx).expect("the last gravity taken");
            // the shortest step the lower end is checked for, the longest for the upper
            let dt = if outside > inside {
                Fix128::from_ratio(1, 60)
            } else {
                Fix128::from_ratio(1, 65_536)
            };
            for i in 0..nx {
                let x = 1.5 + (i as f64 + 0.5) * cell;
                pour_water(&mut w, film, x, -0.25 + 0.5 * cell, 3.999_999 * cell * cell)
                    .expect("4 m of water");
            }
            w.step(dt).expect("the deepest water steps");
        }
        for (x, y, z) in [(0, 0, 0), (0, 10, 0), (1, -10, 0), (0, -10, 1)] {
            let mut w = film_world(1.0, 8);
            let f = Fix128::from_int;
            w.config.gravity = Vec3Fix::new(f(x), f(y), f(z));
            assert_eq!(add_water_film(&mut w, &film_args(&[0.0; 18])), None);
        }
    }

    /// Golden, changed on purpose only, together with its twin in `tests/js/bindings.test.mjs`
    /// (the mixed film's digest): rain, evaporation, an open edge, a pool and pours for 60 steps
    /// end on these bytes on every platform, through the calls the page makes
    #[test]
    fn a_mixed_water_film_ends_on_the_pinned_digest() {
        let mut w = film_world(9.80665, 8);
        w.config.iterations = 4;
        w.config.damping_rate = -Fix128::from_ratio(99, 100).ln() * Fix128::from_int(60);
        let (nx, nz, cell, ox, oz) = (8, 5, 0.01, -0.04, 0.02);
        let mut heights = Vec::new();
        for k in 0..nz {
            for i in 0..nx {
                let pool = (4..6).contains(&i) && (1..4).contains(&k);
                heights.push(if pool { -0.004 } else { 0.0005 * i as f64 });
            }
        }
        let args = WaterFilmArgs {
            nx,
            nz,
            cell,
            origin_x: ox,
            origin_z: oz,
            heights: &heights,
            rain_mm_per_hour: 11.0,
            evaporation_mm_per_hour: 37.0,
            open_edge: true,
            spray: false,
        };
        let film = add_water_film(&mut w, &args).expect("film");
        for step in 0..60 {
            for (last, i, k, volume) in [(10, 4.5, 2.5, 2e-8), (3, 0.5, 1.5, 4e-8)] {
                if step < last {
                    let poured = pour_water(&mut w, film, ox + i * cell, oz + k * cell, volume);
                    assert!(poured.is_some_and(|v| v > 0.0));
                }
            }
            w.step(Fix128::from_f64(1.0 / 60.0)).expect("a step");
        }
        let hex: String = w
            .state_digest()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            hex,
            "05f15054edcd063950f19a80daa799f9030b25c8c717031bd9c2eb52978becb7"
        );
    }

    // ---- water spray (add_water_spray)

    /// A box 1 m high over the origin, no two values alike
    const SPRAY: WaterSprayArgs<'static> = WaterSprayArgs {
        sources: &[0],
        targets: &[1],
        droplet_diameter: 0.002,
        floor_y: -0.4,
        min: [-0.5, -0.45, -0.6],
        max: [0.7, 0.55, 0.8],
    };

    /// One cell of 1 cm with four open sides, 0.5 m up
    fn tap_args(rain: f64) -> WaterFilmArgs<'static> {
        WaterFilmArgs {
            nx: 1,
            nz: 1,
            cell: 0.01,
            origin_x: 0.02,
            origin_z: 0.03,
            rain_mm_per_hour: rain,
            open_edge: true,
            spray: true,
            ..film_args(&[0.5])
        }
    }

    /// A tap over a closed film of 9 x 9 cells whose middle is under it
    fn tap_over_a_film() -> PhysicsWorld {
        let mut w = film_world(9.80665, 1);
        let catch = WaterFilmArgs {
            nx: 9,
            nz: 9,
            origin_x: -0.02,
            origin_z: -0.01,
            rain_mm_per_hour: 0.0,
            open_edge: false,
            ..tap_args(0.0)
        };
        assert_eq!(add_water_film(&mut w, &tap_args(36_000.0)), Some(0));
        let args = WaterFilmArgs {
            heights: &[0.0; 81],
            ..catch
        };
        assert_eq!(add_water_film(&mut w, &args), Some(1));
        w
    }

    /// The water through the entrance, to the quantum at every step: with one substep a step the
    /// spray has what the source gave off until the step before, and the target what had landed
    /// until the step before. In steps of 1/120 s a side starts a parcel in every other one and
    /// holds its water in between; a parcel that has fallen for `t` is `u t` from its side, with `u`
    /// of a free overfall worked out here from the rain
    #[test]
    fn a_spray_carries_the_water_from_film_to_film() {
        let at_60 = water_from_film_to_film(60);
        assert_eq!(at_60, 0);
        let at_120 = water_from_film_to_film(120);
        assert!(at_120 > 240, "{at_120}");
    }

    /// 4 s in steps of `1 / hz` s; the number of steps after which water waited for its parcels
    fn water_from_film_to_film(hz: i64) -> usize {
        let mut held = 0;
        let mut w = tap_over_a_film();
        let args = WaterSprayArgs {
            droplet_diameter: 0.0,
            ..SPRAY
        };
        let spray = add_water_spray(&mut w, &args).expect("spray");
        assert_eq!(spray, 2);
        let (mut left, mut landed) = (0.0, 0.0);
        for step in 0..4 * hz {
            w.step(Fix128::from_ratio(1, hz)).expect("a step");
            let [started, down, floor, escaped, airborne, waiting] =
                water_spray_ledger(&w, spray).expect("ledger");
            held += usize::from(waiting > 0.0);
            assert_eq!(started + waiting, left, "step {step}");
            assert_eq!(started, down + floor + escaped + airborne, "step {step}");
            let parcels = water_spray_parcels(&w, spray).expect("parcels");
            assert_eq!(parcels.len() % 7, 0);
            let carried: f64 = parcels.chunks(7).map(|p| p[6]).sum();
            assert_eq!(carried, airborne, "step {step}");
            let [_, poured, _, _] = water_film_ledger(&w, 1).expect("ledger");
            assert_eq!(poured, landed, "step {step}");
            assert_eq!((floor, escaped), (0.0, 0.0));
            left = water_film_ledger(&w, 0).expect("ledger")[3];
            landed = down;
        }
        assert!(landed > 0.0);
        let q = 36_000.0 * FILM_MMH * 0.01 / 4.0;
        // u = q / (0.715 h_c) and h_c^3 = q^2 / g, so u^3 = q g / 0.715^3: compared as cubes
        let u3 = q * 9.80665 / (0.715 * 0.715 * 0.715);
        let parcels = water_spray_parcels(&w, spray).expect("parcels");
        let mut compared = 0;
        for p in parcels.chunks(7).filter(|p| p[3] > 0.0) {
            let t = -p[4] / 9.80665;
            let (x, reach) = (p[0] - 0.03, u3 * t * t * t);
            assert!((x * x * x - reach).abs() < 0.03 * reach + 1e-15, "{p:?}");
            compared += 1;
        }
        assert!(compared >= 10, "{compared}");
        assert_eq!(water_spray_ledger(&w, 0), None);
        assert_eq!(water_spray_parcels(&w, 99), None);
        assert_eq!(water_film_depths(&w, spray), None);
        held
    }

    /// Each refusal of a spray leaves the world as it was: what the lists name, gravity, a
    /// source already taken, a recorded fault, and the numbers
    #[test]
    fn a_sprays_arguments_are_checked() {
        let mut w = tap_over_a_film();
        let plain = WaterFilmArgs {
            spray: false,
            ..tap_args(1.0)
        };
        assert_eq!(add_water_film(&mut w, &plain), Some(2));
        let wide = WaterFilmArgs {
            cell: 0.02,
            ..tap_args(1.0)
        };
        assert_eq!(add_water_film(&mut w, &wide), Some(3));
        let before = w.state_digest();
        let mut bad: Vec<(&str, WaterSprayArgs<'_>)> = Vec::new();
        for (why, sources, targets) in [
            ("no source", &[][..], &[1][..]),
            ("no open edge", &[1], &[1]),
            ("a source twice", &[0, 0], &[1]),
            ("a target twice", &[0], &[1, 1]),
            ("a source without fields", &[2], &[1]),
            ("a target without fields", &[0], &[2]),
            ("another cell", &[0], &[3]),
            ("not there", &[0], &[4]),
            ("longer than the world's list", &[0], &[0, 1, 3, 2, 1]),
        ] {
            let args = WaterSprayArgs {
                sources,
                targets,
                ..SPRAY
            };
            bad.push((why, args));
        }
        for droplet_diameter in [f64::NAN, f64::INFINITY, -0.002, 0.000_99, 0.005_01] {
            let args = WaterSprayArgs {
                droplet_diameter,
                ..SPRAY
            };
            bad.push(("diameter", args));
        }
        for floor_y in [f64::NAN, 1_048_577.0, 0.551, -1.451] {
            bad.push(("floor", WaterSprayArgs { floor_y, ..SPRAY }));
        }
        for axis in 0..3 {
            for value in [f64::NAN, 1_048_577.0, -1_048_577.0, SPRAY.max[axis]] {
                let mut min = SPRAY.min;
                min[axis] = value;
                bad.push(("lower corner", WaterSprayArgs { min, ..SPRAY }));
            }
            for value in [f64::NAN, 1_048_577.0, -1_048_577.0, SPRAY.min[axis]] {
                let mut max = SPRAY.max;
                max[axis] = value;
                bad.push(("upper corner", WaterSprayArgs { max, ..SPRAY }));
            }
        }
        let max = [0.7, 31.0, 0.8];
        bad.push(("too tall", WaterSprayArgs { max, ..SPRAY }));
        for (why, args) in &bad {
            assert_eq!(add_water_spray(&mut w, args), None, "{why}: {args:?}");
        }
        assert_eq!(bad.len(), 9 + 5 + 4 + 24 + 1);
        let down = w.config.gravity;
        for (x, y, z) in [(0.0, -9.8, 0.0), (0.0, 9.80665, 0.0), (0.1, -9.80665, 0.0)] {
            let of = Fix128::from_f64;
            w.config.gravity = Vec3Fix::new(of(x), of(y), of(z));
            assert_eq!(add_water_spray(&mut w, &SPRAY), None, "gravity {x} {y} {z}");
        }
        w.config.gravity = down;
        assert_eq!(w.state_digest(), before);
        assert_eq!(add_water_spray(&mut w, &SPRAY), Some(4));
        let after = w.state_digest();
        assert_eq!(add_water_spray(&mut w, &SPRAY), None, "a source taken");
        assert_eq!(w.state_digest(), after);
        let mut stopped = tap_over_a_film();
        stopped.record_panic();
        assert_eq!(add_water_spray(&mut stopped, &SPRAY), None, "a fault");
    }

    /// A film whose fields cannot all be declared declares none, and the residents already
    /// there step on: another field holds the last of its three ids
    #[test]
    fn a_film_refused_after_its_fields_were_chosen_leaves_none_behind() {
        let ports = film_spray_ports(1).expect("ids");
        let one = FieldLayout::Channels { count: 1 };
        let world = || {
            let mut w = film_world(9.80665, 1);
            assert_eq!(add_water_film(&mut w, &tap_args(100.0)), Some(0));
            w.declare_field(ports.land, one, FieldMode::Sum)
                .expect("free");
            w
        };
        let (mut w, mut never_asked) = (world(), world());
        let before = w.state_digest();
        assert_eq!(add_water_film(&mut w, &tap_args(100.0)), None);
        assert_eq!(w.state_digest(), before);
        // the film that is there goes on raining
        for w in [&mut w, &mut never_asked] {
            w.step(Fix128::from_ratio(1, 60)).expect("a step");
        }
        assert_ne!(w.state_digest(), before);
        assert_eq!(w.state_digest(), never_asked.state_digest());
        for id in [ports.emit, ports.surface] {
            assert_eq!(w.declare_field(id, one, FieldMode::Replace), Ok(()));
        }
    }

    /// Every film has three fields of its own, those with open edges next to each other too
    #[test]
    fn films_that_spill_side_by_side_share_no_field() {
        let mut w = film_world(9.80665, 1);
        for index in 0..4 {
            assert_eq!(add_water_film(&mut w, &tap_args(1.0)), Some(index));
        }
    }

    /// 2 mm over a fall of 1 m: 34 parcels a side (counted apart from the code), so a row of `n`
    /// open cells, `2 n + 2` sides, takes `(2 n + 2) 34 5 8` units in 8 substeps. 23 cells fit
    /// with 72 units to spare, which another film can use up to
    #[test]
    fn a_sprays_work_is_in_the_worlds_budget() {
        let args = WaterSprayArgs {
            targets: &[],
            floor_y: 0.0,
            min: [-1.0, 0.0, -1.0],
            max: [1.0, 1.0, 1.0],
            ..SPRAY
        };
        let heights = [0.0; 24];
        let film = |n: usize| WaterFilmArgs {
            nx: n,
            heights: &heights[..n],
            ..tap_args(0.0)
        };
        for (cells, others, taken) in [
            (23, 0, true),
            (23, 9, true),
            (23, 10, false),
            (24, 0, false),
        ] {
            let mut w = film_world(9.80665, 8);
            assert_eq!(add_water_film(&mut w, &film(cells)), Some(0));
            if others > 0 {
                assert_eq!(add_water_film(&mut w, &film(others)), Some(1));
            }
            let work = 8 * (cells + others) + (2 * cells + 2) * 34 * 5 * 8;
            assert_eq!(work <= 65_536, taken);
            let spray = add_water_spray(&mut w, &args);
            assert_eq!(spray.is_some(), taken, "{cells} and {others} cells");
            if taken {
                assert_eq!(residents_work(&mut w, 8), Some(work));
                assert!(!set_substeps(&mut w, 9), "{cells} and {others} cells");
            }
        }
    }

    /// The wheels of the common car: axles `a` before and `b` behind the centre of mass, 0.8 m
    /// to each side, the front ones steered, the rear ones driven
    fn car_wheels(a: f64, b: f64) -> Vec<f64> {
        [(-0.8, a), (0.8, a), (-0.8, -b), (0.8, -b)]
            .iter()
            .flat_map(|&(x, z)| {
                let (steer, driven) = if z > 0.0 { (0.5, 0.0) } else { (0.0, 1.0) };
                [x, -0.2, z, 0.3, 0.3, 50_000.0, 4500.0, steer, driven]
            })
            .collect()
    }

    fn car_args(wheels: &[f64]) -> VehicleArgs<'_> {
        VehicleArgs {
            body: 0,
            ground: 0,
            wheels,
            gears: &[12.0, 7.0, -10.0],
            engine_torque: 100.0,
            engine_rpm: 7000.0,
            brakes: [1e5; 3],
            anti_roll: 0.0,
            tyre: [80_000.0, 60_000.0],
            drag_area: 0.0,
            weather: 0,
        }
    }

    /// The height at which the common car stands under 9.81 m/s²
    fn car_height() -> f64 {
        0.2 + 0.3 + 0.3 * (1.0 - 1000.0 * 9.81 / (4.0 * 50_000.0))
    }

    /// A world with 9.81 m/s² and the plane `y = 0`
    fn car_world(substeps: usize) -> PhysicsWorld {
        let mut w = film_world(9.81, substeps);
        assert_eq!(add_static_plane(&mut w, Vec3Fix::UNIT_Y, 0.0), Some(0));
        w
    }

    fn car_body(w: &mut PhysicsWorld, at: [f64; 3], speed: f64) -> usize {
        let place = vec3(at[0], at[1], at[2]).expect("finite");
        let mut body = crate::solver::RigidBody::new_dynamic(place, Fix128::from_int(1000));
        body.velocity = vec3(0.0, 0.0, speed).expect("finite");
        let body = w.add_body(body);
        assert!(set_body_inertia(w, body, [1500.0, 1800.0, 500.0]));
        body
    }

    /// Oracle: each spring carries a quarter of the weight, `k c = M g / 4`
    #[test]
    fn a_car_stands_on_its_springs() {
        let mut w = car_world(8);
        let body = car_body(&mut w, [0.0, car_height() + 0.05, 0.0], 0.0);
        let wheels = car_wheels(1.2, 1.2);
        assert_eq!(add_vehicle(&mut w, &car_args(&wheels)), Some(0));
        for _ in 0..300 {
            assert!(step_world(&mut w, Fix128::from_ratio(1, 60)).is_ok());
        }
        assert!((w.bodies[body].position.y.to_f64() - car_height()).abs() < 1e-6);
        let state = vehicle_state(&w, 0).expect("a car");
        assert_eq!(state.len(), 2 + 4 * 8);
        for wheel in state[2..].chunks_exact(8) {
            assert!((wheel[2] - 1000.0 * 9.81 / 4.0).abs() < 0.01, "{wheel:?}");
        }
        assert_eq!(vehicle_state(&w, 1), None);
    }

    /// A refusal at every stage, the last ones after the car was built: the world and its
    /// fields stay as they were
    #[test]
    fn a_refused_car_leaves_the_world_as_it_was() {
        let mut w = car_world(8);
        let body = car_body(&mut w, [0.0, car_height(), 0.0], 0.0);
        let fixed = w.add_body(crate::solver::RigidBody::new_static(Vec3Fix::ZERO));
        let wheels = car_wheels(1.2, 1.2);
        let many = wheels[..9].repeat(DYNAMIC_VEHICLE_MAX_WHEELS);
        let good = car_args(&wheels);
        let before = w.snapshot_world();
        let bad = [
            VehicleArgs { body: 2, ..good },
            VehicleArgs {
                body: fixed,
                ..good
            },
            VehicleArgs { ground: 1, ..good },
            VehicleArgs { weather: 4, ..good },
            VehicleArgs {
                wheels: &wheels[1..],
                ..good
            },
            VehicleArgs { gears: &[], ..good },
            VehicleArgs {
                gears: &[1.0; VEHICLE_MAX_GEARS + 1],
                ..good
            },
            VehicleArgs {
                engine_torque: -1.0,
                ..good
            },
            VehicleArgs {
                engine_rpm: 799.0,
                ..good
            },
            VehicleArgs {
                tyre: [f64::NAN, 1.0],
                ..good
            },
            VehicleArgs {
                wheels: &many,
                ..good
            },
        ];
        for args in &bad {
            assert_eq!(add_vehicle(&mut w, args), None, "{args:?}");
            assert_eq!(w.snapshot_world(), before);
        }
        assert_eq!(add_vehicle(&mut w, &good), Some(0));
        assert_eq!(
            add_vehicle(&mut w, &good),
            None,
            "body {body} drives already"
        );
        // the driver of a car, and of nothing else
        assert!(drive_vehicle(&mut w, 0, [1.0, 0.0, 0.0], -1.0, 2));
        for (pedals, steering, gear) in [
            ([1.1, 0.0, 0.0], 0.0, 0),
            ([0.0, -0.1, 0.0], 0.0, 0),
            ([0.0, 0.0, f64::NAN], 0.0, 0),
            ([0.0; 3], 1.1, 0),
            ([0.0; 3], 0.0, 3),
        ] {
            assert!(!drive_vehicle(&mut w, 0, pedals, steering, gear));
        }
        assert!(!drive_vehicle(&mut w, 1, [0.0; 3], 0.0, 0));
    }

    /// Oracle: the closed count of wheels and ray steps
    #[test]
    fn a_cars_work_is_in_the_worlds_budget() {
        let mut w = car_world(1);
        car_body(&mut w, [0.0, car_height(), 0.0], 0.0);
        car_body(&mut w, [9.0, car_height(), 0.0], 0.0);
        assert_eq!(
            add_static_heightfield(&mut w, &[0.0; 100], 50, 2, 0.01, Vec3Fix::ZERO),
            Some(1)
        );
        let wheels = car_wheels(1.2, 1.2);
        assert_eq!(add_vehicle(&mut w, &car_args(&wheels)), Some(0));
        let plane = 4 * VEHICLE_WHEEL_WORK;
        assert_eq!(residents_work(&mut w, 3), Some(3 * plane));
        // 0.6 m in quarters of 1 cm are 240 steps and one more; the field ends it at 4 (50 + 2)
        let args = VehicleArgs {
            body: 1,
            ground: 1,
            ..car_args(&wheels)
        };
        assert_eq!(add_vehicle(&mut w, &args), Some(1));
        let field = plane + 4 * (VEHICLE_FIELD_WORK + 208 * VEHICLE_PROBE_WORK);
        assert_eq!(residents_work(&mut w, 3), Some(3 * (plane + field)));
        let most = RESIDENT_MAX_WORK / (plane + field);
        assert!(set_substeps(&mut w, most));
        assert!(!set_substeps(&mut w, most + 1));
    }

    /// The block of the default page: 10 cm of foam rubber in cubes of 5 cm.
    fn cushion(cubes: [usize; 3]) -> SoftBlockArgs {
        SoftBlockArgs {
            cubes,
            cell: 0.05,
            corner: [0.0; 3],
            young: 1e5,
            poisson: 0.3,
            density: 1000.0,
            damping: 0.005,
            friction: 0.5,
        }
    }

    /// Golden, changed on purpose only, together with its twin in `tests/js/bindings.test.mjs`
    /// (the cushions' digest): two soft blocks thrown at the ground and poked on the way, 90
    /// steps.
    #[test]
    fn the_cushions_end_on_the_pinned_digest() {
        // as `new WasmPhysicsWorld()` makes it
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        let first = SoftBlockArgs {
            corner: [0.0, 0.3, 0.0],
            young: 2e4,
            density: 300.0,
            ..cushion([2, 2, 1])
        };
        let second = SoftBlockArgs {
            corner: [1.0, 0.1, 0.0],
            cell: 0.04,
            poisson: 0.45,
            damping: 0.02,
            friction: 0.8,
            ..cushion([3, 1, 1])
        };
        assert_eq!(add_soft_block(&mut w, &first), Some(0));
        assert_eq!(add_soft_block(&mut w, &second), Some(1));
        for step in 0..90_usize {
            if step % 25 == 5 {
                let index = (step - 5) / 25 % 2;
                let places = soft_block_positions(&w, index).expect("a soft block");
                let at = 3 * (step % 8);
                let centre = [places[at], places[at + 1], places[at + 2]];
                let velocity = [1.5, 2.0 * index as f64 - 2.0, 0.75];
                let poked = poke_soft_block(&mut w, index, centre, 0.045, velocity);
                assert!(poked.is_some_and(|n| n >= 1));
            }
            assert!(step_world(&mut w, Fix128::from_f64(1.0 / 60.0)).is_ok());
        }
        let hex: String = w
            .state_digest()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            hex,
            "f8d8d13ba6b02b4da17bab53e59376e54462c5d6f54ae22b80c8596f58d7f777"
        );
    }

    /// The triangles a page draws close the block: two for each outer cube face, every edge walked
    /// once each way, and with the places they enclose the volume of the cubes, turned outwards.
    #[test]
    fn the_surface_of_a_soft_block_encloses_its_cubes() {
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        let ball = w.add_body(RigidBody::new_dynamic(
            Vec3Fix::from_int(0, 9, 0),
            Fix128::ONE,
        ));
        assert_eq!(soft_block_surface(&w, ball), None, "no soft block yet");
        let block = cushion([3, 2, 1]);
        assert_eq!(add_soft_block(&mut w, &block), Some(0));
        assert_eq!(soft_block_surface(&w, 1), None, "only one participant");
        let surface = soft_block_surface(&w, 0).expect("a soft block");
        let places = soft_block_positions(&w, 0).expect("a soft block");
        // 3 x 2, 2 x 1 and 1 x 3 cube faces, on two sides each, two triangles a face
        assert_eq!(surface.len(), 3 * 4 * (6 + 2 + 3));
        // a block one cube thick has no vertex inside
        let used: std::collections::BTreeSet<u32> = surface.iter().copied().collect();
        assert_eq!(used.len(), 4 * 3 * 2);
        assert_eq!(places.len(), 3 * used.len());
        let mut edges = std::collections::BTreeSet::new();
        let mut volume = 0.0;
        for t in surface.chunks(3) {
            for (from, to) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                assert!(edges.insert((from, to)), "{from} to {to} twice");
            }
            let [a, b, c] = [t[0], t[1], t[2]].map(|n| {
                let at = 3 * n as usize;
                [places[at], places[at + 1], places[at + 2]]
            });
            volume += (a[0] * (b[1] * c[2] - b[2] * c[1])
                + a[1] * (b[2] * c[0] - b[0] * c[2])
                + a[2] * (b[0] * c[1] - b[1] * c[0]))
                / 6.0;
        }
        assert!(edges.iter().all(|&(from, to)| edges.contains(&(to, from))));
        // 44 triangles, six products of three lengths up to 0.15 in each: rounding under 1e-16
        let cubes = 6.0 * block.cell * block.cell * block.cell;
        assert!((volume - cubes).abs() < 1e-15, "{volume} for {cubes}");
    }

    /// The largest shapes the limit accepts, whichever way they lie, and the first ones it does
    /// not; the doc of `addSoftBlock` names them.
    #[test]
    fn the_work_limit_decides_which_soft_blocks_fit() {
        let fits = |c: [usize; 3]| {
            let [a, b, c] = c;
            let all = [[a, b, c], [c, a, b], [b, c, a]].map(|cubes| {
                let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
                let args = SoftBlockArgs {
                    young: 1e6,
                    ..cushion(cubes)
                };
                add_soft_block(&mut w, &args).is_some()
            });
            assert!(all[0] == all[1] && all[1] == all[2], "{a} {b} {c}: {all:?}");
            all[0]
        };
        for (largest, next) in [
            ([7, 1, 1], [8, 1, 1]),
            ([4, 2, 1], [5, 2, 1]),
            ([4, 2, 2], [5, 2, 2]),
        ] {
            let work = soft_block_work(largest).zip(soft_block_work(next));
            assert!(
                fits(largest) && !fits(next),
                "{largest:?} {next:?}: {work:?}"
            );
        }
        for cubes in [[3, 3, 1], [3, 3, 2], [3, 3, 3], [16, 16, 16]] {
            let work = soft_block_work(cubes);
            println!("SOFTWORK|{cubes:?}|{work:?}");
            assert!(!fits(cubes), "{cubes:?}: {work:?}");
        }
        assert_eq!(soft_block_work([0, 1, 1]), None);
        assert_eq!(soft_block_work([17, 1, 1]), None);
    }

    /// A step the soft block cannot take leaves the bodies where they were too.
    #[test]
    fn a_soft_block_that_faults_takes_the_whole_step_back() {
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        let body = w.add_body(RigidBody::new_dynamic(
            Vec3Fix::from_int(0, 9, 0),
            Fix128::ONE,
        ));
        assert_eq!(add_soft_block(&mut w, &cushion([1, 1, 2])), Some(0));
        assert!(step_world(&mut w, Fix128::from_f64(1.0 / 60.0)).is_ok());
        let before = w.snapshot_world();
        // ρ g H = 1000 · 600 · 0.1 is over half of 10⁵
        let gravity = w.config.gravity;
        w.config.gravity = Vec3Fix::from_int(0, -600, 0);
        let refusal = step_world(&mut w, Fix128::from_f64(1.0 / 60.0)).expect_err("too heavy");
        assert!(refusal.unchanged && refusal.film.is_none());
        w.config.gravity = gravity;
        assert!(w.fault().is_none());
        assert_eq!(w.snapshot_world(), before);
        assert!(step_world(&mut w, Fix128::from_f64(1.0 / 60.0)).is_ok());
        assert!(w.bodies[body].velocity.y < Fix128::ZERO);
    }

    /// A world without gravity, damping or sleep, and balls of the given masses and speeds along
    /// x, 100 m apart.
    fn still_air(backend: crate::SolverBackend, balls: &[(f64, f64)]) -> PhysicsWorld {
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig {
            gravity: Vec3Fix::ZERO,
            damping_rate: Fix128::ZERO,
            solver_backend: backend,
            ..crate::solver::PhysicsConfig::default()
        });
        w.set_sleep_config(crate::sleeping::SleepConfig {
            time_to_sleep: Fix128::from_int(1 << 40),
            ..crate::sleeping::SleepConfig::default()
        });
        for (k, &(mass, speed)) in balls.iter().enumerate() {
            let place = Vec3Fix::from_int(0, 100 * k as i64, 0);
            let mut b = RigidBody::new_dynamic(place, Fix128::from_f64(mass));
            b.velocity.x = Fix128::from_f64(speed);
            w.add_body(b);
        }
        w
    }

    fn bath<'a>(mass: f64, bodies: &'a [u32], coefficients: &'a [f64]) -> DragMediumArgs<'a> {
        DragMediumArgs {
            mass,
            velocity: [0.0; 3],
            bodies,
            coefficients,
        }
    }

    fn frame() -> Fix128 {
        Fix128::from_f64(1.0 / 60.0)
    }

    /// oracle: `(1 - c h (1/m + 1/M))^n` for the relative speed, and `exp(-c (1/m + 1/M) t)`
    /// which it nears with half the error when the substeps are doubled.
    #[test]
    fn a_thrown_ball_and_the_medium_near_each_other_as_the_closed_form_says() {
        let (m, medium, c, start) = (2.0_f64, 6.0_f64, 3.0_f64, 5.0_f64);
        let rate = c * (1.0 / m + 1.0 / medium);
        let mut errors = Vec::new();
        for substeps in [2_usize, 4, 8, 16] {
            let mut w = still_air(crate::SolverBackend::Xpbd, &[(m, start)]);
            assert!(set_substeps(&mut w, substeps));
            assert_eq!(add_drag_medium(&mut w, &bath(medium, &[0], &[c])), Some(0));
            let shrink = 1.0 - rate / (60.0 * substeps as f64);
            let mut expected = start;
            for _ in 0..60 {
                assert!(step_world(&mut w, frame()).is_ok());
                expected = (0..substeps).fold(expected, |e, _| e * shrink);
                let u = medium_velocity(&w, 0).expect("a medium")[0];
                let relative = w.bodies[0].velocity.x.to_f64() - u;
                assert!((relative - expected).abs() < 1e-12, "{relative} {expected}");
            }
            // rate = 2, one second
            let limit = start * crate::det_math::exp64(-rate);
            errors.push((expected - limit).abs());
        }
        for pair in errors.windows(2) {
            let ratio = pair[0] / pair[1];
            assert!((1.9..2.1).contains(&ratio), "{errors:?}");
        }
    }

    /// oracle: the common speed `(M u + Σ m v) / (M + Σ m)`; the balls never meet, the slow one
    /// is carried by the medium alone. On the way its speed is that of `F = c (u - v)`,
    /// `v += F h / m`, `u -= Σ F h / M`, worked out here in `f64`. The sum of all momentum, added
    /// up here from the raw values, is the same bits after every step (masses that are powers of
    /// two, the backend that keeps the velocities as integrated).
    #[test]
    fn the_medium_carries_the_other_ball_along_and_no_momentum_is_lost() {
        let mut w = still_air(crate::SolverBackend::Tgs, &[(1.0, 8.0), (4.0, 0.0)]);
        let args = DragMediumArgs {
            velocity: [-1.0, 0.5, 0.0],
            ..bath(3.0, &[1, 0], &[9.0, 5.0])
        };
        assert_eq!(add_drag_medium(&mut w, &args), Some(0));
        let raw = |w: &PhysicsWorld| {
            let Some(crate::world_participant::Observed::Exact(sink)) = w.observe_participant(0)
            else {
                panic!("a medium is observed exactly");
            };
            let p: Vec<Fix128> = (crate::coupling_medium::MEDIUM_OBS_MOMENTUM..)
                .zip([0, 1, 2])
                .map(|(channel, _)| {
                    let found = sink.values().iter().find(|(c, _)| *c == channel);
                    found.expect("the momentum").1
                })
                .collect();
            let [one, four] = [
                w.bodies[0].velocity,
                w.bodies[1].velocity * Fix128::from_int(4),
            ];
            Vec3Fix::new(p[0], p[1], p[2]) + one + four
        };
        let start = raw(&w);
        assert_eq!(start.x, Fix128::from_int(5));
        let h = 1.0 / 480.0;
        let (mut fast, mut slow, mut medium) = (8.0_f64, 0.0_f64, -1.0_f64);
        let (mut worst, mut back, mut turned) = (0.0_f64, (0, 0.0_f64), None);
        for n in 1..=1200 {
            assert!(step_world(&mut w, frame()).is_ok());
            assert_eq!(raw(&w), start, "step {n}");
            for _ in 0..8 {
                let (on_fast, on_slow) = (5.0 * (medium - fast), 9.0 * (medium - slow));
                fast += on_fast * h;
                slow += on_slow * h / 4.0;
                medium -= (on_fast + on_slow) * h / 3.0;
            }
            let v = w.bodies[1].velocity.x.to_f64();
            worst = worst.max((v - slow).abs());
            if v < back.1 {
                back = (n, v);
            }
            if v > 0.0 && turned.is_none() {
                turned = Some(n);
            }
        }
        // The stored unit 2^-64 times 9600 substeps times the largest rate, 9, is 4.7e-15; the sum
        // here rounds by up to 2^-52 in each of the three speeds of a substep (2^-51 while the fast
        // ball is above 4, in the first steps), 6.4e-12 if every one went the same way. The largest
        // difference measured is 5.4e-15.
        println!("largest difference {worst:e}");
        assert!(worst < 1e-11, "{worst:e}");
        // The medium starts at -1, so it first pulls the ball at rest backward, farthest after 4
        // steps, until the fast one has turned it: forward for the first time after 11 steps.
        assert_eq!((back.0, turned), (4, Some(11)), "{back:?}");
        let u = medium_velocity(&w, 0).expect("a medium");
        for v in [
            u[0],
            w.bodies[0].velocity.x.to_f64(),
            w.bodies[1].velocity.x.to_f64(),
        ] {
            assert!((v - 5.0 / 8.0).abs() < 1e-9, "{v}");
        }
        let p = medium_momentum(&w, 0).expect("a medium");
        assert!((p[0] - 3.0 * 5.0 / 8.0).abs() < 1e-9 && (p[1] - 1.5 * 3.0 / 8.0).abs() < 1e-9);
    }

    /// oracle: Stokes, `m g / c` against the medium, which itself has taken up at most `m g t`.
    #[test]
    fn a_ball_falling_in_a_heavy_medium_ends_at_its_weight_over_the_drag() {
        let mut w = still_air(crate::SolverBackend::Xpbd, &[(2.0, 0.0)]);
        w.config.gravity = Vec3Fix::from_int(0, -10, 0);
        let heavy = 1_048_576.0;
        assert_eq!(
            add_drag_medium(&mut w, &bath(heavy, &[0], &[40.0])),
            Some(0)
        );
        for _ in 0..300 {
            assert!(step_world(&mut w, frame()).is_ok());
        }
        // 5 s at a rate of 20 /s
        let drift = 2.0 * 10.0 * 5.0 / heavy;
        let v = w.bodies[0].velocity.y.to_f64();
        assert!(v <= -0.5 + 1e-9 && v >= -0.5 - drift - 1e-9, "{v}");
    }

    /// oracle: `h Σ c / m ≤ 1` for a body over all its media and `h Σ c / M ≤ 1` for a medium,
    /// worked out here for 8 substeps of 1/60 s: 480 kg/s to the kilogram.
    #[test]
    fn a_drag_that_would_overshoot_is_refused_over_all_media_together() {
        let fits = |media: &[(f64, &[u32], &[f64])]| -> Vec<bool> {
            let mut w = still_air(crate::SolverBackend::Xpbd, &[(1.0, 1.0), (1.0, 0.0)]);
            media
                .iter()
                .map(|(mass, bodies, c)| {
                    let before = w.snapshot_world();
                    let taken = add_drag_medium(&mut w, &bath(*mass, bodies, c)).is_some();
                    assert!(taken || w.snapshot_world() == before);
                    taken
                })
                .collect()
        };
        // one body, one medium
        assert_eq!(fits(&[(1e6, &[0], &[480.0])]), [true]);
        assert_eq!(fits(&[(1e6, &[0], &[480.001])]), [false]);
        // 0.6 twice on one body; on two bodies each has its own
        assert_eq!(
            fits(&[(1e6, &[0], &[288.0]), (1e6, &[0], &[288.0])]),
            [true, false]
        );
        assert_eq!(
            fits(&[(1e6, &[0], &[288.0]), (1e6, &[1], &[288.0])]),
            [true, true]
        );
        assert_eq!(
            fits(&[(1e6, &[0], &[288.0]), (1e6, &[1, 0], &[9.0, 192.0])]),
            [true, true]
        );
        // a light medium: the sum over its bodies counts
        assert_eq!(fits(&[(0.5, &[0, 1], &[120.0, 120.0])]), [true]);
        assert_eq!(fits(&[(0.5, &[0, 1], &[144.0, 144.0])]), [false]);
        assert_eq!(
            fits(&[(0.5, &[0], &[144.0]), (0.5, &[1], &[144.0])]),
            [true, true]
        );
    }

    /// Fewer substeps or a longer step than the drag allows are refused by name, before anything
    /// moves; bodies the medium skips count nowhere.
    #[test]
    fn too_few_substeps_or_too_long_a_step_for_the_drag_changes_nothing() {
        let mut w = still_air(crate::SolverBackend::Xpbd, &[(1.0, 3.0), (1.0, 0.0)]);
        // 300 / 480 of the body, the medium far from its own limit
        assert_eq!(
            add_drag_medium(&mut w, &bath(1e6, &[0, 1], &[300.0, 1.0])),
            Some(0)
        );
        assert!(set_substeps(&mut w, 5));
        assert!(!set_substeps(&mut w, 4));
        assert_eq!(w.config.substeps, 5);
        assert_eq!(
            frame_overshoot(&w, 4),
            Some(DragOvershoot::Body { body: 0 })
        );
        assert!(step_world(&mut w, frame()).is_ok());
        let before = w.snapshot_world();
        let refusal = step_world(&mut w, Fix128::from_ratio(1, 59)).expect_err("too long");
        assert!(refusal.unchanged && refusal.film.is_none());
        assert!(matches!(
            refusal.error,
            StepStop::Drag(DragOvershoot::Body { body: 0 })
        ));
        assert!(refusal
            .error
            .to_string()
            .contains("the drag on body 0 would overshoot"));
        assert_eq!(w.snapshot_world(), before);
        // held in place by the page, it takes no drag, and the step is not too long any more
        w.bodies[0].body_type = BodyType::Kinematic;
        assert!(step_world(&mut w, Fix128::from_ratio(1, 59)).is_ok());
    }

    /// A speed that leaves the range takes the whole step back: the other bodies too.
    #[test]
    fn a_medium_that_leaves_its_range_takes_the_whole_step_back() {
        let mut w = still_air(crate::SolverBackend::Xpbd, &[(1.0, 1.0), (1.0, 1.0)]);
        assert_eq!(add_drag_medium(&mut w, &bath(1e6, &[1], &[400.0])), Some(0));
        assert!(step_world(&mut w, frame()).is_ok());
        let speed = w.bodies[1].velocity;
        w.bodies[1].velocity.x = Fix128::from_int(1 << 60);
        let before = w.snapshot_world();
        let refusal = step_world(&mut w, frame()).expect_err("out of range");
        assert!(refusal.unchanged && w.fault().is_none());
        assert!(matches!(refusal.error, StepStop::World(_)));
        assert_eq!(w.snapshot_world(), before);
        // a new speed between two steps is what the next one starts from
        w.bodies[1].velocity = speed * Fix128::from_int(2);
        assert!(step_world(&mut w, frame()).is_ok());
        let shrink = (0..8).fold(1.0, |f, _| f * (1.0 - 400.0 / 480.0));
        let expected = 2.0 * speed.x.to_f64() * shrink;
        // the medium has taken up less than 3 kg m/s
        assert!((w.bodies[1].velocity.x.to_f64() - expected).abs() < 3e-6);
    }

    /// Asleep, a coupled ball is woken by a medium that moves; a body turned static is left out.
    #[test]
    fn a_sleeping_ball_is_woken_and_a_static_one_left_alone() {
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig {
            gravity: Vec3Fix::ZERO,
            ..crate::solver::PhysicsConfig::default()
        });
        for y in [0, 100, 200] {
            w.add_body(RigidBody::new_dynamic(
                Vec3Fix::from_int(0, y, 0),
                Fix128::ONE,
            ));
        }
        assert_eq!(
            add_drag_medium(&mut w, &bath(1e6, &[0, 1], &[10.0, 10.0])),
            Some(0)
        );
        for _ in 0..180 {
            assert!(step_world(&mut w, frame()).is_ok());
        }
        assert!(w.is_sleeping(0) && w.is_sleeping(2), "nothing moves");
        let wind = DragMediumArgs {
            velocity: [3.0, 0.0, 0.0],
            ..bath(1e6, &[0], &[10.0])
        };
        assert_eq!(add_drag_medium(&mut w, &wind), Some(1));
        w.bodies[1].body_type = BodyType::Static;
        for _ in 0..60 {
            assert!(step_world(&mut w, frame()).is_ok());
        }
        // between two media of equal drag, one at rest and one at 3 m/s
        assert!((w.bodies[0].velocity.x.to_f64() - 1.5).abs() < 1e-3);
        assert_eq!(w.bodies[1].velocity, Vec3Fix::ZERO);
        assert_eq!(w.bodies[2].velocity, Vec3Fix::ZERO);
    }

    /// The work: 9 a body and 9 for the medium, times the substeps.
    #[test]
    fn drag_media_share_the_budget() {
        let balls = vec![(1.0, 0.0); 256];
        let mut w = still_air(crate::SolverBackend::Xpbd, &balls);
        let all: Vec<u32> = (0..256).collect();
        let c = vec![0.5; 256];
        for n in 0..3 {
            assert_eq!(add_drag_medium(&mut w, &bath(1e6, &all, &c)), Some(n));
            assert_eq!(residents_work(&mut w, 8), Some(8 * (n + 1) * 257 * 9));
        }
        assert_eq!(add_drag_medium(&mut w, &bath(1e6, &all, &c)), None);
        assert_eq!(
            add_drag_medium(&mut w, &bath(1e6, &all[..100], &c[..100])),
            Some(3)
        );
        let one = (3 * 257 + 101) * 9;
        assert!(set_substeps(&mut w, RESIDENT_MAX_WORK / one));
        assert!(!set_substeps(&mut w, RESIDENT_MAX_WORK / one + 1));
    }

    /// Golden, changed on purpose only, together with its twin in `tests/js/bindings.test.mjs`
    /// (the bath's digest): three balls and two media in the page's own world, one ball in both,
    /// a new speed in between, 90 steps.
    #[test]
    fn the_bath_ends_on_the_pinned_digest() {
        // as `new WasmPhysicsWorld()` makes it
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        for (k, mass) in [1.0, 2.5, 0.3].into_iter().enumerate() {
            let place = Vec3Fix::from_int(3 * k as i64, 5, 0);
            w.add_body(RigidBody::new_dynamic(place, Fix128::from_f64(mass)));
        }
        let wind = DragMediumArgs {
            velocity: [4.0, 0.0, -1.5],
            ..bath(12.0, &[2, 0], &[0.7, 3.0])
        };
        assert_eq!(add_drag_medium(&mut w, &wind), Some(0));
        assert_eq!(
            add_drag_medium(&mut w, &bath(800.0, &[0, 1], &[20.0, 45.0])),
            Some(1)
        );
        for step in 0..90 {
            if step == 40 {
                w.bodies[1].velocity = Vec3Fix::new(
                    Fix128::from_f64(-6.0),
                    Fix128::from_f64(9.5),
                    Fix128::from_f64(0.1),
                );
            }
            assert!(step_world(&mut w, frame()).is_ok());
        }
        let hex: String = w
            .state_digest()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            hex,
            "95879fd36819e1eded0bcd545e660d95e85a24084bc86e6b7fa571f62e802a08"
        );
    }

    /// The tube of `n` cells of gas at rest with density and pressure 1, `cell` metres each, for
    /// air and one metre a second.
    fn calm_tube(w: &mut PhysicsWorld, n: usize, cell: f64) -> Option<usize> {
        tube_at_rest(w, n, cell, 1.0)
    }

    /// `n` cells of gas at rest with density 1.
    fn tube_at_rest(w: &mut PhysicsWorld, n: usize, cell: f64, pressure: f64) -> Option<usize> {
        let (one, zero) = (vec![1.0; n], vec![0.0; n]);
        let args = GasTubeArgs {
            cell,
            speed: 1.0,
            gamma: 1.4,
            density: &one,
            velocity: &zero,
            pressure: &vec![pressure; n],
            open: [false; 2],
        };
        add_gas_tube(w, &args)
    }

    /// The work: 361 and 65 a cell for each gas step of `cell / (2 √γ)`, counted for two frames at once, and
    /// for a step the gas steps that fit into it with the time owed.
    #[test]
    fn gas_tubes_share_the_budget() {
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        let steps = |dt: f64| (dt * 2.0 * 1.4f64.sqrt() / 0.05) as usize;
        assert_eq!(calm_tube(&mut w, 100, 0.05), Some(0));
        assert_eq!(calm_tube(&mut w, 40, 0.05), Some(1));
        let one_step = |cells: usize| 361 + 65 * cells;
        let frame_work = |cells: usize| one_step(cells) * (steps(1.0 / 30.0) + 1);
        let two_tubes = frame_work(100) + frame_work(40);
        assert_eq!(residents_work(&mut w, 8), Some(two_tubes));
        assert_eq!(residents_work(&mut w, 1), Some(two_tubes));
        let dt = Fix128::from_f64(0.3);
        assert_eq!(
            residents_work_in(&mut w, 8, Some(dt)),
            Some((one_step(100) + one_step(40)) * steps(0.3))
        );
        assert!(steps(0.3) > 10);
        // what is over the budget is refused before the world is touched
        let before = w.snapshot_world();
        let refusal = step_world(&mut w, dt).expect_err("too long");
        assert!(refusal.unchanged && matches!(refusal.error, StepStop::Work(Some(_))));
        assert_eq!(w.snapshot_world(), before);
        let left = RESIDENT_MAX_WORK - two_tubes;
        let most = (4..).take_while(|n| frame_work(*n) <= left).last();
        let most = most.expect("room for a third");
        assert_eq!(calm_tube(&mut w, most + 1, 0.05), None);
        assert_eq!(calm_tube(&mut w, most, 0.05), Some(2));
        // a gas that has stopped is no work, and a fault stops all of it
        let state = w.participant_state(2).expect("the third tube");
        assert_eq!(state[76..80], [0; 4]);
        w.with_participant_mut::<GasTubeParticipant, _>(2, |g| {
            let mut stopped = state.clone();
            stopped[76] = 1;
            crate::world_participant::Participant::read_state(g, &stopped);
            assert_eq!(g.stopped(), Some(crate::gas_tube::GasStop::TooThin));
        })
        .expect("the third tube");
        assert_eq!(residents_work(&mut w, 8), Some(two_tubes));
        // the longest tube, with one step a frame, and one cell more
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        let empty = w.snapshot_world();
        assert_eq!(calm_tube(&mut w, 513, 1.0), None);
        assert_eq!(w.snapshot_world(), empty);
        assert_eq!(calm_tube(&mut w, 512, 1.0), Some(0));
        assert_eq!(residents_work(&mut w, 8), Some(one_step(512)));
    }

    /// The gas steps are split by what each tube takes: 22 and 10 cells of the same gas may each
    /// try as many steps as all the work allows for one step of both.
    #[test]
    fn each_gas_tube_gets_its_share_of_the_steps() {
        // two streams that meet, faster after it than before
        let rush = |w: &mut PhysicsWorld, n: usize| {
            let velocity: Vec<f64> = (0..n).map(|i| if 2 * i < n { 4.0 } else { -4.0 }).collect();
            let args = GasTubeArgs {
                cell: 0.1,
                speed: 1.0,
                gamma: 1.4,
                density: &vec![1.0; n],
                velocity: &velocity,
                pressure: &vec![0.02; n],
                open: [false; 2],
            };
            add_gas_tube(w, &args)
        };
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        assert_eq!(rush(&mut w, 22), Some(0));
        assert_eq!(rush(&mut w, 10), Some(1));
        let next = w
            .participant_as::<GasTubeParticipant, _>(0, GasTubeParticipant::next_step)
            .expect("a tube");
        let allowed = RESIDENT_MAX_WORK / (2 * 361 + 65 * 32);
        let dt = next * Fix128::from_int(allowed as i64) + next.half();
        let before = w.snapshot_world();
        let refusal = step_world(&mut w, dt).expect_err("faster than expected");
        assert!(refusal.unchanged && matches!(refusal.error, StepStop::Gas));
        assert!(refusal.error.wrote_world() && w.fault().is_none());
        assert_eq!(w.snapshot_world(), before);
        assert!(step_world(&mut w, dt.div_int(4)).is_ok());
    }

    /// A tube with no step due takes none away from one whose steps just fit: 56 bodies that pull
    /// each other are 1540 pairs, 61,600 of the 65,536 units, and the 3,936 left hold the two
    /// steps of 24 cells one tube takes (3,842) while the other waits.
    #[test]
    fn a_waiting_gas_tube_leaves_the_steps_to_the_other() {
        let mut w = still_air(crate::SolverBackend::default(), &[(1.0, 0.0); 56]);
        assert_eq!(w.config.substeps, 8);
        let bodies: Vec<u32> = (0..56).collect();
        let pull = NBodyArgs {
            bodies: &bodies,
            fixed_masses: &[0.0; 56],
            g: 1.0e-6,
            softening: 0.5,
        };
        // the tubes first: when one is added its work is counted for a frame, one step each here
        assert_eq!(calm_tube(&mut w, 24, 1.0), Some(0));
        // a step of 1 / (2 √1.4) = 0.42 s, and with the sound of a 16th of the pressure 1.69 s
        assert_eq!(tube_at_rest(&mut w, 24, 1.0, 1.0 / 16.0), Some(1));
        assert_eq!(add_nbody(&mut w, &pull), Some(2));
        let dt = Fix128::from_f64(0.9);
        let due = |w: &PhysicsWorld, i| {
            w.participant_as::<GasTubeParticipant, _>(i, |g| gas_steps(g, Some(dt)))
                .flatten()
        };
        assert_eq!((due(&w, 0), due(&w, 1)), (Some(2), Some(0)));
        assert_eq!(residents_work_in(&mut w, 8, Some(dt)), Some(65_442));
        assert!(step_world(&mut w, dt).is_ok());
    }

    /// The words a page can read for a gas, for atoms, for a melting box, for a strip, for a land or
    /// when a split block is added are written once in the type file: each union holds the words of
    /// its Rust list in order, and each word has one line that says what it means, the same for all.
    /// The ball of a split block has four lists of its own, as some of their words mean something
    /// else there: each has its own comment, with each of its words once and no other. No word is
    /// explained outside these five comments.
    #[test]
    fn the_type_file_names_every_word_of_the_residents_with_words() {
        use crate::atom_box::AtomStop;
        use crate::gas_tube::GasStop;
        use crate::split_block::{SplitOutside, SplitPlace, SplitReason};
        let stops = GasStop::ALL.map(GasStop::name);
        for (i, why) in GasStop::ALL.into_iter().enumerate() {
            assert_eq!(why.code() as usize, i + 1);
        }
        let atom_stops = AtomStop::ALL.map(AtomStop::name);
        for (i, why) in AtomStop::ALL.into_iter().enumerate() {
            assert_eq!(why.code() as usize, i + 1);
        }
        let atom_refusals = [
            AtomHeatError::Factor,
            AtomHeatError::Fast,
            AtomHeatError::Hot,
            AtomHeatError::Stopped(AtomStop::Drift),
        ]
        .map(AtomHeatError::word);
        // the name `add_melting_box` of the entrance gives `MeltingBoxError::Small`
        let small = ["small"];
        let melt_refusals = [
            MeltWarmError::Miss,
            MeltWarmError::Limit,
            MeltWarmError::Range,
        ]
        .map(MeltWarmError::word);
        let strip_adds = [
            BimetalStripError::Thick,
            BimetalStripError::Bent,
            BimetalStripError::Coarse,
        ]
        .map(|why| why.word().expect("a word"));
        let strip_refusals = [
            StripWarmError::Miss,
            StripWarmError::Limit,
            StripWarmError::Range,
        ]
        .map(StripWarmError::word);
        let land_adds = [
            RiverLandError::Shut,
            RiverLandError::Loose,
            RiverLandError::Swift,
        ]
        .map(|why| why.word().expect("a word"));
        let land_refusals = [
            LandChangeError::Miss,
            LandChangeError::Limit,
            LandChangeError::Range,
        ]
        .map(LandChangeError::word);
        let split_adds = [
            SplitAddError::Block(SplitBlockError::Through),
            SplitAddError::Block(SplitBlockError::Short),
            SplitAddError::Block(SplitBlockError::Weak),
            SplitAddError::Substeps,
        ]
        .map(SplitAddError::word);
        let refusals = [
            HeatRefusal::Gas(GasPulseError::Cell),
            HeatRefusal::Gas(GasPulseError::Energy),
            HeatRefusal::Gas(GasPulseError::TooThin),
            HeatRefusal::Gas(GasPulseError::TooStrong),
            HeatRefusal::Gas(GasPulseError::TooMuchEnergy),
            HeatRefusal::Gas(GasPulseError::OutOfRange),
            HeatRefusal::Gas(GasPulseError::Stopped(GasStop::TooCold)),
            HeatRefusal::Work,
        ]
        .map(HeatRefusal::kind);
        let page = include_str!("wasm.rs");
        let start = page
            .find("const STOP_WORDS")
            .expect("the types of the words");
        let types = &page[start..start + page[start..].find("\"#;").expect("their end")];
        let union = |words: &[&str]| {
            let quoted: Vec<String> = words.iter().map(|w| format!("\"{w}\"")).collect();
            quoted.join(" | ")
        };
        for (name, words) in [
            ("GasStop", &stops[..]),
            ("GasHeatRefusal", &refusals[..]),
            ("AtomStop", &atom_stops[..]),
            ("AtomHeatRefusal", &atom_refusals[..]),
            ("MeltAddRefusal", &small[..]),
            ("MeltWarmRefusal", &melt_refusals[..]),
            ("StripAddRefusal", &strip_adds[..]),
            ("StripWarmRefusal", &strip_refusals[..]),
            ("LandAddRefusal", &land_adds[..]),
            ("LandChangeRefusal", &land_refusals[..]),
            ("SplitAddRefusal", &split_adds[..]),
        ] {
            let line = format!("export type {name} = {};", union(words));
            assert!(types.contains(&line), "{line}");
        }
        let mut all: Vec<&str> = stops.into_iter().chain(refusals).collect();
        all.extend(atom_stops.into_iter().chain(atom_refusals));
        all.extend(small.into_iter().chain(melt_refusals));
        all.extend(strip_adds.into_iter().chain(strip_refusals));
        all.extend(land_adds.into_iter().chain(land_refusals));
        all.extend(split_adds);
        all.sort_unstable();
        all.dedup();
        let shared = &types[..types.find("export type").expect("the first union")];
        let mut explained = all.len();
        assert_eq!(shared.matches(" * - `\"").count(), explained);
        assert_eq!(shared.matches("`\"").count(), explained);
        for word in all {
            assert_eq!(
                shared.matches(&format!(" * - `\"{word}\"`: ")).count(),
                1,
                "{word}"
            );
        }

        // the ball of a split block: a variant that is missing here doesn't compile
        macro_rules! every {
            ($of:ident: $($one:ident),+) => {{
                let _ = |x: $of| match x { $($of::$one => ()),+ };
                [$($of::$one),+]
            }};
        }
        let places = every!(SplitPlace: Free, In, Held, Jammed, JammedAside, Off, Missed, Through)
            .map(SplitPlace::word);
        let outside =
            every!(SplitOutside: Fast, Aside, Pushed, Substep, Balance, End, Shut, Gravity)
                .map(SplitOutside::word);
        let steps =
            every!(SplitReason: Substep, Coarse, Gravity, Scale, Ball, Deep, Aside, Moved, Range)
                .map(SplitReason::word);
        let lists = [
            SplitListError::Block(SplitBlockError::Short),
            SplitListError::Block(SplitBlockError::Weak),
            SplitListError::Block(SplitBlockError::Mass),
            SplitListError::Block(SplitBlockError::Radius),
            SplitListError::Block(SplitBlockError::Bent),
            SplitListError::Block(SplitBlockError::Closing),
            SplitListError::Block(SplitBlockError::Listed),
            SplitListError::Block(SplitBlockError::Deep),
            SplitListError::Damping,
            SplitListError::Block(SplitBlockError::Place),
        ]
        .map(SplitListError::word);
        // every word of the block's own list is one of the two refusals, but for the two that only
        // a step can meet
        let of_step = ["gravity", "substep"];
        for why in every!(SplitBlockError: Arm, Notch, Depth, Height, Stiffness, Toughness, Density,
            Strength, Friction, Through, Short, Weak, Mass, Radius, Bent, Closing, Gravity, Substep,
            Place, Listed, Deep)
        {
            if let Some(word) = why.word() {
                let known = [&split_adds[..], &lists[..], &of_step[..]].concat();
                assert!(known.contains(&word), "{word}");
            }
        }
        for (name, words) in [
            ("SplitListRefusal", &lists[..]),
            ("SplitBallPlace", &places[..]),
            ("SplitOutside", &outside[..]),
            ("SplitStepRefusal", &steps[..]),
        ] {
            let line = format!("export type {name} = {};", union(words));
            let end = types.find(&line).unwrap_or_else(|| panic!("{line}"));
            let own = &types[types[..end].rfind("\n\n").expect("its comment")..end];
            assert_eq!(own.matches("`\"").count(), words.len(), "{name}");
            explained += words.len();
            for word in words {
                let quoted = format!("`\"{word}\"`");
                assert_eq!(own.matches(&quoted).count(), 1, "{name}: {word}");
            }
        }
        // and no word is explained anywhere else
        assert_eq!(types.matches("`\"").count(), explained);
    }

    /// The arguments of a melting box: ice and water in cells of 2 mm, closed, one second of the
    /// box in a second of the world.
    fn ice(cells: [usize; 3], temperatures: &[f64]) -> MeltingBoxArgs<'_> {
        MeltingBoxArgs {
            cells,
            cell: 0.002,
            solid: [2.2, 1.93e6],
            liquid: [0.6, 4.19e6],
            latent_heat: 3.06e8,
            melting_point: 0.0,
            pace: 1.0,
            walls: [None; 6],
            temperatures,
        }
    }

    /// The work of a step: every cell, every cell at a held wall once for each such wall, and one.
    #[test]
    fn melting_boxes_share_the_budget() {
        let of = |cells: usize, at_walls: usize| {
            let [a, b, c] = MELT_STEP_WEIGHTS;
            (cells * a + at_walls * b + c).div_ceil(1024)
        };
        let shut = [false; 6];
        assert_eq!(melt_step_work([8, 9, 10], shut), Some(of(720, 0)));
        // x and its opposite have 90 cells each, y has 80, z has 72
        let wall = |k: usize| core::array::from_fn(|i| i == k);
        for (k, cells) in [90, 90, 80, 80, 72, 72].into_iter().enumerate() {
            assert_eq!(melt_step_work([8, 9, 10], wall(k)), Some(of(720, cells)));
        }
        assert_eq!(melt_step_work([8, 9, 10], [true; 6]), Some(of(720, 484)));

        let cold = vec![-1.0; 512];
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        // a step of 0.351 s: 2 whole ones in a frame of 1/60 s at a pace of 50, one may be owed
        let args = MeltingBoxArgs {
            pace: 50.0,
            walls: [Some(4.0), None, None, None, None, None],
            ..ice([8; 3], &cold)
        };
        assert_eq!(add_melting_box(&mut w, &args), Ok(Some(0)));
        let step = of(512, 64);
        for substeps in [1, 8] {
            assert_eq!(residents_work(&mut w, substeps), Some(3 * step));
        }
        // 1/50 s are a second of the box
        let dt = |boxes: i64| Fix128::from_ratio(boxes, 50);
        assert_eq!(residents_work_in(&mut w, 8, Some(dt(4))), Some(11 * step));
        let before = w.snapshot_world();
        // 1000 s of the box in steps of (2 mm)² · 1.93e6 / (10 · 2.2) = 7.72 / 22 s are counted, a
        // hundred times as many are more than a box takes in a step of the world
        let counted = 1000 * 2200 / 772;
        for (boxes, work) in [(1000, Some(counted * step)), (100_000, None)] {
            let refusal = step_world(&mut w, dt(boxes)).expect_err("too long");
            assert!(refusal.unchanged);
            let StepStop::Work(said) = refusal.error else {
                panic!("{}", refusal.error);
            };
            assert_eq!(said, work);
            assert_eq!(w.snapshot_world(), before);
        }
        assert!(counted * step > RESIDENT_MAX_WORK);
        assert!(step_world(&mut w, dt(4)).is_ok());
        assert_eq!(melt_state(&w, 0).expect("the box")[2], 11.0);
        // a box whose clock runs too fast for the budget isn't added
        let fast = MeltingBoxArgs { pace: 1e5, ..args };
        assert_eq!(add_melting_box(&mut w, &fast), Ok(None));
        assert_eq!(add_melting_box(&mut w, &args), Ok(Some(1)));
        assert_eq!(residents_work(&mut w, 8), Some(6 * step));
    }

    /// A bad number, a list of a wrong length and an index of something else change nothing.
    #[test]
    fn a_melting_box_with_a_bad_number_or_list_is_refused() {
        let cold = vec![-1.0; 512];
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        let before = w.snapshot_world();
        let good = ice([8; 3], &cold);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.0e19, -1.0e5] {
            let mut tried = [good; 8];
            tried[0].cell = bad;
            tried[1].solid[0] = bad;
            tried[2].solid[1] = bad;
            tried[3].liquid[0] = bad;
            tried[4].liquid[1] = bad;
            tried[5].latent_heat = bad;
            tried[6].melting_point = bad;
            tried[7].pace = bad;
            for (k, a) in tried.iter().enumerate() {
                assert_eq!(add_melting_box(&mut w, a), Ok(None), "{k}: {bad}");
            }
            for k in 0..6 {
                let mut a = good;
                a.walls[k] = Some(bad);
                assert_eq!(add_melting_box(&mut w, &a), Ok(None), "wall {k}: {bad}");
            }
            let mut one = cold.clone();
            one[77] = bad;
            let a = ice([8; 3], &one);
            assert_eq!(add_melting_box(&mut w, &a), Ok(None), "cell: {bad}");
        }
        for len in [0, 511] {
            let a = ice([8; 3], &cold[..len]);
            assert_eq!(add_melting_box(&mut w, &a), Ok(None), "{len}");
        }
        for cells in [[7, 8, 8], [8, 25, 8], [8, 8, 0], [usize::MAX, 8, 8]] {
            assert_eq!(add_melting_box(&mut w, &ice(cells, &cold)), Ok(None));
        }
        let mut crumb = vec![1.0; 512];
        crumb[0] = -1.0;
        let small = Err(MeltingBoxError::Small);
        assert_eq!(add_melting_box(&mut w, &ice([8; 3], &crumb)), small);
        assert_eq!(w.snapshot_world(), before);

        assert_eq!(add_melting_box(&mut w, &good), Ok(Some(0)));
        let before = w.snapshot_world();
        for bad in [f64::NAN, f64::INFINITY, 1.0e19] {
            for k in 0..5 {
                let mut n = [0.008, 0.008, 0.008, 0.004, 1.0];
                n[k] = bad;
                assert_eq!(
                    warm_melt(&mut w, 0, [n[0], n[1], n[2]], n[3], n[4]),
                    Some(Err(MeltWarmError::Range)),
                    "{k}: {bad}"
                );
            }
        }
        assert_eq!(warm_melt(&mut w, 1, [0.008; 3], 0.004, 1.0), None);
        assert!(melt_surface(&w, 1).is_none() && melt_solid(&w, 1).is_none());
        assert!(melt_temperature(&w, 1).is_none() && melt_state(&w, 1).is_none());
        assert_eq!(w.snapshot_world(), before);
        assert_eq!(melt_temperature(&w, 0).map(|t| t.len()), Some(512));
        assert_eq!(melt_solid(&w, 0).map(|s| s.len()), Some(1000));
    }

    /// Golden, changed on purpose only, together with its twin in `tests/js/bindings.test.mjs`
    /// (the melting boxes' digest): a box with three held walls, one with none and a ball in the
    /// page's own world, warmed by hand, 90 steps.
    #[test]
    fn the_melting_boxes_end_on_the_pinned_digest() {
        // as `new WasmPhysicsWorld()` makes it
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        w.add_body(RigidBody::new_dynamic(
            Vec3Fix::from_int(0, 5, 0),
            Fix128::from_int(2),
        ));
        let mixed: Vec<f64> = (0..720)
            .map(|i| f64::from((i * 7 + 3) % 9 * 4 - 20))
            .collect();
        let held = MeltingBoxArgs {
            cells: [10, 8, 9],
            cell: 0.00390625,
            solid: [2.25, 2e6],
            liquid: [0.625, 4e6],
            latent_heat: 3e8,
            melting_point: 0.25,
            pace: 64.0,
            walls: [Some(20.0), None, None, Some(-12.5), None, Some(4.0)],
            temperatures: &mixed,
        };
        assert_eq!(add_melting_box(&mut w, &held), Ok(Some(0)));
        let cold = vec![-2.0; 512];
        let shut = MeltingBoxArgs {
            pace: 16.5,
            ..ice([8; 3], &cold)
        };
        assert_eq!(add_melting_box(&mut w, &shut), Ok(Some(1)));
        for step in 0..90 {
            match step {
                20 => assert_eq!(
                    warm_melt(&mut w, 0, [0.02, 0.015, 0.017], 0.008, 40.0),
                    Some(Ok(()))
                ),
                50 => assert_eq!(warm_melt(&mut w, 1, [0.008; 3], 0.005, 30.0), Some(Ok(()))),
                _ => {}
            }
            assert!(step_world(&mut w, frame()).is_ok());
        }
        for (index, pace) in [(0, 64.0), (1, 16.5)] {
            let [time, owed, steps, solid, walls, hand] = melt_state(&w, index).expect("a box");
            let world = (frame() * Fix128::from_int(90)).to_f64();
            assert!((time + owed - pace * world).abs() < 1e-12, "{time}, {owed}");
            assert!(steps > 60.0 && solid > 0.0 && hand > 29.9);
            assert_eq!(walls != 0.0, index == 0);
        }
        let hex: String = w
            .state_digest()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            hex,
            "0c06e4dfcbb8108fe979b6218b08533ce85973b01581361126e44c9eef3b12ba"
        );
    }

    /// Brass and steel, half a millimetre each, 100 mm long, in still air, one second of the strip
    /// in a second of the world.
    fn strip(temperatures: &[f64]) -> BimetalStripArgs<'_> {
        BimetalStripArgs {
            layers: [
                [0.0005, 1.0e11, 1.9e-5, 110.0, 3.2e6],
                [0.0005, 2.0e11, 1.2e-5, 50.0, 3.8e6],
            ],
            length: 0.1,
            coil: 0.0,
            loss: 10.0,
            bonded_at: 20.0,
            air: 20.0,
            pace: 1.0,
            ends: [None; 2],
            temperatures,
        }
    }

    /// The work of a strip: every element in every step, every step, and one for the world's step.
    #[test]
    fn strips_share_the_budget() {
        let of = |n: usize, steps: usize| {
            let [a, b, c] = STRIP_STEP_WEIGHTS;
            ((n * a + b) * steps + c).div_ceil(1024)
        };
        for n in [8, 64, 256] {
            for steps in [0, 1, 50, 4000] {
                assert_eq!(strip_step_work(n, steps), Some(of(n, steps)));
            }
            // the part of the world's step is charged once, not with every step of the strip
            let alone = of(n, 0);
            assert!(alone > 1);
            let (one, fifty) = (of(n, 1) - alone, of(n, 50) - alone);
            assert!((fifty + 1).abs_diff(50 * one) <= 51, "{one} {fifty}");
            assert!(of(n, 50) + 48 * alone < 50 * of(n, 1));
        }
        assert_eq!(strip_step_work(256, usize::MAX / 100), None);
        let warm = vec![120.0; 64];
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        // C = 0.0005 (3.2 + 3.8) 1e6 = 3500 and Q = 0.0005 (110 + 50) = 0.08, so a step is
        // (0.1 / 64)^2 3500 / 0.8 = 0.010681 s; C / (20 loss) = 17.5 s is longer. A frame of
        // 1/60 s at a pace of 3 holds 4.68 of them, and one may be owed
        let args = BimetalStripArgs {
            pace: 3.0,
            ..strip(&warm)
        };
        assert_eq!(add_bimetal_strip(&mut w, &args), Ok(Some(0)));
        for substeps in [1, 8] {
            assert_eq!(residents_work(&mut w, substeps), Some(of(64, 5)));
        }
        // 0.18 s of the world hold 50.56 steps
        let dt = Fix128::from_ratio(18, 100);
        assert_eq!(residents_work_in(&mut w, 8, Some(dt)), Some(of(64, 50)));
        // a second holds 280.87 steps
        let second = Fix128::ONE;
        assert_eq!(
            residents_work_in(&mut w, 8, Some(second)),
            Some(of(64, 280))
        );
        let before = w.snapshot_world();
        // 60 s are 16,852 steps; 6000 s are more than a strip takes in a step of the world
        for (seconds, work) in [(60, Some(of(64, 16_852))), (6000, None)] {
            let refusal = step_world(&mut w, Fix128::from_int(seconds)).expect_err("too long");
            assert!(refusal.unchanged);
            let StepStop::Work(said) = refusal.error else {
                panic!("{}", refusal.error);
            };
            assert_eq!(said, work);
            assert_eq!(w.snapshot_world(), before);
        }
        assert!(of(64, 16_852) > RESIDENT_MAX_WORK);
        assert!(step_world(&mut w, second).is_ok());
        assert_eq!(strip_state(&w, 0).expect("the strip")[2], 280.0);
        // a strip whose clock runs too fast for the budget isn't added
        let fast = BimetalStripArgs { pace: 1e5, ..args };
        assert_eq!(add_bimetal_strip(&mut w, &fast), Ok(None));
        assert_eq!(add_bimetal_strip(&mut w, &args), Ok(Some(1)));
        assert_eq!(residents_work(&mut w, 8), Some(2 * of(64, 5)));
    }

    /// A bad number, a list of a wrong length and an index of something else change nothing.
    #[test]
    fn a_strip_with_a_bad_number_or_list_is_refused() {
        let warm = vec![120.0; 64];
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        let before = w.snapshot_world();
        let good = strip(&warm);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.0e19, -1.0e6] {
            let mut tried = [good; 18];
            for (k, a) in tried.iter_mut().enumerate().take(10) {
                a.layers[k / 5][k % 5] = bad;
            }
            tried[10].length = bad;
            tried[11].loss = bad;
            tried[12].bonded_at = bad;
            tried[13].air = bad;
            tried[14].pace = bad;
            tried[15].ends[0] = Some(bad);
            tried[16].ends[1] = Some(bad);
            let mut one = warm.clone();
            one[33] = bad;
            tried[17].temperatures = &one;
            for (k, a) in tried.iter().enumerate() {
                assert_eq!(add_bimetal_strip(&mut w, a), Ok(None), "{k}: {bad}");
            }
            // a number the coil can hold is refused by the bend it gives
            let coiled = BimetalStripArgs { coil: bad, ..good };
            let answer = if bad == -1.0e6 {
                Err(BimetalStripError::Bent)
            } else {
                Ok(None)
            };
            assert_eq!(add_bimetal_strip(&mut w, &coiled), answer, "coil: {bad}");
        }
        for len in [0, 7, 257] {
            let list = vec![120.0; len];
            assert_eq!(add_bimetal_strip(&mut w, &strip(&list)), Ok(None), "{len}");
        }
        assert_eq!(w.snapshot_world(), before);

        assert_eq!(add_bimetal_strip(&mut w, &good), Ok(Some(0)));
        let before = w.snapshot_world();
        for bad in [f64::NAN, f64::INFINITY, 1.0e19] {
            for k in 0..3 {
                let mut n = [0.0, 0.1, 1.0];
                n[k] = bad;
                assert_eq!(
                    warm_strip(&mut w, 0, n[0], n[1], n[2]),
                    Some(Err(StripWarmError::Range)),
                    "{k}: {bad}"
                );
            }
            assert_eq!(
                set_strip_air(&mut w, 0, bad),
                Some(Err(StripWarmError::Range))
            );
        }
        assert_eq!(
            set_strip_air(&mut w, 0, 1020.5),
            Some(Err(StripWarmError::Limit))
        );
        assert_eq!(warm_strip(&mut w, 1, 0.0, 0.1, 1.0), None);
        assert_eq!(set_strip_air(&mut w, 1, 0.0), None);
        assert!(strip_shape(&w, 1).is_none() && strip_temperature(&w, 1).is_none());
        assert!(strip_state(&w, 1).is_none());
        assert_eq!(w.snapshot_world(), before);
        assert_eq!(strip_temperature(&w, 0).map(|t| t.len()), Some(64));
        assert_eq!(strip_shape(&w, 0).map(|s| s.len()), Some(3 * 65));
        assert_eq!(set_strip_air(&mut w, 0, 1020.0), Some(Ok(())));
        assert_ne!(w.snapshot_world(), before, "the air is state");
    }

    /// Golden, changed on purpose only, together with its twin in `tests/js/bindings.test.mjs`
    /// (the strips' digest): a coil held at one end, a straight strip that cools and a ball in the
    /// page's own world, warmed by hand and with new air, 90 steps.
    #[test]
    fn the_strips_end_on_the_pinned_digest() {
        // as `new WasmPhysicsWorld()` makes it
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        w.add_body(RigidBody::new_dynamic(
            Vec3Fix::from_int(0, 5, 0),
            Fix128::from_int(2),
        ));
        let mixed: Vec<f64> = (0..160).map(|i| f64::from((i * 7 + 3) % 9 * 4)).collect();
        let layer = |expansion: f64| [0.0001220703125, 1.25e11, expansion, 64.0, 3.5e6];
        let coil = BimetalStripArgs {
            layers: [layer(1.9073486328125e-6), layer(1.9073486328125e-5)],
            length: 0.3125,
            coil: 64.0,
            loss: 12.5,
            bonded_at: 16.0,
            air: 20.0,
            pace: 2.5,
            ends: [Some(90.0), None],
            temperatures: &mixed,
        };
        assert_eq!(add_bimetal_strip(&mut w, &coil), Ok(Some(0)));
        let warm = vec![150.0; 64];
        let straight = BimetalStripArgs {
            pace: 3.25,
            ..strip(&warm)
        };
        assert_eq!(add_bimetal_strip(&mut w, &straight), Ok(Some(1)));
        for step in 0..90 {
            match step {
                20 => assert_eq!(warm_strip(&mut w, 0, 0.125, 0.1875, 500.0), Some(Ok(()))),
                50 => assert_eq!(set_strip_air(&mut w, 1, -40.0), Some(Ok(()))),
                _ => {}
            }
            assert!(step_world(&mut w, frame()).is_ok());
        }
        for (index, pace) in [(0, 2.5), (1, 3.25)] {
            let [time, owed, steps, ends, air, hand] = strip_state(&w, index).expect("a strip");
            let world = (frame() * Fix128::from_int(90)).to_f64();
            assert!((time + owed - pace * world).abs() < 1e-12, "{time}, {owed}");
            assert!(steps > 60.0 && air != 0.0);
            assert_eq!(ends != 0.0, index == 0);
            assert_eq!(hand != 0.0, index == 0);
        }
        let hex: String = w
            .state_digest()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            hex,
            "0aca36ac1d5a2fd8dc01c99a7f8a44131a42fc100567d57cdb185767d757fcd0"
        );
    }

    /// A land of `nx` cells along x with small bumps, its lowest x open, 1000 years in a step and
    /// in a second of the world.
    fn river_land(cells: [usize; 2], heights: &[f64]) -> RiverLandArgs<'_> {
        RiverLandArgs {
            cells,
            cell: 100.0,
            erodibility: 7.0e-4,
            area_exponent: 0.4,
            creep: 0.01,
            uplift: 0.001,
            years_per_step: 1000.0,
            pace: 1000.0,
            open: [true, false, false, false],
            sea: 0.0,
            heights,
        }
    }

    /// The work of a land: every cell in every step and once more, every step, and one for the
    /// world's step.
    #[test]
    fn lands_share_the_budget() {
        let of = |n: usize, steps: usize| {
            let [a, b, c] = RIVER_STEP_WEIGHTS;
            (n * a * (steps + 1) + b * steps + c).div_ceil(1024)
        };
        for n in [4, 64, 4096] {
            for steps in [0, 1, 50, 4000] {
                assert_eq!(river_step_work(n, steps), Some(of(n, steps)));
            }
        }
        assert_eq!(river_step_work(4096, usize::MAX / 100), None);
        assert_eq!(river_step_work(4096, usize::MAX), None);
        let low = vec![1.0; 64];
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        // a frame of 1/60 s holds 4.5 steps, and one may be owed
        let args = RiverLandArgs {
            pace: 270_000.0,
            ..river_land([8, 8], &low)
        };
        assert_eq!(add_river_land(&mut w, &args), Ok(Some(0)));
        for substeps in [1, 8] {
            assert_eq!(residents_work(&mut w, substeps), Some(of(64, 5)));
        }
        // 0.1 s of the world hold just under 27 steps, cut off as they are: 0.1 is a little less
        // than a tenth in fixed point
        let dt = Fix128::from_ratio(1, 10);
        assert_eq!(residents_work_in(&mut w, 8, Some(dt)), Some(of(64, 26)));
        assert_eq!(
            residents_work_in(&mut w, 8, Some(Fix128::ONE)),
            Some(of(64, 270))
        );
        let before = w.snapshot_world();
        // 240 s are 64,800 steps; 6000 s are more than a land takes in a step of the world
        for (seconds, work) in [(240, Some(of(64, 64_800))), (6000, None)] {
            let refusal = step_world(&mut w, Fix128::from_int(seconds)).expect_err("too long");
            assert!(refusal.unchanged);
            let StepStop::Work(said) = refusal.error else {
                panic!("{}", refusal.error);
            };
            assert_eq!(said, work);
            assert_eq!(w.snapshot_world(), before);
        }
        assert!(of(64, 64_800) > RESIDENT_MAX_WORK);
        assert!(step_world(&mut w, dt).is_ok());
        assert_eq!(land_state(&w, 0).expect("the land")[2], 26.0);
        // a land whose clock runs too fast for the budget isn't added
        let fast = RiverLandArgs {
            pace: 1.0e7,
            years_per_step: 1.0,
            ..args
        };
        assert_eq!(add_river_land(&mut w, &fast), Ok(None));
        assert_eq!(add_river_land(&mut w, &args), Ok(Some(1)));
        assert_eq!(residents_work(&mut w, 8), Some(2 * of(64, 5)));
    }

    /// A bad number, a list of a wrong length and an index of something else change nothing.
    #[test]
    fn a_land_with_a_bad_number_or_list_is_refused() {
        let low = vec![1.0; 64];
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        let before = w.snapshot_world();
        let good = river_land([8, 8], &low);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.0e19, -1.0e6] {
            let mut tried = [good; 9];
            tried[0].cell = bad;
            tried[1].erodibility = bad;
            tried[2].area_exponent = bad;
            tried[3].creep = bad;
            tried[4].uplift = bad;
            tried[5].years_per_step = bad;
            tried[6].pace = bad;
            tried[7].sea = bad;
            let mut one = low.clone();
            one[33] = bad;
            tried[8].heights = &one;
            for (k, a) in tried.iter().enumerate() {
                assert_eq!(add_river_land(&mut w, a), Ok(None), "{k}: {bad}");
            }
        }
        for (cells, len) in [
            ([8, 8], 63),
            ([8, 8], 65),
            ([0, 8], 0),
            ([3, 1], 3),
            ([129, 1], 129),
            ([128, 128], 16_384),
            ([usize::MAX, 2], 64),
        ] {
            let list = vec![1.0; len];
            assert_eq!(
                add_river_land(&mut w, &river_land(cells, &list)),
                Ok(None),
                "{cells:?}, {len}"
            );
        }
        let shut = RiverLandArgs {
            open: [false; 4],
            ..good
        };
        assert_eq!(add_river_land(&mut w, &shut), Err(RiverLandError::Shut));
        let loose = RiverLandArgs {
            creep: 1.26,
            ..good
        };
        assert_eq!(add_river_land(&mut w, &loose), Err(RiverLandError::Loose));
        assert_eq!(w.snapshot_world(), before);

        assert_eq!(add_river_land(&mut w, &good), Ok(Some(0)));
        let before = w.snapshot_world();
        for bad in [f64::NAN, f64::INFINITY, 1.0e19] {
            for k in 0..4 {
                let mut n = [400.0, 400.0, 100.0, 1.0];
                n[k] = bad;
                assert_eq!(
                    raise_land(&mut w, 0, [n[0], n[1]], n[2], n[3]),
                    Some(Err(LandChangeError::Range)),
                    "{k}: {bad}"
                );
            }
            for change in [set_land_uplift, set_land_sea] {
                assert_eq!(change(&mut w, 0, bad), Some(Err(LandChangeError::Range)));
            }
        }
        for change in [set_land_uplift, set_land_sea] {
            assert_eq!(change(&mut w, 0, 1.0e6), Some(Err(LandChangeError::Limit)));
            assert_eq!(change(&mut w, 1, 0.0), None);
        }
        assert_eq!(raise_land(&mut w, 1, [400.0; 2], 100.0, 1.0), None);
        assert!(land_heights(&w, 1).is_none() && land_water(&w, 1).is_none());
        assert!(land_area(&w, 1).is_none() && land_state(&w, 1).is_none());
        assert_eq!(w.snapshot_world(), before);
        assert_eq!(land_heights(&w, 0), Some(low));
        assert_eq!(land_area(&w, 0).map(|a| a.len()), Some(64));
        for change in [set_land_uplift, set_land_sea] {
            let before = w.snapshot_world();
            assert_eq!(change(&mut w, 0, 0.05), Some(Ok(())));
            assert_ne!(w.snapshot_world(), before, "uplift and sea are state");
        }
    }

    /// Golden, changed on purpose only, together with its twin in `tests/js/bindings.test.mjs`
    /// (the lands' digest): two lands and a ball in the page's own world, one dug by hand and left
    /// by its sea, the other lifted faster, 90 steps.
    #[test]
    fn the_lands_end_on_the_pinned_digest() {
        // as `new WasmPhysicsWorld()` makes it
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        w.add_body(RigidBody::new_dynamic(
            Vec3Fix::from_int(0, 5, 0),
            Fix128::from_int(2),
        ));
        let bumps = |n: i32| -> Vec<f64> {
            (0..n)
                .map(|i| f64::from((i * i * 37 + i * 11) % 97) / 4.0)
                .collect()
        };
        let (wide, small) = (bumps(384), bumps(30));
        let first = RiverLandArgs {
            cells: [24, 16],
            cell: 128.0,
            erodibility: 0.0009765625,
            area_exponent: 0.5,
            creep: 0.25,
            uplift: 0.0009765625,
            years_per_step: 1024.0,
            pace: 40_000.0,
            open: [true, false, false, true],
            sea: 3.5,
            heights: &wide,
        };
        assert_eq!(add_river_land(&mut w, &first), Ok(Some(0)));
        let second = RiverLandArgs {
            cells: [6, 5],
            area_exponent: 0.4,
            years_per_step: 500.0,
            open: [true; 4],
            sea: -2.0,
            heights: &small,
            ..first
        };
        assert_eq!(add_river_land(&mut w, &second), Ok(Some(1)));
        for step in 0..90 {
            match step {
                20 => assert_eq!(
                    raise_land(&mut w, 0, [1500.0, 1000.0], 400.0, -30.0),
                    Some(Ok(()))
                ),
                40 => assert_eq!(set_land_uplift(&mut w, 1, 0.015625), Some(Ok(()))),
                60 => assert_eq!(set_land_sea(&mut w, 0, -10.0), Some(Ok(()))),
                _ => {}
            }
            assert!(step_world(&mut w, frame()).is_ok());
        }
        for index in [0, 1] {
            let [years, owed, steps, start, uplift, rivers, creep, hand] =
                land_state(&w, index).expect("a land");
            let world = (frame() * Fix128::from_int(90)).to_f64();
            assert!(
                (years + owed - 40_000.0 * world).abs() < 1e-9,
                "{years}, {owed}"
            );
            assert!(steps > 50.0 && uplift > 0.0 && rivers > 0.0 && creep > 0.0);
            assert_eq!(hand != 0.0, index == 0);
            // every part is a sum in fixed point, read here in double precision
            let now: f64 = land_heights(&w, index).expect("a land").iter().sum();
            let told = start + uplift - rivers - creep + hand;
            assert!((now - told).abs() < 1e-8, "{now}, {told}");
        }
        let hex: String = w
            .state_digest()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            hex,
            "b6463d7296429c889d019032e55725ef300283d6e13b49a374e3c99bbe961029"
        );
    }

    /// A block whose upper face is 2 m high at the world's middle.
    const SPLIT_BLOCK: SplitBlockArgs = SplitBlockArgs {
        top: [0.0, 2.0, 0.0],
        arm: 0.01,
        width: 0.005,
        height: 0.3,
        notch: 0.008_325,
        notch_depth: 0.015,
        cut: 0.19,
        stiffness: 1.82e9,
        toughness: 380.0,
        density: 1190.0,
        strength: 1.6e8,
        friction: 0.24,
    };
    /// Mass (kg) and radius (m) of its ball.
    const SPLIT_BALL: (f64, f64) = (0.2082, 0.0185);

    /// A world as `new WasmPhysicsWorld()` makes it, with a block and a ball `down` under its top
    /// and `across` beside the middle that is not listed yet.
    fn split_world(substeps: usize, down: f64, across: f64) -> (PhysicsWorld, usize) {
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        let fix = Fix128::from_f64;
        w.config.gravity = Vec3Fix::new(Fix128::ZERO, fix(-9.81), Fix128::ZERO);
        assert!(set_substeps(&mut w, substeps));
        assert_eq!(add_split_block(&mut w, &SPLIT_BLOCK), Ok(Some(0)));
        let place = Vec3Fix::new(fix(across), fix(2.0 - down), Fix128::ZERO);
        let ball = w.add_body(RigidBody::new_dynamic(place, fix(SPLIT_BALL.0)));
        assert!(set_collision_radius(&mut w, ball, SPLIT_BALL.1));
        (w, ball)
    }

    /// The height a ball is let go at to touch with `speed`, as a depth.
    fn split_start(speed: f64) -> f64 {
        let notch = SPLIT_BLOCK.notch;
        -(SPLIT_BALL.1 * SPLIT_BALL.1 - notch * notch).sqrt() - speed * speed / (2.0 * 9.81)
    }

    /// A block costs its searches and the contacts read off, whether it has a ball or not.
    #[test]
    fn a_split_block_is_charged_and_refused_past_the_work() {
        // oracle: 70 n + 400 searches and 65 n + 90 contacts read off, each at its weight
        let charge = |n: usize| (50_494 * (70 * n + 400) + 4656 * (65 * n + 90)).div_ceil(1024);
        assert!(charge(8) <= RESIDENT_MAX_WORK && 2 * charge(8) > RESIDENT_MAX_WORK);
        let (mut w, ball) = split_world(8, split_start(1.7), 0.0);
        assert_eq!(residents_work(&mut w, 8), Some(charge(8)));
        assert_eq!(list_split_ball(&mut w, 0, ball), Some(Ok(())));
        assert_eq!(residents_work(&mut w, 8), Some(charge(8)));
        assert_eq!(residents_work(&mut w, 4), Some(charge(4)));
        let before = w.snapshot_world();
        assert_eq!(add_split_block(&mut w, &SPLIT_BLOCK), Ok(None));
        assert_eq!(w.snapshot_world(), before);
    }

    /// At 8 substeps a block leaves 15,424 units. A pull, a drag medium and a tube of gas beside it fit
    /// to the last of them, and with one unit more the last to come is refused, whichever that is.
    #[test]
    fn a_split_block_and_others_fit_to_the_last_unit() {
        // oracle: 5 a pair and substep, 9 a body and 9 more a substep, 361 and 65 a cell in one gas step
        let charge = |gas: usize, pulls: usize, dragged: usize| {
            let tube = if gas > 0 { 361 + 65 * gas } else { 0 };
            50_112 + tube + 8 * (5 * pulls + 9 * (dragged + 1))
        };
        let cases = [
            (0, 4, 211, 65_536),
            (15, 3, 193, 65_536),
            (8, 9, 196, 65_537),
            (0, 6, 210, 65_544),
        ];
        for (gas, pulls, dragged, sum) in cases {
            assert_eq!(charge(gas, pulls, dragged), sum);
            for block_last in [false, true] {
                let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
                let at = |x: usize, y: i64| {
                    Vec3Fix::new(
                        Fix128::from_int(x as i64),
                        Fix128::from_int(y),
                        Fix128::ZERO,
                    )
                };
                // one free body, drawn by `pulls` fixed ones
                for i in 0..pulls {
                    w.add_body(RigidBody::new_static(at(i, 50)));
                }
                for i in 0..dragged {
                    w.add_body(RigidBody::new_dynamic(at(i, 20), Fix128::ONE));
                }
                let pulled: Vec<u32> = (0..=pulls as u32).collect();
                let mut masses = vec![1.0; pulls];
                masses.push(0.0);
                let others: Vec<u32> = (0..dragged).map(|i| (pulls + i) as u32).collect();
                let nbody = NBodyArgs {
                    bodies: &pulled,
                    fixed_masses: &masses,
                    g: 1.0,
                    softening: 0.5,
                };
                let medium = DragMediumArgs {
                    mass: 1000.0,
                    velocity: [0.0; 3],
                    bodies: &others,
                    coefficients: &vec![0.001; dragged],
                };
                if !block_last {
                    assert_eq!(add_split_block(&mut w, &SPLIT_BLOCK), Ok(Some(0)));
                }
                assert!(add_nbody(&mut w, &nbody).is_some());
                if gas > 0 {
                    assert!(tube_at_rest(&mut w, gas, 1.0, 1.0).is_some());
                }
                if block_last {
                    assert!(add_drag_medium(&mut w, &medium).is_some());
                }
                let before = (w.snapshot_world(), w.state_digest());
                let taken = if block_last {
                    add_split_block(&mut w, &SPLIT_BLOCK).expect("a block that can be")
                } else {
                    add_drag_medium(&mut w, &medium)
                };
                let what = (gas, pulls, dragged, block_last);
                assert_eq!(taken.is_some(), sum == 65_536, "{what:?}");
                if taken.is_some() {
                    assert_eq!(residents_work(&mut w, 8), Some(sum), "{what:?}");
                } else {
                    assert_eq!((w.snapshot_world(), w.state_digest()), before, "{what:?}");
                }
            }
        }
    }

    /// The work is measured up to 8 substeps: 9 are refused with a block there, and a block with 9
    /// there, by name and with nothing changed. A world without a block takes 9.
    #[test]
    fn a_split_block_takes_no_more_substeps_than_measured() {
        let same = |w: &mut PhysicsWorld, call: &mut dyn FnMut(&mut PhysicsWorld)| {
            let before = (w.snapshot_world(), w.state_digest(), w.config.substeps);
            call(w);
            assert_eq!(
                (w.snapshot_world(), w.state_digest(), w.config.substeps),
                before
            );
        };
        let (mut w, ball) = split_world(8, split_start(1.7), 0.0);
        for listed in [false, true] {
            if listed {
                assert_eq!(list_split_ball(&mut w, 0, ball), Some(Ok(())));
            }
            for n in [9, 10, 64, usize::MAX] {
                same(&mut w, &mut |w| assert!(!set_substeps(w, n), "{n}"));
                assert!(split_past_measured(&w, n));
            }
        }
        for n in [4, 7, 8] {
            assert!(!split_past_measured(&w, n));
            assert!(set_substeps(&mut w, n), "{n}");
        }
        let mut nine = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        assert!(set_substeps(&mut nine, 9) && !split_past_measured(&nine, 9));
        same(&mut nine, &mut |w| {
            assert_eq!(
                add_split_block(w, &SPLIT_BLOCK),
                Err(SplitAddError::Substeps)
            );
        });
        assert_eq!(SplitAddError::Substeps.word(), "substeps");
        assert!(SplitAddError::Substeps
            .to_string()
            .contains("measured up to 8"));
        assert!(set_substeps(&mut nine, 8));
        assert_eq!(add_split_block(&mut nine, &SPLIT_BLOCK), Ok(Some(0)));
    }

    /// A bad number is refused without a word, a block that can't work with one, and nothing changes.
    #[test]
    fn a_split_block_with_a_bad_number_is_refused() {
        type Change = fn(&mut SplitBlockArgs, f64);
        let changes: [Change; 14] = [
            |a, v| a.top[0] = v,
            |a, v| a.top[1] = v,
            |a, v| a.top[2] = v,
            |a, v| a.arm = v,
            |a, v| a.width = v,
            |a, v| a.height = v,
            |a, v| a.notch = v,
            |a, v| a.notch_depth = v,
            |a, v| a.cut = v,
            |a, v| a.stiffness = v,
            |a, v| a.toughness = v,
            |a, v| a.density = v,
            |a, v| a.strength = v,
            |a, v| a.friction = v,
        ];
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        let before = w.snapshot_world();
        for (k, change) in changes.iter().enumerate() {
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.0e19, -1.0e19] {
                let mut a = SPLIT_BLOCK;
                change(&mut a, bad);
                assert_eq!(add_split_block(&mut w, &a), Ok(None), "{k}: {bad}");
            }
        }
        for (cut, strength, why) in [
            (0.285, 1.6e8, SplitBlockError::Through),
            (0.06, 1.6e8, SplitBlockError::Short),
            (0.19, 1.0e7, SplitBlockError::Weak),
        ] {
            let a = SplitBlockArgs {
                cut,
                strength,
                ..SPLIT_BLOCK
            };
            assert_eq!(add_split_block(&mut w, &a), Err(SplitAddError::Block(why)));
        }
        assert_eq!(w.snapshot_world(), before);
        // no block there
        assert_eq!(split_block_state(&w, 0), None);
        assert_eq!(split_block_bend(&w, 0), None);
        assert_eq!(split_block_searches(&w, 0), None);
        assert_eq!(split_ball(&w, 0), None);
        assert_eq!(list_split_ball(&mut w, 0, 0), None);
        assert!(!unlist_split_ball(&mut w, 0, 0));
    }

    /// A ball that can't go on the list leaves the world as it was, and so does one in a world that
    /// slows every motion down.
    #[test]
    fn a_ball_that_a_split_block_does_not_take_is_refused_by_name() {
        let (mut w, ball) = split_world(8, 0.15, 0.0);
        let still = w.add_body(RigidBody::new_static(Vec3Fix::from_int(0, 9, 0)));
        let before = w.snapshot_world();
        let deep = SplitListError::Block(SplitBlockError::Deep);
        assert_eq!(list_split_ball(&mut w, 0, ball), Some(Err(deep)));
        assert_eq!(deep.word(), "deep");
        let far = SplitListError::Block(SplitBlockError::Place);
        assert_eq!(far.word(), "range");
        for body in [still, still + 1, usize::MAX] {
            assert_eq!(list_split_ball(&mut w, 0, body), None);
        }
        assert_eq!(list_split_ball(&mut w, 1, ball), None);
        assert_eq!(w.snapshot_world(), before);
        let damped = SplitListError::Damping;
        assert_eq!(damped.word(), "damping");
        assert!(damped.to_string().contains("`new`"));
        let little = Fix128::from_ratio(1, 1 << 40);
        for (world, own, taken) in [
            (little, Fix128::ZERO, false),
            (Fix128::ZERO, little, false),
            (Fix128::ZERO, Fix128::ZERO, true),
            // together they are none
            (little, -little, true),
        ] {
            let (mut slow, ball) = split_world(8, split_start(1.7), 0.0);
            slow.config.damping_rate = world;
            slow.bodies[ball].linear_damping_rate = own;
            let before = slow.snapshot_world();
            let said = list_split_ball(&mut slow, 0, ball);
            assert_eq!(said, Some(if taken { Ok(()) } else { Err(damped) }));
            assert_eq!(slow.snapshot_world() == before, !taken);
        }
    }

    /// Damping that begins once the ball is on the list: in the air it only makes the ball touch
    /// slower, as any push there does, and from the first touch on it marks the drop as pushed.
    #[test]
    fn damping_that_begins_later_marks_the_drop() {
        for touching in [false, true] {
            let (mut w, ball) = split_world(8, split_start(1.7), 0.0);
            assert_eq!(list_split_ball(&mut w, 0, ball), Some(Ok(())));
            let at = |w: &PhysicsWorld| split_ball(w, 0).map(|b| b.at);
            for _ in 0..if touching { 14 } else { 1 } {
                assert!(step_world(&mut w, frame()).is_ok());
            }
            assert_eq!(at(&w), Some(if touching { "in" } else { "free" }));
            w.config.damping_rate = -Fix128::from_ratio(99, 100).ln() * Fix128::from_int(60);
            let mut before_touch = 0;
            for _ in 0..60 {
                assert!(step_world(&mut w, frame()).is_ok());
                if at(&w) == Some("free") {
                    assert_eq!(split_ball(&w, 0).and_then(|b| b.outside), None);
                    before_touch += 1;
                }
            }
            assert_eq!(before_touch > 5, !touching, "{before_touch}");
            let seen = split_ball(&w, 0).expect("the ball");
            assert_eq!((seen.outside, seen.compared), (Some("pushed"), false));
        }
    }

    /// A world that is full with the block alone takes its ball and every step of the drop, and
    /// reading how the arms are bent leaves the world as it is.
    #[test]
    fn a_ball_that_comes_later_costs_nothing_more() {
        let (mut w, ball) = split_world(8, split_start(1.7), 0.0);
        // attractions that leave less than a pair's work
        let left = RESIDENT_MAX_WORK - residents_work(&mut w, 8).expect("the block's work");
        let mut pairs = left / (8 * NBODY_PAIR_WORK);
        assert!(pairs > 1);
        while pairs > 0 {
            let n = (2..).take_while(|n| n * (n - 1) / 2 <= pairs).last();
            let n = n.expect("a pair at least");
            let ids: Vec<u32> = (0..n)
                .map(|k| {
                    let far = Vec3Fix::from_int(1000 + 10 * k as i64, 0, 10 * pairs as i64);
                    w.add_body(RigidBody::new_dynamic(far, Fix128::ONE)) as u32
                })
                .collect();
            let args = NBodyArgs {
                bodies: &ids,
                fixed_masses: &vec![0.0; n],
                g: 1.0,
                softening: 0.5,
            };
            assert!(add_nbody(&mut w, &args).is_some());
            pairs -= n * (n - 1) / 2;
        }
        let full = residents_work(&mut w, 8).expect("the work of all");
        assert!(RESIDENT_MAX_WORK - full < 8 * NBODY_PAIR_WORK);
        assert_eq!(list_split_ball(&mut w, 0, ball), Some(Ok(())));
        let mut bent = 0;
        for _ in 0..60 {
            assert!(step_world(&mut w, frame()).is_ok());
            assert_eq!(residents_work(&mut w, 8), Some(full));
            let digest = w.state_digest();
            bent += u32::from(split_block_bend(&w, 0).is_some());
            assert_eq!(w.state_digest(), digest);
        }
        assert!(bent > 30, "{bent}");
        assert_eq!(split_ball(&w, 0).map(|b| b.at), Some("held"));
    }

    /// A step that the block refuses is taken back whole, and says which block, which body and why.
    #[test]
    fn a_step_that_a_split_block_refuses_is_taken_back() {
        let (mut w, ball) = split_world(8, split_start(1.7), 0.0);
        assert_eq!(list_split_ball(&mut w, 0, ball), Some(Ok(())));
        for _ in 0..14 {
            assert!(step_world(&mut w, frame()).is_ok());
        }
        assert_eq!(
            split_ball(&w, 0).map(|b| (b.body, b.at)),
            Some((ball, "in"))
        );
        let down = w.config.gravity;
        w.config.gravity.x = Fix128::ONE;
        let before = w.snapshot_world();
        for _ in 0..2 {
            let refusal = step_world(&mut w, frame()).expect_err("gravity at a slant");
            assert!(refusal.unchanged && refusal.film.is_none());
            let stop = refusal.split.expect("the block refused");
            assert_eq!((stop.index, stop.body), (0, ball));
            assert_eq!(stop.refusal.reason.word(), "gravity");
            assert_eq!(w.snapshot_world(), before);
            assert!(w.fault().is_none());
        }
        w.config.gravity = down;
        assert!(step_world(&mut w, frame()).is_ok());
        assert_eq!(split_ball(&w, 0).and_then(|b| b.outside), None);
    }

    /// Golden, changed on purpose only, together with its twin in `tests/js/bindings.test.mjs`
    /// (the split block's digest): a ball that is thrown into a block with 1.7 m/s, and one that
    /// falls by, 60 steps.
    #[test]
    fn a_split_block_ends_on_the_pinned_digest() {
        let (mut w, ball) = split_world(8, split_start(1.7), 0.0);
        assert_eq!(list_split_ball(&mut w, 0, ball), Some(Ok(())));
        w.add_body(RigidBody::new_dynamic(
            Vec3Fix::from_int(1, 5, 0),
            Fix128::from_int(2),
        ));
        for _ in 0..60 {
            assert!(step_world(&mut w, frame()).is_ok());
        }
        let seen = split_ball(&w, 0).expect("the ball");
        assert_eq!((seen.at, seen.outside, seen.compared), ("held", None, true));
        let [tip, ..] = split_block_state(&w, 0).expect("the block");
        // the same step in a separate program in double precision
        assert!((tip - 0.241_298_213_9).abs() < 1.0e-9, "{tip}");
        let hex: String = w
            .state_digest()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            hex,
            "86afa59e310b2dcf70ca38810db8c606e1bc5be41ee08aea2161e3a0e1f8d335"
        );
    }

    /// `n³` atoms at rest on a cubic lattice, 1.25 apart, in their own units times `diameter`.
    fn calm_atoms(w: &mut PhysicsWorld, n: usize, diameter: f64, speed: f64) -> Option<usize> {
        let at = |c: usize| (c as f64 + 0.5) * 1.25 * diameter;
        let positions: Vec<f64> = (0..n * n * n)
            .flat_map(|k| [at(k % n), at(k / n % n), at(k / (n * n))])
            .collect();
        let args = AtomBoxArgs {
            diameter,
            speed,
            sides: [n as f64 * 1.25 * diameter; 3],
            positions: &positions,
            velocities: &vec![0.0; positions.len()],
        };
        add_atom_box(w, &args)
    }

    /// The work of a step: 27 atoms have 351 pairs, all may lie inside the cutoff, 125 have 7,750
    /// and at most 3,000 of them do. A box of 6.25 diameters has 3 cells a side.
    #[test]
    fn boxes_of_atoms_share_the_budget() {
        let of = |n: usize, near: usize, looked_at: usize, cells: usize| {
            let [a, b, c, d] = ATOM_STEP_WEIGHTS;
            (n * a + near * b + looked_at * c + cells * d).div_ceil(1024)
        };
        assert_eq!(atom_step_work(27, 8), Some(of(27, 351, 351, 8)));
        assert_eq!(atom_step_work(125, 27), Some(of(125, 3_000, 7_750, 27)));
        // two atoms in a large box: nearly all of the work is its cells
        assert_eq!(atom_step_work(2, 4096), Some(of(2, 1, 1, 4096)));
        assert!(of(2, 1, 1, 4096) > 2 * of(2, 1, 1, 8));
        let step = of(27, 351, 351, 8);
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        // a step of 1/128 s, so 2 whole ones in a frame of 1/60 s and one that may be owed
        assert_eq!(calm_atoms(&mut w, 3, 1.0, 1.0), Some(0));
        for substeps in [1, 8] {
            assert_eq!(residents_work(&mut w, substeps), Some(3 * step));
        }
        let steps = |n: usize| Fix128::from_ratio(n as i64, 128);
        assert_eq!(residents_work_in(&mut w, 8, Some(steps(5))), Some(5 * step));
        // what is over the budget is refused before the world is touched
        let most = RESIDENT_MAX_WORK / step;
        let before = w.snapshot_world();
        let refusal = step_world(&mut w, steps(most + 1)).expect_err("too long");
        assert!(refusal.unchanged && matches!(refusal.error, StepStop::Work(Some(_))));
        assert_eq!(w.snapshot_world(), before);
        assert!(step_world(&mut w, steps(most)).is_ok());
        assert_eq!(atom_state(&w, 0).expect("the atoms").0[2], most as f64);
        // the same atoms on a clock 64 times as fast take 137 steps a frame
        assert_eq!(calm_atoms(&mut w, 3, 1.0, 64.0), None);
        assert!(137 * step > RESIDENT_MAX_WORK);
        assert_eq!(calm_atoms(&mut w, 3, 1.0, 1.0), Some(1));
        assert_eq!(residents_work(&mut w, 8), Some(6 * step));
        // atoms that have stopped are no work
        let mut state = w.participant_state(1).expect("the second box");
        assert_eq!(state[84..88], [0; 4]);
        state[84] = 1;
        w.with_participant_mut::<AtomBoxParticipant, _>(1, |a| {
            crate::world_participant::Participant::read_state(a, &state);
            assert_eq!(a.stopped(), Some(crate::atom_box::AtomStop::Drift));
        })
        .expect("the second box");
        assert_eq!(residents_work(&mut w, 8), Some(3 * step));
    }

    /// A bad number, a list of a wrong length and an index of something else change nothing.
    #[test]
    fn atoms_with_a_bad_number_or_list_are_refused() {
        let good = [1.0, 1.0, 1.0, 2.5, 1.0, 1.0, 1.0, 2.5, 1.5];
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        let before = w.snapshot_world();
        let add = |w: &mut PhysicsWorld, n: [f64; 5], x: &[f64], v: &[f64]| {
            let args = AtomBoxArgs {
                diameter: n[0],
                speed: n[1],
                sides: [n[2], n[3], n[4]],
                positions: x,
                velocities: v,
            };
            add_atom_box(w, &args)
        };
        let numbers = [1.0, 1.0, 4.0, 4.0, 4.0];
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.0e19, -1.0] {
            for k in 0..5 {
                let mut n = numbers;
                n[k] = bad;
                assert_eq!(add(&mut w, n, &good, &[0.0; 9]), None, "{k}: {bad}");
            }
            for k in 0..9 {
                let mut x = good;
                x[k] = bad;
                assert_eq!(add(&mut w, numbers, &x, &[0.0; 9]), None, "{k}: {bad}");
                let mut v = [0.0; 9];
                v[k] = bad;
                let slow = bad == -1.0;
                assert_eq!(
                    add(&mut w, numbers, &good, &v).is_none(),
                    !slow,
                    "{k}: {bad}"
                );
                if slow {
                    w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
                }
            }
        }
        for (x, v) in [(9, 8), (8, 9), (8, 8), (7, 7), (3, 3), (0, 0)] {
            assert_eq!(add(&mut w, numbers, &good[..x], &[0.0; 9][..v]), None);
        }
        let many = 3 * (ATOM_BOX_MAX_ATOMS + 1);
        assert_eq!(
            add(&mut w, numbers, &vec![1.0; many], &vec![0.0; many]),
            None
        );
        assert_eq!(w.snapshot_world(), before);
        assert_eq!(add(&mut w, numbers, &good, &[0.5; 9]), Some(0));
        for bad in [f64::NAN, f64::INFINITY, -0.5, 2.5, 1.0e19] {
            assert_eq!(heat_atoms(&mut w, 0, bad), Some(Err(AtomHeatError::Factor)));
        }
        assert_eq!(heat_atoms(&mut w, 1, 1.0), None);
        assert_eq!((atom_positions(&w, 1), atom_state(&w, 1)), (None, None));
        assert_eq!(atom_positions(&w, 0), Some(good.to_vec()));
    }

    /// Golden, changed on purpose only, together with its twin in `tests/js/bindings.test.mjs`
    /// (the atoms' digest): 27 atoms in a box, a flat sheet of 9 and a ball in the page's own
    /// world, heated, cooled and held, 90 steps.
    #[test]
    fn the_atoms_end_on_the_pinned_digest() {
        // as `new WasmPhysicsWorld()` makes it
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        w.add_body(RigidBody::new_dynamic(
            Vec3Fix::from_int(0, 5, 0),
            Fix128::from_int(2),
        ));
        // speeds in eighths, each up to a half
        let v = |k: usize| ((k * 7 + 3) % 9) as f64 / 8.0 - 0.5;
        let cube: Vec<f64> = (0..27)
            .flat_map(|k| [k % 3, k / 3 % 3, k / 9].map(|c| 0.25 + 0.75 * c as f64))
            .collect();
        let sheet: Vec<f64> = (0..9)
            .flat_map(|k| {
                [
                    0.5 + 1.25 * (k % 3) as f64,
                    0.5 + 1.25 * (k / 3) as f64,
                    2.0,
                ]
            })
            .collect();
        let cube_speeds: Vec<f64> = (0..81).map(v).collect();
        let sheet_speeds: Vec<f64> = (0..27)
            .map(|k| if k % 3 == 2 { 0.0 } else { 2.0 * v(k) })
            .collect();
        let boxes = [
            (0.5, 0.75, [2.25; 3], &cube, &cube_speeds),
            (1.0, 1.0, [3.75, 4.0, 4.5], &sheet, &sheet_speeds),
        ];
        for (index, (diameter, speed, sides, positions, velocities)) in
            boxes.into_iter().enumerate()
        {
            let args = AtomBoxArgs {
                diameter,
                speed,
                sides,
                positions,
                velocities,
            };
            assert_eq!(add_atom_box(&mut w, &args), Some(index));
            // binary numbers, so they come back as they went in
            assert_eq!(atom_positions(&w, index).as_ref(), Some(positions));
        }
        for step in 0..90 {
            match step {
                20 => assert_eq!(heat_atoms(&mut w, 0, 1.5), Some(Ok(()))),
                50 => assert_eq!(heat_atoms(&mut w, 1, 0.25), Some(Ok(()))),
                _ => {}
            }
            assert!(step_world(&mut w, frame()).is_ok());
        }
        for index in [0, 1] {
            let ([time, owed, steps, kinetic, _, temperature, heat], stop) =
                atom_state(&w, index).expect("a box");
            let world = (frame() * Fix128::from_int(90)).to_f64();
            assert!((time + owed - world).abs() < 1e-15, "{time} and {owed}");
            assert!(steps > 180.0 && kinetic > 0.0 && temperature > 0.0);
            assert_eq!((heat > 0.0, stop), (index == 0, None), "{heat}");
        }
        let hex: String = w
            .state_digest()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            hex,
            "c585c2f8674d29ee959550d2c32fec028552d9ca16208d3d3b16a7ff5b7b6828"
        );
    }

    /// Golden, changed on purpose only, together with its twin in `tests/js/bindings.test.mjs`
    /// (the pipes' digest): two tubes and a ball in the page's own world, four heat pulses, 90
    /// steps.
    #[test]
    fn the_pipes_end_on_the_pinned_digest() {
        // as `new WasmPhysicsWorld()` makes it
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        w.add_body(RigidBody::new_dynamic(
            Vec3Fix::from_int(0, 5, 0),
            Fix128::from_int(2),
        ));
        let pipe = |w: &mut PhysicsWorld,
                    n: usize,
                    numbers: [f64; 3],
                    open,
                    gas: &dyn Fn(f64) -> [f64; 3]| {
            let cells: Vec<[f64; 3]> = (0..n).map(|i| gas((i as f64 + 0.5) / n as f64)).collect();
            let list = |k: usize| cells.iter().map(|c| c[k]).collect::<Vec<f64>>();
            let [cell, speed, gamma] = numbers;
            let args = GasTubeArgs {
                cell,
                speed,
                gamma,
                density: &list(0),
                velocity: &list(1),
                pressure: &list(2),
                open,
            };
            add_gas_tube(w, &args)
        };
        let burst = |x: f64| {
            if x < 0.3 {
                [2.0, 0.5, 4.0]
            } else {
                [1.0, 0.0, 1.0]
            }
        };
        let slope = |x: f64| [1.0 + x, 1.0 - 2.0 * x, 1.0];
        let first = pipe(&mut w, 40, [0.05, 1.0, 1.4], [false, true], &burst);
        let second = pipe(&mut w, 16, [0.1, 2.0, 1.67], [false; 2], &slope);
        assert_eq!((first, second), (Some(0), Some(1)));
        assert_eq!(gas_tube(&w, 2), None, "two tubes only");
        let cells = gas_tube(&w, 1).expect("a tube");
        assert_eq!(cells.len(), 3 * 16);
        for i in 0..16 {
            for (k, start) in slope((i as f64 + 0.5) / 16.0).into_iter().enumerate() {
                // numbers up to 2, through the stored energy and back
                let read = cells[16 * k + i];
                assert!((read - start).abs() < 1e-15, "{k} of {i}: {read}, {start}");
            }
        }
        for step in 0..90 {
            if step % 30 == 20 {
                assert_eq!(heat_gas(&mut w, 0, 25, 40.0), Some(Ok(())));
            }
            if step == 45 {
                assert_eq!(heat_gas(&mut w, 1, 2, 7.5), Some(Ok(())));
            }
            assert!(step_world(&mut w, frame()).is_ok());
        }
        assert_eq!(gas_state(&w, 2), None, "two tubes only");
        for (index, heat) in [(0, 120.0), (1, 7.5)] {
            let ([time, owed, next, steps, second, added], stop) =
                gas_state(&w, index).expect("a tube");
            // both are rounded once from numbers under 2
            let world = (frame() * Fix128::from_int(90)).to_f64();
            assert!((time + owed - world).abs() < 1e-15, "{time} and {owed}");
            assert!((0.0..next).contains(&owed), "{owed} of {next}");
            assert!(steps >= 1.0 && second <= steps, "{second} of {steps}");
            assert_eq!((added, stop), (heat, None));
        }
        let hex: String = w
            .state_digest()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            hex,
            "a95148776f450429380b080882b49ea033b9ff42ee45bd70fd0ffaf0cbea133e"
        );
    }

    /// Golden, changed on purpose only, together with its twin in `tests/js/bindings.test.mjs`
    /// (the harbour's digest): waves from two sources, driven anew every 20 steps, through a slit
    /// in metal into glass, two edges open, 90 steps.
    #[test]
    fn a_harbour_ends_on_the_pinned_digest() {
        let (nx, nz) = (48_usize, 40_usize);
        let cells = |value: f64, rest: f64, pick: fn(usize, usize) -> bool| -> Vec<f64> {
            (0..nx * nz)
                .map(|i| if pick(i % nx, i / nx) { value } else { rest })
                .collect()
        };
        let eps = cells(2.25, 1.0, |x, z| {
            (24..34).contains(&x) && (12..28).contains(&z)
        });
        let sigma = cells(1000.0, 0.0, |x, z| x == 20 && !(16..24).contains(&z));
        let args = WaveFieldArgs {
            nx,
            nz,
            cell: 0.5,
            speed: 60.0,
            open: [true, false],
            eps: &eps,
            sigma: &sigma,
            sources: &[
                12.0, 1.0, 1.0, 39.0, 0.5, 0.125, 30.0, 20.0, 0.0, 5.0, -0.25, 0.15,
            ],
        };
        // as `new WasmPhysicsWorld()` makes it
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        assert_eq!(add_wave_field(&mut w, &args), Some(0));
        for step in 0..90_u32 {
            if step % 20 == 10 {
                let source = usize::from((step / 10) % 4 != 1);
                let amplitude = f64::from(step % 3) / 4.0 - 0.25;
                let period = 0.125 + f64::from(step % 7) / 32.0;
                assert!(drive_wave(&mut w, 0, source, amplitude, period));
            }
            assert!(step_world(&mut w, Fix128::from_f64(1.0 / 60.0)).is_ok());
        }
        // 1/60 as an f64 is a little under it: the 360th step is still owed
        assert_eq!(wave_state(&w, 0).map(|s| s[0]), Some(359.0));
        let hex: String = w
            .state_digest()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            hex,
            "2b451da011d8628308d5f14d8016802b3260ce7a331e978f23c7f8bddde17ba7"
        );
    }

    /// The list a page draws from holds node `(x, z)` at `x + (nx + 1) z`: in a field that is not
    /// square, driven beside its diagonal, every value is that of the lattice's own node.
    #[test]
    fn a_wave_field_is_read_row_by_row_along_x() {
        let (nx, nz) = (30_usize, 24_usize);
        let mut w = PhysicsWorld::new(crate::solver::PhysicsConfig::default());
        let args = WaveFieldArgs {
            nx,
            nz,
            cell: 0.5,
            speed: 60.0,
            open: [false, false],
            eps: &[],
            sigma: &[],
            sources: &[20.0, 5.0, 0.0, 3.0, 1.0, 0.125],
        };
        assert_eq!(add_wave_field(&mut w, &args), Some(0));
        for _ in 0..8 {
            assert!(step_world(&mut w, Fix128::from_f64(1.0 / 60.0)).is_ok());
        }
        let list = wave_field(&w, 0).expect("a wave field");
        assert_eq!(list.len(), (nx + 1) * (nz + 1));
        let node = |x: usize, z: usize| {
            w.participant_as::<WaveFieldParticipant, _>(0, |f| {
                f.grid()
                    .get(crate::maxwell_fdtd::Component::Ez, x, z, 0)
                    .to_f64()
            })
            .expect("a wave field")
        };
        let (mut moved, mut told_apart) = (0, 0);
        for (i, value) in list.iter().enumerate() {
            let (x, z) = (i % (nx + 1), i / (nx + 1));
            assert_eq!(value.to_bits(), node(x, z).to_bits(), "node ({x}, {z})");
            moved += usize::from(value.abs() > 0.0);
            // the same place in a list written along z
            let other = node(i / (nz + 1), i % (nz + 1));
            told_apart += usize::from(value.to_bits() != other.to_bits());
        }
        assert!(
            moved > 100 && told_apart > 100,
            "{moved} moved, {told_apart} told apart"
        );
        let wind = WindZoneArgs {
            min: Vec3Fix::ZERO,
            max: Vec3Fix::from_int(1, 1, 1),
            direction: Vec3Fix::UNIT_X,
            base_speed: 1.0,
            gust_amplitude: 0.0,
            gust_hz: 0.0,
            air_density: 1.2,
            drag_coefficient: 1.0,
            area: 1.0,
        };
        assert_eq!(add_wind_zone(&mut w, &wind), Some(1));
        assert!(wave_field(&w, 1).is_none(), "a zone of wind");
        assert!(wave_field(&w, 2).is_none(), "no such participant");
    }

    /// Golden, changed on purpose only, together with its twin in `tests/js/bindings.test.mjs`
    /// (the traffic's digest): two cars, one on a plane and one on a wet field of heights, their
    /// drivers changed every 20 steps, 90 steps. 4 substeps, because two cars with 8 are past the
    /// budget of the residents ([`VEHICLE_WHEEL_WORK`])
    #[test]
    fn two_cars_end_on_the_pinned_digest() {
        let mut w = car_world(4);
        let heights: Vec<f64> = (0..900).map(|i| 0.01 * f64::from((i * 7) % 5)).collect();
        let corner = Vec3Fix::from_int(100, 0, -20);
        assert_eq!(
            add_static_heightfield(&mut w, &heights, 30, 30, 2.0, corner),
            Some(1)
        );
        car_body(&mut w, [0.0, car_height(), 0.0], 12.0);
        car_body(&mut w, [130.0, car_height() + 0.02, 0.0], 6.0);
        let (long, even) = (car_wheels(1.2, 1.3), car_wheels(1.2, 1.2));
        let first = VehicleArgs {
            anti_roll: 5000.0,
            drag_area: 0.66,
            ..car_args(&long)
        };
        let second = VehicleArgs {
            body: 1,
            ground: 1,
            weather: 1,
            ..car_args(&even)
        };
        assert_eq!(add_vehicle(&mut w, &first), Some(0));
        assert_eq!(add_vehicle(&mut w, &second), Some(1));
        for step in 0..90_u32 {
            if step % 20 == 0 {
                let u = step / 20;
                let share = |n: u32, of: f64| (f64::from(u % n) - f64::from(n / 2)) / of;
                let pedals = [
                    f64::from(u % 3) / 4.0,
                    if u % 4 == 3 { 1.0 } else { 0.0 },
                    0.0,
                ];
                assert!(drive_vehicle(&mut w, 0, pedals, share(5, 8.0), u % 2));
                let hand = if u % 5 == 4 { 0.5 } else { 0.0 };
                assert!(drive_vehicle(&mut w, 1, [0.5, 0.0, hand], share(3, 4.0), 0));
            }
            assert!(step_world(&mut w, Fix128::from_f64(1.0 / 60.0)).is_ok());
        }
        for i in 0..2 {
            let state = vehicle_state(&w, i).expect("a car");
            assert!(state[2..].chunks_exact(8).all(|s| s[0] == 1.0), "{state:?}");
        }
        let hex: String = w
            .state_digest()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            hex,
            "dd88f8eef11c892aee66809ceea1d0ca0bc5a95178ed8e3d0d5c1442cb7122d3"
        );
    }

    /// Golden, changed on purpose only, together with its twin in `tests/js/bindings.test.mjs`
    /// (the mixed spray's digest): films over films, two sprays, drag, a pour, 90 steps
    #[test]
    fn a_mixed_water_spray_ends_on_the_pinned_digest() {
        let mut w = film_world(9.80665, 8);
        w.config.iterations = 4;
        w.config.damping_rate = -Fix128::from_ratio(99, 100).ln() * Fix128::from_int(60);
        let ramp: Vec<f64> = (0..12).map(|c| 0.1 + 0.0004 * f64::from(c % 4)).collect();
        let base = tap_args(9000.0);
        for args in [
            WaterFilmArgs {
                nx: 2,
                origin_z: 0.01,
                heights: &[0.2, 0.2005],
                ..base
            },
            WaterFilmArgs {
                nx: 4,
                nz: 3,
                origin_x: 0.01,
                origin_z: 0.0,
                heights: &ramp,
                rain_mm_per_hour: 700.0,
                evaporation_mm_per_hour: 90.0,
                ..base
            },
            WaterFilmArgs {
                nx: 6,
                nz: 7,
                origin_x: 0.0,
                origin_z: -0.02,
                heights: &[0.0; 42],
                rain_mm_per_hour: 0.0,
                evaporation_mm_per_hour: 30.0,
                open_edge: false,
                ..base
            },
        ] {
            assert!(add_water_film(&mut w, &args).is_some());
        }
        let first = WaterSprayArgs {
            sources: &[0],
            targets: &[1, 2],
            droplet_diameter: 0.002,
            floor_y: -0.05,
            min: [-0.1, -0.1, -0.1],
            max: [0.2, 0.25, 0.2],
        };
        let second = WaterSprayArgs {
            sources: &[1],
            targets: &[2],
            droplet_diameter: 0.004,
            floor_y: -0.02,
            min: [-0.02, -0.1, -0.1],
            ..first
        };
        assert_eq!(add_water_spray(&mut w, &first), Some(3));
        assert_eq!(add_water_spray(&mut w, &second), Some(4));
        for step in 0..90 {
            if step == 30 {
                assert!(pour_water(&mut w, 2, 0.035, 0.015, 2e-7).is_some());
            }
            w.step(Fix128::from_f64(1.0 / 60.0)).expect("a step");
        }
        let hex: String = w
            .state_digest()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            hex,
            "506e6f4b09df1c67c6bdb723ce298479a5fd6e63c2727fc1e078e882b1caf801"
        );
    }

    /// Every refusal of a pour, with the state unchanged: a point outside, a volume that is
    /// not positive or under a quantum, a cell deeper than 4 m, a participant that is no film,
    /// and a world with a fault
    #[test]
    fn a_pours_arguments_are_checked() {
        let mut w = film_world(20.0, 8);
        let film = add_water_film(&mut w, &film_args(&[0.0; 18])).expect("film");
        let water = add_water_block(&mut w, &block_of([2, 2, 2])).expect("water block");
        // a rope's saved state starts with the same version number as a film's
        let rope = RopeArgs {
            start: Vec3Fix::from_int(0, 9, 0),
            end: Vec3Fix::from_int(4, 9, 0),
            segments: 8,
            mass: 1.0,
            damping: 1.0,
            start_tie: None,
            end_tie: None,
        };
        let rope = add_rope(&mut w, &rope).expect("rope");
        // sides exact in binary, so the far ones can be named to the last bit
        let args = WaterFilmArgs {
            cell: 1.0 / 64.0,
            ..film_args(&[0.0; 18])
        };
        let exact = add_water_film(&mut w, &args).expect("film");
        let before = w.state_digest();
        let (far_x, far_z) = (1.5 + 6.0 / 64.0, -0.25 + 3.0 / 64.0);
        for (x, z) in [(far_x, -0.24), (1.51, far_z)] {
            assert_eq!(pour_water(&mut w, exact, x, z, 1e-7), None);
        }
        let (x, z, area) = (1.55, -0.22, 4e-4);
        let far = 4_294_967_296.0 * 0.02;
        for (x, z, v) in [
            (f64::NAN, z, area),
            (x, f64::NAN, area),
            (f64::INFINITY, z, area),
            (x, -1e19, area),
            (1.499_999, z, area),
            (1.62, z, area),
            (x, -0.250_001, area),
            (x, -0.189_999, area),
            (x + far, z, area),
            (x, z + far, area),
            (x, z, f64::NAN),
            (x, z, 0.0),
            (x, z, -area),
            (x, z, 0.5 * FILM_Q * area),
            (x, z, 4.001 * area),
            (x, z, 4_294_967_296.0 * area),
            // 2^32 m and 1 mm: in 64-bit quanta only the millimetre would be left
            (x, z, 4_294_967_296.001 * area),
            (x, z, 1e18),
        ] {
            assert_eq!(pour_water(&mut w, film, x, z, v), None, "({x}, {z}) {v}");
        }
        for other in [water, rope, 9] {
            assert_eq!(pour_water(&mut w, other, x, z, 1e-3 * area), None);
            assert_eq!(water_film_depths(&w, other), None);
            assert_eq!(water_film_ledger(&w, other), None);
        }
        assert_eq!(w.state_digest(), before, "a refusal changes nothing");
        assert!(pour_water(&mut w, film, x, z, 3.999 * area).is_some());
        assert_eq!(pour_water(&mut w, film, x, z, 0.002 * area), None);
        assert!(pour_water(
            &mut w,
            exact,
            far_x - f64::EPSILON,
            far_z - f64::EPSILON,
            1e-7
        )
        .is_some());
        let depths = water_film_depths(&w, exact).expect("a film");
        assert!(depths[17] > 0.0 && depths[..17].iter().all(|h| *h == 0.0));
    }

    /// Coupling a body to water and back, and every refusal: a missing body, a
    /// participant that is not water or is past the last, a body coupled twice, and a
    /// decouple of a body that is not coupled; a refusal changes nothing.
    #[test]
    fn a_body_couples_to_water_once_and_decouples_once() {
        let mut w = PhysicsWorld::new(crate::solver::SolverConfig::default());
        let body = w.add_body(crate::solver::RigidBody::new(Vec3Fix::ZERO, Fix128::ONE));
        let ball = WaterSolid::Sphere { r: 0.05 };
        assert_eq!(
            couple_water_body(&mut w, 0, body, ball),
            Err(WaterCoupleError::Access(
                crate::world_participant::ParticipantAccessError::IndexOutOfRange
            ))
        );
        let water = add_water_block(&mut w, &block_of([4, 4, 4])).expect("water");
        assert_eq!(
            couple_water_body(&mut w, water, body + 1, ball),
            Err(WaterCoupleError::NoBody)
        );
        let before = w.state_digest();
        assert_eq!(
            decouple_water_body(&mut w, water, body),
            Err(WaterCoupleError::NotCoupled)
        );
        assert_eq!(w.state_digest(), before);
        assert_eq!(couple_water_body(&mut w, water, body, ball), Ok(()));
        let coupled = w.state_digest();
        assert_ne!(
            coupled, before,
            "the coupling is in the water's configuration"
        );
        assert_eq!(
            couple_water_body(&mut w, water, body, ball),
            Err(WaterCoupleError::Refused)
        );
        assert_eq!(w.state_digest(), coupled);
        assert_eq!(decouple_water_body(&mut w, water, body), Ok(()));
        assert_eq!(w.state_digest(), before);
        assert_eq!(
            decouple_water_body(&mut w, water, body + 1),
            Err(WaterCoupleError::NoBody)
        );
    }

    use crate::solver::{PhysicsConfig, RigidBody};

    /// oracle: the range is the integer part's, both ends exact; inside it the value
    /// is `from_f64`'s, bit for bit, so a world built from in-range values is unchanged.
    #[test]
    fn a_value_is_taken_inside_the_range_of_fix128_and_refused_outside() {
        const TWO_63: f64 = 9_223_372_036_854_775_808.0;
        let below = f64::from_bits(TWO_63.to_bits() - 1);
        let beyond = f64::from_bits((-TWO_63).to_bits() + 1);
        for x in [TWO_63, 1e19, 1e30, f64::MAX, f64::INFINITY, f64::NAN] {
            assert_eq!(finite(x), None, "{x}");
            assert_eq!(positive(x), None, "{x}");
            assert_eq!(non_negative(x), None, "{x}");
        }
        for x in [beyond, -1e19, -1e30, f64::MIN, f64::NEG_INFINITY] {
            assert_eq!(finite(x), None, "{x}");
        }
        for x in [below, -below, -TWO_63, 0.0, 0.1, -0.1, 1e-300, 1234.5] {
            assert_eq!(finite(x), Some(Fix128::from_f64(x)), "{x}");
        }
        assert_eq!(positive(below), Some(Fix128::from_f64(below)));
        assert_eq!(non_negative(below), Some(Fix128::from_f64(below)));
        assert_eq!(positive(0.0), None);
        assert_eq!(positive(-1.0), None);
        assert_eq!(non_negative(0.0), Some(Fix128::ZERO));
        assert_eq!(non_negative(-1.0), None);
        assert_eq!(vec3(0.0, 1e30, 0.0), None);
    }

    /// oracle: every entry that takes a float refuses one out of range and leaves
    /// the world as it was.
    #[test]
    fn every_float_entry_refuses_a_value_out_of_range() {
        let huge = 1e30;
        let mut w = PhysicsWorld::new(PhysicsConfig::default());
        let body = w.add_body(RigidBody::new_dynamic(Vec3Fix::ZERO, Fix128::ONE));
        let before = w.snapshot_world();
        assert!(shape(SHAPE_BOX, huge, 1.0, 1.0).is_none());
        assert!(!set_collision_radius(&mut w, body, huge));
        assert_eq!(register_material(&mut w, huge, 0.0), None);
        assert_eq!(register_material(&mut w, 0.0, huge), None);
        let mut m = steel();
        m.density = huge;
        assert_eq!(
            add_magnet(&mut w, Vec3Fix::ZERO, Vec3Fix::ZERO, 1.0, &m),
            None
        );
        let m = steel();
        assert_eq!(
            add_magnet(&mut w, Vec3Fix::ZERO, Vec3Fix::ZERO, huge, &m),
            None
        );
        let unit_box = shape(SHAPE_BOX, 1.0, 1.0, 1.0).expect("shape");
        assert_eq!(add_shaped_body(&mut w, unit_box, huge, Vec3Fix::ZERO), None);
        let up = Vec3Fix::new(Fix128::ZERO, Fix128::ONE, Fix128::ZERO);
        assert_eq!(add_static_plane(&mut w, up, huge), None);
        let flat = [0.0; 4];
        assert_eq!(
            add_static_heightfield(&mut w, &flat, 2, 2, huge, Vec3Fix::ZERO),
            None
        );
        let tall = [0.0, 0.0, 0.0, huge];
        assert_eq!(
            add_static_heightfield(&mut w, &tall, 2, 2, 1.0, Vec3Fix::ZERO),
            None
        );
        let far = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, huge, 0.0];
        assert_eq!(add_static_trimesh(&mut w, &far, &[0, 1, 2]), None);
        assert_eq!(w.snapshot_world(), before);
    }

    fn steel() -> MagnetMaterial {
        MagnetMaterial {
            material: 1,
            chi_eff: 3.0,
            saturation: 1.7e6,
            density: 7850.0,
        }
    }

    /// Two 1 cm steel-mass bodies 6 cm from a magnet at the origin (moment along +y), one
    /// of material 1 and one of the default material, no gravity.
    fn magnet_scene() -> (PhysicsWorld, usize, usize) {
        let c = PhysicsConfig {
            gravity: Vec3Fix::ZERO,
            damping_rate: Fix128::ZERO,
            ..PhysicsConfig::default()
        };
        let mut w = PhysicsWorld::new(c);
        let mass = Fix128::from_ratio(4_110, 1_000_000);
        let pulled = w.add_body(RigidBody::new_dynamic(vf(0.0, 0.06, 0.0), mass));
        let other = w.add_body(RigidBody::new_dynamic(vf(0.0, -0.06, 0.0), mass));
        assert!(set_collision_radius(&mut w, pulled, 0.005));
        assert!(set_collision_radius(&mut w, other, 0.005));
        assert!(set_body_material(&mut w, pulled, 1));
        (w, pulled, other)
    }

    /// oracle: the binding's magnet is the Rust API's `ForceField::InducedDipole` with the
    /// f64 arguments through `Fix128::from_f64` (positions bit-equal after 60 steps); it pulls
    /// the body of its material toward it along the moment's axis (the body at +y moves down,
    /// staying on the axis) and leaves a body of another material where it was.
    #[test]
    fn magnet_is_the_rust_field_and_pulls_only_its_material() {
        let (mut a, pulled, other) = magnet_scene();
        let m = steel();
        let idx = add_magnet(&mut a, vf(0.0, 0.0, 0.0), vf(0.0, 0.5, 0.0), 0.01, &m).unwrap();
        assert_eq!(idx, 0);
        let (mut b, _, _) = magnet_scene();
        b.add_force_field(ForceFieldInstance::new(ForceField::InducedDipole {
            position: Vec3Fix::ZERO,
            moment: vf(0.0, 0.5, 0.0),
            radius: Fix128::from_f64(0.01),
            material: 1,
            response: MagneticResponse {
                chi_eff: Fix128::from_f64(3.0),
                saturation_magnetization: Fix128::from_f64(1.7e6),
            },
            density: Fix128::from_f64(7850.0),
        }));
        let dt = Fix128::from_ratio(1, 120);
        for _ in 0..60 {
            a.step(dt).expect("nothing in this scene is refused");
            b.step(dt).expect("nothing in this scene is refused");
        }
        for i in [pulled, other] {
            assert_eq!(a.bodies[i].position, b.bodies[i].position, "body {i}");
        }
        assert!(
            a.bodies[pulled].position.y < vf(0.0, 0.06, 0.0).y
                && a.bodies[pulled].position.x == Fix128::ZERO,
            "{:?}",
            arr(a.bodies[pulled].position)
        );
        assert_eq!(a.bodies[other].position, vf(0.0, -0.06, 0.0));
    }

    /// oracle: `magnet_force_at` is the pull a step applies. For each sampled point (on and off
    /// the moment's axis, beside it, and one nearer than the contact distance, where the field
    /// is taken at the contact distance) a resting body of the magnet's material is stepped once
    /// with no gravity, no damping and one substep: its velocity equals
    /// `magnet_force_at · inv_mass · dt` bit for bit (the step's own arithmetic). A body of
    /// another material, or a material no magnet names, gets no answer.
    #[test]
    fn magnet_force_at_is_the_pull_a_step_applies() {
        let m = steel();
        let (mass, radius) = (0.00411, 0.005);
        let dt = Fix128::from_ratio(1, 120);
        let points = [
            (0.0, 0.06),
            (0.0, -0.08),
            (0.05, 0.0),
            (0.04, 0.04),
            (-0.07, 0.03),
            (0.12, -0.1),
            (0.0, 0.012),
        ];
        let mut compared = 0;
        for (x, y) in points {
            let c = PhysicsConfig {
                gravity: Vec3Fix::ZERO,
                damping_rate: Fix128::ZERO,
                substeps: 1,
                ..PhysicsConfig::default()
            };
            let mut w = PhysicsWorld::new(c);
            let body = w.add_body(RigidBody::new_dynamic(
                vf(x, y, 0.0),
                Fix128::from_f64(mass),
            ));
            assert!(set_collision_radius(&mut w, body, radius));
            assert!(set_body_material(&mut w, body, 1));
            add_magnet(&mut w, vf(0.0, 0.0, 0.0), vf(0.0, 0.5, 0.0), 0.01, &m).unwrap();
            let f = magnet_force_at(&w, 1, vf(x, y, 0.0), radius, mass).unwrap();
            assert!(f.length_squared() > Fix128::ZERO, "pull at ({x}, {y})");
            let expected = f * w.bodies[body].inv_mass * dt;
            w.step(dt).expect("nothing in this scene is refused");
            assert_eq!(
                w.bodies[body].velocity,
                expected,
                "({x}, {y}): {:?}",
                arr(f)
            );
            compared += 1;
            assert_eq!(magnet_force_at(&w, 0, vf(x, y, 0.0), radius, mass), None);
        }
        assert_eq!(compared, points.len());
        assert!(compared > 0);
    }

    /// oracle: the pull at a point counts only the magnets that act on every body. Beside one
    /// enabled magnet, a second magnet that is disabled and a third limited to a list of bodies
    /// change nothing: at each sampled point the pull equals, bit for bit, the pull in a world
    /// holding the first magnet alone (and with the other two enabled for all bodies it differs,
    /// so they are near enough to count)
    #[test]
    fn magnet_force_at_counts_only_magnets_acting_on_every_body() {
        let m = steel();
        let world = |extra: bool, limited: bool| {
            let mut w = PhysicsWorld::new(PhysicsConfig::default());
            add_magnet(&mut w, vf(0.0, 0.0, 0.0), vf(0.0, 0.5, 0.0), 0.01, &m).unwrap();
            if extra {
                add_magnet(&mut w, vf(0.03, 0.0, 0.0), vf(0.0, 0.5, 0.0), 0.01, &m).unwrap();
                add_magnet(&mut w, vf(-0.03, 0.0, 0.0), vf(0.0, 0.5, 0.0), 0.01, &m).unwrap();
                let n = w.force_fields.len();
                if limited {
                    w.force_fields[n - 2].enabled = false;
                    w.force_fields[n - 1].affected_bodies = Some(vec![0]);
                }
            }
            w
        };
        let (alone, quiet, loud) = (world(false, false), world(true, true), world(true, false));
        let (mass, radius) = (0.00411, 0.005);
        let mut compared = 0;
        for (x, y) in [(0.0, 0.06), (0.05, 0.02), (-0.04, 0.05), (0.02, -0.07)] {
            let p = vf(x, y, 0.0);
            let a = magnet_force_at(&alone, 1, p, radius, mass).unwrap();
            assert_eq!(
                magnet_force_at(&quiet, 1, p, radius, mass).unwrap(),
                a,
                "({x}, {y})"
            );
            assert_ne!(
                magnet_force_at(&loud, 1, p, radius, mass).unwrap(),
                a,
                "({x}, {y}) the others reach it"
            );
            compared += 1;
        }
        assert_eq!(compared, 4);
    }

    /// `magnet_force_at` refuses a bad radius, mass or material id, and answers nothing in a
    /// world with no magnet
    #[test]
    fn magnet_force_at_refuses_bad_values() {
        let (mut w, _, _) = magnet_scene();
        assert_eq!(
            magnet_force_at(&w, 1, vf(0.0, 0.1, 0.0), 0.005, 1.0),
            None,
            "no magnet"
        );
        add_magnet(&mut w, vf(0.0, 0.0, 0.0), vf(0.0, 0.5, 0.0), 0.01, &steel()).unwrap();
        let p = vf(0.0, 0.1, 0.0);
        assert!(magnet_force_at(&w, 1, p, 0.005, 1.0).is_some());
        assert!(
            magnet_force_at(&w, 1, p, 0.0, 1.0).is_some(),
            "a point body"
        );
        for (r, mass) in [
            (-0.1, 1.0),
            (f64::NAN, 1.0),
            (0.005, 0.0),
            (0.005, -1.0),
            (0.005, f64::INFINITY),
            (0.005, 1e-300),
        ] {
            assert_eq!(
                magnet_force_at(&w, 1, p, r, mass),
                None,
                "r {r} mass {mass}"
            );
        }
        assert_eq!(
            magnet_force_at(&w, 70_000, p, 0.005, 1.0),
            None,
            "id out of range"
        );
    }

    /// A ball rolling into a resting ball with no gravity, once with its own friction and
    /// restitution and once tagged with a registered material carrying the same two values;
    /// returns the two worlds after 120 steps
    fn bounce_pair(friction: f64, restitution: f64) -> (PhysicsWorld, PhysicsWorld) {
        let make = |tag: bool| {
            let c = PhysicsConfig {
                gravity: Vec3Fix::ZERO,
                ..PhysicsConfig::default()
            };
            let mut w = PhysicsWorld::new(c);
            // shaped balls, as the browser game makes them (`addShapedBody` with an ellipsoid)
            let ball = |w: &mut PhysicsWorld, x: f64| {
                add_shaped_body(
                    w,
                    shape(SHAPE_ELLIPSOID, 0.2, 0.2, 0.2).unwrap(),
                    7800.0,
                    vf(x, 0.0, 0.0),
                )
                .unwrap()
            };
            let a = ball(&mut w, 0.0);
            assert_eq!(ball(&mut w, 1.0), 1, "the resting ball is body 1");
            w.bodies[a].friction = Fix128::from_f64(friction);
            w.bodies[a].restitution = Fix128::from_f64(restitution);
            w.bodies[a].velocity = vf(1.5, 0.1, 0.0);
            if tag {
                let m = register_material(&mut w, friction, restitution).unwrap();
                assert_eq!(m, 1, "the first id after the default material");
                assert!(set_body_material(&mut w, a, u32::try_from(m).unwrap()));
            }
            let dt = Fix128::from_ratio(1, 120);
            for _ in 0..120 {
                w.step(dt).expect("nothing in this scene is refused");
            }
            w
        };
        (make(false), make(true))
    }

    /// oracle: a body tagged with a registered material of its own friction and restitution meets
    /// another body exactly as it did untagged (bit-equal positions and velocities after 120 steps
    /// with a hit), so tagging a body for a magnet keeps its surface; other values change the run.
    #[test]
    fn registered_material_with_the_body_s_own_values_changes_nothing() {
        let (a, b) = bounce_pair(0.3, 0.15);
        for i in 0..2 {
            assert_eq!(a.bodies[i].position, b.bodies[i].position, "body {i}");
            assert_eq!(a.bodies[i].velocity, b.bodies[i].velocity, "body {i}");
        }
        // the hit happened: the resting ball moves
        assert!(a.bodies[1].velocity.x > Fix128::ZERO);
        let (c, _) = bounce_pair(0.9, 0.8);
        assert_ne!(a.bodies[1].velocity, c.bodies[1].velocity);
        let mut w = PhysicsWorld::new(PhysicsConfig::default());
        for (f, r) in [
            (-0.1, 0.5),
            (0.5, -0.1),
            (f64::NAN, 0.5),
            (0.5, f64::INFINITY),
        ] {
            assert_eq!(register_material(&mut w, f, r), None, "{f} {r}");
        }
        assert_eq!(w.material_table.len(), 1);
        assert_eq!(register_material(&mut w, 0.0, 0.0), Some(1));
    }

    /// A ball that comes to rest on a mesh floor (asleep), then a magnet beside it at 0.8 m.
    /// `tagged_asleep`: the ball has the magnet's material while it sleeps and the magnet comes
    /// after (adding the magnet must wake it); otherwise the magnet comes first and the ball
    /// gets the material while asleep (the material change must wake it).
    fn sleeping_ball_then_magnet(tagged_asleep: bool) -> (PhysicsWorld, usize) {
        let mut w = PhysicsWorld::new(PhysicsConfig::default());
        add_static_trimesh(
            &mut w,
            &[
                -10.0, 0.0, -10.0, 10.0, 0.0, -10.0, 10.0, 0.0, 10.0, -10.0, 0.0, 10.0,
            ],
            &[0, 2, 1, 0, 3, 2],
        )
        .unwrap();
        let b = add_shaped_body(
            &mut w,
            shape(SHAPE_ELLIPSOID, 0.2, 0.2, 0.2).unwrap(),
            7800.0,
            vf(0.0, 0.2, 0.0),
        )
        .unwrap();
        if tagged_asleep {
            assert!(set_body_material(&mut w, b, 1));
        }
        let dt = Fix128::from_ratio(1, 120);
        for _ in 0..900 {
            w.step(dt).expect("nothing in this scene is refused");
        }
        assert!(
            w.is_sleeping(b),
            "the ball should be asleep before the magnet comes"
        );
        let m = MagnetMaterial {
            material: 1,
            chi_eff: 3.0,
            saturation: 1.7e6,
            density: 7800.0,
        };
        add_magnet(&mut w, vf(0.8, 0.2, 0.0), vf(2000.0, 0.0, 0.0), 0.1, &m).unwrap();
        if !tagged_asleep {
            assert!(
                w.is_sleeping(b),
                "a magnet of another material leaves the ball asleep"
            );
            assert!(set_body_material(&mut w, b, 1));
        }
        for _ in 0..120 {
            w.step(dt).expect("nothing in this scene is refused");
        }
        (w, b)
    }

    /// A sleeping ball feels a magnet: adding the magnet wakes the bodies of its material, and
    /// giving a sleeping body that material wakes it; either way it moves toward the magnet.
    #[test]
    fn a_magnet_moves_a_ball_that_was_asleep() {
        for tagged_asleep in [true, false] {
            let (w, b) = sleeping_ball_then_magnet(tagged_asleep);
            assert!(
                w.bodies[b].position.x > Fix128::ZERO,
                "tagged while asleep: {tagged_asleep}, x {:?}",
                arr(w.bodies[b].position)
            );
        }
    }

    /// Setting the material a sleeping body already has leaves it asleep.
    #[test]
    fn setting_the_same_material_does_not_wake() {
        let mut w = PhysicsWorld::new(PhysicsConfig::default());
        add_static_trimesh(
            &mut w,
            &[
                -10.0, 0.0, -10.0, 10.0, 0.0, -10.0, 10.0, 0.0, 10.0, -10.0, 0.0, 10.0,
            ],
            &[0, 2, 1, 0, 3, 2],
        )
        .unwrap();
        let b = add_shaped_body(
            &mut w,
            shape(SHAPE_ELLIPSOID, 0.2, 0.2, 0.2).unwrap(),
            7800.0,
            vf(0.0, 0.2, 0.0),
        )
        .unwrap();
        assert!(set_body_material(&mut w, b, 1));
        for _ in 0..900 {
            w.step(Fix128::from_ratio(1, 120))
                .expect("nothing in this scene is refused");
        }
        assert!(w.is_sleeping(b));
        assert!(set_body_material(&mut w, b, 1));
        assert!(w.is_sleeping(b), "the same material woke the body");
        assert!(set_body_material(&mut w, b, 2));
        assert!(!w.is_sleeping(b), "a new material leaves the body asleep");
    }

    /// Every bad value is refused and leaves the world's fields as they were.
    #[test]
    fn bad_magnets_and_materials_are_refused() {
        let (mut w, pulled, _) = magnet_scene();
        let at = Vec3Fix::ZERO;
        let mo = vf(0.0, 0.5, 0.0);
        let with = |f: fn(&mut MagnetMaterial)| {
            let mut m = steel();
            f(&mut m);
            m
        };
        let bad = [
            (0.0, steel()),
            (-0.01, steel()),
            (f64::NAN, steel()),
            (0.01, with(|m| m.material = 65_536)),
            (0.01, with(|m| m.chi_eff = -1.0)),
            (0.01, with(|m| m.saturation = f64::INFINITY)),
            (0.01, with(|m| m.density = 0.0)),
            (f64::INFINITY, steel()),
            (1e-300, steel()),
            (0.01, with(|m| m.density = f64::NAN)),
            (0.01, with(|m| m.density = -7850.0)),
            (0.01, with(|m| m.density = 1e-300)),
            (0.01, with(|m| m.chi_eff = f64::NAN)),
            (0.01, with(|m| m.saturation = -1.0)),
        ];
        for (r, m) in &bad {
            assert_eq!(add_magnet(&mut w, at, mo, *r, m), None);
        }
        assert!(w.force_fields.is_empty());
        assert_eq!(add_magnet(&mut w, at, mo, 0.01, &steel()), Some(0));
        // a second magnet naming material 1 with other properties is refused
        for other in [
            with(|m| m.chi_eff = 2.0),
            with(|m| m.saturation = 1.6e6),
            with(|m| m.density = 7800.0),
        ] {
            assert_eq!(add_magnet(&mut w, at, mo, 0.01, &other), None);
        }
        assert_eq!(w.force_fields.len(), 1);
        // zero susceptibility and saturation are allowed (a material the field does not move)
        let inert = MagnetMaterial {
            material: 2,
            chi_eff: 0.0,
            saturation: 0.0,
            density: 1000.0,
        };
        assert_eq!(add_magnet(&mut w, at, mo, 0.01, &inert), Some(1));
        assert!(w.force_fields.pop().is_some());
        assert_eq!(add_magnet(&mut w, at, mo, 0.01, &steel()), Some(1));
        assert!(!set_body_material(&mut w, 99, 1));
        assert!(!set_body_material(&mut w, pulled, 65_536));
        assert_eq!(w.body_materials[pulled], 1);
        assert!(set_body_material(&mut w, pulled, 65_535));
        assert_eq!(w.body_materials[pulled], 65_535);
    }

    fn vf(x: f64, y: f64, z: f64) -> Vec3Fix {
        vec3(x, y, z).unwrap()
    }

    fn arr(v: Vec3Fix) -> [f64; 3] {
        [v.x.to_f64(), v.y.to_f64(), v.z.to_f64()]
    }

    /// A static body of collision radius 1 at (0, 0, 10), a dynamic body of
    /// radius 1 at (0, 0, 20) and the static plane y = -2.
    fn scene() -> PhysicsWorld {
        let mut w = PhysicsWorld::new(PhysicsConfig::default());
        w.add_body(RigidBody::new_static(vf(0.0, 0.0, 10.0)));
        w.add_body(RigidBody::new_dynamic(vf(0.0, 0.0, 20.0), Fix128::ONE));
        assert!(set_collision_radius(&mut w, 0, 1.0));
        assert!(set_collision_radius(&mut w, 1, 1.0));
        add_static_plane(&mut w, Vec3Fix::UNIT_Y, -2.0).unwrap();
        w
    }

    /// oracle: the f64 query results every binding returns are the Rust
    /// API's results through `Fix128::to_f64` (bit-equal), and they are the
    /// closed form on this scene (t = 9 / 8.5 / 8.5 / 2).
    #[test]
    fn query_results_are_the_rust_results_in_f64() {
        let w = scene();
        let f = RayFilter::default();
        let fx = Fix128::from_f64;

        let h = cast_ray(&w, Vec3Fix::ZERO, Vec3Fix::UNIT_Z, fx(100.0), &f)
            .expect("no SDF collider in this world has walls")
            .unwrap();
        let r = w
            .cast_ray(Vec3Fix::ZERO, Vec3Fix::UNIT_Z, fx(100.0), &f)
            .expect("no SDF collider in this world has walls")
            .unwrap();
        assert_eq!(h.t.to_bits(), r.t.to_f64().to_bits());
        assert_eq!((h.point, h.normal), (arr(r.point), arr(r.normal)));
        assert_eq!((h.target, h.body), ((TARGET_BODY, 0), Some(0)));
        assert!((h.t - 9.0).abs() < 1e-12);

        // off-axis: lateral d^2 = 0.3125, t = 10 - sqrt(1 - d^2)
        let o = vf(0.25, 0.5, 0.0);
        let h = cast_ray(&w, o, Vec3Fix::UNIT_Z, fx(100.0), &f)
            .expect("no SDF collider in this world has walls")
            .unwrap();
        let r = w
            .cast_ray(o, Vec3Fix::UNIT_Z, fx(100.0), &f)
            .expect("no SDF collider in this world has walls")
            .unwrap();
        assert_eq!((h.point, h.normal), (arr(r.point), arr(r.normal)));
        let tc = 10.0 - 0.6875f64.sqrt();
        assert!((h.t - tc).abs() < 1e-12);
        for (got, want) in
            h.point
                .iter()
                .chain(&h.normal)
                .zip([0.25, 0.5, tc, 0.25, 0.5, tc - 10.0])
        {
            assert!((got - want).abs() < 1e-12, "{h:?}");
        }

        let h = cast_ray(&w, Vec3Fix::ZERO, vf(0.0, -1.0, 0.0), fx(10.0), &f)
            .expect("no SDF collider in this world has walls")
            .unwrap();
        assert_eq!((h.target, h.body), ((TARGET_STATIC, 0), None));
        assert!((h.t - 2.0).abs() < 1e-12);
        assert!((h.normal[1] - 1.0).abs() < 1e-12);

        let h = cast_sphere(&w, Vec3Fix::ZERO, fx(0.5), Vec3Fix::UNIT_Z, fx(100.0), &f)
            .expect("no SDF collider in this world has walls")
            .unwrap();
        let r = w
            .cast_sphere(Vec3Fix::ZERO, fx(0.5), Vec3Fix::UNIT_Z, fx(100.0), &f)
            .expect("no SDF collider in this world has walls")
            .unwrap();
        assert_eq!(h.t.to_bits(), r.t.to_f64().to_bits());
        assert_eq!((h.point, h.normal), (arr(r.point), arr(r.normal)));
        assert!((h.t - 8.5).abs() < 1e-12);

        let (a, b) = (vf(-1.0, 0.0, 0.0), vf(1.0, 0.0, 0.0));
        let h = cast_capsule(&w, a, b, fx(0.5), Vec3Fix::UNIT_Z, fx(100.0), &f)
            .expect("no SDF collider in this world has walls")
            .unwrap();
        let r = w
            .cast_capsule(a, b, fx(0.5), Vec3Fix::UNIT_Z, fx(100.0), &f)
            .expect("no SDF collider in this world has walls")
            .unwrap();
        assert_eq!(h.t.to_bits(), r.t.to_f64().to_bits());
        assert_eq!((h.point, h.normal), (arr(r.point), arr(r.normal)));
        assert!((h.t - 8.5).abs() < 1e-12);

        assert_eq!(
            overlap_sphere(&w, vf(0.0, -1.2, 10.0), Fix128::ONE, &f)
                .expect("no SDF collider in this world has walls"),
            vec![(TARGET_BODY, 0), (TARGET_STATIC, 0)]
        );
        assert!(cast_ray(&w, Vec3Fix::ZERO, Vec3Fix::UNIT_X, fx(100.0), &f)
            .expect("no SDF collider in this world has walls")
            .is_none());
    }

    /// oracle: an exclude index that is not a body is refused; one that is
    /// gives the default filter ignoring it.
    #[test]
    fn query_filter_checks_the_excluded_body() {
        let w = scene();
        assert_eq!(query_filter(&w, None), Some(RayFilter::default()));
        assert_eq!(
            query_filter(&w, Some(1)),
            Some(RayFilter::default().excluding_body(1))
        );
        assert_eq!(query_filter(&w, Some(2)), None);
    }

    /// oracle: the f64 observation is the Rust observation through `to_f64`.
    #[test]
    fn observation_is_the_rust_observation_in_f64() {
        let mut w = scene();
        w.bodies[1].velocity = vf(1.0, 2.0, 3.0);
        w.step(Fix128::from_f64(1.0 / 60.0))
            .expect("nothing in this scene is refused");
        let o = observe_body(&w, 1).unwrap();
        let r = w.observe_body(1).unwrap();
        assert_eq!(o.body_index, 1);
        assert_eq!(o.position, arr(r.position));
        assert_eq!(o.velocity, arr(r.velocity));
        assert_eq!(
            o.rotation,
            [
                r.rotation.x.to_f64(),
                r.rotation.y.to_f64(),
                r.rotation.z.to_f64(),
                r.rotation.w.to_f64()
            ]
        );
        assert_eq!(o.angular_velocity, arr(r.angular_velocity));
        assert_eq!((o.sleeping, o.in_contact), (r.sleeping, r.in_contact));
        assert!(observe_body(&w, 2).is_none());
    }

    fn free_world() -> PhysicsWorld {
        // no gravity and no damping (a rate of 0 per second), so the closed forms below hold
        let mut w = PhysicsWorld::new(PhysicsConfig {
            gravity: Vec3Fix::ZERO,
            damping_rate: Fix128::ZERO,
            ..PhysicsConfig::default()
        });
        w.add_body(RigidBody::new_dynamic(vf(0.0, 0.0, 0.0), Fix128::ONE));
        w
    }

    // oracle: a quaternion is normalised (0, 0, 2, 0) -> (0, 0, 1, 0); the zero
    // quaternion, a non-finite component and an unknown body are refused
    #[test]
    fn a_quaternion_of_any_size_gives_the_same_rotation() {
        // oracle: a rotation does not depend on the scale, so s (0, 0, 0, 1) and s (1, 0, 0, 0)
        // give those unit quaternions and s (1, 1, 0, 0) gives (1, 1, 0, 0) / sqrt 2, at sizes
        // whose squared length overflows `Fix128` or rounds to zero in it
        let close = |got: f64, want: f64| (got - want).abs() < 1e-15;
        let h = core::f64::consts::FRAC_1_SQRT_2;
        for s in [
            1e18,
            3.1e9,
            1e10,
            1e-10,
            1e-12,
            1e300,
            1e-300,
            5e-324,
            f64::MAX,
        ] {
            for (input, want) in [
                ((s, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
                ((-s, 0.0, 0.0, 0.0), (-1.0, 0.0, 0.0, 0.0)),
                ((0.0, 0.0, 0.0, s), (0.0, 0.0, 0.0, 1.0)),
                ((s, s, 0.0, 0.0), (h, h, 0.0, 0.0)),
            ] {
                let q = unit_quat(input.0, input.1, input.2, input.3).expect("not zero");
                assert!(
                    close(q.x.to_f64(), want.0)
                        && close(q.y.to_f64(), want.1)
                        && close(q.z.to_f64(), want.2)
                        && close(q.w.to_f64(), want.3),
                    "{input:?}: {q:?}"
                );
            }
        }
        // sizes that stay as they are give the bits of normalising the value itself
        for s in [UNIT_QUAT_SMALLEST, 1.0, 0.25, UNIT_QUAT_LARGEST / 2.0] {
            let direct = QuatFix::new(
                Fix128::from_f64(s),
                Fix128::from_f64(2.0 * s),
                Fix128::from_f64(0.5 * s),
                Fix128::from_f64(0.25 * s),
            )
            .normalize();
            assert_eq!(
                unit_quat(s, 2.0 * s, 0.5 * s, 0.25 * s),
                Some(direct),
                "{s}"
            );
        }
        for zero in [0.0, -0.0] {
            assert_eq!(unit_quat(zero, zero, zero, zero), None);
        }
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(unit_quat(bad, 0.0, 0.0, 1.0), None);
            assert_eq!(unit_quat(0.0, bad, 0.0, 1.0), None);
            assert_eq!(unit_quat(0.0, 0.0, bad, 1.0), None);
            assert_eq!(unit_quat(0.0, 0.0, 0.0, bad), None);
        }
    }

    /// The unit quaternion by the closed form, scaled first so that no square overflows in f64
    fn closed_form(q: [f64; 4]) -> [f64; 4] {
        let largest = q
            .iter()
            .fold(0.0_f64, |m, c| crate::det_math::max64(m, c.abs()));
        let s = q.map(|c| c / largest);
        let length = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + s[3] * s[3]).sqrt();
        s.map(|c| c / length)
    }

    /// How far a component may be from the closed form: rounding in f64 and, inside the sizes
    /// that are not scaled, the unit u = 2^-64 of `Fix128`. Four products in the squared length are
    /// off by at most 4u, so the length is off by at most 2u / length, relative 2u / length^2, and
    /// `length >= largest`. The inverse of the length is off by u, and multiplies `largest`. The
    /// square root and the division add a unit each, so the bound is doubled.
    fn close_enough(q: [f64; 4]) -> f64 {
        let largest = q
            .iter()
            .fold(0.0_f64, |m, c| crate::det_math::max64(m, c.abs()));
        let unit = 5.421_010_862_427_522e-20; // 2^-64
        let kept_as_it_is = if (UNIT_QUAT_SMALLEST..=UNIT_QUAT_LARGEST).contains(&largest) {
            4.0 * unit / (largest * largest) + 4.0 * unit * largest
        } else {
            0.0
        };
        1e-14 + kept_as_it_is
    }

    fn assert_is_the_closed_form(q: [f64; 4]) {
        let got = unit_quat(q[0], q[1], q[2], q[3]).unwrap_or_else(|| panic!("refused {q:?}"));
        let got = [
            got.x.to_f64(),
            got.y.to_f64(),
            got.z.to_f64(),
            got.w.to_f64(),
        ];
        let want = closed_form(q);
        let tolerance = close_enough(q);
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= tolerance, "{q:?}: {got:?}, not {want:?}");
        }
    }

    // oracle: q / |q|. These inputs came back wrong with success, or were refused, when the squared
    // length wrapped in `Fix128`: components past about 3e9
    #[test]
    fn quaternions_whose_squares_wrap_give_the_closed_form() {
        for q in [
            [8.3e15, -1.5e16, 3.1e15, -2.2e17],
            [-1.9e17, -1.4e17, -1.7e17, 1.07e18],
            [2.3e17, -4.1e14, 1.6e17, -7e15],
            [3.1e9, 0.0, 0.0, 0.0],
            [4.3e9, 0.0, 0.0, 0.0],
            [1e10, 1e10, 0.0, 0.0],
            [1e10, 0.0, 0.0, 0.0],
            [1e18, 0.0, 0.0, 0.0],
            [1e-10, 0.0, 0.0, 0.0],
            [1e-12, 1e-12, 0.0, 1e-12],
        ] {
            assert_is_the_closed_form(q);
        }
    }

    // the same oracle over the sizes the first report scanned, 1e-14 to 3e18, from a fixed sequence
    #[test]
    fn every_size_gives_the_closed_form() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut unit = move || f64::from(u32::try_from(next() >> 32).unwrap()) / 4_294_967_296.0;
        let mut compared = 0;
        for _ in 0..100_000 {
            let exponent = unit() * 32.5 - 14.0;
            let size = crate::det_math::exp64(exponent * core::f64::consts::LN_10);
            let q = [
                (unit() - 0.5) * size,
                (unit() - 0.5) * size,
                (unit() - 0.5) * size,
                (unit() - 0.5) * size,
            ];
            assert_is_the_closed_form(q);
            compared += 1;
        }
        assert_eq!(compared, 100_000);
    }

    // the sizes on each side of where scaling starts both give the closed form, and the sizes kept
    // as they are give the bits of normalising the value itself
    #[test]
    fn the_edges_of_the_sizes_not_scaled() {
        for largest in [
            UNIT_QUAT_SMALLEST * 0.99,
            UNIT_QUAT_SMALLEST,
            UNIT_QUAT_LARGEST,
            UNIT_QUAT_LARGEST * 1.01,
        ] {
            assert_is_the_closed_form([largest, -largest, largest, largest]);
        }
        // written out, not from the constants, so that moving a limit shows: 2^30 and 2^-16 give
        // the bits of normalising the value itself, which scaling would not
        for largest in [1_073_741_824.0, 1.0 / 65_536.0] {
            let q = [largest, -0.3 * largest, 0.7 * largest, 0.1 * largest];
            let direct = QuatFix::new(
                Fix128::from_f64(q[0]),
                Fix128::from_f64(q[1]),
                Fix128::from_f64(q[2]),
                Fix128::from_f64(q[3]),
            )
            .normalize();
            let got = unit_quat(q[0], q[1], q[2], q[3]);
            assert_eq!(got, Some(direct), "{largest}");
            let scaled = QuatFix::new(
                Fix128::from_f64(1.0),
                Fix128::from_f64(-0.3),
                Fix128::from_f64(0.7),
                Fix128::from_f64(0.1),
            )
            .normalize();
            assert_ne!(
                got,
                Some(scaled),
                "{largest}: the row does not tell the two apart"
            );
        }
    }

    #[test]
    fn set_rotation_normalises_and_refuses_what_is_not_a_rotation() {
        let mut w = free_world();
        assert!(set_rotation(&mut w, 0, 0.0, 0.0, 2.0, 0.0));
        let q = w.bodies[0].rotation;
        assert!(
            (q.z.to_f64() - 1.0).abs() < 1e-15 && q.w.to_f64().abs() < 1e-15,
            "{q:?}"
        );
        assert!(!set_rotation(&mut w, 0, 0.0, 0.0, 0.0, 0.0));
        assert!(!set_rotation(&mut w, 0, f64::NAN, 0.0, 0.0, 1.0));
        assert!(!set_rotation(&mut w, 1, 0.0, 0.0, 0.0, 1.0));
        assert!(!set_angular_velocity(&mut w, 1, 0.0, 0.0, 1.0));
        assert!(!set_angular_velocity(&mut w, 0, f64::INFINITY, 0.0, 0.0));
        assert_eq!(w.bodies[0].rotation, q, "a refused call changed the body");
    }

    // oracle: setting the orientation is not a turn; with no angular velocity the
    // body keeps the orientation it was given over a step (prev_rotation is set too)
    #[test]
    fn a_set_rotation_does_not_read_as_an_angular_velocity() {
        let mut w = free_world();
        let h = core::f64::consts::FRAC_1_SQRT_2;
        assert!(set_rotation(&mut w, 0, 0.0, h, 0.0, h)); // a quarter turn about y
        let q = w.bodies[0].rotation;
        // the engine's own setter contract: the previous orientation is the new one too
        assert_eq!(w.bodies[0].prev_rotation, q);
        w.step(Fix128::from_ratio(1, 60))
            .expect("nothing in this scene is refused");
        let b = &w.bodies[0];
        assert_eq!(b.angular_velocity, Vec3Fix::ZERO);
        assert!(
            (b.rotation.y.to_f64() - q.y.to_f64()).abs() < 1e-12,
            "{:?} vs {q:?}",
            b.rotation
        );
        assert!((b.rotation.w.to_f64() - q.w.to_f64()).abs() < 1e-12);
    }

    // oracle (closed form): a free body spinning at pi rad/s about z for 1 s turns
    // by pi, q = (0, 0, sin(pi/2), cos(pi/2)) = (0, 0, 1, 0), and keeps its spin
    #[test]
    fn an_angular_velocity_turns_a_free_body_by_omega_t() {
        let mut w = free_world();
        assert!(set_angular_velocity(
            &mut w,
            0,
            0.0,
            0.0,
            core::f64::consts::PI
        ));
        for _ in 0..60 {
            w.step(Fix128::from_ratio(1, 60))
                .expect("nothing in this scene is refused");
        }
        let b = &w.bodies[0];
        let q = b.rotation;
        // a half turn: |qz| = sin(pi/2) = 1 and qw = cos(pi/2) = 0, compared in the
        // quaternion (no platform transcendental function in a test either)
        assert!(
            (q.z.to_f64().abs() - 1.0).abs() < 1e-6 && q.w.to_f64().abs() < 1e-3,
            "{q:?}"
        );
        assert!(q.x.to_f64().abs() < 1e-9 && q.y.to_f64().abs() < 1e-9);
        assert!((b.angular_velocity.z.to_f64() - core::f64::consts::PI).abs() < 1e-6);
    }

    // ---- smoke (add_smoke_box): the oracles are written out here, not read from the smoke

    /// One quantum of heat (K) and of soot (kg/m³)
    const HEAT_Q: f64 = 1.0 / 4_294_967_296.0;
    const SOOT_Q: f64 = HEAT_Q / 256.0;

    fn cells_from(lo: [usize; 3], hi: [usize; 3]) -> CellBox {
        CellBox { lo, hi }
    }

    fn one_cell([i, j, k]: [usize; 3]) -> CellBox {
        cells_from([i, j, k], [i + 1, j + 1, k + 1])
    }

    fn step_n(w: &mut PhysicsWorld, dt: Fix128, n: usize) {
        for i in 0..n {
            assert!(step_world(w, dt).is_ok(), "step {i}");
        }
    }

    /// 50 K/s and 1/4 kg/(m³ s) in the 4 cells of a box 2 x 1 x 2 for 32 steps of 1/64 s: 100 K
    /// and 1/2 kg/m³ over all cells, exact in quanta. What the cells hold, summed here, is that
    /// less what the walls took and, through an open top, what left.
    #[test]
    fn a_smoke_box_takes_its_sources() {
        for open in [false, true] {
            let mut w = film_world(9.80665, 8);
            let smoke = add_smoke_box(&mut w, [8, 16, 4], 0.01, open).expect("a box");
            let at = cells_from([3, 13, 1], [5, 14, 3]);
            assert_eq!(add_smoke_source(&mut w, smoke, at, 50.0, 0.25), Some(()));
            step_n(&mut w, Fix128::from_ratio(1, 64), 32);
            let [heat, soot] = smoke_cells_of(&w, smoke).expect("the cells");
            assert_eq!((heat.len(), soot.len()), (512, 512));
            let [put, sourced, left, walls, soot_put, soot_sourced, soot_left] =
                smoke_ledger(&w, smoke).expect("the ledger");
            assert_eq!((put, sourced), (0.0, 100.0));
            assert_eq!((soot_put, soot_sourced), (0.0, 0.5));
            assert_eq!(heat.iter().sum::<f64>(), 100.0 - left - walls);
            assert_eq!(soot.iter().sum::<f64>(), 0.5 - soot_left);
            assert!(walls > 0.0, "{walls}");
            assert_eq!(
                (left > 0.0, soot_left > 0.0),
                (open, open),
                "{left} {soot_left}"
            );
        }
    }

    /// Cell `(i, j, k)` is `[i + nx (j + ny k)]`; a puff fills the cells from `lo` up to but not
    /// including `hi` with what it names, and another one adds to them. The other box stays empty.
    #[test]
    fn a_puff_goes_into_its_cells_and_adds() {
        let mut w = film_world(9.80665, 8);
        let first = add_smoke_box(&mut w, [4, 8, 8], 0.01, false).expect("a box");
        let second = add_smoke_box(&mut w, [4, 8, 8], 0.01, false).expect("a second box");
        assert_eq!((first, second), (0, 1));
        let (lo, hi) = ([1, 2, 5], [3, 5, 6]);
        let wide = cells_from(lo, hi);
        assert_eq!(add_smoke_puff(&mut w, second, wide, 7.5, 0.125), Some(()));
        let one = one_cell([2, 3, 5]);
        assert_eq!(add_smoke_puff(&mut w, second, one, 1.0, 0.25), Some(()));
        let [heat, soot] = smoke_cells_of(&w, second).expect("the cells");
        let mut filled = 0;
        for k in 0..8 {
            for j in 0..8 {
                for i in 0..4 {
                    let c = i + 4 * (j + 8 * k);
                    let inside = (1..3).contains(&i) && (2..5).contains(&j) && k == 5;
                    let twice = (i, j, k) == (2, 3, 5);
                    let want = match (inside, twice) {
                        (true, true) => (8.5, 0.375),
                        (true, false) => (7.5, 0.125),
                        _ => (0.0, 0.0),
                    };
                    assert_eq!((heat[c], soot[c]), want, "({i}, {j}, {k})");
                    filled += usize::from(inside);
                }
            }
        }
        assert_eq!(filled, 6);
        let ledger = smoke_ledger(&w, second).expect("the ledger");
        assert_eq!(ledger, [46.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let [heat, soot] = smoke_cells_of(&w, first).expect("the cells");
        assert!(heat.iter().chain(&soot).all(|v| *v == 0.0));
    }

    /// Heat only spreads in gravity this weak: the variance along x of a slab of 10 K across the
    /// box is `2 κ t`. 12 steps of 1/256 s, one cell each at most, do not reach the ends of 32
    /// cells. Air pushed by `β ΔT g` for all that time moves under 3·10⁻⁸ m/s, which adds `u l/2`:
    /// under 10⁻⁵ of κ at 1 cm. The walls take a share `w = q dt/(ρ c l)` for each closed face,
    /// most from the edges of the slab: that couples to the spread along y and z in second order,
    /// under `8 r w² n²/6`, `r = κ dt/l²` and `n` steps: 2·10⁻⁵ at 5 mm.
    #[test]
    fn a_puff_spreads_by_two_kappa_t() {
        for cell in [0.005, 0.01] {
            let mut w = film_world(1.0 / 65_536.0, 8);
            let smoke = add_smoke_box(&mut w, [32, 4, 4], cell, false).expect("a box");
            let slab = cells_from([16, 0, 0], [17, 4, 4]);
            assert_eq!(add_smoke_puff(&mut w, smoke, slab, 10.0, 0.0), Some(()));
            step_n(&mut w, Fix128::from_ratio(1, 256), 12);
            let [heat, _] = smoke_cells_of(&w, smoke).expect("the cells");
            let (mut all, mut square) = (0.0, 0.0);
            for (c, h) in heat.iter().enumerate() {
                let x = ((c % 32) as f64 - 16.0) * cell;
                all += h;
                square += h * x * x;
            }
            assert!(all > 0.0 && all < 160.0, "the walls took some: {all}");
            let want = 2.0 * 2.2e-5 * 12.0 / 256.0;
            let got = square / all;
            assert!(
                (got / want - 1.0).abs() < 5e-5,
                "{cell}: {got:e} against {want:e}"
            );
        }
    }

    /// The first push of buoyancy. Air at rest with the heat `A₀ + A cos(π m x/Lx) sin(π n y/Ly)`:
    /// the force on the y faces is `β g A cos(π n/(2 ny))` times the mode, the constant part is the
    /// pressure's, and the projection keeps `X/(X + Y)` of it, `X = 4 sin²(π m/(2 nx))` and `Y`
    /// likewise. After one step from rest the y velocities are that times `β g dt A`. Viscosity
    /// takes at most `12 ν dt/l²` of the force, 2·10⁻⁵ in cells of 10 cm. It checks force and
    /// projection, not a plume.
    #[test]
    fn the_first_push_is_buoyancy_less_its_pressure() {
        use alice_det_math::sin_cos64;
        use core::f64::consts::PI;
        let (sin, cos) = (|x| sin_cos64(x).0, |x| sin_cos64(x).1);
        let (nx, ny, nz, cell) = (16_usize, 8_usize, 4_usize, 0.1);
        let (m, n, a0, a, dt) = (4.0, 2.0, 1.0, 0.5, 1.0 / 1024.0);
        for g in [9.80665, 20.0] {
            let mut w = film_world(g, 8);
            let smoke = add_smoke_box(&mut w, [nx, ny, nz], cell, false).expect("a box");
            let along = |i: usize| cos(PI * m * (i as f64 + 0.5) / nx as f64);
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let up = sin(PI * n * (j as f64 + 0.5) / ny as f64);
                        let heat = a0 + a * along(i) * up;
                        let at = one_cell([i, j, k]);
                        assert!(add_smoke_puff(&mut w, smoke, at, heat, 0.0).is_some());
                    }
                }
            }
            step_n(&mut w, Fix128::from_ratio(1, 1024), 1);
            let square = |x: f64| 4.0 * sin(x) * sin(x);
            let x = square(PI * m / (2.0 * nx as f64));
            let y = square(PI * n / (2.0 * ny as f64));
            let peak = g / 300.0 * dt * a * cos(PI * n / (2.0 * ny as f64)) * x / (x + y);
            let faces = w
                .participant_as::<SmokePlume, _>(smoke, |s| s.velocity().v.clone())
                .expect("the smoke");
            let mut compared = 0;
            for j in 1..ny {
                let up = sin(PI * n * j as f64 / ny as f64);
                for i in 0..nx {
                    for k in 0..nz {
                        let got = faces[i + nx * (j + (ny + 1) * k)].to_f64();
                        let want = peak * along(i) * up;
                        assert!(
                            (got - want).abs() <= 2e-3 * peak,
                            "g {g} ({i}, {j}, {k}): {got:e} against {want:e}, peak {peak:e}"
                        );
                        compared += 1;
                    }
                }
            }
            assert_eq!(compared, 7 * 16 * 4);
        }
    }

    /// Only `β ΔT g` drives the air, so twice the gravity and half the heat move the same soot,
    /// and the same heat in half the gravity does not.
    #[test]
    fn smoke_rises_with_the_gravity_of_its_world() {
        let run = |g: f64, heat: f64| {
            let mut w = film_world(g, 8);
            let smoke = add_smoke_box(&mut w, [8, 8, 8], 0.01, false).expect("a box");
            let at = cells_from([3, 1, 3], [5, 2, 5]);
            assert_eq!(add_smoke_source(&mut w, smoke, at, heat, 0.25), Some(()));
            step_n(&mut w, Fix128::from_ratio(1, 60), 30);
            smoke_cells_of(&w, smoke).expect("the cells")
        };
        let [strong, weak, slow] = [run(20.0, 50.0), run(10.0, 100.0), run(10.0, 50.0)];
        let most = strong[1].iter().copied().fold(0.0, f64::max);
        let apart = |a: &[f64], b: &[f64]| {
            let gap = a.iter().zip(b).map(|(a, b)| (a - b).abs());
            gap.fold(0.0, f64::max) / most
        };
        assert!(
            apart(&strong[1], &weak[1]) < 1e-6,
            "{}",
            apart(&strong[1], &weak[1])
        );
        assert!(
            apart(&strong[1], &slow[1]) > 1e-2,
            "{}",
            apart(&strong[1], &slow[1])
        );
        let twice: Vec<f64> = strong[0].iter().map(|h| 2.0 * h).collect();
        assert!(
            apart(&twice, &weak[0]) * most < 1e-6 * weak[0].iter().copied().fold(0.0, f64::max)
        );
    }

    /// In gravity this weak even heat stays where it is, so in one step of 1/128 s each cell gives
    /// the walls `q ΔT` for each of its closed faces: `q n 7.7 dt / (1.2 · 1005 l)`, less than a quantum short a cell, and an
    /// open top is no wall.
    #[test]
    fn the_walls_of_a_smoke_box_take_heat() {
        let (nx, ny, nz, l, t) = (8.0, 4.0, 16.0, 0.01, 50.0);
        for open in [false, true] {
            let mut w = film_world(1.0 / 65_536.0, 8);
            let smoke = add_smoke_box(&mut w, [8, 4, 16], l, open).expect("a box");
            let whole = cells_from([0; 3], [8, 4, 16]);
            assert_eq!(add_smoke_puff(&mut w, smoke, whole, t, 0.0), Some(()));
            step_n(&mut w, Fix128::from_ratio(1, 128), 1);
            let level = if open { 1.0 } else { 2.0 };
            let faces = 2.0 * (nx * ny + ny * nz) + level * nx * nz;
            let want = t * faces * 7.7 / (1.2 * 1005.0) / 128.0 / l;
            let walls = smoke_ledger(&w, smoke).expect("the ledger")[3];
            assert!(
                walls <= want + 1e-9 && want - walls <= 512.0 * 2.0 * HEAT_Q + 1e-9,
                "open {open}: {walls} against {want}"
            );
        }
    }

    /// Every refusal of a box leaves the world as it was; the last value inside each limit is
    /// taken, and all boxes of a world share the cap to the cell.
    #[test]
    fn a_smoke_boxs_arguments_are_checked() {
        let mut w = film_world(9.80665, 8);
        let before = w.state_digest();
        let mut refused = 0;
        let mut no = |w: &mut PhysicsWorld, cells, cell, why: &str| {
            assert_eq!(
                add_smoke_box(w, cells, cell, false),
                None,
                "{why}: {cells:?} {cell}"
            );
            assert_eq!(w.state_digest(), before, "{why}");
            refused += 1;
        };
        for bad in [0, 1, 2, 5, 6, 12, 20, 512, usize::MAX] {
            for axis in 0..3 {
                let mut cells = [4; 3];
                cells[axis] = bad;
                no(&mut w, cells, 0.01, "extent");
            }
        }
        no(&mut w, [8, 16, 8], 0.01, "over the cap");
        let root = 1 << (usize::BITS / 2);
        no(&mut w, [root, root, 4], 0.01, "a count that wraps");
        for cell in [
            0.0,
            -0.01,
            0.000_99,
            1.001,
            f64::NAN,
            f64::INFINITY,
            1e19,
            -1e19,
        ] {
            no(&mut w, [4; 3], cell, "cell");
        }
        assert_eq!(refused, 9 * 3 + 2 + 8);
        for cell in [0.001, 1.0] {
            let mut w = film_world(9.80665, 8);
            assert_eq!(
                add_smoke_box(&mut w, [4; 3], cell, false),
                Some(0),
                "{cell}"
            );
            step_n(&mut w, Fix128::from_ratio(1, 60), 1);
        }
        // 256 + 128 + 128: the last box ends on 512
        assert_eq!(add_smoke_box(&mut w, [8, 8, 4], 0.01, false), Some(0));
        assert_eq!(add_smoke_box(&mut w, [8, 4, 4], 0.02, true), Some(1));
        assert_eq!(
            add_smoke_box(&mut w, [16, 4, 4], 0.01, false),
            None,
            "one box over the cap"
        );
        assert_eq!(add_smoke_box(&mut w, [4, 8, 4], 0.01, false), Some(2));
        assert_eq!(
            add_smoke_box(&mut w, [4; 3], 0.01, false),
            None,
            "nothing left"
        );
    }

    /// The gravity a box takes: straight down, 2⁻¹⁶ to 30 m/s².
    #[test]
    fn a_smoke_boxs_gravity_has_two_ends() {
        let add = |g: [f64; 3]| {
            let mut w = film_world(1.0, 8);
            let [x, y, z] = g.map(Fix128::from_f64);
            w.config.gravity = Vec3Fix::new(x, y, z);
            add_smoke_box(&mut w, [4; 3], 0.01, false).is_some()
        };
        let least = 1.0 / 65_536.0;
        for (g, taken) in [
            (least, true),
            (least * 0.999, false),
            (30.0, true),
            (30.001, false),
        ] {
            assert_eq!(add([0.0, -g, 0.0]), taken, "{g}");
        }
        for g in [
            [0.0; 3],
            [0.0, 9.8, 0.0],
            [0.1, -9.8, 0.0],
            [0.0, -9.8, -0.1],
        ] {
            assert!(!add(g), "{g:?}");
        }
    }

    /// Every refusal of a source and of a puff leaves the world as it was. The rates of all
    /// sources over a cell count together, and sources may cover each cell of the box once on
    /// average.
    #[test]
    fn a_sources_and_a_puffs_arguments_are_checked() {
        type Add = fn(&mut PhysicsWorld, usize, CellBox, f64, f64) -> Option<()>;
        let mut w = film_world(9.80665, 8);
        let smoke = add_smoke_box(&mut w, [4, 8, 16], 0.01, false).expect("a box");
        let film = add_water_film(&mut w, &film_args(&[0.0; 18])).expect("a film");
        let before = w.state_digest();
        let one = one_cell([1, 2, 3]);
        let mut refused = 0;
        let ways: [(Add, f64, f64); 2] = [
            (add_smoke_source, 3000.0, 1.0),
            (add_smoke_puff, 1000.0, 1.0),
        ];
        for (add, most_heat, most_soot) in ways {
            let mut no = |index: usize, cells: CellBox, heat: f64, soot: f64| {
                assert_eq!(
                    add(&mut w, index, cells, heat, soot),
                    None,
                    "{cells:?} {heat} {soot}"
                );
                assert_eq!(w.state_digest(), before, "{cells:?} {heat} {soot}");
                refused += 1;
            };
            for bad in [
                -1.0,
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                1e19,
                -1e-30,
            ] {
                no(smoke, one, bad, 0.5);
                no(smoke, one, 5.0, bad);
            }
            no(smoke, one, 0.0, 0.0);
            no(smoke, one, most_heat + 0.001, 0.0);
            no(smoke, one, 0.0, most_soot + 0.001);
            no(smoke, one, HEAT_Q * 0.99, 0.0);
            no(smoke, one, 0.0, SOOT_Q * 0.99);
            no(smoke, one, HEAT_Q * 0.99, 0.5);
            for axis in 0..3 {
                let past = [4, 8, 16][axis];
                for (lo, hi) in [
                    (2, 2),
                    (3, 2),
                    (past, past + 1),
                    (past - 1, past + 1),
                    (0, usize::MAX),
                ] {
                    let mut cells = one;
                    (cells.lo[axis], cells.hi[axis]) = (lo, hi);
                    no(smoke, cells, 5.0, 0.5);
                }
            }
            no(film, one, 5.0, 0.5);
            no(film + 1, one, 5.0, 0.5);
        }
        assert_eq!(refused, 2 * (12 + 6 + 15 + 2));

        assert!(add_smoke_puff(&mut w, smoke, one, HEAT_Q, 0.0).is_some());
        assert!(add_smoke_puff(&mut w, smoke, one, 0.0, SOOT_Q).is_some());
        assert!(add_smoke_puff(&mut w, smoke, one, 1000.0, 1.0).is_some());
        let low = cells_from([0, 0, 0], [4, 8, 8]);
        let high = cells_from([0, 0, 7], [4, 8, 15]);
        assert!(add_smoke_source(&mut w, smoke, low, 2000.0, 0.75).is_some());
        assert!(
            add_smoke_source(&mut w, smoke, high, 1000.5, 0.25).is_none(),
            "3000.5 K/s in one layer"
        );
        assert!(
            add_smoke_source(&mut w, smoke, high, 1000.0, 0.5).is_none(),
            "1.25 kg/m³/s"
        );
        assert!(
            add_smoke_source(&mut w, smoke, high, 1000.0, 0.25).is_some(),
            "both limits met"
        );
        // 256 + 256 cells of the box's 512 are covered
        let last = one_cell([0, 0, 15]);
        assert!(
            add_smoke_source(&mut w, smoke, last, 1.0, 0.0).is_none(),
            "one cell more"
        );

        let mut w = film_world(9.80665, 8);
        let smoke = add_smoke_box(&mut w, [4; 3], 0.01, false).expect("a box");
        assert!(add_smoke_source(&mut w, smoke, one, 3000.0, 1.0).is_some());
        step_n(&mut w, Fix128::from_ratio(1, 60), 1);
        let after = w.state_digest();
        assert!(
            add_smoke_source(&mut w, smoke, one_cell([0; 3]), 1.0, 0.0).is_none(),
            "it has stepped"
        );
        assert_eq!(w.state_digest(), after);
        assert!(
            add_smoke_puff(&mut w, smoke, one, 1.0, 0.0).is_some(),
            "a puff goes in at any time"
        );
    }

    /// A puff that one of its cells cannot take leaves the other cells as they were: 2⁶⁰ quanta
    /// are 2²⁸ K, so one cell filled to 1000 K under that takes one puff of 1000 K and no second.
    #[test]
    fn a_puff_is_all_or_nothing() {
        let mut w = film_world(9.80665, 8);
        let smoke = add_smoke_box(&mut w, [4; 3], 0.01, false).expect("a box");
        w.with_participant_mut::<SmokePlume, _>(smoke, |s| {
            s.set_initial(3, 3, 3, MAX_CELL_QUANTA - (1000 << HEAT_QUANTUM_BITS), 0)
        })
        .expect("the smoke")
        .expect("inside the grid");
        let whole = cells_from([0; 3], [4; 3]);
        assert!(add_smoke_puff(&mut w, smoke, whole, 1000.0, 0.5).is_some());
        let before = w.state_digest();
        assert!(add_smoke_puff(&mut w, smoke, whole, 1.0, 0.5).is_none());
        assert_eq!(w.state_digest(), before);
    }

    /// A smoke that leaves its range stops the step and the world stays as it was, here for a step
    /// of 9 s (1080 parts of 1/120 s, over the 1024 the law takes) and for air heated so far that
    /// a part moves it more than 32 cells; the world then goes on.
    #[test]
    fn a_step_the_smoke_refuses_is_taken_back() {
        let mut w = film_world(9.80665, 8);
        let smoke = add_smoke_box(&mut w, [4, 8, 4], 0.01, true).expect("a box");
        let at = cells_from([1, 1, 1], [3, 2, 3]);
        assert!(add_smoke_source(&mut w, smoke, at, 100.0, 0.1).is_some());
        step_n(&mut w, Fix128::from_ratio(1, 60), 5);
        let kept = w.snapshot_world();
        let refused = |w: &mut PhysicsWorld, dt: Fix128| {
            let before = w.snapshot_world();
            let e = step_world(w, dt).expect_err("the smoke refuses");
            assert!(e.unchanged && e.film.is_none(), "{:?}", e.error);
            assert!(w.fault().is_none() && w.snapshot_world() == before);
        };
        refused(&mut w, Fix128::from_int(9));
        step_n(&mut w, Fix128::from_int(8), 1);
        w.restore_world(&kept).expect("its own snapshot");
        for _ in 0..8000 {
            assert!(add_smoke_puff(&mut w, smoke, at, 1000.0, 0.0).is_some());
        }
        refused(&mut w, Fix128::from_ratio(1, 60));
        refused(&mut w, Fix128::from_ratio(1, 60));
        w.restore_world(&kept).expect("its own snapshot");
        step_n(&mut w, Fix128::from_ratio(1, 60), 5);
    }

    /// Golden (changed on purpose only, with its twin in tests/js/bindings.test.mjs): an open box
    /// with two sources and two puffs and a closed one, 60 steps.
    #[test]
    fn a_mixed_smoke_ends_on_the_pinned_digest() {
        let mut w = film_world(9.80665, 8);
        w.config.iterations = 4;
        w.config.damping_rate = -Fix128::from_ratio(99, 100).ln() * Fix128::from_int(60);
        let open = add_smoke_box(&mut w, [8, 8, 4], 0.01, true).expect("an open box");
        let shut = add_smoke_box(&mut w, [4, 4, 16], 0.02, false).expect("a closed box");
        let floor = cells_from([2, 0, 1], [6, 1, 3]);
        assert!(add_smoke_source(&mut w, open, floor, 700.0, 0.05).is_some());
        assert!(add_smoke_source(&mut w, open, one_cell([1, 3, 2]), 0.0, 0.3).is_some());
        assert!(add_smoke_source(&mut w, shut, one_cell([2, 1, 9]), 1500.0, 0.2).is_some());
        for n in 0..60 {
            if n == 7 {
                let near = cells_from([5, 2, 0], [7, 4, 2]);
                assert!(add_smoke_puff(&mut w, open, near, 35.5, 0.01).is_some());
            }
            if n == 20 {
                assert!(add_smoke_puff(&mut w, shut, one_cell([1, 2, 3]), 0.0, 0.7).is_some());
            }
            step_n(&mut w, Fix128::from_f64(1.0 / 60.0), 1);
        }
        let hex: String = w
            .state_digest()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            hex,
            "8aa2dfb234520e3dfad23d1d0536a7ab7f99134a1091f56f34a8fed6e77dece2"
        );
    }
}
