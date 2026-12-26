//! The fluid of the module [`crate::fluid`] in doubles, as a second law with an identifier of its own.
//!
//! It steps one small block of particles on one level floor without friction. It is not a replacement: the law in fixed
//! point stays as it is, with its identifier, and takes everything this one refuses. The two do not give the same bits.
//!
//! # MODEL
//!
//! **Equations.** Those of the MODEL of [`crate::fluid`], for its one step without substeps and its four passes: speeds
//! take the pull, places are predicted, each pass rebuilds the pairs and moves all particles at once by
//! `dx_i = (m / rho_0) sum_j (lambda_i + lambda_j) grad W_ij` and the floor's `lambda_i grad rho_B / rho_0`; the speeds are
//! `(p - x) / dt`, a centre under the floor is put on it and loses its speed across it, then viscosity and cohesion act
//! on the speeds. A term is worked out once for a pair and given to both sides with opposite signs.
//!
//! **Equations: the floor.** Density and slope of the level floor come from the crate's own map
//! ([`crate::fluid_boundary_map`]), of which one column is kept: over a level floor all columns are the same and nothing
//! acts sideways. It has 17 nodes, from one kernel radius under the surface (node -8) to one over it (node 8). At and
//! below node -8 the whole kernel lies in the floor and node -8 is read as it is, however deep; at and above node 8 both
//! are 0. The column is a map that starts at node -8, 8 whole steps under the surface. For starts at a whole node from
//! -60 to -8 and for one at the kernel radius the 34 numbers are the same bit for bit; nothing is said about other
//! starts. At node 8 this law differs from
//! [`crate::fluid_boundary_map::BoundaryMap::sample`] by one unit of 2^-64 of node 7: `sample` places a point by a
//! rounded `1 / step` and can land one unit short, where the kernel has already ended.
//!
//! A floor is taken only if its column is the one of a level floor, bit for bit; any other is refused as not level. For
//! a height given by the solid's position nothing is lost. A field with the height inside its formula answers in `f32`:
//! below 2^17 m (131,072 m) `f32` steps by at most 1/128 m, less than the map's step of 0.01325 m, and the column is
//! right; from there on it depends on the height. A field has to answer exactly 0 at the surface. Asked are five upright
//! columns, over the middle and 5 m from it along both level axes: that the floor is level between them and beyond is the
//! caller's duty, an unevenness that none of them meets is not seen.
//!
//! **Units.** SI (m, s, kg).
//!
//! **Conservation.** Mass exactly. Momentum: every pair gives as much as it takes, up to the rounding of the sums. With
//! `u = 2^-53`, n particles, X the largest place after the speeds were added and after each pass, V the largest speed
//! after the pull, before the stop at the floor and at the end, C and F the sums over the passes of the largest sum of
//! pair corrections and of the largest push of the floor on one particle, B the largest sum of the terms of viscosity and
//! cohesion on one particle, the mean speed changes in a step by the pull and by what the floor gave, within
//!
//! ```text
//!   level     L = u (7 V + 300 X + 60 (n + 2) C + (n - 1) B)
//!   upright   L + u (240 n F + n V + 6 (60 F + V))
//! ```
//!
//! Energy is not conserved, as in the law in fixed point.
//!
//! **Range.** Settings outside the range are refused by name ([`FluidF64Unsupported`]): the step is 1/60 s, the kernel
//! 0.106 m, the rest density 1,000 kg/m^3, at most 250 particles, no friction. No step is refused for its speed, its
//! corrections or its depth. A place is taken up to 2^37 m from 0 on every axis: up to there no pair nearer than the
//! kernel can be missed, and nothing more is said. A step begins at most 1e-6 m under the floor. A step whose numbers
//! would leave this range is refused and leaves the state as it was. **Nothing is claimed about the truth of the motion**
//! once a particle goes farther than the kernel radius in one step (6.4 m/s) or is moved farther than it by the
//! corrections of one pass (0.106 m); short pushes against a body at rest reach 0.109 m too.
//!
//! The largest sizes seen in scenes of a body of 250 held together by a pull toward its middle (85 1/s^2), 20 starts of
//! each, 1.98 million steps, counted with the same equations in doubles before this module was written. They are what was
//! tried, not limits. In these scenes an upward push of at most 15 m/s^2 slowed the falling body, while held and after
//! the release, meant to bring it to the floor at about 1.5 m/s; without it the sizes at a landing, and the number of
//! loose particles, can be larger. Loose are the particles that no chain of neighbours nearer than 0.106 m links to the
//! largest group.
//!
//! | scene | speed m/s | corrections of a pass m | push of the floor m | loose at one time |
//! |---|---|---|---|---|
//! | dropped or thrown at up to 3.0 m/s | 7.1 | 0.105 | 0.116 | 1 |
//! | thrown down or slanting at 4.2 m/s | 12.0 | 0.181 | 0.136 | 7 |
//! | pushed eight times a second at 2.6 m/s, at rest | 3.2 | 0.109 | 0.090 | 0 |
//! | the same on top, at the landing or thrown aside | 6.4 | 0.115 | 0.143 | 0 |
//! | the same while it is thrown down or slanting | 15.9 | 0.245 | 0.144 | 13 |
//!
//! In all of them no particle was loose at the end.
//!
//! **Approximations.** Those of [`crate::fluid`] and of the map. **The pressure under a body at rest has not been checked
//! against `rho g (H - y)`**: that needs walls, which this law refuses, and a block without walls flows apart. In its
//! place stand the closed forms named below and the floor's push against the weight. Roundings: from the same
//! state, one step agrees with the law in fixed point within 1e-9 m and 5e-9 m/s in the 112 steps compared.
//!
//! **Validation.** `tests/analytic_fluid_f64.rs`: momentum against the bound above, all pairs counted without a list, one
//! step against the equations and against the law in fixed point with a bound carried through every operation, free fall,
//! the rest lattice's density, one drop pushed out of the floor, eight particles pressed together, the weight at rest, a
//! step far beyond all usual sizes, the density deep in the floor, and the pinned ends of two runs.
//! `tests/fluid_f64_state.rs`: what is refused, that a refusal changes nothing, storing, taking over.
//!
//! **Tiers.** L0 only.
//!
//! # Determinism
//!
//! Only `+ - * /`, comparisons and the square root of doubles, all rounded as IEEE 754 says, in an order
//! that the state alone gives: pairs run by the number of the first and then of the second particle, and those farther
//! than the kernel are left out before any sum, so the bits do not depend on when the list of pairs was made. No sum is
//! fused or reordered.
//!
//! Author: Moroya Sakamoto

use crate::fluid::{Fluid, FluidConfig};
use crate::fluid_boundary_map::BoundaryMap;
use crate::math::{Fix128, QuatFix, Vec3Fix};
use crate::sdf_collider::{ClosureSdf, SdfCollider};
use crate::semantics::hex32;

/// The runs whose ends are pinned, and the SHA-256 of all places and then all speeds at the end, as the doubles' bits
/// little-endian (`tests/analytic_fluid_f64.rs`)
pub const FLUID_F64_PINS: [(&str, [u8; 32]); 2] = [
    (
        "let go, 250",
        hex32("5910c2fb8a2255bc0527163af0ef04cdd8b79010e8da6988791dbd4f21845b7a"),
    ),
    (
        "thrown, 250",
        hex32("2771e3b05b31ffe831de119af27a76a33c1017b73d19a735649e302ee1108825"),
    ),
];

/// The identifier of this law's results: [`FLUID_F64_PINS`] folded as described in [`crate::semantics`]. It is not part
/// of [`crate::PHYSICS_SEMANTICS_ID`], which stands for the laws in fixed point.
pub const FLUID_F64_SEMANTICS_ID: [u8; 32] =
    hex32("1a3aa89cfb29b4ddb6a401acf473b93bf7f87ca97e8d9e50878df3815d34ac01");

/// What a stored state begins with, in front of the identifier
pub const FLUID_F64_STATE_MARK: [u8; 8] = *b"fluidf64";

/// A size that has a limit
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FluidF64Size {
    /// a place on one axis, at most 2^37 m from 0: up to there no pair nearer than the kernel can be missed. A step
    /// begins within it, and its passes end within it before a centre is stopped at the floor
    Place,
    /// how far a centre is under the floor at the beginning of a step, at most 1e-6 m
    Depth,
}

/// What of a configuration, a floor or a call this law does not take
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FluidF64Unsupported {
    /// a step other than 1/60 s
    Step,
    /// a number of substeps other than 1
    Substeps,
    /// a number of passes other than 4
    Passes,
    /// a kernel radius other than `Fix128::from_ratio(106, 1000)` or a rest spacing other than
    /// `Fix128::from_ratio(53, 1000)` (m), to the unit: twice the rounded spacing is one unit short and is not taken.
    /// [`FluidF64::config`] has both
    Kernel,
    /// a rest density other than 1,000 kg/m^3, or a mass that is not the rest lattice's
    Density,
    /// more than 250 particles
    Particles,
    /// friction at the floor
    Friction,
    /// no solid, or more than one
    Solids,
    /// a solid that is seen not to be a level floor at the height given (where it is asked: [`FluidF64::new`]). Its field
    /// has to answer exactly 0 at the surface: one whose height is a sum rounded another way in `f32`, or lies above
    /// 131,072 m inside the formula, looks level and is refused. Giving the height by the solid's position, with a field
    /// that is 0 at its own height 0, avoids both
    NotLevel,
    /// fixed boundary particles
    BoundaryParticles,
    /// a tank
    Tank,
    /// vorticity confinement
    Vorticity,
    /// a periodic axis
    Periodic,
    /// artificial pressure
    ArtificialPressure,
    /// a softening of the constraint that is not above 0: it keeps the divisor away from 0
    Softening,
    /// a relaxation other than 1
    Relaxation,
    /// damping of all speeds
    Damping,
    /// a pull that is not upright
    SidewaysPull,
    /// not as many speeds as places
    Speeds,
}

/// Why this law refused. The state is the one before the call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FluidF64Refusal {
    /// Something this law does not take
    Unsupported(FluidF64Unsupported),
    /// A place, speed or change of a speed that is no finite number, of this particle
    NotFinite {
        /// its number
        particle: usize,
    },
    /// A size beyond its limit
    TooLarge {
        /// which size
        size: FluidF64Size,
        /// its value
        value: f64,
        /// the particle's number
        particle: usize,
    },
    /// A stored state without the identifier of this law
    NoIdentifier,
    /// A stored state with the identifier of another law
    OtherIdentifier,
    /// A stored state that ends too early or goes on too long
    Length,
}

impl core::fmt::Display for FluidF64Refusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "fluid in doubles: {self:?}")
    }
}

/// Kernel radius and rest spacing (mm), and the steps of the floor's map to a rest spacing, as [`Fluid`] has them
const KERNEL: i64 = 106;
const SPACING: i64 = 53;
const STEPS_TO_A_SPACING: i64 = 4;
/// Rest density (kg/m^3)
const DENSITY: i64 = 1000;
/// The steps to a kernel radius: the floor's column has this many nodes under the surface and as many over it
const REACH: i64 = KERNEL / SPACING * STEPS_TO_A_SPACING;
const NODES: usize = 2 * REACH as usize + 1;

/// The step of the floor's map
fn map_step() -> Fix128 {
    Fix128::from_ratio(SPACING, 1000) / Fix128::from_int(STEPS_TO_A_SPACING)
}

/// Density of the floor and its slope upward at the nodes -8 to 8 of a level floor at `height`: the crate's own map over
/// one column. It starts 8 steps under the surface. At node 8 the kernel ends, so both are 0 there without reading the map
fn column(floor: &SdfCollider, height: Fix128) -> Result<[[f64; 2]; NODES], FluidF64Refusal> {
    let step = map_step();
    let lowest = height - step * Fix128::from_int(REACH);
    let map = BoundaryMap::from_sdf(
        floor,
        Vec3Fix::new(Fix128::ZERO, lowest, Fix128::ZERO),
        Vec3Fix::new(step, height + step * Fix128::from_int(REACH), step),
        step,
        Fix128::from_int(DENSITY),
        Fix128::from_ratio(KERNEL, 1000),
    )
    .map_err(|_| FluidF64Refusal::Unsupported(FluidF64Unsupported::NotLevel))?;
    let mut nodes = [[0.0; 2]; NODES];
    for (k, to) in nodes.iter_mut().enumerate().take(NODES - 1) {
        let (rho, grad) = map.node(0, k, 0);
        *to = [rho.to_f64(), grad.y.to_f64()];
    }
    Ok(nodes)
}

/// The column over a level floor, the one every floor has to have, bit for bit
fn level_column() -> Result<[[f64; 2]; NODES], FluidF64Refusal> {
    let field = ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0));
    let level = SdfCollider::new_static(Box::new(field), Vec3Fix::ZERO, QuatFix::IDENTITY)
        .map_err(|_| FluidF64Refusal::Unsupported(FluidF64Unsupported::NotLevel))?;
    column(&level, Fix128::ZERO)
}

/// The one step (s) and its inverse
const DT: f64 = 1.0 / 60.0;
const PER_DT: f64 = 60.0;
const PASSES: usize = 4;
const MOST_PARTICLES: usize = 250;
/// How far from 0 a place may be on one axis, 2^37 m, and how far under the floor a step may begin (m)
const FARTHEST: f64 = 137_438_953_472.0;
const DEEPEST: f64 = 1e-6;
/// How far from the middle the floor is asked (m)
const ASIDE: i64 = 5;

type V3 = [f64; 3];

/// What does not change from step to step
#[derive(Clone, Debug)]
struct Law {
    h: f64,
    h_sq: f64,
    /// the squared reach of the list, kernel and margin
    reach_sq: f64,
    /// the squared way up to which the list stays
    still_sq: f64,
    /// the factors of the density kernel and of the slope
    w: f64,
    g: f64,
    mass: f64,
    /// mass over rest density, and one over the rest density
    vol: f64,
    per_rho: f64,
    /// a particle's own density
    own: f64,
    softening: f64,
    viscosity: f64,
    cohesion: f64,
    /// what the pull adds to the upright speed in a step
    fall: f64,
    height: f64,
    /// the height of node -8, and one over the map's step
    lowest: f64,
    per_step: f64,
    nodes: [[f64; 2]; NODES],
}

impl Law {
    fn new(
        config: &FluidConfig,
        floor: &SdfCollider,
        height: Fix128,
    ) -> Result<Self, FluidF64Refusal> {
        if let Some(not) = not_taken(config) {
            return Err(FluidF64Refusal::Unsupported(not));
        }
        if !is_level(floor, height) {
            return Err(FluidF64Refusal::Unsupported(FluidF64Unsupported::NotLevel));
        }
        // The place a field is asked at is turned into f64 and then `f32`, and so is a height inside its formula. From
        // 2^17 = 131,072 m on `f32` steps by 1/64 m, more than the map's step of 0.01325 m, so two nodes can become one
        // number: the field then answers 0 at both and the column is not a level floor's. `is_level` cannot see it, what
        // it allows grows with the height. The column itself is compared, which needs no limit for the height
        let nodes = column(floor, height)?;
        let bits = |of: [[f64; 2]; NODES]| of.map(|node| node.map(f64::to_bits));
        if bits(nodes) != bits(level_column()?) {
            return Err(FluidF64Refusal::Unsupported(FluidF64Unsupported::NotLevel));
        }
        // the softening as the law in fixed point has it
        let softening = config.epsilon * Fluid::new(Vec::new(), *config).reference_gradient_sq();
        let (h, rho) = (config.kernel_radius.to_f64(), config.rest_density.to_f64());
        let mass = config.particle_mass.to_f64();
        let h3 = h * h * h;
        let w = 315.0 / (64.0 * core::f64::consts::PI * h3 * h3 * h3);
        let margin = 0.2 * h;
        let step = map_step();
        Ok(Self {
            h,
            h_sq: h * h,
            reach_sq: (h + margin) * (h + margin),
            still_sq: margin * margin * 0.25 * 0.98,
            w,
            g: -45.0 / (core::f64::consts::PI * h3 * h3),
            mass,
            vol: mass / rho,
            per_rho: 1.0 / rho,
            own: mass * w * h3 * h3,
            softening: softening.to_f64(),
            viscosity: config.viscosity.to_f64() * mass / rho,
            cohesion: config.surface_tension.to_f64() * DT * mass / rho,
            fall: config.gravity.y.to_f64() * DT,
            height: height.to_f64(),
            lowest: (height - step * Fix128::from_int(REACH)).to_f64(),
            per_step: 1.0 / step.to_f64(),
            nodes,
        })
    }

    /// Density and slope of the floor at a height: node -8 at and below it, 0 at and above node 8
    fn floor_at(&self, y: f64) -> [f64; 2] {
        let f = (y - self.lowest) * self.per_step;
        let f = if f < 0.0 { 0.0 } else { f };
        if f >= (NODES - 1) as f64 {
            return [0.0; 2];
        }
        let k = f as usize;
        let t = f - k as f64;
        let (a, b) = (self.nodes[k], self.nodes[k + 1]);
        [a[0] * (1.0 - t) + b[0] * t, a[1] * (1.0 - t) + b[1] * t]
    }
}

/// What of a configuration this law does not take
fn not_taken(of: &FluidConfig) -> Option<FluidF64Unsupported> {
    use FluidF64Unsupported as Not;
    let (kernel, spacing) = (
        Fix128::from_ratio(KERNEL, 1000),
        Fix128::from_ratio(SPACING, 1000),
    );
    let density = Fix128::from_int(DENSITY);
    [
        (of.substeps != 1, Not::Substeps),
        (of.iterations != PASSES, Not::Passes),
        (
            of.kernel_radius != kernel || of.rest_spacing != spacing,
            Not::Kernel,
        ),
        (
            of.rest_density != density
                || of.particle_mass != FluidConfig::lattice_mass(density, kernel, spacing),
            Not::Density,
        ),
        (!of.vorticity_strength.is_zero(), Not::Vorticity),
        (of.periodic.iter().any(Option::is_some), Not::Periodic),
        (!of.artificial_pressure.is_zero(), Not::ArtificialPressure),
        (of.epsilon <= Fix128::ZERO, Not::Softening),
        (of.relaxation != Fix128::ONE, Not::Relaxation),
        (!of.damping_rate.per_second().is_zero(), Not::Damping),
        (
            !of.gravity.x.is_zero() || !of.gravity.z.is_zero(),
            Not::SidewaysPull,
        ),
    ]
    .into_iter()
    .find_map(|(is, not)| is.then_some(not))
}

/// Whether the field answers as a level floor at `height` in five upright columns, at every node of the floor's column.
/// Every comparison asks whether the answer is within, so an answer that is no number is not. The field answers in
/// `f32`, whose rounding grows with the height
fn is_level(floor: &SdfCollider, height: Fix128) -> bool {
    let within = 4.0 * f64::from(f32::EPSILON) * (1.0 + height.to_f64().abs());
    let upright = 4.0 * f64::from(f32::EPSILON);
    let step = map_step();
    [(0, 0), (ASIDE, 0), (-ASIDE, 0), (0, ASIDE), (0, -ASIDE)]
        .into_iter()
        .all(|(x, z)| {
            (-REACH..=REACH).all(|k| {
                let over = step * Fix128::from_int(k);
                let at = Vec3Fix::new(Fix128::from_int(x), height + over, Fix128::from_int(z));
                let (x, y, z) = floor.world_to_local(at);
                if crate::sdf_collider::walled_refusal(&*floor.field).is_some() {
                    return false;
                }
                let distance = f64::from(floor.field.distance(x, y, z) * floor.scale_f32);
                let (a, b, c) = floor.field.normal(x, y, z);
                if !(a.is_finite() && b.is_finite() && c.is_finite()) {
                    return false;
                }
                let n = floor.local_normal_to_world(a, b, c);
                (distance - over.to_f64()).abs() <= within
                    && n.x.to_f64().abs() <= upright
                    && n.z.to_f64().abs() <= upright
                    && (n.y.to_f64() - 1.0).abs() <= upright
            })
        })
}

/// Refuses a place that is no number or beyond 2^37 m on an axis
fn within(particle: usize, place: &V3) -> Result<(), FluidF64Refusal> {
    for &value in place {
        if !(-FARTHEST..=FARTHEST).contains(&value) {
            return Err(if value.is_finite() {
                FluidF64Refusal::TooLarge {
                    size: FluidF64Size::Place,
                    value,
                    particle,
                }
            } else {
                FluidF64Refusal::NotFinite { particle }
            });
        }
    }
    Ok(())
}

/// The one check of every way into this law, a new body, one taken over and a stored one: how many, whether all are
/// numbers, how far out and how deep under the floor. So every state that is held is inside the limits, and in a step
/// the one check after its last pass is enough
fn enter(places: &[V3], speeds: &[V3], height: f64) -> Result<(), FluidF64Refusal> {
    if places.len() > MOST_PARTICLES {
        return Err(FluidF64Refusal::Unsupported(FluidF64Unsupported::Particles));
    }
    if places.len() != speeds.len() {
        return Err(FluidF64Refusal::Unsupported(FluidF64Unsupported::Speeds));
    }
    for (particle, (place, speed)) in places.iter().zip(speeds).enumerate() {
        within(particle, place)?;
        if !speed.iter().all(|c| c.is_finite()) {
            return Err(FluidF64Refusal::NotFinite { particle });
        }
        let value = height - place[1];
        if value > DEEPEST {
            return Err(FluidF64Refusal::TooLarge {
                size: FluidF64Size::Depth,
                value,
                particle,
            });
        }
    }
    Ok(())
}

/// The room a step works in. Nothing of it is part of the state: the list of pairs only spares looking at those that are
/// too far apart, and which pairs are used, and in which order, does not depend on when it was made
#[derive(Clone, Debug)]
struct Room {
    /// the places and speeds the step works on, and the densities of its last pass
    p: Vec<V3>,
    u: Vec<V3>,
    rho: Vec<f64>,
    /// the places the list was made at
    listed: Vec<V3>,
    /// the list: the partners of particle i are `to[from[i]..from[i + 1]]`, all greater than i, rising
    to: Vec<u32>,
    from: Vec<usize>,
    /// the pairs of it nearer than the kernel, the same way
    j: Vec<u32>,
    at: Vec<usize>,
    /// per pair: difference of the places (then the slope), its square, density, factor of the slope, squared gradient
    d: Vec<V3>,
    r2: Vec<f64>,
    w: Vec<f64>,
    k: Vec<f64>,
    s: Vec<f64>,
    /// per particle: slope, density, sum of the squared gradients
    sum: Vec<[f64; 5]>,
    lambda: Vec<f64>,
    push: Vec<f64>,
    change: Vec<V3>,
    /// for making the list: the places by axis, the squared distances from one particle
    axis: [Vec<f64>; 3],
    far: Vec<f64>,
}

impl Room {
    fn new(n: usize) -> Self {
        let none = || vec![0.0; n];
        Self {
            p: vec![[0.0; 3]; n],
            u: vec![[0.0; 3]; n],
            rho: none(),
            listed: Vec::new(),
            to: Vec::new(),
            from: vec![0; n + 1],
            j: Vec::new(),
            at: vec![0; n + 1],
            d: Vec::new(),
            r2: Vec::new(),
            w: Vec::new(),
            k: Vec::new(),
            s: Vec::new(),
            sum: vec![[0.0; 5]; n],
            lambda: none(),
            push: none(),
            change: vec![[0.0; 3]; n],
            axis: [none(), none(), none()],
            far: none(),
        }
    }

    /// Whether the list may lack no pair nearer than the kernel. With `e_i` = how far particle i has moved since the
    /// list was made, less any one vector for all, a pair's difference has changed by `e_i - e_j`, by at most
    /// `|e_i| + |e_j|`. While every `|e_i|` is below half the margin, a pair left out, farther than kernel + margin
    /// then, is farther than the kernel now. The vector taken is the middle of the box of all moves, so the body's own
    /// way does not count. The limit is 1 % below half the margin, 1.065e-4 m: more than the rounding for places up to
    /// 2^37 m. A number that is none makes the comparison false
    fn list_stays(&self, law: &Law) -> bool {
        if self.listed.len() != self.p.len() {
            return false;
        }
        let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
        for (p, l) in self.p.iter().zip(&self.listed) {
            for c in 0..3 {
                let d = p[c] - l[c];
                lo[c] = if d < lo[c] { d } else { lo[c] };
                hi[c] = if d > hi[c] { d } else { hi[c] };
            }
        }
        let mid = [0, 1, 2].map(|c| (lo[c] + hi[c]) * 0.5);
        self.p.iter().zip(&self.listed).all(|(p, l)| {
            let d = [0, 1, 2].map(|c| p[c] - l[c] - mid[c]);
            d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < law.still_sq
        })
    }

    /// The pairs nearer than the kernel, each once, by the number of the first and then of the second: how many
    fn find_pairs(&mut self, law: &Law) -> usize {
        if !self.list_stays(law) {
            self.make_list(law);
        }
        let mut m = 0;
        for (i, a) in self.p.iter().enumerate() {
            self.at[i] = m;
            for &j in &self.to[self.from[i]..self.from[i + 1]] {
                let b = self.p[j as usize];
                let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                self.j[m] = j;
                self.d[m] = d;
                self.r2[m] = r2;
                m += usize::from(r2 < law.h_sq);
            }
        }
        self.at[self.p.len()] = m;
        m
    }

    fn make_list(&mut self, law: &Law) {
        let n = self.p.len();
        self.listed.clone_from(&self.p);
        for (i, p) in self.p.iter().enumerate() {
            for (axis, c) in self.axis.iter_mut().zip(p) {
                axis[i] = *c;
            }
        }
        self.to.clear();
        for (i, at) in self.p.iter().enumerate() {
            self.from[i] = self.to.len();
            let far = &mut self.far[..n - 1 - i];
            let [xs, ys, zs] = &self.axis;
            for (((f, x), y), z) in far
                .iter_mut()
                .zip(&xs[i + 1..])
                .zip(&ys[i + 1..])
                .zip(&zs[i + 1..])
            {
                let d = [at[0] - x, at[1] - y, at[2] - z];
                *f = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            }
            for (j, f) in far.iter().enumerate() {
                if *f < law.reach_sq {
                    self.to.push((i + 1 + j) as u32);
                }
            }
        }
        self.from[n] = self.to.len();
        let room = self.to.len();
        self.j.resize(room, 0);
        self.d.resize(room, [0.0; 3]);
        for of in [&mut self.r2, &mut self.w, &mut self.k, &mut self.s] {
            of.resize(room, 0.0);
        }
    }

    /// One pass of the density constraint over all particles at once: how many pairs. The floor's push is added to
    /// `given` (m), the same number that is added to the place
    fn pass(&mut self, law: &Law, given: &mut f64) -> usize {
        let m = self.find_pairs(law);
        {
            let (w, k, s) = (&mut self.w[..m], &mut self.k[..m], &mut self.s[..m]);
            for (((r2, w), k), s) in self.r2[..m].iter().zip(w).zip(k).zip(s) {
                let d = law.h_sq - r2;
                *w = law.mass * (law.w * d * d * d);
                let r = r2.sqrt();
                let e = law.h - r;
                let g = law.g * e * e;
                let of = g / r;
                // two centres on one place have no direction between them
                *k = if *r2 > 0.0 { of } else { 0.0 };
                let g = if *r2 > 0.0 { g * law.vol } else { 0.0 };
                *s = g * g;
            }
        }
        for (d, k) in self.d[..m].iter_mut().zip(&self.k[..m]) {
            *d = d.map(|c| c * *k);
        }
        self.sum.fill([0.0, 0.0, 0.0, law.own, 0.0]);
        for i in 0..self.p.len() {
            let row = self.at[i]..self.at[i + 1];
            let mut a = self.sum[i];
            for (((&j, d), w), s) in self.j[row.clone()]
                .iter()
                .zip(&self.d[row.clone()])
                .zip(&self.w[row.clone()])
                .zip(&self.s[row])
            {
                let b = &mut self.sum[j as usize];
                for c in 0..3 {
                    a[c] += d[c];
                    b[c] -= d[c];
                }
                a[3] += *w;
                b[3] += *w;
                a[4] += *s;
                b[4] += *s;
            }
            self.sum[i] = a;
        }
        for ((((p, sum), push), rho), lambda) in self
            .p
            .iter()
            .zip(&self.sum)
            .zip(&mut self.push)
            .zip(&mut self.rho)
            .zip(&mut self.lambda)
        {
            let floor = law.floor_at(p[1]);
            *rho = sum[3] + floor[0];
            *push = floor[1] * law.per_rho;
            let g = [sum[0] * law.vol, sum[1] * law.vol + *push, sum[2] * law.vol];
            let s = sum[4] + (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
            let over = *rho * law.per_rho - 1.0;
            // a density that is no number is not below the rest density and goes on into the place
            let over = if over < 0.0 { 0.0 } else { over };
            *lambda = if s == 0.0 {
                0.0
            } else {
                -over / (s + law.softening)
            };
        }
        self.change.fill([0.0; 3]);
        for i in 0..self.p.len() {
            let row = self.at[i]..self.at[i + 1];
            let (mut a, own) = (self.change[i], self.lambda[i]);
            for (&j, d) in self.j[row.clone()].iter().zip(&self.d[row]) {
                let j = j as usize;
                let k = own + self.lambda[j];
                let b = &mut self.change[j];
                for c in 0..3 {
                    let of = d[c] * k;
                    a[c] += of;
                    b[c] -= of;
                }
            }
            self.change[i] = a;
        }
        for (((p, change), push), lambda) in self
            .p
            .iter_mut()
            .zip(&self.change)
            .zip(&self.push)
            .zip(&self.lambda)
        {
            let floor = push * lambda;
            *given += floor;
            p[0] += change[0] * law.vol;
            p[1] += change[1] * law.vol + floor;
            p[2] += change[2] * law.vol;
        }
        m
    }

    /// Viscosity and cohesion, on the speeds: how many pairs
    fn bonds(&mut self, law: &Law) -> usize {
        let m = self.find_pairs(law);
        for ((k, w), r2) in self.k[..m]
            .iter_mut()
            .zip(&mut self.w[..m])
            .zip(&self.r2[..m])
        {
            let d = law.h_sq - r2;
            *w = law.w * d * d * d;
            let of = *w / r2.sqrt() * law.cohesion;
            *k = if *r2 > 0.0 { of } else { 0.0 };
        }
        self.change.fill([0.0; 3]);
        for i in 0..self.p.len() {
            let row = self.at[i]..self.at[i + 1];
            let (mut a, own) = (self.change[i], self.u[i]);
            for (((&j, d), w), k) in self.j[row.clone()]
                .iter()
                .zip(&self.d[row.clone()])
                .zip(&self.w[row.clone()])
                .zip(&self.k[row])
            {
                let j = j as usize;
                let w = *w * law.viscosity;
                let (other, b) = (self.u[j], &mut self.change[j]);
                for c in 0..3 {
                    let of = (other[c] - own[c]) * w - d[c] * *k;
                    a[c] += of;
                    b[c] -= of;
                }
            }
            self.change[i] = a;
        }
        for (u, d) in self.u.iter_mut().zip(&self.change) {
            for (u, d) in u.iter_mut().zip(d) {
                *u += d;
            }
        }
        m
    }
}

/// A block of at most 250 particles on one level floor, stepped in doubles
#[derive(Clone, Debug)]
pub struct FluidF64 {
    law: Law,
    x: Vec<V3>,
    v: Vec<V3>,
    densities: Vec<f64>,
    given: f64,
    pairs: [usize; PASSES + 1],
    room: Room,
}

impl FluidF64 {
    /// A configuration this law takes: kernel radius, spacing, density, mass, substeps and passes are the ones it is
    /// made for and have to stay. The upright pull, the viscosity, the cohesion and the softening are the caller's; they
    /// are those of [`FluidConfig::default`] here
    #[must_use]
    pub fn config() -> FluidConfig {
        let density = Fix128::from_int(DENSITY);
        let (kernel, spacing) = (
            Fix128::from_ratio(KERNEL, 1000),
            Fix128::from_ratio(SPACING, 1000),
        );
        FluidConfig {
            rest_density: density,
            kernel_radius: kernel,
            rest_spacing: spacing,
            particle_mass: FluidConfig::lattice_mass(density, kernel, spacing),
            substeps: 1,
            iterations: PASSES,
            vorticity_strength: Fix128::ZERO,
            ..FluidConfig::default()
        }
    }

    /// A body on the level floor `floor`, whose surface stands at `height`
    ///
    /// A field can only be asked at points. It is asked for its distance and its normal in five upright columns, over
    /// the middle and 5 m from it along both level axes, at every node of the floor's map in height; there the distance
    /// has to be the height above `height` and the normal upright. **That the floor is level between these points and
    /// beyond them is the caller's word**: a step, a hole or a wall that none of them meets is not seen.
    ///
    /// # Errors
    ///
    /// Whatever this law does not take, by name
    pub fn new(
        config: &FluidConfig,
        floor: &SdfCollider,
        height: Fix128,
        places: &[[f64; 3]],
        speeds: &[[f64; 3]],
    ) -> Result<Self, FluidF64Refusal> {
        let law = Law::new(config, floor, height)?;
        enter(places, speeds, law.height)?;
        Ok(Self::at(law, places.to_vec(), speeds.to_vec()))
    }

    /// The state of `fluid`, whose one solid is a level floor at `height`, taken over into this law. The floor is asked
    /// as in [`Self::new`].
    ///
    /// # Errors
    ///
    /// Whatever this law does not take, by name
    pub fn taking_over(fluid: &Fluid, height: Fix128) -> Result<Self, FluidF64Refusal> {
        use FluidF64Unsupported as Not;
        let no = |not| Err(FluidF64Refusal::Unsupported(not));
        if fluid.has_tank() {
            return no(Not::Tank);
        }
        if !fluid.boundary.is_empty() {
            return no(Not::BoundaryParticles);
        }
        let [solid] = fluid.solids() else {
            return no(Not::Solids);
        };
        if solid.frame().is_some() {
            return no(Not::Solids);
        }
        if !solid.friction().value().is_zero() {
            return no(Not::Friction);
        }
        let law = Law::new(&fluid.config, solid.sdf(), height)?;
        let doubles = |of: &[Vec3Fix]| -> Vec<V3> {
            of.iter()
                .map(|p| [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()])
                .collect()
        };
        let (x, v) = (doubles(&fluid.positions), doubles(&fluid.velocities));
        enter(&x, &v, law.height)?;
        Ok(Self::at(law, x, v))
    }

    fn at(law: Law, x: Vec<V3>, v: Vec<V3>) -> Self {
        let n = x.len();
        Self {
            law,
            x,
            v,
            densities: vec![0.0; n],
            given: 0.0,
            pairs: [0; PASSES + 1],
            room: Room::new(n),
        }
    }

    /// One step. `dt` is 1/60 s.
    ///
    /// # Errors
    ///
    /// By name; the state is then the one before the step, bit for bit, and can be read and stored. After a number that
    /// is not finite the same call would be refused again: take back what was added since the last step, load a stored
    /// state or make the body anew
    pub fn step(&mut self, dt: Fix128) -> Result<(), FluidF64Refusal> {
        if dt != Fix128::from_ratio(1, 60) {
            return Err(FluidF64Refusal::Unsupported(FluidF64Unsupported::Step));
        }
        // everything up to the end works in the room; the state is written once, at the end
        let (law, room) = (&self.law, &mut self.room);
        for (((p, u), x), v) in room.p.iter_mut().zip(&mut room.u).zip(&self.x).zip(&self.v) {
            *u = [v[0], v[1] + law.fall, v[2]];
            *p = [0, 1, 2].map(|c| x[c] + u[c] * DT);
        }
        let mut pairs = [0; PASSES + 1];
        let mut pushed = 0.0;
        for used in pairs.iter_mut().take(PASSES) {
            *used = room.pass(law, &mut pushed);
        }
        // The one check of a step, before the floor stops a centre: the stop would hide the place. No other can fail.
        // A number that is none in a pass stays in the place. Every state that is held is within the limit too
        // (`enter`), so a speed, 60 times a difference of two such places, is at most 1.7e13 m/s; what the floor gives
        // is a sum of at most 4 x 250 pushes and 250 speeds, and the settings come from fixed point, below 1e19, so
        // the speeds after viscosity and cohesion stay below 1e40 m/s
        for (particle, place) in room.p.iter().enumerate() {
            within(particle, place)?;
        }
        // the level floor: a centre below it is put on it and loses its speed across it
        let mut stopped = 0.0;
        for ((p, x), u) in room.p.iter_mut().zip(&self.x).zip(&mut room.u) {
            *u = [0, 1, 2].map(|c| (p[c] - x[c]) * PER_DT);
            if p[1] < law.height {
                stopped -= u[1];
                p[1] = law.height;
                u[1] = 0.0;
            }
        }
        pairs[PASSES] = room.bonds(law);
        self.given = pushed * PER_DT * law.mass + stopped * law.mass;
        self.pairs = pairs;
        core::mem::swap(&mut self.x, &mut room.p);
        core::mem::swap(&mut self.v, &mut room.u);
        core::mem::swap(&mut self.densities, &mut room.rho);
        Ok(())
    }

    /// Adds a change to the speed of every particle, for a force from outside over one step
    ///
    /// # Errors
    ///
    /// A number of changes other than the particles', or a number that is not finite; then nothing is changed
    pub fn add_speeds(&mut self, changes: &[[f64; 3]]) -> Result<(), FluidF64Refusal> {
        if changes.len() != self.v.len() {
            return Err(FluidF64Refusal::Unsupported(FluidF64Unsupported::Speeds));
        }
        for (particle, (v, by)) in self.v.iter().zip(changes).enumerate() {
            if !v.iter().zip(by).all(|(v, by)| (v + by).is_finite()) {
                return Err(FluidF64Refusal::NotFinite { particle });
            }
        }
        for (v, by) in self.v.iter_mut().zip(changes) {
            for (v, by) in v.iter_mut().zip(by) {
                *v += by;
            }
        }
        Ok(())
    }

    /// The places (m)
    #[must_use]
    pub fn places(&self) -> &[[f64; 3]] {
        &self.x
    }

    /// The speeds (m/s)
    #[must_use]
    pub fn speeds(&self) -> &[[f64; 3]] {
        &self.v
    }

    /// The densities (kg/m^3) read in the last pass of the last step, 0 before the first
    #[must_use]
    pub fn densities(&self) -> &[f64] {
        &self.densities
    }

    /// What the floor gave the body in the last step (N s). A level floor without friction gives nothing sideways
    #[must_use]
    pub fn floor_impulse(&self) -> [f64; 3] {
        [0.0, self.given, 0.0]
    }

    /// The pairs nearer than the kernel that the last step used, in each of its four passes and in viscosity and
    /// cohesion
    #[must_use]
    pub fn pairs(&self) -> [usize; 5] {
        self.pairs
    }

    /// The state with the identifier of this law, to be taken by [`Self::load`]: the mark, the identifier, the number of
    /// particles in 8 bytes, all places and all speeds, little-endian
    #[must_use]
    pub fn store(&self) -> Vec<u8> {
        let mut to = Vec::with_capacity(HEAD + 48 * self.x.len());
        to.extend(FLUID_F64_STATE_MARK);
        to.extend(FLUID_F64_SEMANTICS_ID);
        to.extend((self.x.len() as u64).to_le_bytes());
        for c in self.x.iter().chain(&self.v).flatten() {
            to.extend(c.to_bits().to_le_bytes());
        }
        to
    }

    /// Takes a stored state in place of this body's, whose configuration and floor stay. What the last step told,
    /// densities, impulse and pairs, is 0 until the next one, as in a new body
    ///
    /// # Errors
    ///
    /// A state without the identifier of this law, with another one or of another length, or with numbers this law does
    /// not take; then nothing is changed
    pub fn load(&mut self, bytes: &[u8]) -> Result<(), FluidF64Refusal> {
        let after = bytes
            .strip_prefix(&FLUID_F64_STATE_MARK)
            .ok_or(FluidF64Refusal::NoIdentifier)?;
        let id = after.get(..32).ok_or(FluidF64Refusal::NoIdentifier)?;
        if id != FLUID_F64_SEMANTICS_ID {
            return Err(FluidF64Refusal::OtherIdentifier);
        }
        let n = self.x.len();
        let numbers = after[32..]
            .strip_prefix(&(n as u64).to_le_bytes())
            .filter(|numbers| numbers.len() == 48 * n)
            .ok_or(FluidF64Refusal::Length)?;
        let mut all = numbers.chunks_exact(8).map(|b| {
            let mut of = [0; 8];
            of.copy_from_slice(b);
            f64::from_bits(u64::from_le_bytes(of))
        });
        let mut take = || -> Vec<V3> {
            (0..n)
                .map(|_| [0; 3].map(|_| all.next().unwrap_or(f64::NAN)))
                .collect()
        };
        let (x, v) = (take(), take());
        enter(&x, &v, self.law.height)?;
        *self = Self::at(self.law.clone(), x, v);
        Ok(())
    }
}

/// The bytes of a stored state in front of its numbers: mark, identifier, number of particles
const HEAD: usize = 48;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::QuatFix;
    use crate::sdf_collider::ClosureSdf;

    fn level() -> SdfCollider {
        SdfCollider::new_static(
            Box::new(ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0))),
            Vec3Fix::ZERO,
            QuatFix::IDENTITY,
        )
        .expect("a field without walls")
    }

    /// The column is that of the crate's map, bit for bit, whether that map starts at node -44 or at the kernel radius
    /// under the surface, 7 units of 2^-64 below node -8
    #[test]
    fn the_column_has_the_stored_nodes_of_the_map() {
        let step = map_step();
        let node = |k: i64| step * Fix128::from_int(k);
        let h = Fix128::from_ratio(KERNEL, 1000);
        assert_eq!(
            (h / step + Fix128::ONE.half()).floor(),
            Fix128::from_int(REACH)
        );
        let map = |lowest| {
            BoundaryMap::from_sdf(
                &level(),
                Vec3Fix::new(node(-1), lowest, node(-1)),
                Vec3Fix::new(node(1), node(12), node(1)),
                step,
                Fix128::from_int(1000),
                h,
            )
            .expect("a field without walls")
        };
        let maps = [(map(node(-44)), 44_i64), (map(Fix128::ZERO - h), 8)];
        let is = column(&level(), Fix128::ZERO).expect("a level floor");
        for (map, under) in &maps {
            let (mut compared, mut other) = (0, 0);
            for (k, is) in (-8_i64..=8).zip(is) {
                let (rho, grad) = map.node(1, (k + under) as usize, 1);
                for (is, there) in is.into_iter().zip([rho.to_f64(), grad.y.to_f64()]) {
                    compared += 1;
                    other += usize::from(is.to_bits() != there.to_bits());
                }
            }
            println!(
                "COLUMN {compared} numbers compared with a map from {under} nodes under the surface, {other} differ, ends {:?} {:?}",
                is[0], is[16]
            );
            assert_eq!([compared, other], [34, 0]);
        }
        assert_eq!(
            is[16].map(f64::to_bits),
            [0; 2],
            "the kernel ends at node 8"
        );
        assert!(is[0][0] > 1000.0 && is[15][0] > 0.0 && is[15][1] < 0.0);
    }

    /// Just below 2^17 m a field with the height inside its formula still has the column of a level floor, just above
    /// it no longer has and is refused; a height given by the solid's position is taken as far as 10,000 km
    #[test]
    fn a_floor_too_high_for_its_own_field_is_refused() {
        let inside = |height: f64| {
            let of = height as f32;
            SdfCollider::new_static(
                Box::new(ClosureSdf::new(
                    move |_, y, _| y - of,
                    |_, _, _| (0.0, 1.0, 0.0),
                )),
                Vec3Fix::ZERO,
                QuatFix::IDENTITY,
            )
            .expect("a field without walls")
        };
        let outside = |height: f64| {
            SdfCollider::new_static(
                Box::new(ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0))),
                Vec3Fix::new(Fix128::ZERO, Fix128::from_f64(height), Fix128::ZERO),
                QuatFix::IDENTITY,
            )
            .expect("a field without walls")
        };
        let is = column(&level(), Fix128::ZERO).expect("a level floor");
        let mut said = Vec::new();
        for (name, floor, height, taken) in [
            ("inside", inside(131_071.99), 131_071.99, true),
            ("inside", inside(131_072.008), 131_072.008, false),
            ("position", outside(131_072.008), 131_072.008, true),
            ("position", outside(1e7), 1e7, true),
        ] {
            let at = Fix128::from_f64(height);
            assert!(is_level(&floor, at), "refused before its column is read");
            let there = column(&floor, at).expect("a field without walls");
            let other = is
                .iter()
                .flatten()
                .zip(there.iter().flatten())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let body = FluidF64::new(
                &FluidF64::config(),
                &floor,
                at,
                &[[0.0, height + 1.0, 0.0]],
                &[[0.0; 3]],
            );
            let refused = matches!(
                body,
                Err(FluidF64Refusal::Unsupported(FluidF64Unsupported::NotLevel))
            );
            println!(
                "HIGH {name} {height} m: {other} of 34 numbers differ, taken {}, refused as not level {refused}",
                body.is_ok()
            );
            said.push([other == 0, body.is_ok(), !refused] == [taken; 3]);
        }
        assert_eq!(said, [true; 4]);
    }

    fn body() -> FluidF64 {
        let x: Vec<V3> = (0..27)
            .map(|i| [i % 3, i / 9, i / 3 % 3].map(|k| 0.02 + 0.05 * f64::from(k)))
            .collect();
        FluidF64::new(
            &FluidF64::config(),
            &level(),
            Fix128::ZERO,
            &x,
            &[[0.0; 3]; 27],
        )
        .expect("a body this law takes")
    }

    /// A number that is none, by each thing the step reads, is refused after the passes and leaves the state. No way in
    /// lets one through, so it is put into the body here
    #[test]
    fn a_number_that_is_none_does_not_pass_a_step() {
        type Put = fn(&mut FluidF64, f64);
        let ways: [(&str, Put); 6] = [
            ("place", |of, bad| of.x[5][0] = bad),
            ("height", |of, bad| of.x[5][1] = bad),
            ("speed", |of, bad| of.v[5][2] = bad),
            ("pull", |of, bad| of.law.fall = bad),
            ("the floor's density", |of, bad| {
                of.law.nodes.iter_mut().for_each(|n| n[0] = bad);
            }),
            ("the floor's slope", |of, bad| {
                of.law.nodes.iter_mut().for_each(|n| n[1] = bad);
            }),
        ];
        let mut tried = 0;
        for (name, put) in ways {
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                // a density of minus infinity is below the rest density and does nothing, as any density below it
                if name == "the floor's density" && bad < 0.0 {
                    continue;
                }
                let mut of = body();
                of.step(Fix128::from_ratio(1, 60)).expect("a step");
                put(&mut of, bad);
                let before = (
                    of.store(),
                    of.densities.clone(),
                    of.given.to_bits(),
                    of.pairs,
                );
                let is = of.step(Fix128::from_ratio(1, 60));
                assert!(
                    matches!(is, Err(FluidF64Refusal::NotFinite { .. })),
                    "{name} {bad}: {is:?}"
                );
                let after = (
                    of.store(),
                    of.densities.clone(),
                    of.given.to_bits(),
                    of.pairs,
                );
                assert_eq!(before, after, "{name} {bad}: the state after the refusal");
                tried += 1;
            }
        }
        assert_eq!(tried, 17);
    }
}
