//! The fluid of the module [`crate::fluid`] in doubles, as a second law with an identifier of its own.
//!
//! Not built yet: every way in refuses with [`FluidF64Refusal::NotBuilt`].

use crate::fluid::{Fluid, FluidConfig};
use crate::fluid_boundary_map::BoundaryMap;
use crate::math::{Fix128, Vec3Fix};
use crate::sdf_collider::SdfCollider;

/// The identifier of this law's results, folded from the digests of its own pinned scenes. Zeros until it is built.
pub const FLUID_F64_SEMANTICS_ID: [u8; 32] = [0; 32];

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
    /// a kernel radius other than 0.106 m or a rest spacing other than half of it
    Kernel,
    /// a rest density other than 1,000 kg/m^3, or a mass that is not the rest lattice's
    Density,
    /// more than 250 particles
    Particles,
    /// friction at the floor
    Friction,
    /// no solid, or more than one
    Solids,
    /// a solid that is seen not to be a level floor at the height given (where it is asked: [`FluidF64::new`])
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
    /// The law is not built yet
    NotBuilt,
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
/// one column. It starts 8 steps under the surface, not at the kernel radius, which is a little more than 8 steps
/// because the step is a rounded quotient. At node 8 the kernel ends, so both are 0 there without reading the map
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

/// A block of at most 250 particles on one level floor, stepped in doubles
#[derive(Clone, Debug)]
pub struct FluidF64 {
    never: core::convert::Infallible,
}

impl FluidF64 {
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
        _config: &FluidConfig,
        _floor: &SdfCollider,
        _height: Fix128,
        _places: &[[f64; 3]],
        _speeds: &[[f64; 3]],
    ) -> Result<Self, FluidF64Refusal> {
        Err(FluidF64Refusal::NotBuilt)
    }

    /// The state of `fluid`, whose one solid is a level floor at `height`, taken over into this law
    ///
    /// # Errors
    ///
    /// Whatever this law does not take, by name
    pub fn taking_over(_fluid: &Fluid, _height: Fix128) -> Result<Self, FluidF64Refusal> {
        Err(FluidF64Refusal::NotBuilt)
    }

    /// One step. `dt` is 1/60 s.
    ///
    /// # Errors
    ///
    /// By name; the state is then the one before the step, bit for bit
    pub fn step(&mut self, _dt: Fix128) -> Result<(), FluidF64Refusal> {
        match self.never {}
    }

    /// Adds a change to the speed of every particle, for a force from outside over one step
    ///
    /// # Errors
    ///
    /// A number of changes other than the particles', or a number that is not finite; then nothing is changed
    pub fn add_speeds(&mut self, _changes: &[[f64; 3]]) -> Result<(), FluidF64Refusal> {
        match self.never {}
    }

    /// The places (m)
    #[must_use]
    pub fn places(&self) -> &[[f64; 3]] {
        match self.never {}
    }

    /// The speeds (m/s)
    #[must_use]
    pub fn speeds(&self) -> &[[f64; 3]] {
        match self.never {}
    }

    /// The densities (kg/m^3) read in the last pass of the last step
    #[must_use]
    pub fn densities(&self) -> &[f64] {
        match self.never {}
    }

    /// What the floor gave the body in the last step (N s)
    #[must_use]
    pub fn floor_impulse(&self) -> [f64; 3] {
        match self.never {}
    }

    /// The pairs nearer than the kernel that the last step used, in each of its four passes and in viscosity and
    /// cohesion
    #[must_use]
    pub fn pairs(&self) -> [usize; 5] {
        match self.never {}
    }

    /// The state with the identifier of this law, to be taken by [`Self::load`]
    #[must_use]
    pub fn store(&self) -> Vec<u8> {
        match self.never {}
    }

    /// Takes a stored state in place of this body's, whose configuration and floor stay
    ///
    /// # Errors
    ///
    /// A state without the identifier of this law, with another one or of another length; then nothing is changed
    pub fn load(&mut self, _bytes: &[u8]) -> Result<(), FluidF64Refusal> {
        match self.never {}
    }
}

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

    /// The column is that of the crate's map, bit for bit, though this map starts at node -44 and the column at -8.
    /// Both starts are whole steps from the surface: the kernel radius itself is no such start, because the step is a
    /// rounded quotient and 8 steps are a little shorter
    #[test]
    fn the_column_has_the_stored_nodes_of_the_map() {
        let step = map_step();
        let node = |k: i64| step * Fix128::from_int(k);
        let h = Fix128::from_ratio(KERNEL, 1000);
        assert_eq!(
            (h / step + Fix128::ONE.half()).floor(),
            Fix128::from_int(REACH)
        );
        let map = BoundaryMap::from_sdf(
            &level(),
            Vec3Fix::new(node(-1), node(-44), node(-1)),
            Vec3Fix::new(node(1), node(12), node(1)),
            step,
            Fix128::from_int(1000),
            h,
        )
        .expect("a field without walls");
        let is = column(&level(), Fix128::ZERO).expect("a level floor");
        let (mut compared, mut other) = (0, 0);
        for (k, is) in (-8_i64..=8).zip(is) {
            let (rho, grad) = map.node(1, (k + 44) as usize, 1);
            for (is, there) in is.into_iter().zip([rho.to_f64(), grad.y.to_f64()]) {
                compared += 1;
                other += usize::from(is.to_bits() != there.to_bits());
            }
        }
        println!(
            "COLUMN {compared} numbers compared, {other} differ, ends {:?} {:?}",
            is[0], is[16]
        );
        assert_eq!([compared, other], [34, 0]);
        assert_eq!(
            is[16].map(f64::to_bits),
            [0; 2],
            "the kernel ends at node 8"
        );
        assert!(is[0][0] > 1000.0 && is[15][0] > 0.0 && is[15][1] < 0.0);
    }
}
