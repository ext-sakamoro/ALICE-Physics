//! The fluid of the module [`crate::fluid`] in doubles, as a second law with an identifier of its own.
//!
//! Not built yet: every way in refuses with [`FluidF64Refusal::NotBuilt`].

use crate::fluid::{Fluid, FluidConfig};
use crate::math::Fix128;
use crate::sdf_collider::SdfCollider;

/// The identifier of this law's results, folded from the digests of its own pinned scenes. Zeros until it is built.
pub const FLUID_F64_SEMANTICS_ID: [u8; 32] = [0; 32];

/// What a stored state begins with, in front of the identifier
pub const FLUID_F64_STATE_MARK: [u8; 8] = *b"fluidf64";

/// One of the four sizes the bound of the momentum rests on, or a depth
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FluidF64Size {
    /// a place on one axis, at most 5 m
    Place,
    /// a speed on one axis, at most 8 m/s
    Speed,
    /// the sum of the absolute pair corrections of one particle in one pass on one axis, at most the kernel radius
    Corrections,
    /// the floor's push of one particle in one pass on one axis, at most the kernel radius
    FloorPush,
    /// the sum of the absolute viscosity and cohesion terms of one particle on one axis, at most 24 m/s
    Bonds,
    /// how far a centre is under the floor at the beginning of a step, at most 1e-6 m
    Depth,
    /// how far a centre is under the floor when its density is read, at most the lower end of the floor's column
    ColumnDepth,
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
