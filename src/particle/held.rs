//! Drops that hang under an edge: [`ParticleSystem::step_with_held_drops`].

use super::{LandingEvent, LandingTarget, ParticleSystem, RunOff};
use crate::hanging_drop::{Carried, HoldRefusal, HoldRule, Holding, LimitBasis};
use crate::math::{Fix128, Vec3Fix};
use crate::rng::DeterministicRng;

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

/// What a target does with the parcels on it, and how it moves in this step.
#[derive(Clone, Copy, Default)]
pub struct HeldTarget<'a> {
    /// How it holds them.
    pub holding: Holding,
    /// Where a point of its surface lies after the step.
    pub motion: Option<&'a dyn Fn(Vec3Fix) -> Carried>,
}

impl core::fmt::Debug for HeldTarget<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HeldTarget")
            .field("holding", &self.holding)
            .field("moves", &self.motion.is_some())
            .finish()
    }
}

/// A drop that hangs.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldDrop {
    /// Index of its particle.
    pub particle: usize,
    /// Index of its target.
    pub target: usize,
    /// Where it hangs.
    pub place: Vec3Fix,
    /// The outward normal there.
    pub normal: Vec3Fix,
    /// Its mass (kg).
    pub mass: Fix128,
    /// The largest mass that hangs there (kg).
    pub limit: Fix128,
    /// Where the limit comes from.
    pub limit_basis: LimitBasis,
}

/// A parcel that joined a held drop.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldJoin {
    /// The particle that joined.
    pub from: usize,
    /// The particle of the held drop.
    pub into: usize,
    /// The mass it gave.
    pub mass: Fix128,
}

/// A drop that fell.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldFall {
    /// The particle that hung and now falls.
    pub particle: usize,
    /// The mass that falls.
    pub mass: Fix128,
    /// The particle that holds the rest, `None` when the whole drop fell.
    pub rest: Option<usize>,
}

/// A particle that left the system, with its mass.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldLoss {
    /// Index of its slot.
    pub particle: usize,
    /// Its mass.
    pub mass: Fix128,
}

/// What happened in one [`ParticleSystem::step_with_held_drops`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HeldEvents {
    /// Particles that landed.
    pub landed: Vec<LandingEvent>,
    /// Particles that left a surface as free particles, not by a fall.
    pub dripped: Vec<usize>,
    /// Particles that hang since this step.
    pub held: Vec<usize>,
    /// Parcels that joined a drop.
    pub joined: Vec<HeldJoin>,
    /// Drops that fell.
    pub fallen: Vec<HeldFall>,
    /// Drops that run again.
    pub running: Vec<usize>,
    /// Particles whose surface is gone or too far: free from where they were.
    pub set_free: Vec<usize>,
    /// Particles a solid closed over: taken out.
    pub enclosed: Vec<HeldLoss>,
    /// Particles that died of age.
    pub expired: Vec<HeldLoss>,
}

impl ParticleSystem {
    /// Step like [`Self::step_with_run_off`], with drops that hang.
    ///
    /// # Errors
    ///
    /// [`HoldRefusal`]; nothing was moved.
    #[allow(
        clippy::too_many_arguments,
        reason = "the run-off step's own six and the two of the holding"
    )]
    pub fn step_with_held_drops(
        &mut self,
        dt: Fix128,
        rng: &mut DeterministicRng,
        targets: &[LandingTarget<'_>],
        held: &[HeldTarget<'_>],
        max_travel: Fix128,
        run_off: RunOff,
        rule: &HoldRule,
    ) -> Result<HeldEvents, HoldRefusal> {
        let _ = (dt, rng, targets, held, max_travel, run_off, rule);
        unimplemented!("hanging drops: the step")
    }

    /// The drop that particle `index` is, `None` when it does not hang.
    #[must_use]
    pub fn held_drop(&self, index: usize) -> Option<HeldDrop> {
        let _ = index;
        unimplemented!("hanging drops: the read-back")
    }

    /// The velocity of particle `index` in the room.
    #[must_use]
    pub fn room_velocity(&self, index: usize) -> Option<Vec3Fix> {
        let _ = index;
        unimplemented!("hanging drops: the velocity in the room")
    }
}

impl Clone for ParticleSystem {
    fn clone(&self) -> Self {
        unimplemented!("hanging drops: the stored state")
    }
}
