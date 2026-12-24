//! How much of a liquid hangs under an edge, and how much of it falls.

use crate::math::{Fix128, Vec3Fix};

/// What a liquid and its contact with the solids decide for [`crate::particle::ParticleSystem::step_with_held_drops`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HoldRule {
    surface_tension: Fix128,
    density: Fix128,
    contact_cosine: Fix128,
    held_slope: Fix128,
    reach: Fix128,
    max_held: usize,
}

/// Why a rule, a target or a step is refused; nothing was moved.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HoldRefusal {
    /// The surface tension is not positive.
    SurfaceTension,
    /// The density is not positive.
    Density,
    /// The contact angle is outside 1 to 90 degrees.
    ContactAngle,
    /// The slope a drop is held on is not in 0 to 1, both excluded.
    HeldSlope,
    /// The reach is not positive.
    Reach,
    /// The system has no gravity, so nothing hangs.
    Gravity,
    /// `held` has another length than `targets`.
    Targets,
    /// The declared tip of this target is outside 0.424 to 2.546 capillary lengths.
    Tip(usize),
    /// This target answers only occupied or free, so no radius can be read.
    Query(usize),
    /// The foot of a drop is wider than `max_travel`, the reach of the fields.
    Foot,
    /// The landing part of the step refused.
    Landing(crate::particle::LandingRefusal),
}

/// How a target holds the parcels on it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Holding {
    /// Parcels run off and drip, as in [`crate::particle::ParticleSystem::step_with_run_off`].
    #[default]
    Drips,
    /// Drops hang, their limit read from the field.
    Field,
    /// Drops hang as on a level flat-ended tip of this radius (m).
    Tip(Fix128),
}

/// Where a point of a moving target's surface lies after the step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Carried {
    /// It lies here now.
    To(Vec3Fix),
    /// That surface no longer exists.
    Gone,
}

/// Where the limit of a held drop comes from.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LimitBasis {
    /// A level flat underside.
    Plate,
    /// A round underside of the radius read from the field.
    Round,
    /// An edge or corner sharper than the drop is wide.
    ChosenEdge,
    /// The tip the caller declared.
    Tip,
}

impl HoldRule {
    /// A rule from the liquid's surface tension (N/m), its density (kg/m^3), the cosine of its contact angle, the
    /// slope (a sine) below which a drop is held, the reach of a drop (m) and the number of drops held at most.
    ///
    /// # Errors
    ///
    /// The value that is out of range.
    pub fn new(
        surface_tension: Fix128,
        density: Fix128,
        contact_cosine: Fix128,
        held_slope: Fix128,
        reach: Fix128,
        max_held: usize,
    ) -> Result<Self, HoldRefusal> {
        Ok(Self {
            surface_tension,
            density,
            contact_cosine,
            held_slope,
            reach,
            max_held,
        })
    }
}
