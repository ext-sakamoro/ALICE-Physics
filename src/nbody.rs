//! N-body gravity: direct-sum mutual attraction and a symplectic integrator.
//!
//! Every body attracts every other with Newton's law, optionally Plummer
//! softened:
//!
//! ```text
//! aᵢ = Σ_{j≠i} G·mⱼ·(xⱼ − xᵢ) / (|xⱼ − xᵢ|² + ε²)^{3/2}
//! U  = −Σ_{i<j} G·mᵢ·mⱼ / √(|xⱼ − xᵢ|² + ε²)
//! ```
//!
//! [`DirectSum`] evaluates this over all `N(N−1)/2` pairs — **`O(N²)` per
//! evaluation**, no tree or multipole approximation, so it is exact up to
//! fixed-point rounding and meant for tens to a few thousand bodies.
//! [`VelocityVerlet`] integrates it with the kick–drift–kick leapfrog
//! (symplectic and time-reversible, second order: the energy error stays
//! bounded instead of drifting, and halving `dt` divides it by about 4).
//! [`DirectSum::step_world`] runs the same scheme on the bodies of a
//! [`PhysicsWorld`].
//!
//! This module is the many-body law. The two-body closed forms (Kepler's
//! equation, orbital elements, vis-viva) are [`crate::kepler`]; one fixed
//! attractor acting on world bodies is [`crate::force::ForceField::Point`].
//!
//! # Softening
//!
//! `ε > 0` replaces the point mass by a Plummer sphere: the force is finite
//! everywhere and zero at coincidence, and `U` above is its exact potential,
//! so the softened system conserves energy too. With `ε = 0` a pair of
//! bodies at exactly the same position has no direction; that pair is
//! skipped (contributes no acceleration and no potential) instead of
// LIMITATION(COV-ORBIT-041): Close encounters with `ε = 0` are otherwise exact and need a `dt` that resolves them.
//! producing an infinite value. Close encounters with `ε = 0` are otherwise
//! exact and need a `dt` that resolves them.
//!
//! # Determinism
//!
//! All arithmetic is [`Fix128`]. Pairs are visited in the fixed order
//! `(0,1), (0,2), …, (1,2), …`, each pair's force is computed once and added
//! to one body and subtracted from the other, and [`Fix128`] addition is
//! exact integer addition (associative), so the accumulated accelerations do
//! not depend on the summation order at all. The same inputs give the same
//! bits on every platform.
//!
//! Mirror and rotation symmetry hold only up to rounding: a [`Fix128`] product
//! rounds towards −∞, so `(−a)·b` and `−(a·b)` can differ by one unit of
//! `2⁻⁶⁴`, and a mirrored or rotated input can give results that differ in
//! the last bits.
//! For the same reason the total momentum `Σ m v` is conserved to rounding,
//! not bit for bit.
//!
//! # Range
//!
//! `1/(d² + ε²)^{3/2}` must stay below about `9·10¹⁸`: with `ε = 0` that is
//! a separation above `≈ 10⁻⁶` length units. Choose units (or `ε`) so that
//! close approaches stay above that.
//!
//! There is no upper limit on the separation. `G/ρ³` (`ρ = √(d² + ε²)`) is
//! kept in steps of `2⁻⁶⁴`, so far apart it runs out of digits; from
//! `G/ρ³ < 2⁻²⁴` on (`ρ > 256` for `G = 1`) a pair is evaluated as
//! `((G·m)/ρ)/ρ` along `d/ρ` instead, and where `ρ²` no longer fits
//! (`ρ ≥ 3.04·10⁹`) the lengths are divided by `2³³` first. The force is
//! right to a few steps of `2⁻⁶⁴` plus the relative rounding of `G·m`;
//! a pull or a potential of such a pair that does not fit the range is
//! [`NBodyError::OutOfRange`]. A
//! velocity is kept in steps of `2⁻⁶⁴` too, so a weak pull can be right and
//! still not move anything: with `G·m = 1` and a step of `1/480 s` that
//! happens beyond about `2·10⁸` length units.

use crate::math::{Fix128, Vec3Fix};
use crate::solver::{BodyType, PhysicsWorld, RigidBody};
use crate::world_participant::{
    HalfKick, ObservationSink, Participant, ParticipantFault, ParticipantKind, StateError,
    StepError, SubstepCtx,
};

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

/// Why an N-body function refused its input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NBodyError {
    /// The gravitational constant `G` is not strictly positive.
    NonPositiveGravitationalConstant,
    /// The softening length `ε` is negative.
    NegativeSoftening,
    /// A mass is negative (zero is allowed: a test particle that feels the
    /// others but pulls on nothing).
    NegativeMass,
    /// The position, velocity and mass slices do not have the same length.
    LengthMismatch,
    /// A result does not fit [`Fix128`] (about `9.2·10¹⁸`): the pull or the
    /// potential of a pair (of a near one also `G/ρ³` or `G·mᵢ·mⱼ`), a sum over
    /// the bodies, or a velocity with its change added.
    OutOfRange,
    /// A body is listed twice.
    RepeatedMember,
    /// The mass given to a static or kinematic member is not positive.
    NonPositiveMemberMass,
    /// The list has no pair with a dynamic member.
    NoPair,
}

impl core::fmt::Display for NBodyError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let msg = match self {
            Self::NonPositiveGravitationalConstant => "the gravitational constant must be positive",
            Self::NegativeSoftening => "the softening length must not be negative",
            Self::NegativeMass => "a mass must not be negative",
            Self::LengthMismatch => "positions, velocities and masses must have the same length",
            Self::OutOfRange => "a pull, an energy, a sum or a velocity is out of range",
            Self::RepeatedMember => "a body is listed twice",
            Self::NonPositiveMemberMass => "the mass of a fixed member must be positive",
            Self::NoPair => "the list has no pair with a dynamic member",
        };
        f.write_str(msg)
    }
}

#[cfg(feature = "std")]
impl std::error::Error for NBodyError {}

fn check_masses(masses: &[Fix128]) -> Result<(), NBodyError> {
    if masses.iter().any(|m| m.is_negative()) {
        Err(NBodyError::NegativeMass)
    } else {
        Ok(())
    }
}

/// The near form `d·G/ρ³` is used down to this value of `G/ρ³` (`2⁻²⁴`). It
/// has lost about `2⁻⁴⁰` of itself there for `G ≤ 2⁴⁰`; for a larger `G` the
/// steps of `1/ρ` weigh more, `3ρ·2⁻⁶⁴` at `ρ = 256·G^{1/3}` (`2⁻³⁴` for
/// `G = 2⁶⁰`).
const NEAR_LIMIT: Fix128 = Fix128::from_raw(0, 1 << 40);

/// What the lengths of a pair are divided by when `ρ²` leaves the range
/// (`2³³`): every length of the number format is then below `2³⁰`, and `ρ`
/// stays above 1/3.
const LENGTH_SCALE: Fix128 = Fix128::from_int(1 << 33);

/// How a pair is evaluated, from its separation.
enum Pair {
    /// No separation and no softening: no direction, the pair is skipped.
    Coincident,
    /// The softened distance `ρ` and `G/ρ³`, `None` when that leaves the range.
    Near { rho: Fix128, s: Option<Fix128> },
    /// `G/ρ³` is below [`NEAR_LIMIT`], or `ρ²` leaves the range.
    Far(FarPair),
}

/// A pair whose `G/ρ³` has too few digits left.
struct FarPair {
    /// `d/ρ` (shorter than 1 with softening).
    direction: Vec3Fix,
    /// `ρ`, divided by [`LENGTH_SCALE`] when `scaled`.
    rho: Fix128,
    scaled: bool,
}

impl FarPair {
    /// `x/ρ`, or `None` out of range.
    fn over_rho(&self, x: Fix128) -> Option<Fix128> {
        if !self.scaled {
            return x.checked_div(self.rho);
        }
        match x.checked_div(self.rho) {
            Some(q) => Some(q / LENGTH_SCALE),
            None => (x / LENGTH_SCALE).checked_div(self.rho),
        }
    }

    /// `a·b/ρ` for `a, b ≥ 0`, or `None` out of range. The product first; the
    /// larger factor is divided first only when the product does not fit.
    fn product_over_rho(&self, a: Fix128, b: Fix128) -> Option<Fix128> {
        let (small, large) = if a < b { (a, b) } else { (b, a) };
        match large.checked_mul(small) {
            Some(q) => self.over_rho(q),
            None => self.over_rho(large)?.checked_mul(small),
        }
    }

    /// `(a·b/ρ²)·d/ρ` for `a, b ≥ 0`, or `None` out of range: the pull per
    /// unit mass of a mass `b` with `a = G`. Where `a·b/ρ` does not fit, both
    /// factors are above `ρ`, and each is divided once.
    fn pull(&self, a: Fix128, b: Fix128) -> Option<Vec3Fix> {
        let size = match self.product_over_rho(a, b) {
            Some(q) => self.over_rho(q)?,
            None => self.over_rho(a)?.checked_mul(self.over_rho(b)?)?,
        };
        self.direction.checked_scale(size)
    }
}

/// Direct-sum mutual gravity with gravitational constant `G` and Plummer
/// softening length `ε` (see the module documentation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectSum {
    gravitational_constant: Fix128,
    softening: Fix128,
}

impl DirectSum {
    /// The law with constant `G > 0` and softening `ε ≥ 0`, in the caller's
    /// units (this crate carries no value of `G`).
    ///
    /// # Errors
    ///
    /// [`NBodyError::NonPositiveGravitationalConstant`] for `G ≤ 0`,
    /// [`NBodyError::NegativeSoftening`] for `ε < 0`.
    pub fn new(gravitational_constant: Fix128, softening: Fix128) -> Result<Self, NBodyError> {
        if gravitational_constant <= Fix128::ZERO {
            return Err(NBodyError::NonPositiveGravitationalConstant);
        }
        if softening.is_negative() {
            return Err(NBodyError::NegativeSoftening);
        }
        Ok(Self {
            gravitational_constant,
            softening,
        })
    }

    /// The gravitational constant `G`.
    #[must_use]
    pub fn gravitational_constant(&self) -> Fix128 {
        self.gravitational_constant
    }

    /// The softening length `ε`.
    #[must_use]
    pub fn softening(&self) -> Fix128 {
        self.softening
    }

    /// How the pair with separation `d` is evaluated.
    fn pair(&self, d: Vec3Fix) -> Pair {
        let eps = self.softening;
        let r2 = d
            .checked_length_squared()
            .zip(eps.checked_mul(eps))
            .and_then(|(d2, eps2)| d2.checked_add(eps2));
        let Some(r2) = r2 else {
            let (d, eps) = (d / LENGTH_SCALE, eps / LENGTH_SCALE);
            let rho = (d.length_squared() + eps * eps).sqrt();
            return Pair::Far(FarPair {
                direction: d / rho,
                rho,
                scaled: true,
            });
        };
        if r2.is_zero() {
            return Pair::Coincident;
        }
        let rho = r2.sqrt();
        let inv = Fix128::ONE / rho;
        let s = self
            .gravitational_constant
            .checked_mul(inv)
            .and_then(|s| s.checked_mul(inv))
            .and_then(|s| s.checked_mul(inv));
        if s.is_some_and(|s| s < NEAR_LIMIT) {
            Pair::Far(FarPair {
                direction: d / rho,
                rho,
                scaled: false,
            })
        } else {
            Pair::Near { rho, s }
        }
    }

    /// `G·a·b`, `G` with the larger mass first, or `None` out of range.
    fn strength(&self, a: Fix128, b: Fix128) -> Option<Fix128> {
        let (small, large) = if a < b { (a, b) } else { (b, a) };
        self.gravitational_constant
            .checked_mul(large)?
            .checked_mul(small)
    }

    /// `G·a·b/ρ` of a distant pair, or `None` out of range.
    fn far_energy(&self, far: &FarPair, a: Fix128, b: Fix128) -> Option<Fix128> {
        let g = self.gravitational_constant;
        let (small, large) = if a < b { (a, b) } else { (b, a) };
        match g.checked_mul(large) {
            Some(strength) => far.product_over_rho(strength, small),
            // then `G > 1`, and `G·small` keeps every digit `small` has
            None => match g.checked_mul(small) {
                Some(strength) => far.product_over_rho(strength, large),
                None => far.product_over_rho(g, large)?.checked_mul(small),
            },
        }
    }

    /// Accelerations of all bodies, written to `out` (resized to `N`;
    /// previous contents are discarded). `O(N²)`.
    ///
    /// # Errors
    ///
    /// [`NBodyError::LengthMismatch`] if `positions` and `masses` differ in
    /// length, [`NBodyError::NegativeMass`] for a negative mass; `out` is not
    /// touched on these. [`NBodyError::OutOfRange`] when a separation, the pull
    /// of a pair or a body's total does not fit the number format; `out` is
    /// then empty.
    pub fn accelerations(
        &self,
        positions: &[Vec3Fix],
        masses: &[Fix128],
        out: &mut Vec<Vec3Fix>,
    ) -> Result<(), NBodyError> {
        if positions.len() != masses.len() {
            return Err(NBodyError::LengthMismatch);
        }
        check_masses(masses)?;
        let n = positions.len();
        out.clear();
        out.resize(n, Vec3Fix::ZERO);
        for i in 0..n {
            for j in (i + 1)..n {
                let sums = self
                    .pulls(positions[i], positions[j], masses[i], masses[j])
                    .and_then(|(on_i, on_j)| {
                        Some((out[i].checked_add(on_i)?, out[j].checked_sub(on_j)?))
                    });
                let Some((sum_i, sum_j)) = sums else {
                    out.clear();
                    return Err(NBodyError::OutOfRange);
                };
                (out[i], out[j]) = (sum_i, sum_j);
            }
        }
        Ok(())
    }

    /// The pull per unit mass of the second body on the first and of the first
    /// on the second, both along the line from the first to the second (the
    /// second one acts against it); zero for a pair without a direction, `None`
    /// out of range.
    fn pulls(
        &self,
        first: Vec3Fix,
        second: Vec3Fix,
        first_mass: Fix128,
        second_mass: Fix128,
    ) -> Option<(Vec3Fix, Vec3Fix)> {
        let d = second.checked_sub(first)?;
        match self.pair(d) {
            Pair::Coincident => Some((Vec3Fix::ZERO, Vec3Fix::ZERO)),
            Pair::Near { s, .. } => {
                let pull = d.checked_scale(s?)?;
                Some((
                    pull.checked_scale(second_mass)?,
                    pull.checked_scale(first_mass)?,
                ))
            }
            Pair::Far(far) => {
                let g = self.gravitational_constant;
                Some((far.pull(g, second_mass)?, far.pull(g, first_mass)?))
            }
        }
    }

    /// Total (softened) potential energy `U = −Σ_{i<j} G·mᵢ·mⱼ/√(d² + ε²)`.
    /// `O(N²)`.
    ///
    /// # Errors
    ///
    /// As [`Self::accelerations`].
    pub fn potential_energy(
        &self,
        positions: &[Vec3Fix],
        masses: &[Fix128],
    ) -> Result<Fix128, NBodyError> {
        if positions.len() != masses.len() {
            return Err(NBodyError::LengthMismatch);
        }
        check_masses(masses)?;
        let mut total = Fix128::ZERO;
        for i in 0..positions.len() {
            for j in (i + 1)..positions.len() {
                total = positions[j]
                    .checked_sub(positions[i])
                    .and_then(|d| self.depth(d, masses[i], masses[j]))
                    .and_then(|depth| total.checked_sub(depth))
                    .ok_or(NBodyError::OutOfRange)?;
            }
        }
        Ok(total)
    }

    /// `G·a·b/ρ` of a pair with separation `d` (zero without a direction), or
    /// `None` out of range.
    fn depth(&self, d: Vec3Fix, a: Fix128, b: Fix128) -> Option<Fix128> {
        match self.pair(d) {
            Pair::Coincident => Some(Fix128::ZERO),
            Pair::Near { rho, .. } => self
                .gravitational_constant
                .checked_mul(a)?
                .checked_mul(b)?
                .checked_div(rho),
            Pair::Far(far) => self.far_energy(&far, a, b),
        }
    }

    /// Add `aᵢ·dt` to the velocity of every **dynamic** body of `bodies`
    // LIMITATION(COV-ORBIT-032): Static and kinematic bodies neither feel nor exert the attraction (they have no finite mass)
    /// (`inv_mass > 0`, mass `1/inv_mass`). Static and kinematic bodies
    /// neither feel nor exert the attraction (they have no finite mass); to
    /// pull bodies toward a fixed centre use
    /// [`crate::force::ForceField::Point`]. Positions are not changed.
    ///
    /// This is one kick of the integrator. Called once before
    /// [`PhysicsWorld::step`] with the whole `dt` (the way
    /// [`PhysicsWorld::force_fields`] enter the step, at the start of the
    /// frame) it gives symplectic Euler, which is only first order; use
    /// [`Self::step_world`] for the second-order scheme.
    ///
    /// Returns how many bodies take part; fewer than two attract nobody, and
    /// nothing is computed for them.
    ///
    /// # Errors
    ///
    /// [`NBodyError::OutOfRange`] when a mass, a separation, the pull of a pair,
    /// a body's total or its new velocity does not fit the number format. No
    /// velocity is changed then, not even that of the other bodies.
    pub fn try_kick_bodies(
        &self,
        bodies: &mut [RigidBody],
        dt: Fix128,
    ) -> Result<usize, NBodyError> {
        let index: Vec<usize> = (0..bodies.len())
            .filter(|&i| {
                bodies[i].body_type == BodyType::Dynamic && bodies[i].inv_mass > Fix128::ZERO
            })
            .collect();
        if index.len() < 2 {
            return Ok(index.len());
        }
        let positions: Vec<Vec3Fix> = index.iter().map(|&i| bodies[i].position).collect();
        let masses: Vec<Fix128> = index
            .iter()
            .map(|&i| Fix128::ONE.checked_div(bodies[i].inv_mass))
            .collect::<Option<_>>()
            .ok_or(NBodyError::OutOfRange)?;
        let mut acc = Vec::new();
        self.accelerations(&positions, &masses, &mut acc)?;
        // every new velocity first: a refusal leaves all of them as they were
        let kicked: Vec<Vec3Fix> = index
            .iter()
            .zip(&acc)
            .map(|(&i, a)| bodies[i].velocity.checked_add(a.checked_scale(dt)?))
            .collect::<Option<_>>()
            .ok_or(NBodyError::OutOfRange)?;
        for (&i, v) in index.iter().zip(kicked) {
            bodies[i].velocity = v;
        }
        Ok(index.len())
    }

    /// [`Self::try_kick_bodies`] without its answer: when the kick is refused,
    /// no velocity changes and nothing says so.
    // ALLOW-UNWIRED: wiring debt deprecated-silent-kick (kept for existing callers until the next major), oracle tests/analytic_nbody.rs::the_silent_kick_gives_the_bits_of_the_checked_one
    #[deprecated(
        since = "7.2.0",
        note = "use try_kick_bodies: this one is silent when the attraction is out of range"
    )]
    pub fn kick_bodies(&self, bodies: &mut [RigidBody], dt: Fix128) {
        let _ = self.try_kick_bodies(bodies, dt);
    }

    /// One frame of the kick–drift–kick leapfrog on the world's bodies:
    /// a half kick of `dt/2` ([`Self::try_kick_bodies`]), [`PhysicsWorld::step`]
    /// as the drift, and a second half kick at the new positions. Every body
    /// that takes part is woken first, so a slow body is not left asleep
    /// while its velocity changes.
    ///
    /// The result is the same scheme as [`VelocityVerlet`] **when the step is
    /// a pure drift**: set `config.gravity` to zero (or keep it if the uniform
    /// field is wanted, it then enters at the frame head as a first-order
    /// term) and `config.damping_rate` and each body's `linear_damping_rate`
    /// to zero (frame damping scales the velocity and breaks the symplectic
    /// map).
    /// Contacts, joints and [`PhysicsWorld::force_fields`] still act inside
    /// the step as usual. Two `O(N²)` evaluations per frame.
    ///
    /// Non-positive `dt` does nothing (as `step`).
    ///
    /// # Errors
    ///
    /// [`crate::world_participant::StepError::Attraction`] when a half kick is refused, with the half
    /// and the reason ([`NBodyError::OutOfRange`]). The first half is refused before anything is
    /// written: no velocity, no sleep state. The second half is refused after the first half kick and
    /// the step ([`crate::world_participant::StepError::wrote_world`] is `true`): the world holds the
    /// new positions and velocities that lack the second half, which is no state of the scheme. Go
    /// back to a copy or a snapshot of your own taken before the call; the world keeps none and
    /// records no fault.
    ///
    /// Otherwise the world's [`crate::world_participant::StepError`]. A refusal made before the step
    /// ([`crate::world_participant::StepError::wrote_world`] `false`) is found before the first half kick, so
    /// nothing is written: the half kick and the wake change only velocities and sleep, which the step's checks
    /// do not read. A fault that arises during the step ([`crate::world_participant::StepError::FaultRaised`])
    /// returns after the step, without the second half kick.
    pub fn step_world(&self, world: &mut PhysicsWorld, dt: Fix128) -> Result<(), StepError> {
        if dt <= Fix128::ZERO {
            return Ok(());
        }
        world.check_step_refusal(dt)?;
        let half = dt.half();
        let refused = |half| move |error| StepError::Attraction { half, error };
        if self
            .try_kick_bodies(&mut world.bodies, half)
            .map_err(refused(HalfKick::First))?
            >= 2
        {
            for i in 0..world.bodies.len() {
                if world.bodies[i].body_type == BodyType::Dynamic {
                    world.wake_body(i);
                }
            }
        }
        world.step(dt)?;
        self.try_kick_bodies(&mut world.bodies, half)
            .map_err(refused(HalfKick::Second))?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// World participant
// ---------------------------------------------------------------------------

/// Snapshot tag of [`NBodyParticipant`]: the ASCII code `NBDY`, big endian.
pub const NBODY_PARTICIPANT_KIND: ParticipantKind =
    ParticipantKind::new(u32::from_be_bytes(*b"NBDY"));

/// Observation channel of [`NBodyParticipant`]: the potential energy `U` of
/// the bodies at the head of the last substep it ran.
pub const NBODY_OBS_POTENTIAL: u32 = 0;

/// Observation channel of [`NBodyParticipant`]: how many bodies took part in
/// the last substep it ran (dynamic bodies with a finite mass, or the listed
/// ones).
pub const NBODY_OBS_BODIES: u32 = 1;

/// Payload layout version written by [`NBodyParticipant`].
const NBODY_STATE_VERSION: u32 = 1;

/// `version: u32`, `digest: u64`, the potential (`Fix128`), the body count
/// (`u64`).
const NBODY_STATE_LEN: usize = 4 + 8 + 16 + 8;

/// No listed member may move or turn faster than this along an axis (`2²⁹`
/// units or radians per second, see [`NBodyParticipant::with_members`]).
const MEMBER_SPEED_LIMIT: Fix128 = Fix128::from_int(1 << 29);

/// A body that takes part in the listed form of [`NBodyParticipant`], by its
/// stable id ([`PhysicsWorld::body_stable_id`]), which stays with the body
/// when others are removed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NBodyMember {
    stable_id: u64,
    fixed_mass: Option<Fix128>,
}

impl NBodyMember {
    /// A dynamic body, with its own mass.
    #[must_use]
    pub fn dynamic(stable_id: u64) -> Self {
        Self {
            stable_id,
            fixed_mass: None,
        }
    }

    /// A static or kinematic body that attracts with `mass` and is not pulled
    /// itself.
    #[must_use]
    pub fn fixed(stable_id: u64, mass: Fix128) -> Self {
        Self {
            stable_id,
            fixed_mass: Some(mass),
        }
    }

    /// The stable id of the body.
    #[must_use]
    pub fn stable_id(&self) -> u64 {
        self.stable_id
    }

    /// The mass given to a static or kinematic body, `None` for a dynamic one.
    #[must_use]
    pub fn fixed_mass(&self) -> Option<Fix128> {
        self.fixed_mass
    }
}

/// How many pairs of `members` attract: all but those of two fixed members.
/// `None` when the number does not fit.
fn attracting_pairs(members: &[NBodyMember]) -> Option<usize> {
    let fixed = members.iter().filter(|m| m.fixed_mass.is_some()).count();
    let free = members.len() - fixed;
    // one of `free` and `free − 1` is even
    let among = if free % 2 == 0 {
        (free / 2).checked_mul(free.saturating_sub(1))
    } else {
        free.checked_mul((free - 1) / 2)
    }?;
    among.checked_add(free.checked_mul(fixed)?)
}

/// The bodies of one evaluation: where they are in the world and what they
/// weigh.
struct Taking {
    index: Vec<usize>,
    masses: Vec<Fix128>,
    /// Positions in `index` of the bodies that are pulled, and of those that
    /// only attract.
    free: Vec<usize>,
    fixed: Vec<usize>,
}

/// [`DirectSum`] as a participant of a [`PhysicsWorld`]: the mutual
/// attraction of the world's dynamic bodies, evaluated at the head of every
/// substep and handed to the world as forces.
///
/// Register it with [`PhysicsWorld::add_participant`] and advance the world
/// with [`PhysicsWorld::step`] (or `step_parallel`). In every
/// substep of width `h` it reads the bodies at the head of the substep and
/// stages, for each pair `i < j` of dynamic bodies with a finite mass, the
/// force
///
/// ```text
/// Fᵢⱼ = G·mᵢ·mⱼ·(xⱼ − xᵢ) / (|xⱼ − xᵢ|² + ε²)^{3/2}
/// ```
///
/// on `i` and `−Fᵢⱼ` on `j` (masses `1/inv_mass`). The world then adds
/// `F·inv_mass·h` to each velocity before it integrates the positions, so
/// the scheme is symplectic Euler with the substep width: first order, and
/// the error shrinks with the substep width instead of the frame length
/// ([`DirectSum::try_kick_bodies`] before [`PhysicsWorld::step`] is first order
/// in the frame length; [`DirectSum::step_world`] is the second-order
/// leapfrog on the frame).
///
/// Made with [`Self::new`], static and kinematic bodies neither feel nor exert
/// the attraction, as in [`DirectSum::try_kick_bodies`]. Made with
/// [`Self::with_members`], only the listed bodies take part, and a listed
/// static or kinematic body attracts with the mass given for it. A sleeping
/// body is woken by the world when the force changes its velocity.
///
/// # Exactness
///
/// Each pair force is computed once and added to one body and subtracted
/// from the other, so the staged forces sum to exactly zero (not with a fixed
/// member: the force on it goes nowhere, and momentum is not kept). The velocity
/// changes `F·inv_mass·h` round, so the total momentum `Σ m·v` of the bodies
/// is conserved to that rounding, not bit for bit (as with the module's
/// integrators).
///
/// # Range
///
/// Two bodies may be any distance apart that a difference of positions can
/// hold (see the module's range section). Every product and sum is checked.
/// A pair whose `G·mᵢ·mⱼ` or force, a force total or
/// the potential leaves the range of [`Fix128`] makes the substep fail with
/// [`ParticipantFault::OutOfRange`]: nothing is staged, the participant keeps
/// its state and the world records the fault. A pair at exactly the same
/// position with `ε = 0` is skipped, as in [`DirectSum::accelerations`].
///
/// # Snapshot payload
///
/// Little endian, 36 bytes: `version: u32` (1), `digest: u64`, the potential
/// energy of the last substep as a [`Fix128`] (`hi: i64`, `lo: u64`), the
/// number of bodies that took part (`u64`). The digest is FNV-1a 64 over
/// `G` then `ε`, and with a list over its length and each member's id, kind
/// and given mass in order; [`Participant::check_state`] refuses a payload of another
/// length ([`StateError::Length`]), version or law
/// ([`StateError::InvalidValue`]). The bodies themselves are world state;
/// the participant only keeps what it last observed.
#[derive(Clone, Debug)]
pub struct NBodyParticipant {
    law: DirectSum,
    digest: u64,
    potential: Fix128,
    bodies: u64,
    members: Option<Vec<NBodyMember>>,
}

impl NBodyParticipant {
    /// The participant for `law`, with nothing observed yet.
    #[must_use]
    pub fn new(law: DirectSum) -> Self {
        let digest = fnv_fix(
            fnv_fix(FNV_OFFSET, law.gravitational_constant),
            law.softening,
        );
        Self {
            law,
            digest,
            potential: Fix128::ZERO,
            bodies: 0,
            members: None,
        }
    }

    /// The participant for `law` that acts on the listed bodies only. A
    /// dynamic member has its own mass; a static or kinematic member attracts
    /// with the mass given for it and is not pulled, and two such members do
    /// not attract each other. The order of the list is part of the digest.
    ///
    /// A substep fails, before any force is staged, with
    /// [`ParticipantFault::InvalidState`] when a member is gone from the world
    /// or its type no longer fits its entry (a dynamic body made static, say),
    /// and with [`ParticipantFault::OutOfRange`] when a member moves or turns
    /// faster than `2²⁹` along an axis, at the head of the substep or with this
    /// participant's own pull over the substep added. The world squares the
    /// speed between two bodies (friction, contact margins), and up to that
    /// limit the square fits. What other forces, contacts and a change of the
    /// velocity from outside add after this check is seen at the head of the
    /// next substep; the square still fits for another `3.3·10⁸` per axis. A
    /// push of more than that within one substep gets through for that substep,
    /// and the next one fails with `OutOfRange`.
    ///
    /// # Errors
    ///
    /// [`NBodyError::RepeatedMember`], [`NBodyError::NonPositiveMemberMass`],
    /// [`NBodyError::NoPair`] for a list without a dynamic member that has a
    /// partner.
    pub fn with_members(law: DirectSum, members: Vec<NBodyMember>) -> Result<Self, NBodyError> {
        let mut ids: Vec<u64> = members.iter().map(NBodyMember::stable_id).collect();
        ids.sort_unstable();
        if ids.windows(2).any(|w| w[0] == w[1]) {
            return Err(NBodyError::RepeatedMember);
        }
        if members
            .iter()
            .any(|m| m.fixed_mass.is_some_and(|mass| mass <= Fix128::ZERO))
        {
            return Err(NBodyError::NonPositiveMemberMass);
        }
        if attracting_pairs(&members).is_none_or(|n| n == 0) {
            return Err(NBodyError::NoPair);
        }
        let mut one = Self::new(law);
        let mut digest = fnv(one.digest, &(members.len() as u64).to_le_bytes());
        for m in &members {
            digest = fnv(digest, &m.stable_id.to_le_bytes());
            digest = fnv(digest, &[u8::from(m.fixed_mass.is_some())]);
            digest = fnv_fix(digest, m.fixed_mass.unwrap_or(Fix128::ZERO));
        }
        one.digest = digest;
        one.members = Some(members);
        Ok(one)
    }

    /// The listed bodies, `None` when every dynamic body takes part.
    #[must_use]
    pub fn members(&self) -> Option<&[NBodyMember]> {
        self.members.as_deref()
    }

    /// How many pairs a substep evaluates in a world of `dynamic_bodies`
    /// dynamic bodies, or of the listed bodies, for which the number does not
    /// matter. `None` when it does not fit.
    #[must_use]
    pub fn pairs(&self, dynamic_bodies: usize) -> Option<usize> {
        match &self.members {
            Some(members) => attracting_pairs(members),
            None => Some(dynamic_bodies.checked_mul(dynamic_bodies.saturating_sub(1))? / 2),
        }
    }

    /// The bodies that take part in this substep.
    fn taking(&self, ctx: &SubstepCtx<'_>) -> Result<Taking, ParticipantFault> {
        let bodies = ctx.bodies();
        let own_mass = |i: usize| {
            Fix128::ONE
                .checked_div(bodies[i].inv_mass)
                .ok_or(ParticipantFault::OutOfRange)
        };
        let is_dynamic =
            |b: &RigidBody| b.body_type == BodyType::Dynamic && b.inv_mass > Fix128::ZERO;
        let Some(members) = &self.members else {
            let index: Vec<usize> = (0..bodies.len())
                .filter(|&i| is_dynamic(&bodies[i]))
                .collect();
            let masses = if index.len() < 2 {
                vec![Fix128::ZERO; index.len()]
            } else {
                index
                    .iter()
                    .map(|&i| own_mass(i))
                    .collect::<Result<_, _>>()?
            };
            return Ok(Taking {
                free: (0..index.len()).collect(),
                fixed: Vec::new(),
                index,
                masses,
            });
        };
        let mut all = Taking {
            index: Vec::with_capacity(members.len()),
            masses: Vec::with_capacity(members.len()),
            free: Vec::new(),
            fixed: Vec::new(),
        };
        for (k, m) in members.iter().enumerate() {
            let i = ctx
                .body_index_of(m.stable_id)
                .ok_or(ParticipantFault::InvalidState)?;
            let mass = match m.fixed_mass {
                None if is_dynamic(&bodies[i]) => {
                    all.free.push(k);
                    own_mass(i)?
                }
                Some(mass) if bodies[i].body_type != BodyType::Dynamic => {
                    all.fixed.push(k);
                    mass
                }
                _ => return Err(ParticipantFault::InvalidState),
            };
            if !within_speed_limit(bodies[i].velocity)
                || !within_speed_limit(bodies[i].angular_velocity)
            {
                return Err(ParticipantFault::OutOfRange);
            }
            all.index.push(i);
            all.masses.push(mass);
        }
        Ok(all)
    }

    /// The law it evaluates.
    #[must_use]
    pub fn law(&self) -> &DirectSum {
        &self.law
    }

    /// Pair forces (indexed like `all.index`, zero for a fixed body) and the
    /// potential, or `None` when any of them is out of range.
    fn pair_forces(&self, bodies: &[RigidBody], all: &Taking) -> Option<(Vec<Vec3Fix>, Fix128)> {
        let mut forces = vec![Vec3Fix::ZERO; all.index.len()];
        let mut potential = Fix128::ZERO;
        for (k, &a) in all.free.iter().enumerate() {
            for &b in &all.free[k + 1..] {
                if let Some((force, pair)) = self.pair_force(bodies, all, a, b)? {
                    forces[a] = forces[a].checked_add(force)?;
                    forces[b] = checked_sub(forces[b], force)?;
                    potential = potential.checked_add(pair.checked_mul(Fix128::NEG_ONE)?)?;
                }
            }
            for &b in &all.fixed {
                if let Some((force, pair)) = self.pair_force(bodies, all, a, b)? {
                    forces[a] = forces[a].checked_add(force)?;
                    potential = potential.checked_add(pair.checked_mul(Fix128::NEG_ONE)?)?;
                }
            }
        }
        Some((forces, potential))
    }

    /// The pull of `b` on `a` and `G·mₐ·m_b/ρ`; the inner `None` for a pair
    /// without a direction, the outer one out of range.
    #[expect(
        clippy::option_option,
        reason = "a skipped pair and a value out of range are different answers, and both are used once"
    )]
    fn pair_force(
        &self,
        bodies: &[RigidBody],
        all: &Taking,
        a: usize,
        b: usize,
    ) -> Option<Option<(Vec3Fix, Fix128)>> {
        let (mass_a, mass_b) = (all.masses[a], all.masses[b]);
        let d = checked_sub(bodies[all.index[b]].position, bodies[all.index[a]].position)?;
        Some(Some(match self.law.pair(d) {
            Pair::Coincident => return Some(None),
            Pair::Near { rho, s } => (
                d.checked_scale(s?)?
                    .checked_scale(mass_a)?
                    .checked_scale(mass_b)?,
                self.law
                    .gravitational_constant
                    .checked_mul(mass_a)?
                    .checked_mul(mass_b)?
                    .checked_div(rho)?,
            ),
            Pair::Far(far) => {
                let over = far.over_rho(self.law.strength(mass_a, mass_b)?)?;
                (far.direction.checked_scale(far.over_rho(over)?)?, over)
            }
        }))
    }

    /// Whether every pulled member stays within the speed limit with its pull
    /// over a substep of width `h` added. Without a list nothing is asked.
    fn pull_keeps_the_limit(
        &self,
        bodies: &[RigidBody],
        all: &Taking,
        forces: &[Vec3Fix],
        h: Fix128,
    ) -> bool {
        self.members.is_none()
            || all.free.iter().all(|&k| {
                let body = &bodies[all.index[k]];
                forces[k]
                    .checked_scale(body.inv_mass)
                    .and_then(|a| a.checked_scale(h))
                    .and_then(|dv| dv.checked_add(body.velocity))
                    .is_some_and(within_speed_limit)
            })
    }
}

/// Whether no component of `v` is past [`MEMBER_SPEED_LIMIT`].
fn within_speed_limit(v: Vec3Fix) -> bool {
    [v.x, v.y, v.z]
        .iter()
        .all(|&c| c <= MEMBER_SPEED_LIMIT && c >= -MEMBER_SPEED_LIMIT)
}

/// `a − b`, or `None` when a component leaves the range of [`Fix128`].
fn checked_sub(a: Vec3Fix, b: Vec3Fix) -> Option<Vec3Fix> {
    a.checked_add(Vec3Fix::new(
        b.x.checked_mul(Fix128::NEG_ONE)?,
        b.y.checked_mul(Fix128::NEG_ONE)?,
        b.z.checked_mul(Fix128::NEG_ONE)?,
    ))
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

fn fnv(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn fnv_fix(h: u64, f: Fix128) -> u64 {
    fnv(fnv(h, &f.hi.to_le_bytes()), &f.lo.to_le_bytes())
}

fn put_fix(out: &mut Vec<u8>, f: Fix128) {
    out.extend_from_slice(&f.hi.to_le_bytes());
    out.extend_from_slice(&f.lo.to_le_bytes());
}

fn get_fix(bytes: &[u8], at: usize) -> Fix128 {
    let mut hi = [0u8; 8];
    let mut lo = [0u8; 8];
    hi.copy_from_slice(&bytes[at..at + 8]);
    lo.copy_from_slice(&bytes[at + 8..at + 16]);
    Fix128 {
        hi: i64::from_le_bytes(hi),
        lo: u64::from_le_bytes(lo),
    }
}

fn get_u64(bytes: &[u8], at: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(b)
}

impl Participant for NBodyParticipant {
    fn kind(&self) -> ParticipantKind {
        NBODY_PARTICIPANT_KIND
    }

    fn substep(&mut self, ctx: &mut SubstepCtx<'_>, h: Fix128) -> Result<(), ParticipantFault> {
        let all = self.taking(ctx)?;
        let (forces, potential) = self
            .pair_forces(ctx.bodies(), &all)
            .ok_or(ParticipantFault::OutOfRange)?;
        if !self.pull_keeps_the_limit(ctx.bodies(), &all, &forces, h) {
            return Err(ParticipantFault::OutOfRange);
        }
        for &k in &all.free {
            ctx.add_force(all.index[k], forces[k])
                .map_err(|_| ParticipantFault::InvalidState)?;
        }
        self.potential = potential;
        self.bodies = all.index.len() as u64;
        Ok(())
    }

    fn observe(&self, out: &mut ObservationSink) {
        out.push(NBODY_OBS_POTENTIAL, self.potential);
        out.push(NBODY_OBS_BODIES, Fix128::from_int(self.bodies as i64));
    }

    fn write_state(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&NBODY_STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.digest.to_le_bytes());
        put_fix(out, self.potential);
        out.extend_from_slice(&self.bodies.to_le_bytes());
    }

    fn check_state(&self, bytes: &[u8]) -> Result<(), StateError> {
        if bytes.len() != NBODY_STATE_LEN {
            return Err(StateError::Length {
                expected: NBODY_STATE_LEN,
                found: bytes.len(),
            });
        }
        let mut version = [0u8; 4];
        version.copy_from_slice(&bytes[0..4]);
        if u32::from_le_bytes(version) != NBODY_STATE_VERSION || get_u64(bytes, 4) != self.digest {
            return Err(StateError::InvalidValue);
        }
        Ok(())
    }

    fn read_state(&mut self, bytes: &[u8]) {
        self.potential = get_fix(bytes, 12);
        self.bodies = get_u64(bytes, 28);
    }
}

/// Total kinetic energy `Σ mᵢ·|vᵢ|²/2`.
///
/// # Errors
///
/// [`NBodyError::LengthMismatch`], [`NBodyError::NegativeMass`],
/// [`NBodyError::OutOfRange`] when a squared speed, a body's `m·|v|²` or the sum
/// does not fit the number format.
pub fn kinetic_energy(velocities: &[Vec3Fix], masses: &[Fix128]) -> Result<Fix128, NBodyError> {
    if velocities.len() != masses.len() {
        return Err(NBodyError::LengthMismatch);
    }
    check_masses(masses)?;
    velocities
        .iter()
        .zip(masses)
        .try_fold(Fix128::ZERO, |acc, (v, &m)| {
            acc.checked_add(m.checked_mul(v.checked_length_squared()?)?.half())
        })
        .ok_or(NBodyError::OutOfRange)
}

/// Total linear momentum `Σ mᵢ·vᵢ`.
///
/// # Errors
///
/// [`NBodyError::LengthMismatch`], [`NBodyError::NegativeMass`],
/// [`NBodyError::OutOfRange`] when a product or the sum does not fit the number
/// format.
pub fn total_momentum(velocities: &[Vec3Fix], masses: &[Fix128]) -> Result<Vec3Fix, NBodyError> {
    if velocities.len() != masses.len() {
        return Err(NBodyError::LengthMismatch);
    }
    check_masses(masses)?;
    velocities
        .iter()
        .zip(masses)
        .try_fold(Vec3Fix::ZERO, |acc, (v, &m)| {
            acc.checked_add(v.checked_scale(m)?)
        })
        .ok_or(NBodyError::OutOfRange)
}

/// Velocity-Verlet (kick–drift–kick leapfrog) integrator for a
/// [`DirectSum`] system:
///
/// ```text
/// v ← v + a(x)·dt/2;   x ← x + v·dt;   v ← v + a(x)·dt/2
/// ```
///
/// Symplectic, time-reversible and second order. The acceleration at the end
/// of a step is kept and reused at the start of the next one (one `O(N²)`
/// evaluation per step) as long as the positions, masses and law are those
/// it was computed for; anything else is detected and recomputed.
///
/// Not the same type as [`crate::molecular_dynamics::VelocityVerlet`]: this
/// one does not own the system (the caller passes positions, velocities and
/// masses to every `step`; it keeps only the acceleration cache), while that
/// one is `VelocityVerlet<P: PairPotential>` and owns a periodic particle
/// system that it steps. Neither is re-exported at the crate root; a
/// re-export must use a distinct alias.
#[derive(Clone, Debug, Default)]
pub struct VelocityVerlet {
    acc: Vec<Vec3Fix>,
    cached_positions: Vec<Vec3Fix>,
    cached_masses: Vec<Fix128>,
    cached_law: Option<DirectSum>,
}

impl VelocityVerlet {
    /// An integrator with an empty acceleration cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Advance `positions` and `velocities` by `dt` under `law`.
    ///
    /// # Errors
    ///
    /// [`NBodyError::LengthMismatch`] if the three slices differ in length,
    /// [`NBodyError::NegativeMass`], [`NBodyError::OutOfRange`] when an
    /// acceleration ([`DirectSum::accelerations`]), a velocity or a position
    /// does not fit the number format; neither positions nor velocities are
    /// modified on error.
    pub fn step(
        &mut self,
        law: &DirectSum,
        positions: &mut [Vec3Fix],
        velocities: &mut [Vec3Fix],
        masses: &[Fix128],
        dt: Fix128,
    ) -> Result<(), NBodyError> {
        if positions.len() != velocities.len() || positions.len() != masses.len() {
            return Err(NBodyError::LengthMismatch);
        }
        check_masses(masses)?;
        let fresh = self.cached_law == Some(*law)
            && self.cached_positions.as_slice() == &*positions
            && self.cached_masses.as_slice() == masses;
        // the kept accelerations are overwritten from here on: without a law they are not read
        // again, should this step be refused
        self.cached_law = None;
        if !fresh {
            law.accelerations(positions, masses, &mut self.acc)?;
        }
        let half = dt.half();
        let kick = |v: Vec3Fix, a: &Vec3Fix| v.checked_add(a.checked_scale(half)?);
        let (moved, half_kicked): (Vec<Vec3Fix>, Vec<Vec3Fix>) = positions
            .iter()
            .zip(velocities.iter())
            .zip(&self.acc)
            .map(|((x, &v), a)| {
                let v = kick(v, a)?;
                Some((x.checked_add(v.checked_scale(dt)?)?, v))
            })
            .collect::<Option<Vec<_>>>()
            .ok_or(NBodyError::OutOfRange)?
            .into_iter()
            .unzip();
        law.accelerations(&moved, masses, &mut self.acc)?;
        let kicked: Vec<Vec3Fix> = half_kicked
            .iter()
            .zip(&self.acc)
            .map(|(&v, a)| kick(v, a))
            .collect::<Option<_>>()
            .ok_or(NBodyError::OutOfRange)?;
        positions.copy_from_slice(&moved);
        velocities.copy_from_slice(&kicked);
        self.cached_positions = moved;
        self.cached_masses.clear();
        self.cached_masses.extend_from_slice(masses);
        self.cached_law = Some(*law);
        Ok(())
    }
}

#[cfg(test)]
mod participant_tests {
    use super::*;
    #[cfg(not(feature = "std"))]
    use alloc::vec;

    fn resident(g: i64, eps: Fix128) -> NBodyParticipant {
        NBodyParticipant::new(DirectSum::new(Fix128::from_int(g), eps).expect("law"))
    }

    /// All of `bodies`, dynamic ones, with their own masses.
    fn every(bodies: &[RigidBody]) -> Taking {
        let own = |b: &RigidBody| Fix128::ONE.checked_div(b.inv_mass).expect("a mass");
        Taking {
            index: (0..bodies.len()).collect(),
            masses: bodies.iter().map(own).collect(),
            free: (0..bodies.len()).collect(),
            fixed: Vec::new(),
        }
    }

    /// The three ways to evaluate a pair (`G/ρ³` with digits left, without,
    /// and `ρ²` out of range) against `G·m/r²` and `−G·m₁·m₂/r`, for the
    /// accelerations and the potential of [`DirectSum`] and the forces of the
    /// participant. Distances and masses are powers of two, so every quotient
    /// is exact.
    #[test]
    fn every_distance_gives_the_inverse_square() {
        let law = DirectSum::new(Fix128::ONE, Fix128::ZERO).expect("law");
        let masses = [Fix128::from_int(1 << 10), Fix128::from_int(1 << 20)];
        for k in [4_u32, 8, 9, 20, 31, 32, 40] {
            let place = |x: i64| Vec3Fix::from_int(x, 0, 0);
            let places = [place(0), place(1 << k)];
            // 2^(e) as a fixed-point number, e >= -64
            let pow = |e: i32| {
                if e >= 0 {
                    Fix128::from_int(1 << e)
                } else {
                    Fix128::from_raw(0, 1 << (64 + e))
                }
            };
            let k = k as i32;
            let along = |x: Fix128| Vec3Fix::new(x, Fix128::ZERO, Fix128::ZERO);
            let mut acc = Vec::new();
            law.accelerations(&places, &masses, &mut acc).expect("acc");
            let off = |a: Vec3Fix, b: Vec3Fix| (a - b).length();
            let few = Fix128::from_raw(0, 4);
            let near = |x: Fix128| x * Fix128::from_raw(0, 1 << 20) + few;
            assert!(
                off(acc[0], along(pow(20 - 2 * k))) <= near(pow(20 - 2 * k)),
                "2^{k}"
            );
            if 10 - 2 * k >= -64 {
                let want = pow(10 - 2 * k);
                assert!(off(acc[1], along(-want)) <= near(want), "2^{k}");
            }
            let u = law.potential_energy(&places, &masses).expect("u");
            assert!((u + pow(30 - k)).abs() <= few, "2^{k}: {u:?}");
            let bodies = [
                RigidBody::new_dynamic(places[0], masses[0]),
                RigidBody::new_dynamic(places[1], masses[1]),
            ];
            let (forces, potential) = NBodyParticipant::new(law)
                .pair_forces(&bodies, &every(&bodies))
                .expect("in range");
            let want = pow(30 - 2 * k);
            assert!(off(forces[0], along(want)) <= near(want), "2^{k}");
            assert_eq!(forces[0], -forces[1], "2^{k}");
            assert!((potential + pow(30 - k)).abs() <= few, "2^{k}");
        }
    }

    /// The digest separates `G` and `ε`, and the kind is `NBDY`.
    #[test]
    fn digest_depends_on_the_law() {
        let a = resident(1, Fix128::ZERO);
        assert_ne!(a.digest, resident(2, Fix128::ZERO).digest);
        assert_ne!(a.digest, resident(1, Fix128::from_ratio(1, 8)).digest);
        assert_eq!(a.kind(), NBODY_PARTICIPANT_KIND);
        assert_eq!(a.kind().get(), 0x4e42_4459);
    }

    /// The payload is 36 bytes, reads back what was written and is refused
    /// with the stated error for another length, version or law.
    #[test]
    fn payload_round_trip_and_refusals() {
        let mut a = resident(1, Fix128::ZERO);
        a.potential = Fix128::from_ratio(-3, 4);
        a.bodies = 7;
        let mut bytes = Vec::new();
        a.write_state(&mut bytes);
        assert_eq!(bytes.len(), NBODY_STATE_LEN);
        let mut b = resident(1, Fix128::ZERO);
        assert_eq!(b.check_state(&bytes), Ok(()));
        b.read_state(&bytes);
        assert_eq!((b.potential, b.bodies), (a.potential, 7));
        assert_eq!(
            b.check_state(&bytes[..35]),
            Err(StateError::Length {
                expected: 36,
                found: 35
            })
        );
        let mut version = bytes.clone();
        version[0] = 2;
        assert_eq!(b.check_state(&version), Err(StateError::InvalidValue));
        assert_eq!(
            resident(3, Fix128::ZERO).check_state(&bytes),
            Err(StateError::InvalidValue)
        );
    }

    /// `checked_sub` is `a − b` in range and `None` when a component wraps.
    #[test]
    fn checked_sub_refuses_a_wrap() {
        let one = Vec3Fix::new(Fix128::ONE, Fix128::ZERO, Fix128::ZERO);
        assert_eq!(checked_sub(one, one), Some(Vec3Fix::ZERO));
        let low = Vec3Fix::new(Fix128::from_int(i64::MIN / 2), Fix128::ZERO, Fix128::ZERO);
        let high = Vec3Fix::new(
            Fix128::from_int(i64::MAX / 2 + 2),
            Fix128::ZERO,
            Fix128::ZERO,
        );
        assert_eq!(checked_sub(low, high), None);
    }

    /// A pair force out of range gives `None` (the substep then fails with
    /// `OutOfRange`); one in range gives the inverse-square value.
    #[test]
    fn pair_forces_check_the_range() {
        let far = [
            RigidBody::new_dynamic(Vec3Fix::ZERO, Fix128::ONE),
            RigidBody::new_dynamic(
                Vec3Fix::new(Fix128::from_int(2), Fix128::ZERO, Fix128::ZERO),
                Fix128::ONE,
            ),
        ];
        let (f, u) = resident(1, Fix128::ZERO)
            .pair_forces(&far, &every(&far))
            .expect("in range");
        assert_eq!(
            f,
            vec![
                Vec3Fix::new(Fix128::from_ratio(1, 4), Fix128::ZERO, Fix128::ZERO),
                Vec3Fix::new(Fix128::from_ratio(-1, 4), Fix128::ZERO, Fix128::ZERO),
            ]
        );
        assert_eq!(u, Fix128::from_ratio(-1, 2));
        let near = [
            RigidBody::new_dynamic(Vec3Fix::ZERO, Fix128::ONE),
            RigidBody::new_dynamic(
                Vec3Fix::new(Fix128::from_ratio(1, 1024), Fix128::ZERO, Fix128::ZERO),
                Fix128::ONE,
            ),
        ];
        assert!(resident(1 << 60, Fix128::ZERO)
            .pair_forces(&near, &every(&near))
            .is_none());
    }
}
