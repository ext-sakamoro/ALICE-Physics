//! A body of PBF water living in the world as a participant: the water moves under its own
//! forces and pushes the rigid bodies it is coupled to, and those bodies push the water
//! (two-way coupling through density maps held in each body's frame).
//!
//! # MODEL
//!
//! - **Equations**: the water is a [`Fluid`] (Position Based Fluids, Macklin & Müller 2013;
//!   see the MODEL of [`crate::fluid`]). A coupled body is a solid of the fluid given by its
//!   SDF in the body frame, with a boundary density map built once in that frame
//!   ([`crate::fluid_boundary_map`], Koschier & Bender 2017 density maps; rigid-fluid
//!   coupling by boundary terms as in Akinci et al. 2012). Each world substep of width `h`:
//!   (1) every coupled body's pose and velocity is read from the substep start
//!   ([`SubstepCtx::bodies`]), (2) the water advances by `h` with the bodies at those poses
//!   ([`Fluid::step`], its own `substeps` inside `h`), (3) its frame damping is applied as a
//!   per-time rate, `v *= exp(r h)` with `r = ln(d) / T` from the per-frame retention `d`
//!   and frame width `T` given at construction (`v *= d` exactly when `h = T`), (4) each
//!   body is given the force `J / h` and torque `L / h`, with `J` and `L` the impulse and
//!   angular impulse the water gave it over all its substeps in `h`
//!   ([`Fluid::body_impulses`], [`Fluid::body_angular_impulses`]). This is an explicit
//!   partitioned coupling: the water sees each body where it was at the substep start.
//! - **Units**: SI. Positions m, velocities m/s, forces N, torques N m, impulses N s.
//! - **Conservation**: momentum is kept in a ledger per substep ([`FluidLedger`]): the
//!   water's momentum change equals gravity plus the walls' impulse minus the impulse given
//!   to the bodies plus the frame damping and vorticity confinement terms (both not
//!   conservative, carried as terms), up to rounding in the pairwise stages. The bodies
//!   receive exactly the impulse the ledger records as given to them (`J / h` staged over
//!   `h`). Mass: no particles are added or removed.
//! - **Range**: the coupled bodies' colliders carry no pose of their own (the body pose is
//!   the only transform, refused otherwise). A body coupled by stable id that leaves the
//!   world faults the participant ([`ParticipantFault::InvalidState`]); decouple it first
//!   ([`FluidParticipant::decouple`]). Explicit partitioned coupling is unstable for light
//!   bodies (the added-mass effect, Causin, Gerbeau & Nobile 2005); the lightest stable
//!   body-to-water density ratio is not measured yet and no refusal is made for it.
//! - **Approximations**: those of [`Fluid`] and of the density maps; one substep of lag
//!   between the body pose the water sees and the body's integration; the torque is taken
//!   with each particle at its position after the substep's constraints and contacts.
//! - **Verification**: `tests/analytic_fluid_resident.rs` (the static coupled solid gives
//!   bit-equal states to [`Fluid::with_sdf_body`] stepped directly; the frame damping does
//!   not depend on the world's substep count; the momentum ledger over a dropped body).

use crate::det_hash::DetHasher;
use crate::fluid::{Fluid, StepMomentum};
use crate::fluid_boundary_map::BodyFrame;
use crate::math::{Fix128, Vec3Fix};
use crate::sdf_collider::SdfCollider;
use crate::world_participant::{
    ObservationSink, Participant, ParticipantFault, ParticipantKind, StateError, SubstepCtx,
};

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

/// [`ParticipantKind`] of [`FluidParticipant`]: `FLUD`
pub const FLUID_PARTICIPANT_KIND: ParticipantKind =
    ParticipantKind::new(u32::from_be_bytes(*b"FLUD"));

/// Observation channel: number of water particles
pub const FLUID_OBS_PARTICLES: u32 = 0;
/// Observation channels 1-3: the water's momentum change over the last substep (N s, x y z)
pub const FLUID_OBS_MOMENTUM_CHANGE: u32 = 1;
/// Observation channels 4-6: the impulse given to the coupled bodies over the last substep
/// (N s, x y z, summed over the bodies)
pub const FLUID_OBS_TO_BODIES: u32 = 4;
/// Observation channels 7-9: the frame damping term of the last substep (N s, x y z)
pub const FLUID_OBS_DAMPING: u32 = 7;
/// Observation channels 10-12: the vorticity confinement term of the last substep
/// (N s, x y z)
pub const FLUID_OBS_VORTICITY: u32 = 10;

const STATE_VERSION: u32 = 1;

/// Why a [`FluidParticipant`] was not built or a body not coupled
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FluidParticipantError {
    /// The per-frame retention is not in `(0, 1]` or the frame width is not positive
    Damping,
    /// The water has static solids of its own ([`Fluid::with_sdf_body`]); a resident's
    /// solids are its coupled bodies
    StaticSolid,
    /// The collider has a pose of its own; the body pose must be its only transform
    ColliderPose,
    /// The body is already coupled
    AlreadyCoupled,
}

/// Momentum terms of the last substep (N s). `fluid` is the water's momentum change;
/// the identity `fluid = gravity + walls - to_bodies + damping + vorticity + pairwise`
/// holds with `pairwise` the rounding of the pairwise stages ([`StepMomentum`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FluidLedger {
    /// The water's momentum change, `m * (sum v after - sum v before)`
    pub fluid: Vec3Fix,
    /// Gravity on the water
    pub gravity: Vec3Fix,
    /// Impulse of the fixed boundary particles on the water
    pub walls: Vec3Fix,
    /// Impulse the water gave the coupled bodies (summed)
    pub to_bodies: Vec3Fix,
    /// Frame damping (not conservative)
    pub damping: Vec3Fix,
    /// Vorticity confinement (not conservative)
    pub vorticity: Vec3Fix,
    /// The water's own stages of the substep, as [`Fluid::step_momentum`] gave them
    pub stages: StepMomentum,
}

impl FluidLedger {
    /// All terms zero
    pub const ZERO: Self = Self {
        fluid: Vec3Fix::ZERO,
        gravity: Vec3Fix::ZERO,
        walls: Vec3Fix::ZERO,
        to_bodies: Vec3Fix::ZERO,
        damping: Vec3Fix::ZERO,
        vorticity: Vec3Fix::ZERO,
        stages: StepMomentum::ZERO,
    };
}

/// PBF water as a world participant, coupled two ways to rigid bodies (see the module
/// MODEL)
pub struct FluidParticipant {
    fluid: Fluid,
    /// Stable ids of the coupled bodies, in the order of the fluid's solids
    coupled: Vec<u64>,
    /// Per-frame retention and frame width given at construction
    retention: Fix128,
    frame: Fix128,
    /// `ln(retention) / frame` (1/s)
    rate: Fix128,
    ledger: FluidLedger,
    steps: u64,
    digest: u64,
}

impl core::fmt::Debug for FluidParticipant {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FluidParticipant")
            .field("particles", &self.fluid.particle_count())
            .field("coupled", &self.coupled)
            .field("retention", &self.retention)
            .field("frame", &self.frame)
            .field("steps", &self.steps)
            .finish_non_exhaustive()
    }
}

impl FluidParticipant {
    /// Water from `fluid`, whose `config.damping` is read as the velocity retention per
    /// frame of width `frame` (s) and then applied by this participant as a per-time rate
    /// (see the module MODEL); the fluid's own per-call damping is set to one.
    ///
    /// # Errors
    ///
    /// [`FluidParticipantError::Damping`] for a retention outside `(0, 1]` or a frame
    /// width that is not positive; [`FluidParticipantError::StaticSolid`] when the fluid
    /// already has solids.
    pub fn new(mut fluid: Fluid, frame: Fix128) -> Result<Self, FluidParticipantError> {
        let retention = fluid.config.damping;
        if retention <= Fix128::ZERO || retention > Fix128::ONE || frame <= Fix128::ZERO {
            return Err(FluidParticipantError::Damping);
        }
        if fluid.body_count() != 0 {
            return Err(FluidParticipantError::StaticSolid);
        }
        let rate = if retention == Fix128::ONE {
            Fix128::ZERO
        } else {
            retention.ln() / frame
        };
        fluid.config.damping = Fix128::ONE;
        let mut p = Self {
            fluid,
            coupled: Vec::new(),
            retention,
            frame,
            rate,
            ledger: FluidLedger::ZERO,
            steps: 0,
            digest: 0,
        };
        p.digest = p.config_digest();
        Ok(p)
    }

    /// Couple the body with stable id `body` (see
    /// [`crate::solver::PhysicsWorld::body_stable_id`]): `sdf` is its solid in the body
    /// frame and its density map covers the body-frame box `[lo, hi]` (the SDF's bounds
    /// plus the fluid's kernel radius).
    ///
    /// # Errors
    ///
    /// [`FluidParticipantError::AlreadyCoupled`] for a body coupled before;
    /// [`FluidParticipantError::ColliderPose`] for a collider with a pose of its own.
    pub fn couple(
        &mut self,
        body: u64,
        sdf: SdfCollider,
        lo: Vec3Fix,
        hi: Vec3Fix,
    ) -> Result<(), FluidParticipantError> {
        if self.coupled.contains(&body) {
            return Err(FluidParticipantError::AlreadyCoupled);
        }
        self.fluid
            .add_body_in_frame(sdf, lo, hi)
            .map_err(|_| FluidParticipantError::ColliderPose)?;
        self.coupled.push(body);
        self.digest = self.config_digest();
        Ok(())
    }

    /// Stop coupling the body with stable id `body`: the water no longer sees it or pushes
    /// it. `false` when it is not coupled.
    pub fn decouple(&mut self, body: u64) -> bool {
        let Some(k) = self.coupled.iter().position(|&b| b == body) else {
            return false;
        };
        self.coupled.remove(k);
        self.fluid.remove_body(k);
        self.digest = self.config_digest();
        true
    }

    /// The water
    #[must_use]
    pub fn fluid(&self) -> &Fluid {
        &self.fluid
    }

    /// Stable ids of the coupled bodies
    #[must_use]
    pub fn coupled(&self) -> &[u64] {
        &self.coupled
    }

    /// Momentum terms of the last substep
    #[must_use]
    pub fn ledger(&self) -> FluidLedger {
        self.ledger
    }

    fn config_digest(&self) -> u64 {
        let mut h = DetHasher::default();
        let c = &self.fluid.config;
        for f in [
            c.rest_density,
            c.kernel_radius,
            c.gravity.x,
            c.gravity.y,
            c.gravity.z,
            c.viscosity,
            c.vorticity_strength,
            c.surface_tension,
            c.particle_mass,
            c.relaxation,
            c.rest_spacing,
            c.epsilon,
            c.artificial_pressure,
            self.retention,
            self.frame,
        ] {
            crate::buoyancy_zone::hash_fix(&mut h, f);
        }
        for n in [
            c.iterations as u64,
            c.substeps as u64,
            self.fluid.particle_count() as u64,
            self.fluid.boundary.len() as u64,
            self.coupled.len() as u64,
        ] {
            core::hash::Hasher::write(&mut h, &n.to_le_bytes());
        }
        for &b in &self.coupled {
            core::hash::Hasher::write(&mut h, &b.to_le_bytes());
        }
        core::hash::Hasher::finish(&h)
    }

    fn state_len(&self) -> usize {
        HEADER_LEN + self.fluid.particle_count() * 96
    }
}

/// version u32, digest u64, steps u64, the ledger's six vectors (6 * 48 bytes)
const HEADER_LEN: usize = 4 + 8 + 8 + 6 * 48;

impl Participant for FluidParticipant {
    fn kind(&self) -> ParticipantKind {
        FLUID_PARTICIPANT_KIND
    }

    fn substep(&mut self, ctx: &mut SubstepCtx<'_>, h: Fix128) -> Result<(), ParticipantFault> {
        if h <= Fix128::ZERO {
            return Err(ParticipantFault::OutOfRange);
        }
        // every coupled body must be in the world before anything changes
        let mut index = Vec::with_capacity(self.coupled.len());
        for &id in &self.coupled {
            index.push(
                ctx.body_index_of(id)
                    .ok_or(ParticipantFault::InvalidState)?,
            );
        }
        for (k, &i) in index.iter().enumerate() {
            let b = &ctx.bodies()[i];
            self.fluid.set_body_frame(
                k,
                BodyFrame {
                    position: b.position,
                    rotation: b.rotation,
                    velocity: b.velocity,
                    angular_velocity: b.angular_velocity,
                },
            );
        }
        let m = self.fluid.config.particle_mass;
        let before = sum_velocities(&self.fluid);
        self.fluid.step(h);
        let stepped = sum_velocities(&self.fluid);
        if !self.rate.is_zero() {
            let factor = if h == self.frame {
                self.retention
            } else {
                (self.rate * h).exp()
            };
            for v in &mut self.fluid.velocities {
                *v = *v * factor;
            }
        }
        let after = sum_velocities(&self.fluid);
        let stages = self.fluid.step_momentum();
        let mut to_bodies = Vec3Fix::ZERO;
        let inv_h = Fix128::ONE / h;
        for (k, &i) in index.iter().enumerate() {
            let j = self.fluid.body_impulses()[k];
            let l = self.fluid.body_angular_impulses()[k];
            to_bodies = to_bodies + j;
            ctx.add_force(i, j * inv_h)
                .map_err(|_| ParticipantFault::InvalidState)?;
            ctx.add_torque(i, l * inv_h)
                .map_err(|_| ParticipantFault::InvalidState)?;
        }
        self.ledger = FluidLedger {
            fluid: (after - before) * m,
            gravity: stages.gravity * m,
            walls: self.fluid.wall_impulse(),
            to_bodies,
            damping: (after - stepped) * m,
            vorticity: stages.vorticity * m,
            stages,
        };
        self.steps += 1;
        Ok(())
    }

    fn observe(&self, out: &mut ObservationSink) {
        out.push(
            FLUID_OBS_PARTICLES,
            Fix128::from_int(self.fluid.particle_count() as i64),
        );
        for (base, v) in [
            (FLUID_OBS_MOMENTUM_CHANGE, self.ledger.fluid),
            (FLUID_OBS_TO_BODIES, self.ledger.to_bodies),
            (FLUID_OBS_DAMPING, self.ledger.damping),
            (FLUID_OBS_VORTICITY, self.ledger.vorticity),
        ] {
            out.push(base, v.x);
            out.push(base + 1, v.y);
            out.push(base + 2, v.z);
        }
    }

    fn write_state(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.digest.to_le_bytes());
        out.extend_from_slice(&self.steps.to_le_bytes());
        let l = &self.ledger;
        for v in [
            l.fluid,
            l.gravity,
            l.walls,
            l.to_bodies,
            l.damping,
            l.vorticity,
        ] {
            put_vec(out, v);
        }
        for (x, v) in self.fluid.positions.iter().zip(&self.fluid.velocities) {
            put_vec(out, *x);
            put_vec(out, *v);
        }
    }

    fn check_state(&self, bytes: &[u8]) -> Result<(), StateError> {
        if bytes.len() != self.state_len() {
            return Err(StateError::Length {
                expected: self.state_len(),
                found: bytes.len(),
            });
        }
        if u32_at(bytes, 0) != STATE_VERSION || u64_at(bytes, 4) != self.digest {
            return Err(StateError::InvalidValue);
        }
        Ok(())
    }

    fn read_state(&mut self, bytes: &[u8]) {
        self.steps = u64_at(bytes, 12);
        let mut at = 20;
        let mut next = || {
            let v = vec_at(bytes, at);
            at += 48;
            v
        };
        let (fluid, gravity, walls, to_bodies, damping, vorticity) =
            (next(), next(), next(), next(), next(), next());
        // the stage sums are not part of the state: the next substep recomputes them
        self.ledger = FluidLedger {
            fluid,
            gravity,
            walls,
            to_bodies,
            damping,
            vorticity,
            stages: StepMomentum::ZERO,
        };
        for i in 0..self.fluid.particle_count() {
            self.fluid.positions[i] = next();
            self.fluid.velocities[i] = next();
        }
    }
}

fn sum_velocities(f: &Fluid) -> Vec3Fix {
    f.velocities.iter().fold(Vec3Fix::ZERO, |a, b| a + *b)
}

fn put_vec(out: &mut Vec<u8>, v: Vec3Fix) {
    for c in [v.x, v.y, v.z] {
        out.extend_from_slice(&c.hi.to_le_bytes());
        out.extend_from_slice(&c.lo.to_le_bytes());
    }
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    let mut x = [0u8; 4];
    x.copy_from_slice(&b[at..at + 4]);
    u32::from_le_bytes(x)
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    let mut x = [0u8; 8];
    x.copy_from_slice(&b[at..at + 8]);
    u64::from_le_bytes(x)
}

fn fix_at(b: &[u8], at: usize) -> Fix128 {
    Fix128::from_raw(u64_at(b, at) as i64, u64_at(b, at + 8))
}

fn vec_at(b: &[u8], at: usize) -> Vec3Fix {
    Vec3Fix::new(fix_at(b, at), fix_at(b, at + 16), fix_at(b, at + 32))
}
