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
//!   ([`Fluid::step`], its own `substeps` inside `h`), (3) its damping acts inside that step,
//!   `v *= exp(-(k h))` after its substeps with `k` the fluid's own
//!   [`crate::fluid::FluidConfig::damping_rate`] (1/s), (4) each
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
//!   `h`). Mass: no particles are added or removed. Not a ledger term: the impulses the
//!   world's rigid contacts give a coupled body (a body resting on a static body or on the
//!   ground) and the world's own linear and angular damping of the body; the ledger closes
//!   over the water and the bodies only where neither acts. The drop scene of the
//!   verification uses fluid boundary particles for the tank (no static rigid body) and no
//!   world damping, so it avoids both; a scene where a coupled body touches a static body
//!   is not covered by the ledger oracle. Angular momentum: the torque on each body is
//!   taken with each particle where it changed the particle's velocity, so the angular
//!   momentum of the water and the bodies changes only by the contact projections' jump
//!   ([`FluidLedger::contact_jump`], a term), by the water's own pairs
//!   ([`FluidLedger::pair_angular`], a term: PBF is not angular-conserving in the discrete
//!   step) and by the stages that change the water's own
//!   angular momentum (gravity's torque, walls, viscosity, vorticity confinement, frame
//!   damping; not angular terms of the ledger, so the angular oracle runs without them).
//! - **Range**: the coupled bodies' colliders carry no pose of their own (the body pose is
//!   the only transform, refused otherwise). A body coupled by stable id that leaves the
//!   world faults the participant ([`ParticipantFault::InvalidState`]); decouple it first
//!   ([`FluidParticipant::decouple`]). Explicit partitioned coupling is unstable for light
//!   bodies (the added-mass effect, Causin, Gerbeau & Nobile 2005). Measured in undamped water
//!   at kernel radius 0.2 m (2026-12-15, a 0.2 m box dropped from 0.2 m): density 200 kg/m^3
//!   bounces with growing energy and leaves the tank; 150, 250 and 300 bounce to 1.1-1.9 m
//!   and then float; 500 and 750 float. Floating at the end does not show a stable
//!   coupling, and the outcome is not monotone in the density. The lightest stable ratio
//!   per kernel radius is not measured yet and no refusal is made for it; such a run is not
//!   valid.
//!   Floating heights carry a measured bias: the slope of the settled height over body
//!   density is about 3 % off Archimedes at spacings 0.1 m and 0.05 m.
//! - **Approximations**: those of [`Fluid`] and of the density maps; one substep of lag
//!   between the body pose the water sees and the body's integration; the torque is taken
//!   with each particle where it changed the particle's velocity (the start of the substep
//!   for a density-map correction, the point the contact found it for a contact push).
//! - **Tiers**: L0 only.
//! - **Verification**: `tests/analytic_fluid_resident.rs`: the static coupled solid gives
//!   bit-equal states to [`Fluid::with_sdf_body`] stepped directly; the frame damping does
//!   not depend on the world's substep count (closed form `0.9 v`); the momentum ledger over
//!   a dropped body closes within a derived rounding bound, with and without damping and
//!   vorticity; the angular momentum of the water and a turned, spinning, off-centre body
//!   closes with the contact jump and the water's pair term within a derived rounding bound,
//!   with the water moving non-uniformly in at least a third of the frames; a floating box
//!   settles within half a spacing of the Archimedes height (per push at spacing 0.05 m, and
//!   a weekly table over densities 500 and 750 at spacings 0.1 and 0.05 m), and a box in
//!   the added-mass instability is off that table; a turned static solid
//!   keeps every particle out (closed-form distance); a body keeps its coupling when
//!   another is removed, and a removed coupled body faults before any write; a state of an
//!   older version is refused. Mutants: `scripts/fluid_resident_mutants.sh`.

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
/// Observation channels 13-15: the contact projections' angular momentum change of the
/// last substep (N m s, x y z, [`FluidLedger::contact_jump`])
pub const FLUID_OBS_CONTACT_JUMP: u32 = 13;
/// Observation channels 16-18: the water's own pairs' angular momentum change of the last
/// substep (N m s, x y z, [`FluidLedger::pair_angular`])
pub const FLUID_OBS_PAIR_ANGULAR: u32 = 16;

/// State version: 2 added the ledger's contact jump and pair term; 3 is the layout of 2 for
/// water damped by a rate per second (a state of version 1 or 2 is refused,
/// [`StateError::InvalidValue`])
const STATE_VERSION: u32 = 3;

/// Why a [`FluidParticipant`] was not built or a body not coupled
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FluidParticipantError {
    /// The water has static solids of its own ([`Fluid::with_sdf_body`]); a resident's
    /// solids are its coupled bodies
    StaticSolid,
    /// The collider has a pose of its own; the body pose must be its only transform
    ColliderPose,
    /// The body is already coupled
    AlreadyCoupled,
    /// The collider's field has walls
    /// ([`crate::fluid::MovingBodyRefusal::Walled`])
    Walled(crate::sdf_collider::WalledFieldRefusal),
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
    /// Impulse of the fixed boundary particles and the tank wall on the water
    pub walls: Vec3Fix,
    /// Impulse the water gave the coupled bodies (summed)
    pub to_bodies: Vec3Fix,
    /// Frame damping (not conservative)
    pub damping: Vec3Fix,
    /// Vorticity confinement (not conservative)
    pub vorticity: Vec3Fix,
    /// Angular momentum (N m s) the contact projections changed without a force
    /// ([`Fluid::contact_jump`]): with it, the angular momentum of the water and the coupled
    /// bodies closes over a substep where no gravity, walls, viscosity, cohesion, vorticity
    /// or frame damping act (those stages change the water's angular momentum and are not
    /// angular terms of this ledger)
    pub contact_jump: Vec3Fix,
    /// Angular momentum (N m s) the water's own pairs changed ([`Fluid::pair_angular`]):
    /// Position Based Fluids keep linear momentum pair by pair but not angular momentum in
    /// the discrete step, a term of the same angular identity
    pub pair_angular: Vec3Fix,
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
        contact_jump: Vec3Fix::ZERO,
        pair_angular: Vec3Fix::ZERO,
        stages: StepMomentum::ZERO,
    };
}

/// PBF water as a world participant, coupled two ways to rigid bodies (see the module
/// MODEL)
pub struct FluidParticipant {
    fluid: Fluid,
    /// Stable ids of the coupled bodies, in the order of the fluid's solids
    coupled: Vec<u64>,
    ledger: FluidLedger,
    steps: u64,
    digest: u64,
}

impl core::fmt::Debug for FluidParticipant {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FluidParticipant")
            .field("particles", &self.fluid.particle_count())
            .field("coupled", &self.coupled)
            .field("damping_rate", &self.fluid.config.damping_rate)
            .field("steps", &self.steps)
            .finish_non_exhaustive()
    }
}

impl FluidParticipant {
    /// Water from `fluid`, stepped with its own configuration (its `damping_rate` is per
    /// second, so it needs no frame width: see the module MODEL).
    ///
    /// # Errors
    ///
    /// [`FluidParticipantError::StaticSolid`] when the fluid already has solids.
    pub fn new(fluid: Fluid) -> Result<Self, FluidParticipantError> {
        if fluid.body_count() != 0 {
            return Err(FluidParticipantError::StaticSolid);
        }
        let mut p = Self {
            fluid,
            coupled: Vec::new(),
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
    /// [`FluidParticipantError::ColliderPose`] for a collider with a pose of its own;
    /// [`FluidParticipantError::Walled`] for a field with walls. Nothing changes on a
    /// refusal.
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
            .map_err(|e| match e {
                crate::fluid::MovingBodyRefusal::ColliderPose => {
                    FluidParticipantError::ColliderPose
                }
                crate::fluid::MovingBodyRefusal::Walled(r) => FluidParticipantError::Walled(r),
            })?;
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

    /// The water's kernel radius (m): a coupled solid's density map must reach this far
    /// past its surface
    #[must_use]
    pub fn kernel_radius(&self) -> Fix128 {
        self.fluid.config.kernel_radius
    }

    /// Stable ids of the coupled bodies
    #[must_use]
    pub fn coupled(&self) -> &[u64] {
        &self.coupled
    }

    /// The particles of a state written by [`Participant::write_state`] as `(position,
    /// velocity)` pairs, or `None` when `state` is not a state of this version (a wrong
    /// version, or a length that is not the header plus whole particles).
    #[must_use]
    pub fn particles(state: &[u8]) -> Option<Vec<(Vec3Fix, Vec3Fix)>> {
        if state.len() < HEADER_LEN || u32_at(state, 0) != STATE_VERSION {
            return None;
        }
        let body = state.len() - HEADER_LEN;
        if body % PARTICLE_LEN != 0 {
            return None;
        }
        Some(
            (0..body / PARTICLE_LEN)
                .map(|i| {
                    let at = HEADER_LEN + i * PARTICLE_LEN;
                    (vec_at(state, at), vec_at(state, at + 48))
                })
                .collect(),
        )
    }

    // no friction coefficient and no ground resistance is hashed: a fluid with solids of its own is
    // refused and `couple` takes neither, so every body here is without them; one given to `couple`
    // belongs in here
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
            c.damping_rate.per_second(),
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
        // the tank is configuration: hashed only when set, after every other word, so the
        // digest of water without a tank is the one it had before tanks existed, and a state
        // of a tank world is refused by water without that tank (and the reverse)
        if let Some(tank) = self.fluid.tank() {
            core::hash::Hasher::write(&mut h, b"TANK");
            for v in [tank.lower(), tank.upper()] {
                for c in [v.x, v.y, v.z] {
                    crate::buoyancy_zone::hash_fix(&mut h, c);
                }
            }
        }
        core::hash::Hasher::finish(&h)
    }

    fn state_len(&self) -> usize {
        HEADER_LEN + self.fluid.particle_count() * PARTICLE_LEN
    }
}

/// version u32, digest u64, steps u64, the ledger's eight vectors (8 * 48 bytes)
const HEADER_LEN: usize = 4 + 8 + 8 + 8 * 48;

/// A particle in the state: position and velocity, 48 bytes each
const PARTICLE_LEN: usize = 2 * 48;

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
        // a centre outside the tank before the step was written there, refused before any write (the water's positions
        // are reachable through `PhysicsWorld::with_participant_mut`): a fault, not a leak
        if self.fluid.escaped() > 0 {
            return Err(ParticipantFault::InvalidState);
        }
        // a solid whose field has walls the contact reads would cross: refused before
        // the body frames (the first write) are set
        self.fluid
            .check_solids_refusal()
            .map_err(|_| ParticipantFault::Walled)?;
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
        // a solid refused at a read: the water finished its step without that solid's
        // contact (see `Fluid::step`); the substep is staged as any other and then
        // reported, so the world records the fault after a whole substep
        let refused_at_read = match self.fluid.step(h) {
            Ok(()) => false,
            Err(crate::fluid::FluidStepRefusal::Body(_)) => true,
            // `h > 0` was checked above, before any write; a refusal of the step's
            // length here is a fault of this resident, not a solid's read
            Err(crate::fluid::FluidStepRefusal::NonPositiveDt(_)) => {
                return Err(ParticipantFault::OutOfRange)
            }
        };
        // the step holds every centre in the tank by construction; one outside now means a
        // stage bypassed it, recorded as a fault after the whole substep
        if self.fluid.escaped() > 0 {
            return Err(ParticipantFault::InvalidState);
        }
        let after = sum_velocities(&self.fluid);
        let stages = self.fluid.step_momentum();
        let mut to_bodies = Vec3Fix::ZERO;
        let inv_h = Fix128::ONE / h;
        // The staging below cannot fail after the water has stepped: `SubstepCtx::new`
        // refuses a context without one force slot per body, and `body_index_of` returns an
        // index only when the stable ids cover the bodies one to one, so every `i` read
        // above (before any write) is a body with a slot. The `?` stays as a fault, never
        // reached; `a_context_without_ids_for_its_bodies_faults_before_any_write` hits the
        // guard that makes it so.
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
            damping: stages.damping * m,
            vorticity: stages.vorticity * m,
            contact_jump: self.fluid.contact_jump(),
            pair_angular: self.fluid.pair_angular(),
            stages,
        };
        self.steps += 1;
        if refused_at_read {
            return Err(ParticipantFault::Walled);
        }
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
            (FLUID_OBS_CONTACT_JUMP, self.ledger.contact_jump),
            (FLUID_OBS_PAIR_ANGULAR, self.ledger.pair_angular),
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
            l.contact_jump,
            l.pair_angular,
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
        let (fluid, gravity, walls, to_bodies, damping, vorticity, contact_jump, pair_angular) = (
            next(),
            next(),
            next(),
            next(),
            next(),
            next(),
            next(),
            next(),
        );
        // the stage sums are not part of the state: the next substep recomputes them
        self.ledger = FluidLedger {
            fluid,
            gravity,
            walls,
            to_bodies,
            damping,
            vorticity,
            contact_jump,
            pair_angular,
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

#[cfg(test)]
mod tests {
    use super::{FluidParticipant, FluidParticipantError};
    use crate::fluid::{Fluid, FluidConfig};
    use crate::math::{Fix128, QuatFix, Vec3Fix};
    use crate::sdf_collider::{ClosureSdf, SdfCollider};

    fn ball(position: Vec3Fix) -> SdfCollider {
        ball_posed(position, QuatFix::IDENTITY)
    }

    fn ball_posed(position: Vec3Fix, rotation: QuatFix) -> SdfCollider {
        let sphere = ClosureSdf::new(
            |x, y, z| z.mul_add(z, x.mul_add(x, y * y)).sqrt() - 0.1,
            |x, y, z| {
                let len = z.mul_add(z, x.mul_add(x, y * y)).sqrt();
                if len < 1e-10 {
                    (0.0, 1.0, 0.0)
                } else {
                    (x / len, y / len, z / len)
                }
            },
        );
        SdfCollider::new_static(Box::new(sphere), position, rotation)
            .expect("a sphere without walls")
    }

    fn water() -> Fluid {
        let cfg = FluidConfig::default();
        Fluid::new(vec![Vec3Fix::from_f32(0.5, 0.5, 0.5)], cfg)
    }

    fn reach() -> (Vec3Fix, Vec3Fix) {
        (
            Vec3Fix::from_f32(-0.3, -0.3, -0.3),
            Vec3Fix::from_f32(0.3, 0.3, 0.3),
        )
    }

    /// Water that already has a static solid is refused: a resident's solids are its bodies
    #[test]
    fn water_with_a_static_solid_is_refused() {
        let (lo, hi) = reach();
        let fluid = water()
            .with_sdf_body(ball(Vec3Fix::ZERO), lo, hi)
            .expect("a sphere without walls");
        assert_eq!(
            FluidParticipant::new(fluid).err(),
            Some(FluidParticipantError::StaticSolid)
        );
    }

    /// A body is coupled once; a collider with a pose of its own is refused and changes
    /// nothing; decoupling removes the body's solid and a second decouple reports false
    #[test]
    fn coupling_is_once_per_body_and_decoupling_undoes_it() {
        let (lo, hi) = reach();
        let mut p = FluidParticipant::new(water()).expect("resident");
        let digest = p.digest;
        p.couple(7, ball(Vec3Fix::ZERO), lo, hi).expect("coupled");
        assert_eq!(p.coupled(), &[7]);
        assert_eq!(p.fluid.body_count(), 1);
        assert_ne!(
            p.digest, digest,
            "the coupling is part of the configuration digest"
        );
        let coupled = p.digest;
        assert_eq!(
            p.couple(7, ball(Vec3Fix::ZERO), lo, hi),
            Err(FluidParticipantError::AlreadyCoupled)
        );
        assert_eq!(
            p.couple(8, ball(Vec3Fix::from_f32(0.1, 0.0, 0.0)), lo, hi),
            Err(FluidParticipantError::ColliderPose)
        );
        // a pose by rotation alone is a pose too
        assert_eq!(
            p.couple(
                9,
                ball_posed(
                    Vec3Fix::ZERO,
                    QuatFix::from_axis_angle(Vec3Fix::UNIT_Z, Fix128::from_ratio(1, 2))
                ),
                lo,
                hi
            ),
            Err(FluidParticipantError::ColliderPose)
        );
        assert_eq!(p.coupled(), &[7], "a refusal couples nothing");
        assert_eq!(p.fluid.body_count(), 1);
        assert_eq!(p.digest, coupled, "a refusal leaves the digest as it was");
        assert!(p.decouple(7));
        assert!(p.coupled().is_empty());
        assert_eq!(p.fluid.body_count(), 0);
        assert_eq!(p.digest, digest, "decoupling restores the digest");
        assert!(!p.decouple(7), "a second decouple finds nothing");
    }
}
