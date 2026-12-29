//! The world side of the participant contract ([`crate::world_participant`]):
//! registration, the checked step, faults, observation and shared fields.
//! Like the contract itself, this API is unstable and may change in a minor
//! release (see the module documentation of [`crate::world_participant`]).
//!
//! Where the participants run: in every step loop ([`PhysicsWorld::step`]
//! for XPBD and TGS, [`PhysicsWorld::step_parallel`],
//! [`PhysicsWorld::step_with_bridge`]) at the start of each substep, before
//! the substep body. The width `h` is the one of the substep loop that runs,
//! so it depends on the path, not only on the backend: `h = dt / substeps`
//! (a [`Fix128`] division) on [`PhysicsWorld::step`] with XPBD, and on
//! [`PhysicsWorld::step_parallel`] and [`PhysicsWorld::step_with_bridge`]
//! whatever the backend (both always run the XPBD substep loop); only
//! [`PhysicsWorld::step`] under [`super::SolverBackend::Tgs`] hands the
//! width the TGS solve itself uses, `dt · from_f32(1 / substeps)` (equal to
//! `dt / substeps` when `substeps` is a power of two, otherwise it can differ
//! in the last bits). Step rules are checked against that same width. Per
//! substep:
//!
//! 1. [`run_substep_with_sdf_contacts`] calls the participants in their run
//!    order with the bodies as they are at the start of the substep and the
//!    SDF contacts resolved so far in the step, and commits the staged field
//!    writes;
//! 2. the summed forces reach the dynamic bodies, `v += F·inv_mass·h` and
//!    `ω += I⁻¹·τ·h` (checked: a result out of range leaves the body as it was
//!    and records [`WorldFault::ForceOutOfRange`]; the check covers the
//!    intermediate `F·inv_mass` and `I⁻¹·τ` too, not only the final `·h`);
//!    the sums themselves are not checked: [`ForceAccumulator`] adds with the
//!    wrapping addition of [`Fix128`] (in [`run_substep_with_sdf_contacts`] and in
//!    [`ForceAccumulator::merge`]), so staged forces whose sum leaves the
//!    range wrap before this step sees them; a sleeping or parked body is
//!    woken (and unparked) when the change applied to it, `Δv` or `Δω`, is
//!    non-zero in any component ([`wakes_parked_body`], no sleep threshold),
//!    and left asleep only when both round to exactly zero;
//! 3. the substep body runs as before;
//! 4. when the world's overflow flag ([`PhysicsWorld::overflow_detected`])
//!    went up during the substep, [`WorldFault::RigidOverflow`] is recorded.
//!
//! With no participant registered none of this runs: the step is the one it
//! was before participants existed, bit for bit, and no fault is recorded
//! (the overflow flag then stays a flag, as it always was).
//!
//! Participants that stage nothing (no force, no torque, no field) leave the
//! bodies bit for bit as in the same world without them, for every substep
//! count and on every path: that is why TGS hands its own width to the
//! participants instead of `dt / substeps`.
//!
//! Participants exist only with the `std` feature (they are held behind a
//! [`std::sync::Mutex`] so that the world stays `Sync` while a participant
//! is only `Send`).

use super::{BodyObservation, PhysicsWorld};
use crate::math::Fix128;
#[cfg(feature = "std")]
use crate::math::Vec3Fix;
#[cfg(feature = "std")]
use crate::world_participant::{
    run_substep_tracked, wakes_parked_body, ForceAccumulator, ObservationSink, Observed,
    Participant, ParticipantAccessError, ParticipantFault, ParticipantKind, ParticipantPlan,
    StepRule, StoredParticipant, SubstepTime, Typed, WorldReads,
};
use crate::world_participant::{
    FieldBoard, FieldError, FieldLayout, FieldMode, PortId, RegisterError, StepError, WorldFault,
};

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

/// Why [`PhysicsWorld::declare_field`] refused a field. The world is
/// unchanged.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DeclareFieldError {
    /// The board refused the field ([`FieldBoard::declare`]).
    Field(FieldError),
    /// With the new field the ports of the registered participants no longer
    /// fit (a plain read of the new field, or a second writer of a
    /// [`FieldMode::Replace`] field); see [`crate::world_participant::check_field_ports`].
    Ports(RegisterError),
}

impl core::fmt::Display for DeclareFieldError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Field(e) => write!(f, "field refused by the board: {e:?}"),
            Self::Ports(e) => write!(f, "field does not fit the registered ports: {e:?}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for DeclareFieldError {}

/// `a + b` per component, or `None` when a sum leaves the range of [`Fix128`].
#[cfg(feature = "std")]
fn checked_add_vec(a: Vec3Fix, b: Vec3Fix) -> Option<Vec3Fix> {
    let add = |x: Fix128, y: Fix128| -> Option<Fix128> {
        let wide = |f: Fix128| (i128::from(f.hi) << 64) | i128::from(f.lo);
        let s = wide(x).checked_add(wide(y))?;
        Some(Fix128 {
            hi: (s >> 64) as i64,
            lo: s as u64,
        })
    };
    Some(Vec3Fix::new(add(a.x, b.x)?, add(a.y, b.y)?, add(a.z, b.z)?))
}

/// The participant list behind the mutex, recovering it if a participant
/// panicked while the lock was held.
#[cfg(feature = "std")]
fn list_mut(
    m: &mut std::sync::Mutex<Vec<Box<dyn StoredParticipant>>>,
) -> &mut Vec<Box<dyn StoredParticipant>> {
    m.get_mut()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The world's fault slot while [`PhysicsWorld::with_participant_mut`] runs its closure:
/// dropped while still armed (the closure unwound before the participant was checked),
/// it records [`WorldFault::Panicked`].
#[cfg(feature = "std")]
struct UncheckedAccess<'a> {
    fault: &'a mut Option<WorldFault>,
    armed: bool,
}

#[cfg(feature = "std")]
impl UncheckedAccess<'_> {
    /// Record `fault` unless one is recorded (as `PhysicsWorld::record_fault`)
    fn record(&mut self, fault: WorldFault) {
        if self.fault.is_none() {
            *self.fault = Some(fault);
        }
    }
}

#[cfg(feature = "std")]
impl Drop for UncheckedAccess<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.record(WorldFault::Panicked);
        }
    }
}

impl PhysicsWorld {
    // ── Registration ─────────────────────────────────────────────────────

    /// Register `participant`; it runs in every substep from the next step on.
    /// Returns its registration index.
    ///
    /// The participant's ports ([`Participant::ports`]) are read once, here,
    /// and checked with the ports of the participants already registered and
    /// the world's fields ([`ParticipantPlan::new`]). A
    /// [`StepRule::Fixed`] step is checked against the substep at every step
    /// ([`StepError::Rule`]), because the substep is only known then.
    ///
    /// # Errors
    ///
    /// [`RegisterError::NonPositiveStep`] for `StepRule::Fixed(Δt ≤ 0)`,
    /// [`RegisterError::Order`] when the ports would form a loop,
    /// [`RegisterError::Field`] when they do not fit the fields. The world is
    /// unchanged.
    #[cfg(feature = "std")]
    pub fn add_participant(
        &mut self,
        participant: Box<dyn Participant>,
    ) -> Result<usize, RegisterError> {
        self.register(Box::new(participant))
    }

    /// [`Self::add_participant`] for a participant of a known type: the same
    /// checks and the same registration index, and the participant stays
    /// reachable as a `T` through [`Self::with_participant_mut`] (one added
    /// with [`Self::add_participant`] is not). Participants added either way
    /// share one registration order.
    ///
    /// # Errors
    ///
    /// As [`Self::add_participant`]; the world is unchanged.
    #[cfg(feature = "std")]
    pub fn add_participant_typed<T: Participant + 'static>(
        &mut self,
        participant: T,
    ) -> Result<usize, RegisterError> {
        self.register(Box::new(Typed(participant)))
    }

    /// The one registration path behind [`Self::add_participant`] and
    /// [`Self::add_participant_typed`].
    #[cfg(feature = "std")]
    fn register(&mut self, stored: Box<dyn StoredParticipant>) -> Result<usize, RegisterError> {
        let participant = stored.participant();
        if let StepRule::PerFrame(steps) = participant.step_rule() {
            if steps == 0 {
                return Err(RegisterError::NonPositiveStep);
            }
            if steps as usize > self.config.substeps {
                return Err(RegisterError::StepsPerFrameAboveSubsteps {
                    steps,
                    substeps: self.config.substeps,
                });
            }
        }
        if let StepRule::Fixed(step) = participant.step_rule() {
            if step <= Fix128::ZERO {
                return Err(RegisterError::NonPositiveStep);
            }
        }
        let list = list_mut(&mut self.participants);
        list.push(stored);
        match ParticipantPlan::for_stored(list, &self.fields) {
            Ok(plan) => {
                self.participant_plan = Some(plan);
                Ok(list.len() - 1)
            }
            Err(e) => {
                list.pop();
                Err(e)
            }
        }
    }

    /// Declare `fields` and add `participant`, which uses them: both, or neither. `None`, and
    /// the world is unchanged, when a field or the participant is refused.
    #[cfg(any(feature = "wasm", test))]
    pub(crate) fn add_participant_with_fields<T: Participant + 'static>(
        &mut self,
        participant: T,
        fields: Vec<(PortId, FieldLayout, FieldMode)>,
    ) -> Option<usize> {
        let board = self.fields.clone();
        let declared = fields
            .into_iter()
            .try_for_each(|(id, layout, mode)| self.declare_field(id, layout, mode).ok());
        let added = declared.and_then(|()| self.add_participant_typed(participant).ok());
        if added.is_none() {
            // the plan of the participants already there fitted the board as it was
            let list = list_mut(&mut self.participants);
            self.participant_plan = (!list.is_empty())
                .then(|| ParticipantPlan::for_stored(list, &board).ok())
                .flatten();
            self.fields = board;
        }
        added
    }

    /// Run `f` on the registered participant at `index` as its concrete type
    /// `T`, and return what `f` returns.
    ///
    /// The participant's kind, step rule, ports and semantics identifier are
    /// read before `f` and again after it: they fix the world's execution plan
    /// and law identifier and must not change while it is registered. If any
    /// of them changed, the world records [`WorldFault::Participant`] with
    /// [`ParticipantFault::InvalidState`] for that participant (steps are then
    /// refused until [`Self::clear_fault`]); what `f` did is not undone. If `f`
    /// panics, the participant was not checked: the world records
    /// [`WorldFault::Panicked`] as the panic leaves this call.
    ///
    /// # Errors
    ///
    /// [`ParticipantAccessError::Faulted`] while a fault is recorded (checked
    /// first, nothing is touched); [`ParticipantAccessError::IndexOutOfRange`]
    /// for an index past the last participant;
    /// [`ParticipantAccessError::WrongKind`] when it is not a `T`;
    /// [`ParticipantAccessError::InvariantChanged`] as above.
    #[cfg(feature = "std")]
    pub fn with_participant_mut<T: Participant + 'static, R>(
        &mut self,
        index: usize,
        f: impl FnOnce(&mut T) -> R,
    ) -> Result<R, ParticipantAccessError> {
        if self.fault().is_some() {
            return Err(ParticipantAccessError::Faulted);
        }
        let list = list_mut(&mut self.participants);
        let p = list
            .get_mut(index)
            .ok_or(ParticipantAccessError::IndexOutOfRange)?;
        let seen = |p: &dyn Participant| (p.step_rule(), p.ports().to_vec(), p.semantics_id());
        let kind = p.participant().kind();
        let before = seen(p.participant());
        let t = p
            .any_mut()
            .and_then(|a| a.downcast_mut::<T>())
            .ok_or(ParticipantAccessError::WrongKind)?;
        // armed from here until the check after `f` has run: if `f` unwinds, the
        // participant may be half changed and nothing checked it, so the world is
        // faulted on the way out
        let mut guard = UncheckedAccess {
            fault: &mut self.fault,
            armed: true,
        };
        let out = f(t);
        let after = seen(p.participant());
        let moved = p.participant().kind() != kind || after != before;
        guard.armed = false;
        if moved {
            guard.record(WorldFault::Participant {
                index,
                kind,
                fault: ParticipantFault::InvalidState,
            });
            return Err(ParticipantAccessError::InvariantChanged);
        }
        Ok(out)
    }

    /// Read participant `index` when it is a `T`. Unlike [`Self::with_participant_mut`] this
    /// works while a fault is recorded: nothing can be changed through it.
    #[cfg(any(feature = "wasm", test))]
    pub(crate) fn participant_as<T: Participant + 'static, R>(
        &self,
        index: usize,
        f: impl FnOnce(&T) -> R,
    ) -> Option<R> {
        let list = self.lock_participants();
        list.get(index)?.any()?.downcast_ref::<T>().map(f)
    }

    /// Number of registered participants.
    #[cfg(feature = "std")]
    #[must_use]
    pub fn participant_count(&self) -> usize {
        self.lock_participants().len()
    }

    /// Kind, step rule and ports of each registered participant, in
    /// registration order: what `law_id` can observe of them.
    #[cfg(feature = "std")]
    pub(crate) fn participant_law_parts(
        &self,
    ) -> Vec<(
        crate::world_participant::ParticipantKind,
        crate::world_participant::StepRule,
        Vec<crate::world_participant::Port>,
    )> {
        self.lock_participants()
            .iter()
            .map(|p| {
                let p = p.participant();
                (p.kind(), p.step_rule(), p.ports().to_vec())
            })
            .collect()
    }

    /// The semantics identifier each registered participant declares
    /// ([`Participant::semantics_id`]), in registration order.
    #[cfg(feature = "std")]
    pub(crate) fn participant_semantics_ids(&self) -> Vec<Option<[u8; 32]>> {
        self.lock_participants()
            .iter()
            .map(|p| p.participant().semantics_id())
            .collect()
    }

    /// The kinds of the registered participants, in registration order.
    #[cfg(feature = "std")]
    #[must_use]
    pub fn participant_kinds(&self) -> Vec<ParticipantKind> {
        self.lock_participants()
            .iter()
            .map(|p| p.participant().kind())
            .collect()
    }

    /// The state of participant `index` as its [`Participant::write_state`]
    /// writes it (the payload a snapshot holds), or `None` for an index past
    /// the last participant.
    #[cfg(feature = "std")]
    #[must_use]
    pub fn participant_state(&self, index: usize) -> Option<Vec<u8>> {
        let list = self.lock_participants();
        let p = list.get(index)?.participant();
        let mut out = Vec::new();
        p.write_state(&mut out);
        Some(out)
    }

    /// What participant `index` reports ([`Participant::observe`]):
    /// [`Observed::Undecided`] while a fault is recorded, `None` for an index
    /// past the last participant.
    #[cfg(feature = "std")]
    #[must_use]
    pub fn observe_participant(&self, index: usize) -> Option<Observed<ObservationSink>> {
        let list = self.lock_participants();
        let p = list.get(index)?.participant();
        if self.fault().is_some() {
            return Some(Observed::Undecided);
        }
        let mut sink = ObservationSink::new();
        p.observe(&mut sink);
        Some(Observed::Exact(sink))
    }

    #[cfg(feature = "std")]
    fn lock_participants(&self) -> std::sync::MutexGuard<'_, Vec<Box<dyn StoredParticipant>>> {
        self.participants
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The participants in registration order, for the snapshot writer.
    #[cfg(feature = "std")]
    pub(super) fn write_participants(&self, out: &mut Vec<(u32, Vec<u8>)>) {
        for p in self.lock_participants().iter() {
            let p = p.participant();
            let mut payload = Vec::new();
            p.write_state(&mut payload);
            out.push((p.kind().get(), payload));
        }
    }

    /// Check snapshot payloads against the registered participants (kinds,
    /// count, order, then every payload) without changing anything.
    pub(super) fn check_participants(
        &mut self,
        stored: &[(u32, Vec<u8>)],
    ) -> Result<(), super::WorldSnapshotError> {
        #[cfg(feature = "std")]
        {
            let list = list_mut(&mut self.participants);
            let snapshot: Vec<ParticipantKind> =
                stored.iter().map(|s| ParticipantKind::new(s.0)).collect();
            let world: Vec<ParticipantKind> = list.iter().map(|p| p.participant().kind()).collect();
            if let Some(m) =
                crate::world_participant::ParticipantMismatch::classify(&snapshot, &world)
            {
                return Err(super::WorldSnapshotError::ParticipantMismatch(m));
            }
            for (index, (p, (_, payload))) in list.iter().zip(stored).enumerate() {
                p.participant().check_state(payload).map_err(|error| {
                    super::WorldSnapshotError::ParticipantState { index, error }
                })?;
            }
            Ok(())
        }
        #[cfg(not(feature = "std"))]
        {
            if stored.is_empty() {
                Ok(())
            } else {
                Err(super::WorldSnapshotError::ParticipantMismatch(
                    crate::world_participant::ParticipantMismatch::Count {
                        snapshot: stored.len(),
                        world: 0,
                    },
                ))
            }
        }
    }

    /// Read payloads [`Self::check_participants`] accepted.
    pub(super) fn read_participants(&mut self, stored: &[(u32, Vec<u8>)]) {
        #[cfg(feature = "std")]
        for (p, (_, payload)) in list_mut(&mut self.participants).iter_mut().zip(stored) {
            p.participant_mut().read_state(payload);
        }
        #[cfg(not(feature = "std"))]
        debug_assert!(stored.is_empty(), "checked by check_participants");
    }

    // ── Faults ───────────────────────────────────────────────────────────

    /// The first fault recorded, if any. While one is recorded,
    /// [`Self::step`] refuses to run ([`StepError::Faulted`]) and the
    /// checked observations are undecided. It is part of the snapshot.
    ///
    /// A panic that left a participant call part way through is a fault too:
    /// a participant that panics inside its substep is recorded as
    /// [`WorldFault::Participant`] with [`ParticipantFault::Panicked`], and a
    /// panic elsewhere in a step, or in a participant's `observe` /
    /// `write_state` while the world holds its participants, as
    /// [`WorldFault::Panicked`]. The latter is read from the participant
    /// lock, so it is reported from the moment of the panic, also through a
    /// shared reference.
    #[must_use]
    pub fn fault(&self) -> Option<WorldFault> {
        self.fault.or_else(|| {
            #[cfg(feature = "std")]
            if self.participants.is_poisoned() {
                return Some(WorldFault::Panicked);
            }
            None
        })
    }

    /// Forget the recorded fault so that steps run again. The world's
    /// overflow flag ([`Self::overflow_detected`]) is not touched.
    pub fn clear_fault(&mut self) {
        self.fault = None;
        #[cfg(feature = "std")]
        self.participants.clear_poison();
    }

    /// Run `body` on the world; a panic out of it records
    /// [`WorldFault::Panicked`] (unless a fault is already recorded, such as
    /// the participant's own) and then continues to the caller.
    pub(crate) fn recording_panics<T>(&mut self, body: impl FnOnce(&mut Self) -> T) -> T {
        #[cfg(feature = "std")]
        {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| body(self))) {
                Ok(v) => v,
                Err(payload) => {
                    self.record_panic();
                    std::panic::resume_unwind(payload)
                }
            }
        }
        #[cfg(not(feature = "std"))]
        {
            body(self)
        }
    }

    /// Record [`WorldFault::Panicked`] unless a fault is already recorded.
    #[cfg(feature = "std")]
    pub(crate) fn record_panic(&mut self) {
        self.record_fault(WorldFault::Panicked);
    }

    /// The fault as stored (snapshot writer and reader).
    pub(super) fn set_fault(&mut self, fault: Option<WorldFault>) {
        self.fault = fault;
    }

    pub(super) fn record_fault(&mut self, fault: WorldFault) {
        if self.fault.is_none() {
            self.fault = Some(fault);
        }
    }

    /// [`Self::observe_body`], or [`Observed::Undecided`] while a fault is
    /// recorded or the overflow flag is up (the values may have left the
    /// range of [`Fix128`]); `None` for an index past the last body.
    #[must_use]
    pub fn observe_body_checked(
        &self,
        body_idx: usize,
    ) -> Option<crate::world_participant::Observed<BodyObservation>> {
        let o = self.observe_body(body_idx)?;
        Some(if self.fault().is_some() || self.overflow_detected {
            crate::world_participant::Observed::Undecided
        } else {
            crate::world_participant::Observed::Exact(o)
        })
    }

    // ── Shared fields ────────────────────────────────────────────────────

    /// The world's shared fields.
    #[must_use]
    pub const fn fields(&self) -> &FieldBoard {
        &self.fields
    }

    /// Declare shared field `id`, all samples zero. Declare a field before
    /// the participants that use it.
    ///
    /// # Errors
    ///
    /// [`DeclareFieldError::Field`] when the board refuses it,
    /// [`DeclareFieldError::Ports`] when the registered participants' ports
    /// no longer fit with it. The world is unchanged.
    pub fn declare_field(
        &mut self,
        id: PortId,
        layout: FieldLayout,
        mode: FieldMode,
    ) -> Result<(), DeclareFieldError> {
        let mut board = self.fields.clone();
        board
            .declare(id, layout, mode)
            .map_err(DeclareFieldError::Field)?;
        #[cfg(feature = "std")]
        {
            let list = list_mut(&mut self.participants);
            if !list.is_empty() {
                let plan =
                    ParticipantPlan::for_stored(list, &board).map_err(DeclareFieldError::Ports)?;
                self.participant_plan = Some(plan);
            }
        }
        self.fields = board;
        Ok(())
    }

    /// Set the committed value of field `id` (an initial condition, between
    /// steps).
    ///
    /// # Errors
    ///
    /// [`FieldError::Unknown`] or [`FieldError::Length`]; the field is
    /// unchanged.
    pub fn set_field(&mut self, id: PortId, values: &[Fix128]) -> Result<(), FieldError> {
        self.fields.set(id, values)
    }

    /// The field section as stored (snapshot writer and reader).
    pub(super) fn fields_mut(&mut self) -> &mut FieldBoard {
        &mut self.fields
    }

    // ── Checked step ─────────────────────────────────────────────────────

    /// Step simulation by dt (in fixed-point seconds)
    ///
    /// Integrated pipeline:
    /// 1. Begin event frame
    /// 2. Apply force fields to body velocities
    /// 3. Detect collisions (BVH broad-phase + sphere narrow-phase)
    /// 4. Substep loop (joint motors, integrate, solve constraints + joints,
    ///    update velocities)
    /// 5. Update sleeping states
    /// 6. End event frame (generates end-of-contact events)
    ///
    /// Deterministic: same inputs always produce same outputs.
    ///
    /// # Limitation: joints
    ///
    /// - `step` solves the joints once per substep, after and outside the
    ///   `iterations` loop that solves distance and contact constraints.
    /// - Joint compliance is therefore exact XPBD with respect to substeps:
    ///   each substep's single solve starts from `λ = 0`, so a compliant joint
    ///   under a constant load `F` settles at the stretch `F · compliance`
    ///   whatever `iterations` is.
    /// - Convergence of a rigid joint chain depends on `substeps` only, not on
    ///   `iterations`.
    ///
    /// # Checks
    ///
    /// The step refuses to run when it cannot run normally. In order: while a
    /// fault is recorded the step is refused ([`StepError::Faulted`]) and the
    /// world is unchanged; a non-positive `dt` changes nothing and is `Ok`;
    /// every body that reads a walled SDF collider must do so within its
    /// clearance (the reach of the body's shape, before the margin;
    /// [`StepError::WalledField`]); every participant's step rule is checked
    /// against the substep width `h` the participants are handed
    /// (`dt / substeps`, or the TGS width under [`super::SolverBackend::Tgs`],
    /// see the module documentation and `step_parallel` (feature
    /// `parallel`); [`StepError::Rule`]) and every [`FieldLayout::PerBody`]
    /// field against the body count ([`StepError::BodyCount`]); each refused
    /// with the world unchanged. Then the step runs (see the module
    /// documentation of [`crate::world_participant`]); when a fault was
    /// recorded during it the step still ran to the end and
    /// [`StepError::FaultRaised`] reports it.
    ///
    /// With no participant registered and no walled SDF collider, the step is
    /// refused only for a recorded fault, and runs as it always did, bit for
    /// bit.
    ///
    /// # Errors
    ///
    /// See above.
    pub fn step(&mut self, dt: Fix128) -> Result<(), StepError> {
        if !self.check_step(
            dt,
            self.participant_substep_width(dt),
            self.contact_width(dt),
        )? {
            return Ok(());
        }
        self.recording_panics(|w| w.run_step(dt));
        self.fault
            .map_or(Ok(()), |f| Err(StepError::FaultRaised(f)))
    }

    /// The refusal [`Self::step`] would make for a step of `dt`, without
    /// stepping: the same checks in the same order (see `# Checks` on
    /// [`Self::step`]), so `Ok` here means the step will run (a non-positive
    /// `dt` included, which runs as nothing). Reads the world only.
    ///
    /// For an entry point that writes the world before it steps (a replay
    /// applying recorded inputs, a frame advance applying player inputs, a
    /// half kick): call this before the first write, and return its error
    /// with nothing written. [`Self::step`] makes the same checks again, so a
    /// write in between that changes the outcome is still refused there.
    ///
    /// # Errors
    ///
    /// Each pre-step refusal of [`Self::step`]; never
    /// [`StepError::FaultRaised`] (nothing runs).
    pub fn check_step_refusal(&self, dt: Fix128) -> Result<(), StepError> {
        self.check_step(
            dt,
            self.participant_substep_width(dt),
            self.contact_width(dt),
        )
        .map(|_| ())
    }

    /// Step with batched constraint solving
    ///
    /// When `parallel` feature is enabled, processes independent constraint
    /// batches in parallel using Rayon. Includes the same integrated pipeline
    /// as `step()`: force fields, collision detection, joints, events, sleeping.
    ///
    /// # Determinism contract
    ///
    /// `step_parallel` is deterministic — the same world stepped twice, on any
    /// number of threads and on every platform, produces the same bits (graph
    /// colouring is deterministic and constraints inside a batch touch
    /// disjoint bodies). With [`crate::solver::SolverBackend::Xpbd`] it is also bit-identical
    /// to [`Self::step`]: the colouring keeps every body's constraints in the
    /// serial order (`rebuild_batches`) and constraints on disjoint bodies
    /// commute, so the batches make the serial Gauss–Seidel's writes
    /// (`fuzz/fuzz_targets/fuzz_step_parity.rs` checks both properties).
    ///
    /// # Solver backend
    ///
    /// `config.solver_backend` is not consulted: this path always runs the
    /// XPBD substep loop, so with [`crate::solver::SolverBackend::Tgs`] it gives the same
    /// bits as with [`crate::solver::SolverBackend::Xpbd`]. A batched TGS path does not exist
    /// yet; use [`Self::step`] for TGS.
    ///
    /// # Checks
    ///
    /// [`Self::step`] on the batched (parallel) path. Participants are called
    /// one after the other, as in [`Self::step`]. This path runs the XPBD substep loop whatever
    /// [`super::SolverBackend`] is configured (with [`super::SolverBackend::Tgs`]
    /// it gives the same bits as with `Xpbd`; a batched TGS path does not exist
    /// yet), so the participants are handed
    /// `h = dt / substeps` and step rules are checked against that width, also
    /// under [`super::SolverBackend::Tgs`].
    ///
    /// # Errors
    ///
    /// As [`Self::step`].
    #[cfg(feature = "parallel")]
    pub fn step_parallel(&mut self, dt: Fix128) -> Result<(), StepError> {
        let h = Self::divided_substep_width(dt, self.config.substeps);
        if !self.check_step(dt, h, h)? {
            return Ok(());
        }
        self.recording_panics(|w| w.run_step_parallel(dt));
        self.fault
            .map_or(Ok(()), |f| Err(StepError::FaultRaised(f)))
    }

    /// The checks at the start of a step: `Ok(true)` to run, `Ok(false)` for
    /// a non-positive `dt` (nothing to do), `Err` to refuse. Changes nothing.
    /// `h` is the substep width the calling path hands its participants
    /// ([`Self::participant_substep_width`] on [`Self::step`],
    /// [`Self::divided_substep_width`] on the paths that always run the XPBD
    /// substep loop); the step rules are checked against it. `contact_h` is
    /// the width the path's contact detection reads the SDF colliders with
    /// ([`Self::contact_width`] on [`Self::step`], `h` on the substep loop),
    /// for the bound of the speculative margin the walled check reads with.
    pub(super) fn check_step(
        &self,
        dt: Fix128,
        h: Fix128,
        contact_h: Fix128,
    ) -> Result<bool, StepError> {
        if let Some(f) = self.fault() {
            return Err(StepError::Faulted(f));
        }
        if dt <= Fix128::ZERO {
            return Ok(false);
        }
        #[cfg(feature = "std")]
        if let Some(e) = self.walled_shape_refusal(dt, contact_h) {
            return Err(e);
        }
        // the participants' step rules and the walled check, the only readers
        // of `h` and `contact_h`, need `std`
        #[cfg(not(feature = "std"))]
        let _ = (h, contact_h);
        #[cfg(feature = "std")]
        {
            let list = self.lock_participants();
            if !list.is_empty() {
                for (index, p) in list.iter().enumerate() {
                    let rule = p.participant().step_rule();
                    rule.steps_per_substep(h)
                        .map_err(|error| StepError::Rule { index, error })?;
                    if let StepRule::PerFrame(steps) = rule {
                        if steps as usize > self.config.substeps {
                            return Err(StepError::Rule {
                                index,
                                error: RegisterError::StepsPerFrameAboveSubsteps {
                                    steps,
                                    substeps: self.config.substeps,
                                },
                            });
                        }
                    }
                }
                for field in self.fields.ids() {
                    if let Some(FieldLayout::PerBody { .. }) = self.fields.layout(field) {
                        let samples = self.fields.value(field).map_or(0, <[Fix128]>::len);
                        if samples != self.bodies.len() {
                            return Err(StepError::BodyCount {
                                field,
                                samples,
                                bodies: self.bodies.len(),
                            });
                        }
                    }
                }
            }
        }
        Ok(true)
    }

    /// The substep width `h` [`Self::step`] hands its participants for a
    /// step of `dt`: `dt / substeps` (a [`Fix128`] division) with XPBD, and
    /// under [`super::SolverBackend::Tgs`] the width the TGS solve itself
    /// uses, `dt · from_f32(1 / substeps)`, which can differ from
    /// `dt / substeps` in the last bits when `substeps` is not a power of
    /// two. Only [`Self::step`] dispatches on the backend; the parallel
    /// path and the bridge use [`Self::divided_substep_width`]. Zero substeps
    /// give `dt / 0`, which every step rule refuses.
    pub(super) fn participant_substep_width(&self, dt: Fix128) -> Fix128 {
        let substeps = self.config.substeps;
        #[cfg(feature = "std")]
        if substeps > 0 && matches!(self.config.solver_backend, super::SolverBackend::Tgs) {
            return dt * Fix128::from_f32(1.0 / substeps as f32);
        }
        Self::divided_substep_width(dt, substeps)
    }

    /// The width [`Self::step`]'s contact detection reads the SDF colliders
    /// with: `dt` under [`super::SolverBackend::Tgs`] (the tick detects once,
    /// over the whole step), else the substep width `dt / substeps` of the
    /// substep loop.
    pub(super) fn contact_width(&self, dt: Fix128) -> Fix128 {
        #[cfg(feature = "std")]
        if matches!(self.config.solver_backend, super::SolverBackend::Tgs) {
            return dt;
        }
        dt / Fix128::from_int(self.config.substeps as i64)
    }

    /// `dt / substeps` (a [`Fix128`] division): the width the XPBD substep
    /// loop hands its participants, on [`Self::step`] with XPBD and on
    /// the parallel path and the bridge whatever the backend.
    pub(super) fn divided_substep_width(dt: Fix128, substeps: usize) -> Fix128 {
        dt / Fix128::from_int(substeps as i64)
    }

    /// One `false` per registered participant: the participants that failed
    /// during the step being run (they are not called again in it). Empty
    /// without participants, which turns the substep hooks off.
    pub(super) fn participant_flags(&mut self) -> Vec<bool> {
        #[cfg(feature = "std")]
        {
            alloc_flags(list_mut(&mut self.participants).len())
        }
        #[cfg(not(feature = "std"))]
        {
            Vec::new()
        }
    }

    /// Steps 1 and 2 of a substep (module documentation): run the
    /// participants and apply their forces. Returns the overflow flag as it
    /// was at the start of the substep. Does nothing without participants.
    pub(super) fn participants_begin_substep(
        &mut self,
        index: usize,
        count: usize,
        h: Fix128,
        frame: Fix128,
        frozen: &mut [bool],
    ) -> bool {
        #[cfg(not(feature = "std"))]
        let _ = (frame, index, count, h);
        let at_start = self.overflow_detected;
        if frozen.is_empty() {
            return at_start;
        }
        #[cfg(feature = "std")]
        {
            if self.participant_plan.is_none() {
                return at_start;
            }
            // bodies pushed onto `bodies` directly get their ids before a participant reads them
            self.sync_body_stable_ids();
            let Some(plan) = self.participant_plan.as_ref() else {
                return at_start;
            };
            let mut forces = ForceAccumulator::new(self.bodies.len());
            let mut running = None;
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_substep_tracked(
                    list_mut(&mut self.participants),
                    plan,
                    frozen,
                    &self.bodies,
                    &mut self.fields,
                    &mut forces,
                    SubstepTime { index, count, h },
                    Some(frame),
                    &self.sdf_contact_log,
                    Some(WorldReads {
                        radii: &self.body_collision_radii,
                        default: self.sdf_collision_radius,
                        gravity: self.config.gravity,
                        stable_ids: &self.body_stable_ids,
                    }),
                    &mut running,
                )
            }));
            let faults = match caught {
                Ok(faults) => faults,
                Err(payload) => {
                    // the participant may have changed its own state before
                    // the panic: record it as panicked, and let the panic go on
                    if let Some(i) = running {
                        let kind = list_mut(&mut self.participants)[i].participant().kind();
                        frozen[i] = true;
                        self.record_fault(WorldFault::Participant {
                            index: i,
                            kind,
                            fault: ParticipantFault::Panicked,
                        });
                    } else {
                        self.record_panic();
                    }
                    std::panic::resume_unwind(payload)
                }
            };
            match faults {
                Ok(faults) => {
                    for f in faults {
                        self.record_fault(f);
                    }
                }
                // Every input is built by the world for this substep and the
                // per-body fields were checked against the body count before
                // the step began (`check_step`), so the inputs always fit.
                Err(e) => unreachable!("participant inputs checked before the step: {e:?}"),
            }
            self.apply_participant_forces(&forces, h);
        }
        #[cfg(not(feature = "std"))]
        let _ = (index, count, h);
        at_start
    }

    /// Step 4 of a substep: record [`WorldFault::RigidOverflow`] when the
    /// overflow flag went up during the substep. Does nothing without
    /// participants.
    pub(super) fn participants_end_substep(&mut self, overflow_at_start: bool, frozen: &[bool]) {
        if frozen.is_empty() {
            return;
        }
        if !overflow_at_start && self.overflow_detected {
            self.record_fault(WorldFault::RigidOverflow);
        }
    }

    /// `v += F·inv_mass·h`, `ω += I⁻¹·τ·h` on every dynamic body. Every
    /// operation is checked, the intermediate `F·inv_mass` and `I⁻¹·τ`
    /// included (the products of [`Fix128`] wrap, so checking only the last
    /// `·h` would let an out-of-range intermediate through): a result out of
    /// range leaves the body as it was and records
    /// [`WorldFault::ForceOutOfRange`].
    #[cfg(feature = "std")]
    fn apply_participant_forces(&mut self, forces: &ForceAccumulator, h: Fix128) {
        for i in 0..self.bodies.len() {
            let (Some(force), Some(torque)) = (forces.force(i), forces.torque(i)) else {
                continue;
            };
            let body = &self.bodies[i];
            // Static bodies ignore forces; a kinematic body follows its
            // target, not forces.
            if !body.is_dynamic() {
                continue;
            }
            let parked = self.park.is_parked(i);
            if parked || self.islands.is_sleeping(i) {
                if !wakes_parked_body(body, force, torque, h, &self.islands.config) {
                    continue;
                }
                if parked {
                    self.islands.wake_body(i);
                    self.park.unpark(i, &mut self.stage_work);
                } else {
                    self.islands.wake_island(i);
                }
            }
            let body = &self.bodies[i];
            let v = force
                .checked_scale(body.inv_mass)
                .and_then(|a| a.checked_scale(h))
                .and_then(|dv| checked_add_vec(body.velocity, dv));
            let w = body
                .checked_world_inv_inertia_apply(torque)
                .and_then(|a| a.checked_scale(h))
                .and_then(|dw| checked_add_vec(body.angular_velocity, dw));
            match (v, w) {
                (Some(v), Some(w)) => {
                    let body = &mut self.bodies[i];
                    body.velocity = v;
                    body.angular_velocity = w;
                }
                _ => self.record_fault(WorldFault::ForceOutOfRange { body: i }),
            }
        }
    }
}

#[cfg(feature = "std")]
fn alloc_flags(n: usize) -> Vec<bool> {
    vec![false; n]
}
