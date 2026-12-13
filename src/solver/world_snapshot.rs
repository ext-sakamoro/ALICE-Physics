//! Whole-world snapshot: every piece of [`PhysicsWorld`] state that
//! [`PhysicsWorld::step`] reads, in one versioned blob with one checksum.
//!
// LIMITATION(COV-ENGINE-011): keeps only the per-body motion and sleep state and expects the caller to rebuild joints, colliders, force fields, materials and so on by replay.
//! [`PhysicsWorld::serialize_state`] (rollback netcode) keeps only the
//! per-body motion and sleep state and expects the caller to rebuild
//! joints, colliders, force fields, materials and so on by replay. This
//! module is the other end: [`PhysicsWorld::snapshot_world`] writes the whole
//! world, and [`PhysicsWorld::from_world_snapshot`] /
//! [`PhysicsWorld::restore_world`] bring it back so that every later `step`
//! is bit-identical to the original's (branching search, rollback without a
//! replay log, persistence).
//!
//! Since version 4 the header also carries two content hashes: the
//! stepping-semantics identifier of the binary that wrote the blob
//! ([`crate::PHYSICS_SEMANTICS_ID`]) and the world's rule identifier
//! ([`PhysicsWorld::law_id`] of that semantics). A reader refuses a version 4
//! blob written under other stepping semantics
//! ([`WorldSnapshotError::SemanticsMismatch`]), except one written under an
//! earlier identifier listed in [`crate::PREVIOUS_PHYSICS_SEMANTICS_IDS`]
//! (same stepping bits), and
//! [`PhysicsWorld::restore_world_checked`] also compares the rule identifier
//! with one the caller expects and reports what it could verify
//! ([`LawCheck`]). Version 1 to 3 blobs carry neither hash; they are still
//! read, and reported as [`LawCheck::Unpinned`].
//!
//! The field-by-field coverage, the format and the errors are documented on
//! [`PhysicsWorld::snapshot_world`] and [`WorldSnapshotError`].

use super::{fnv1a_fold, ConstraintBatch, ContactConstraint, DistanceConstraint, PhysicsWorld};
use super::{BodyType, Broadphase, RigidBody, SolverBackend, SolverConfig};
use crate::body_collider::BodyCollider;
use crate::collider::{Capsule, Contact, ConvexHull, Sphere, AABB};
use crate::compound::{CompoundChild, CompoundShape, ShapeRef};
use crate::contact_cache::{BodyPairKey, CachedContactPoint, ContactCache, ContactManifold};
use crate::event::{ContactEvent, ContactEventType, EventCollector, TriggerEvent};
use crate::filter::CollisionFilter;
use crate::force::{ForceField, ForceFieldInstance};
use crate::joint::{
    BallJoint, ConeTwistJoint, D6Joint, D6Motion, FixedJoint, HingeJoint, Joint, SliderJoint,
    SpringJoint,
};
use crate::material::{
    CombineRule, MaterialTable, PairOverride, PhysicsMaterial, MATERIAL_ID_CAPACITY,
};
use crate::math::{Fix128, QuatFix, Vec3Fix};
use crate::semantics::{PHYSICS_SEMANTICS_ID, PREVIOUS_PHYSICS_SEMANTICS_IDS};
use crate::shape::Shape;
use crate::sleeping::{
    IslandManager, IslandOrbit, SleepConfig, SleepData, SleepState, ORBIT_WINDOW,
};
use crate::static_collider::StaticCollider;
use crate::world_participant::WorldFault;

#[cfg(not(feature = "std"))]
use alloc::collections::{BTreeMap, BTreeSet};
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;
#[cfg(feature = "std")]
use std::collections::{BTreeMap, BTreeSet};

/// Why [`PhysicsWorld::restore_world`] / [`PhysicsWorld::from_world_snapshot`]
/// rejected a blob. The target world is unchanged in every case.
///
/// # Which input gives which error
///
/// | input | error |
/// |---|---|
/// | fewer than 24 bytes, a version 4 blob of fewer than 88 bytes, or shorter than the declared payload | [`Self::Truncated`] |
/// | wrong magic | [`Self::BadMagic`] |
/// | version 0 or above [`PhysicsWorld::WORLD_SNAPSHOT_VERSION`] | [`Self::UnsupportedVersion`] |
/// | reserved bytes not 0 | [`Self::ReservedNotZero`] |
/// | longer than the declared payload | [`Self::TrailingBytes`] |
/// | checksum differs | [`Self::ChecksumMismatch`] |
/// | version 4 header `semantics_id` differs from this binary's [`crate::PHYSICS_SEMANTICS_ID`] | [`Self::SemanticsMismatch`] |
/// | version 4 header `law_id` differs from the one passed to [`PhysicsWorld::restore_world_checked`] | [`Self::LawIdMismatch`] |
/// | unknown enum tag / non-boolean byte / unrepresentable value inside the payload | [`Self::InvalidValue`] |
/// | material table with 0 or more than 65,536 materials, or a material whose id is not its index | [`Self::InvalidValue`] (`section: "material_table"`) |
/// | a joint / constraint / contact / SDF collider / batch / proxy index past its target | [`Self::DanglingIndex`] |
/// | target world holds a different number of SDF fields | [`Self::SdfFieldCountMismatch`] |
/// | target world holds a different number of hooks / modifiers / bridges | [`Self::CallbackCountMismatch`] |
/// | target world holds other participants (count, kinds, order) | [`Self::ParticipantMismatch`] |
/// | a participant of the target world refuses its payload | [`Self::ParticipantState`] |
/// | the target world declares other shared fields | [`Self::FieldState`] |
/// | unknown fault code / participant fault tag, field mode or layout tag | [`Self::InvalidValue`] |
///
/// On every error the target world is left untouched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WorldSnapshotError {
    /// The blob ends before the header or the declared payload does.
    Truncated,
    /// A version 1 to 3 blob (it carries no identifiers) read under
    /// [`LegacyPolicy::RequirePinned`], which [`PhysicsWorld::restore_world`]
    /// always uses: read it with [`PhysicsWorld::restore_world_checked`] and
    /// [`LegacyPolicy::AcceptUnpinned`] to accept it as [`LawCheck::Unpinned`]
    /// (ALICE-Law G8).
    Unpinned,
    /// The first 4 bytes are not [`PhysicsWorld::WORLD_SNAPSHOT_MAGIC`].
    BadMagic,
    /// The version is not one this build reads (1 to
    /// [`PhysicsWorld::WORLD_SNAPSHOT_VERSION`]).
    UnsupportedVersion {
        /// Version stored in the blob.
        found: u16,
        /// Version this build reads.
        supported: u16,
    },
    /// The reserved header bytes are not 0.
    ReservedNotZero,
    /// Bytes remain after the checksum, or after the last payload section.
    TrailingBytes {
        /// Number of unread bytes.
        extra: usize,
    },
    /// The stored checksum differs from the one computed over the blob.
    ChecksumMismatch {
        /// Checksum stored in the blob.
        stored: u64,
        /// Checksum of the bytes as received.
        computed: u64,
    },
    /// A value inside the payload is not valid for its field (unknown enum
    /// tag, a boolean byte other than 0 / 1, a count that does not fit
    /// `usize`, invalid metric weights, a material table holding 0 or more
    /// than 65,536 materials or a material whose id is not its index).
    InvalidValue {
        /// Section the value was read in.
        section: &'static str,
    },
    /// An index refers past the end of what it indexes (for example a joint
    /// naming a body the snapshot does not hold).
    DanglingIndex {
        /// Section holding the index.
        section: &'static str,
        /// The index.
        index: usize,
        /// Length of what it indexes.
        len: usize,
    },
    /// The snapshot holds a different number of SDF colliders than the target
    /// world holds SDF fields (fields are code and are not in the blob).
    SdfFieldCountMismatch {
        /// SDF colliders in the snapshot.
        snapshot: usize,
        /// SDF colliders in the target world.
        world: usize,
    },
    /// The snapshot was taken with a different number of pre-solve hooks,
    /// contact modifiers or installed GPU bridges than the target world has.
    CallbackCountMismatch {
        /// `"pre_solve_hooks"`, `"contact_modifiers"` or `"gpu_solver_bridge"`.
        section: &'static str,
        /// Count in the snapshot.
        snapshot: usize,
        /// Count in the target world.
        world: usize,
    },
    /// The target world's participants differ from the snapshot's in number,
    /// kinds or order (participants are code and are not in the blob; the
    /// target world must already hold the same ones).
    ParticipantMismatch(crate::world_participant::ParticipantMismatch),
    /// Participant `index` of the target world refused its payload
    /// ([`crate::world_participant::Participant::check_state`]). Every
    /// payload is checked before any is read.
    ParticipantState {
        /// Registration index of the participant.
        index: usize,
        /// Why it refused.
        error: crate::world_participant::StateError,
    },
    /// The snapshot's shared fields do not match the target world's
    /// declared fields (ids, modes, layouts;
    /// [`crate::world_participant::FieldBoard::check_values`]).
    FieldState(crate::world_participant::StateError),
    /// A version 4 blob was written under other stepping semantics: its
    /// header `semantics_id` is neither this binary's
    /// [`crate::PHYSICS_SEMANTICS_ID`] nor one of
    /// [`crate::PREVIOUS_PHYSICS_SEMANTICS_IDS`], so a restored world would
    /// not step the way the writer's did. Checked after the checksum.
    SemanticsMismatch {
        /// `semantics_id` stored in the blob's header.
        stored: [u8; 32],
        /// [`crate::PHYSICS_SEMANTICS_ID`] of this binary.
        expected: [u8; 32],
    },
    /// The version 4 blob's header `law_id` differs from the identifier
    /// passed to [`PhysicsWorld::restore_world_checked`].
    LawIdMismatch {
        /// `law_id` stored in the blob's header.
        stored: [u8; 32],
        /// The identifier the caller expected.
        expected: [u8; 32],
    },
    /// A version 1 to 5 blob holds damping as a velocity retention per step
    /// other than 1 (no damping). Version 6 holds a rate per second, and a
    /// retention becomes a rate only with the step it was applied per
    /// (`c = −ln(retention) / step`), which the blob does not record: read it
    /// with [`PhysicsWorld::restore_world_legacy_damping`] and that step.
    LegacyDampingNeedsStep {
        /// The retention per step stored in the blob (the first one found).
        retention: Fix128,
    },
    /// A version 1 to 7 blob holds the sleep rule and each body's idle count
    /// as **steps** (`frames_to_sleep`, `idle_frames`). Version 8 holds them
    /// as time, and a count becomes a time only with the step it was counted
    /// per, which the blob does not record: read it with
    /// [`PhysicsWorld::restore_world_legacy_damping`] and that step (the
    /// count times the step), or it is refused.
    LegacySleepFramesNeedsStep {
        /// The step count before sleep stored in the blob.
        frames_to_sleep: u32,
    },
}

/// Whether [`PhysicsWorld::restore_world_checked`] reads a version 1 to 3
/// blob, which carries no identifiers (ALICE-Law G8: data without an
/// identifier is readable only with a status the caller sees, and a policy
/// refuses it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LegacyPolicy {
    /// Read it and report [`LawCheck::Unpinned`].
    AcceptUnpinned,
    /// Refuse it with [`WorldSnapshotError::Unpinned`].
    RequirePinned,
}

/// What [`PhysicsWorld::restore_world_checked`] could verify about the rule
/// identifiers of a blob it accepted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LawCheck {
    /// Version 4: the header `semantics_id` equals this binary's
    /// [`crate::PHYSICS_SEMANTICS_ID`], and the header `law_id` equals the
    /// identifier the caller passed.
    Verified,
    /// Version 4: the header `semantics_id` equals this binary's
    /// [`crate::PHYSICS_SEMANTICS_ID`]; the caller passed no identifier, so
    /// the header `law_id` was not compared with anything.
    SemanticsVerified,
    /// Version 1 to 3: the blob carries no identifiers, so neither could be
    /// verified. Reported only under [`LegacyPolicy::AcceptUnpinned`];
    /// [`LegacyPolicy::RequirePinned`] refuses the blob.
    Unpinned,
    /// Version 4 written under an earlier identifier listed in
    /// [`crate::PREVIOUS_PHYSICS_SEMANTICS_IDS`] (the stepping bits are the
    /// same): the identifier the caller passed is this target's own
    /// [`PhysicsWorld::law_id`] under [`crate::PHYSICS_SEMANTICS_ID`], and
    /// the header `law_id` equals the target's `law_id` under the earlier
    /// identifier. [`PhysicsWorld::world_snapshot_ids`] gives that
    /// identifier.
    VerifiedUnderPrevious,
    /// Version 4 written under an earlier identifier listed in
    /// [`crate::PREVIOUS_PHYSICS_SEMANTICS_IDS`]; the caller passed no
    /// identifier, so the header `law_id` was not compared with anything.
    /// [`PhysicsWorld::world_snapshot_ids`] gives the identifier.
    SemanticsPrevious,
}

/// The `(semantics_id, law_id)` in the header of a version 4 world snapshot
/// ([`PhysicsWorld::world_snapshot_ids`]).
pub type SnapshotIds = ([u8; 32], [u8; 32]);

/// Lower-case hex of a 32-byte identifier, for error messages.
struct Hex<'a>(&'a [u8; 32]);

impl core::fmt::Display for Hex<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        for b in self.0 {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

impl WorldSnapshotError {
    /// The variant's name, stable across releases: the bindings report a refused
    /// restore by it (the JavaScript error's `name`, the Python exception's first word).
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Truncated => "Truncated",
            Self::Unpinned => "Unpinned",
            Self::BadMagic => "BadMagic",
            Self::UnsupportedVersion { .. } => "UnsupportedVersion",
            Self::ReservedNotZero => "ReservedNotZero",
            Self::TrailingBytes { .. } => "TrailingBytes",
            Self::ChecksumMismatch { .. } => "ChecksumMismatch",
            Self::InvalidValue { .. } => "InvalidValue",
            Self::DanglingIndex { .. } => "DanglingIndex",
            Self::SdfFieldCountMismatch { .. } => "SdfFieldCountMismatch",
            Self::CallbackCountMismatch { .. } => "CallbackCountMismatch",
            Self::ParticipantMismatch(_) => "ParticipantMismatch",
            Self::ParticipantState { .. } => "ParticipantState",
            Self::FieldState(_) => "FieldState",
            Self::SemanticsMismatch { .. } => "SemanticsMismatch",
            Self::LawIdMismatch { .. } => "LawIdMismatch",
            Self::LegacyDampingNeedsStep { .. } => "LegacyDampingNeedsStep",
            Self::LegacySleepFramesNeedsStep { .. } => "LegacySleepFramesNeedsStep",
        }
    }

    /// The variant as a number for the C ABI, in declaration order from 1 (0 is
    /// success there); a number is never reused for another variant.
    #[must_use]
    pub fn code(&self) -> u32 {
        match self {
            Self::Truncated => 1,
            Self::Unpinned => 2,
            Self::BadMagic => 3,
            Self::UnsupportedVersion { .. } => 4,
            Self::ReservedNotZero => 5,
            Self::TrailingBytes { .. } => 6,
            Self::ChecksumMismatch { .. } => 7,
            Self::InvalidValue { .. } => 8,
            Self::DanglingIndex { .. } => 9,
            Self::SdfFieldCountMismatch { .. } => 10,
            Self::CallbackCountMismatch { .. } => 11,
            Self::ParticipantMismatch(_) => 12,
            Self::ParticipantState { .. } => 13,
            Self::FieldState(_) => 14,
            Self::SemanticsMismatch { .. } => 15,
            Self::LawIdMismatch { .. } => 16,
            Self::LegacyDampingNeedsStep { .. } => 17,
            Self::LegacySleepFramesNeedsStep { .. } => 18,
        }
    }
}

impl core::fmt::Display for WorldSnapshotError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Truncated => write!(f, "world snapshot is truncated"),
            Self::LegacyDampingNeedsStep { retention } => write!(
                f,
                "world snapshot of version 1 to 5 holds a damping retention per step of {}: read it with restore_world_legacy_damping and the step it was applied per",
                retention.to_f64()
            ),
            Self::LegacySleepFramesNeedsStep { frames_to_sleep } => write!(
                f,
                "world snapshot of version 1 to 7 holds the sleep rule as a step count ({frames_to_sleep} idle steps): read it with restore_world_legacy_damping and the step it was counted per"
            ),
            Self::Unpinned => write!(
                f,
                "world snapshot of version 1 to 3 carries no identifiers: read it with restore_world_checked and LegacyPolicy::AcceptUnpinned"
            ),
            Self::BadMagic => write!(f, "not a world snapshot (bad magic)"),
            Self::UnsupportedVersion { found, supported } => write!(
                f,
                "world snapshot version {found} is not supported (expected {supported})"
            ),
            Self::ReservedNotZero => write!(f, "world snapshot reserved header bytes are not 0"),
            Self::TrailingBytes { extra } => {
                write!(f, "world snapshot has {extra} trailing bytes")
            }
            Self::ChecksumMismatch { stored, computed } => write!(
                f,
                "world snapshot checksum mismatch (stored {stored:#018x}, computed {computed:#018x})"
            ),
            Self::InvalidValue { section } => {
                write!(f, "world snapshot has an invalid value in {section}")
            }
            Self::DanglingIndex { section, index, len } => write!(
                f,
                "world snapshot {section} refers to index {index} of {len}"
            ),
            Self::SdfFieldCountMismatch { snapshot, world } => write!(
                f,
                "world snapshot has {snapshot} SDF colliders, target world holds {world} SDF fields"
            ),
            Self::CallbackCountMismatch {
                section,
                snapshot,
                world,
            } => write!(
                f,
                "world snapshot was taken with {snapshot} {section}, target world has {world}"
            ),
            Self::ParticipantMismatch(m) => write!(
                f,
                "world snapshot participants differ from the target world's: {m:?}"
            ),
            Self::ParticipantState {
                index,
                error: crate::world_participant::StateError::SemanticsMismatch { stored, expected },
            } => write!(
                f,
                "participant {index} of the target world refused its snapshot payload: it was written under semantics {} and the participant runs under {}",
                Hex(stored),
                Hex(expected)
            ),
            Self::ParticipantState { index, error } => write!(
                f,
                "participant {index} of the target world refused its snapshot payload: {error:?}"
            ),
            Self::FieldState(error) => write!(
                f,
                "world snapshot fields differ from the target world's: {error:?}"
            ),
            Self::SemanticsMismatch { stored, expected } => write!(
                f,
                "world snapshot was written under semantics {}, this binary steps under {}",
                Hex(stored),
                Hex(expected)
            ),
            Self::LawIdMismatch { stored, expected } => write!(
                f,
                "world snapshot law id {} differs from the expected {}",
                Hex(stored),
                Hex(expected)
            ),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for WorldSnapshotError {}

type Res<T> = Result<T, WorldSnapshotError>;

/// Header length of version 1 to 3 blobs, and the part every version shares.
const HEADER_LEN: usize = 16;
/// Header length of version 4 blobs: the shared 16 bytes, then
/// `semantics_id` and `law_id` (32 bytes each).
const HEADER_LEN_V4: usize = HEADER_LEN + 64;
/// Offset of `semantics_id` in a version 4 header.
const SEMANTICS_ID_AT: usize = HEADER_LEN;
/// Offset of `law_id` in a version 4 header.
const LAW_ID_AT: usize = HEADER_LEN + 32;

/// Header length of a blob of `version` (already checked to be supported).
fn header_len(version: u16) -> usize {
    if version >= 4 {
        HEADER_LEN_V4
    } else {
        HEADER_LEN
    }
}
const CHECKSUM_LEN: usize = 8;

// ── Writer ────────────────────────────────────────────────────────────────

struct W(Vec<u8>);

impl W {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn bool(&mut self, v: bool) {
        self.0.push(u8::from(v));
    }
    fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn usize(&mut self, v: usize) {
        self.u64(v as u64);
    }
    /// A contact constraint's body: its index, or the tag `u64::MAX` for
    /// [`crate::solver::STATIC_BODY`] (the same on 32- and 64-bit targets).
    fn contact_body(&mut self, v: usize) {
        if v == crate::solver::STATIC_BODY {
            self.u64(u64::MAX);
        } else {
            self.u64(v as u64);
        }
    }
    fn f32(&mut self, v: f32) {
        self.u32(v.to_bits());
    }
    fn fix(&mut self, v: Fix128) {
        self.0.extend_from_slice(&v.hi.to_le_bytes());
        self.0.extend_from_slice(&v.lo.to_le_bytes());
    }
    fn vec3(&mut self, v: Vec3Fix) {
        self.fix(v.x);
        self.fix(v.y);
        self.fix(v.z);
    }
    fn quat(&mut self, q: QuatFix) {
        self.fix(q.x);
        self.fix(q.y);
        self.fix(q.z);
        self.fix(q.w);
    }
    fn opt_fix(&mut self, v: Option<Fix128>) {
        match v {
            Some(x) => {
                self.u8(1);
                self.fix(x);
            }
            None => self.u8(0),
        }
    }
    fn aabb(&mut self, b: AABB) {
        self.vec3(b.min);
        self.vec3(b.max);
    }
}

// ── Reader ────────────────────────────────────────────────────────────────

struct R<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> R<'a> {
    fn take(&mut self, n: usize) -> Res<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(WorldSnapshotError::Truncated)?;
        if end > self.data.len() {
            return Err(WorldSnapshotError::Truncated);
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn arr<const N: usize>(&mut self) -> Res<[u8; N]> {
        let mut a = [0u8; N];
        a.copy_from_slice(self.take(N)?);
        Ok(a)
    }
    fn u8(&mut self) -> Res<u8> {
        Ok(self.take(1)?[0])
    }
    fn bool(&mut self, section: &'static str) -> Res<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(WorldSnapshotError::InvalidValue { section }),
        }
    }
    fn u16(&mut self) -> Res<u16> {
        Ok(u16::from_le_bytes(self.arr()?))
    }
    fn u32(&mut self) -> Res<u32> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    fn i32(&mut self) -> Res<i32> {
        Ok(i32::from_le_bytes(self.arr()?))
    }
    fn u64(&mut self) -> Res<u64> {
        Ok(u64::from_le_bytes(self.arr()?))
    }
    fn usize(&mut self, section: &'static str) -> Res<usize> {
        usize::try_from(self.u64()?).map_err(|_| WorldSnapshotError::InvalidValue { section })
    }
    /// See `W::contact_body`: the tag is read only from a blob of version 8 on.
    fn contact_body(&mut self, section: &'static str, version: u16) -> Res<usize> {
        let v = self.u64()?;
        if v == u64::MAX && version >= 8 {
            return Ok(crate::solver::STATIC_BODY);
        }
        usize::try_from(v).map_err(|_| WorldSnapshotError::InvalidValue { section })
    }
    /// A element count: each element takes at least `min_size` bytes, so a
    /// count larger than the rest of the blob allows is truncation (and is
    /// rejected before anything is allocated for it).
    fn len(&mut self, section: &'static str, min_size: usize) -> Res<usize> {
        let n = self.usize(section)?;
        let remaining = self.data.len() - self.pos;
        if n.checked_mul(min_size.max(1))
            .is_none_or(|need| need > remaining)
        {
            return Err(WorldSnapshotError::Truncated);
        }
        Ok(n)
    }
    fn f32(&mut self) -> Res<f32> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn fix(&mut self) -> Res<Fix128> {
        let hi = i64::from_le_bytes(self.arr()?);
        let lo = u64::from_le_bytes(self.arr()?);
        Ok(Fix128 { hi, lo })
    }
    fn vec3(&mut self) -> Res<Vec3Fix> {
        Ok(Vec3Fix::new(self.fix()?, self.fix()?, self.fix()?))
    }
    fn quat(&mut self) -> Res<QuatFix> {
        Ok(QuatFix {
            x: self.fix()?,
            y: self.fix()?,
            z: self.fix()?,
            w: self.fix()?,
        })
    }
    fn opt_fix(&mut self, section: &'static str) -> Res<Option<Fix128>> {
        Ok(if self.bool(section)? {
            Some(self.fix()?)
        } else {
            None
        })
    }
    fn aabb(&mut self) -> Res<AABB> {
        Ok(AABB {
            min: self.vec3()?,
            max: self.vec3()?,
        })
    }
}

const fn invalid(section: &'static str) -> WorldSnapshotError {
    WorldSnapshotError::InvalidValue { section }
}

// ── Leaf types ────────────────────────────────────────────────────────────

fn w_config(w: &mut W, c: &SolverConfig) {
    w.usize(c.substeps);
    w.usize(c.iterations);
    w.vec3(c.gravity);
    w.fix(c.damping_rate);
    w.fix(c.warm_start_factor);
    w.u8(match c.solver_backend {
        SolverBackend::Xpbd => 0,
        SolverBackend::Tgs => 1,
    });
}

/// A damping value as stored: a rate per second from version 6, a retention
/// per step before. A retention of exactly 1 (no damping) is rate 0; any other
/// becomes `−ln(retention) / step` with the caller's `legacy_step`, and without
/// one the blob is refused ([`WorldSnapshotError::LegacyDampingNeedsStep`]).
fn r_damping(r: &mut R<'_>, version: u16, legacy_step: Option<Fix128>) -> Res<Fix128> {
    let stored = r.fix()?;
    if version >= 6 {
        return Ok(stored);
    }
    if stored == Fix128::ONE {
        return Ok(Fix128::ZERO);
    }
    match legacy_step {
        Some(step) if step > Fix128::ZERO && stored > Fix128::ZERO && stored < Fix128::ONE => {
            Ok(-stored.ln() / step)
        }
        Some(_) => Err(WorldSnapshotError::InvalidValue { section: "damping" }),
        None => Err(WorldSnapshotError::LegacyDampingNeedsStep { retention: stored }),
    }
}

fn r_config(r: &mut R<'_>, version: u16, legacy_step: Option<Fix128>) -> Res<SolverConfig> {
    const S: &str = "config";
    Ok(SolverConfig {
        substeps: r.usize(S)?,
        iterations: r.usize(S)?,
        gravity: r.vec3()?,
        damping_rate: r_damping(r, version, legacy_step)?,
        warm_start_factor: r.fix()?,
        solver_backend: match r.u8()? {
            0 => SolverBackend::Xpbd,
            1 => SolverBackend::Tgs,
            _ => return Err(invalid(S)),
        },
        // Version 9 writes the setting in its tail when it is off; every
        // older blob had speculative contacts' absence written as nothing
        // and reads them as on (the default).
        speculative_contacts: true,
    })
}

fn w_body(w: &mut W, b: &RigidBody) {
    w.vec3(b.position);
    w.vec3(b.velocity);
    w.fix(b.inv_mass);
    w.vec3(b.inv_inertia);
    w.vec3(b.prev_position);
    w.quat(b.rotation);
    w.vec3(b.angular_velocity);
    w.quat(b.prev_rotation);
    w.fix(b.restitution);
    w.fix(b.friction);
    w.fix(b.gravity_scale);
    w.fix(b.linear_damping_rate);
    w.fix(b.angular_damping_rate);
    w.bool(b.is_sensor);
    w.u8(b.body_type as u8);
    match b.kinematic_target {
        Some((p, q)) => {
            w.u8(1);
            w.vec3(p);
            w.quat(q);
        }
        None => w.u8(0),
    }
}

fn r_body(r: &mut R<'_>, version: u16, legacy_step: Option<Fix128>) -> Res<RigidBody> {
    const S: &str = "bodies";
    Ok(RigidBody {
        position: r.vec3()?,
        velocity: r.vec3()?,
        inv_mass: r.fix()?,
        inv_inertia: r.vec3()?,
        prev_position: r.vec3()?,
        rotation: r.quat()?,
        angular_velocity: r.vec3()?,
        prev_rotation: r.quat()?,
        restitution: r.fix()?,
        friction: r.fix()?,
        gravity_scale: r.fix()?,
        linear_damping_rate: r_damping(r, version, legacy_step)?,
        angular_damping_rate: r_damping(r, version, legacy_step)?,
        is_sensor: r.bool(S)?,
        body_type: match r.u8()? {
            0 => BodyType::Dynamic,
            1 => BodyType::Static,
            2 => BodyType::Kinematic,
            _ => return Err(invalid(S)),
        },
        kinematic_target: if r.bool(S)? {
            Some((r.vec3()?, r.quat()?))
        } else {
            None
        },
    })
}

fn w_contact(w: &mut W, c: &Contact) {
    w.fix(c.depth);
    w.vec3(c.normal);
    w.vec3(c.point_a);
    w.vec3(c.point_b);
}

fn r_contact(r: &mut R<'_>) -> Res<Contact> {
    Ok(Contact {
        depth: r.fix()?,
        normal: r.vec3()?,
        point_a: r.vec3()?,
        point_b: r.vec3()?,
    })
}

fn w_joint(w: &mut W, j: &Joint) {
    match j {
        Joint::Ball(j) => {
            w.u8(0);
            w.usize(j.body_a);
            w.usize(j.body_b);
            w.vec3(j.local_anchor_a);
            w.vec3(j.local_anchor_b);
            w.fix(j.compliance);
            w.opt_fix(j.break_force);
        }
        Joint::Hinge(j) => {
            w.u8(1);
            w.usize(j.body_a);
            w.usize(j.body_b);
            w.vec3(j.local_anchor_a);
            w.vec3(j.local_anchor_b);
            w.vec3(j.local_axis_a);
            w.vec3(j.local_axis_b);
            w.opt_fix(j.angle_min);
            w.opt_fix(j.angle_max);
            w.fix(j.compliance);
            w.fix(j.angular_compliance);
            w.opt_fix(j.break_force);
        }
        Joint::Fixed(j) => {
            w.u8(2);
            w.usize(j.body_a);
            w.usize(j.body_b);
            w.vec3(j.local_anchor_a);
            w.vec3(j.local_anchor_b);
            w.quat(j.relative_rotation);
            w.fix(j.compliance);
            w.fix(j.angular_compliance);
            w.opt_fix(j.break_force);
        }
        Joint::Slider(j) => {
            w.u8(3);
            w.usize(j.body_a);
            w.usize(j.body_b);
            w.vec3(j.local_axis);
            w.vec3(j.local_anchor_a);
            w.vec3(j.local_anchor_b);
            w.opt_fix(j.limit_min);
            w.opt_fix(j.limit_max);
            w.fix(j.compliance);
            w.opt_fix(j.break_force);
        }
        Joint::Spring(j) => {
            w.u8(4);
            w.usize(j.body_a);
            w.usize(j.body_b);
            w.vec3(j.local_anchor_a);
            w.vec3(j.local_anchor_b);
            w.fix(j.rest_length);
            w.fix(j.stiffness);
            w.fix(j.damping);
            w.opt_fix(j.break_force);
        }
        Joint::D6(j) => {
            w.u8(5);
            w.usize(j.body_a);
            w.usize(j.body_b);
            w.vec3(j.local_anchor_a);
            w.vec3(j.local_anchor_b);
            w.quat(j.local_frame_a);
            w.quat(j.local_frame_b);
            for m in [
                j.linear_x,
                j.linear_y,
                j.linear_z,
                j.angular_x,
                j.angular_y,
                j.angular_z,
            ] {
                w.u8(match m {
                    D6Motion::Locked => 0,
                    D6Motion::Free => 1,
                    D6Motion::Limited => 2,
                });
            }
            w.vec3(j.linear_limit_min);
            w.vec3(j.linear_limit_max);
            w.vec3(j.angular_limit_min);
            w.vec3(j.angular_limit_max);
            w.fix(j.compliance);
            w.fix(j.angular_compliance);
            w.opt_fix(j.break_force);
        }
        Joint::ConeTwist(j) => {
            w.u8(6);
            w.usize(j.body_a);
            w.usize(j.body_b);
            w.vec3(j.local_anchor_a);
            w.vec3(j.local_anchor_b);
            w.vec3(j.twist_axis_a);
            w.vec3(j.twist_axis_b);
            w.fix(j.cone_limit);
            w.fix(j.twist_limit);
            w.fix(j.compliance);
            w.fix(j.angular_compliance);
            w.opt_fix(j.break_force);
        }
    }
}

fn r_d6_motion(r: &mut R<'_>) -> Res<D6Motion> {
    match r.u8()? {
        0 => Ok(D6Motion::Locked),
        1 => Ok(D6Motion::Free),
        2 => Ok(D6Motion::Limited),
        _ => Err(invalid("joints")),
    }
}

fn r_joint(r: &mut R<'_>) -> Res<Joint> {
    const S: &str = "joints";
    Ok(match r.u8()? {
        0 => Joint::Ball(BallJoint {
            body_a: r.usize(S)?,
            body_b: r.usize(S)?,
            local_anchor_a: r.vec3()?,
            local_anchor_b: r.vec3()?,
            compliance: r.fix()?,
            break_force: r.opt_fix(S)?,
        }),
        1 => Joint::Hinge(HingeJoint {
            body_a: r.usize(S)?,
            body_b: r.usize(S)?,
            local_anchor_a: r.vec3()?,
            local_anchor_b: r.vec3()?,
            local_axis_a: r.vec3()?,
            local_axis_b: r.vec3()?,
            angle_min: r.opt_fix(S)?,
            angle_max: r.opt_fix(S)?,
            compliance: r.fix()?,
            angular_compliance: r.fix()?,
            break_force: r.opt_fix(S)?,
        }),
        2 => Joint::Fixed(FixedJoint {
            body_a: r.usize(S)?,
            body_b: r.usize(S)?,
            local_anchor_a: r.vec3()?,
            local_anchor_b: r.vec3()?,
            relative_rotation: r.quat()?,
            compliance: r.fix()?,
            angular_compliance: r.fix()?,
            break_force: r.opt_fix(S)?,
        }),
        3 => Joint::Slider(SliderJoint {
            body_a: r.usize(S)?,
            body_b: r.usize(S)?,
            local_axis: r.vec3()?,
            local_anchor_a: r.vec3()?,
            local_anchor_b: r.vec3()?,
            limit_min: r.opt_fix(S)?,
            limit_max: r.opt_fix(S)?,
            compliance: r.fix()?,
            break_force: r.opt_fix(S)?,
        }),
        4 => Joint::Spring(SpringJoint {
            body_a: r.usize(S)?,
            body_b: r.usize(S)?,
            local_anchor_a: r.vec3()?,
            local_anchor_b: r.vec3()?,
            rest_length: r.fix()?,
            stiffness: r.fix()?,
            damping: r.fix()?,
            break_force: r.opt_fix(S)?,
        }),
        5 => Joint::D6(D6Joint {
            body_a: r.usize(S)?,
            body_b: r.usize(S)?,
            local_anchor_a: r.vec3()?,
            local_anchor_b: r.vec3()?,
            local_frame_a: r.quat()?,
            local_frame_b: r.quat()?,
            linear_x: r_d6_motion(r)?,
            linear_y: r_d6_motion(r)?,
            linear_z: r_d6_motion(r)?,
            angular_x: r_d6_motion(r)?,
            angular_y: r_d6_motion(r)?,
            angular_z: r_d6_motion(r)?,
            linear_limit_min: r.vec3()?,
            linear_limit_max: r.vec3()?,
            angular_limit_min: r.vec3()?,
            angular_limit_max: r.vec3()?,
            compliance: r.fix()?,
            angular_compliance: r.fix()?,
            break_force: r.opt_fix(S)?,
        }),
        6 => Joint::ConeTwist(ConeTwistJoint {
            body_a: r.usize(S)?,
            body_b: r.usize(S)?,
            local_anchor_a: r.vec3()?,
            local_anchor_b: r.vec3()?,
            twist_axis_a: r.vec3()?,
            twist_axis_b: r.vec3()?,
            cone_limit: r.fix()?,
            twist_limit: r.fix()?,
            compliance: r.fix()?,
            angular_compliance: r.fix()?,
            break_force: r.opt_fix(S)?,
        }),
        _ => return Err(invalid(S)),
    })
}

fn w_force_field(w: &mut W, f: &ForceFieldInstance) {
    match f.field {
        ForceField::Directional {
            direction,
            strength,
        } => {
            w.u8(0);
            w.vec3(direction);
            w.fix(strength);
        }
        ForceField::Point {
            center,
            strength,
            repulsive,
            max_force,
        } => {
            w.u8(1);
            w.vec3(center);
            w.fix(strength);
            w.bool(repulsive);
            w.fix(max_force);
        }
        ForceField::Drag { coefficient } => {
            w.u8(2);
            w.fix(coefficient);
        }
        ForceField::Buoyancy {
            surface_y,
            density,
            drag,
        } => {
            w.u8(3);
            w.fix(surface_y);
            w.fix(density);
            w.fix(drag);
        }
        ForceField::Vortex {
            center,
            axis,
            strength,
            falloff_radius,
        } => {
            w.u8(4);
            w.vec3(center);
            w.vec3(axis);
            w.fix(strength);
            w.fix(falloff_radius);
        }
        ForceField::Explosion {
            center,
            strength,
            radius,
            falloff_power,
        } => {
            w.u8(5);
            w.vec3(center);
            w.fix(strength);
            w.fix(radius);
            w.fix(falloff_power);
        }
        ForceField::Magnetic {
            position,
            moment,
            strength,
        } => {
            w.u8(6);
            w.vec3(position);
            w.vec3(moment);
            w.fix(strength);
        }
        ForceField::InducedDipole {
            position,
            moment,
            radius,
            material,
            response,
            density,
        } => {
            w.u8(7);
            w.vec3(position);
            w.vec3(moment);
            w.fix(radius);
            w.u16(material);
            w.fix(response.chi_eff);
            w.fix(response.saturation_magnetization);
            w.fix(density);
        }
    }
    match &f.affected_bodies {
        Some(list) => {
            w.u8(1);
            w.usize(list.len());
            for &i in list {
                w.usize(i);
            }
        }
        None => w.u8(0),
    }
    w.bool(f.enabled);
}

fn r_force_field(r: &mut R<'_>) -> Res<ForceFieldInstance> {
    const S: &str = "force_fields";
    let field = match r.u8()? {
        0 => ForceField::Directional {
            direction: r.vec3()?,
            strength: r.fix()?,
        },
        1 => ForceField::Point {
            center: r.vec3()?,
            strength: r.fix()?,
            repulsive: r.bool(S)?,
            max_force: r.fix()?,
        },
        2 => ForceField::Drag {
            coefficient: r.fix()?,
        },
        3 => ForceField::Buoyancy {
            surface_y: r.fix()?,
            density: r.fix()?,
            drag: r.fix()?,
        },
        4 => ForceField::Vortex {
            center: r.vec3()?,
            axis: r.vec3()?,
            strength: r.fix()?,
            falloff_radius: r.fix()?,
        },
        5 => ForceField::Explosion {
            center: r.vec3()?,
            strength: r.fix()?,
            radius: r.fix()?,
            falloff_power: r.fix()?,
        },
        6 => ForceField::Magnetic {
            position: r.vec3()?,
            moment: r.vec3()?,
            strength: r.fix()?,
        },
        7 => ForceField::InducedDipole {
            position: r.vec3()?,
            moment: r.vec3()?,
            radius: r.fix()?,
            material: r.u16()?,
            response: crate::electromagnetic::MagneticResponse {
                chi_eff: r.fix()?,
                saturation_magnetization: r.fix()?,
            },
            density: r.fix()?,
        },
        _ => return Err(invalid(S)),
    };
    let affected_bodies = if r.bool(S)? {
        let n = r.len(S, 8)?;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(r.usize(S)?);
        }
        Some(v)
    } else {
        None
    };
    Ok(ForceFieldInstance {
        field,
        affected_bodies,
        enabled: r.bool(S)?,
    })
}

fn w_static_collider(w: &mut W, c: &StaticCollider) {
    match c {
        StaticCollider::Plane(p) => {
            w.u8(0);
            w.vec3(p.normal);
            w.fix(p.offset);
        }
        StaticCollider::HeightField(h) => {
            w.u8(1);
            w.usize(h.heights.len());
            for &v in &h.heights {
                w.fix(v);
            }
            w.u32(h.width);
            w.u32(h.depth);
            w.fix(h.spacing);
            w.vec3(h.origin);
        }
        StaticCollider::TriMesh(m) => {
            w.u8(2);
            w.usize(m.triangles.len());
            for t in &m.triangles {
                w.vec3(t.v0);
                w.vec3(t.v1);
                w.vec3(t.v2);
            }
            w.usize(m.bvh.nodes.len());
            for n in &m.bvh.nodes {
                for v in n.aabb_min {
                    w.i32(v);
                }
                w.u32(n.first_child_or_prim);
                for v in n.aabb_max {
                    w.i32(v);
                }
                w.u32(n.prim_count_escape);
            }
            w.usize(m.bvh.primitives.len());
            for &p in &m.bvh.primitives {
                w.u32(p);
            }
            w.aabb(m.bvh.bounds);
            w.aabb(m.bounds);
        }
    }
}

fn r_static_collider(r: &mut R<'_>) -> Res<StaticCollider> {
    const S: &str = "static_colliders";
    Ok(match r.u8()? {
        0 => StaticCollider::Plane(crate::plane_collider::PlaneCollider {
            normal: r.vec3()?,
            offset: r.fix()?,
        }),
        1 => {
            let n = r.len(S, 16)?;
            let mut heights = Vec::with_capacity(n);
            for _ in 0..n {
                heights.push(r.fix()?);
            }
            StaticCollider::HeightField(crate::heightfield::HeightField {
                heights,
                width: r.u32()?,
                depth: r.u32()?,
                spacing: r.fix()?,
                origin: r.vec3()?,
            })
        }
        2 => {
            let n = r.len(S, 144)?;
            let mut triangles = Vec::with_capacity(n);
            for _ in 0..n {
                triangles.push(crate::trimesh::Triangle {
                    v0: r.vec3()?,
                    v1: r.vec3()?,
                    v2: r.vec3()?,
                });
            }
            let n = r.len(S, 32)?;
            let mut nodes = Vec::with_capacity(n);
            for _ in 0..n {
                let aabb_min = [r.i32()?, r.i32()?, r.i32()?];
                let first_child_or_prim = r.u32()?;
                let aabb_max = [r.i32()?, r.i32()?, r.i32()?];
                let prim_count_escape = r.u32()?;
                nodes.push(crate::bvh::BvhNode {
                    aabb_min,
                    first_child_or_prim,
                    aabb_max,
                    prim_count_escape,
                });
            }
            let n = r.len(S, 4)?;
            let mut primitives = Vec::with_capacity(n);
            for _ in 0..n {
                primitives.push(r.u32()?);
            }
            let bvh = crate::bvh::LinearBvh {
                nodes,
                primitives,
                bounds: r.aabb()?,
            };
            StaticCollider::TriMesh(crate::trimesh::TriMesh::from_parts(
                triangles,
                bvh,
                r.aabb()?,
            ))
        }
        _ => return Err(invalid(S)),
    })
}

fn w_shape(w: &mut W, s: &Shape) {
    match *s {
        Shape::Box { half_extents } => {
            w.u8(0);
            w.vec3(half_extents);
        }
        Shape::Cylinder {
            radius,
            half_height,
        } => {
            w.u8(1);
            w.fix(radius);
            w.fix(half_height);
        }
        Shape::Cone {
            radius,
            half_height,
        } => {
            w.u8(2);
            w.fix(radius);
            w.fix(half_height);
        }
        Shape::Ellipsoid { radii } => {
            w.u8(3);
            w.vec3(radii);
        }
        Shape::Wedge {
            width,
            height,
            depth,
        } => {
            w.u8(4);
            w.fix(width);
            w.fix(height);
            w.fix(depth);
        }
        Shape::Torus {
            major_radius,
            minor_radius,
        } => {
            w.u8(5);
            w.fix(major_radius);
            w.fix(minor_radius);
        }
    }
}

fn r_shape(r: &mut R<'_>) -> Res<Shape> {
    Ok(match r.u8()? {
        0 => Shape::Box {
            half_extents: r.vec3()?,
        },
        1 => Shape::Cylinder {
            radius: r.fix()?,
            half_height: r.fix()?,
        },
        2 => Shape::Cone {
            radius: r.fix()?,
            half_height: r.fix()?,
        },
        3 => Shape::Ellipsoid { radii: r.vec3()? },
        4 => Shape::Wedge {
            width: r.fix()?,
            height: r.fix()?,
            depth: r.fix()?,
        },
        5 => Shape::Torus {
            major_radius: r.fix()?,
            minor_radius: r.fix()?,
        },
        _ => return Err(invalid("body_colliders")),
    })
}

fn w_body_collider(w: &mut W, c: Option<&BodyCollider>) {
    match c {
        None => w.u8(0),
        Some(BodyCollider::Shape(s)) => {
            w.u8(1);
            w_shape(w, s);
        }
        Some(BodyCollider::Compound(c)) => {
            w.u8(2);
            w.usize(c.children.len());
            for ch in &c.children {
                match &ch.shape {
                    ShapeRef::Sphere(s) => {
                        w.u8(0);
                        w.vec3(s.center);
                        w.fix(s.radius);
                    }
                    ShapeRef::Capsule(s) => {
                        w.u8(1);
                        w.vec3(s.a);
                        w.vec3(s.b);
                        w.fix(s.radius);
                    }
                    ShapeRef::Box(b) => {
                        w.u8(2);
                        w.vec3(b.center);
                        w.vec3(b.half_extents);
                        w.quat(b.rotation);
                    }
                    ShapeRef::ConvexHull(h) => {
                        w.u8(3);
                        w.usize(h.vertices.len());
                        for &v in &h.vertices {
                            w.vec3(v);
                        }
                    }
                }
                w.vec3(ch.local_position);
                w.quat(ch.local_rotation);
            }
            w.aabb(c.cached_aabb);
            w.bool(c.dirty);
        }
    }
}

fn r_body_collider(r: &mut R<'_>) -> Res<Option<BodyCollider>> {
    const S: &str = "body_colliders";
    Ok(match r.u8()? {
        0 => None,
        1 => Some(BodyCollider::Shape(r_shape(r)?)),
        2 => {
            let n = r.len(S, 1)?;
            let mut children = Vec::with_capacity(n);
            for _ in 0..n {
                let shape = match r.u8()? {
                    0 => ShapeRef::Sphere(Sphere {
                        center: r.vec3()?,
                        radius: r.fix()?,
                    }),
                    1 => ShapeRef::Capsule(Capsule {
                        a: r.vec3()?,
                        b: r.vec3()?,
                        radius: r.fix()?,
                    }),
                    2 => ShapeRef::Box(crate::box_collider::OrientedBox {
                        center: r.vec3()?,
                        half_extents: r.vec3()?,
                        rotation: r.quat()?,
                    }),
                    3 => {
                        let m = r.len(S, 48)?;
                        let mut vertices = Vec::with_capacity(m);
                        for _ in 0..m {
                            vertices.push(r.vec3()?);
                        }
                        ShapeRef::ConvexHull(ConvexHull { vertices })
                    }
                    _ => return Err(invalid(S)),
                };
                children.push(CompoundChild {
                    shape,
                    local_position: r.vec3()?,
                    local_rotation: r.quat()?,
                });
            }
            let mut c = CompoundShape::new();
            c.children = children;
            c.cached_aabb = r.aabb()?;
            c.dirty = r.bool(S)?;
            Some(BodyCollider::Compound(c))
        }
        _ => return Err(invalid(S)),
    })
}

fn w_contact_cache(w: &mut W, c: &ContactCache) {
    w.usize(c.manifolds.len());
    for m in &c.manifolds {
        w.u32(m.pair.body_a);
        w.u32(m.pair.body_b);
        w.usize(m.points.len());
        for p in &m.points {
            w.vec3(p.local_point_a);
            w.vec3(p.local_point_b);
            w.vec3(p.normal);
            w.fix(p.depth);
            w.fix(p.lambda_n);
            w.fix(p.lambda_t1);
            w.fix(p.lambda_t2);
            w.u32(p.age);
        }
        w.vec3(m.normal);
        w.fix(m.friction);
        w.fix(m.restitution);
        w.u32(m.stale_frames);
    }
    w.u32(c.max_stale_frames);
    w.fix(c.warm_start_factor);
}

fn r_contact_cache(r: &mut R<'_>) -> Res<ContactCache> {
    const S: &str = "contact_cache";
    let n = r.len(S, 8)?;
    let mut manifolds = Vec::with_capacity(n);
    for _ in 0..n {
        let pair = BodyPairKey {
            body_a: r.u32()?,
            body_b: r.u32()?,
        };
        let k = r.len(S, 212)?;
        let mut points = Vec::with_capacity(k);
        for _ in 0..k {
            points.push(CachedContactPoint {
                local_point_a: r.vec3()?,
                local_point_b: r.vec3()?,
                normal: r.vec3()?,
                depth: r.fix()?,
                lambda_n: r.fix()?,
                lambda_t1: r.fix()?,
                lambda_t2: r.fix()?,
                age: r.u32()?,
            });
        }
        manifolds.push(ContactManifold {
            pair,
            points,
            normal: r.vec3()?,
            friction: r.fix()?,
            restitution: r.fix()?,
            stale_frames: r.u32()?,
        });
    }
    let mut cache = ContactCache::new();
    cache.manifolds = manifolds;
    cache.max_stale_frames = r.u32()?;
    cache.warm_start_factor = r.fix()?;
    // Rebuilt (not saved): the same index `ContactCache::end_frame` builds.
    #[cfg(feature = "std")]
    {
        cache.pair_index.clear();
        for (idx, m) in cache.manifolds.iter().enumerate() {
            cache.pair_index.insert(m.pair, idx);
        }
    }
    Ok(cache)
}

const fn combine_tag(c: CombineRule) -> u8 {
    match c {
        CombineRule::Average => 0,
        CombineRule::Min => 1,
        CombineRule::Max => 2,
        CombineRule::Multiply => 3,
    }
}

fn r_combine(r: &mut R<'_>) -> Res<CombineRule> {
    match r.u8()? {
        0 => Ok(CombineRule::Average),
        1 => Ok(CombineRule::Min),
        2 => Ok(CombineRule::Max),
        3 => Ok(CombineRule::Multiply),
        _ => Err(invalid("material_table")),
    }
}

fn w_material_table(w: &mut W, t: &MaterialTable) {
    w.usize(t.materials.len());
    for m in &t.materials {
        w.u16(m.id);
        w.fix(m.static_friction);
        w.fix(m.dynamic_friction);
        w.fix(m.restitution);
        w.u8(combine_tag(m.friction_combine));
        w.u8(combine_tag(m.restitution_combine));
    }
    w.usize(t.pair_overrides.len());
    for p in &t.pair_overrides {
        w.u16(p.mat_a);
        w.u16(p.mat_b);
        w.fix(p.friction);
        w.fix(p.restitution);
    }
    w.u8(combine_tag(t.default_friction_combine));
    w.u8(combine_tag(t.default_restitution_combine));
}

/// Reads the material table and rejects any table the `MaterialTable` API
/// cannot build: `MaterialTable::new` puts the default material at id 0 and
/// `try_register` assigns `id = len` up to 65,536 ids, so a valid table holds
/// `1..=65_536` materials with `materials[i].id == i` (`get` indexes by
/// position and falls back to entry 0, so an empty table panics there).
fn r_material_table(r: &mut R<'_>) -> Res<MaterialTable> {
    const S: &str = "material_table";
    let n = r.len(S, 52)?;
    // `n > 65_536` is also caught by the id check below (an id is a `u16`);
    // checking it here rejects before reading the entries.
    if n == 0 || n > MATERIAL_ID_CAPACITY {
        return Err(invalid(S));
    }
    let mut materials = Vec::with_capacity(n);
    for i in 0..n {
        let id = r.u16()?;
        if usize::from(id) != i {
            return Err(invalid(S));
        }
        materials.push(PhysicsMaterial {
            id,
            static_friction: r.fix()?,
            dynamic_friction: r.fix()?,
            restitution: r.fix()?,
            friction_combine: r_combine(r)?,
            restitution_combine: r_combine(r)?,
            // version 10 gives it in its section (`r_v10_section`)
            contact_compliance: crate::material::DEFAULT_CONTACT_COMPLIANCE,
        });
    }
    let n = r.len(S, 36)?;
    let mut pair_overrides = Vec::with_capacity(n);
    for _ in 0..n {
        pair_overrides.push(PairOverride {
            mat_a: r.u16()?,
            mat_b: r.u16()?,
            friction: r.fix()?,
            restitution: r.fix()?,
        });
    }
    let mut t = MaterialTable::new();
    t.materials = materials;
    t.pair_overrides = pair_overrides;
    t.default_friction_combine = r_combine(r)?;
    t.default_restitution_combine = r_combine(r)?;
    Ok(t)
}

fn w_pair(w: &mut W, p: (usize, usize)) {
    w.usize(p.0);
    w.usize(p.1);
}

fn r_pair(r: &mut R<'_>) -> Res<(usize, usize)> {
    Ok((r.usize("events")?, r.usize("events")?))
}

fn w_events(w: &mut W, e: &EventCollector) {
    w.usize(e.contact_events.len());
    for c in &e.contact_events {
        w.usize(c.body_a);
        w.usize(c.body_b);
        w.u8(match c.event_type {
            ContactEventType::Begin => 0,
            ContactEventType::Persist => 1,
            ContactEventType::End => 2,
        });
        w.vec3(c.normal);
        w.vec3(c.point);
        w.fix(c.depth);
        w.fix(c.relative_velocity);
    }
    w.usize(e.trigger_events.len());
    for t in &e.trigger_events {
        w.usize(t.trigger_body);
        w.usize(t.other_body);
        w.bool(t.entered);
    }
    w.usize(e.prev_pairs.len());
    for &p in &e.prev_pairs {
        w_pair(w, p);
    }
    w.usize(e.curr_pairs.len());
    for &p in &e.curr_pairs {
        w_pair(w, p);
    }
    w.usize(e.prev_triggers.len());
    for &(k, v) in &e.prev_triggers {
        w_pair(w, k);
        w_pair(w, v);
    }
    w.usize(e.curr_triggers.len());
    for (&k, &v) in &e.curr_triggers {
        w_pair(w, k);
        w_pair(w, v);
    }
}

fn r_events(r: &mut R<'_>) -> Res<EventCollector> {
    const S: &str = "events";
    let mut e = EventCollector::new();
    let n = r.len(S, 145)?;
    for _ in 0..n {
        e.contact_events.push(ContactEvent {
            body_a: r.usize(S)?,
            body_b: r.usize(S)?,
            event_type: match r.u8()? {
                0 => ContactEventType::Begin,
                1 => ContactEventType::Persist,
                2 => ContactEventType::End,
                _ => return Err(invalid(S)),
            },
            normal: r.vec3()?,
            point: r.vec3()?,
            depth: r.fix()?,
            relative_velocity: r.fix()?,
        });
    }
    let n = r.len(S, 17)?;
    for _ in 0..n {
        e.trigger_events.push(TriggerEvent {
            trigger_body: r.usize(S)?,
            other_body: r.usize(S)?,
            entered: r.bool(S)?,
        });
    }
    let n = r.len(S, 16)?;
    for _ in 0..n {
        e.prev_pairs.push(r_pair(r)?);
    }
    let n = r.len(S, 16)?;
    let mut curr_pairs = BTreeSet::new();
    for _ in 0..n {
        curr_pairs.insert(r_pair(r)?);
    }
    e.curr_pairs = curr_pairs;
    let n = r.len(S, 32)?;
    for _ in 0..n {
        let k = r_pair(r)?;
        let v = r_pair(r)?;
        e.prev_triggers.push((k, v));
    }
    let n = r.len(S, 32)?;
    let mut curr_triggers = BTreeMap::new();
    for _ in 0..n {
        let k = r_pair(r)?;
        let v = r_pair(r)?;
        curr_triggers.insert(k, v);
    }
    e.curr_triggers = curr_triggers;
    Ok(e)
}

fn w_tree(w: &mut W, t: &crate::dynamic_bvh::DynamicAabbTree) {
    w.usize(t.nodes.len());
    for n in &t.nodes {
        w.aabb(n.aabb);
        w.u32(n.parent);
        w.u32(n.left);
        w.u32(n.right);
        w.i32(n.height);
        w.u32(n.user_data);
        w.bool(n.is_leaf);
    }
    w.usize(t.free_list.len());
    for &f in &t.free_list {
        w.u32(f);
    }
    w.u32(t.root);
    w.fix(t.margin);
    let (l1, l2, linf) = t.metric.weights();
    w.fix(l1);
    w.fix(l2);
    w.fix(linf);
}

fn r_tree(r: &mut R<'_>) -> Res<crate::dynamic_bvh::DynamicAabbTree> {
    const S: &str = "broadphase_tree";
    let mut t = crate::dynamic_bvh::DynamicAabbTree::new();
    let n = r.len(S, 117)?;
    for _ in 0..n {
        t.nodes.push(crate::dynamic_bvh::DynamicNode {
            aabb: r.aabb()?,
            parent: r.u32()?,
            left: r.u32()?,
            right: r.u32()?,
            height: r.i32()?,
            user_data: r.u32()?,
            is_leaf: r.bool(S)?,
        });
    }
    let n = r.len(S, 4)?;
    for _ in 0..n {
        t.free_list.push(r.u32()?);
    }
    t.root = r.u32()?;
    t.margin = r.fix()?;
    let (l1, l2, linf) = (r.fix()?, r.fix()?, r.fix()?);
    t.metric = crate::metric::MetricWeights::new(l1, l2, linf).map_err(|_| invalid(S))?;
    Ok(t)
}

// ── Whole world ───────────────────────────────────────────────────────────

/// Everything decoded from a blob, before it is moved into a world.
/// The recurrence records of the elastic islands ([`IslandOrbit`]): `count`, then per
/// island its members (`count`, indices), its inputs (`len`, bytes), `asleep: u8` and its
/// states (`count`, then `len`, bytes each), oldest first.
fn w_orbits(w: &mut W, orbits: &[IslandOrbit]) {
    w.usize(orbits.len());
    for o in orbits {
        w.usize(o.members.len());
        for &m in &o.members {
            w.usize(m);
        }
        w.usize(o.inputs.len());
        w.0.extend_from_slice(&o.inputs);
        w.bool(o.asleep);
        w.usize(o.states.len());
        for st in &o.states {
            w.usize(st.len());
            w.0.extend_from_slice(st);
        }
    }
}

/// Reads [`w_orbits`]. Refused: an island with no member, members not strictly ascending
/// or not below the body count, islands not in ascending order of their first member, more
/// than [`ORBIT_WINDOW`] states, and an island marked asleep with no state to be held at.
fn r_orbits(r: &mut R<'_>, bodies: usize) -> Res<Vec<IslandOrbit>> {
    const S: &str = "islands";
    let n = r.len(S, 8)?;
    let mut orbits: Vec<IslandOrbit> = Vec::with_capacity(n);
    for _ in 0..n {
        let k = r.len(S, 8)?;
        let mut members: Vec<usize> = Vec::with_capacity(k);
        for _ in 0..k {
            let m = r.usize(S)?;
            if m >= bodies || members.last().is_some_and(|&p| p >= m) {
                return Err(invalid(S));
            }
            members.push(m);
        }
        let first = *members.first().ok_or(invalid(S))?;
        if orbits.last().is_some_and(|p| p.members[0] >= first) {
            return Err(invalid(S));
        }
        let len = r.len(S, 1)?;
        let inputs = r.take(len)?.to_vec();
        let asleep = r.bool(S)?;
        let count = r.len(S, 8)?;
        if count > ORBIT_WINDOW || (asleep && count == 0) {
            return Err(invalid(S));
        }
        let mut states = Vec::with_capacity(count);
        for _ in 0..count {
            let len = r.len(S, 1)?;
            states.push(r.take(len)?.to_vec());
        }
        let mut o = IslandOrbit {
            members,
            inputs,
            asleep,
            states,
            ..IslandOrbit::default()
        };
        o.rehash();
        orbits.push(o);
    }
    Ok(orbits)
}

/// [`w_orbits`] alone, for [`PhysicsWorld::serialize_state`].
pub(super) fn encode_orbits(orbits: &[IslandOrbit]) -> Vec<u8> {
    let mut w = W(Vec::new());
    w_orbits(&mut w, orbits);
    w.0
}

/// [`r_orbits`] at the start of `data`, for a blob in which more follows: the records and how
/// many bytes they took; `None` for anything [`r_orbits`] refuses.
pub(super) fn decode_orbits_prefix(
    data: &[u8],
    bodies: usize,
) -> Option<(Vec<IslandOrbit>, usize)> {
    let mut r = R { data, pos: 0 };
    let orbits = r_orbits(&mut r, bodies).ok()?;
    Some((orbits, r.pos))
}

impl PhysicsWorld {
    /// What the step of the island `members` (ascending) reads and does not itself change,
    /// as bytes ([`IslandOrbit::inputs`]). Callbacks (pre-solve hooks, contact modifiers)
    /// are code and not covered.
    pub(super) fn orbit_inputs(&self, members: &[usize], dt: Fix128) -> Vec<u8> {
        let mut w = W(Vec::new());
        w.fix(dt);
        w_config(&mut w, &self.config);
        w.fix(self.islands.config.linear_threshold);
        w.fix(self.islands.config.angular_threshold);
        w.fix(self.islands.config.time_to_sleep);
        let has = |i: usize| members.binary_search(&i).is_ok();
        w.usize(members.len());
        for &m in members {
            w.usize(m);
            let b = &self.bodies[m];
            w.fix(b.inv_mass);
            w.vec3(b.inv_inertia);
            w.fix(b.restitution);
            w.fix(b.friction);
            w.fix(b.gravity_scale);
            w.fix(b.linear_damping_rate);
            w.fix(b.angular_damping_rate);
            w.bool(b.is_sensor);
            w.u8(b.body_type as u8);
            match b.kinematic_target {
                Some((p, q)) => {
                    w.u8(1);
                    w.vec3(p);
                    w.quat(q);
                }
                None => w.u8(0),
            }
            w.opt_fix(self.body_collision_radii.get(m).copied().flatten());
            w_body_collider(&mut w, self.body_colliders.get(m).and_then(Option::as_ref));
            let f = self.body_filter(m);
            w.u32(f.layer);
            w.u32(f.mask);
            w.u32(f.group);
            w.u16(
                self.body_materials
                    .get(m)
                    .copied()
                    .unwrap_or(crate::material::DEFAULT_MATERIAL),
            );
        }
        for j in &self.joints {
            let (a, b) = j.bodies();
            if has(a) || has(b) {
                w_joint(&mut w, j);
            }
        }
        for c in &self.distance_constraints {
            if has(c.body_a) || has(c.body_b) {
                w.usize(c.body_a);
                w.usize(c.body_b);
                w.vec3(c.local_anchor_a);
                w.vec3(c.local_anchor_b);
                w.fix(c.target_distance);
                w.fix(c.compliance);
            }
        }
        w.usize(self.force_fields.len());
        for f in &self.force_fields {
            w_force_field(&mut w, f);
        }
        w.usize(self.static_colliders.len());
        for c in &self.static_colliders {
            w_static_collider(&mut w, c);
        }
        w.usize(self.sdf_colliders.len());
        for (k, c) in self.sdf_colliders.iter().enumerate() {
            w.vec3(c.position);
            w.quat(c.rotation);
            w.fix(c.scale);
            w.usize(c.body_index);
            w.u64(self.sdf_generations.get(k).copied().unwrap_or(0));
        }
        w.fix(self.sdf_collision_radius);
        w_material_table(&mut w, &self.material_table);
        #[cfg(feature = "std")]
        {
            let mut out = Vec::new();
            self.write_participants(&mut out);
            w.usize(out.len());
            for (kind, payload) in &out {
                w.u32(*kind);
                w.usize(payload.len());
                w.0.extend_from_slice(payload);
            }
        }
        self.fields().write_values(&mut w.0);
        w.0
    }

    /// The state of the island `members` (ascending) at the end of a step, as bytes
    /// ([`IslandOrbit::states`]): the members' position, velocity, rotation and angular
    /// velocity, the cached impulses of the distance and contact constraints they take
    /// part in, and the contact cache's manifolds that touch them.
    pub(super) fn orbit_state(&self, members: &[usize]) -> Vec<u8> {
        let mut w = W(Vec::new());
        let has = |i: usize| members.binary_search(&i).is_ok();
        for &m in members {
            let b = &self.bodies[m];
            w.vec3(b.position);
            w.vec3(b.velocity);
            w.quat(b.rotation);
            w.vec3(b.angular_velocity);
        }
        for c in &self.distance_constraints {
            if has(c.body_a) || has(c.body_b) {
                w.fix(c.cached_lambda);
            }
        }
        for c in &self.contact_constraints {
            if has(c.body_a) || has(c.body_b) {
                w.usize(c.body_a);
                w.usize(c.body_b);
                w_contact(&mut w, &c.contact);
                w.fix(c.cached_lambda);
            }
        }
        for m in &self.contact_cache.manifolds {
            if has(m.pair.body_a as usize) || has(m.pair.body_b as usize) {
                w.u32(m.pair.body_a);
                w.u32(m.pair.body_b);
                w.usize(m.points.len());
                for p in &m.points {
                    w.vec3(p.local_point_a);
                    w.vec3(p.local_point_b);
                    w.vec3(p.normal);
                    w.fix(p.depth);
                    w.fix(p.lambda_n);
                    w.fix(p.lambda_t1);
                    w.fix(p.lambda_t2);
                    w.u32(p.age);
                }
                w.u32(m.stale_frames);
            }
        }
        w.0
    }
}

struct Decoded {
    config: SolverConfig,
    bodies: Vec<RigidBody>,
    distance_constraints: Vec<DistanceConstraint>,
    contact_constraints: Vec<ContactConstraint>,
    /// position, rotation, scale, body index, inv_rotation, scale_f32, inv_scale_f32
    sdf_poses: Vec<(Vec3Fix, QuatFix, Fix128, usize, QuatFix, f32, f32)>,
    sdf_collision_radius: Fix128,
    static_colliders: Vec<StaticCollider>,
    constraint_batches: Vec<ConstraintBatch>,
    batches_dirty: bool,
    batch_static_bodies: Vec<bool>,
    contact_cache: ContactCache,
    material_table: MaterialTable,
    body_materials: Vec<u16>,
    pre_solve_hooks: usize,
    contact_modifiers: usize,
    gpu_solver_bridge: usize,
    joints: Vec<Joint>,
    force_fields: Vec<ForceFieldInstance>,
    events: EventCollector,
    sleep_config: SleepConfig,
    sleep_data: Vec<SleepData>,
    orbits: Vec<IslandOrbit>,
    body_collision_radii: Vec<Option<Fix128>>,
    broadphase: Broadphase,
    broadphase_tree: crate::dynamic_bvh::DynamicAabbTree,
    broadphase_proxies: Vec<Option<u32>>,
    body_colliders: Vec<Option<BodyCollider>>,
    body_filters: Vec<CollisionFilter>,
    overflow_detected: bool,
    /// (entries sorted by id, hits, misses)
    tgs_cache: (Vec<(u64, [Fix128; 3])>, u64, u64),
    /// (kind, payload) per participant, registration order (version 2)
    participants: Vec<(u32, Vec<u8>)>,
    /// The recorded fault (version 2)
    fault: Option<WorldFault>,
    /// The bytes of `FieldBoard::write_values` (version 2; an empty board for
    /// version 1)
    fields: Vec<u8>,
    /// The continuous collision setting (version 3; off for versions 1 and 2)
    ccd: super::WorldCcdConfig,
    /// The body axis locks (version 7 when a body had a lock, always from version 8; none before)
    axis_locks: Vec<crate::axis_lock::AxisLock>,
    /// The cloths and the next grab id (version 9; none before)
    cloths: Vec<crate::cloth::Cloth>,
    next_grab_id: u32,
    /// The contact points of the last substep (`static_touch`, `sdf_touch`,
    /// `body_touch`) and the speculative setting (version 9; none and on
    /// before)
    touches: [Vec<(usize, usize, u32)>; 3],
    speculative_contacts: bool,
    /// The bodies moved from outside the step since the last substep, with the
    /// pose the dynamics left each at (version 10 flag bit 1; none before)
    displaced: Vec<(usize, Vec3Fix, QuatFix)>,
    /// The joints added or changed from outside the step since the last substep
    /// (version 10 flag bit 2; none before)
    unsettled_joints: Vec<usize>,
    /// The header's `(semantics_id, law_id)` (version 4; `None` before)
    ids: Option<([u8; 32], [u8; 32])>,
}

/// Encoded tag of a static SDF collider's body index ([`crate::sdf_collider::SDF_STATIC`]),
/// kept apart from body indices so the blob is the same on 32- and 64-bit targets.
const SDF_STATIC_TAG: u8 = 0;

impl PhysicsWorld {
    /// Magic of a [`Self::snapshot_world`] blob (`b"APWS"`, distinct from
    /// [`Self::STATE_MAGIC`] of the rollback blob).
    pub const WORLD_SNAPSHOT_MAGIC: [u8; 4] = *b"APWS";

    /// Format version of a [`Self::snapshot_world`] blob. Version 1 blobs
    /// (no `participants`, `fault` or `fields` section) are still read, as a
    /// world without participants, fault or fields, version 1 and 2 blobs
    /// (no `continuous_collision` section) as a world with continuous
    /// collision off, and version 1 to 3 blobs (no `semantics_id` / `law_id`
    /// in the header) without the semantics check, reported as
    /// [`LawCheck::Unpinned`] by [`Self::restore_world_checked`]; a blob of
    /// any other version is rejected with
    /// [`WorldSnapshotError::UnsupportedVersion`]. Version 5 has the layout of
    /// version 4 and adds the panic faults ([`WorldFault::Panicked`], code 5,
    /// and the participant fault tag 3 of
    /// [`crate::world_participant::ParticipantFault::Panicked`]), which a
    /// version 4 blob cannot hold; a reader of version 4 refuses a version 5
    /// blob by its version.
    /// Version 6 holds damping as rates per second
    /// ([`SolverConfig::damping_rate`], [`RigidBody::linear_damping_rate`],
    /// [`RigidBody::angular_damping_rate`]) where versions 1 to 5 held
    /// retentions per step; see [`Self::restore_world_legacy_damping`].
    /// Version 7 has the layout of version 6 followed by the body axis locks
    /// ([`Self::set_body_axis_lock`]), written by a writer of before version 8
    /// only when a body had a lock; a version 1 to 6 blob reads as a world
    /// without locks.
    /// Version 8 holds the sleep rule and each body's idle count as time
    /// ([`crate::sleeping::SleepConfig::time_to_sleep`]) where versions 1 to 7
    /// held step counts, and always carries the axis-lock section (a count of
    /// 0 for a world without locks).
    /// Version 9 appends the cloths ([`crate::cloth::Cloth`]).
    /// Version 10 follows each contact constraint with its manifold point
    /// number ([`ContactConstraint::feature`], u32) and its compliance
    /// ([`ContactConstraint::compliance`]), each material with its contact
    /// compliance, and appends the contact points of the last substep (the
    /// static, SDF and body-pair touch sets: which points the next substep
    /// finds again) and a flags byte: bit 0 [`crate::solver::SolverConfig::speculative_contacts`]
    /// off, bit 1 a list follows of the bodies moved from outside the step since
    /// the last substep (`u64` count, at least 1, then per body ascending its index
    /// `u64` and the pose the dynamics left it at, `Vec3Fix` and `QuatFix`); another
    /// bit is refused. A world with no such body writes the byte as before.
    /// Version 12 sets bit 2 of a cloth's flags byte when particles were written
    /// between steps; after the area section follows `u64` count (at least 1) then per
    /// particle ascending its index `u64` and where the last step ended it (`Vec3Fix`).
    /// A cloth with no such particle writes its bytes as before. An older blob has no
    /// list: its cloths restore with every particle's last-step end at its position, so
    /// a write saved between steps is taken as already done (not swept).
    pub const WORLD_SNAPSHOT_VERSION: u16 = 13;

    /// The version [`Self::snapshot_world`] writes when particles were written between
    /// steps but no cloth holds a [`crate::cloth::Cloth::move_pin`] target: no cloth sets
    /// bit 3, so the blob is the version 12 format byte for byte. Read as such; the
    /// writer says 13 only when some cloth holds a target (bit 3: after the list of
    /// written particles follows `u64` count, at least 1, then per particle ascending its
    /// index `u64` and the target `Vec3Fix`).
    pub const WORLD_SNAPSHOT_VERSION_WITHOUT_MOVES: u16 = 12;

    /// The version [`Self::snapshot_world`] writes when no cloth holds a particle
    /// written between steps: no cloth sets bit 2, so the blob is the version 11 format
    /// byte for byte. Both are read. The version names the content: the writer says 12
    /// only when a particle was written between steps, and must not be changed to
    /// always write 12 (a blob of a world with nothing written would change its bytes,
    /// and every digest of it with them).
    pub const WORLD_SNAPSHOT_VERSION_WITHOUT_WRITES: u16 = 11;

    /// Write every piece of state [`Self::step`] reads into one versioned blob
    /// with a checksum.
    ///
    /// Restore it with [`Self::from_world_snapshot`] (into a new world) or
    /// [`Self::restore_world`] (into an existing one, keeping its SDF fields
    /// and callbacks). Every later `step` of the restored world is
    /// bit-identical to the original's.
    ///
    /// # Examples
    ///
    /// ```
    /// use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, RigidBody, Vec3Fix};
    ///
    /// let mut world = PhysicsWorld::new(PhysicsConfig::default());
    /// world.add_body(RigidBody::new_dynamic(Vec3Fix::from_int(0, 5, 0), Fix128::ONE));
    /// let dt = Fix128::from_ratio(1, 60);
    /// world.step_n(10, dt);
    ///
    /// let blob = world.snapshot_world();
    /// let mut branch = PhysicsWorld::from_world_snapshot(&blob).unwrap();
    /// world.step_n(30, dt);
    /// branch.step_n(30, dt);
    /// assert_eq!(world.snapshot_world(), branch.snapshot_world());
    /// ```
    ///
    /// # Field coverage
    ///
    /// Every field of [`PhysicsWorld`], classified. "Saved" fields are written
    /// byte-exact; "rebuilt" fields are derived on restore from saved ones;
    /// "not covered" fields cannot be written as data, and restore instead
    /// requires the target world to already hold the same number of them.
    ///
    /// | field | class | how / why |
    /// |---|---|---|
    /// | `config` | saved | all of [`SolverConfig`] |
    /// | `bodies` | saved | every [`RigidBody`] field, including `prev_*`, damping, `kinematic_target` |
    /// | `distance_constraints` | saved | including `cached_lambda` |
    /// | `contact_constraints` | saved | including `cached_lambda` |
    /// | `sdf_colliders` (pose) | saved | `position` / `rotation` / `scale` / `body_index` and the cached `inv_rotation` / `scale_f32` / `inv_scale_f32` as stored (not recomputed) |
    /// | `sdf_colliders` (`field`) | not covered | `Box<dyn SdfField>` is code; the target world keeps its own fields, and the count must match ([`WorldSnapshotError::SdfFieldCountMismatch`]) |
    /// | `sdf_collision_radius` | saved | |
    /// | `static_colliders` | saved | plane / height field / triangle mesh including its BVH nodes as stored |
    /// | `constraint_batches` / `batches_dirty` / `batch_static_bodies` | saved | as stored, so a stale-but-clean batch set is reproduced rather than recomputed |
    /// | `contact_cache` (manifolds, `max_stale_frames`, `warm_start_factor`) | saved | |
    /// | `contact_cache` (`pair_index`, std) | rebuilt | from the manifolds in order, the same way `ContactCache::end_frame` rebuilds it |
    /// | `material_table` / `body_materials` | saved | materials, pair overrides, default combine rules |
    /// | `pre_solve_hooks` / `contact_modifiers` (std) | not covered | closures / trait objects; the count is recorded and must match ([`WorldSnapshotError::CallbackCountMismatch`]) |
    /// | `gpu_solver_bridge` (feature `gpu-solver-bridge`) | not covered | trait object; "installed or not" is recorded and must match |
    /// | `joints` | saved | all seven kinds, every field |
    /// | `joint_motors` / `joint_motors_3d` | not covered | the restore target keeps its own motors (add them with [`PhysicsWorld::add_joint_motor`] / [`PhysicsWorld::add_joint_motor_3d`] before restoring), as the format predates them; a motor's gains and targets that change between frames are saved next to the snapshot |
    /// | `force_fields` | saved | field, `affected_bodies`, `enabled` |
    /// | `events` | saved | this frame's events and the previous / current pair and trigger sets that decide begin / persist / end |
    /// | `islands` (`sleep_data`, `config`) | saved | |
    /// | `islands` (union-find `parent` / `rank`) | rebuilt | `IslandManager::new` plus a union of every joint's bodies, the same as the start of every `step` |
    /// | `body_collision_radii` / `body_filters` | saved | as stored, including their own lengths |
    /// | `broadphase` / `broadphase_tree` / `broadphase_proxies` | saved | the persistent tree node by node (pair order follows the tree layout) |
    /// | `broadphase_hybrid` | rebuilt | empty; its pairs are a pure function of the bodies staged each substep, so a fresh one gives the same pairs |
    /// | `body_colliders` | saved | shape or compound, including the compound's cached AABB and dirty flag |
    /// | `overflow_detected` | saved | sticky flag |
    /// | `kinematic_substeps_left` | rebuilt | always 0 outside `step` (reset at the end of every step), and a snapshot is only taken between steps |
    /// | `tgs_impulse_cache` (std) | saved | entries sorted by id, hit / miss counters; the live set is rebuilt empty (the `sweep` at the end of every step empties it) |
    /// | `participants` (std) | saved / not covered | each participant's kind and its [`crate::world_participant::Participant::write_state`] payload are saved; the participant itself is code, so the target world must hold the same kinds in the same order ([`WorldSnapshotError::ParticipantMismatch`]), and every payload is checked before any is read ([`WorldSnapshotError::ParticipantState`]) |
    /// | `participant_plan` (std) | not covered | derived from the target world's own participants and fields |
    /// | `fault` | saved | the recorded fault, so a restored branch is still faulted |
    /// | `fields` | saved | the committed values once ([`crate::world_participant::FieldBoard::write_values`]); the target world must declare the same fields ([`WorldSnapshotError::FieldState`]) |
    /// | `ccd` | saved | [`PhysicsWorld::continuous_collision`] (version 3) |
    /// | `body_axis_locks` | saved | from version 8 always (a count of 0 without locks); a version 7 blob has them only when a body had a lock, a version 1 to 6 blob none |
    /// | `axis_lock_starts` | not covered | scratch of one substep, empty between steps |
    /// | `cloths` / next grab id | saved | every [`crate::cloth::Cloth`]: particles (position, previous, velocity, inverse mass), triangles, pins and the inverse masses they replaced, wind, [`crate::cloth::ClothConfig`], rest tether, triangle area constraint (compliance and rest areas, version 11; an older blob restores it off), the particles written between steps with where the last step ended them (version 12; an older blob restores none), rest positions, grabs, `last_dt` (version 9; an older blob restores no cloth). The sleep flag and the sleep snapshot are rebuilt (sleep on, awake): they change no bit, and if the body was at its fixed point the next step is the identity and puts it back to sleep with the same bits |
    ///
    /// Not in the table because they are not [`PhysicsWorld`] fields:
    /// motors the caller applies itself with [`crate::motor::apply_motors`]
    /// and [`crate::character::CharacterController`] are owned by the caller and
    /// are applied from outside `step`, and cloth / fluid / FEM / vehicle state
    /// lives in its own types. Save them next to the world snapshot.
    ///
    // LIMITATION(COV-ENGINE-012): Known difference: the union-find of `islands` is rebuilt from the joints.
    /// Known difference: the union-find of `islands` is rebuilt from the joints. After a
    /// `remove_joint` between two steps, the original still carries that union
    /// until the next `step` resets it, while the restored world does not; the
    /// two differ only for [`PhysicsWorld::wake_body`] called before that next
    /// step. The structure is private to [`crate::sleeping`] and has no
    /// non-mutating accessor, so it cannot be copied from `&self`.
    ///
    /// # Format (version 6)
    ///
    /// | range | content |
    /// |---|---|
    /// | `[0..4)` | magic [`PhysicsWorld::WORLD_SNAPSHOT_MAGIC`] (`b"APWS"`) |
    /// | `[4..6)` | version u16 = [`PhysicsWorld::WORLD_SNAPSHOT_VERSION`] |
    /// | `[6..8)` | reserved u16 = 0 |
    /// | `[8..16)` | payload length u64 |
    /// | `[16..48)` | `semantics_id`: [`crate::PHYSICS_SEMANTICS_ID`] of the writing binary |
    /// | `[48..80)` | `law_id`: [`PhysicsWorld::law_id`] of this world under that `semantics_id` |
    /// | `[80..80+len)` | payload (the sections in the table above, little endian) |
    /// | last 8 | FNV-1a 64 of every preceding byte (header included) |
    ///
    /// Version 1 to 3 blobs have the 16-byte header only (no `semantics_id`
    /// or `law_id`) and their payload starts at byte 16; the payload itself
    /// is the same in version 3 and 4. Version 4 grows the header rather than
    /// using the reserved bytes, which stay 0.
    ///
    /// The header `law_id` is the rule of the world when it was written. It
    /// is not guaranteed to equal [`PhysicsWorld::law_id`] of a world after
    /// restore: the restored world keeps what the blob does not hold (for
    /// example its own participants), so whatever [`PhysicsWorld::law_id`]
    /// reads from those comes from the target world. The reader does not
    /// recompute it; [`Self::restore_world_checked`] compares the header
    /// value with the one the caller expects.
    ///
    /// Version 2 appends three sections to the version 1 payload, after the
    /// TGS cache, in this order:
    ///
    /// | section | content |
    /// |---|---|
    /// | `participants` | `count: u64`, then per participant `kind: u32`, `payload_len: u64`, payload |
    /// | `fault` | `u8` code: `0` none, `1` participant (`index: u64`, `kind: u32`, fault tag `u8`), `2` rigid overflow, `3` force out of range (`body: u64`), `4` field out of range (`field: u32`, `index: u64`) |
    /// | `fields` | [`crate::world_participant::FieldBoard::write_values`] |
    ///
    /// Version 3 appends one section after `fields`:
    ///
    /// | section | content |
    /// |---|---|
    /// | `continuous_collision` | `enabled: u8` (`0` / `1`), `motion_threshold` ([`PhysicsWorld::continuous_collision`]) |
    /// | `cloths` (version 9) | `count: u64`, per body: `particles: u64`, positions / previous positions / velocities (`Vec3Fix` each) and inverse masses (`Fix128`), `triangles: u64` then `u64 × 3` each, `pinned: u64` then `u64` each, `pin_released: u64` then (`u64`, `Fix128`) each, `wind`, config (`iterations: u64`, `substeps: u64`, `gravity`, `damping`, `stretch_compliance`, `bend_compliance`, `sdf_friction`, `thickness`, `self_collision: u8`, `self_collision_distance`), flags (`u8`: bit 0 tether, bit 1 area constraint from version 11, bit 2 written particles from version 12), `stiffness`, `damping` when bit 0, area `compliance`, `rest_areas: u64` then `Fix128` each when bit 1, `count: u64` (at least 1) then ascending `index: u64` and `Vec3Fix` each when bit 2, `rest: u64` then `Vec3Fix` each, `grabs: u64` then per grab `id: u32`, `particle: u64`, `target`, `applied` × 2, then `last_dt`; after every cloth `next_grab_id: u32` |
    ///
    /// The version is raised for it because the reader rejects trailing
    /// bytes: a section appended to a version 2 blob could not be told apart
    /// from a corrupt one.
    #[must_use]
    pub fn snapshot_world(&self) -> Vec<u8> {
        let locks = self.axis_locks_in_use();
        let mut w = W(Vec::new());
        w.0.extend_from_slice(&Self::WORLD_SNAPSHOT_MAGIC);
        let with_moves = self.cloths.iter().any(|c| !c.pin_moves().is_empty());
        let with_writes = self.cloths.iter().any(|c| !c.pending_writes().is_empty());
        w.u16(if with_moves {
            Self::WORLD_SNAPSHOT_VERSION
        } else if with_writes {
            Self::WORLD_SNAPSHOT_VERSION_WITHOUT_MOVES
        } else {
            Self::WORLD_SNAPSHOT_VERSION_WITHOUT_WRITES
        });
        w.u16(0);
        w.u64(0); // payload length, patched below
        w.0.extend_from_slice(&PHYSICS_SEMANTICS_ID);
        w.0.extend_from_slice(&self.law_id(&PHYSICS_SEMANTICS_ID));

        w_config(&mut w, &self.config);

        w.usize(self.bodies.len());
        for b in &self.bodies {
            w_body(&mut w, b);
        }

        w.usize(self.distance_constraints.len());
        for c in &self.distance_constraints {
            w.usize(c.body_a);
            w.usize(c.body_b);
            w.vec3(c.local_anchor_a);
            w.vec3(c.local_anchor_b);
            w.fix(c.target_distance);
            w.fix(c.compliance);
            w.fix(c.cached_lambda);
        }

        w.usize(self.contact_constraints.len());
        for c in &self.contact_constraints {
            w.contact_body(c.body_a);
            w.contact_body(c.body_b);
            w_contact(&mut w, &c.contact);
            w.fix(c.friction);
            w.fix(c.restitution);
            w.fix(c.cached_lambda);
        }

        w.usize(self.sdf_colliders.len());
        for s in &self.sdf_colliders {
            w.vec3(s.position);
            w.quat(s.rotation);
            w.fix(s.scale);
            if s.body_index == crate::sdf_collider::SDF_STATIC {
                w.u8(SDF_STATIC_TAG);
            } else {
                w.u8(1);
                w.usize(s.body_index);
            }
            w.quat(s.inv_rotation);
            w.f32(s.scale_f32);
            w.f32(s.inv_scale_f32);
        }
        w.fix(self.sdf_collision_radius);

        w.usize(self.static_colliders.len());
        for c in &self.static_colliders {
            w_static_collider(&mut w, c);
        }

        w.usize(self.constraint_batches.len());
        for b in &self.constraint_batches {
            w.usize(b.distance_indices.len());
            for &i in &b.distance_indices {
                w.usize(i);
            }
            w.usize(b.contact_indices.len());
            for &i in &b.contact_indices {
                w.usize(i);
            }
        }
        w.bool(self.batches_dirty);
        w.usize(self.batch_static_bodies.len());
        for &s in &self.batch_static_bodies {
            w.bool(s);
        }

        w_contact_cache(&mut w, &self.contact_cache);
        w_material_table(&mut w, &self.material_table);
        w.usize(self.body_materials.len());
        for &m in &self.body_materials {
            w.u16(m);
        }

        // Callbacks are code: only their count is recorded.
        #[cfg(feature = "std")]
        {
            w.usize(self.pre_solve_hooks.len());
            w.usize(self.contact_modifiers.len());
        }
        #[cfg(not(feature = "std"))]
        {
            w.usize(0);
            w.usize(0);
        }
        #[cfg(feature = "gpu-solver-bridge")]
        w.usize(usize::from(self.gpu_solver_bridge.is_some()));
        #[cfg(not(feature = "gpu-solver-bridge"))]
        w.usize(0);

        w.usize(self.joints.len());
        for j in &self.joints {
            w_joint(&mut w, j);
        }

        w.usize(self.force_fields.len());
        for f in &self.force_fields {
            w_force_field(&mut w, f);
        }

        w_events(&mut w, &self.events);

        w.fix(self.islands.config.linear_threshold);
        w.fix(self.islands.config.angular_threshold);
        w.fix(self.islands.config.time_to_sleep);
        w.usize(self.islands.sleep_data.len());
        for sd in &self.islands.sleep_data {
            w.u8(match sd.state {
                SleepState::Awake => 0,
                SleepState::Sleeping => 1,
            });
            w.fix(sd.idle_time);
        }
        w_orbits(&mut w, &self.islands.orbits);

        w.usize(self.body_collision_radii.len());
        for &r in &self.body_collision_radii {
            w.opt_fix(r);
        }

        w.u8(match self.broadphase {
            Broadphase::Bvh => 0,
            Broadphase::DynamicTree => 1,
            Broadphase::Hybrid => 2,
        });
        w_tree(&mut w, &self.broadphase_tree);
        w.usize(self.broadphase_proxies.len());
        for &p in &self.broadphase_proxies {
            match p {
                Some(id) => {
                    w.u8(1);
                    w.u32(id);
                }
                None => w.u8(0),
            }
        }

        w.usize(self.body_colliders.len());
        for c in &self.body_colliders {
            w_body_collider(&mut w, c.as_ref());
        }

        w.usize(self.body_filters.len());
        for f in &self.body_filters {
            w.u32(f.layer);
            w.u32(f.mask);
            w.u32(f.group);
        }

        w.bool(self.overflow_detected);

        #[cfg(feature = "std")]
        {
            let cache = &self.tgs_impulse_cache;
            let mut entries: Vec<_> = cache.entries.iter().map(|(&k, &v)| (k, v)).collect();
            entries.sort_unstable_by_key(|e| e.0);
            w.usize(entries.len());
            for (id, imp) in entries {
                w.u64(id);
                w.fix(imp.normal);
                w.fix(imp.tangent1);
                w.fix(imp.tangent2);
            }
            w.u64(cache.hits);
            w.u64(cache.misses);
        }
        #[cfg(not(feature = "std"))]
        {
            w.usize(0);
            w.u64(0);
            w.u64(0);
        }

        #[cfg(feature = "std")]
        let participants = {
            let mut out = Vec::new();
            self.write_participants(&mut out);
            out
        };
        #[cfg(not(feature = "std"))]
        let participants: Vec<(u32, Vec<u8>)> = Vec::new();
        w.usize(participants.len());
        for (kind, payload) in &participants {
            w.u32(*kind);
            w.usize(payload.len());
            w.0.extend_from_slice(payload);
        }
        w_fault(&mut w, self.fault());
        self.fields().write_values(&mut w.0);
        w.bool(self.ccd.is_enabled());
        w.fix(self.ccd.motion_threshold());
        // version 8 always carries the section: a count of 0 is a world without locks
        let locks = locks.unwrap_or_default();
        w.usize(locks.len());
        for l in &locks {
            w.u8(l.bits());
        }
        w.usize(self.cloths.len());
        for c in &self.cloths {
            w_cloth(&mut w, c);
        }
        w.u32(self.next_grab_id);
        // Version 10's section, then its length: an older form is the blob
        // without it.
        // Only the values an older reader would not assume are listed: a
        // contact's point number (0 assumed) and compliance (the default
        // pair's assumed), a material's contact compliance (the default).
        let mut t = W(Vec::new());
        let default_pair = crate::material::DEFAULT_CONTACT_COMPLIANCE
            + crate::material::DEFAULT_CONTACT_COMPLIANCE;
        let contacts: Vec<(usize, &ContactConstraint)> = self
            .contact_constraints
            .iter()
            .enumerate()
            .filter(|(_, c)| c.feature != 0 || c.compliance != default_pair)
            .collect();
        t.usize(contacts.len());
        for (k, c) in contacts {
            t.usize(k);
            t.u32(c.feature);
            t.fix(c.compliance);
        }
        let materials: Vec<&crate::material::PhysicsMaterial> = self
            .material_table
            .materials
            .iter()
            .filter(|m| m.contact_compliance != crate::material::DEFAULT_CONTACT_COMPLIANCE)
            .collect();
        t.usize(materials.len());
        for m in materials {
            t.u16(m.id);
            t.fix(m.contact_compliance);
        }
        for set in [&self.static_touch, &self.sdf_touch, &self.body_touch] {
            t.usize(set.len());
            for &(x, y, f) in set.iter() {
                t.usize(x);
                t.usize(y);
                t.u32(f);
            }
        }
        // flags: bit 0 speculative contacts off; bit 1 the bodies moved from
        // outside the step since the last substep follow, each with the pose
        // the dynamics left it at (`substep_end_poses`); bit 2 the joints added
        // or changed from outside the step since the last substep follow
        // (`substep_end_joints`); no other bit is set
        let displaced: Vec<usize> = (0..self.bodies.len())
            .filter(|&i| self.displaced_since_substep(i))
            .collect();
        let unsettled: Vec<usize> = (0..self.joints.len())
            .filter(|&k| self.joint_changed_since_substep(k))
            .collect();
        t.u8(u8::from(!self.config.speculative_contacts)
            | if displaced.is_empty() { 0 } else { 2 }
            | if unsettled.is_empty() { 0 } else { 4 });
        if !displaced.is_empty() {
            t.usize(displaced.len());
            for i in displaced {
                if let Some(Some((p, q))) = self.substep_end_poses.get(i).copied() {
                    t.usize(i);
                    t.vec3(p);
                    t.quat(q);
                }
            }
        }
        if !unsettled.is_empty() {
            t.usize(unsettled.len());
            for k in unsettled {
                t.usize(k);
            }
        }
        let section = t.0.len();
        w.0.extend_from_slice(&t.0);
        w.usize(section);

        let mut data = w.0;
        let payload_len = (data.len() - HEADER_LEN_V4) as u64;
        data[8..16].copy_from_slice(&payload_len.to_le_bytes());
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        fnv1a_fold(&mut hash, &data);
        data.extend_from_slice(&hash.to_le_bytes());
        data
    }

    /// Domain separation of [`Self::state_digest`]: 32 fixed bytes, the SHA-256 of
    /// the text `alice-physics/state-digest/v1` computed once. The bytes, not the text,
    /// are in the binary, so a build that must not carry the engine's name can keep
    /// this constant unchanged and still compute the same digests.
    pub const STATE_DIGEST_DOMAIN: [u8; 32] = [
        0x32, 0x6a, 0xa2, 0xe0, 0xcf, 0x7a, 0xeb, 0x00, 0x8a, 0x8c, 0x0b, 0x14, 0xb7, 0x26, 0x2a,
        0x61, 0x91, 0xfb, 0x4d, 0x1e, 0x1f, 0xdb, 0xe4, 0x56, 0x27, 0x36, 0xb9, 0xf3, 0x0f, 0x83,
        0x85, 0x0e,
    ];

    /// SHA-256 of [`Self::snapshot_world`]: one value that two runs agree on
    /// exactly when their worlds are in the same state under the same rules,
    /// for a replay or a shared solution to be checked by its result.
    ///
    /// The input is the 32 bytes of [`Self::STATE_DIGEST_DOMAIN`] followed by the
    /// snapshot bytes: `SHA-256(STATE_DIGEST_DOMAIN ‖ snapshot_world())`, which an
    /// independent implementation recomputes with any SHA-256. The snapshot's header
    /// holds [`crate::PHYSICS_SEMANTICS_ID`] and [`Self::law_id`], so the digest
    /// also names the arithmetic and the rules. It covers what the snapshot covers
    /// (see the field table there): not SDF field code, joint motors, contact hooks
    /// or participants' code, none of which is data.
    ///
    /// The order bodies, joints and colliders were added in is part of the state:
    /// their indices are the ids the caller holds, and the step visits them in that
    /// order, so the same scene added in another order has another digest.
    #[must_use]
    pub fn state_digest(&self) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(Self::STATE_DIGEST_DOMAIN);
        h.update(self.snapshot_world());
        h.finalize().into()
    }

    /// Build a new world from a [`Self::snapshot_world`] blob.
    ///
    /// The new world holds no SDF fields, hooks, contact modifiers or GPU
    /// bridge, so a snapshot taken with any of those is rejected
    /// ([`WorldSnapshotError::SdfFieldCountMismatch`] /
    /// [`WorldSnapshotError::CallbackCountMismatch`]); use
    /// [`Self::restore_world`] on a world that holds them instead.
    ///
    /// Rotations are restored as stored, as in [`Self::restore_world`].
    ///
    /// A version 1 to 3 blob carries no identifiers and is refused with
    /// [`WorldSnapshotError::Unpinned`], as by [`Self::restore_world`]: read it
    /// into a world with [`Self::restore_world_checked`] and
    /// [`LegacyPolicy::AcceptUnpinned`].
    ///
    /// # Errors
    ///
    /// See [`WorldSnapshotError`] for which input gives which error.
    pub fn from_world_snapshot(data: &[u8]) -> Result<Self, WorldSnapshotError> {
        let mut world = Self::new(SolverConfig::default());
        world.restore_world(data)?;
        Ok(world)
    }

    /// Replace this world's state with a [`Self::snapshot_world`] blob.
    ///
    /// Everything in the blob replaces the current state, including the
    /// [`SolverConfig`] and the body population. What is not data stays:
    /// the SDF fields of `self.sdf_colliders` (paired with the blob's poses in
    /// order), the pre-solve hooks, contact modifiers and the installed GPU
    /// bridge; their counts must equal the snapshot's.
    ///
    /// Body and SDF collider rotations are restored as stored and brought to
    /// unit length by the next step, so a non-unit rotation in `data` scales
    /// what it rotates by `|q|^2` in the queries made before that step (see
    /// [`RigidBody::rotation`]). The next step also rebuilds each collider's
    /// cached inverse rotation and scale from its restored fields
    /// ([`crate::sdf_collider::SdfCollider::update_cache`]).
    ///
    /// # Errors
    ///
    /// See [`WorldSnapshotError`] for which input gives which error. On error `self` is unchanged.
    ///
    /// A version 1 to 3 blob carries no identifiers and is refused with
    /// [`WorldSnapshotError::Unpinned`] (no reader takes it without saying so,
    /// ALICE-Law G8): read it with [`Self::restore_world_checked`] and
    /// [`LegacyPolicy::AcceptUnpinned`].
    ///
    /// The header's `semantics_id` covers this crate's arithmetic. A
    /// participant's payload written under another arithmetic is refused only
    /// when that participant's [`crate::world_participant::Participant::check_state`] compares its
    /// declared identifier ([`crate::world_participant::Participant::semantics_id`]); the default
    /// declares none.
    pub fn restore_world(&mut self, data: &[u8]) -> Result<(), WorldSnapshotError> {
        self.restore_world_checked(data, None, LegacyPolicy::RequirePinned)
            .map(|_| ())
    }

    /// [`Self::restore_world`], also comparing the blob's rule identifier
    /// with `expected_law_id` and reporting what could be verified.
    ///
    /// | blob | `expected_law_id` | result |
    /// |---|---|---|
    /// | version 4, header `semantics_id` is neither [`crate::PHYSICS_SEMANTICS_ID`] nor in [`crate::PREVIOUS_PHYSICS_SEMANTICS_IDS`] | any | [`WorldSnapshotError::SemanticsMismatch`] |
    /// | version 4 | `Some(id)`, header `law_id == id` | [`LawCheck::Verified`] |
    /// | version 4 | `Some(id)`, header `law_id != id` | [`WorldSnapshotError::LawIdMismatch`] |
    /// | version 4 | `None` | [`LawCheck::SemanticsVerified`] |
    /// | version 4, earlier `semantics_id` `s` | `Some(id)`, `id == self.law_id(&PHYSICS_SEMANTICS_ID)` and header `law_id == self.law_id(&s)` | [`LawCheck::VerifiedUnderPrevious`] |
    /// | version 4, earlier `semantics_id` | `Some(id)`, otherwise | [`WorldSnapshotError::LawIdMismatch`] |
    /// | version 4, earlier `semantics_id` | `None` | [`LawCheck::SemanticsPrevious`] |
    /// | version 1 to 3, [`LegacyPolicy::AcceptUnpinned`] | any (not compared) | [`LawCheck::Unpinned`] |
    /// | version 1 to 3, [`LegacyPolicy::RequirePinned`] | any | [`WorldSnapshotError::Unpinned`] |
    ///
    /// `expected_law_id` is compared with the header as written, not with
    /// [`Self::law_id`] of the restored world (see the format notes on
    /// [`Self::snapshot_world`]). To accept only verified blobs, refuse
    /// anything but [`LawCheck::Verified`].
    ///
    /// # Intended use
    ///
    /// Pass the target world's own `self.law_id(&PHYSICS_SEMANTICS_ID)`,
    /// computed **before** the restore, as `expected_law_id`: the blob is then
    /// accepted only if it was written under the rule this world already
    /// runs. Passing the blob header's own `law_id` compares the blob with
    /// itself and always gives [`LawCheck::Verified`], which checks nothing.
    /// The target's participants are kept by the restore (they are code, not
    /// data), so a target whose participant has the same kind but another
    /// step rule is refused this way, while a plain [`Self::restore_world`]
    /// accepts it.
    ///
    /// [`LawCheck::Verified`] then means that the target was already built
    /// with the same rules as the blob before the restore. The restore
    /// overwrites the configuration, but the target's own `law_id` is taken
    /// before that and covers the whole configuration, so a target that
    /// differs only in configuration (gravity, materials, force fields, and
    /// so on) gets [`WorldSnapshotError::LawIdMismatch`]: the check is
    /// strict and never accepts a blob written under other rules.
    ///
    /// # Examples
    ///
    /// ```
    /// use alice_physics_core::{
    ///     Fix128, LawCheck, PhysicsConfig, PhysicsWorld, RigidBody, Vec3Fix,
    ///     WorldSnapshotError, PHYSICS_SEMANTICS_ID,
    /// };
    ///
    /// let mut world = PhysicsWorld::new(PhysicsConfig::default());
    /// world.add_body(RigidBody::new_dynamic(Vec3Fix::from_int(0, 5, 0), Fix128::ONE));
    /// let blob = world.snapshot_world();
    ///
    /// // A target running the same rule: its own law id, taken before the restore
    /// let mut same = PhysicsWorld::new(PhysicsConfig::default());
    /// let expected = same.law_id(&PHYSICS_SEMANTICS_ID);
    /// assert_eq!(same.restore_world_checked(&blob, Some(&expected), alice_physics_core::LegacyPolicy::RequirePinned), Ok(LawCheck::Verified));
    ///
    /// // A target running another rule refuses the blob and keeps its state
    /// let mut other = PhysicsWorld::new(PhysicsConfig {
    ///     gravity: Vec3Fix::from_int(0, -3, 0),
    ///     ..PhysicsConfig::default()
    /// });
    /// let expected = other.law_id(&PHYSICS_SEMANTICS_ID);
    /// let before = other.snapshot_world();
    /// assert!(matches!(
    ///     other.restore_world_checked(&blob, Some(&expected), alice_physics_core::LegacyPolicy::RequirePinned),
    ///     Err(WorldSnapshotError::LawIdMismatch { .. })
    /// ));
    /// assert_eq!(other.snapshot_world(), before);
    ///
    /// // Without an expected id only the stepping semantics is checked
    /// assert_eq!(other.restore_world_checked(&blob, None, alice_physics_core::LegacyPolicy::RequirePinned), Ok(LawCheck::SemanticsVerified));
    /// ```
    ///
    /// # Errors
    ///
    /// Every error of [`Self::restore_world`], and
    /// [`WorldSnapshotError::LawIdMismatch`]. On error `self` is unchanged.
    pub fn restore_world_checked(
        &mut self,
        data: &[u8],
        expected_law_id: Option<&[u8; 32]>,
        legacy: LegacyPolicy,
    ) -> Result<LawCheck, WorldSnapshotError> {
        self.restore_world_checked_with(data, expected_law_id, legacy, None)
    }

    /// [`Self::restore_world`] for a version 1 to 5 blob whose damping was a
    /// velocity retention per step: each retention `r` other than 1 becomes the
    /// rate `−ln(r) / step_dt` per second ([`SolverConfig::damping_rate`] and
    /// the bodies' rates), `step_dt` being the step the writer applied it per.
    /// A version 1 to 3 blob is read as [`LegacyPolicy::AcceptUnpinned`].
    ///
    /// The restored world damps by the same law as the run that wrote the blob
    /// (the same loss per second at that step), but stepping it does **not**
    /// continue that run bit for bit: the stepping semantics changed in the
    /// same release as the damping. The blob is a new starting state.
    ///
    /// # Errors
    ///
    /// As [`Self::restore_world_checked`], and
    /// [`WorldSnapshotError::InvalidValue`] (`"damping"`) for a non-positive
    /// `step_dt` or a stored retention not in `(0, 1]`.
    pub fn restore_world_legacy_damping(
        &mut self,
        data: &[u8],
        step_dt: Fix128,
    ) -> Result<LawCheck, WorldSnapshotError> {
        self.restore_world_checked_with(data, None, LegacyPolicy::AcceptUnpinned, Some(step_dt))
    }

    fn restore_world_checked_with(
        &mut self,
        data: &[u8],
        expected_law_id: Option<&[u8; 32]>,
        legacy: LegacyPolicy,
        legacy_step: Option<Fix128>,
    ) -> Result<LawCheck, WorldSnapshotError> {
        let d = decode(data, legacy_step)?;
        let check = law_check(d.ids, expected_law_id, |s| self.law_id(s))?;
        if check == LawCheck::Unpinned && legacy == LegacyPolicy::RequirePinned {
            return Err(WorldSnapshotError::Unpinned);
        }
        self.check_attachable(&d)?;
        self.check_participants(&d.participants)?;
        self.fields()
            .check_values(&d.fields)
            .map_err(WorldSnapshotError::FieldState)?;
        self.install(d);
        Ok(check)
    }

    /// The `(semantics_id, law_id)` in the header of a version 4
    /// [`Self::snapshot_world`] blob, or `None` for a version 1 to 3 blob
    /// (which carries no identifiers).
    ///
    /// The blob gets the structural checks of [`Self::restore_world`] (length,
    /// magic, version, reserved bytes, payload length, checksum), but the
    /// identifiers are not judged: a blob written under another stepping
    /// semantics, which a restore refuses with
    /// [`WorldSnapshotError::SemanticsMismatch`], still gives its
    /// identifiers here. After [`Self::restore_world_checked`] reports
    /// [`LawCheck::VerifiedUnderPrevious`] or [`LawCheck::SemanticsPrevious`],
    /// this names the earlier identifier the blob was written under.
    ///
    /// # Errors
    ///
    /// The structural errors of [`Self::restore_world`]: [`WorldSnapshotError::Truncated`],
    /// [`WorldSnapshotError::BadMagic`], [`WorldSnapshotError::UnsupportedVersion`],
    /// [`WorldSnapshotError::ReservedNotZero`], [`WorldSnapshotError::TrailingBytes`]
    /// and [`WorldSnapshotError::ChecksumMismatch`].
    pub fn world_snapshot_ids(data: &[u8]) -> Result<Option<SnapshotIds>, WorldSnapshotError> {
        decode_header(data).map(|(_, _, _, ids)| ids)
    }

    fn check_attachable(&self, d: &Decoded) -> Res<()> {
        if d.sdf_poses.len() != self.sdf_colliders.len() {
            return Err(WorldSnapshotError::SdfFieldCountMismatch {
                snapshot: d.sdf_poses.len(),
                world: self.sdf_colliders.len(),
            });
        }
        #[cfg(feature = "std")]
        let (hooks, modifiers) = (self.pre_solve_hooks.len(), self.contact_modifiers.len());
        #[cfg(not(feature = "std"))]
        let (hooks, modifiers) = (0usize, 0usize);
        #[cfg(feature = "gpu-solver-bridge")]
        let bridge = usize::from(self.gpu_solver_bridge.is_some());
        #[cfg(not(feature = "gpu-solver-bridge"))]
        let bridge = 0usize;
        for (section, snapshot, world) in [
            ("pre_solve_hooks", d.pre_solve_hooks, hooks),
            ("contact_modifiers", d.contact_modifiers, modifiers),
            ("gpu_solver_bridge", d.gpu_solver_bridge, bridge),
        ] {
            if snapshot != world {
                return Err(WorldSnapshotError::CallbackCountMismatch {
                    section,
                    snapshot,
                    world,
                });
            }
        }
        Ok(())
    }

    fn install(&mut self, d: Decoded) {
        self.config = d.config;
        self.bodies = d.bodies;
        self.distance_constraints = d.distance_constraints;
        self.contact_constraints = d.contact_constraints;
        for (s, p) in self.sdf_colliders.iter_mut().zip(d.sdf_poses) {
            s.position = p.0;
            s.rotation = p.1;
            s.scale = p.2;
            s.body_index = p.3;
            s.inv_rotation = p.4;
            s.scale_f32 = p.5;
            s.inv_scale_f32 = p.6;
        }
        self.sdf_collision_radius = d.sdf_collision_radius;
        self.static_colliders = d.static_colliders;
        self.constraint_batches = d.constraint_batches;
        self.batches_dirty = d.batches_dirty;
        self.batch_static_bodies = d.batch_static_bodies;
        self.contact_cache = d.contact_cache;
        self.material_table = d.material_table;
        self.body_materials = d.body_materials;
        self.joints = d.joints;
        self.force_fields = d.force_fields;
        self.events = d.events;

        // Rebuilt: the union-find, as at the start of every `step`.
        let mut islands = IslandManager::new(d.sleep_data.len(), d.sleep_config);
        for j in &self.joints {
            let (a, b) = j.bodies();
            if a < d.sleep_data.len() && b < d.sleep_data.len() {
                islands.union(a, b);
            }
        }
        islands.sleep_data = d.sleep_data;
        islands.orbits = d.orbits;
        self.islands = islands;

        self.body_collision_radii = d.body_collision_radii;
        self.broadphase = d.broadphase;
        self.broadphase_tree = d.broadphase_tree;
        self.broadphase_proxies = d.broadphase_proxies;
        self.broadphase_hybrid = crate::bvh::BroadphaseHybrid::new();
        self.body_colliders = d.body_colliders;
        self.body_filters = d.body_filters;
        self.overflow_detected = d.overflow_detected;
        // the tree of parked bodies is not in the snapshot: re-park on the next
        // step so the pairs it holds are examined for the flag again
        self.park_generation = self.park_generation.wrapping_add(1);
        self.kinematic_substeps_left = 0;

        #[cfg(feature = "std")]
        {
            let (entries, hits, misses) = d.tgs_cache;
            let mut cache = crate::solver_tgs::ImpulseCache::new();
            for (id, [n, t1, t2]) in entries {
                cache.entries.insert(
                    id,
                    crate::solver_tgs::CachedImpulse {
                        normal: n,
                        tangent1: t1,
                        tangent2: t2,
                    },
                );
            }
            // Rebuilt: the live set is empty between steps (`sweep` clears it).
            cache.hits = hits;
            cache.misses = misses;
            self.tgs_impulse_cache = cache;
        }
        #[cfg(not(feature = "std"))]
        let _ = d.tgs_cache; // the TGS backend falls back to XPBD without std

        // Checked by `restore_world` before anything was installed.
        self.read_participants(&d.participants);
        self.set_fault(d.fault);
        self.fields_mut().read_values(&d.fields);
        self.ccd = d.ccd;
        if self.ccd.is_enabled() {
            self.ccd_sweep = Some(Self::ccd_sweep);
        }
        self.set_axis_locks(d.axis_locks);
        self.cloths = d.cloths;
        self.next_grab_id = d.next_grab_id;
        let [static_touch, sdf_touch, body_touch] = d.touches;
        self.static_touch = static_touch;
        self.sdf_touch = sdf_touch;
        self.body_touch = body_touch;
        self.config.speculative_contacts = d.speculative_contacts;
        // every body was left by the dynamics where it is now, except the ones
        // the snapshot names as moved since (none before version 10)
        self.record_substep_end_poses();
        for (i, p, q) in d.displaced {
            self.substep_end_poses[i] = Some((p, q));
        }
        // every joint was left by the dynamics as it is now, except the ones the
        // snapshot names as added or changed since
        for k in d.unsettled_joints {
            self.substep_end_joints[k] = None;
        }
    }
}

fn w_cloth(w: &mut W, c: &crate::cloth::Cloth) {
    // the section is [`crate::cloth::Cloth::write_state`], the bytes the cloth's own
    // digest hashes, so a cloth's digest and its section in the world's digest agree
    c.write_state(&mut w.0);
}

fn r_cloth(r: &mut R<'_>, version: u16) -> Res<crate::cloth::Cloth> {
    use crate::cloth::{Cloth, ClothConfig, Grab, GrabId};
    const S: &str = "cloths";
    let bad = || WorldSnapshotError::InvalidValue { section: S };
    let n = r.len(S, 48 * 3 + 16)?;
    let mut positions = Vec::with_capacity(n);
    for _ in 0..n {
        positions.push(r.vec3()?);
    }
    let mut prev = Vec::with_capacity(n);
    for _ in 0..n {
        prev.push(r.vec3()?);
    }
    let mut velocities = Vec::with_capacity(n);
    for _ in 0..n {
        velocities.push(r.vec3()?);
    }
    let mut inv_masses = Vec::with_capacity(n);
    for _ in 0..n {
        inv_masses.push(r.fix()?);
    }
    let t = r.len(S, 24)?;
    let mut triangles = Vec::with_capacity(t);
    for _ in 0..t {
        let mut tri = [0usize; 3];
        for k in &mut tri {
            *k = r.usize(S)?;
            if *k >= n {
                return Err(bad());
            }
        }
        triangles.push(tri);
    }
    let k = r.len(S, 8)?;
    let mut pinned = Vec::with_capacity(k);
    for _ in 0..k {
        let i = r.usize(S)?;
        if i >= n {
            return Err(bad());
        }
        pinned.push(i);
    }
    let k = r.len(S, 24)?;
    let mut released = Vec::with_capacity(k);
    for _ in 0..k {
        let i = r.usize(S)?;
        if i >= n {
            return Err(bad());
        }
        released.push((i, r.fix()?));
    }
    let wind = r.vec3()?;
    let config = ClothConfig {
        iterations: r.usize(S)?,
        substeps: r.usize(S)?,
        gravity: r.vec3()?,
        damping: r.fix()?,
        stretch_compliance: r.fix()?,
        bend_compliance: r.fix()?,
        sdf_friction: r.fix()?,
        thickness: r.fix()?,
        self_collision: r.bool(S)?,
        self_collision_distance: r.fix()?,
    };
    // bit 0: rest tether; bit 1: triangle area constraint (version 11; a version 9 or
    // 10 blob has no area constraint, and its byte is the tether's bool)
    let flags = r.u8()?;
    // bit 2: particles written between steps (version 12); bit 3: `move_pin` targets
    // (version 13)
    let known = if version >= 13 {
        0b1111
    } else if version >= 12 {
        0b111
    } else if version >= 11 {
        0b11
    } else {
        0b01
    };
    if flags & !known != 0 {
        return Err(bad());
    }
    let tether = if flags & 1 != 0 {
        Some((r.fix()?, r.fix()?))
    } else {
        None
    };
    let area = if flags & 0b10 != 0 {
        let compliance = r.fix()?;
        let m = r.len(S, 16)?;
        let mut rest_areas = Vec::with_capacity(m);
        for _ in 0..m {
            rest_areas.push(r.fix()?);
        }
        Some((compliance, rest_areas))
    } else {
        None
    };
    let mut pending = Vec::new();
    if flags & 0b100 != 0 {
        let m = r.len(S, 8 + 48)?;
        if m == 0 {
            return Err(bad());
        }
        for _ in 0..m {
            let i = r.usize(S)?;
            if i >= n || pending.last().is_some_and(|&(l, _)| i <= l) {
                return Err(bad());
            }
            pending.push((i, r.vec3()?));
        }
    }
    // in range and ascending; any other content is a state the API can reach (a pinned
    // particle written again, or unpinned, after `move_pin`) and is kept as is
    let mut moves: Vec<(usize, Vec3Fix)> = Vec::new();
    if flags & 0b1000 != 0 {
        let m = r.len(S, 8 + 48)?;
        if m == 0 {
            return Err(bad());
        }
        for _ in 0..m {
            let i = r.usize(S)?;
            if i >= n || moves.last().is_some_and(|&(l, _)| i <= l) {
                return Err(bad());
            }
            moves.push((i, r.vec3()?));
        }
    }
    let rn = r.len(S, 48)?;
    if rn != n {
        return Err(bad());
    }
    let mut rest = Vec::with_capacity(n);
    for _ in 0..n {
        rest.push(r.vec3()?);
    }
    let g = r.len(S, 4 + 8 + 48 * 3)?;
    let mut grabs = Vec::with_capacity(g);
    for _ in 0..g {
        let id = GrabId(r.u32()?);
        let particle = r.usize(S)?;
        if particle >= n {
            return Err(bad());
        }
        grabs.push(Grab {
            id,
            particle,
            target: r.vec3()?,
            applied: [r.vec3()?, r.vec3()?],
        });
    }
    let last_dt = r.fix()?;
    // the constraints are measured on the rest shape, as at creation
    let mut cloth = Cloth::from_mesh(rest.clone(), triangles, Fix128::ZERO);
    cloth.positions = positions;
    cloth.prev_positions = prev;
    cloth.velocities = velocities;
    cloth.inv_masses = inv_masses;
    cloth.pinned = pinned;
    cloth.set_pin_released(released);
    cloth.wind = wind;
    cloth.config = config;
    cloth.set_rest_positions(&rest).map_err(|_| bad())?;
    if let Some((k, d)) = tether {
        cloth.set_rest_tether(k, d);
    }
    if let Some((compliance, rest_areas)) = area {
        cloth
            .restore_area_constraint(compliance, rest_areas)
            .map_err(|()| bad())?;
    }
    // the exact sleep is on, as for a body just added (it changes no bit)
    cloth.set_sleep(true);
    cloth.set_grab_state(grabs, last_dt);
    cloth.restore_pending_writes(&pending);
    cloth.restore_pin_moves(moves);
    Ok(cloth)
}

/// What a decoded blob's header identifiers verify against `expected`.
///
/// `law` is the target's [`PhysicsWorld::law_id`] (taken before the
/// restore). It is used only for a blob written under an identifier of
/// [`PREVIOUS_PHYSICS_SEMANTICS_IDS`] (`decode` has already refused any
/// other one): its header `law_id` was hashed with that earlier identifier,
/// so `expected` (an identifier under [`PHYSICS_SEMANTICS_ID`]) is checked
/// to be the target's own, and the header against the target's identifier
/// under the earlier semantics.
fn law_check(
    ids: Option<([u8; 32], [u8; 32])>,
    expected: Option<&[u8; 32]>,
    law: impl Fn(&[u8; 32]) -> [u8; 32],
) -> Res<LawCheck> {
    let Some((semantics_id, stored)) = ids else {
        return Ok(LawCheck::Unpinned);
    };
    if semantics_id == PHYSICS_SEMANTICS_ID {
        return match expected {
            None => Ok(LawCheck::SemanticsVerified),
            Some(e) if *e == stored => Ok(LawCheck::Verified),
            Some(e) => Err(WorldSnapshotError::LawIdMismatch {
                stored,
                expected: *e,
            }),
        };
    }
    let Some(e) = expected else {
        return Ok(LawCheck::SemanticsPrevious);
    };
    if *e != law(&PHYSICS_SEMANTICS_ID) {
        return Err(WorldSnapshotError::LawIdMismatch {
            stored,
            expected: *e,
        });
    }
    let under_previous = law(&semantics_id);
    if stored != under_previous {
        return Err(WorldSnapshotError::LawIdMismatch {
            stored,
            expected: under_previous,
        });
    }
    Ok(LawCheck::VerifiedUnderPrevious)
}

/// The structural checks of a blob (length, magic, version, reserved bytes,
/// payload length, checksum) and its header: `(version, header length, end of
/// the body, (semantics_id, law_id) for version 4)`. The identifiers are read,
/// not judged; [`decode`] checks the semantics.
fn decode_header(data: &[u8]) -> Res<(u16, usize, usize, Option<SnapshotIds>)> {
    if data.len() < HEADER_LEN + CHECKSUM_LEN {
        return Err(WorldSnapshotError::Truncated);
    }
    if data[0..4] != PhysicsWorld::WORLD_SNAPSHOT_MAGIC {
        return Err(WorldSnapshotError::BadMagic);
    }
    let version = u16::from_le_bytes([data[4], data[5]]);
    if !(1..=PhysicsWorld::WORLD_SNAPSHOT_VERSION).contains(&version) {
        return Err(WorldSnapshotError::UnsupportedVersion {
            found: version,
            supported: PhysicsWorld::WORLD_SNAPSHOT_VERSION,
        });
    }
    if data[6] != 0 || data[7] != 0 {
        return Err(WorldSnapshotError::ReservedNotZero);
    }
    let header = header_len(version);
    if data.len() < header + CHECKSUM_LEN {
        return Err(WorldSnapshotError::Truncated);
    }
    let mut len_bytes = [0u8; 8];
    len_bytes.copy_from_slice(&data[8..16]);
    let payload_len = u64::from_le_bytes(len_bytes);
    let available = (data.len() - header - CHECKSUM_LEN) as u64;
    if payload_len > available {
        return Err(WorldSnapshotError::Truncated);
    }
    if payload_len < available {
        return Err(WorldSnapshotError::TrailingBytes {
            extra: (available - payload_len) as usize,
        });
    }
    let body_end = data.len() - CHECKSUM_LEN;
    let mut stored = [0u8; 8];
    stored.copy_from_slice(&data[body_end..]);
    let stored = u64::from_le_bytes(stored);
    let mut computed: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1a_fold(&mut computed, &data[..body_end]);
    if stored != computed {
        return Err(WorldSnapshotError::ChecksumMismatch { stored, computed });
    }
    let ids = if version >= 4 {
        let mut semantics_id = [0u8; 32];
        semantics_id.copy_from_slice(&data[SEMANTICS_ID_AT..SEMANTICS_ID_AT + 32]);
        let mut law_id = [0u8; 32];
        law_id.copy_from_slice(&data[LAW_ID_AT..LAW_ID_AT + 32]);
        Some((semantics_id, law_id))
    } else {
        None
    };
    Ok((version, header, body_end, ids))
}

fn decode(data: &[u8], legacy_step: Option<Fix128>) -> Res<Decoded> {
    let (version, header, body_end, ids) = decode_header(data)?;
    if let Some((semantics_id, _)) = ids {
        if semantics_id != PHYSICS_SEMANTICS_ID
            && !PREVIOUS_PHYSICS_SEMANTICS_IDS.contains(&semantics_id)
        {
            return Err(WorldSnapshotError::SemanticsMismatch {
                stored: semantics_id,
                expected: PHYSICS_SEMANTICS_ID,
            });
        }
    }

    let mut r = R {
        data: &data[..body_end],
        pos: header,
    };
    let mut d = decode_payload(&mut r, version, legacy_step)?;
    d.ids = ids;
    if r.pos != body_end {
        return Err(WorldSnapshotError::TrailingBytes {
            extra: body_end - r.pos,
        });
    }
    validate(&d)?;
    Ok(d)
}

fn decode_payload(r: &mut R<'_>, version: u16, legacy_step: Option<Fix128>) -> Res<Decoded> {
    let config = r_config(r, version, legacy_step)?;

    let n = r.len("bodies", 1)?;
    let mut bodies = Vec::with_capacity(n);
    for _ in 0..n {
        bodies.push(r_body(r, version, legacy_step)?);
    }

    let n = r.len("distance_constraints", 160)?;
    let mut distance_constraints = Vec::with_capacity(n);
    for _ in 0..n {
        const S: &str = "distance_constraints";
        distance_constraints.push(DistanceConstraint {
            body_a: r.usize(S)?,
            body_b: r.usize(S)?,
            local_anchor_a: r.vec3()?,
            local_anchor_b: r.vec3()?,
            target_distance: r.fix()?,
            compliance: r.fix()?,
            cached_lambda: r.fix()?,
        });
    }

    let n = r.len("contact_constraints", 208)?;
    let mut contact_constraints = Vec::with_capacity(n);
    for _ in 0..n {
        const S: &str = "contact_constraints";
        contact_constraints.push(ContactConstraint {
            body_a: r.contact_body(S, version)?,
            body_b: r.contact_body(S, version)?,
            contact: r_contact(r)?,
            friction: r.fix()?,
            restitution: r.fix()?,
            cached_lambda: r.fix()?,
            // version 10 gives both in its section (`r_v10_section`)
            feature: 0,
            compliance: crate::material::DEFAULT_CONTACT_COMPLIANCE
                + crate::material::DEFAULT_CONTACT_COMPLIANCE,
        });
    }

    let n = r.len("sdf_colliders", 193)?;
    let mut sdf_poses = Vec::with_capacity(n);
    for _ in 0..n {
        const S: &str = "sdf_colliders";
        let position = r.vec3()?;
        let rotation = r.quat()?;
        let scale = r.fix()?;
        let body_index = match r.u8()? {
            SDF_STATIC_TAG => crate::sdf_collider::SDF_STATIC,
            1 => r.usize(S)?,
            _ => return Err(invalid(S)),
        };
        let inv_rotation = r.quat()?;
        let scale_f32 = r.f32()?;
        let inv_scale_f32 = r.f32()?;
        sdf_poses.push((
            position,
            rotation,
            scale,
            body_index,
            inv_rotation,
            scale_f32,
            inv_scale_f32,
        ));
    }
    let sdf_collision_radius = r.fix()?;

    let n = r.len("static_colliders", 1)?;
    let mut static_colliders = Vec::with_capacity(n);
    for _ in 0..n {
        static_colliders.push(r_static_collider(r)?);
    }

    let n = r.len("constraint_batches", 16)?;
    let mut constraint_batches = Vec::with_capacity(n);
    for _ in 0..n {
        const S: &str = "constraint_batches";
        let k = r.len(S, 8)?;
        let mut distance_indices = Vec::with_capacity(k);
        for _ in 0..k {
            distance_indices.push(r.usize(S)?);
        }
        let k = r.len(S, 8)?;
        let mut contact_indices = Vec::with_capacity(k);
        for _ in 0..k {
            contact_indices.push(r.usize(S)?);
        }
        constraint_batches.push(ConstraintBatch {
            distance_indices,
            contact_indices,
        });
    }
    let batches_dirty = r.bool("constraint_batches")?;
    let n = r.len("batch_static_bodies", 1)?;
    let mut batch_static_bodies = Vec::with_capacity(n);
    for _ in 0..n {
        batch_static_bodies.push(r.bool("batch_static_bodies")?);
    }

    let contact_cache = r_contact_cache(r)?;
    let mut material_table = r_material_table(r)?;
    let n = r.len("body_materials", 2)?;
    let mut body_materials = Vec::with_capacity(n);
    for _ in 0..n {
        body_materials.push(r.u16()?);
    }

    let pre_solve_hooks = r.usize("pre_solve_hooks")?;
    let contact_modifiers = r.usize("contact_modifiers")?;
    let gpu_solver_bridge = r.usize("gpu_solver_bridge")?;

    let n = r.len("joints", 1)?;
    let mut joints = Vec::with_capacity(n);
    for _ in 0..n {
        joints.push(r_joint(r)?);
    }

    let n = r.len("force_fields", 1)?;
    let mut force_fields = Vec::with_capacity(n);
    for _ in 0..n {
        force_fields.push(r_force_field(r)?);
    }
    // every magnet naming one material carries a copy of its magnetic properties: two different
    // copies were not written by `snapshot_world` of a world built through its API
    if !crate::force::induced_dipole_fields_agree(&force_fields) {
        return Err(invalid("force_fields"));
    }

    let events = r_events(r)?;

    let (linear_threshold, angular_threshold) = (r.fix()?, r.fix()?);
    // version 8 holds the sleep rule and the idle counts as time; before it they
    // were step counts, which become time only with the step they were counted per
    let time_to_sleep = if version >= 8 {
        r.fix()?
    } else {
        let frames_to_sleep = r.u32()?;
        match legacy_step {
            Some(step) if step > Fix128::ZERO => {
                Fix128::from_int(i64::from(frames_to_sleep)) * step
            }
            Some(_) => return Err(invalid("islands")),
            None => return Err(WorldSnapshotError::LegacySleepFramesNeedsStep { frames_to_sleep }),
        }
    };
    let sleep_config = SleepConfig {
        linear_threshold,
        angular_threshold,
        time_to_sleep,
    };
    let n = r.len("islands", if version >= 8 { 17 } else { 5 })?;
    let mut sleep_data = Vec::with_capacity(n);
    for _ in 0..n {
        let state = match r.u8()? {
            0 => SleepState::Awake,
            1 => SleepState::Sleeping,
            _ => return Err(invalid("islands")),
        };
        let idle_time = if version >= 8 {
            r.fix()?
        } else {
            // the step is known here (the rule above returned otherwise)
            let step = legacy_step.unwrap_or(Fix128::ZERO);
            Fix128::from_int(i64::from(r.u32()?)) * step
        };
        sleep_data.push(SleepData { state, idle_time });
    }
    let orbits = if version >= 8 {
        r_orbits(r, sleep_data.len())?
    } else {
        Vec::new()
    };

    let n = r.len("body_collision_radii", 1)?;
    let mut body_collision_radii = Vec::with_capacity(n);
    for _ in 0..n {
        body_collision_radii.push(r.opt_fix("body_collision_radii")?);
    }

    let broadphase = match r.u8()? {
        0 => Broadphase::Bvh,
        1 => Broadphase::DynamicTree,
        2 => Broadphase::Hybrid,
        _ => return Err(invalid("broadphase")),
    };
    let broadphase_tree = r_tree(r)?;
    let n = r.len("broadphase_proxies", 1)?;
    let mut broadphase_proxies = Vec::with_capacity(n);
    for _ in 0..n {
        broadphase_proxies.push(if r.bool("broadphase_proxies")? {
            Some(r.u32()?)
        } else {
            None
        });
    }

    let n = r.len("body_colliders", 1)?;
    let mut body_colliders = Vec::with_capacity(n);
    for _ in 0..n {
        body_colliders.push(r_body_collider(r)?);
    }

    let n = r.len("body_filters", 12)?;
    let mut body_filters = Vec::with_capacity(n);
    for _ in 0..n {
        body_filters.push(CollisionFilter {
            layer: r.u32()?,
            mask: r.u32()?,
            group: r.u32()?,
        });
    }

    let overflow_detected = r.bool("overflow_detected")?;

    let n = r.len("tgs_impulse_cache", 56)?;
    let mut entries = Vec::with_capacity(n);
    for _ in 0..n {
        entries.push((r.u64()?, [r.fix()?, r.fix()?, r.fix()?]));
    }
    let tgs_cache = (entries, r.u64()?, r.u64()?);

    let (participants, fault, fields) = if version >= 2 {
        let n = r.len("participants", 12)?;
        let mut participants = Vec::with_capacity(n);
        for _ in 0..n {
            let kind = r.u32()?;
            let len = r.len("participants", 1)?;
            participants.push((kind, r.take(len)?.to_vec()));
        }
        (participants, r_fault(r, version)?, r_fields(r)?)
    } else {
        let mut empty = Vec::new();
        crate::world_participant::FieldBoard::new().write_values(&mut empty);
        (Vec::new(), None, empty)
    };
    let ccd = if version >= 3 {
        super::WorldCcdConfig::new()
            .with_enabled(r.bool("continuous_collision")?)
            .with_motion_threshold(r.fix()?)
    } else {
        super::WorldCcdConfig::new()
    };
    let axis_locks = if version >= 7 {
        let n = r.len("axis_locks", 1)?;
        let mut locks = Vec::with_capacity(n);
        for _ in 0..n {
            let bits = r.u8()?;
            locks.push(crate::axis_lock::AxisLock::from_bits(bits).ok_or(
                WorldSnapshotError::InvalidValue {
                    section: "axis_locks",
                },
            )?);
        }
        locks
    } else {
        Vec::new()
    };
    let (cloths, next_grab_id) = if version >= 9 {
        let n = r.len("cloths", 8)?;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(r_cloth(r, version)?);
        }
        (v, r.u32()?)
    } else {
        (Vec::new(), 0)
    };
    let mut touches: [Vec<(usize, usize, u32)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut speculative_contacts = true;
    let mut displaced: Vec<(usize, Vec3Fix, QuatFix)> = Vec::new();
    let mut unsettled_joints: Vec<usize> = Vec::new();
    if version >= 10 {
        // The section: each contact's point number and compliance, each
        // material's contact compliance, the touch sets, the flags (bit 0 the
        // speculative setting written as "off", bit 1 the moved bodies follow, bit 2
        // the joints added or changed since the last substep follow),
        // then the section's length.
        const S: &str = "contact_section";
        let start = r.pos;
        // ascending, each naming a contact / material that is there
        let n = r.len(S, 8 + 4 + 16)?;
        let mut last: Option<usize> = None;
        for _ in 0..n {
            let k = r.usize(S)?;
            if k >= contact_constraints.len() || last.is_some_and(|l| l >= k) {
                return Err(WorldSnapshotError::InvalidValue { section: S });
            }
            last = Some(k);
            contact_constraints[k].feature = r.u32()?;
            contact_constraints[k].compliance = r.fix()?;
        }
        let n = r.len(S, 2 + 16)?;
        let mut last: Option<u16> = None;
        for _ in 0..n {
            let id = r.u16()?;
            if last.is_some_and(|l| l >= id) {
                return Err(WorldSnapshotError::InvalidValue { section: S });
            }
            last = Some(id);
            let compliance = r.fix()?;
            let Some(m) = material_table.materials.iter_mut().find(|m| m.id == id) else {
                return Err(WorldSnapshotError::InvalidValue { section: S });
            };
            m.contact_compliance = compliance;
        }
        for (k, set) in touches.iter_mut().enumerate() {
            let section = ["static_touch", "sdf_touch", "body_touch"][k];
            let n = r.len(section, 2 * 8 + 4)?;
            for _ in 0..n {
                let entry = (r.usize(section)?, r.usize(section)?, r.u32()?);
                // Sorted, as the solver keeps them (it searches them).
                if set.last().is_some_and(|last| *last >= entry) {
                    return Err(WorldSnapshotError::InvalidValue { section });
                }
                set.push(entry);
            }
        }
        let flags = r.u8()?;
        if flags & !7 != 0 {
            return Err(WorldSnapshotError::InvalidValue { section: S });
        }
        speculative_contacts = flags & 1 == 0;
        if flags & 2 != 0 {
            // ascending body indices, at least one (the bit says some follow)
            let n = r.len(S, 8 + 3 * 16 + 4 * 16)?;
            if n == 0 {
                return Err(WorldSnapshotError::InvalidValue { section: S });
            }
            for _ in 0..n {
                let i = r.usize(S)?;
                if i >= bodies.len() || displaced.last().is_some_and(|(l, _, _)| *l >= i) {
                    return Err(WorldSnapshotError::InvalidValue { section: S });
                }
                let p = r.vec3()?;
                let q = r.quat()?;
                displaced.push((i, p, q));
            }
        }
        if flags & 4 != 0 {
            // ascending joint indices, at least one (the bit says some follow)
            let n = r.len(S, 8)?;
            if n == 0 {
                return Err(WorldSnapshotError::InvalidValue { section: S });
            }
            for _ in 0..n {
                let k = r.usize(S)?;
                if k >= joints.len() || unsettled_joints.last().is_some_and(|l| *l >= k) {
                    return Err(WorldSnapshotError::InvalidValue { section: S });
                }
                unsettled_joints.push(k);
            }
        }
        let length = r.pos - start;
        if r.usize(S)? != length {
            return Err(WorldSnapshotError::InvalidValue { section: S });
        }
    }

    Ok(Decoded {
        config,
        bodies,
        distance_constraints,
        contact_constraints,
        sdf_poses,
        sdf_collision_radius,
        static_colliders,
        constraint_batches,
        batches_dirty,
        batch_static_bodies,
        contact_cache,
        material_table,
        body_materials,
        pre_solve_hooks,
        contact_modifiers,
        gpu_solver_bridge,
        joints,
        force_fields,
        events,
        sleep_config,
        sleep_data,
        orbits,
        body_collision_radii,
        broadphase,
        broadphase_tree,
        broadphase_proxies,
        body_colliders,
        body_filters,
        overflow_detected,
        tgs_cache,
        participants,
        fault,
        fields,
        ccd,
        axis_locks,
        cloths,
        next_grab_id,
        touches,
        speculative_contacts,
        displaced,
        unsettled_joints,
        ids: None,
    })
}

fn w_fault(w: &mut W, fault: Option<WorldFault>) {
    match fault {
        None => w.u8(0),
        Some(WorldFault::Participant { index, kind, fault }) => {
            w.u8(1);
            w.usize(index);
            w.u32(kind.get());
            w.u8(fault.tag());
        }
        Some(WorldFault::RigidOverflow) => w.u8(2),
        Some(WorldFault::ForceOutOfRange { body }) => {
            w.u8(3);
            w.usize(body);
        }
        Some(WorldFault::FieldOutOfRange { field, index }) => {
            w.u8(4);
            w.u32(field.get());
            w.usize(index);
        }
        Some(WorldFault::Panicked) => w.u8(5),
    }
}

/// The fault of a blob of format `version`; the panic faults (code 5 and the
/// participant fault tag 3) exist from version 5 on.
fn r_fault(r: &mut R<'_>, version: u16) -> Res<Option<WorldFault>> {
    const SECTION: &str = "fault";
    let invalid = WorldSnapshotError::InvalidValue { section: SECTION };
    Ok(match r.u8()? {
        0 => None,
        1 => {
            let index = r.usize(SECTION)?;
            let kind = crate::world_participant::ParticipantKind::new(r.u32()?);
            let fault =
                crate::world_participant::ParticipantFault::from_tag(r.u8()?).ok_or(invalid)?;
            if version < 5 && fault == crate::world_participant::ParticipantFault::Panicked {
                return Err(invalid);
            }
            Some(WorldFault::Participant { index, kind, fault })
        }
        2 => Some(WorldFault::RigidOverflow),
        3 => Some(WorldFault::ForceOutOfRange {
            body: r.usize(SECTION)?,
        }),
        4 => Some(WorldFault::FieldOutOfRange {
            field: crate::world_participant::PortId::new(r.u32()?),
            index: r.usize(SECTION)?,
        }),
        5 if version >= 5 => Some(WorldFault::Panicked),
        _ => return Err(invalid),
    })
}

/// The bytes of the `fields` section (`FieldBoard::write_values`), walked to
/// find where it ends; whether they fit the target world is checked on
/// restore (`FieldBoard::check_values`).
fn r_fields(r: &mut R<'_>) -> Res<Vec<u8>> {
    const SECTION: &str = "fields";
    let start = r.pos;
    let n = r.len(SECTION, 4 + 1 + 1 + 8)?;
    for _ in 0..n {
        r.u32()?;
        if r.u8()? > 1 {
            return Err(WorldSnapshotError::InvalidValue { section: SECTION });
        }
        let samples = match r.u8()? {
            0 => r.usize(SECTION)?,
            1 => {
                let origin = r.vec3()?;
                let cell = r.fix()?;
                let dims = [r.usize(SECTION)?, r.usize(SECTION)?, r.usize(SECTION)?];
                crate::world_participant::FieldLayout::Grid { origin, cell, dims }
                    .samples()
                    .ok_or(WorldSnapshotError::InvalidValue { section: SECTION })?
            }
            2 => crate::world_participant::FieldLayout::Channels {
                count: r.usize(SECTION)?,
            }
            .samples()
            .ok_or(WorldSnapshotError::InvalidValue { section: SECTION })?,
            _ => return Err(WorldSnapshotError::InvalidValue { section: SECTION }),
        };
        let bytes = samples
            .checked_mul(16)
            .ok_or(WorldSnapshotError::Truncated)?;
        r.take(bytes)?;
    }
    Ok(r.data[start..r.pos].to_vec())
}

/// Reject indices that `step` would follow past the end of a `Vec`.
fn validate(d: &Decoded) -> Res<()> {
    let n = d.bodies.len();
    let check = |section: &'static str, index: usize, len: usize| -> Res<()> {
        if index < len {
            Ok(())
        } else {
            Err(WorldSnapshotError::DanglingIndex {
                section,
                index,
                len,
            })
        }
    };
    for j in &d.joints {
        let (a, b) = j.bodies();
        check("joints", a, n)?;
        check("joints", b, n)?;
    }
    for c in &d.distance_constraints {
        check("distance_constraints", c.body_a, n)?;
        check("distance_constraints", c.body_b, n)?;
    }
    for c in &d.contact_constraints {
        if c.body_a != crate::solver::STATIC_BODY {
            check("contact_constraints", c.body_a, n)?;
        }
        if c.body_b != crate::solver::STATIC_BODY {
            check("contact_constraints", c.body_b, n)?;
        }
    }
    for p in &d.sdf_poses {
        if p.3 != crate::sdf_collider::SDF_STATIC {
            check("sdf_colliders", p.3, n)?;
        }
    }
    // the writer stores one lock per body, and only when one is set
    if !d.axis_locks.is_empty()
        && (d.axis_locks.len() != n || d.axis_locks.iter().all(|l| l.is_none()))
    {
        return Err(WorldSnapshotError::InvalidValue {
            section: "axis_locks",
        });
    }
    for b in &d.constraint_batches {
        for &i in &b.distance_indices {
            check("constraint_batches", i, d.distance_constraints.len())?;
        }
        for &i in &b.contact_indices {
            check("constraint_batches", i, d.contact_constraints.len())?;
        }
    }
    for &p in d.broadphase_proxies.iter().flatten() {
        check(
            "broadphase_proxies",
            p as usize,
            d.broadphase_tree.nodes.len(),
        )?;
    }
    Ok(())
}

#[cfg(all(test, feature = "std"))]
mod tests {
    // The error names and numbers the bindings report. oracle: the enum's declaration in this
    // file (read as text, not through `kind` / `code`): `kind` is the variant's own name and
    // `code` is its position from 1, as the doc on `code` promises.
    #[test]
    fn error_kind_is_the_variant_name_and_code_is_the_declaration_position() {
        use crate::math::Fix128;
        use crate::world_participant::{ParticipantMismatch, StateError};
        let src = include_str!("world_snapshot.rs");
        let body = src
            .split_once("pub enum WorldSnapshotError {\n")
            .and_then(|(_, rest)| rest.split_once("\n}\n"))
            .map(|(b, _)| b)
            .expect("the enum declaration is in this file");
        let declared: Vec<&str> = body
            .lines()
            .filter_map(|l| l.strip_prefix("    "))
            .filter(|l| l.starts_with(|c: char| c.is_ascii_uppercase()))
            .map(|l| {
                l.split(|c: char| !c.is_ascii_alphanumeric())
                    .next()
                    .unwrap_or("")
            })
            .collect();
        let state = StateError::InvalidValue;
        let all = [
            WorldSnapshotError::Truncated,
            WorldSnapshotError::Unpinned,
            WorldSnapshotError::BadMagic,
            WorldSnapshotError::UnsupportedVersion {
                found: 9,
                supported: 6,
            },
            WorldSnapshotError::ReservedNotZero,
            WorldSnapshotError::TrailingBytes { extra: 1 },
            WorldSnapshotError::ChecksumMismatch {
                stored: 1,
                computed: 2,
            },
            WorldSnapshotError::InvalidValue { section: "s" },
            WorldSnapshotError::DanglingIndex {
                section: "s",
                index: 1,
                len: 1,
            },
            WorldSnapshotError::SdfFieldCountMismatch {
                snapshot: 1,
                world: 2,
            },
            WorldSnapshotError::CallbackCountMismatch {
                section: "s",
                snapshot: 1,
                world: 2,
            },
            WorldSnapshotError::ParticipantMismatch(ParticipantMismatch::Count {
                snapshot: 1,
                world: 2,
            }),
            WorldSnapshotError::ParticipantState {
                index: 0,
                error: state,
            },
            WorldSnapshotError::FieldState(state),
            WorldSnapshotError::SemanticsMismatch {
                stored: [1; 32],
                expected: [2; 32],
            },
            WorldSnapshotError::LawIdMismatch {
                stored: [1; 32],
                expected: [2; 32],
            },
            WorldSnapshotError::LegacyDampingNeedsStep {
                retention: Fix128::from_ratio(99, 100),
            },
            WorldSnapshotError::LegacySleepFramesNeedsStep {
                frames_to_sleep: 60,
            },
        ];
        assert_eq!(
            declared.len(),
            all.len(),
            "every declared variant is listed here: {declared:?}"
        );
        for (i, (e, name)) in all.iter().zip(&declared).enumerate() {
            let debug = format!("{e:?}");
            assert!(
                debug.starts_with(name),
                "listed in declaration order: {debug} at {name}"
            );
            assert_eq!(e.kind(), *name);
            assert_eq!(e.code(), u32::try_from(i + 1).unwrap(), "{name}");
        }
    }

    // Oracles for the whole-world snapshot.
    //
    // The comparator ([`digest`]) reads every [`PhysicsWorld`] field directly
    // (through `Debug` or field by field) and never goes through the snapshot
    // encoder, so a field the encoder drops on both sides still shows up as a
    // difference between the original and the restored world.

    use super::super::*;
    use super::WorldSnapshotError;
    use crate::character::CharacterController;
    use crate::collider::Contact;
    use crate::compound::CompoundShape;
    use crate::force::{ForceField, ForceFieldInstance};
    use crate::heightfield::HeightField;
    use crate::joint::{
        BallJoint, ConeTwistJoint, D6Joint, FixedJoint, HingeJoint, Joint, SliderJoint, SpringJoint,
    };
    use crate::motor::{apply_motors, JointMotor, PdController};
    use crate::plane_collider::PlaneCollider;
    use crate::sdf_collider::{ClosureSdf, SdfCollider};
    use crate::shape::Shape;
    use crate::static_collider::StaticCollider;
    use crate::trimesh::TriMesh;

    fn fx(n: i64, d: i64) -> Fix128 {
        Fix128::from_ratio(n, d)
    }

    fn v(x: i64, y: i64, z: i64) -> Vec3Fix {
        Vec3Fix::from_int(x, y, z)
    }

    /// Every field of `w`, rendered without the snapshot encoder.
    fn digest(w: &mut PhysicsWorld) -> Vec<(&'static str, String)> {
        let mut d = Vec::new();
        d.push(("config", format!("{:?}", w.config)));
        d.push(("bodies", format!("{:?}", w.bodies)));
        d.push((
            "distance_constraints",
            format!("{:?}", w.distance_constraints),
        ));
        d.push((
            "contact_constraints",
            format!("{:?}", w.contact_constraints),
        ));
        let sdf: Vec<String> = w
            .sdf_colliders
            .iter()
            .map(|s| {
                format!(
                    "{:?} {:?} {:?} {} {:?} {} {} field@probe={}",
                    s.position,
                    s.rotation,
                    s.scale,
                    s.body_index,
                    s.inv_rotation,
                    s.scale_f32.to_bits(),
                    s.inv_scale_f32.to_bits(),
                    s.field.distance(0.3, 0.2, 0.1).to_bits()
                )
            })
            .collect();
        d.push(("sdf_colliders", format!("{sdf:?}")));
        d.push((
            "sdf_collision_radius",
            format!("{:?}", w.sdf_collision_radius),
        ));
        let statics: Vec<String> = w
            .static_colliders
            .iter()
            .map(|c| match c {
                StaticCollider::Plane(p) => format!("plane {p:?}"),
                StaticCollider::HeightField(h) => format!("hf {h:?}"),
                StaticCollider::TriMesh(m) => format!(
                    "mesh {:?} {:?} {:?} {:?} {:?}",
                    m.triangles, m.bvh.nodes, m.bvh.primitives, m.bvh.bounds, m.bounds
                ),
            })
            .collect();
        d.push(("static_colliders", format!("{statics:?}")));
        let batches: Vec<_> = w
            .constraint_batches
            .iter()
            .map(|b| (b.distance_indices.clone(), b.contact_indices.clone()))
            .collect();
        d.push(("constraint_batches", format!("{batches:?}")));
        d.push(("batches_dirty", format!("{}", w.batches_dirty)));
        d.push((
            "batch_static_bodies",
            format!("{:?}", w.batch_static_bodies),
        ));
        let index_probe: Vec<_> = w
            .contact_cache
            .manifolds
            .iter()
            .map(|m| w.contact_cache.find(&m.pair).map(|f| f.stale_frames))
            .collect();
        d.push((
            "contact_cache",
            format!(
                "{:?} {} {:?}",
                w.contact_cache.manifolds,
                w.contact_cache.max_stale_frames,
                w.contact_cache.warm_start_factor
            ),
        ));
        d.push(("contact_cache.pair_index", format!("{index_probe:?}")));
        d.push((
            "material_table",
            format!(
                "{:?} {:?} {:?} {:?}",
                w.material_table.materials,
                w.material_table.pair_overrides,
                w.material_table.default_friction_combine,
                w.material_table.default_restitution_combine
            ),
        ));
        d.push(("body_materials", format!("{:?}", w.body_materials)));
        d.push((
            "callbacks",
            format!("{} {}", w.pre_solve_hooks.len(), w.contact_modifiers.len()),
        ));
        d.push(("joints", format!("{:?}", w.joints)));
        d.push(("force_fields", format!("{:?}", w.force_fields)));
        let e = &w.events;
        d.push((
            "events",
            format!(
                "{:?} {:?} {:?} {:?} {:?} {:?}",
                e.contact_events,
                e.trigger_events,
                e.prev_pairs,
                e.curr_pairs,
                e.prev_triggers,
                e.curr_triggers
            ),
        ));
        d.push(("islands.config", format!("{:?}", w.islands.config)));
        d.push(("islands.sleep_data", format!("{:?}", w.islands.sleep_data)));
        let n = w.islands.sleep_data.len();
        let mut partition = Vec::new();
        for i in 0..n {
            for j in 0..n {
                partition.push(w.islands.find(i) == w.islands.find(j));
            }
        }
        d.push(("islands.partition", format!("{partition:?}")));
        d.push((
            "body_collision_radii",
            format!("{:?}", w.body_collision_radii),
        ));
        d.push(("broadphase", format!("{:?}", w.broadphase)));
        let t = &w.broadphase_tree;
        d.push((
            "broadphase_tree",
            format!(
                "{:?} {:?} {} {:?} {:?}",
                t.nodes, t.free_list, t.root, t.margin, t.metric
            ),
        ));
        d.push(("broadphase_proxies", format!("{:?}", w.broadphase_proxies)));
        d.push(("body_colliders", format!("{:?}", w.body_colliders)));
        d.push(("body_filters", format!("{:?}", w.body_filters)));
        d.push(("overflow_detected", format!("{}", w.overflow_detected)));
        d.push((
            "kinematic_substeps_left",
            format!("{}", w.kinematic_substeps_left),
        ));
        let c = &w.tgs_impulse_cache;
        let mut entries: Vec<_> = c.entries.iter().map(|(k, v)| (*k, *v)).collect();
        entries.sort_unstable_by_key(|e| e.0);
        let mut live: Vec<_> = c.live.keys().copied().collect();
        live.sort_unstable();
        d.push((
            "tgs_impulse_cache",
            format!("{entries:?} {live:?} {} {}", c.hits, c.misses),
        ));
        d
    }

    /// Fields whose digest differs between `a` and `b`.
    fn differing(a: &mut PhysicsWorld, b: &mut PhysicsWorld) -> Vec<&'static str> {
        digest(a)
            .into_iter()
            .zip(digest(b))
            .filter(|(x, y)| x.1 != y.1)
            .map(|(x, _)| x.0)
            .collect()
    }

    fn ball_sdf() -> Box<dyn crate::sdf_collider::SdfField> {
        Box::new(ClosureSdf::new(
            |x, y, z| (x * x + y * y + z * z).sqrt() - 1.0,
            |x, y, z| {
                let l = (x * x + y * y + z * z).sqrt().max(1e-6);
                (x / l, y / l, z / l)
            },
        ))
    }

    /// The SDF fields a restore target must already hold (code, not data).
    fn target_world() -> PhysicsWorld {
        let mut t = PhysicsWorld::new(SolverConfig::default());
        // attached to body 0 at the default pose: every pose field differs from
        // the scene's static, rotated, scaled collider
        t.add_sdf_collider(SdfCollider::new_dynamic(ball_sdf(), 0));
        t
    }

    /// Caller-owned state stepped next to the world (not part of the snapshot).
    #[derive(Clone)]
    struct Driver {
        motors: Vec<JointMotor>,
        character: (Vec3Fix, Vec3Fix, bool, Option<usize>, Vec3Fix),
    }

    impl Driver {
        fn new() -> Self {
            let mut pd = PdController::new(fx(20, 1), fx(2, 1), fx(50, 1))
                .expect("a non-negative force limit");
            pd.set_position_target(fx(3, 2));
            Self {
                motors: vec![JointMotor::new(1, pd)],
                character: (v(1, 1, 3), Vec3Fix::ZERO, false, None, Vec3Fix::ZERO),
            }
        }

        /// One frame: motors, a character that pushes bodies, then `step`.
        fn frame(&mut self, w: &mut PhysicsWorld, dt: Fix128) {
            apply_motors(&self.motors, &w.joints, &mut w.bodies, dt);
            let (p, vel, g, gb, pv) = self.character;
            let mut ch = CharacterController::new_default(p);
            ch.velocity = vel;
            ch.grounded = g;
            ch.ground_body_index = gb;
            ch.platform_velocity = pv;
            ch.move_and_slide(
                Vec3Fix::new(fx(1, 20), Fix128::ZERO, Fix128::ZERO),
                &w.bodies,
                &w.sdf_colliders,
            );
            for push in ch.compute_push_impulses(&w.bodies, fx(1, 2)) {
                let b = &mut w.bodies[push.body_index];
                if !b.is_static() {
                    b.velocity = b.velocity + push.impulse * b.inv_mass;
                }
            }
            self.character = (
                ch.position,
                ch.velocity,
                ch.grounded,
                ch.ground_body_index,
                ch.platform_velocity,
            );
            w.step(dt);
        }
    }

    /// A scene that exercises every saved field: joints of all seven kinds,
    /// distance constraint, force fields with an affected-body list, static
    /// plane / height field / triangle mesh, SDF collider, shaped and compound
    /// bodies, materials with a pair override, filters, a sensor (trigger
    /// events), a kinematic body with a target, and a resting body that falls
    /// asleep.
    fn scene(backend: SolverBackend, broadphase: Broadphase) -> PhysicsWorld {
        let config = SolverConfig {
            solver_backend: backend,
            ..SolverConfig::default()
        };
        let mut w = PhysicsWorld::new(config);
        w.set_broadphase(broadphase);
        w.set_sdf_collision_radius(fx(3, 5));
        // a non-default fat margin, so the restored tree must carry it
        w.broadphase_tree.margin = fx(3, 8);
        w.set_sleep_config(SleepConfig {
            linear_threshold: fx(1, 2),
            angular_threshold: fx(1, 2),
            time_to_sleep: Fix128::from_ratio(3, 60),
        });

        w.add_static_collider(StaticCollider::Plane(PlaneCollider::new(
            v(0, 1, 0),
            Fix128::ZERO,
        )));
        let heights: Vec<Fix128> = (0..16).map(|i| fx(i % 4, 8)).collect();
        w.add_static_collider(StaticCollider::HeightField(HeightField::new(
            heights,
            4,
            4,
            Fix128::ONE,
            v(6, 0, -2),
        )));
        w.add_static_collider(StaticCollider::TriMesh(TriMesh::from_indexed(
            &[v(-10, 0, -10), v(-6, 1, -10), v(-10, 0, -6), v(-6, 1, -6)],
            &[0, 1, 2, 1, 3, 2],
        )));
        w.add_sdf_collider(
            SdfCollider::new_static(
                ball_sdf(),
                v(-4, 0, 0),
                QuatFix::from_axis_angle(v(0, 1, 0), fx(1, 3)),
            )
            .with_scale(fx(3, 2)),
        );

        // 0: rests on the plane and falls asleep (no force field acts on it: a
        // ball under a steady sideways force rolls on and never rests)
        w.add_body_with_radius(
            RigidBody::new_dynamic(
                Vec3Fix::new(Fix128::ZERO, fx(1, 2), Fix128::ZERO),
                Fix128::ONE,
            ),
            fx(1, 2),
        );
        // 1: anchor, 2..=8: one joint of each kind to the anchor. Each jointed body
        // starts at its joint's rest pose (rotation the identity), so no joint starts
        // violated: a violated start is closed in one substep and the XPBD velocity
        // update turns the gap into velocity `gap / h` (before 2026-11-12 the bodies
        // stood at (3 + k, 5, 2k) and the slider's 6.08 m gap left its body at
        // 2919.7 m/s). Ball (anchor (−1, 1, 0) on the body) at (4, 5, 0), hinge
        // ((−1, 0, 0)) at (4, 6, 0), fixed ((0, 1, 0)) at (3, 5, 0), slider on the
        // anchor's x line at (5, 6, 0), spring at its rest length 3/2 below the
        // anchor's level, (3, 6, −3/2); the D6 (only x limited) and the cone-twist
        // constrain no position here and keep their old places.
        let anchor = w.add_body(RigidBody::new_static(v(3, 6, 0)));
        let rest = [
            v(4, 5, 0),
            v(4, 6, 0),
            v(3, 5, 0),
            v(5, 6, 0),
            Vec3Fix::new(fx(3, 1), fx(6, 1), fx(-3, 2)),
            v(8, 5, 10),
            v(9, 5, 12),
        ];
        let mut ids = Vec::new();
        for p in rest {
            let id = w.add_body_with_radius(RigidBody::new_dynamic(p, Fix128::ONE), fx(1, 4));
            ids.push(id);
        }
        let up = v(0, 1, 0);
        let z = Vec3Fix::ZERO;
        let mut d6 = D6Joint::new(anchor, ids[5], z, z);
        d6.linear_x = crate::joint::D6Motion::Limited;
        w.add_joint(Joint::Ball(BallJoint::new(anchor, ids[0], z, v(-1, 1, 0))));
        let mut hinge = HingeJoint::new(anchor, ids[1], z, v(-1, 0, 0), up, up);
        hinge.angle_min = Some(fx(-1, 2));
        hinge.angle_max = Some(fx(1, 2));
        w.add_joint(Joint::Hinge(hinge));
        w.add_joint(Joint::Fixed(FixedJoint::new(
            anchor,
            ids[2],
            z,
            v(0, 1, 0),
            QuatFix::IDENTITY,
        )));
        let mut slider = SliderJoint::new(anchor, ids[3], v(1, 0, 0), z, z);
        slider.limit_min = Some(fx(-1, 1));
        slider.break_force = Some(fx(1000, 1));
        w.add_joint(Joint::Slider(slider));
        w.add_joint(Joint::Spring(SpringJoint::new(
            anchor,
            ids[4],
            z,
            z,
            fx(3, 2),
            fx(40, 1),
            fx(1, 2),
        )));
        w.add_joint(Joint::D6(d6));
        w.add_joint(Joint::ConeTwist(ConeTwistJoint::new(
            anchor, ids[6], z, z, up, up,
        )));
        w.add_distance_constraint(DistanceConstraint {
            body_a: ids[0],
            body_b: ids[1],
            local_anchor_a: z,
            local_anchor_b: z,
            // the ball and hinge bodies' distance at their rest poses
            target_distance: Fix128::ONE,
            compliance: fx(1, 1000),
            cached_lambda: Fix128::ZERO,
        });

        // shaped + compound bodies above the height field, a body above the SDF
        let boxed = w
            .add_shaped_body(
                &Shape::Box {
                    half_extents: Vec3Fix::new(fx(1, 2), fx(1, 4), fx(1, 2)),
                },
                Fix128::ONE,
                v(7, 2, 0),
            )
            .unwrap();
        let mut compound = CompoundShape::new();
        compound.add_sphere(
            crate::collider::Sphere::new(Vec3Fix::ZERO, fx(1, 2)),
            v(-1, 0, 0) * fx(1, 2),
            QuatFix::IDENTITY,
        );
        compound.add_sphere(
            crate::collider::Sphere::new(Vec3Fix::ZERO, fx(1, 2)),
            v(1, 0, 0) * fx(1, 2),
            QuatFix::IDENTITY,
        );
        let comp = w
            .add_compound_body(&compound, Fix128::ONE, v(8, 3, 1))
            .unwrap();
        // compute the cached AABB, so `dirty` is false and the cache is non-zero
        if let Some(crate::body_collider::BodyCollider::Compound(c)) = &mut w.body_colliders[comp] {
            let _ = c.compute_aabb();
            assert!(!c.dirty);
        }
        let over_sdf =
            w.add_body_with_radius(RigidBody::new_dynamic(v(-4, 3, 0), Fix128::ONE), fx(1, 2));
        // sensor around the swinging bodies, kinematic body with a target
        let sensor = w.add_body_with_radius(RigidBody::new_sensor(v(3, 5, 0)), fx(2, 1));
        let mut kin = RigidBody::new_kinematic(v(0, 2, -3));
        kin.kinematic_target = Some((v(2, 2, -3), QuatFix::IDENTITY));
        let kin = w.add_body_with_radius(kin, fx(1, 2));

        let rubber = w.material_table.register_rubber();
        let ice = w.material_table.register_ice();
        w.material_table
            .set_pair_override(rubber, ice, fx(1, 7), fx(2, 7));
        w.set_body_material(boxed, rubber);
        w.set_body_material(comp, ice);
        w.set_body_filter(over_sdf, CollisionFilter::new(2, 0xFFFF_FFFF));

        w.add_force_field(
            ForceFieldInstance::new(ForceField::Directional {
                direction: v(1, 0, 0),
                strength: fx(3, 1),
            })
            .with_affected_bodies(vec![boxed, comp]),
        );
        w.add_force_field(ForceFieldInstance::new(ForceField::Drag {
            coefficient: fx(1, 10),
        }));
        w.add_force_field(
            ForceFieldInstance::new(ForceField::Vortex {
                center: v(3, 5, 0),
                axis: up,
                strength: fx(1, 2),
                falloff_radius: fx(20, 1),
            })
            .with_affected_bodies(ids.clone()),
        );
        let mut blast = ForceFieldInstance::new(ForceField::Explosion {
            center: v(0, 0, 0),
            strength: fx(500, 1),
            radius: fx(50, 1),
            falloff_power: fx(2, 1),
        });
        blast.enabled = false;
        w.add_force_field(blast);
        let _ = (sensor, kin);
        w
    }

    fn dt() -> Fix128 {
        fx(1, 60)
    }

    /// Run `k` frames, add a manual contact (so `contact_constraints` and
    /// `contact_cache` are non-empty in the snapshot), snapshot, restore into a
    /// target holding the same SDF field, then run `m` more frames on both.
    /// Returns the field names that differed at any checkpoint.
    fn round_trip(
        backend: SolverBackend,
        broadphase: Broadphase,
        k: usize,
        m: usize,
        overflow: bool,
    ) -> Vec<&'static str> {
        let mut a = scene(backend, broadphase);
        let mut drv = Driver::new();
        for _ in 0..k {
            drv.frame(&mut a, dt());
        }
        a.add_contact(ContactConstraint::new(
            2,
            3,
            Contact {
                depth: fx(1, 100),
                normal: v(0, 1, 0),
                point_a: v(3, 5, 0),
                point_b: v(4, 5, 2),
            },
        ));
        a.overflow_detected = overflow;
        // populate the colour batches (dirty = false) so they differ from a
        // fresh world's (empty, dirty = true)
        a.rebuild_batches();
        assert!(!a.constraint_batches.is_empty() && !a.batches_dirty);
        assert!(!a.contact_constraints.is_empty() && !a.contact_cache.manifolds.is_empty());
        let blob = a.snapshot_world();
        let mut b = target_world();
        b.restore_world(&blob).expect("restore");
        let mut drv_b = drv.clone();

        let mut diff = differing(&mut a, &mut b);
        for _ in 0..m {
            drv.frame(&mut a, dt());
            drv_b.frame(&mut b, dt());
            for f in differing(&mut a, &mut b) {
                if !diff.contains(&f) {
                    diff.push(f);
                }
            }
        }
        if a.snapshot_world() != b.snapshot_world() && !diff.contains(&"blob") {
            diff.push("blob");
        }
        diff
    }

    #[test]
    fn round_trip_is_bit_identical_for_every_field_and_every_later_step() {
        for backend in [SolverBackend::Xpbd, SolverBackend::Tgs] {
            for bp in [Broadphase::Bvh, Broadphase::DynamicTree] {
                for (k, m) in [(0, 0), (0, 5), (1, 1), (7, 3), (20, 15)] {
                    let diff = round_trip(backend, bp, k, m, k % 2 == 1);
                    assert!(diff.is_empty(), "{backend:?} {bp:?} k={k} m={m}: {diff:?}");
                }
            }
        }
    }

    /// Controls: the round trip above is only meaningful if the scene really
    /// holds a sleeping body, events, contact-cache entries, tree nodes, TGS
    /// warm-start entries and a non-trivial island partition at snapshot time.
    #[test]
    fn round_trip_scene_exercises_the_covered_state() {
        let mut a = scene(SolverBackend::Xpbd, Broadphase::DynamicTree);
        let mut drv = Driver::new();
        for _ in 0..20 {
            drv.frame(&mut a, dt());
        }
        assert!(a
            .islands
            .sleep_data
            .iter()
            .any(|s| s.state == SleepState::Sleeping && a.bodies.len() > 1));
        assert!(a.is_sleeping(0), "body 0 rests on the plane and sleeps");
        assert!(!a.events.curr_pairs.is_empty() || !a.events.prev_pairs.is_empty());
        assert!(
            !a.events.curr_triggers.is_empty(),
            "sensor overlaps the swinging bodies"
        );
        assert!(!a.broadphase_tree.nodes.is_empty());
        assert!(a.broadphase_proxies.iter().any(Option::is_some));
        assert_ne!(a.islands.find(1), a.islands.find(0));
        assert_eq!(a.islands.find(1), a.islands.find(2));
        assert!(a
            .body_colliders
            .iter()
            .any(|c| matches!(c, Some(crate::body_collider::BodyCollider::Compound(_)))));

        let mut t = scene(SolverBackend::Tgs, Broadphase::Bvh);
        let mut drv = Driver::new();
        for _ in 0..7 {
            drv.frame(&mut t, dt());
        }
        assert!(!t.tgs_impulse_cache.entries.is_empty());
        assert!(t.tgs_impulse_cache.hits + t.tgs_impulse_cache.misses > 0);
        // the live set is empty between steps, which is why it is rebuilt empty
        assert!(t.tgs_impulse_cache.live.is_empty());
    }

    /// The round-trip scene stays physical: every jointed body's speed stays within what
    /// the forces acting on it can give it. Each jointed body has mass 1 and starts at rest at
    /// its joint's rest pose, so its joint (whose reaction does no work) adds nothing; the
    /// accelerations it can feel are gravity 10, the vortex's strength 1/2 and the motor's
    /// force limit 50 N, and the character can push it by at most 1/2 m/s per frame
    /// (`compute_push_impulses(.., 1/2)`); the blast is disabled. So after `n` frames of
    /// `1/60` s, `|v| ≤ 60.5·n/60 + 1/2·n`. Before 2026-11-12 the slider's body reached
    /// 2919.7 m/s in frame 0 (its joint started 6.08 m from its rest pose and kept the snap
    /// while breaking), the hinge's 137, the fixed joint's 292. Measured now: the largest is
    /// 9.4 m/s (the D6 body falling for 1 s).
    #[test]
    fn the_jointed_bodies_stay_within_the_speed_their_forces_allow() {
        let mut a = scene(SolverBackend::Xpbd, Broadphase::DynamicTree);
        let jointed: Vec<usize> = (2..=8).collect();
        let mut drv = Driver::new();
        let mut compared = 0usize;
        for n in 1..=60u32 {
            drv.frame(&mut a, dt());
            let t = f64::from(n) / 60.0;
            let bound = 60.5 * t + 0.5 * f64::from(n);
            for &i in &jointed {
                let speed = a.bodies[i].velocity.length().to_f64();
                assert!(
                    speed <= bound,
                    "frame {n}: body {i} at {speed} m/s, above the {bound} m/s its forces allow"
                );
                compared += 1;
            }
        }
        assert_eq!(a.joints.len(), 7, "a joint broke");
        assert_eq!(compared, 60 * 7);
    }

    #[test]
    fn step_n_equals_step_called_n_times() {
        for n in [0usize, 1, 2, 9] {
            let mut a = scene(SolverBackend::Xpbd, Broadphase::Bvh);
            let mut b = scene(SolverBackend::Xpbd, Broadphase::Bvh);
            a.step_n(n, dt());
            for _ in 0..n {
                b.step(dt());
            }
            assert!(differing(&mut a, &mut b).is_empty(), "n={n}");
            assert_eq!(a.snapshot_world(), b.snapshot_world());
        }
        // n = 0 leaves the world unchanged
        let mut a = scene(SolverBackend::Xpbd, Broadphase::Bvh);
        let before = a.snapshot_world();
        a.step_n(0, dt());
        assert_eq!(a.snapshot_world(), before);
        // and so does a non-positive dt for any n
        a.step_n(5, Fix128::ZERO);
        assert_eq!(a.snapshot_world(), before);
    }

    /// The target keeps its SDF fields and callbacks; the counts must match.
    #[test]
    fn restore_requires_the_same_number_of_non_data_parts() {
        let mut a = scene(SolverBackend::Xpbd, Broadphase::Bvh);
        // differs from the target's config, so a partial install would show
        a.config.substeps = 3;
        let blob = a.snapshot_world();

        // a fresh world has no SDF field
        assert!(matches!(
            PhysicsWorld::from_world_snapshot(&blob),
            Err(WorldSnapshotError::SdfFieldCountMismatch {
                snapshot: 1,
                world: 0
            })
        ));

        // a pre-solve hook on the target that the source did not have
        let mut t = target_world();
        t.add_pre_solve_hook(Box::new(|_, _, _| true));
        let before = digest(&mut t);
        assert_eq!(
            t.restore_world(&blob),
            Err(WorldSnapshotError::CallbackCountMismatch {
                section: "pre_solve_hooks",
                snapshot: 0,
                world: 1,
            })
        );
        assert_eq!(
            digest(&mut t),
            before,
            "rejected restore leaves the target untouched"
        );
    }

    // ---- coverage: codec variants and reader boundaries (2026-10-07) ----

    /// A world holding every `Shape` variant, a compound with every child
    /// kind, every force field kind, a `Multiply` material and the hybrid
    /// broadphase (none of which the round-trip scene uses).
    fn variant_world() -> PhysicsWorld {
        use crate::body_collider::BodyCollider;
        use crate::collider::{Capsule, ConvexHull, Sphere};
        use crate::material::{CombineRule, PhysicsMaterial};
        let mut w = PhysicsWorld::new(SolverConfig::default());
        w.set_broadphase(Broadphase::Hybrid);
        let shapes = [
            Shape::Box {
                half_extents: Vec3Fix::new(fx(1, 2), fx(1, 4), fx(1, 2)),
            },
            Shape::Cylinder {
                radius: fx(1, 2),
                half_height: fx(3, 4),
            },
            Shape::Cone {
                radius: fx(1, 2),
                half_height: fx(1, 1),
            },
            Shape::Ellipsoid {
                radii: Vec3Fix::new(fx(1, 2), fx(3, 4), fx(1, 4)),
            },
            Shape::Wedge {
                width: fx(1, 1),
                height: fx(1, 2),
                depth: fx(3, 2),
            },
            Shape::Torus {
                major_radius: fx(1, 1),
                minor_radius: fx(1, 4),
            },
        ];
        for (k, shape) in shapes.iter().enumerate() {
            let i = w.add_body_with_radius(
                RigidBody::new_dynamic(v(3 * k as i64, 4, 0), Fix128::ONE),
                fx(3, 2),
            );
            w.body_colliders[i] = Some(BodyCollider::Shape(*shape));
        }
        let mut c = CompoundShape::new();
        c.add_sphere(
            Sphere::new(Vec3Fix::ZERO, fx(1, 4)),
            v(1, 0, 0),
            QuatFix::IDENTITY,
        );
        c.add_capsule(
            Capsule::new(v(0, -1, 0), v(0, 1, 0), fx(1, 4)),
            v(-1, 0, 0),
            QuatFix::IDENTITY,
        );
        c.add_box(
            crate::box_collider::OrientedBox {
                center: Vec3Fix::ZERO,
                half_extents: Vec3Fix::new(fx(1, 4), fx(1, 4), fx(1, 4)),
                rotation: QuatFix::IDENTITY,
            },
            v(0, 0, 1),
            QuatFix::from_axis_angle(v(0, 1, 0), fx(1, 3)),
        );
        c.add_convex_hull(
            ConvexHull::new(vec![v(0, 0, 0), v(1, 0, 0), v(0, 1, 0), v(0, 0, 1)]),
            v(0, 0, -1),
            QuatFix::IDENTITY,
        );
        let comp =
            w.add_body_with_radius(RigidBody::new_dynamic(v(0, 8, 4), Fix128::ONE), fx(2, 1));
        w.body_colliders[comp] = Some(BodyCollider::Compound(c));

        let mut mat = PhysicsMaterial::new(0, fx(1, 3), fx(1, 5));
        mat.friction_combine = CombineRule::Multiply;
        mat.restitution_combine = CombineRule::Multiply;
        let id = w.material_table.register(mat);
        w.material_table.default_friction_combine = CombineRule::Multiply;
        w.set_body_material(comp, id);

        w.add_force_field(
            ForceFieldInstance::new(ForceField::Point {
                center: v(0, 10, 0),
                strength: fx(5, 1),
                repulsive: true,
                max_force: fx(50, 1),
            })
            .with_affected_bodies(vec![0, comp]),
        );
        w.add_force_field(ForceFieldInstance::new(ForceField::Buoyancy {
            surface_y: fx(2, 1),
            density: fx(1000, 1),
            drag: fx(1, 2),
        }));
        w.add_force_field(ForceFieldInstance::new(ForceField::Magnetic {
            position: v(0, 0, 0),
            moment: v(0, 1, 0),
            strength: fx(1, 10),
        }));
        w
    }

    /// Every codec variant survives a round trip: the restored world equals
    /// the original field by field, now and after the same later steps.
    #[test]
    fn round_trip_covers_every_shape_child_and_force_field_kind() {
        let mut a = variant_world();
        let blob = a.snapshot_world();
        let mut b = PhysicsWorld::from_world_snapshot(&blob).expect("restore");
        assert!(differing(&mut a, &mut b).is_empty());
        for _ in 0..5 {
            a.step(dt());
            b.step(dt());
        }
        assert_eq!(differing(&mut a, &mut b), Vec::<&str>::new());
        assert_eq!(a.snapshot_world(), b.snapshot_world());
    }

    /// A dynamic SDF collider (attached to a body, not static) round-trips
    /// into a target holding the same field.
    #[test]
    fn round_trip_keeps_a_body_attached_sdf_collider() {
        let mut a = target_world();
        a.add_body_with_radius(RigidBody::new_dynamic(v(0, 3, 0), Fix128::ONE), fx(1, 2));
        let blob = a.snapshot_world();
        let mut b = target_world();
        b.restore_world(&blob).expect("restore");
        assert!(differing(&mut a, &mut b).is_empty());
    }

    /// Every error renders a message naming its values.
    #[test]
    fn error_display_names_the_values() {
        use crate::world_participant::{ParticipantMismatch, StateError};
        let cases: [(WorldSnapshotError, &[&str]); 15] = [
            (WorldSnapshotError::Truncated, &["truncated"]),
            (WorldSnapshotError::BadMagic, &["magic"]),
            (
                WorldSnapshotError::UnsupportedVersion {
                    found: 77,
                    supported: 88,
                },
                &["77", "88"],
            ),
            (WorldSnapshotError::ReservedNotZero, &["reserved"]),
            (WorldSnapshotError::TrailingBytes { extra: 5 }, &["5"]),
            (
                WorldSnapshotError::ChecksumMismatch {
                    stored: 0x10,
                    computed: 0x20,
                },
                &["0x0000000000000010", "0x0000000000000020"],
            ),
            (
                WorldSnapshotError::InvalidValue { section: "joints" },
                &["joints"],
            ),
            (
                WorldSnapshotError::DanglingIndex {
                    section: "contacts",
                    index: 9,
                    len: 4,
                },
                &["contacts", "9", "4"],
            ),
            (
                WorldSnapshotError::SdfFieldCountMismatch {
                    snapshot: 2,
                    world: 3,
                },
                &["2", "3"],
            ),
            (
                WorldSnapshotError::CallbackCountMismatch {
                    section: "contact_modifiers",
                    snapshot: 6,
                    world: 7,
                },
                &["contact_modifiers", "6", "7"],
            ),
            (
                WorldSnapshotError::ParticipantMismatch(ParticipantMismatch::Count {
                    snapshot: 11,
                    world: 12,
                }),
                &["11", "12"],
            ),
            (
                WorldSnapshotError::ParticipantState {
                    index: 13,
                    error: StateError::InvalidValue,
                },
                &["13", "InvalidValue"],
            ),
            (
                WorldSnapshotError::FieldState(StateError::Length {
                    expected: 14,
                    found: 15,
                }),
                &["14", "15"],
            ),
            (
                WorldSnapshotError::SemanticsMismatch {
                    stored: [0xAB; 32],
                    expected: [0x01; 32],
                },
                &["semantics", &"ab".repeat(32), &"01".repeat(32)],
            ),
            (
                WorldSnapshotError::LawIdMismatch {
                    stored: [0x0F; 32],
                    expected: [0xF0; 32],
                },
                &["law id", &"0f".repeat(32), &"f0".repeat(32)],
            ),
        ];
        for (e, parts) in cases {
            let text = e.to_string();
            for p in parts {
                assert!(text.contains(p), "{e:?} -> {text:?} lacks {p:?}");
            }
        }
    }

    /// Header checks that do not depend on the format version: a blob
    /// shorter than a header, a wrong magic, non-zero reserved bytes, a
    /// declared payload longer than the blob, extra bytes after the
    /// checksum and a corrupted payload byte are all rejected, and the
    /// target world is left untouched each time.
    #[test]
    fn restore_rejects_malformed_headers_and_corruption() {
        let src = variant_world();
        let blob = src.snapshot_world();
        let mut t = PhysicsWorld::new(SolverConfig::default());
        let before = digest(&mut t);

        assert_eq!(
            t.restore_world(&blob[..10]),
            Err(WorldSnapshotError::Truncated)
        );

        let mut bad = blob.clone();
        bad[0] ^= 0xFF;
        assert_eq!(t.restore_world(&bad), Err(WorldSnapshotError::BadMagic));

        let mut bad = blob.clone();
        bad[6] = 1;
        assert_eq!(
            t.restore_world(&bad),
            Err(WorldSnapshotError::ReservedNotZero)
        );

        let mut bad = blob.clone();
        bad[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(t.restore_world(&bad), Err(WorldSnapshotError::Truncated));

        let mut bad = blob.clone();
        bad.extend_from_slice(&[0, 0, 0]);
        assert_eq!(
            t.restore_world(&bad),
            Err(WorldSnapshotError::TrailingBytes { extra: 3 })
        );

        let mut bad = blob.clone();
        bad[20] ^= 0x01;
        assert!(matches!(
            t.restore_world(&bad),
            Err(WorldSnapshotError::ChecksumMismatch { stored, computed }) if stored != computed
        ));

        assert_eq!(digest(&mut t), before);
        // control: the untouched blob restores
        assert!(t.restore_world(&blob).is_ok());
    }

    fn reader(data: &[u8]) -> super::R<'_> {
        super::R { data, pos: 0 }
    }

    /// The leaf readers reject an unknown tag in their own section.
    #[test]
    fn leaf_readers_reject_unknown_tags() {
        let inv = |section| Some(WorldSnapshotError::InvalidValue { section });
        assert_eq!(
            super::r_shape(&mut reader(&[6])).err(),
            inv("body_colliders")
        );
        assert_eq!(
            super::r_body_collider(&mut reader(&[3])).err(),
            inv("body_colliders")
        );
        // a compound with one child of unknown kind 4
        let mut w = super::W(Vec::new());
        w.u8(2);
        w.usize(1);
        w.u8(4);
        assert_eq!(
            super::r_body_collider(&mut reader(&w.0)).err(),
            inv("body_colliders")
        );
        assert_eq!(
            super::r_force_field(&mut reader(&[8])).err(),
            inv("force_fields")
        );
        assert_eq!(super::r_d6_motion(&mut reader(&[3])).err(), inv("joints"));
        assert_eq!(
            super::r_combine(&mut reader(&[4])).err(),
            inv("material_table")
        );
        assert_eq!(super::r_fault(&mut reader(&[5]), 4).err(), inv("fault"));
        assert_eq!(super::r_fault(&mut reader(&[6]), 5).err(), inv("fault"));
        // config: a valid encoding with its backend tag replaced
        let mut w = super::W(Vec::new());
        super::w_config(&mut w, &SolverConfig::default());
        *w.0.last_mut().expect("backend tag") = 2;
        assert_eq!(
            super::r_config(
                &mut reader(&w.0),
                PhysicsWorld::WORLD_SNAPSHOT_VERSION,
                None
            )
            .err(),
            inv("config")
        );
        // empty input is truncation, not a value error
        assert_eq!(
            super::r_shape(&mut reader(&[])).err(),
            Some(WorldSnapshotError::Truncated)
        );
    }

    /// A magnet is written with force field tag 7, the smallest tag no earlier kind uses, and the
    /// snapshot version did not move for it (6 is the version the per-second damping rates
    /// set). The release before magnets (`21be64af`) refused tag 7 as an unknown kind (`r_force_field(&[7])` was `InvalidValue { section: "force_fields" }` there),
    /// so that release refuses a snapshot holding a magnet instead of misreading it, and needs no
    /// new version to do so.
    #[test]
    fn a_magnet_takes_the_first_free_force_field_tag_and_the_version_stays() {
        // 7 came with the axis locks, 8 with the sleep rule as time, 9 with soft bodies,
        // 10 with the contact section, 11 with the cloth area constraint, 12 with the cloth
        // particles written between steps, 13 with the pinned targets set by `move_pin`;
        // none for a magnet
        assert_eq!(PhysicsWorld::WORLD_SNAPSHOT_VERSION, 13);
        let v = Vec3Fix::from_int;
        let one = Fix128::ONE;
        let older = [
            ForceField::Directional {
                direction: v(1, 0, 0),
                strength: one,
            },
            ForceField::Point {
                center: v(0, 1, 0),
                strength: one,
                repulsive: false,
                max_force: one,
            },
            ForceField::Drag { coefficient: one },
            ForceField::Buoyancy {
                surface_y: one,
                density: one,
                drag: one,
            },
            ForceField::Vortex {
                center: v(0, 0, 1),
                axis: v(0, 1, 0),
                strength: one,
                falloff_radius: one,
            },
            ForceField::Explosion {
                center: v(1, 1, 1),
                strength: one,
                radius: one,
                falloff_power: one,
            },
            ForceField::Magnetic {
                position: v(0, 3, 0),
                moment: v(0, 1, 0),
                strength: one,
            },
        ];
        let tag = |f: ForceField| {
            let mut w = super::W(Vec::new());
            super::w_force_field(&mut w, &ForceFieldInstance::new(f));
            w.0[0]
        };
        let older_tags: Vec<u8> = older.into_iter().map(tag).collect();
        assert_eq!(older_tags, (0..7).collect::<Vec<u8>>(), "the earlier kinds");
        let magnet = tag(ForceField::InducedDipole {
            position: v(0, 0, 0),
            moment: v(0, 1, 0),
            radius: one,
            material: 1,
            response: crate::electromagnetic::MagneticResponse {
                chi_eff: one,
                saturation_magnetization: one,
            },
            density: one,
        });
        assert_eq!(magnet, 7, "the first tag after the earlier kinds");
    }

    /// The fault codec round-trips every variant.
    #[test]
    fn fault_codec_round_trips_every_variant() {
        use crate::world_participant::{ParticipantFault, ParticipantKind, PortId, WorldFault};
        let faults = [
            None,
            Some(WorldFault::Participant {
                index: 3,
                kind: ParticipantKind::new(0xABCD),
                fault: ParticipantFault::InvalidState,
            }),
            Some(WorldFault::RigidOverflow),
            Some(WorldFault::ForceOutOfRange { body: 17 }),
            Some(WorldFault::FieldOutOfRange {
                field: PortId::new(9),
                index: 21,
            }),
            Some(WorldFault::Participant {
                index: 2,
                kind: ParticipantKind::new(0x1234),
                fault: ParticipantFault::Panicked,
            }),
            Some(WorldFault::Panicked),
        ];
        for f in faults {
            let mut w = super::W(Vec::new());
            super::w_fault(&mut w, f);
            let mut r = reader(&w.0);
            assert_eq!(
                super::r_fault(&mut r, PhysicsWorld::WORLD_SNAPSHOT_VERSION),
                Ok(f)
            );
            assert_eq!(r.pos, w.0.len(), "{f:?} reads exactly what it wrote");
        }
        // a participant fault with an unknown fault tag
        let mut w = super::W(Vec::new());
        w.u8(1);
        w.usize(0);
        w.u32(1);
        w.u8(0xEE);
        assert_eq!(
            super::r_fault(&mut reader(&w.0), PhysicsWorld::WORLD_SNAPSHOT_VERSION),
            Err(WorldSnapshotError::InvalidValue { section: "fault" })
        );
        // the panic faults do not exist in a version 4 blob
        for f in [
            Some(WorldFault::Panicked),
            Some(WorldFault::Participant {
                index: 0,
                kind: ParticipantKind::new(1),
                fault: ParticipantFault::Panicked,
            }),
        ] {
            let mut w = super::W(Vec::new());
            super::w_fault(&mut w, f);
            assert_eq!(
                super::r_fault(&mut reader(&w.0), 4),
                Err(WorldSnapshotError::InvalidValue { section: "fault" })
            );
        }
    }

    // Version 4 header identifiers. oracle: the identifiers computed apart
    // from the blob (`PHYSICS_SEMANTICS_ID`, `law_id` of the written world)
    // and the documented offsets.

    /// Recompute the trailing checksum so only the targeted check can fire.
    fn reseal(mut b: Vec<u8>) -> Vec<u8> {
        let n = b.len() - super::CHECKSUM_LEN;
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        super::super::fnv1a_fold(&mut h, &b[..n]);
        b[n..].copy_from_slice(&h.to_le_bytes());
        b
    }

    /// A world holding a cloth (version 9's section) and, after a few
    /// frames, contacts and touch sets (version 10's section).
    fn sectioned_world() -> PhysicsWorld {
        let mut w = variant_world();
        let rest = vec![v(20, 3, 0), v(21, 3, 0), v(20, 3, 1)];
        let mut cloth = crate::cloth::Cloth::from_mesh(rest.clone(), vec![[0, 1, 2]], Fix128::ONE);
        cloth.set_rest_positions(&rest).expect("the rest shape");
        w.add_cloth(cloth);
        w
    }

    /// `blob` as the version 9 writer wrote it: without version 10's contact
    /// section and its length, labelled 9.
    fn as_version_9(blob: &[u8]) -> Vec<u8> {
        let n = blob.len() - super::CHECKSUM_LEN;
        let mut len = [0u8; 8];
        len.copy_from_slice(&blob[n - 8..n]);
        let section = usize::try_from(u64::from_le_bytes(len)).expect("small");
        let mut b = blob[..n - 8 - section].to_vec();
        b.extend_from_slice(&[0u8; 8]);
        b[4..6].copy_from_slice(&9u16.to_le_bytes());
        let payload = (b.len() - super::HEADER_LEN_V4 - super::CHECKSUM_LEN) as u64;
        b[8..16].copy_from_slice(&payload.to_le_bytes());
        reseal(b)
    }

    /// A version 9 blob (a world with a cloth, before any contact: no point
    /// numbers, compliances at their defaults, no touch sets, speculative on)
    /// restores to the world it came from: written again it is the version 10
    /// blob of that world, bit for bit, and both step on identically.
    #[test]
    fn a_version_9_blob_restores_and_round_trips() {
        let w = sectioned_world();
        let current = w.snapshot_world();
        let v9 = as_version_9(&current);
        assert_eq!(&v9[4..6], &9u16.to_le_bytes());
        let mut t = PhysicsWorld::new(SolverConfig::default());
        t.restore_world(&v9).expect("a version 9 blob restores");
        assert_eq!(
            t.snapshot_world(),
            current,
            "written again: the current blob"
        );
        let mut a = sectioned_world();
        for _ in 0..30 {
            a.step(fx(1, 60));
            t.step(fx(1, 60));
        }
        assert_eq!(
            a.snapshot_world(),
            t.snapshot_world(),
            "they step on identically"
        );
    }

    /// A world holding a cloth with the triangle area constraint on (a 4×4 sheet, a
    /// corner pulled out over the first frames so the areas are away from rest).
    fn area_world() -> PhysicsWorld {
        let mut w = variant_world();
        let mut cloth =
            crate::cloth::Cloth::new_grid(v(20, 3, 0), Fix128::ONE, Fix128::ONE, 4, 4, fx(1, 100));
        // the reader rebuilds the constraints from the rest shape, so a cloth in a world
        // snapshot carries its rest positions (as `sectioned_world` does)
        let rest = cloth.positions.clone();
        cloth.set_rest_positions(&rest).expect("the rest shape");
        cloth.config.gravity = Vec3Fix::ZERO;
        cloth.pin(0);
        cloth.velocities[15] = v(1, 0, 1);
        cloth.set_area_constraint(fx(1, 1000));
        w.add_cloth(cloth);
        w
    }

    /// Version 11 carries a cloth's area constraint: a world restored from its blob has
    /// the same compliance and rest areas, writes the same blob, and steps on bit for bit
    /// as the world it came from.
    #[test]
    fn a_cloths_area_constraint_survives_the_world_snapshot() {
        let mut w = area_world();
        for _ in 0..10 {
            w.step(fx(1, 60));
        }
        let blob = w.snapshot_world();
        let mut t = PhysicsWorld::new(SolverConfig::default());
        t.restore_world(&blob).expect("the blob restores");
        assert_eq!(t.cloths[0].area_constraint(), Some(fx(1, 1000)));
        assert_eq!(t.snapshot_world(), blob, "written again: the same blob");
        for _ in 0..30 {
            w.step(fx(1, 60));
            t.step(fx(1, 60));
        }
        assert_eq!(
            w.cloths[0].positions, t.cloths[0].positions,
            "same trajectory"
        );
        assert_eq!(
            w.snapshot_world(),
            t.snapshot_world(),
            "they step on identically"
        );
    }

    /// `blob` relabelled with an earlier `version`, same bytes otherwise.
    fn relabelled(blob: &[u8], version: u16) -> Vec<u8> {
        let mut b = blob.to_vec();
        b[4..6].copy_from_slice(&version.to_le_bytes());
        reseal(b)
    }

    /// A version 10 blob has no area constraint: a cloth without one (its flag byte is
    /// the tether's bool) restores with the constraint off, and a blob labelled 10 whose
    /// flag byte carries the area bit is refused rather than misread.
    #[test]
    fn a_version_10_blob_restores_the_area_constraint_off_and_refuses_the_area_bit() {
        let plain = sectioned_world();
        let v10 = relabelled(&plain.snapshot_world(), 10);
        let mut t = PhysicsWorld::new(SolverConfig::default());
        t.restore_world(&v10).expect("a version 10 blob restores");
        assert_eq!(t.cloths[0].area_constraint(), None);
        let with_area = relabelled(&area_world().snapshot_world(), 10);
        let mut u = PhysicsWorld::new(SolverConfig::default());
        assert_eq!(
            u.restore_world(&with_area),
            Err(WorldSnapshotError::InvalidValue { section: "cloths" })
        );
    }

    /// The sectioned cloth with particle 0 pinned, after 3 frames: `(written,
    /// teleported)`, where `written` then has particle 0 written to a new point between
    /// steps (to be swept by the next step) and `teleported` has it moved there by
    /// [`crate::cloth::Cloth::teleport_pins`] (taken as done, not swept).
    fn pin_written_worlds() -> (PhysicsWorld, PhysicsWorld) {
        let build = || {
            let mut w = sectioned_world();
            w.cloths[0].pin(0);
            for _ in 0..3 {
                w.step(fx(1, 60));
            }
            w
        };
        let (mut written, mut teleported) = (build(), build());
        let to = written.cloths[0].positions[0] + v(0, 0, 1) * fx(1, 10);
        written.cloths[0].positions[0] = to;
        teleported.cloths[0].teleport_pins(&[(0, to)]);
        (written, teleported)
    }

    /// A pinned particle written between steps is saved with where the last step left
    /// it: the world snapshot and the rollback state both restore the same cloth (digest
    /// and pending list), and the restored world sweeps it the same way on the next step.
    /// oracle: the source world itself, stepped once; the teleported twin shows the
    /// sweep changes the step (else the check would not see a dropped list).
    #[test]
    fn a_pin_written_between_steps_restores_the_same_sweep() {
        let (mut w, mut tele) = pin_written_worlds();
        let pending = w.cloths[0].pending_writes();
        assert_eq!(pending.len(), 1, "one particle written between steps");
        assert!(tele.cloths[0].pending_writes().is_empty());
        let d = w.cloths[0].state_digest();
        let mut t = PhysicsWorld::new(SolverConfig::default());
        t.restore_world(&w.snapshot_world()).expect("restore");
        assert_eq!(t.cloths[0].pending_writes(), pending);
        assert_eq!(t.cloths[0].state_digest(), d);
        let saved = w.serialize_state();
        w.step(fx(1, 60));
        let after = w.cloths[0].state_digest();
        assert!(w.deserialize_state(&saved), "the rollback applies");
        assert_eq!(w.cloths[0].pending_writes(), pending);
        assert_eq!(w.cloths[0].state_digest(), d);
        w.step(fx(1, 60));
        t.step(fx(1, 60));
        tele.step(fx(1, 60));
        assert_eq!(w.cloths[0].state_digest(), after, "rollback then step");
        assert_eq!(t.cloths[0].state_digest(), after, "snapshot then step");
        assert_ne!(
            tele.cloths[0].state_digest(),
            after,
            "the sweep changes the step"
        );
    }

    /// The writers name the format by what they hold: the world snapshot says 12 and the
    /// rollback state 8 only when a cloth holds a particle written between steps, and
    /// otherwise 11 and 7, whose bytes are the formats before the list (the written
    /// world restores its list from both; the teleported twin holds none).
    #[test]
    fn the_writers_say_the_later_version_only_with_a_written_particle() {
        let (w, tele) = pin_written_worlds();
        let (ws, ts) = (w.snapshot_world(), tele.snapshot_world());
        assert_eq!(&ws[4..6], &12u16.to_le_bytes());
        assert_eq!(&ts[4..6], &11u16.to_le_bytes());
        assert_eq!(PhysicsWorld::state_version(&w.serialize_state()), Some(8));
        assert_eq!(
            PhysicsWorld::state_version(&tele.serialize_state()),
            Some(7)
        );
        // the version 7 blob carries no list at all: the written world's blob is the
        // teleported one plus its list (count `u64`, index `u64`, position 3 × `Fix128`)
        assert_eq!(
            w.serialize_state().len(),
            tele.serialize_state().len() + 8 + 8 + 48
        );
    }

    /// The sectioned cloth with particle 0 pinned after 3 frames, then moved by
    /// [`crate::cloth::Cloth::move_pin`] to the same point `pin_written_worlds` writes it
    /// to: `(moved, target)`.
    fn pin_moved_world() -> (PhysicsWorld, Vec3Fix) {
        let mut w = sectioned_world();
        w.cloths[0].pin(0);
        for _ in 0..3 {
            w.step(fx(1, 60));
        }
        let to = w.cloths[0].positions[0] + v(0, 0, 1) * fx(1, 10);
        w.cloths[0].move_pin(0, to).expect("particle 0 is pinned");
        (w, to)
    }

    /// The `move_pin` targets are state: the world snapshot and the rollback state
    /// restore them (record and digest), and the restored worlds step to the source's
    /// bits. Content naming: only a world holding a target writes 13 / 9; the raw-written
    /// twin (holds a move: no) still writes 12 / 8, and its bytes are those of the moved
    /// world less the list (count `u64` + index `u64` + target 3 × `Fix128` in the
    /// snapshot; likewise in the rollback state).
    #[test]
    fn a_move_pin_target_is_saved_restored_and_names_the_later_versions() {
        let (mut w, to) = pin_moved_world();
        let (raw, _) = pin_written_worlds();
        assert_eq!(w.cloths[0].pin_moves(), &[(0, to)]);
        assert!(raw.cloths[0].pin_moves().is_empty());
        let (ws, rs) = (w.snapshot_world(), raw.snapshot_world());
        assert_eq!(&ws[4..6], &13u16.to_le_bytes(), "holds a move: yes");
        assert_eq!(&rs[4..6], &12u16.to_le_bytes(), "holds a move: no");
        assert_eq!(ws.len(), rs.len() + 8 + 8 + 48);
        assert_eq!(PhysicsWorld::state_version(&w.serialize_state()), Some(9));
        assert_eq!(PhysicsWorld::state_version(&raw.serialize_state()), Some(8));
        assert_eq!(
            w.serialize_state().len(),
            raw.serialize_state().len() + 8 + 8 + 48
        );
        // the moved and the raw-written cloth differ only in the record
        assert_eq!(w.cloths[0].positions, raw.cloths[0].positions);
        assert_ne!(w.cloths[0].state_digest(), raw.cloths[0].state_digest());
        let d = w.cloths[0].state_digest();
        let mut t = PhysicsWorld::new(SolverConfig::default());
        t.restore_world(&ws).expect("restore");
        assert_eq!(t.cloths[0].pin_moves(), &[(0, to)]);
        assert_eq!(t.cloths[0].state_digest(), d);
        let saved = w.serialize_state();
        w.step(fx(1, 60));
        let after = w.cloths[0].state_digest();
        assert!(
            w.cloths[0].pin_moves().is_empty(),
            "the step clears the record"
        );
        assert!(w.deserialize_state(&saved), "the rollback applies");
        assert_eq!(w.cloths[0].pin_moves(), &[(0, to)]);
        assert_eq!(w.cloths[0].state_digest(), d);
        w.step(fx(1, 60));
        t.step(fx(1, 60));
        assert_eq!(w.cloths[0].state_digest(), after, "rollback then step");
        assert_eq!(t.cloths[0].state_digest(), after, "snapshot then step");
    }

    /// Version 9 writes the move list for every cloth once any cloth holds a target
    /// (`PhysicsWorld::serialize_state`), so a cloth without one gets a count of 0: that
    /// count is written, and the reader takes it (it refuses 0 only where no writer emits
    /// it, the participant's state). Two cloths, a target on the second: the state is the
    /// version 8 state plus 8 bytes (the first cloth's count) plus 8 + 8 + 48 (the second's
    /// count, index and target), and it rolls back with both records as they were.
    #[test]
    fn a_cloth_without_a_target_writes_and_reads_a_count_of_0() {
        let two = || {
            let mut w = sectioned_world();
            let rest = vec![v(30, 3, 0), v(31, 3, 0), v(30, 3, 1)];
            let mut c = crate::cloth::Cloth::from_mesh(rest.clone(), vec![[0, 1, 2]], Fix128::ONE);
            c.set_rest_positions(&rest).expect("the rest shape");
            w.add_cloth(c);
            let k = w.cloths.len();
            w.cloths[k - 1].pin(0);
            for _ in 0..3 {
                w.step(fx(1, 60));
            }
            w
        };
        let (mut w, raw) = (two(), two());
        let k = w.cloths.len();
        assert_eq!(k, 2, "the sectioned cloth and the moved one");
        let to = w.cloths[k - 1].positions[0] + v(0, 0, 1) * fx(1, 10);
        w.cloths[k - 1].move_pin(0, to).expect("pinned");
        let mut raw = raw;
        raw.cloths[k - 1].positions[0] = to;
        assert!(w.cloths[..k - 1].iter().all(|c| c.pin_moves().is_empty()));
        let (saved, plain) = (w.serialize_state(), raw.serialize_state());
        assert_eq!(PhysicsWorld::state_version(&saved), Some(9));
        assert_eq!(PhysicsWorld::state_version(&plain), Some(8));
        assert_eq!(saved.len(), plain.len() + 8 * (k - 1) + 8 + 8 + 48);
        let d: Vec<_> = w.cloths.iter().map(|c| c.state_digest()).collect();
        w.step(fx(1, 60));
        assert!(w.deserialize_state(&saved), "a count of 0 is read");
        assert!(w.cloths[..k - 1].iter().all(|c| c.pin_moves().is_empty()));
        assert_eq!(w.cloths[k - 1].pin_moves(), &[(0, to)]);
        let back: Vec<_> = w.cloths.iter().map(|c| c.state_digest()).collect();
        assert_eq!(back, d);
    }

    /// Records the API can reach and no reader may refuse: particle 0 unpinned after
    /// `move_pin`, and written again to its last-step end (so not pending, target ≠
    /// position). Each restores with the record as it was and the same digest.
    #[test]
    fn a_record_left_by_later_writes_restores_as_it_was() {
        let unpinned = {
            let (mut w, _) = pin_moved_world();
            w.cloths[0].inv_masses[0] = fx(1, 1);
            w
        };
        let written_back = {
            let (mut w, _) = pin_moved_world();
            // where the last step left it: the same world, not moved
            let end = {
                let mut u = sectioned_world();
                u.cloths[0].pin(0);
                for _ in 0..3 {
                    u.step(fx(1, 60));
                }
                u.cloths[0].positions[0]
            };
            w.cloths[0].positions[0] = end;
            assert!(w.cloths[0].pending_writes().is_empty(), "nothing pending");
            w
        };
        for (name, mut w) in [("unpinned", unpinned), ("written back", written_back)] {
            let (rec, d) = (w.cloths[0].pin_moves().to_vec(), w.cloths[0].state_digest());
            assert_eq!(rec.len(), 1, "{name}");
            let mut t = PhysicsWorld::new(SolverConfig::default());
            t.restore_world(&w.snapshot_world())
                .unwrap_or_else(|e| panic!("{name}: snapshot refused: {e:?}"));
            assert_eq!(t.cloths[0].pin_moves(), &rec[..], "{name}");
            assert_eq!(t.cloths[0].state_digest(), d, "{name}");
            let saved = w.serialize_state();
            w.step(fx(1, 60));
            assert!(w.deserialize_state(&saved), "{name}: rollback refused");
            assert_eq!(w.cloths[0].pin_moves(), &rec[..], "{name}");
            assert_eq!(w.cloths[0].state_digest(), d, "{name}");
        }
    }

    /// A record no state can hold is refused by both readers, and nothing is written:
    /// an index out of range, two entries out of order, the same index twice, and (in the
    /// snapshot) a zero count under bit 3. The record is set directly (the writers copy
    /// it as is), so the readers are what refuses it.
    #[test]
    fn a_malformed_move_record_is_refused_and_writes_nothing() {
        let (w, to) = pin_moved_world();
        let n = w.cloths[0].positions.len();
        let bad_records: [(&str, Vec<(usize, Vec3Fix)>); 3] = [
            ("out of range", vec![(n, to)]),
            ("not ascending", vec![(1, to), (0, to)]),
            ("duplicate", vec![(0, to), (0, to)]),
        ];
        for (name, rec) in bad_records {
            let mut bad = pin_moved_world().0;
            bad.cloths[0].restore_pin_moves(rec);
            let mut t = pin_moved_world().0;
            let before = t.snapshot_world();
            assert_eq!(
                t.restore_world(&bad.snapshot_world()),
                Err(WorldSnapshotError::InvalidValue { section: "cloths" }),
                "{name}: snapshot"
            );
            assert_eq!(t.snapshot_world(), before, "{name}: snapshot wrote");
            assert!(
                !t.deserialize_state(&bad.serialize_state()),
                "{name}: rollback"
            );
            assert_eq!(t.snapshot_world(), before, "{name}: rollback wrote");
        }
        // a zero count under bit 3: the list's count (1) patched to 0 in a sealed blob
        let blob = w.snapshot_world();
        // count `u64` 1, index `u64` 0, then the target as the writer encodes a point
        // (per axis the high then the low word, little-endian)
        let mut pat = Vec::new();
        pat.extend_from_slice(&1u64.to_le_bytes());
        pat.extend_from_slice(&0u64.to_le_bytes());
        for c in [to.x, to.y, to.z] {
            pat.extend_from_slice(&c.hi.to_le_bytes());
            pat.extend_from_slice(&c.lo.to_le_bytes());
        }
        let at = blob
            .windows(pat.len())
            .position(|x| x == &pat[..])
            .expect("the list is in the blob");
        assert_eq!(
            blob.windows(pat.len()).filter(|x| *x == &pat[..]).count(),
            1,
            "the list is found once"
        );
        // the entry is cut out as well, so the blob is well formed but for the count: only
        // the refusal of an empty list under bit 3 can refuse it
        let mut zero = blob[..at].to_vec();
        zero.extend_from_slice(&0u64.to_le_bytes());
        zero.extend_from_slice(&blob[at + pat.len()..]);
        // the header's payload length (bytes 8..16) loses the entry's 56 bytes
        let len = u64::from_le_bytes(zero[8..16].try_into().unwrap()) - (pat.len() as u64 - 8);
        zero[8..16].copy_from_slice(&len.to_le_bytes());
        let mut t = pin_moved_world().0;
        let before = t.snapshot_world();
        assert_eq!(
            t.restore_world(&reseal(zero)),
            Err(WorldSnapshotError::InvalidValue { section: "cloths" })
        );
        assert_eq!(t.snapshot_world(), before, "zero count: wrote");
    }

    /// A blob without the list (rollback version 7) read into a world whose cloth holds
    /// written particles, one pinned and one free, leaves none pending: every particle's
    /// last-step end is put at its restored position, free particles included.
    #[test]
    fn a_blob_without_the_list_restores_every_particle_as_its_own_end() {
        let (mut w, tele) = pin_written_worlds();
        let free = w.cloths[0].positions.len() - 1;
        assert!(
            w.cloths[0].inv_masses[free] > Fix128::ZERO,
            "the last particle is free"
        );
        let shift = v(0, 0, 1) * fx(1, 20);
        w.cloths[0].positions[free] = w.cloths[0].positions[free] + shift;
        let held: Vec<usize> = w.cloths[0].pending_writes().iter().map(|p| p.0).collect();
        assert_eq!(held, vec![0, free], "a pinned and a free particle written");
        let old = tele.serialize_state();
        assert_eq!(PhysicsWorld::state_version(&old), Some(7));
        assert!(w.deserialize_state(&old), "a version 7 blob applies");
        assert!(w.cloths[0].pending_writes().is_empty());
        assert_eq!(w.cloths[0].positions, tele.cloths[0].positions);
    }

    /// An older blob (version 11) has no list of written particles: its cloth restores
    /// with each particle's last-step end at its position, so a write saved between steps
    /// is taken as done (the teleported twin, not swept). A blob labelled 11 that carries
    /// the list (bit 2) is refused rather than read without it.
    #[test]
    fn a_version_11_blob_takes_a_write_as_done_and_refuses_the_written_bit() {
        let (w, mut tele) = pin_written_worlds();
        let mut t = PhysicsWorld::new(SolverConfig::default());
        t.restore_world(&relabelled(&tele.snapshot_world(), 11))
            .expect("a version 11 blob restores");
        assert!(t.cloths[0].pending_writes().is_empty());
        assert_eq!(t.cloths[0].positions[0], w.cloths[0].positions[0]);
        assert_eq!(t.cloths[0].state_digest(), tele.cloths[0].state_digest());
        t.step(fx(1, 60));
        tele.step(fx(1, 60));
        assert_eq!(t.cloths[0].state_digest(), tele.cloths[0].state_digest());
        let mut u = PhysicsWorld::new(SolverConfig::default());
        assert_eq!(
            u.restore_world(&relabelled(&w.snapshot_world(), 11)),
            Err(WorldSnapshotError::InvalidValue { section: "cloths" })
        );
    }

    /// A version 10 blob whose contact section is cut short, or whose recorded
    /// section length is not the section's, is refused (after the world held
    /// contacts and touch sets, so the section has content).
    #[test]
    fn a_damaged_contact_section_is_refused() {
        let mut w = sectioned_world();
        for _ in 0..20 {
            w.step(fx(1, 60));
        }
        let blob = w.snapshot_world();
        let n = blob.len() - super::CHECKSUM_LEN;
        let mut len = [0u8; 8];
        len.copy_from_slice(&blob[n - 8..n]);
        assert!(u64::from_le_bytes(len) > 1, "the section has content");
        let mut t = PhysicsWorld::new(SolverConfig::default());
        t.restore_world(&blob).expect("the intact blob restores");
        // the recorded length off by one
        let mut wrong = blob.clone();
        wrong[n - 8] ^= 1;
        assert!(
            t.restore_world(&reseal(wrong)).is_err(),
            "a wrong section length"
        );
        // the section cut by 4 bytes (the payload length kept consistent)
        let mut cut = blob[..n - 12].to_vec();
        cut.extend_from_slice(&blob[n - 8..]);
        let payload = (cut.len() - super::HEADER_LEN_V4) as u64;
        cut[8..16].copy_from_slice(&payload.to_le_bytes());
        assert!(t.restore_world(&reseal(cut)).is_err(), "a cut section");
    }

    /// A body moved from outside the step since the last substep (a raw write
    /// of its position) is named in the version 10 flags with the pose the
    /// dynamics left it at: the restored world finds it displaced as the source
    /// world does, keeps the same recorded poses, and writes the same blob.
    /// Without such a body the flags byte is the speculative bit alone (`0`).
    #[test]
    fn a_body_moved_from_outside_the_step_is_saved_as_moved() {
        let mut w = sectioned_world();
        for _ in 0..20 {
            w.step(fx(1, 60));
        }
        let still = w.snapshot_world();
        let n = still.len() - super::CHECKSUM_LEN;
        assert_eq!(still[n - 9], 0, "no body moved: the flags byte as before");
        let moved = w
            .bodies
            .iter()
            .position(|b| b.is_dynamic())
            .expect("a dynamic body");
        w.bodies[moved].position.y = w.bodies[moved].position.y + Fix128::from_ratio(1, 10);
        assert!(w.displaced_since_substep(moved));
        let blob = w.snapshot_world();
        let mut t = PhysicsWorld::new(SolverConfig::default());
        t.restore_world(&blob).expect("restores");
        assert!(t.displaced_since_substep(moved));
        assert_eq!(t.substep_end_poses, w.substep_end_poses);
        assert_eq!(t.snapshot_world(), blob, "round trip");
    }

    /// A joint added from outside the step since the last substep is named in
    /// the version 10 flags (bit 2): the restored world settles it as the source
    /// world does, so both step to the same bits, and writes the same blob.
    /// Without such a joint the bit is clear. A list naming a joint that is not
    /// there, out of order or empty, is refused.
    #[test]
    fn a_joint_added_since_the_last_substep_is_saved_as_unsettled() {
        let mut w = sectioned_world();
        for _ in 0..20 {
            w.step(fx(1, 60));
        }
        let n = w.snapshot_world().len() - super::CHECKSUM_LEN;
        assert_eq!(
            w.snapshot_world()[n - 9] & 4,
            0,
            "no joint added: bit 2 clear"
        );
        let dynamic: Vec<usize> = (0..w.bodies.len())
            .filter(|&i| w.bodies[i].is_dynamic())
            .take(2)
            .collect();
        assert_eq!(dynamic.len(), 2, "two dynamic bodies");
        let k = w.add_joint(Joint::Ball(crate::joint::BallJoint::new(
            dynamic[0],
            dynamic[1],
            Vec3Fix::ZERO,
            Vec3Fix::ZERO,
        )));
        assert!(w.joint_changed_since_substep(k));
        let blob = w.snapshot_world();
        let mut t = PhysicsWorld::new(SolverConfig::default());
        t.restore_world(&blob).expect("restores");
        assert!(
            t.joint_changed_since_substep(k),
            "the restored joint is settled"
        );
        assert_eq!(t.snapshot_world(), blob, "round trip");
        for _ in 0..3 {
            w.step(fx(1, 60));
            t.step(fx(1, 60));
        }
        assert_eq!(
            t.state_digest(),
            w.state_digest(),
            "the restored world steps apart"
        );
        assert!(
            !w.joint_changed_since_substep(k),
            "a stepped joint is settled"
        );

        // the list is the last thing before the section length: [count, index]
        let n = blob.len() - super::CHECKSUM_LEN;
        let at = n - 8 - 16;
        assert_eq!(blob[at..at + 8], 1u64.to_le_bytes(), "one joint named");
        for (count, index) in [(1u64, 99u64), (0, k as u64)] {
            let mut bad = blob[..n].to_vec();
            bad[at..at + 8].copy_from_slice(&count.to_le_bytes());
            bad[at + 8..at + 16].copy_from_slice(&index.to_le_bytes());
            bad.extend_from_slice(&[0u8; super::CHECKSUM_LEN]);
            assert!(
                t.restore_world(&reseal(bad)).is_err(),
                "count {count} index {index} restored"
            );
        }
    }

    /// A blob written before version 10 carries no memory of the last substep:
    /// every body restores as left there by the dynamics (none displaced), even
    /// when the source world held a moved body.
    #[test]
    fn a_version_9_blob_restores_with_no_body_moved() {
        let mut w = sectioned_world();
        for _ in 0..20 {
            w.step(fx(1, 60));
        }
        let moved = w
            .bodies
            .iter()
            .position(|b| b.is_dynamic())
            .expect("a dynamic body");
        w.bodies[moved].position.y = w.bodies[moved].position.y + Fix128::from_ratio(1, 10);
        let blob = w.snapshot_world();
        // version 9: drop the contact section and its length, set the version
        let n = blob.len() - super::CHECKSUM_LEN;
        let mut len = [0u8; 8];
        len.copy_from_slice(&blob[n - 8..n]);
        let section = usize::try_from(u64::from_le_bytes(len)).expect("small");
        let mut old = blob[..n - 8 - section].to_vec();
        old.extend_from_slice(&[0u8; super::CHECKSUM_LEN]);
        old[4..6].copy_from_slice(&9u16.to_le_bytes());
        let payload = (old.len() - super::CHECKSUM_LEN - super::HEADER_LEN_V4) as u64;
        old[8..16].copy_from_slice(&payload.to_le_bytes());
        let mut t = PhysicsWorld::new(SolverConfig::default());
        t.restore_world(&reseal(old))
            .expect("the version 9 blob restores");
        assert!(!t.displaced_since_substep(moved), "no memory: not moved");
        assert!((0..t.bodies.len()).all(|i| !t.displaced_since_substep(i)));
    }

    /// A flags byte with a bit other than 0 and 1, or bit 1 with an empty list,
    /// is refused with a typed error, not read past.
    #[test]
    fn unknown_contact_flags_are_refused() {
        let mut w = sectioned_world();
        for _ in 0..20 {
            w.step(fx(1, 60));
        }
        let blob = w.snapshot_world();
        let n = blob.len() - super::CHECKSUM_LEN;
        let mut t = PhysicsWorld::new(SolverConfig::default());
        for flags in [8u8, 0x80] {
            let mut bad = blob.clone();
            bad[n - 9] = flags;
            assert!(
                matches!(
                    t.restore_world(&reseal(bad)),
                    Err(WorldSnapshotError::InvalidValue { .. })
                ),
                "flags {flags:#x}"
            );
        }
        // bit 1 with a count of 0: the list is there but names no body
        let mut empty = blob[..n - 8].to_vec();
        let at = empty.len() - 1;
        empty[at] = 2;
        empty.extend_from_slice(&0u64.to_le_bytes());
        let section = {
            let mut l = [0u8; 8];
            l.copy_from_slice(&blob[n - 8..n]);
            u64::from_le_bytes(l) + 8
        };
        empty.extend_from_slice(&section.to_le_bytes());
        empty.extend_from_slice(&[0u8; super::CHECKSUM_LEN]);
        let payload = (empty.len() - super::CHECKSUM_LEN - super::HEADER_LEN_V4) as u64;
        empty[8..16].copy_from_slice(&payload.to_le_bytes());
        assert!(matches!(
            t.restore_world(&reseal(empty)),
            Err(WorldSnapshotError::InvalidValue { .. })
        ));
    }

    /// A material with a contact compliance other than the default is written
    /// in the version 10 contact section and comes back: the restored world's
    /// table holds the same compliance and writes the same blob.
    #[test]
    fn a_material_contact_compliance_round_trips() {
        let mut w = sectioned_world();
        let soft = crate::material::PhysicsMaterial::default()
            .with_contact_compliance(Fix128::from_ratio(1, 1 << 20));
        let id = w.material_table.register(soft);
        let first = w
            .bodies
            .iter()
            .position(|b| b.is_dynamic())
            .expect("a dynamic body");
        w.set_body_material(first, id);
        for _ in 0..5 {
            w.step(fx(1, 60));
        }
        let blob = w.snapshot_world();
        let mut t = PhysicsWorld::new(SolverConfig::default());
        t.restore_world(&blob).expect("restores");
        let find = |w: &PhysicsWorld| {
            w.material_table
                .materials
                .iter()
                .find(|m| m.id == id)
                .map(|m| m.contact_compliance)
        };
        assert_eq!(find(&t), Some(Fix128::from_ratio(1, 1 << 20)));
        assert_eq!(t.snapshot_world(), blob, "round trip");
    }

    fn header_id(b: &[u8], at: usize) -> [u8; 32] {
        b[at..at + 32].try_into().expect("32 bytes")
    }

    #[test]
    fn version_4_header_layout() {
        use crate::semantics::PHYSICS_SEMANTICS_ID;
        assert_eq!(super::HEADER_LEN_V4, 80);
        assert_eq!((super::SEMANTICS_ID_AT, super::LAW_ID_AT), (16, 48));
        assert_eq!(super::header_len(1), 16);
        assert_eq!(super::header_len(3), 16);
        assert_eq!(super::header_len(4), 80);
        assert_eq!(super::header_len(5), 80);
        assert_eq!(super::header_len(6), 80);
        let w = variant_world();
        let b = w.snapshot_world();
        // no cloth particle written between steps: the version 11 bytes
        assert_eq!(&b[4..6], &11u16.to_le_bytes());
        assert_eq!(super::header_len(7), 80);
        assert_eq!(super::header_len(8), 80);
        assert_eq!(super::header_len(9), 80);
        assert_eq!(super::header_len(10), 80);
        assert_eq!(super::header_len(11), 80);
        assert_eq!(super::header_len(12), 80);
        assert_eq!(super::header_len(13), 80);
        assert_eq!(PhysicsWorld::WORLD_SNAPSHOT_VERSION, 13);
        assert_eq!(header_id(&b, 16), PHYSICS_SEMANTICS_ID);
        assert_eq!(header_id(&b, 48), w.law_id(&PHYSICS_SEMANTICS_ID));
        let len = u64::from_le_bytes(b[8..16].try_into().expect("8 bytes")) as usize;
        assert_eq!(len, b.len() - 80 - 8);
    }

    #[test]
    fn law_check_covers_every_case() {
        use super::{law_check, LawCheck, PHYSICS_SEMANTICS_ID};
        let (s, l) = (PHYSICS_SEMANTICS_ID, [2u8; 32]);
        let other = [3u8; 32];
        // the current semantics never asks the target for its law id
        let unused = |_: &[u8; 32]| -> [u8; 32] { panic!("law id asked for") };
        assert_eq!(law_check(None, None, unused), Ok(LawCheck::Unpinned));
        assert_eq!(
            law_check(None, Some(&other), unused),
            Ok(LawCheck::Unpinned)
        );
        assert_eq!(
            law_check(Some((s, l)), None, unused),
            Ok(LawCheck::SemanticsVerified)
        );
        assert_eq!(
            law_check(Some((s, l)), Some(&l), unused),
            Ok(LawCheck::Verified)
        );
        assert_eq!(
            law_check(Some((s, l)), Some(&other), unused),
            Err(WorldSnapshotError::LawIdMismatch {
                stored: l,
                expected: other
            })
        );

        // an earlier semantics `p`: the target's law id is `[4]` under the
        // current semantics and `[5]` under `p`
        let p = [9u8; 32];
        let (now, then) = ([4u8; 32], [5u8; 32]);
        let target = |id: &[u8; 32]| {
            if *id == PHYSICS_SEMANTICS_ID {
                now
            } else {
                assert_eq!(*id, p);
                then
            }
        };
        assert_eq!(
            law_check(Some((p, then)), None, target),
            Ok(LawCheck::SemanticsPrevious)
        );
        assert_eq!(
            law_check(Some((p, then)), Some(&now), target),
            Ok(LawCheck::VerifiedUnderPrevious)
        );
        // `expected` is not the target's own current law id
        assert_eq!(
            law_check(Some((p, then)), Some(&other), target),
            Err(WorldSnapshotError::LawIdMismatch {
                stored: then,
                expected: other
            })
        );
        // the header is not the target's law id under `p`
        assert_eq!(
            law_check(Some((p, other)), Some(&now), target),
            Err(WorldSnapshotError::LawIdMismatch {
                stored: other,
                expected: then
            })
        );
        // the header holding the current-semantics id is not accepted either
        assert_eq!(
            law_check(Some((p, now)), Some(&now), target),
            Err(WorldSnapshotError::LawIdMismatch {
                stored: now,
                expected: then
            })
        );
    }

    /// A foreign `semantics_id` (checksum recomputed) is refused after the
    /// checksum, before anything is read; a changed `law_id` is refused only
    /// against an expected one; the next version is unsupported; the target
    /// is untouched in every case.
    #[test]
    fn version_4_identifier_checks() {
        use super::LawCheck;
        use crate::semantics::PHYSICS_SEMANTICS_ID;
        let src = variant_world();
        let blob = src.snapshot_world();
        let law = src.law_id(&PHYSICS_SEMANTICS_ID);
        let mut t = PhysicsWorld::new(SolverConfig::default());
        let before = digest(&mut t);

        let mut x = blob.clone();
        x[16 + 7] ^= 0x40;
        let x = reseal(x);
        let foreign = WorldSnapshotError::SemanticsMismatch {
            stored: header_id(&x, 16),
            expected: PHYSICS_SEMANTICS_ID,
        };
        assert_eq!(t.restore_world(&x), Err(foreign));
        assert_eq!(
            t.restore_world_checked(&x, Some(&law), crate::solver::LegacyPolicy::AcceptUnpinned),
            Err(foreign)
        );

        let mut x = blob.clone();
        x[48 + 3] ^= 0x02;
        let x = reseal(x);
        assert_eq!(
            t.restore_world_checked(&x, Some(&law), crate::solver::LegacyPolicy::AcceptUnpinned),
            Err(WorldSnapshotError::LawIdMismatch {
                stored: header_id(&x, 48),
                expected: law
            })
        );

        // the version after the current one
        let next = PhysicsWorld::WORLD_SNAPSHOT_VERSION + 1;
        let mut x = blob.clone();
        x[4..6].copy_from_slice(&next.to_le_bytes());
        assert_eq!(
            t.restore_world(&reseal(x)),
            Err(WorldSnapshotError::UnsupportedVersion {
                found: next,
                supported: PhysicsWorld::WORLD_SNAPSHOT_VERSION
            })
        );
        // a version 4 header cut inside its identifiers
        assert_eq!(
            t.restore_world(&blob[..60]),
            Err(WorldSnapshotError::Truncated)
        );
        assert_eq!(digest(&mut t), before);

        assert_eq!(
            t.restore_world_checked(&blob, None, crate::solver::LegacyPolicy::AcceptUnpinned),
            Ok(LawCheck::SemanticsVerified)
        );
        let mut t = PhysicsWorld::new(SolverConfig::default());
        assert_eq!(
            t.restore_world_checked(
                &blob,
                Some(&law),
                crate::solver::LegacyPolicy::AcceptUnpinned
            ),
            Ok(LawCheck::Verified)
        );
    }

    /// The `variant_world` blob in the form an older writer (`version` 1 to 5)
    /// gave it: the current payload with every damping slot (the config's and
    /// each body's linear and angular one) holding `retention` per step where
    /// version 6 holds a rate per second, under a 16-byte header for version
    /// 1 to 3 and the current 80-byte one (identifiers kept) for 4 and 5.
    ///
    /// The slots are found by writing the same world with a sentinel rate in
    /// each and taking the offsets where the sentinel's bytes appear; their
    /// count is checked, so a slot the writer moves or adds cannot be missed.
    /// `variant_world` itself holds rate 0 everywhere, so with `retention` 1
    /// the result is a faithful older blob of exactly that world.
    fn legacy_form(version: u16, retention: Fix128) -> Vec<u8> {
        assert!((1..=5).contains(&version));
        let sleepy_bodies = variant_world().bodies.len();
        let plain = variant_world().snapshot_world();
        let mut marked = variant_world();
        let sentinel = fx(987_654_321, 1_000_003);
        marked.config.damping_rate = sentinel;
        for b in &mut marked.bodies {
            b.linear_damping_rate = sentinel;
            b.angular_damping_rate = sentinel;
        }
        let slots = 1 + 2 * marked.bodies.len();
        let marked = marked.snapshot_world();
        assert_eq!(marked.len(), plain.len());
        let bytes = |x: Fix128| {
            let mut w = super::W(Vec::new());
            w.fix(x);
            w.0
        };
        let (needle, with) = (bytes(sentinel), bytes(retention));
        let mut payload = plain[80..].to_vec();
        let hits: Vec<usize> = marked[80..]
            .windows(16)
            .enumerate()
            .filter(|(_, w)| *w == needle.as_slice())
            .map(|(i, _)| i)
            .collect();
        assert_eq!(hits.len(), slots, "damping slots found: {hits:?}");
        for at in hits {
            assert!(
                payload[at..at + 16].iter().all(|&x| x == 0),
                "slot holds rate 0"
            );
            payload[at..at + 16].copy_from_slice(&with);
        }
        // version 10 appends its contact section and the section's length (u64)
        // before the checksum: drop both
        let n = payload.len();
        let mut len = [0u8; 8];
        len.copy_from_slice(&payload[n - 16..n - 8]);
        let section = usize::try_from(u64::from_le_bytes(len)).expect("small");
        payload.drain(n - 16 - section..n - 8);
        // version 8 always writes the axis-lock count (u64) and version 9 appends
        // the cloth section (count u64 + next grab id u32) before the checksum: a
        // world without locks or cloths ends in 20 zero bytes that versions 1 to 6
        // do not have
        let n = payload.len();
        assert!(
            payload[n - 28..n - 8].iter().all(|&x| x == 0),
            "empty lock and cloth sections"
        );
        payload.drain(n - 28..n - 8);
        // Version 8 holds the sleep rule and each body's idle time as `Fix128`
        // seconds where versions 1 to 7 held step counts (`u32`): find those
        // slots the same way and shrink each to the count at a 1/60 s step.
        let mut sleepy = variant_world();
        let t_sentinel = fx(123_456_789, 1_000_003);
        let i_sentinel = fx(987_654_323, 1_000_003);
        sleepy.islands.config.time_to_sleep = t_sentinel;
        for sd in &mut sleepy.islands.sleep_data {
            sd.idle_time = i_sentinel;
        }
        let sleepy = sleepy.snapshot_world();
        assert_eq!(sleepy.len(), plain.len());
        let mut sleep_hits: Vec<usize> = sleepy[80..]
            .windows(16)
            .enumerate()
            .filter(|(_, w)| {
                *w == bytes(t_sentinel).as_slice() || *w == bytes(i_sentinel).as_slice()
            })
            .map(|(i, _)| i)
            .collect();
        assert_eq!(
            sleep_hits.len(),
            1 + sleepy_bodies,
            "sleep slots found: {sleep_hits:?}"
        );
        sleep_hits.sort_unstable_by(|a, b| b.cmp(a));
        // Version 8 also holds the elastic islands' recurrence records right after the
        // last idle time (a `u64` count, 0 here: the world holds no spring), which no
        // earlier version has.
        assert!(variant_world().islands.orbits.is_empty());
        let after = sleep_hits[0] + 16;
        assert_eq!(payload[after..after + 8], [0u8; 8], "an empty record count");
        payload.drain(after..after + 8);
        for at in sleep_hits {
            let mut hi = [0u8; 8];
            let mut lo = [0u8; 8];
            hi.copy_from_slice(&payload[at..at + 8]);
            lo.copy_from_slice(&payload[at + 8..at + 16]);
            let seconds = Fix128::from_raw(i64::from_le_bytes(hi), u64::from_le_bytes(lo));
            // the nearest count of 1/60 s steps (the value is k·(1/60) up to rounding)
            let frames = seconds * Fix128::from_int(60) + fx(1, 2);
            let frames = u32::try_from(frames.hi).expect("fits u32");
            payload.splice(at..at + 16, frames.to_le_bytes());
        }
        let mut b = plain[..super::header_len(version)].to_vec();
        b[4..6].copy_from_slice(&version.to_le_bytes());
        b[8..16].copy_from_slice(&((payload.len() - 8) as u64).to_le_bytes());
        b.extend_from_slice(&payload);
        reseal(b)
    }

    /// The version 3 form of the blob (16-byte header, damping as retention
    /// 1 = none, which is what a version 3 writer stored for an undamped
    /// world) holds the sleep rule as a step count: without the writer's step
    /// every reader refuses it naming the count; with the step
    /// (`restore_world_legacy_damping`) it restores to the same world and
    /// reports `Unpinned`.
    #[test]
    fn version_3_form_is_unpinned() {
        use super::LawCheck;
        let blob = variant_world().snapshot_world();
        let v3 = legacy_form(3, Fix128::ONE);
        let mut t = PhysicsWorld::new(SolverConfig::default());
        let needs_step = WorldSnapshotError::LegacySleepFramesNeedsStep {
            frames_to_sleep: 60,
        };
        assert_eq!(
            t.restore_world_checked(
                &v3,
                Some(&[9; 32]),
                crate::solver::LegacyPolicy::AcceptUnpinned
            ),
            Err(needs_step)
        );
        assert!(needs_step
            .to_string()
            .contains("restore_world_legacy_damping"));
        assert_eq!(
            t.restore_world_legacy_damping(&v3, fx(1, 60)),
            Ok(LawCheck::Unpinned)
        );
        // the rule is read back as 60 steps × the given step, not the written second
        let converted = Fix128::from_int(60) * fx(1, 60);
        assert_eq!(t.islands.config.time_to_sleep, converted);
        let mut expect = variant_world();
        expect.islands.config.time_to_sleep = converted;
        assert_ne!(
            expect.snapshot_world(),
            blob,
            "60 × (1/60) is not the written 1 s"
        );
        assert_eq!(t.snapshot_world(), expect.snapshot_world());
    }

    /// The version 3 form carries no identifiers: `restore_world` and
    /// `LegacyPolicy::RequirePinned` refuse it with `Unpinned` and leave the
    /// target as it was (ALICE-Law G8: no reader takes it without saying so).
    #[test]
    fn version_3_form_is_refused_unless_accepted() {
        use super::{LegacyPolicy, WorldSnapshotError};
        let blob = variant_world().snapshot_world();
        let v3 = legacy_form(3, Fix128::ONE);
        let mut t = PhysicsWorld::new(SolverConfig::default());
        let before = t.snapshot_world();
        // the payload is decoded before the identifier policy, so a step-count
        // sleep rule is reported first; neither reader takes the blob
        let needs_step = WorldSnapshotError::LegacySleepFramesNeedsStep {
            frames_to_sleep: 60,
        };
        assert_eq!(t.restore_world(&v3), Err(needs_step));
        assert_eq!(
            t.snapshot_world(),
            before,
            "a refused blob changed the target"
        );
        assert_eq!(
            t.restore_world_checked(&v3, None, LegacyPolicy::RequirePinned),
            Err(needs_step)
        );
        assert_eq!(t.snapshot_world(), before);
        // the version 4 blob it was cut from is read by both
        assert_eq!(t.restore_world(&blob), Ok(()));
        assert!(WorldSnapshotError::Unpinned
            .to_string()
            .contains("restore_world_checked"));
    }

    // Damping across the version 6 boundary. oracle: version 6 stores the
    // rates per second as given; versions 1 to 5 stored a retention r per
    // step, which is the rate −ln(r)/dt for the step dt it was applied per
    // (e^(−c·dt) = r), checked against the value computed apart, not the reader's formula.

    /// Distinct non-zero rates in the config and in every body survive a
    /// version 6 round trip unchanged, and the blob holds them as given.
    #[test]
    fn version_8_round_trip_keeps_damping_rates() {
        let mut src = variant_world();
        src.config.damping_rate = fx(3, 10);
        for (i, b) in src.bodies.iter_mut().enumerate() {
            let i = i as i64;
            b.linear_damping_rate = fx(2 * i + 1, 7);
            b.angular_damping_rate = fx(2 * i + 2, 11);
        }
        let blob = src.snapshot_world();
        // no cloth particle is written between steps, so the writer says 11
        assert_eq!(
            &blob[4..6],
            &PhysicsWorld::WORLD_SNAPSHOT_VERSION_WITHOUT_WRITES.to_le_bytes()
        );
        let mut t = PhysicsWorld::new(SolverConfig::default());
        t.restore_world(&blob)
            .expect("the current version restores");
        assert_eq!(t.config.damping_rate, fx(3, 10));
        for (i, b) in t.bodies.iter().enumerate() {
            let i = i as i64;
            assert_eq!(b.linear_damping_rate, fx(2 * i + 1, 7));
            assert_eq!(b.angular_damping_rate, fx(2 * i + 2, 11));
        }
        assert_eq!(digest(&mut t), digest(&mut src));
        assert_eq!(t.snapshot_world(), blob);
    }

    /// A version 5 blob of an undamped world (retention 1 everywhere) reads
    /// as rate 0 through every reader, with no step needed.
    #[test]
    fn version_5_undamped_reads_as_rate_zero() {
        use super::LawCheck;
        let blob = variant_world().snapshot_world();
        let v5 = legacy_form(5, Fix128::ONE);
        let mut t = PhysicsWorld::new(SolverConfig::default());
        // without a step the sleep rule (a step count in version 5) is refused
        assert_eq!(
            t.restore_world(&v5),
            Err(WorldSnapshotError::LegacySleepFramesNeedsStep {
                frames_to_sleep: 60
            })
        );
        assert_eq!(
            t.restore_world_legacy_damping(&v5, fx(1, 60)),
            Ok(LawCheck::SemanticsVerified)
        );
        assert_eq!(t.config.damping_rate, Fix128::ZERO);
        assert!(t.bodies.iter().all(
            |b| b.linear_damping_rate == Fix128::ZERO && b.angular_damping_rate == Fix128::ZERO
        ));
        // the sleep rule comes back as 60 steps × the step given
        let mut expect = variant_world();
        expect.islands.config.time_to_sleep = Fix128::from_int(60) * fx(1, 60);
        let _ = blob;
        assert_eq!(t.snapshot_world(), expect.snapshot_world());
    }

    /// A version 5 blob with a retention other than 1 is refused by every
    /// reader that has no step, naming the retention, and the target is left
    /// as it was.
    #[test]
    fn version_5_damped_is_refused_without_a_step() {
        use super::LegacyPolicy;
        let r = fx(99, 100);
        let v5 = legacy_form(5, r);
        let mut t = PhysicsWorld::new(SolverConfig::default());
        let before = digest(&mut t);
        let refused = WorldSnapshotError::LegacyDampingNeedsStep { retention: r };
        assert_eq!(t.restore_world(&v5), Err(refused));
        assert_eq!(
            t.restore_world_checked(&v5, None, LegacyPolicy::AcceptUnpinned),
            Err(refused)
        );
        assert_eq!(digest(&mut t), before, "a refused blob changed the target");
        assert!(refused.to_string().contains("restore_world_legacy_damping"));
        // a version 3 blob too
        assert_eq!(
            t.restore_world_checked(&legacy_form(3, r), None, LegacyPolicy::AcceptUnpinned),
            Err(refused)
        );
        assert_eq!(digest(&mut t), before);
    }

    /// `restore_world_legacy_damping` converts every retention r to the rate
    /// −ln(r)/dt; the rest of the world is the one that was written. Version 3
    /// reads as `Unpinned`; a non-positive step is refused.
    #[test]
    fn version_5_damped_is_converted_with_the_step() {
        use super::LawCheck;
        let (r, dt) = (fx(99, 100), fx(1, 60));
        let v5 = legacy_form(5, r);
        let mut t = PhysicsWorld::new(SolverConfig::default());
        assert_eq!(
            t.restore_world_legacy_damping(&v5, dt),
            Ok(LawCheck::SemanticsVerified)
        );
        let c = t.config.damping_rate;
        // independent: −ln(0.99)·60 computed apart (libm is barred here)
        let want = 0.603_020_151_210_086_5; // −ln(0.99)·60, closed form
        assert!(
            (c.to_f64() - want).abs() < 1e-12,
            "rate {} ≠ {want}",
            c.to_f64()
        );
        assert!(t
            .bodies
            .iter()
            .all(|b| b.linear_damping_rate == c && b.angular_damping_rate == c));
        // every other field is the written world's (the sleep rule as 60 steps × dt)
        let mut expect = variant_world();
        expect.islands.config.time_to_sleep = Fix128::from_int(60) * dt;
        expect.config.damping_rate = c;
        for b in &mut expect.bodies {
            b.linear_damping_rate = c;
            b.angular_damping_rate = c;
        }
        assert_eq!(digest(&mut t), digest(&mut expect));

        let mut u = PhysicsWorld::new(SolverConfig::default());
        assert_eq!(
            u.restore_world_legacy_damping(&legacy_form(3, r), dt),
            Ok(LawCheck::Unpinned)
        );
        assert_eq!(digest(&mut u), digest(&mut expect));

        let mut z = PhysicsWorld::new(SolverConfig::default());
        let before = digest(&mut z);
        for bad in [Fix128::ZERO, -dt] {
            assert_eq!(
                z.restore_world_legacy_damping(&v5, bad),
                Err(WorldSnapshotError::InvalidValue { section: "damping" })
            );
        }
        assert_eq!(digest(&mut z), before);
    }

    /// Ids of the impulse-cache test: distinctive byte patterns (so their
    /// position in a blob can be found) chosen so that the map's own
    /// iteration order is not ascending (checked in the test).
    fn cache_ids() -> Vec<u64> {
        (1..=24u64)
            .map(|k| 0x5a00_0000_0000_0000 | (k * 0x0001_0203_0405_0607))
            .collect()
    }

    /// An impulse that depends on the id (through its low byte, so the
    /// impulse's own bytes never repeat the id's pattern).
    fn cache_impulse(id: u64) -> crate::solver_tgs::CachedImpulse {
        let k = (id & 0xff) as i64;
        crate::solver_tgs::CachedImpulse {
            normal: Fix128::from_int(k),
            tangent1: Fix128::from_ratio(k, 3),
            tangent2: -Fix128::from_ratio(k, 7),
        }
    }

    /// oracle (format, "entries sorted by id"): the TGS impulse cache is
    /// written in ascending id order whatever order the map iterates in.
    /// The same entries inserted in two orders, one into a map grown to a
    /// larger capacity first, give the same blob; every id appears in the
    /// blob at offsets that increase with the id; and the map's own
    /// iteration order is checked to differ from the ascending order, so a
    /// writer that iterated the map without sorting could not pass.
    #[cfg(feature = "std")]
    #[test]
    fn impulse_cache_is_written_in_ascending_id_order() {
        let ids = cache_ids();
        let mut a = scene(SolverBackend::Tgs, Broadphase::Bvh);
        let mut b = scene(SolverBackend::Tgs, Broadphase::Bvh);
        for &id in &ids {
            a.tgs_impulse_cache.entries.insert(id, cache_impulse(id));
        }
        b.tgs_impulse_cache.entries.reserve(4096);
        for &id in ids.iter().rev() {
            b.tgs_impulse_cache.entries.insert(id, cache_impulse(id));
        }
        let iterated: Vec<u64> = a.tgs_impulse_cache.entries.keys().copied().collect();
        let mut ascending = iterated.clone();
        ascending.sort_unstable();
        assert_ne!(
            iterated, ascending,
            "the map must not already iterate in id order"
        );

        let blob = a.snapshot_world();
        assert_eq!(
            b.snapshot_world(),
            blob,
            "insertion order and capacity leak into the blob"
        );

        let mut sorted = ids.clone();
        sorted.sort_unstable();
        let offsets: Vec<usize> = sorted
            .iter()
            .map(|id| {
                let needle = id.to_le_bytes();
                let hits: Vec<usize> = blob
                    .windows(8)
                    .enumerate()
                    .filter(|(_, w)| *w == needle)
                    .map(|(i, _)| i)
                    .collect();
                assert_eq!(
                    hits.len(),
                    1,
                    "id {id:#x} must appear once in the blob: {hits:?}"
                );
                hits[0]
            })
            .collect();
        assert!(
            offsets.windows(2).all(|w| w[0] < w[1]),
            "ids are not written in ascending order: {offsets:?}"
        );

        // and the order survives a round trip (the restored world writes the same blob)
        let mut c = scene(SolverBackend::Tgs, Broadphase::Bvh);
        c.restore_world(&blob).expect("restore");
        assert_eq!(c.snapshot_world(), blob);
    }
}

// The snapshot format oracles (v2 / v4, history independence, the sleep skip)
// compile as lib tests too, so the format paths count in the `--lib` coverage.
#[cfg(test)]
#[path = "../../tests/sleep_skip_snapshot.rs"]
mod sleep_skip_snapshot_oracle;
#[cfg(test)]
#[path = "../../tests/world_snapshot_history_independence.rs"]
mod world_snapshot_history_independence_oracle;
#[cfg(test)]
#[path = "../../tests/world_snapshot_v2.rs"]
mod world_snapshot_v2_oracle;
#[cfg(test)]
#[path = "../../tests/world_snapshot_v4.rs"]
mod world_snapshot_v4_oracle;
