//! SDF (Signed Distance Field) Collision Detection
//!
//! Bypass GJK/EPA entirely — sample the distance field directly.
//!
//! # How It Works
//!
//! Traditional collision: GJK → EPA → penetration depth + normal
//! SDF collision: distance(point) → penetration depth, gradient(point) → normal
//!
//! One distance query replaces the entire GJK+EPA pipeline.
//! Works with concave shapes, fractals, CSG — anything expressible as an SDF.
//!
//! # Integration with ALICE-SDF
//!
//! ```ignore
//! // ignored: requires the external `alice_sdf` crate and the `physics_bridge`
//! // feature, which are not available in this crate's doc-test environment.
//! use alice_sdf::CompiledSdf;
//! use alice_physics_core::sdf_collider::{SdfCollider, SdfField};
//!
//! // CompiledSdf implements SdfField via the physics_bridge feature
//! let sdf = CompiledSdf::compile(&node);
//! let collider = SdfCollider::new(Box::new(bridge), position, rotation);
//! world.add_sdf_collider(collider).expect("no body reads a walled collider beyond its clearance");
//! ```
//!
//! Author: Moroya Sakamoto

#[cfg(feature = "std")]
use crate::collider::Contact;
use crate::math::{Fix128, QuatFix, Vec3Fix};

#[cfg(not(feature = "std"))]
use alloc::boxed::Box;

// ============================================================================
// Recorded SDF Contact
// ============================================================================

/// One contact the step resolved between a body and an SDF collider: the body
/// was pushed out of the field by `normal * depth`.
///
/// The step records one entry for every push-out it applies
/// ([`crate::PhysicsWorld::last_step_sdf_contacts`]), in the order the step
/// applies them: by substep, then by body index, then by collider index.
/// Recording only reads what the push-out computes; a world whose record is
/// never read steps to the same bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SdfContact {
    /// Index of the body in [`crate::PhysicsWorld::bodies`].
    pub body_index: usize,
    /// Index of the collider in [`crate::PhysicsWorld::sdf_colliders`].
    pub collider_index: usize,
    /// Contact point on the SDF surface, in world space, before the push-out.
    pub point: Vec3Fix,
    /// Surface normal in world space, pointing out of the collider (the
    /// direction the body was pushed).
    pub normal: Vec3Fix,
    /// How far the body reached into the field (the push-out distance).
    pub depth: Fix128,
    /// Speed of the body towards the surface before the push-out:
    /// `-(velocity · normal)`, positive while approaching. The velocity is
    /// the body's velocity at that point of the substep (after this
    /// substep's gravity and forces), which the push-out does not change.
    pub approach_speed: Fix128,
    /// Substep of the step in which the contact was resolved (`0..substeps`).
    /// The TGS backend resolves SDF overlap once per step, so its contacts
    /// all carry substep 0.
    pub substep: usize,
    /// Position of the collider when the contact was resolved. A collider
    /// attached to a body ([`SdfCollider::new_dynamic`]) is moved to the
    /// body's pose of each substep before the push-out, so its pose after the
    /// step is not the pose `point` and `normal` were measured in; this is.
    pub collider_position: Vec3Fix,
    /// Rotation of the collider when the contact was resolved (unit length,
    /// as [`SdfCollider::update_cache`] stores it). `point` in the field's
    /// frame is `collider_rotation⁻¹ · (point − collider_position) / collider_scale`.
    pub collider_rotation: QuatFix,
    /// Scale of the collider when the contact was resolved.
    pub collider_scale: Fix128,
}

// ============================================================================
// SDF Field Trait
// ============================================================================

/// Trait for evaluating a signed distance field.
///
/// All methods use f32 because SDF evaluation is inherently floating-point.
/// The Fix128 ↔ f32 conversion happens at the collider boundary.
pub trait SdfField: Send + Sync {
    /// Returns the signed distance from point to the nearest surface.
    ///
    /// - Positive: outside the shape
    /// - Zero: on the surface
    /// - Negative: inside the shape
    fn distance(&self, x: f32, y: f32, z: f32) -> f32;

    /// Returns the surface normal (normalized gradient) at the given point.
    ///
    /// Points away from the surface (outward direction).
    fn normal(&self, x: f32, y: f32, z: f32) -> (f32, f32, f32);

    /// Combined distance + normal query (default: two separate calls).
    ///
    /// Override for implementations that can compute both efficiently
    /// (e.g., ALICE-SDF's `eval_distance_and_gradient_simd`).
    fn distance_and_normal(&self, x: f32, y: f32, z: f32) -> (f32, (f32, f32, f32)) {
        (self.distance(x, y, z), self.normal(x, y, z))
    }

    /// A number that changes whenever the field changes shape (default: `0`,
    /// a field that never changes).
    ///
    /// A field whose shape can change while it is held by a world (carved,
    /// grown, edited) returns a different value after each change, for
    /// instance a counter it bumps. At the head of every step the world
    /// compares each collider's value with the one it saw at the previous step
    /// (or when the collider was added) and, when it differs, wakes every
    /// sleeping body of the world, not only those near the change (a field
    /// does not report where it changed): a body asleep on a surface that has moved away is
    /// otherwise never integrated again and stays where it was. Only a change
    /// matters, not the value; a field that keeps returning the same number
    /// never wakes anything.
    fn generation(&self) -> u64 {
        0
    }

    /// How far a march from the local point `(x, y, z)` along the local unit
    /// direction `(dx, dy, dz)` may go in one step, in local units (default:
    /// `f32::INFINITY`, a field without walls).
    ///
    /// A field that is Lipschitz only piece by piece (pieces that jump at
    /// planes, its *walls*) returns the distance to just past the next wall.
    /// The marches of [`crate::sdf_ccd`] never step farther than this, and
    /// read it at every step: an answer that is not positive or not a number
    /// is refused ([`WalledFieldRefusal::StepLimit`]); `f32::INFINITY` means
    /// no wall ahead along the direction, and the step is the distance's.
    /// They rely on a two-part contract:
    ///
    /// - (a) the field is `L`-Lipschitz on the segment
    ///   `[p, p + step_limit · d)`, `L` being the constant the march divides
    ///   by (`1 / step_safety`);
    /// - (b) the field's zero set lies at least [`Self::wall_clearance`] from
    ///   every wall, and the limit passes the wall it ends at by less than
    ///   that clearance (measured across the wall).
    ///
    /// The march is safe on such a field because the part of a step past a
    /// wall lies within the clearance of that wall, where (b) puts no surface.
    ///
    /// A field with walls returns a finite [`Self::wall_clearance`] too: the
    /// marches read the limit only when the clearance is finite, so a field
    /// that keeps both defaults is marched exactly as before. A field with
    /// walls that keeps the defaults is marched as if it were Lipschitz
    /// across them, and may be stepped through.
    fn step_limit(&self, x: f32, y: f32, z: f32, dx: f32, dy: f32, dz: f32) -> f32 {
        let _ = (x, y, z, dx, dy, dz);
        f32::INFINITY
    }

    /// The least distance, in local units, from any wall of the field to its
    /// zero set (default: `f32::INFINITY`, a field without walls); see
    /// [`Self::step_limit`].
    ///
    /// A sphere trace of radius `r` reads the field at the sphere's centre,
    /// which bounds the distance to the centre's own piece only; a piece
    /// across a wall is at least `wall distance + clearance` away, so the
    /// trace is exact for `r ≤ clearance` and refuses larger spheres
    /// ([`crate::sdf_ccd::sphere_trace_sdf_field`]).
    fn wall_clearance(&self) -> f32 {
        f32::INFINITY
    }

    /// Whether the field is made of pieces separated by walls (default:
    /// every clearance but `+∞`, the declaration of a field without walls).
    /// A clearance that is not a number, `−∞` or finite is a field with
    /// walls, refused where its clearance does not cover a read
    /// ([`WalledFieldRefusal::NoClearance`] for one that is not positive): a
    /// broken clearance is never read as no walls. Read when the field is used, not when it is
    /// built: a wrapper answers for the field it holds at the time it is
    /// asked. Every entry that steps or bounds by the distance as if the field
    /// were Lipschitz everywhere refuses a field that answers `true` (see
    /// [`WalledFieldRefusal`]).
    fn walled(&self) -> bool {
        self.wall_clearance() != f32::INFINITY
    }
}

/// Why an entry refused a field with walls ([`SdfField::walled`]).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum WalledFieldRefusal {
    /// The entry steps or bounds by the distance as if the field were
    /// Lipschitz across its walls, which it is not.
    Walled {
        /// The clearance of the field (local units)
        clearance: f32,
    },
    /// A reach (a radius, a margin, or both; world units) is larger than the
    /// field's positive wall clearance (world units): within the reach a
    /// piece across a wall can be nearer than the field read at the centre
    /// says.
    ReachOverClearance {
        /// The reach asked for
        reach: f32,
        /// The clearance of the field (positive)
        clearance: f32,
    },
    /// A march read the field's [`SdfField::step_limit`] and the answer was
    /// not positive (`0`, `−0`, negative, `−∞`) or not a number: the march
    /// could not advance by it. `+∞` (no wall ahead) is an answer, not a
    /// refusal.
    StepLimit {
        /// The answer, in the field's local units
        limit: f32,
    },
    /// The field declares walls but no positive clearance (`0`, `−0`,
    /// negative, or not a number; world units, times the collider's scale):
    /// no read of it is trusted at any reach, a point read (reach 0)
    /// included. A wrapper that changes the distance of a field with walls
    /// declares a clearance of 0.
    NoClearance {
        /// The clearance of the field
        clearance: f32,
    },
    /// A read was made through a check of another SDF collider (or of a
    /// field on its own): the check did not cover this field. A bug of this
    /// crate, reported instead of reading. It names no collider: their ids are
    /// local to a process, and a world's refusal carries the index.
    TokenCollider,
    /// A read was made at another scale than its check: the check's reach
    /// was measured in other units. A bug of this crate, reported instead of
    /// reading.
    TokenScale {
        /// The scale of the check
        checked: f32,
        /// The scale of the read
        read: f32,
    },
}

impl core::fmt::Display for WalledFieldRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Walled { clearance } => write!(
                f,
                "the field has walls (clearance {clearance}), and this entry steps by the distance as if it had none"
            ),
            Self::ReachOverClearance { reach, clearance } => write!(
                f,
                "a reach of {reach} is larger than the field's wall clearance {clearance}"
            ),
            Self::NoClearance { clearance } => write!(
                f,
                "the field has walls and no positive clearance ({clearance}), so no read of it is trusted"
            ),
            Self::StepLimit { limit } => write!(
                f,
                "the field's step limit {limit} is not positive, so a march cannot advance by it"
            ),
            Self::TokenCollider => f.write_str(
                "a read of an SDF collider was made through the check of another field",
            ),
            Self::TokenScale { checked, read } => write!(
                f,
                "a read at scale {read} was made through a check at scale {checked}"
            ),
        }
    }
}

/// `Some` when a field's [`SdfField::step_limit`] answer `limit` (local
/// units) cannot bound a march step: not positive or not a number. `+∞` is
/// the answer of a field with no wall ahead and passes. Read only by the
/// marches, which need `std`.
#[cfg(feature = "std")]
#[inline]
pub(crate) fn step_limit_refusal(limit: f32) -> Option<WalledFieldRefusal> {
    // `−0.0 <= 0.0` holds, so −0 is refused with +0
    (limit.is_nan() || limit <= 0.0).then_some(WalledFieldRefusal::StepLimit { limit })
}

/// `Some` when `field` has walls: for an entry that steps or bounds by the
/// distance as if the field were Lipschitz everywhere.
#[inline]
pub(crate) fn walled_refusal<F: SdfQuery + ?Sized>(field: &F) -> Option<WalledFieldRefusal> {
    field.query_walled().then(|| WalledFieldRefusal::Walled {
        clearance: field.query_wall_clearance(),
    })
}

/// `Some` when `field` has walls and its clearance (local units times
/// `scale`) is not positive ([`WalledFieldRefusal::NoClearance`]), or `reach`
/// (world units) is larger than it
/// ([`WalledFieldRefusal::ReachOverClearance`]): for an entry that reads the
/// field at one point and trusts it within `reach` of that point. `None` for
/// a field without walls.
#[inline]
pub(crate) fn reach_refusal<F: SdfQuery + ?Sized>(
    field: &F,
    scale: f32,
    reach: f32,
) -> Option<WalledFieldRefusal> {
    if !field.query_walled() {
        return None;
    }
    let clearance = field.query_wall_clearance() * scale;
    if clearance.is_nan() || clearance <= 0.0 {
        Some(WalledFieldRefusal::NoClearance { clearance })
    } else if reach <= clearance {
        None
    } else {
        Some(WalledFieldRefusal::ReachOverClearance { reach, clearance })
    }
}

/// The smaller of `a` and `b`, NaN when either is NaN (`det_math::min`
/// returns the other operand for one NaN, which would hide a broken part of a
/// union behind the other part's value).
pub(crate) fn nan_min(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else {
        crate::det_math::min(a, b)
    }
}

/// Proof that a reach was checked against a field's walls before the field
/// is read: made only by [`checked_reach`] and [`checked_reach_of`] (its
/// fields are private to this module), and taken by every function that
/// reads a field at a point and trusts the distance within a radius plus a
/// margin (`collide_point_checked`, `collide_sphere_checked`,
/// `collide_capsule_checked`, `collide_points_checked`,
/// `collide_aabb_checked`, the world's ray march). A read without a check
/// does not compile.
///
/// The token says where the check was made (the collider and the scale);
/// it does not keep the clearance. A field answers through `&self` and can
/// change its walls or clearance at any time without telling anyone, so each
/// read checks the walls and clearance again, as they are now, against the
/// radius plus margin it reads with, and refuses with the refusal of
/// [`reach_refusal`] (one call for the walls and one for the clearance, no
/// distance evaluated). The check that made the token is the one that
/// refuses before anything is written; the check at the read is the one
/// that cannot be skipped.
#[derive(Clone, Copy, Debug)]
#[must_use]
pub(crate) struct CheckedReach {
    /// [`SdfCollider::id`] of the collider checked, `None` for a field
    /// checked on its own (an entry that checks and reads in one call)
    #[cfg(feature = "std")]
    collider: Option<u64>,
    /// The scale the field was checked at, as `f32` bits
    scale_bits: u32,
}

impl CheckedReach {
    /// The field read with this token, at `scale`, with `reach` (world
    /// units): `Err` with the refusal of [`reach_refusal`] for the field as
    /// it answers now.
    ///
    /// A token used at another scale than its check is a bug of this crate
    /// (its reach was measured in other units), refused as
    /// [`WalledFieldRefusal::TokenScale`] before anything is read.
    pub(crate) fn read<F: SdfQuery + ?Sized>(
        &self,
        field: &F,
        scale: f32,
        reach: f32,
    ) -> Result<(), WalledFieldRefusal> {
        if self.scale_bits != scale.to_bits() {
            return Err(WalledFieldRefusal::TokenScale {
                checked: f32::from_bits(self.scale_bits),
                read: scale,
            });
        }
        reach_refusal(field, scale, reach).map_or(Ok(()), Err)
    }

    /// [`Self::read`] of the field of `sdf`, at its scale.
    ///
    /// A token made for another collider (or for a field on its own) is a
    /// bug of this crate, refused as [`WalledFieldRefusal::TokenCollider`]
    /// before anything is read; so is one made at another scale (see
    /// [`Self::read`]).
    #[cfg(feature = "std")]
    pub(crate) fn read_collider(
        &self,
        sdf: &SdfCollider,
        reach: f32,
    ) -> Result<(), WalledFieldRefusal> {
        if self.collider != Some(sdf.id) {
            return Err(WalledFieldRefusal::TokenCollider);
        }
        self.read(&*sdf.field, sdf.scale_f32, reach)
    }
}

/// [`reach_refusal`] as a token: `Ok` when `field` at `scale` may be read
/// within `reach` (world units) now. For an entry that checks a field and
/// reads it in one call.
pub(crate) fn checked_reach<F: SdfQuery + ?Sized>(
    field: &F,
    scale: f32,
    reach: f32,
) -> Result<CheckedReach, WalledFieldRefusal> {
    reach_refusal(field, scale, reach).map_or(Ok(()), Err)?;
    Ok(CheckedReach {
        #[cfg(feature = "std")]
        collider: None,
        scale_bits: scale.to_bits(),
    })
}

/// [`checked_reach`] for the field of `sdf` at its scale, bound to that
/// collider: the token of an entry that checks before it writes and reads
/// the collider later (a world step, a particle step).
#[cfg(feature = "std")]
pub(crate) fn checked_reach_of(
    sdf: &SdfCollider,
    reach: f32,
) -> Result<CheckedReach, WalledFieldRefusal> {
    reach_refusal(&*sdf.field, sdf.scale_f32, reach).map_or(Ok(()), Err)?;
    Ok(CheckedReach {
        collider: Some(sdf.id),
        scale_bits: sdf.scale_f32.to_bits(),
    })
}

/// The reads of SDF colliders over one step of a solver that writes as it
/// goes: each read checks its collider first, a collider refused at a read is
/// read no further for the rest of the step, and the first refusal is kept for
/// the step to return once it has finished.
#[cfg(feature = "std")]
pub(crate) struct StepReads {
    refused: Vec<bool>,
    first: Option<crate::world_shape_query::WalledQueryRefusal>,
}

#[cfg(feature = "std")]
impl StepReads {
    /// No collider refused yet
    pub(crate) fn new(colliders: usize) -> Self {
        Self {
            refused: vec![false; colliders],
            first: None,
        }
    }

    /// Whether collider `index` may be read now, within `reach` (world units)
    pub(crate) fn readable(&mut self, sdf: &SdfCollider, index: usize, reach: f32) -> bool {
        if self.refused[index] {
            return false;
        }
        match checked_reach_of(sdf, reach) {
            Ok(_) => true,
            Err(refusal) => {
                self.refused[index] = true;
                self.first
                    .get_or_insert(crate::world_shape_query::WalledQueryRefusal {
                        collider: index,
                        refusal,
                    });
                false
            }
        }
    }

    /// The first refusal of the step, if any
    pub(crate) fn finish(self) -> Result<(), crate::world_shape_query::WalledQueryRefusal> {
        self.first.map_or(Ok(()), Err)
    }
}

/// The first collider (index order) whose field has walls that a point read
/// trusted within `reach` (world units) would cross: [`reach_refusal`] at
/// each collider's scale. For the entries that step particles against a list
/// of colliders (`Cloth::step_with_sdf`, `DeformableBody::step_with_sdf`,
/// `Fluid::step_with_sdf`), checked before they write anything.
#[cfg(feature = "std")]
pub(crate) fn colliders_reach_refusal(
    colliders: &[SdfCollider],
    reach: f32,
) -> Option<crate::world_shape_query::WalledQueryRefusal> {
    colliders.iter().enumerate().find_map(|(collider, sdf)| {
        reach_refusal(&*sdf.field, sdf.scale.to_f32(), reach)
            .map(|refusal| crate::world_shape_query::WalledQueryRefusal { collider, refusal })
    })
}

/// Why `PhysicsWorld::add_sdf_collider` refused a collider with walls: the body
/// at index `body` would read it beyond its clearance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WalledBodyRefusal {
    /// Index of the body
    pub body: usize,
    /// The refusal: `ReachOverClearance` with the body shape's reach, or
    /// `NoClearance`
    pub refusal: WalledFieldRefusal,
}

impl core::fmt::Display for WalledBodyRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "body {}: {}", self.body, self.refusal)
    }
}

#[cfg(feature = "std")]
impl std::error::Error for WalledBodyRefusal {}

/// Type alias for a normal-returning closure used in [`ClosureSdf`]
type NormalFn = Box<dyn Fn(f32, f32, f32) -> (f32, f32, f32) + Send + Sync>;

/// Closure-based SDF field implementation.
///
/// Allows connecting any SDF evaluation function without trait implementation.
///
/// ```
/// use alice_physics_core::sdf_collider::ClosureSdf;
///
/// let sdf = ClosureSdf::new(
///     |x, y, z| ((x*x + y*y + z*z).sqrt() - 1.0), // sphere r=1
///     |x, y, z| {
///         let len = (x*x + y*y + z*z).sqrt();
///         (x / len, y / len, z / len)
///     },
/// );
/// ```
pub struct ClosureSdf {
    eval_fn: Box<dyn Fn(f32, f32, f32) -> f32 + Send + Sync>,
    normal_fn: NormalFn,
}

impl ClosureSdf {
    /// Create from evaluation and normal closures
    pub fn new(
        eval_fn: impl Fn(f32, f32, f32) -> f32 + Send + Sync + 'static,
        normal_fn: impl Fn(f32, f32, f32) -> (f32, f32, f32) + Send + Sync + 'static,
    ) -> Self {
        Self {
            eval_fn: Box::new(eval_fn),
            normal_fn: Box::new(normal_fn),
        }
    }
}

impl SdfField for ClosureSdf {
    #[inline]
    fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
        (self.eval_fn)(x, y, z)
    }

    #[inline]
    fn normal(&self, x: f32, y: f32, z: f32) -> (f32, f32, f32) {
        (self.normal_fn)(x, y, z)
    }
}

/// A signed distance field queried by reference, with no thread-safety or
/// lifetime requirement.
///
/// [`SdfField`] requires `Send + Sync` (a collider owns its field as
/// `Box<dyn SdfField>` and the world may be shared across threads). Entry
/// points that only borrow a field for the length of one call, such as
/// [`sphere_trace_sdf_field`](crate::sdf_ccd::sphere_trace_sdf_field), take
/// this trait instead, so a field that borrows local data or holds an `Rc`
/// can be queried too. Every [`SdfField`] implements it (the methods forward
/// to [`SdfField::distance`] and [`SdfField::normal`]); a pair of borrowed
/// closures can be wrapped in [`ClosureSdfQuery`].
///
/// The methods are named apart from [`SdfField`]'s so that a type with both
/// traits in scope still resolves `field.distance(..)` unambiguously.
pub trait SdfQuery {
    /// Signed distance from the point to the nearest surface (positive
    /// outside), as [`SdfField::distance`].
    fn query_distance(&self, x: f32, y: f32, z: f32) -> f32;

    /// Outward surface normal at the point, as [`SdfField::normal`].
    fn query_normal(&self, x: f32, y: f32, z: f32) -> (f32, f32, f32);

    /// The farthest one march step may go, as [`SdfField::step_limit`]
    /// (default: `f32::INFINITY`).
    fn query_step_limit(&self, x: f32, y: f32, z: f32, dx: f32, dy: f32, dz: f32) -> f32 {
        let _ = (x, y, z, dx, dy, dz);
        f32::INFINITY
    }

    /// The clearance of the zero set from the walls, as
    /// [`SdfField::wall_clearance`] (default: `f32::INFINITY`).
    fn query_wall_clearance(&self) -> f32 {
        f32::INFINITY
    }

    /// Whether the field has walls, as [`SdfField::walled`] (default: every
    /// clearance but `+∞`, NaN included).
    fn query_walled(&self) -> bool {
        self.query_wall_clearance() != f32::INFINITY
    }
}

impl<T: SdfField + ?Sized> SdfQuery for T {
    #[inline]
    fn query_distance(&self, x: f32, y: f32, z: f32) -> f32 {
        self.distance(x, y, z)
    }

    #[inline]
    fn query_normal(&self, x: f32, y: f32, z: f32) -> (f32, f32, f32) {
        self.normal(x, y, z)
    }

    #[inline]
    fn query_step_limit(&self, x: f32, y: f32, z: f32, dx: f32, dy: f32, dz: f32) -> f32 {
        self.step_limit(x, y, z, dx, dy, dz)
    }

    #[inline]
    fn query_wall_clearance(&self) -> f32 {
        self.wall_clearance()
    }

    #[inline]
    fn query_walled(&self) -> bool {
        self.walled()
    }
}

/// A distance closure and a normal closure as an [`SdfQuery`], unboxed.
///
/// Unlike [`ClosureSdf`] the closures need not be `'static`, `Send` or
/// `Sync`: they may borrow local data for the length of a query.
///
/// ```
/// use alice_physics_core::sdf_collider::{ClosureSdfQuery, SdfQuery};
///
/// let radius = 2.0_f32; // a local, borrowed by the closure
/// let sdf = ClosureSdfQuery::new(
///     |x: f32, y: f32, z: f32| (x * x + y * y + z * z).sqrt() - radius,
///     |x: f32, y: f32, z: f32| {
///         let l = (x * x + y * y + z * z).sqrt();
///         (x / l, y / l, z / l)
///     },
/// );
/// assert_eq!(sdf.query_distance(3.0, 0.0, 0.0), 1.0);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct ClosureSdfQuery<D, N> {
    distance_fn: D,
    normal_fn: N,
}

impl<D, N> ClosureSdfQuery<D, N>
where
    D: Fn(f32, f32, f32) -> f32,
    N: Fn(f32, f32, f32) -> (f32, f32, f32),
{
    /// Wrap a distance closure and a normal closure.
    #[must_use]
    pub fn new(distance_fn: D, normal_fn: N) -> Self {
        Self {
            distance_fn,
            normal_fn,
        }
    }
}

impl<D, N> SdfQuery for ClosureSdfQuery<D, N>
where
    D: Fn(f32, f32, f32) -> f32,
    N: Fn(f32, f32, f32) -> (f32, f32, f32),
{
    #[inline]
    fn query_distance(&self, x: f32, y: f32, z: f32) -> f32 {
        (self.distance_fn)(x, y, z)
    }

    #[inline]
    fn query_normal(&self, x: f32, y: f32, z: f32) -> (f32, f32, f32) {
        (self.normal_fn)(x, y, z)
    }
}

/// A distance closure alone as an [`SdfQuery`]; the normal is the crate's
/// central-difference gradient of that closure.
///
/// For a field with no analytic gradient (a height map, a blend of
/// primitives, anything sampled): the normal is the one
/// [`ModifiedSdf`](crate::sim_modifier::ModifiedSdf) and
/// [`DestructibleSdf`](crate::sdf_destruction::DestructibleSdf) compute for
/// their own fields, bit for bit. At `(x, y, z)` with step
/// `e = max(FD_NORMAL_BASE_EPS, 1e-4 * max(|x|, |y|, |z|))` it is
/// `(f(x+e)-f(x-e), f(y+e)-f(y-e), f(z+e)-f(z-e))` normalised (six
/// evaluations; the step scales with the coordinates so it keeps resolving
/// far from the origin). As with [`ClosureSdfQuery`] the closure need not be
/// `'static`, `Send` or `Sync`.
///
/// Degenerate input: where the six samples give a gradient of length below
/// `1e-10` (the centre of a sphere, a constant field) the normal is
/// `(0, 1, 0)`. A NaN or infinite distance among the samples (or a
/// non-finite query point) gives a NaN normal; the distance is returned as
/// the closure gives it.
///
/// Requires the `std` feature (the normal needs `f32::sqrt`).
///
/// ```
/// use alice_physics_core::sdf_collider::{DistanceSdfQuery, SdfQuery};
///
/// let radius = 2.0_f32; // a local, borrowed by the closure
/// let sdf = DistanceSdfQuery::new(|x: f32, y: f32, z: f32| {
///     (x * x + y * y + z * z).sqrt() - radius
/// });
/// assert_eq!(sdf.query_distance(3.0, 0.0, 0.0), 1.0);
/// let (nx, ny, nz) = sdf.query_normal(3.0, 0.0, 0.0);
/// assert!((nx - 1.0).abs() < 1e-3 && ny.abs() < 1e-3 && nz.abs() < 1e-3);
/// ```
#[cfg(feature = "std")]
#[derive(Clone, Copy, Debug)]
pub struct DistanceSdfQuery<D> {
    distance_fn: D,
}

#[cfg(feature = "std")]
impl<D> DistanceSdfQuery<D>
where
    D: Fn(f32, f32, f32) -> f32,
{
    /// Wrap a distance closure.
    #[must_use]
    pub fn new(distance_fn: D) -> Self {
        Self { distance_fn }
    }
}

#[cfg(feature = "std")]
impl<D> SdfQuery for DistanceSdfQuery<D>
where
    D: Fn(f32, f32, f32) -> f32,
{
    #[inline]
    fn query_distance(&self, x: f32, y: f32, z: f32) -> f32 {
        (self.distance_fn)(x, y, z)
    }

    #[inline]
    fn query_normal(&self, x: f32, y: f32, z: f32) -> (f32, f32, f32) {
        fd_normal(&self.distance_fn, FD_NORMAL_BASE_EPS, x, y, z)
    }
}

/// Union of two fields: `min(a, b)`, with the normal of whichever is nearer.
///
/// On a tie the first operand wins. The union of two exact distance fields
/// is exact outside both shapes and a lower bound inside; the union of two
/// `L`-Lipschitz fields is `L`-Lipschitz.
///
/// The common use is a surface made of several layers, such as ground and
/// a water level that can stand above it: a character colliding with the
/// union stands on whichever is higher.
#[derive(Debug, Clone)]
pub struct SdfUnion<A, B> {
    a: A,
    b: B,
}

impl<A: SdfField, B: SdfField> SdfUnion<A, B> {
    /// The union of `a` and `b`.
    #[must_use]
    pub fn new(a: A, b: B) -> Self {
        Self { a, b }
    }
}

impl<A: SdfField, B: SdfField> SdfField for SdfUnion<A, B> {
    #[inline]
    fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
        crate::det_math::min(self.a.distance(x, y, z), self.b.distance(x, y, z))
    }

    fn normal(&self, x: f32, y: f32, z: f32) -> (f32, f32, f32) {
        if self.a.distance(x, y, z) <= self.b.distance(x, y, z) {
            self.a.normal(x, y, z)
        } else {
            self.b.normal(x, y, z)
        }
    }

    /// Changes when either part changes: the wrapping sum of the parts'
    /// generations (`0` while neither changes).
    fn generation(&self) -> u64 {
        self.a.generation().wrapping_add(self.b.generation())
    }

    /// The nearer of the parts' limits: a step stops at the first wall of
    /// either part. A part's limit that is not a number is the union's
    /// (`nan_min`): the march refuses it rather than take the other
    /// part's.
    fn step_limit(&self, x: f32, y: f32, z: f32, dx: f32, dy: f32, dz: f32) -> f32 {
        nan_min(
            self.a.step_limit(x, y, z, dx, dy, dz),
            self.b.step_limit(x, y, z, dx, dy, dz),
        )
    }

    /// The smaller of the parts' clearances; a part's clearance that is not
    /// a number is the union's (`nan_min`), so a broken part is refused
    /// rather than hidden behind the other part's clearance.
    fn wall_clearance(&self) -> f32 {
        nan_min(self.a.wall_clearance(), self.b.wall_clearance())
    }

    /// Walled when either part is.
    fn walled(&self) -> bool {
        self.a.walled() || self.b.walled()
    }
}

#[cfg(feature = "std")]
/// Central-difference step for an f32 SDF normal at `(x, y, z)`.
///
/// `base_eps` is used as is near the origin. An absolute step stops resolving
/// far from it: once `base_eps` falls below the f32 spacing of the
/// coordinates, `x + eps` rounds back to `x` and the difference is zero or
/// noise (AUD-A-S5W3-008, AUD-A-S5W3-013). The step therefore grows in
/// proportion to the largest coordinate magnitude, `1e-4 * max(|x|, |y|, |z|)`
/// (at least about 840 f32 ulps of that coordinate), whenever that exceeds
/// `base_eps`.
/// The same step is used on all three axes so the gradient direction is not
/// skewed.
#[inline]
#[must_use]
pub(crate) fn fd_normal_step(base_eps: f32, x: f32, y: f32, z: f32) -> f32 {
    let scale = crate::det_math::max(crate::det_math::max(x.abs(), y.abs()), z.abs());
    crate::det_math::max(base_eps, 1.0e-4 * scale)
}

/// Base step of the central-difference SDF normal, used near the origin
/// (see [`DistanceSdfQuery`]; farther out the step grows with the
/// coordinate magnitude).
pub const FD_NORMAL_BASE_EPS: f32 = 1.0e-3;

/// Central-difference normal of the distance `f` at `(x, y, z)`: step
/// [`fd_normal_step`]`(base_eps, ..)`, the three axis differences
/// normalised, `(0, 1, 0)` when their length is below `1e-10`, NaN when a
/// sample is not finite. The one formula behind [`DistanceSdfQuery`] and
/// the normals of `ModifiedSdf`, `SingleModifiedSdf` and `DestructibleSdf`.
#[cfg(feature = "std")]
#[inline]
#[must_use]
pub(crate) fn fd_normal<F: Fn(f32, f32, f32) -> f32>(
    f: F,
    base_eps: f32,
    x: f32,
    y: f32,
    z: f32,
) -> (f32, f32, f32) {
    let e = fd_normal_step(base_eps, x, y, z);
    let dx = f(x + e, y, z) - f(x - e, y, z);
    let dy = f(x, y + e, z) - f(x, y - e, z);
    let dz = f(x, y, z + e) - f(x, y, z - e);

    let len = dz.mul_add(dz, dx.mul_add(dx, dy * dy)).sqrt();
    if len < 1e-10 {
        (0.0, 1.0, 0.0)
    } else {
        (dx / len, dy / len, dz / len)
    }
}

// ============================================================================
// SDF Collider (world-space placement)
// ============================================================================

/// An SDF field placed in the physics world with a transform.
///
/// The SDF is evaluated in local space; the collider transforms
/// world-space query points into local space before evaluation.
///
/// Cached fields (`inv_rotation`, `scale_f32`, `inv_scale_f32`) avoid
/// recomputing invariants on every collision query.
pub struct SdfCollider {
    /// The underlying distance field
    pub field: Box<dyn SdfField>,
    /// World-space position of the SDF origin
    pub position: Vec3Fix,
    /// World-space orientation of the SDF, a unit quaternion
    ///
    /// [`Self::new_static`], [`Self::set_pose`], [`Self::sync_to_body`],
    /// [`Self::update_cache`], [`crate::solver::PhysicsWorld::add_sdf_collider`]
    /// and the start of every world step store it at unit length (a quaternion
    /// whose squared length is within `2^-32` of one is kept bit for bit). A
    /// value written to this field directly takes effect through
    /// [`Self::update_cache`], which normalizes it and recomputes the cached
    /// inverse rotation the field is evaluated through;
    /// [`crate::solver::PhysicsWorld::add_sdf_collider`] and the start of
    /// every world step call it. Between a direct write and the next of those,
    /// the field is evaluated in the old orientation while the contact normal
    /// is rotated by the value as written.
    pub rotation: QuatFix,
    /// Uniform scale factor
    ///
    /// A value written directly takes effect through [`Self::update_cache`]
    /// (called by [`crate::solver::PhysicsWorld::add_sdf_collider`] and at the
    /// start of every world step), as for `rotation`.
    pub scale: Fix128,
    /// Body index this SDF is attached to (`usize::MAX` = static world geometry)
    pub body_index: usize,
    // -- Cached invariants (derived from rotation/scale) --
    /// Inverse rotation (cached)
    pub(crate) inv_rotation: QuatFix,
    /// Scale as f32 (cached)
    pub(crate) scale_f32: f32,
    /// Inverse scale as f32 (cached, guards against zero)
    pub(crate) inv_scale_f32: f32,
    /// A number of this collider, from [`next_collider_id`]: which collider
    /// a [`CheckedReach`] was made for, read only by the assert that a token
    /// is used with that collider. It depends on the order colliders were
    /// built in (across the process), so it never enters a snapshot, a
    /// digest, a fault or any other output.
    #[cfg(feature = "std")]
    pub(crate) id: u64,
}

/// The source of [`SdfCollider::id`].
#[cfg(feature = "std")]
static NEXT_COLLIDER_ID: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// A new [`SdfCollider::id`]. The counter wraps after `2^64` colliders,
/// which no process builds, so ids are not checked for reuse.
#[cfg(feature = "std")]
fn next_collider_id() -> u64 {
    NEXT_COLLIDER_ID.fetch_add(1, core::sync::atomic::Ordering::Relaxed)
}

/// The placement of a distance field in the world: position, orientation
/// and uniform scale, with the inverse rotation and the scale as `f32`
/// precomputed.
///
/// A field is evaluated in its local space: a world point `p` is queried at
/// `R⁻¹ (p - position) / scale`, the returned distance is multiplied by
/// `scale`, and a local normal is rotated by `R` back to world space. This is
/// the transform an [`SdfCollider`] applies; [`SdfCollider::frame`] returns
/// the collider's own frame (from its cached values, so a collider and its
/// frame agree bit for bit even when the cache was not refreshed with
/// [`SdfCollider::update_cache`]).
///
/// A scale whose magnitude is below `1e-10` is inverted as `1`, as in
/// [`SdfCollider::with_scale`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfFrame {
    position: Vec3Fix,
    rotation: QuatFix,
    inv_rotation: QuatFix,
    scale_f32: f32,
    inv_scale_f32: f32,
}

impl SdfFrame {
    /// The world frame: no translation, no rotation, scale 1.
    pub const IDENTITY: Self = Self {
        position: Vec3Fix::ZERO,
        rotation: QuatFix::IDENTITY,
        inv_rotation: QuatFix::IDENTITY,
        scale_f32: 1.0,
        inv_scale_f32: 1.0,
    };

    /// A field placed at `position`, rotated by `rotation`, scaled by `scale`.
    ///
    /// `rotation` is used as a unit quaternion (normalized unless its squared
    /// length is within `2^-32` of one, which is kept bit for bit): applying
    /// a quaternion `q` scales what it rotates by `|q|^2`.
    #[must_use]
    pub fn new(position: Vec3Fix, rotation: QuatFix, scale: Fix128) -> Self {
        let rotation = rotation.unit_rotation();
        let s = scale.to_f32();
        Self {
            position,
            rotation,
            inv_rotation: rotation.conjugate(),
            scale_f32: s,
            inv_scale_f32: if s.abs() < 1e-10 { 1.0 } else { 1.0 / s },
        }
    }

    /// The uniform scale as `f32` (local distances are multiplied by it).
    #[must_use]
    pub fn scale_f32(&self) -> f32 {
        self.scale_f32
    }

    /// Transform a world-space point to the field's local space (f32).
    #[cfg(feature = "std")]
    #[inline]
    pub(crate) fn world_to_local(&self, world_point: Vec3Fix) -> (f32, f32, f32) {
        let relative = world_point - self.position;
        let local = self.inv_rotation.rotate_vec(relative);
        let (lx, ly, lz) = local.to_f32();
        let inv_s = self.inv_scale_f32;
        (lx * inv_s, ly * inv_s, lz * inv_s)
    }

    /// A world-space direction in the field's local space, as a unit `f32`
    /// vector (rotation only; a uniform scale does not change a direction).
    /// The zero vector for a zero direction.
    #[cfg(feature = "std")]
    #[inline]
    pub(crate) fn world_dir_to_local(&self, world_dir: Vec3Fix) -> (f32, f32, f32) {
        let (x, y, z) = self.inv_rotation.rotate_vec(world_dir).to_f32();
        let len = (x * x + y * y + z * z).sqrt();
        if len > 0.0 {
            (x / len, y / len, z / len)
        } else {
            (0.0, 0.0, 0.0)
        }
    }

    /// Transform a local-space normal to world space (Fix128).
    #[cfg(feature = "std")]
    #[inline]
    pub(crate) fn local_normal_to_world(&self, nx: f32, ny: f32, nz: f32) -> Vec3Fix {
        let local_n = Vec3Fix::from_f32(nx, ny, nz);
        self.rotation.rotate_vec(local_n).normalize()
    }
}

/// `Err` when `field` has walls and its clearance is not positive (NaN
/// included): the early catch of the constructors, the same rule as
/// `reach_refusal` with reach 0 at scale 1 (a positive scale keeps the sign).
fn refuse_no_clearance(field: &dyn SdfField) -> Result<(), WalledFieldRefusal> {
    let clearance = field.wall_clearance();
    if field.walled() && (clearance.is_nan() || clearance <= 0.0) {
        Err(WalledFieldRefusal::NoClearance { clearance })
    } else {
        Ok(())
    }
}

/// Sentinel value for static (world-fixed) SDF colliders
pub const SDF_STATIC: usize = usize::MAX;

impl SdfCollider {
    /// Create a new SDF collider attached to the world (static).
    ///
    /// `rotation` is stored as a unit quaternion (normalized unless its
    /// squared length is within `2^-32` of one): applying a quaternion `q`
    /// scales what it rotates by `|q|^2`.
    ///
    /// # Errors
    ///
    /// [`WalledFieldRefusal::NoClearance`] when the field has walls and its
    /// wall clearance is not positive: no entry that reads
    /// the field at a point could use it, so it is refused here, before the
    /// world holds it. This is an early refusal, not the gate: a field answers
    /// through `&self` and may change its answers after construction (and
    /// `field` is a public field), so every entry checks again when it reads
    /// the field, and those checks are the gate.
    pub fn new_static(
        field: Box<dyn SdfField>,
        position: Vec3Fix,
        rotation: QuatFix,
    ) -> Result<Self, WalledFieldRefusal> {
        refuse_no_clearance(&*field)?;
        let rotation = rotation.unit_rotation();
        Ok(Self {
            field,
            position,
            inv_rotation: rotation.conjugate(),
            rotation,
            scale: Fix128::ONE,
            body_index: SDF_STATIC,
            scale_f32: 1.0,
            inv_scale_f32: 1.0,
            #[cfg(feature = "std")]
            id: next_collider_id(),
        })
    }

    /// Create a new SDF collider attached to a rigid body.
    ///
    /// The field's local origin is the body's position and its local axes are
    /// the body's axes. The collider starts at the world origin with no
    /// rotation and does not follow the body by itself: the body's pose is
    /// copied in by [`Self::sync_to_body`] (or [`sync_dynamic_sdf_colliders`]
    /// for a whole set), which has to run after the body moves and before the
    /// collider is queried.
    ///
    /// # Errors
    ///
    /// As [`Self::new_static`]: a field with walls and no positive clearance.
    pub fn new_dynamic(
        field: Box<dyn SdfField>,
        body_index: usize,
    ) -> Result<Self, WalledFieldRefusal> {
        refuse_no_clearance(&*field)?;
        Ok(Self {
            field,
            position: Vec3Fix::ZERO,
            rotation: QuatFix::IDENTITY,
            inv_rotation: QuatFix::IDENTITY,
            scale: Fix128::ONE,
            body_index,
            scale_f32: 1.0,
            inv_scale_f32: 1.0,
            #[cfg(feature = "std")]
            id: next_collider_id(),
        })
    }

    /// Set uniform scale
    #[must_use]
    pub fn with_scale(mut self, scale: Fix128) -> Self {
        self.scale = scale;
        let s = scale.to_f32();
        self.scale_f32 = s;
        self.inv_scale_f32 = if s.abs() < 1e-10 { 1.0 } else { 1.0 / s };
        self
    }

    /// Recompute cached fields after changing position/rotation externally.
    ///
    /// The queries read the cached inverse rotation and scale, so a collider
    /// whose `rotation` or `scale` field was written directly keeps answering
    /// for the old orientation and scale until this is called.
    /// [`Self::set_pose`], [`Self::sync_to_body`],
    /// [`crate::solver::PhysicsWorld::add_sdf_collider`] and the start of
    /// every world step (for every collider in
    /// [`crate::solver::PhysicsWorld::sdf_colliders`]) call it themselves.
    /// `rotation` is brought to unit length first (kept bit for bit when its
    /// squared length is within `2^-32` of one).
    pub fn update_cache(&mut self) {
        self.rotation = self.rotation.unit_rotation();
        self.inv_rotation = self.rotation.conjugate();
        let s = self.scale.to_f32();
        self.scale_f32 = s;
        self.inv_scale_f32 = if s.abs() < 1e-10 { 1.0 } else { 1.0 / s };
    }

    /// Place the collider at `position` with orientation `rotation` and
    /// refresh the cached inverse rotation, so every query that follows
    /// evaluates the field in the new placement. The scale is kept. The
    /// rotation is stored as a unit quaternion (see [`Self::update_cache`]).
    pub fn set_pose(&mut self, position: Vec3Fix, rotation: QuatFix) {
        self.position = position;
        self.rotation = rotation;
        self.update_cache();
    }

    /// Copy the pose of the body this collider is attached to:
    /// `set_pose(bodies[body_index].position, bodies[body_index].rotation)`.
    ///
    /// Returns `true` when the pose was copied. A static collider
    /// ([`SDF_STATIC`]) or a `body_index` outside `bodies` is left untouched
    /// and gives `false`.
    pub fn sync_to_body(&mut self, bodies: &[crate::solver::RigidBody]) -> bool {
        if self.body_index == SDF_STATIC {
            return false;
        }
        match bodies.get(self.body_index) {
            Some(body) => {
                self.set_pose(body.position, body.rotation);
                true
            }
            None => false,
        }
    }

    /// Transform world-space point to SDF local space (f32).
    ///
    /// Uses cached `inv_rotation` and `inv_scale_f32` to avoid recomputation.
    #[cfg(feature = "std")]
    #[inline]
    pub(crate) fn world_to_local(&self, world_point: Vec3Fix) -> (f32, f32, f32) {
        self.frame().world_to_local(world_point)
    }

    /// Transform local-space normal to world space (Fix128).
    #[cfg(feature = "std")]
    #[inline]
    pub(crate) fn local_normal_to_world(&self, nx: f32, ny: f32, nz: f32) -> Vec3Fix {
        self.frame().local_normal_to_world(nx, ny, nz)
    }

    /// The collider's placement as an [`SdfFrame`], taken from its cached
    /// inverse rotation and scale (the values every query uses), so a
    /// collider and its frame transform points identically.
    #[must_use]
    pub fn frame(&self) -> SdfFrame {
        SdfFrame {
            position: self.position,
            rotation: self.rotation,
            inv_rotation: self.inv_rotation,
            scale_f32: self.scale_f32,
            inv_scale_f32: self.inv_scale_f32,
        }
    }
}

/// Move every dynamic collider of `colliders` to the current pose of the
/// body it is attached to ([`SdfCollider::sync_to_body`]); static colliders
/// are not touched. Returns how many colliders were moved.
///
/// The queries below take the collider as it is stored, so a set that holds
/// colliders made by [`SdfCollider::new_dynamic`] has to be synced after the
/// bodies move and before it is queried.
pub fn sync_dynamic_sdf_colliders(
    colliders: &mut [SdfCollider],
    bodies: &[crate::solver::RigidBody],
) -> usize {
    let mut moved = 0;
    for collider in colliders {
        if collider.sync_to_body(bodies) {
            moved += 1;
        }
    }
    moved
}

// ============================================================================
// Collision Detection Functions
// ============================================================================

/// Collide a single point against an SDF.
///
/// Returns a contact if the point is inside the SDF (distance < 0).
/// - `depth` = penetration depth (positive)
/// - `normal` = direction to push the point out
/// - `point_a` = the query point itself
/// - `point_b` = nearest surface point
///
/// Optimization: evaluates distance first (1 eval), then normal only on hit (4 evals).
///
/// # Errors
///
/// [`WalledFieldRefusal::NoClearance`] when the field has walls
/// ([`SdfField::walled`]) and no positive clearance, and
/// [`WalledFieldRefusal::ReachOverClearance`] when the reach (radius plus
/// margin) is larger than its clearance: the field read at one point is
/// trusted only within the clearance. The field is read no further.
#[cfg(feature = "std")]
pub fn collide_point_sdf(
    point: Vec3Fix,
    sdf: &SdfCollider,
) -> Result<Option<Contact>, WalledFieldRefusal> {
    collide_point_sdf_field(point, &*sdf.field, &sdf.frame())
}

/// [`collide_point_sdf`] against a borrowed field placed by `frame`.
///
/// `field` need not be `'static`, `Send` or `Sync` (see [`SdfQuery`]); the
/// result is bit for bit that of [`collide_point_sdf`] for a collider with
/// the same field and [`SdfCollider::frame`]. A point on the surface or
/// outside (world distance `>= 0`) gives `None`.
///
/// # Errors
///
/// [`WalledFieldRefusal::NoClearance`] when the field has walls
/// ([`SdfField::walled`]) and no positive clearance, and
/// [`WalledFieldRefusal::ReachOverClearance`] when the reach (radius plus
/// margin) is larger than its clearance: the field read at one point is
/// trusted only within the clearance. The field is read no further.
#[cfg(feature = "std")]
pub fn collide_point_sdf_field<F: SdfQuery + ?Sized>(
    point: Vec3Fix,
    field: &F,
    frame: &SdfFrame,
) -> Result<Option<Contact>, WalledFieldRefusal> {
    collide_point_sdf_within(point, field, frame, 0.0)
}

/// [`collide_point_sdf_field`] that also reports a point outside the field
/// by less than `margin` (world units, `≥ 0`) as a contact with a gap: its
/// `depth` is then `−distance` (negative), the speculative contact of Catto,
/// "Continuous Collision", GDC 2013. With `margin = 0` it is
/// [`collide_point_sdf_field`] bit for bit.
#[cfg(feature = "std")]
pub(crate) fn collide_point_sdf_within<F: SdfQuery + ?Sized>(
    point: Vec3Fix,
    field: &F,
    frame: &SdfFrame,
    margin: f32,
) -> Result<Option<Contact>, WalledFieldRefusal> {
    let token = checked_reach(field, frame.scale_f32(), margin)?;
    collide_point_checked(point, field, frame, margin, &token)
}

/// [`collide_point_sdf_within`] with a [`CheckedReach`] made for this field
/// and scale: the walls and clearance are read again (reach `margin`) and
/// refused as [`reach_refusal`] refuses them, then the point is tested.
#[cfg(feature = "std")]
pub(crate) fn collide_point_checked<F: SdfQuery + ?Sized>(
    point: Vec3Fix,
    field: &F,
    frame: &SdfFrame,
    margin: f32,
    token: &CheckedReach,
) -> Result<Option<Contact>, WalledFieldRefusal> {
    point_contact(point, field, frame, margin, token)
}

/// The point test of [`collide_point_checked`]: the distance and the normal
/// are each read through `token` (reach `margin`).
#[cfg(feature = "std")]
fn point_contact<F: SdfQuery + ?Sized>(
    point: Vec3Fix,
    field: &F,
    frame: &SdfFrame,
    margin: f32,
    token: &CheckedReach,
) -> Result<Option<Contact>, WalledFieldRefusal> {
    let (lx, ly, lz) = frame.world_to_local(point);

    // Early-out: distance only (1 eval instead of 5)
    token.read(field, frame.scale_f32(), margin)?;
    let dist = field.query_distance(lx, ly, lz);
    let world_dist = dist * frame.scale_f32();

    if world_dist >= margin {
        return Ok(None); // Outside (beyond the margin) or on the surface
    }

    // Only compute normal for penetrating points (4 additional evals)
    token.read(field, frame.scale_f32(), margin)?;
    let (nx, ny, nz) = field.query_normal(lx, ly, lz);

    let depth = Fix128::from_f32(-world_dist);
    let normal = frame.local_normal_to_world(nx, ny, nz);
    let surface_point = point + normal * depth;

    Ok(Some(Contact {
        depth,
        normal,
        point_a: point,
        point_b: surface_point,
    }))
}

/// Collide a sphere against an SDF.
///
/// Evaluates distance at sphere center, then adjusts by radius.
///
/// Optimization: evaluates distance first (1 eval), then normal only on hit (4 evals).
/// Most bodies are NOT colliding, so this saves 4 evals per non-colliding body.
///
/// # Errors
///
/// [`WalledFieldRefusal::NoClearance`] when the field has walls
/// ([`SdfField::walled`]) and no positive clearance, and
/// [`WalledFieldRefusal::ReachOverClearance`] when the reach (radius plus
/// margin) is larger than its clearance: the field read at one point is
/// trusted only within the clearance. The field is read no further.
#[cfg(feature = "std")]
pub fn collide_sphere_sdf(
    center: Vec3Fix,
    radius: Fix128,
    sdf: &SdfCollider,
) -> Result<Option<Contact>, WalledFieldRefusal> {
    collide_sphere_sdf_field(center, radius, &*sdf.field, &sdf.frame())
}

/// [`collide_sphere_sdf`] against a borrowed field placed by `frame`.
///
/// `field` need not be `'static`, `Send` or `Sync` (see [`SdfQuery`]); the
/// result is bit for bit that of [`collide_sphere_sdf`] for a collider with
/// the same field and [`SdfCollider::frame`]. A sphere that does not reach
/// the surface (`radius - world distance <= 0`) gives `None`; with zero
/// `radius` this is the point test with the touching case excluded.
///
/// # Errors
///
/// [`WalledFieldRefusal::NoClearance`] when the field has walls
/// ([`SdfField::walled`]) and no positive clearance, and
/// [`WalledFieldRefusal::ReachOverClearance`] when the reach (radius plus
/// margin) is larger than its clearance: the field read at one point is
/// trusted only within the clearance. The field is read no further.
#[cfg(feature = "std")]
pub fn collide_sphere_sdf_field<F: SdfQuery + ?Sized>(
    center: Vec3Fix,
    radius: Fix128,
    field: &F,
    frame: &SdfFrame,
) -> Result<Option<Contact>, WalledFieldRefusal> {
    collide_sphere_sdf_within(center, radius, field, frame, 0.0)
}

/// [`collide_sphere_sdf_field`] that also reports a sphere short of the
/// surface by less than `margin` (world units, `≥ 0`) as a contact with a
/// gap (negative `depth`, a speculative contact). With `margin = 0` it is
/// [`collide_sphere_sdf_field`] bit for bit.
#[cfg(feature = "std")]
pub(crate) fn collide_sphere_sdf_within<F: SdfQuery + ?Sized>(
    center: Vec3Fix,
    radius: Fix128,
    field: &F,
    frame: &SdfFrame,
    margin: f32,
) -> Result<Option<Contact>, WalledFieldRefusal> {
    let token = checked_reach(field, frame.scale_f32(), sphere_reach(radius, margin))?;
    collide_sphere_checked(center, radius, field, frame, margin, &token)
}

/// [`collide_sphere_sdf_within`] with a [`CheckedReach`] made for this field
/// and scale: the walls and clearance are read again (reach
/// `radius + margin`) and refused as [`reach_refusal`] refuses them, then the
/// sphere is tested.
#[cfg(feature = "std")]
pub(crate) fn collide_sphere_checked<F: SdfQuery + ?Sized>(
    center: Vec3Fix,
    radius: Fix128,
    field: &F,
    frame: &SdfFrame,
    margin: f32,
    token: &CheckedReach,
) -> Result<Option<Contact>, WalledFieldRefusal> {
    sphere_contact(center, radius, field, frame, margin, token)
}

/// How far from its centre a sphere's contact trusts the distance: a contact
/// is a distance under the radius plus the margin. The reach of the checks of
/// the sphere and the capsule contacts.
#[cfg(feature = "std")]
fn sphere_reach(radius: Fix128, margin: f32) -> f32 {
    radius.to_f32() + margin
}

/// The sphere test of [`collide_sphere_checked`]: the distance and the normal
/// are each read through `token` (reach `radius + margin`).
#[cfg(feature = "std")]
fn sphere_contact<F: SdfQuery + ?Sized>(
    center: Vec3Fix,
    radius: Fix128,
    field: &F,
    frame: &SdfFrame,
    margin: f32,
    token: &CheckedReach,
) -> Result<Option<Contact>, WalledFieldRefusal> {
    let (lx, ly, lz) = frame.world_to_local(center);

    // Early-out: distance only (1 eval)
    token.read(field, frame.scale_f32(), sphere_reach(radius, margin))?;
    let dist = field.query_distance(lx, ly, lz);
    let world_dist = dist * frame.scale_f32();
    let radius_f32 = radius.to_f32();

    // Penetration = radius - distance_to_surface
    let penetration = radius_f32 - world_dist;

    if penetration <= -margin {
        return Ok(None); // Sphere doesn't reach the surface (nor the margin)
    }

    // Only compute normal for penetrating spheres (4 additional evals)
    token.read(field, frame.scale_f32(), sphere_reach(radius, margin))?;
    let (nx, ny, nz) = field.query_normal(lx, ly, lz);

    let depth = Fix128::from_f32(penetration);
    let normal = frame.local_normal_to_world(nx, ny, nz);

    // Contact point on sphere surface (toward SDF)
    let point_a = center - normal * radius;
    // Contact point on SDF surface
    let point_b = center - normal * Fix128::from_f32(world_dist);

    Ok(Some(Contact {
        depth,
        normal,
        point_a,
        point_b,
    }))
}

/// Collide a capsule against an SDF.
///
/// Samples 3 points along the capsule axis (endpoints + midpoint),
/// returns the deepest penetrating contact.
///
/// # Errors
///
/// [`WalledFieldRefusal::NoClearance`] when the field has walls
/// ([`SdfField::walled`]) and no positive clearance, and
/// [`WalledFieldRefusal::ReachOverClearance`] when the reach (radius plus
/// margin) is larger than its clearance: the field read at one point is
/// trusted only within the clearance. The field is read no further.
#[cfg(feature = "std")]
pub fn collide_capsule_sdf(
    a: Vec3Fix,
    b: Vec3Fix,
    radius: Fix128,
    sdf: &SdfCollider,
) -> Result<Option<Contact>, WalledFieldRefusal> {
    let token = checked_reach_of(sdf, sphere_reach(radius, 0.0))?;
    collide_capsule_checked(a, b, radius, sdf, 0.0, &token)
}

/// [`collide_capsule_sdf`] with a speculative `margin` (see
/// [`collide_sphere_sdf_within`]) and a [`CheckedReach`] made for `sdf`: the
/// walls and clearance are read again (reach `radius + margin`) and refused
/// as [`reach_refusal`] refuses them, then the three spheres are tested.
#[cfg(feature = "std")]
pub(crate) fn collide_capsule_checked(
    a: Vec3Fix,
    b: Vec3Fix,
    radius: Fix128,
    sdf: &SdfCollider,
    margin: f32,
    token: &CheckedReach,
) -> Result<Option<Contact>, WalledFieldRefusal> {
    token.read_collider(sdf, sphere_reach(radius, margin))?;
    let frame = sdf.frame();
    let mid = Vec3Fix::new((a.x + b.x).half(), (a.y + b.y).half(), (a.z + b.z).half());

    let samples = [a, mid, b];
    let mut best: Option<Contact> = None;

    for &point in &samples {
        if let Some(contact) = sphere_contact(point, radius, &*sdf.field, &frame, margin, token)? {
            match &best {
                Some(prev) if prev.depth >= contact.depth => {}
                _ => best = Some(contact),
            }
        }
    }

    Ok(best)
}

/// The 27 points of a box that decide its contact with a field: its 8 corners, 12
/// edge midpoints, 6 face centres and its centre (`centre + R · (i·hx, j·hy, k·hz)`
/// for `i, j, k ∈ {−1, 0, 1}`). A flat field is deepest at a corner; a curved one
/// (a ball, a hill) can be deepest at a face centre or an edge midpoint.
#[cfg(feature = "std")]
#[must_use]
pub(crate) fn box_sample_points(
    center: Vec3Fix,
    half_extents: Vec3Fix,
    rotation: QuatFix,
) -> [Vec3Fix; 27] {
    let mut points = [center; 27];
    let steps = [-Fix128::ONE, Fix128::ZERO, Fix128::ONE];
    let mut n = 0;
    for &i in &steps {
        for &j in &steps {
            for &k in &steps {
                let local =
                    Vec3Fix::new(half_extents.x * i, half_extents.y * j, half_extents.z * k);
                points[n] = center + rotation.unit_rotation().rotate_vec(local);
                n += 1;
            }
        }
    }
    points
}

/// The deepest contact of a set of points with an SDF, with a
/// [`CheckedReach`] made for `sdf`: the walls and clearance are read again
/// (reach `margin`) and refused as [`reach_refusal`] refuses them, then the
/// points are tested.
#[cfg(feature = "std")]
pub(crate) fn collide_points_checked(
    points: &[Vec3Fix],
    sdf: &SdfCollider,
    margin: f32,
    token: &CheckedReach,
) -> Result<Option<Contact>, WalledFieldRefusal> {
    token.read_collider(sdf, margin)?;
    let mut best: Option<Contact> = None;
    let frame = sdf.frame();
    for &point in points {
        if let Some(contact) = point_contact(point, &*sdf.field, &frame, margin, token)? {
            match &best {
                Some(prev) if prev.depth >= contact.depth => {}
                _ => best = Some(contact),
            }
        }
    }
    Ok(best)
}

/// Collide an AABB against an SDF.
///
/// Samples 27 points of the box (corners, edge midpoints, face centres, centre;
/// `box_sample_points`) and returns the deepest penetrating contact. Exact for a
/// flat field; for a curved one the deepest point of the box can lie between the
/// samples.
///
/// # Errors
///
/// [`WalledFieldRefusal::NoClearance`] when the field has walls
/// ([`SdfField::walled`]) and no positive clearance, and
/// [`WalledFieldRefusal::ReachOverClearance`] when the reach (radius plus
/// margin) is larger than its clearance: the field read at one point is
/// trusted only within the clearance. The field is read no further.
#[cfg(feature = "std")]
pub fn collide_aabb_sdf(
    min: Vec3Fix,
    max: Vec3Fix,
    sdf: &SdfCollider,
) -> Result<Option<Contact>, WalledFieldRefusal> {
    let token = checked_reach_of(sdf, 0.0)?;
    collide_aabb_checked(min, max, sdf, &token)
}

/// The 27 points of [`collide_aabb_sdf`] with a [`CheckedReach`] made for
/// `sdf` (read again at reach 0 by [`collide_points_checked`]): the deepest
/// penetrating contact of the box `min`..`max` (its centre and half extents
/// from those corners).
#[cfg(feature = "std")]
pub(crate) fn collide_aabb_checked(
    min: Vec3Fix,
    max: Vec3Fix,
    sdf: &SdfCollider,
    token: &CheckedReach,
) -> Result<Option<Contact>, WalledFieldRefusal> {
    let center = Vec3Fix::new(
        (min.x + max.x).half(),
        (min.y + max.y).half(),
        (min.z + max.z).half(),
    );
    let half = Vec3Fix::new(
        (max.x - min.x).half(),
        (max.y - min.y).half(),
        (max.z - min.z).half(),
    );
    collide_points_checked(
        &box_sample_points(center, half, QuatFix::IDENTITY),
        sdf,
        0.0,
        token,
    )
}

/// Detect all SDF collisions for a set of bodies.
///
/// For each body, tests against all SDF colliders and returns contacts.
/// Bodies with `inv_mass == 0` (static) are skipped, and so is the collider
/// attached to the body itself. Each collider is queried at its stored pose;
/// call [`sync_dynamic_sdf_colliders`] first when the set holds dynamic
/// colliders.
///
/// # Errors
///
/// [`SdfPairRefusal`] for the first (body, collider) pair, in body then
/// collider order, whose sphere test [`collide_sphere_sdf`] refuses; no
/// contact list is returned then.
#[cfg(feature = "std")]
pub fn detect_sdf_contacts(
    bodies: &[crate::solver::RigidBody],
    sdf_colliders: &[SdfCollider],
    collision_radius: Fix128,
) -> Result<Vec<(usize, Contact)>, SdfPairRefusal> {
    let mut contacts = Vec::new();

    for (body_idx, body) in bodies.iter().enumerate() {
        if body.is_static() {
            continue;
        }

        for (collider_idx, sdf) in sdf_colliders.iter().enumerate() {
            // Skip self-collision
            if sdf.body_index == body_idx {
                continue;
            }

            // Treat each body as a sphere with the given collision radius
            let contact =
                collide_sphere_sdf(body.position, collision_radius, sdf).map_err(|refusal| {
                    SdfPairRefusal {
                        body: body_idx,
                        collider: collider_idx,
                        refusal,
                    }
                })?;
            if let Some(contact) = contact {
                contacts.push((body_idx, contact));
            }
        }
    }

    Ok(contacts)
}

/// A query over (body, SDF collider) pairs refused for one pair: the pair's
/// indices and why its field could not be read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfPairRefusal {
    /// The body's index
    pub body: usize,
    /// The SDF collider's index
    pub collider: usize,
    /// Why the field was not read
    pub refusal: WalledFieldRefusal,
}

impl core::fmt::Display for SdfPairRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "body {} against SDF collider {}: {}",
            self.body, self.collider, self.refusal
        )
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    /// Simple unit sphere SDF for testing
    fn unit_sphere() -> ClosureSdf {
        ClosureSdf::new(
            |x, y, z| z.mul_add(z, x.mul_add(x, y * y)).sqrt() - 1.0,
            |x, y, z| {
                let len = z.mul_add(z, x.mul_add(x, y * y)).sqrt();
                if len < 1e-10 {
                    (0.0, 1.0, 0.0) // Degenerate: point normal upward
                } else {
                    (x / len, y / len, z / len)
                }
            },
        )
    }

    /// Infinite ground plane at y=0 (negative below)
    fn ground_plane() -> ClosureSdf {
        ClosureSdf::new(|_x, y, _z| y, |_x, _y, _z| (0.0, 1.0, 0.0))
    }

    /// The floor `y = 0` with walls `clearance` (f32 bits, shared) from it.
    struct Walled(std::sync::Arc<std::sync::atomic::AtomicU32>);

    impl SdfField for Walled {
        fn distance(&self, _x: f32, y: f32, _z: f32) -> f32 {
            y
        }
        fn normal(&self, _x: f32, _y: f32, _z: f32) -> (f32, f32, f32) {
            (0.0, 1.0, 0.0)
        }
        fn wall_clearance(&self) -> f32 {
            f32::from_bits(self.0.load(std::sync::atomic::Ordering::SeqCst))
        }
    }

    /// A token checked with clearance 1/2, the clearance then lowered to
    /// 1/8: each read checks the walls and clearance again, so the old token
    /// is refused at the read with the clearance as it is now, for the point
    /// (reach 0 is still within 1/8), the sphere, the capsule and the points
    /// alike. oracle: `reach_refusal`'s rule on the field as it answers at
    /// the read.
    #[test]
    fn a_token_is_refused_when_the_clearance_was_lowered_after_its_check() {
        use std::sync::atomic::{AtomicU32, Ordering};
        let clearance = std::sync::Arc::new(AtomicU32::new(0.5_f32.to_bits()));
        let sdf = SdfCollider::new_static(
            Box::new(Walled(std::sync::Arc::clone(&clearance))),
            Vec3Fix::ZERO,
            QuatFix::IDENTITY,
        )
        .expect("a positive clearance");
        let radius = Fix128::from_ratio(1, 4);
        let at = Vec3Fix::from_f32(0.0, 0.1, 0.0);
        let token = checked_reach_of(&sdf, 0.25).expect("1/4 within 1/2");
        let frame = sdf.frame();
        let sphere = || collide_sphere_checked(at, radius, &*sdf.field, &frame, 0.0, &token);
        assert!(matches!(sphere(), Ok(Some(_))), "{:?}", sphere());
        clearance.store(0.125_f32.to_bits(), Ordering::SeqCst);
        let over = Err(WalledFieldRefusal::ReachOverClearance {
            reach: 0.25,
            clearance: 0.125,
        });
        assert_eq!(sphere(), over, "the sphere read with the old token");
        assert_eq!(
            collide_capsule_checked(at, at, radius, &sdf, 0.0, &token),
            over,
            "the capsule"
        );
        assert_eq!(
            collide_points_checked(&[at], &sdf, 0.25, &token),
            over,
            "points with a margin of 1/4"
        );
        assert!(
            collide_point_checked(at, &*sdf.field, &frame, 0.0, &token).is_ok(),
            "a point (reach 0) is still within 1/8"
        );
        clearance.store(0.0_f32.to_bits(), Ordering::SeqCst);
        assert_eq!(
            collide_point_checked(at, &*sdf.field, &frame, 0.0, &token),
            Err(WalledFieldRefusal::NoClearance { clearance: 0.0 }),
            "the point once the clearance is 0"
        );
    }

    /// A clearance turned NaN after the token's check is refused at the read
    /// (NaN is a field with walls and no clearance, not a field without
    /// walls).
    #[test]
    fn a_token_is_refused_when_the_clearance_turned_nan_after_its_check() {
        use std::sync::atomic::{AtomicU32, Ordering};
        let clearance = std::sync::Arc::new(AtomicU32::new(0.5_f32.to_bits()));
        let sdf = SdfCollider::new_static(
            Box::new(Walled(std::sync::Arc::clone(&clearance))),
            Vec3Fix::ZERO,
            QuatFix::IDENTITY,
        )
        .expect("a positive clearance");
        let token = checked_reach_of(&sdf, 0.0).expect("within 1/2");
        clearance.store(f32::NAN.to_bits(), Ordering::SeqCst);
        let got = collide_points_checked(&[Vec3Fix::ZERO], &sdf, 0.0, &token);
        assert!(
            matches!(got, Err(WalledFieldRefusal::NoClearance { clearance }) if clearance.is_nan()),
            "{got:?}"
        );
    }

    /// A token made for one collider and read on another is a bug of the
    /// crate: the read is refused before anything is read.
    #[test]
    fn a_token_read_on_another_collider_is_refused() {
        let a = SdfCollider::new_static(Box::new(ground_plane()), Vec3Fix::ZERO, QuatFix::IDENTITY)
            .expect("no walls");
        let b = SdfCollider::new_static(Box::new(ground_plane()), Vec3Fix::ZERO, QuatFix::IDENTITY)
            .expect("no walls");
        assert_ne!(a.id, b.id, "two colliders have two ids");
        let token = checked_reach_of(&a, 0.0).expect("no walls");
        assert_eq!(
            collide_points_checked(&[Vec3Fix::ZERO], &b, 0.0, &token),
            Err(WalledFieldRefusal::TokenCollider)
        );
        // a field checked on its own is no check of a collider
        let token = checked_reach(&ground_plane(), 1.0, 0.0).expect("no walls");
        assert_eq!(
            token.read_collider(&a, 0.0),
            Err(WalledFieldRefusal::TokenCollider)
        );
        // the right collider reads
        let token = checked_reach_of(&a, 0.0).expect("no walls");
        assert_eq!(token.read_collider(&a, 0.0), Ok(()));
    }

    /// A token checked at one scale and read at another is a bug of the
    /// crate (its reach was measured in other units): refused with both
    /// scales, before anything is read.
    #[test]
    fn a_token_read_at_another_scale_is_refused() {
        let field = ground_plane();
        let token = checked_reach(&field, 1.0, 0.0).expect("no walls");
        assert_eq!(
            token.read(&field, 2.0, 0.0),
            Err(WalledFieldRefusal::TokenScale {
                checked: 1.0,
                read: 2.0,
            })
        );
        assert_eq!(token.read(&field, 1.0, 0.0), Ok(()));
    }

    #[test]
    fn test_point_outside_sphere() {
        let sdf =
            SdfCollider::new_static(Box::new(unit_sphere()), Vec3Fix::ZERO, QuatFix::IDENTITY)
                .expect("a field without walls or with positive clearance");

        // Point at (2, 0, 0) — outside sphere of radius 1
        let point = Vec3Fix::from_f32(2.0, 0.0, 0.0);
        let result = collide_point_sdf(point, &sdf).expect("the field has no walls");
        assert!(result.is_none(), "Point outside sphere should not collide");
    }

    #[test]
    fn test_point_inside_sphere() {
        let sdf =
            SdfCollider::new_static(Box::new(unit_sphere()), Vec3Fix::ZERO, QuatFix::IDENTITY)
                .expect("a field without walls or with positive clearance");

        // Point at (0.5, 0, 0) — inside sphere of radius 1
        let point = Vec3Fix::from_f32(0.5, 0.0, 0.0);
        let result = collide_point_sdf(point, &sdf).expect("the field has no walls");
        assert!(result.is_some(), "Point inside sphere should collide");

        let contact = result.unwrap();
        // Penetration depth should be ~0.5
        let depth = contact.depth.to_f32();
        assert!(
            (depth - 0.5).abs() < 0.05,
            "Depth should be ~0.5, got {depth}"
        );

        // Normal should point in +X
        let (nx, _, _) = contact.normal.to_f32();
        assert!(nx > 0.9, "Normal should point in +X, got {nx}");
    }

    #[test]
    fn test_sphere_vs_ground() {
        let sdf =
            SdfCollider::new_static(Box::new(ground_plane()), Vec3Fix::ZERO, QuatFix::IDENTITY)
                .expect("a field without walls or with positive clearance");

        // Sphere at y=0.5 with radius 1.0 — penetrates ground by 0.5
        let center = Vec3Fix::from_f32(0.0, 0.5, 0.0);
        let radius = Fix128::ONE;
        let result = collide_sphere_sdf(center, radius, &sdf).expect("the field has no walls");
        assert!(result.is_some(), "Sphere should penetrate ground");

        let contact = result.unwrap();
        let depth = contact.depth.to_f32();
        assert!(
            (depth - 0.5).abs() < 0.05,
            "Penetration should be ~0.5, got {depth}"
        );
    }

    #[test]
    fn test_sphere_above_ground() {
        let sdf =
            SdfCollider::new_static(Box::new(ground_plane()), Vec3Fix::ZERO, QuatFix::IDENTITY)
                .expect("a field without walls or with positive clearance");

        // Sphere at y=2.0 with radius 1.0 — floating above ground
        let center = Vec3Fix::from_f32(0.0, 2.0, 0.0);
        let radius = Fix128::ONE;
        let result = collide_sphere_sdf(center, radius, &sdf).expect("the field has no walls");
        assert!(result.is_none(), "Sphere above ground should not collide");
    }

    #[test]
    fn test_capsule_vs_ground() {
        let sdf =
            SdfCollider::new_static(Box::new(ground_plane()), Vec3Fix::ZERO, QuatFix::IDENTITY)
                .expect("a field without walls or with positive clearance");

        // Horizontal capsule at y=0.3, radius=0.5 — penetrates
        let a = Vec3Fix::from_f32(-1.0, 0.3, 0.0);
        let b = Vec3Fix::from_f32(1.0, 0.3, 0.0);
        let radius = Fix128::from_f32(0.5);
        let result = collide_capsule_sdf(a, b, radius, &sdf).expect("the field has no walls");
        assert!(result.is_some(), "Capsule should penetrate ground");

        let contact = result.unwrap();
        let depth = contact.depth.to_f32();
        assert!(
            (depth - 0.2).abs() < 0.05,
            "Penetration should be ~0.2, got {depth}"
        );
    }

    #[test]
    fn test_translated_sdf() {
        // Sphere SDF centered at (5, 0, 0)
        let sdf = SdfCollider::new_static(
            Box::new(unit_sphere()),
            Vec3Fix::from_f32(5.0, 0.0, 0.0),
            QuatFix::IDENTITY,
        )
        .expect("a field without walls or with positive clearance");

        // Point at (5.5, 0, 0) — inside the translated sphere
        let point = Vec3Fix::from_f32(5.5, 0.0, 0.0);
        let result = collide_point_sdf(point, &sdf).expect("the field has no walls");
        assert!(
            result.is_some(),
            "Point inside translated sphere should collide"
        );

        // Point at (0, 0, 0) — far outside
        let origin = Vec3Fix::ZERO;
        let result2 = collide_point_sdf(origin, &sdf).expect("the field has no walls");
        assert!(
            result2.is_none(),
            "Origin should be outside translated sphere"
        );
    }

    #[test]
    fn test_scaled_sdf() {
        // Sphere scaled by 3x — effective radius 3
        let sdf =
            SdfCollider::new_static(Box::new(unit_sphere()), Vec3Fix::ZERO, QuatFix::IDENTITY)
                .expect("a field without walls or with positive clearance")
                .with_scale(Fix128::from_int(3));

        // Point at (2, 0, 0) — inside scaled sphere (radius 3)
        let point = Vec3Fix::from_f32(2.0, 0.0, 0.0);
        let result = collide_point_sdf(point, &sdf).expect("the field has no walls");
        assert!(
            result.is_some(),
            "Point inside scaled sphere should collide"
        );

        // Point at (4, 0, 0) — outside scaled sphere
        let point_outside = Vec3Fix::from_f32(4.0, 0.0, 0.0);
        let result2 = collide_point_sdf(point_outside, &sdf).expect("the field has no walls");
        assert!(
            result2.is_none(),
            "Point outside scaled sphere should not collide"
        );
    }

    #[test]
    fn test_aabb_vs_ground() {
        let sdf =
            SdfCollider::new_static(Box::new(ground_plane()), Vec3Fix::ZERO, QuatFix::IDENTITY)
                .expect("a field without walls or with positive clearance");

        // AABB with bottom at y=-0.5 — penetrates ground
        let min = Vec3Fix::from_f32(-1.0, -0.5, -1.0);
        let max = Vec3Fix::from_f32(1.0, 1.0, 1.0);
        let result = collide_aabb_sdf(min, max, &sdf).expect("the field has no walls");
        assert!(result.is_some(), "AABB below ground should collide");

        let contact = result.unwrap();
        let depth = contact.depth.to_f32();
        assert!(
            (depth - 0.5).abs() < 0.05,
            "Penetration should be ~0.5, got {depth}"
        );
    }

    #[test]
    fn detect_sdf_contacts_reports_penetrating_dynamic_bodies_with_closed_form_depth() {
        use crate::solver::RigidBody;
        let ground =
            SdfCollider::new_static(Box::new(ground_plane()), Vec3Fix::ZERO, QuatFix::IDENTITY)
                .expect("a field without walls or with positive clearance");
        // 単位球 SDF (原点) を body 5 に attach (self-collision skip の確認用)
        let attached = SdfCollider::new_dynamic(Box::new(unit_sphere()), 5)
            .expect("a field without walls or with positive clearance");
        let colliders = [ground, attached];
        let radius = Fix128::from_ratio(1, 2);

        let mut bodies = vec![
            // 0: dynamic、(5, 0.25, 0) → 地面貫入 0.5 - 0.25 = 0.25、球からは遠い
            RigidBody::new_dynamic(Vec3Fix::from_f32(5.0, 0.25, 0.0), Fix128::ONE),
            // 1: dynamic、(0, 2, 0) → 地面 非接触、球 距離 1 ≥ 0.5 → 非接触
            RigidBody::new_dynamic(Vec3Fix::from_f32(0.0, 2.0, 0.0), Fix128::ONE),
            // 2: static、y = -1 (完全貫入) でも skip
            RigidBody::new_static(Vec3Fix::from_f32(0.0, -1.0, 0.0)),
            // 3: dynamic、(0, 0, 5) 地面上 → 貫入 0.5、球からは距離 4 → 非接触
            RigidBody::new_dynamic(Vec3Fix::from_f32(0.0, 0.0, 5.0), Fix128::ONE),
            // 4: dynamic、(1.2, 3, 0) → 地面 非接触、球 距離 sqrt(10.44)-1 ≈ 2.23 → 非接触
            RigidBody::new_dynamic(Vec3Fix::from_f32(1.2, 3.0, 0.0), Fix128::ONE),
            // 5: dynamic、(1.2, 0, 0) → 地面貫入 0.5、自身に attach された球 SDF は skip
            RigidBody::new_dynamic(Vec3Fix::from_f32(1.2, 0.0, 0.0), Fix128::ONE),
        ];

        let contacts =
            detect_sdf_contacts(&bodies, &colliders, radius).expect("the field has no walls");
        let idxs: Vec<usize> = contacts.iter().map(|(i, _)| *i).collect();
        // body 順 → collider 順で列挙される
        assert_eq!(idxs, vec![0, 3, 5]);
        let expected_depth = [0.25_f32, 0.5, 0.5];
        for (k, want) in expected_depth.iter().enumerate() {
            let d = contacts[k].1.depth.to_f32();
            assert!(
                (d - want).abs() < 1e-5,
                "contact {k} depth {d}, want {want}"
            );
            let (nx, ny, nz) = contacts[k].1.normal.to_f32();
            assert!(nx.abs() < 1e-5 && (ny - 1.0).abs() < 1e-5 && nz.abs() < 1e-5);
            // point_b は SDF 表面 (y = 0)、point_a は球の最下点 (y = pos - 0.5)
            let (_, pby, _) = contacts[k].1.point_b.to_f32();
            let (_, pay, _) = contacts[k].1.point_a.to_f32();
            let (_, y, _) = bodies[idxs[k]].position.to_f32();
            assert!(pby.abs() < 1e-5, "contact {k} point_b.y {pby}");
            assert!(
                (pay - (y - 0.5)).abs() < 1e-5,
                "contact {k} point_a.y {pay}"
            );
        }

        // 同じ位置 (1.2, 0, 0) の別 body (index 6) は球 SDF との接触も報告される:
        // 距離 0.2 < 0.5 → 貫入 0.3、法線 +X (self-collision skip は index で判定)
        bodies.push(RigidBody::new_dynamic(
            Vec3Fix::from_f32(1.2, 0.0, 0.0),
            Fix128::ONE,
        ));
        let c2 = detect_sdf_contacts(&bodies, &colliders, radius).expect("the field has no walls");
        let idxs2: Vec<usize> = c2.iter().map(|(i, _)| *i).collect();
        assert_eq!(idxs2, vec![0, 3, 5, 6, 6]);
        let sphere_contact = &c2[4].1;
        let d = sphere_contact.depth.to_f32();
        assert!((d - 0.3).abs() < 1e-5, "sphere depth {d}");
        let (nx, ny, nz) = sphere_contact.normal.to_f32();
        assert!((nx - 1.0).abs() < 1e-5 && ny.abs() < 1e-5 && nz.abs() < 1e-5);

        // 半径 0 なら地面上 (y=0) の body は接触しない (penetration <= 0 → None)
        let none = detect_sdf_contacts(&bodies[3..4], &colliders[..1], Fix128::ZERO)
            .expect("the field has no walls");
        assert!(none.is_empty());
        // collider なし → 空
        assert!(detect_sdf_contacts(&bodies, &[], radius)
            .expect("the field has no walls")
            .is_empty());
    }
}
