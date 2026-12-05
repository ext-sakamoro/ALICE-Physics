//! Orientation-tracking extension for the sub-stepping TGS solver.
//!
//! Adds a unit-quaternion orientation to the 6-DOF body state and
//! provides the standard quaternion integration primitive:
//!
//! ```text
//! q_new = normalize(q + 0.5 · dt · (ω × q))
//! ```
//!
//! Here `ω × q` is the Hamilton product between the pure quaternion
//! `(ω.x, ω.y, ω.z, 0)` and the current orientation `q`. Integrating
//! the orientation at the end of a sub-step and then rebuilding the
//! world-frame inertia (`R · I_local · Rᵀ`) is the usual recipe for
//! layering full 6-DOF simulation on top of the existing hooks.
//!
//! The inertia is kept diagonal (principal axes, `inv_inertia_local`);
//! consumers that need a full symmetric world-frame inertia can rebuild one before
//! each sub-step using [`crate::math::Mat3Fix`].
//!
//! # Visibility
//!
//! `pub(crate)` since v0.14.0-preview.8 — see [`crate::solver_tgs`] for the
//! Option-C rationale.

#![allow(
    dead_code,
    reason = "6-DOF oriented TGS hooks are pub(crate) since 0.14.0-preview.8 and some helpers have no crate caller yet"
)]
#![allow(
    rustdoc::broken_intra_doc_links,
    reason = "docs link TGS items that became private with the pub(crate) change; links are kept until the references are rewritten"
)]

use crate::gyroscopic::FreeRotation;
use crate::math::{Fix128, QuatFix, Vec3Fix};
use crate::solver_tgs::{BodyLike, ContactLike, JointLike};

// ---------------------------------------------------------------------------
// Small `[Fix128; 3]` scratch layout used by the hooks family.
// ---------------------------------------------------------------------------

type Vec3 = [Fix128; 3];

const V_ZERO: Vec3 = [Fix128::ZERO, Fix128::ZERO, Fix128::ZERO];

/// Convert a `[Fix128; 3]` triple to a [`Vec3Fix`].
#[inline]
#[must_use]
pub(crate) fn to_vec3fix(v: Vec3) -> Vec3Fix {
    Vec3Fix {
        x: v[0],
        y: v[1],
        z: v[2],
    }
}

/// Convert a [`Vec3Fix`] to a `[Fix128; 3]` triple.
#[inline]
#[must_use]
pub(crate) fn from_vec3fix(v: Vec3Fix) -> Vec3 {
    [v.x, v.y, v.z]
}

// ---------------------------------------------------------------------------
// Orientation integration primitive
// ---------------------------------------------------------------------------

/// Integrate a unit quaternion by a constant world-frame angular velocity
/// `omega` over the interval `dt` using the exact exponential map
/// `q_new = normalize(exp(½ · dt · ω) ⊗ q)`: a turn by `|ω| · dt` about the
/// axis `ω / |ω|`, left-multiplied because `ω` is expressed in the world
/// frame. A zero `ω` returns `q` unchanged.
#[must_use]
pub(crate) fn integrate_orientation(q: QuatFix, omega: Vec3, dt: Fix128) -> QuatFix {
    let w = to_vec3fix(omega);
    if w == Vec3Fix::ZERO {
        return q;
    }
    let angle = w.length() * dt;
    QuatFix::from_axis_angle(w, angle).mul(q).normalize()
}

// ---------------------------------------------------------------------------
// Body state with orientation
// ---------------------------------------------------------------------------

/// A 6-DOF body state (position, linear and angular velocity, diagonal
/// inverse inertia) with a unit quaternion orientation.
/// [`Pgs6DofOrientedHooks`] solves contacts and joints against this type
/// and finishes each sub-step by [`integrate_orientation`] over
/// `end_substep`'s `sub_dt`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Body6DofOrientedState {
    /// World-space centre-of-mass position.
    pub(crate) position: Vec3,
    /// Unit quaternion describing the body's world-frame orientation.
    pub(crate) orientation: QuatFix,
    /// Linear velocity of the body's centre of mass (world frame).
    pub(crate) linear_velocity: Vec3,
    /// Angular velocity around the body's centre of mass (world frame).
    pub(crate) angular_velocity: Vec3,
    /// Reciprocal of the body mass. `Fix128::ZERO` marks the body as
    /// static or kinematic (no linear response to impulses).
    pub(crate) inv_mass: Fix128,
    /// Reciprocals of the three principal moments of inertia in the
    /// body's local frame.
    pub(crate) inv_inertia_local: Vec3,
    /// `true` when the body participates in velocity/position updates.
    pub(crate) is_dynamic: bool,
    /// Stable identity used for warm-start indexing across frames.
    pub(crate) stable_id: u64,
    /// The position step `p + v·dt` of a sub-step left the `Fix128` range
    /// (`|v·dt|` or `|p + v·dt| ≥ 2⁶³`); the position was then left where it
    /// was. Sticky over the sub-steps of a tick: the world folds it into
    /// its overflow flag when it copies the state back.
    pub(crate) overflow: bool,
    /// The body's turn since the start of the tick (identity there): every
    /// orientation increment of the tick (the sub-step's `ω h`, a contact's
    /// positional turn) left-multiplied on it in the same order as on
    /// `orientation`. A contact's arm at detection turned by it is the arm now
    /// ([`Pgs6DofOrientedHooks::current_arms`]); it depends on the increments
    /// only, not on the orientation the body started the tick with.
    pub(crate) turn: QuatFix,
}

impl Default for Body6DofOrientedState {
    fn default() -> Self {
        Self {
            position: V_ZERO,
            orientation: QuatFix::IDENTITY,
            linear_velocity: V_ZERO,
            angular_velocity: V_ZERO,
            inv_mass: Fix128::ZERO,
            inv_inertia_local: V_ZERO,
            is_dynamic: false,
            stable_id: 0,
            overflow: false,
            turn: QuatFix::IDENTITY,
        }
    }
}

impl BodyLike for Body6DofOrientedState {
    fn stable_id(&self) -> u64 {
        self.stable_id
    }
    fn is_dynamic(&self) -> bool {
        self.is_dynamic
    }
}

impl Body6DofOrientedState {
    /// `p += v · dt`, checked: a product or a sum that leaves the `Fix128`
    /// range (`|·| ≥ 2⁶³`) would wrap — a sign flip of the step, or a jump to
    /// the opposite end of the range — so the position is left where it was
    /// and [`Self::overflow`] is set instead. In range the sum is the
    /// unchecked `p + v * dt` bit for bit.
    fn advance_position(&mut self, sub_dt: Fix128) {
        let step = |k: usize| {
            self.linear_velocity[k]
                .checked_mul(sub_dt)
                .and_then(|d| self.position[k].checked_add(d))
        };
        match (step(0), step(1), step(2)) {
            (Some(x), Some(y), Some(z)) => self.position = [x, y, z],
            _ => self.overflow = true,
        }
    }

    /// Advance the body's linear position, angular velocity is left
    /// intact, and the orientation is integrated by
    /// [`integrate_orientation`].
    pub(crate) fn advance(&mut self, sub_dt: Fix128) {
        if !self.is_dynamic {
            return;
        }
        // Linear position: p += v · dt.
        self.advance_position(sub_dt);
        // Orientation: standard quaternion integration.
        self.orientation = integrate_orientation(self.orientation, self.angular_velocity, sub_dt);
        self.turn = integrate_orientation(self.turn, self.angular_velocity, sub_dt);
    }

    /// [`Self::advance`] for a body whose free rotation over this sub-step was
    /// already integrated by [`crate::gyroscopic::split_free_rotation`]:
    /// the orientation becomes the split's end orientation `free.rotation`,
    /// followed by the rotation the constraint solve added on top of the
    /// split's velocity (`ω − free.omega`, exact exponential map). Without contact
    /// or joint impulses that difference is zero and the split's orientation
    /// is used as is.
    pub(crate) fn advance_split(&mut self, sub_dt: Fix128, free: FreeRotation) {
        if !self.is_dynamic {
            return;
        }
        self.advance_position(sub_dt);
        // The turn follows the sub-step's angular velocity (the split's end
        // rotation is not an increment of the tick's turn; the arms only need
        // the turn to first order in `h`).
        self.turn = integrate_orientation(self.turn, self.angular_velocity, sub_dt);
        let correction = v_sub(self.angular_velocity, from_vec3fix(free.omega));
        self.orientation = if correction == V_ZERO {
            free.rotation
        } else {
            integrate_orientation(free.rotation, correction, sub_dt)
        };
    }
}

// ---------------------------------------------------------------------------
// Contact (mirrors the diagonal-inertia contact, kept independent so
// callers can migrate to orientation tracking incrementally).
// ---------------------------------------------------------------------------

/// A pairwise contact for oriented bodies.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ContactOriented {
    /// World-index of the first body participating in the contact.
    pub(crate) body_a: usize,
    /// World-index of the second body participating in the contact.
    pub(crate) body_b: usize,
    /// Stable identity used for warm-start indexing across frames.
    pub(crate) stable_id: u64,
    /// Contact normal, oriented from body A into body B (unit length).
    pub(crate) normal: Vec3,
    /// First tangent axis of the contact frame (unit length).
    pub(crate) tangent1: Vec3,
    /// Second tangent axis of the contact frame (unit length).
    pub(crate) tangent2: Vec3,
    /// Offset from body A's centre to the contact point (world frame).
    pub(crate) r_a: Vec3,
    /// Offset from body B's centre to the contact point (world frame).
    pub(crate) r_b: Vec3,
    /// Signed penetration depth. Positive values mean the bodies overlap.
    pub(crate) penetration: Fix128,
    /// Coulomb friction coefficient for the pair.
    pub(crate) friction: Fix128,
    /// Newton coefficient of restitution for the pair.
    pub(crate) restitution: Fix128,
    /// Accumulated normal impulse magnitude during the current sub-step.
    pub(crate) accum_normal: Fix128,
    /// Accumulated first-tangent impulse magnitude during the current sub-step.
    pub(crate) accum_tangent1: Fix128,
    /// Accumulated second-tangent impulse magnitude during the current sub-step.
    pub(crate) accum_tangent2: Fix128,
    /// Where the contact sits on each body, taken at the poses the contact was
    /// detected at. `None` until the first [`Pgs6DofOrientedHooks::new`] over the
    /// contact fills it from the bodies (which are then still at those poses);
    /// the contact slice outlives the hooks of each sub-step, so it is filled
    /// once per tick.
    pub(crate) anchors: Option<ContactAnchors>,
}

/// The contact point on each body in that body's frame, and in the world frame
/// at detection, for [`Pgs6DofOrientedHooks::current_penetration`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ContactAnchors {
    /// `r_a` at detection (world frame).
    pub(crate) arm_a: Vec3,
    /// A's [`Body6DofOrientedState::turn`] at detection.
    pub(crate) turn_a: QuatFix,
    /// `r_b` at detection (world frame).
    pub(crate) arm_b: Vec3,
    /// B's [`Body6DofOrientedState::turn`] at detection.
    pub(crate) turn_b: QuatFix,
    /// `x_a + r_a` at detection.
    pub(crate) point_a: Vec3,
    /// `x_b + r_b` at detection.
    pub(crate) point_b: Vec3,
}

impl ContactAnchors {
    /// The anchors of a contact with arms `r_a`, `r_b` between bodies `a` and `b`
    /// at their present poses.
    pub(crate) fn at(
        a: &Body6DofOrientedState,
        b: &Body6DofOrientedState,
        r_a: Vec3,
        r_b: Vec3,
    ) -> Self {
        Self {
            arm_a: r_a,
            turn_a: a.turn,
            arm_b: r_b,
            turn_b: b.turn,
            point_a: v_add(a.position, r_a),
            point_b: v_add(b.position, r_b),
        }
    }
}

impl ContactLike for ContactOriented {
    fn body_a(&self) -> usize {
        self.body_a
    }
    fn body_b(&self) -> usize {
        self.body_b
    }
    fn stable_id(&self) -> u64 {
        self.stable_id
    }
}

/// A bilateral distance joint for oriented bodies — a rigid "rod"
/// constraint between a body-local anchor on each body, enforced at the
/// velocity level (unlike [`ContactOriented`], which is a one-sided
/// constraint clamped to a non-negative accumulated impulse, this one has
/// no sign restriction: it pushes the anchors together *or* apart,
/// whichever keeps `|anchor_b - anchor_a| == target_distance`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct JointOriented {
    /// World-index of the first body.
    pub(crate) body_a: usize,
    /// World-index of the second body.
    pub(crate) body_b: usize,
    /// Stable identity used for warm-start indexing across frames. Must
    /// not collide with any [`ContactOriented::stable_id`] in the same
    /// [`ImpulseCache`] — see `step_tgs`'s conversion, which reserves the
    /// cache's top bit for joints.
    pub(crate) stable_id: u64,
    /// Anchor point on body A, in body A's local frame.
    pub(crate) local_anchor_a: Vec3,
    /// Anchor point on body B, in body B's local frame.
    pub(crate) local_anchor_b: Vec3,
    /// Distance the constraint holds the two anchors at.
    pub(crate) target_distance: Fix128,
    /// Accumulated impulse magnitude along the joint's current axis
    /// during the current sub-step (signed — bilateral, no clamp).
    pub(crate) accum: Fix128,
}

impl JointLike for JointOriented {
    fn body_a(&self) -> usize {
        self.body_a
    }
    fn body_b(&self) -> usize {
        self.body_b
    }
}

// ---------------------------------------------------------------------------
// Vec3 helpers reused by the hook implementation.
// ---------------------------------------------------------------------------

#[inline]
fn v_add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
fn v_sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn v_scale(v: Vec3, s: Fix128) -> Vec3 {
    [v[0] * s, v[1] * s, v[2] * s]
}
#[inline]
fn v_dot(a: Vec3, b: Vec3) -> Fix128 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn v_cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Rotate a body-local vector into the world frame using `q`.
#[inline]
fn local_to_world_v(q: QuatFix, local: Vec3) -> Vec3 {
    from_vec3fix(q.rotate_vec(to_vec3fix(local)))
}

/// Apply the diagonal inverse inertia in the body's principal-axes
/// frame: `I_world⁻¹ · j = R · diag(inv_I_local) · Rᵀ · j`. The full
/// symmetric world-frame inverse inertia is realised implicitly by
/// this three-step transform without materialising a 3×3 matrix; an
/// isotropic `inv_I_local` is the plain product, independent of `q`
/// (the rule of [`crate::solver::inv_inertia_world_apply`], which this
/// calls so both backends apply an inverse inertia the same way).
#[inline]
fn inv_inertia_apply(q: QuatFix, inv_i_local: Vec3, j_world: Vec3) -> Vec3 {
    from_vec3fix(crate::solver::inv_inertia_world_apply(
        q,
        to_vec3fix(inv_i_local),
        to_vec3fix(j_world),
    ))
}

// ---------------------------------------------------------------------------
// Pgs6DofOrientedHooks — full 6-DOF hooks with orientation tracking
// ---------------------------------------------------------------------------

use crate::solver_tgs::{CachedImpulse, ImpulseCache, TgsHooks};

/// Tunable parameters for [`Pgs6DofOrientedHooks`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct Pgs6DofOrientedConfig {
    /// Gravitational acceleration applied to dynamic bodies per second.
    pub(crate) gravity: Vec3,
    /// Baumgarte positional-correction coefficient in `[0, 1]`.
    pub(crate) baumgarte: Fix128,
    /// Penetration slop below which positional correction is skipped.
    pub(crate) slop: Fix128,
    /// When `true`, warm-start impulses from [`ImpulseCache`] before the first iteration.
    pub(crate) warmstart: bool,
}

impl Default for Pgs6DofOrientedConfig {
    fn default() -> Self {
        Self {
            gravity: [Fix128::ZERO, Fix128::from_f32(-9.81), Fix128::ZERO],
            baumgarte: Fix128::from_f32(0.2),
            slop: Fix128::from_f32(0.005),
            warmstart: true,
        }
    }
}

/// Full 6-DOF [`TgsHooks`] implementation over
/// [`Body6DofOrientedState`] / [`ContactOriented`]. Angular impulses
/// are transformed into each body's principal-axes frame before being
/// scaled by the diagonal `inv_inertia_local`, and orientations are
/// integrated at the end of every sub-step.
pub(crate) struct Pgs6DofOrientedHooks<'a> {
    /// Mutable slice of oriented body states this hook operates on.
    pub(crate) bodies: &'a mut [Body6DofOrientedState],
    /// Mutable slice of oriented contacts this hook operates on.
    pub(crate) contacts: &'a mut [ContactOriented],
    /// Mutable slice of oriented joints this hook operates on.
    pub(crate) joints: &'a mut [JointOriented],
    /// Warm-start impulse cache reused across frames. Shared between
    /// contacts and joints — see [`JointOriented::stable_id`] for how
    /// their key spaces stay disjoint.
    pub(crate) cache: &'a mut ImpulseCache,
    /// Tunable projected Gauss-Seidel parameters for the oriented solve.
    pub(crate) cfg: Pgs6DofOrientedConfig,
    restitution_bias: Vec<Fix128>,
    /// Per contact, the restitution of a speculative contact whose gap closes
    /// in the current sub-step: the normal velocity it leaves with, applied
    /// after the sub-step's positions advance (zero: none).
    bounce_after: Vec<Fix128>,
    /// Per contact: its gap closes in this sub-step (the point lands), so its
    /// normal velocity is raised to `bounce_after` after the positions advance,
    /// to 0 when the approach was not above the restitution threshold.
    lands: Vec<bool>,
    /// Per body, the free rotation of the current sub-step computed in
    /// `begin_substep` (`None`: no gyroscopic response, old path).
    free_rotation: Vec<Option<FreeRotation>>,
}

impl<'a> Pgs6DofOrientedHooks<'a> {
    /// Construct a new oriented hook binding the provided body / contact /
    /// joint / cache slices with `cfg`.
    #[must_use]
    pub(crate) fn new(
        bodies: &'a mut [Body6DofOrientedState],
        contacts: &'a mut [ContactOriented],
        joints: &'a mut [JointOriented],
        cache: &'a mut ImpulseCache,
        cfg: Pgs6DofOrientedConfig,
    ) -> Self {
        let n = contacts.len();
        let nb = bodies.len();
        for c in contacts.iter_mut() {
            if c.anchors.is_none() {
                c.anchors = Some(ContactAnchors::at(
                    &bodies[c.body_a],
                    &bodies[c.body_b],
                    c.r_a,
                    c.r_b,
                ));
            }
        }
        Self {
            bodies,
            contacts,
            joints,
            cache,
            cfg,
            restitution_bias: vec![Fix128::ZERO; n],
            bounce_after: vec![Fix128::ZERO; n],
            lands: vec![false; n],
            free_rotation: vec![None; nb],
        }
    }

    /// Applies a linear impulse `impulse` (world frame) to body `ib` and
    /// its negation to body `ia`, each about its own moment arm (`r_a` /
    /// `r_b`, body-centre to the point of application, world frame).
    /// Shared by contacts (whose `r_a`/`r_b` are frozen for the whole
    /// tick, see [`ContactOriented`]) and joints (whose anchor offsets are
    /// recomputed every iteration, see [`Self::joint_geometry`]) — the
    /// impulse-application math itself does not care which.
    fn apply_impulse_between(&mut self, ia: usize, ib: usize, r_a: Vec3, r_b: Vec3, impulse: Vec3) {
        if self.bodies[ia].is_dynamic {
            let m = self.bodies[ia].inv_mass;
            self.bodies[ia].linear_velocity =
                v_sub(self.bodies[ia].linear_velocity, v_scale(impulse, m));
            let j_world = v_cross(r_a, impulse);
            let dw = inv_inertia_apply(
                self.bodies[ia].orientation,
                self.bodies[ia].inv_inertia_local,
                j_world,
            );
            self.bodies[ia].angular_velocity = v_sub(self.bodies[ia].angular_velocity, dw);
        }
        if self.bodies[ib].is_dynamic {
            let m = self.bodies[ib].inv_mass;
            self.bodies[ib].linear_velocity =
                v_add(self.bodies[ib].linear_velocity, v_scale(impulse, m));
            let j_world = v_cross(r_b, impulse);
            let dw = inv_inertia_apply(
                self.bodies[ib].orientation,
                self.bodies[ib].inv_inertia_local,
                j_world,
            );
            self.bodies[ib].angular_velocity = v_add(self.bodies[ib].angular_velocity, dw);
        }
    }

    fn apply_impulse(&mut self, c_idx: usize, impulse: Vec3) {
        let contact = self.contacts[c_idx];
        self.apply_impulse_between(
            contact.body_a,
            contact.body_b,
            contact.r_a,
            contact.r_b,
            impulse,
        );
    }

    /// Relative velocity of the point of application on `ib` with respect
    /// to the one on `ia` (`ib`'s contribution minus `ia`'s) — shared by
    /// contacts and joints, see [`Self::apply_impulse_between`].
    fn rel_velocity_between(&self, ia: usize, ib: usize, r_a: Vec3, r_b: Vec3) -> Vec3 {
        let va = self.bodies[ia].linear_velocity;
        let wa = self.bodies[ia].angular_velocity;
        let vb = self.bodies[ib].linear_velocity;
        let wb = self.bodies[ib].angular_velocity;
        v_sub(v_add(vb, v_cross(wb, r_b)), v_add(va, v_cross(wa, r_a)))
    }

    fn contact_rel_velocity(&self, c_idx: usize) -> Vec3 {
        let contact = self.contacts[c_idx];
        self.rel_velocity_between(contact.body_a, contact.body_b, contact.r_a, contact.r_b)
    }

    /// The contact's arms at the bodies' present poses: each detection arm
    /// turned by what its body has turned since detection (`turn · turn₀⁻¹`;
    /// the arm itself while the body has not turned, and for a contact without
    /// anchors). The turn is built from the tick's increments, so an isotropic
    /// body's arms do not depend on the orientation it started with.
    fn current_arms(&self, c_idx: usize) -> (Vec3, Vec3) {
        let c = self.contacts[c_idx];
        let Some(an) = c.anchors else {
            return (c.r_a, c.r_b);
        };
        let arm = |body: usize, at: QuatFix, arm: Vec3| {
            let turn = self.bodies[body].turn;
            if turn == at {
                arm
            } else {
                local_to_world_v(turn.mul(at.conjugate()), arm)
            }
        };
        (
            arm(c.body_a, an.turn_a, an.arm_a),
            arm(c.body_b, an.turn_b, an.arm_b),
        )
    }

    /// The contact's penetration at the bodies' present poses. The contact was
    /// detected once for the tick, at depth `d₀` with the point `p_a` on A and `p_b`
    /// on B (`d₀ = n · (p_a − p_b)`, `n` from A into B); each body has since moved
    /// its point to `x + q · local`, so the depth now is
    /// `d₀ + n · ((p_a' − p_a) − (p_b' − p_b))`: A advancing along `n` deepens it,
    /// B advancing along `n` relieves it. Reading `d₀` instead (the detection
    /// depth for every sub-step) pushed by the same amount whatever the bodies
    /// had already moved, and a box rattled on its edges in a limit cycle.
    fn current_penetration(&self, c_idx: usize) -> Fix128 {
        let c = self.contacts[c_idx];
        let Some(an) = c.anchors else {
            return c.penetration;
        };
        let (r_a, r_b) = self.current_arms(c_idx);
        let moved_a = v_sub(v_add(self.bodies[c.body_a].position, r_a), an.point_a);
        let moved_b = v_sub(v_add(self.bodies[c.body_b].position, r_b), an.point_b);
        c.penetration + v_dot(c.normal, v_sub(moved_a, moved_b))
    }

    /// Effective mass along `axis` for a pair of bodies with moment arms
    /// `r_a` / `r_b`, using the principal-axes inertia for both — shared
    /// by contacts and joints, see [`Self::apply_impulse_between`].
    fn effective_mass_between(
        &self,
        ia: usize,
        ib: usize,
        r_a: Vec3,
        r_b: Vec3,
        axis: Vec3,
    ) -> Fix128 {
        let inv_m = self.bodies[ia].inv_mass + self.bodies[ib].inv_mass;
        // Angular contribution for each body: (r × axis)ᵀ · I_world⁻¹ · (r × axis)
        // = dot(r × axis, inv_inertia_apply(r × axis))
        let ra_x = v_cross(r_a, axis);
        let rb_x = v_cross(r_b, axis);
        let ang_a = v_dot(
            ra_x,
            inv_inertia_apply(
                self.bodies[ia].orientation,
                self.bodies[ia].inv_inertia_local,
                ra_x,
            ),
        );
        let ang_b = v_dot(
            rb_x,
            inv_inertia_apply(
                self.bodies[ib].orientation,
                self.bodies[ib].inv_inertia_local,
                rb_x,
            ),
        );
        let denom = inv_m + ang_a + ang_b;
        if denom <= Fix128::ZERO {
            Fix128::ZERO
        } else {
            Fix128::ONE / denom
        }
    }

    /// Effective mass along `axis` at contact `c_idx`.
    fn effective_mass(&self, c_idx: usize, axis: Vec3) -> Fix128 {
        let contact = self.contacts[c_idx];
        self.effective_mass_between(
            contact.body_a,
            contact.body_b,
            contact.r_a,
            contact.r_b,
            axis,
        )
    }

    /// World-frame offset from body `body_idx`'s centre to a body-local
    /// anchor point (`= R · local_anchor`), i.e. the "r" moment arm
    /// [`Self::apply_impulse_between`] expects.
    fn joint_anchor_r(&self, body_idx: usize, local_anchor: Vec3) -> Vec3 {
        local_to_world_v(self.bodies[body_idx].orientation, local_anchor)
    }

    /// Current world-frame unit axis (body_a → body_b), the current
    /// separation distance along it, and both bodies' current anchor
    /// moment arms, for joint `j_idx`.
    ///
    /// Unlike a contact's `normal`/`r_a`/`r_b` (frozen once per tick,
    /// [`ContactOriented`]), a joint's anchors are recomputed fresh every
    /// call from the bodies' *current* position/orientation: the anchor
    /// points keep moving as the bodies integrate across the tick's
    /// sub-steps (e.g. an orbiting body), and freezing the axis would only
    /// ever correct the direction the joint had at detection time.
    fn joint_geometry(&self, j_idx: usize) -> (Vec3, Fix128, Vec3, Vec3) {
        let joint = self.joints[j_idx];
        let r_a = self.joint_anchor_r(joint.body_a, joint.local_anchor_a);
        let r_b = self.joint_anchor_r(joint.body_b, joint.local_anchor_b);
        let anchor_a = v_add(self.bodies[joint.body_a].position, r_a);
        let anchor_b = v_add(self.bodies[joint.body_b].position, r_b);
        let delta = v_sub(anchor_b, anchor_a);
        let (normal, dist) = to_vec3fix(delta).normalize_with_length();
        (from_vec3fix(normal), dist, r_a, r_b)
    }
}

impl TgsHooks for Pgs6DofOrientedHooks<'_> {
    fn begin_substep(&mut self, sub_dt: Fix128) {
        let dv = v_scale(self.cfg.gravity, sub_dt);
        for (body, free) in self.bodies.iter_mut().zip(self.free_rotation.iter_mut()) {
            *free = None;
            if body.is_dynamic {
                body.linear_velocity = v_add(body.linear_velocity, dv);
                // Free rotation with the gyroscopic term ω × Iω, by the
                // symplectic splitting (see `crate::gyroscopic`): the solve
                // below sees the split's end velocity, `end_substep` applies
                // the split's orientation.
                *free = crate::gyroscopic::split_free_rotation(
                    to_vec3fix(body.angular_velocity),
                    body.orientation,
                    to_vec3fix(body.inv_inertia_local),
                    sub_dt,
                );
                if let Some(f) = free {
                    body.angular_velocity = from_vec3fix(f.omega);
                }
            }
        }
        // Restitution answers an impact, not the approach gravity gives a resting
        // contact in one sub-step: below `2 |g| h` the target is 0 (the rule the
        // XPBD and 2D solvers use). Without it a resting body was given
        // `e |g| h` upward every sub-step and crept off the surface.
        // The factor 2 is derived in tests/analytic_restitution_threshold.rs.
        let threshold =
            v_dot(self.cfg.gravity, self.cfg.gravity).sqrt() * sub_dt * Fix128::from_int(2);
        // A speculative contact (a gap at the bodies' present poses) is solved
        // to close its gap and no further; when the gap closes in this sub-step
        // (`−gap / h ≥ vn`) the impact's restitution is applied to the velocity
        // after the positions advance (the restitution pass of Box2D v3's soft
        // step), so the bounce does not also move the bodies through the time
        // before the impact. A gap that stays open is no impact yet.
        //
        // Every contact's approach is read before any warm start is applied
        // (the warm start of the next loop): applying contact `j`'s cached
        // impulse first would add the load it carries from the last tick to the
        // approach contact `i > j` reads, and a resting stack's carried load
        // crossed the threshold and bounced (two balls at rest, e 0.9, 1/60 s:
        // the upper one thrown up at 9.5 m/s with 8 sub-steps, 22 m/s with 1).
        for i in 0..self.contacts.len() {
            let rel_v = self.contact_rel_velocity(i);
            let vn = v_dot(rel_v, self.contacts[i].normal);
            let separation = self.current_penetration(i);
            let speculative = self.contacts[i].penetration < Fix128::ZERO
                && separation < Fix128::ZERO
                && !sub_dt.is_zero();
            let bounce = if vn < -threshold {
                -(self.contacts[i].restitution * vn)
            } else {
                Fix128::ZERO
            };
            if speculative {
                self.restitution_bias[i] = Fix128::ZERO;
                // The point lands in this sub-step, whatever its speed: an
                // approach not above the threshold ends at rest on the surface
                // (`bounce` 0). Left at the speed the solve closed the gap
                // with, it met the next sub-step's gravity as a fresh approach
                // of `gap / h + g h` and could bounce from that.
                self.lands[i] = separation / sub_dt >= vn;
                self.bounce_after[i] = if self.lands[i] { bounce } else { Fix128::ZERO };
            } else {
                self.restitution_bias[i] = bounce;
                self.bounce_after[i] = Fix128::ZERO;
                self.lands[i] = false;
            }
        }
        for i in 0..self.contacts.len() {
            if self.cfg.warmstart {
                let cached = self.cache.take(self.contacts[i].stable_id);
                self.contacts[i].accum_normal = cached.normal;
                self.contacts[i].accum_tangent1 = cached.tangent1;
                self.contacts[i].accum_tangent2 = cached.tangent2;
                if cached.normal != Fix128::ZERO
                    || cached.tangent1 != Fix128::ZERO
                    || cached.tangent2 != Fix128::ZERO
                {
                    let impulse = v_add(
                        v_add(
                            v_scale(self.contacts[i].normal, cached.normal),
                            v_scale(self.contacts[i].tangent1, cached.tangent1),
                        ),
                        v_scale(self.contacts[i].tangent2, cached.tangent2),
                    );
                    self.apply_impulse(i, impulse);
                }
            } else {
                self.contacts[i].accum_normal = Fix128::ZERO;
                self.contacts[i].accum_tangent1 = Fix128::ZERO;
                self.contacts[i].accum_tangent2 = Fix128::ZERO;
            }
        }
        for i in 0..self.joints.len() {
            if self.cfg.warmstart {
                let cached = self.cache.take(self.joints[i].stable_id);
                self.joints[i].accum = cached.normal;
                if cached.normal != Fix128::ZERO {
                    let (normal, dist, r_a, r_b) = self.joint_geometry(i);
                    if !dist.is_zero() {
                        let joint = self.joints[i];
                        self.apply_impulse_between(
                            joint.body_a,
                            joint.body_b,
                            r_a,
                            r_b,
                            v_scale(normal, cached.normal),
                        );
                    }
                }
            } else {
                self.joints[i].accum = Fix128::ZERO;
            }
        }
    }

    fn velocity_iteration(&mut self, sub_dt: Fix128) {
        for i in 0..self.contacts.len() {
            // Normal with Newton restitution. A speculative contact (a gap at
            // the bodies' present poses, Catto 2013) may approach by as much as
            // closes the gap in this sub-step, `vn ≥ −gap / h`, and no faster.
            let contact = self.contacts[i];
            let rel_v = self.contact_rel_velocity(i);
            let vn = v_dot(rel_v, contact.normal);
            let eff_m_n = self.effective_mass(i, contact.normal);
            if eff_m_n > Fix128::ZERO {
                let separation = self.current_penetration(i);
                // Only a contact that was a gap when detected: a touching
                // contact's body-fixed point can turn away from the true
                // contact point (a rolling ball) and read a gap it does not have.
                let target = if contact.penetration < Fix128::ZERO
                    && separation < Fix128::ZERO
                    && !sub_dt.is_zero()
                {
                    separation / sub_dt
                } else {
                    self.restitution_bias[i]
                };
                let lambda = (target - vn) * eff_m_n;
                let prev = contact.accum_normal;
                let mut new_acc = prev + lambda;
                if new_acc < Fix128::ZERO {
                    new_acc = Fix128::ZERO;
                }
                let applied = new_acc - prev;
                if applied != Fix128::ZERO {
                    self.apply_impulse(i, v_scale(contact.normal, applied));
                    self.contacts[i].accum_normal = new_acc;
                }
            }

            let contact = self.contacts[i];
            let rel_v = self.contact_rel_velocity(i);

            let vt1 = v_dot(rel_v, contact.tangent1);
            let eff_m_t1 = self.effective_mass(i, contact.tangent1);
            let mut tentative_t1 = contact.accum_tangent1;
            if eff_m_t1 > Fix128::ZERO {
                tentative_t1 = contact.accum_tangent1 + (-vt1 * eff_m_t1);
            }
            let vt2 = v_dot(rel_v, contact.tangent2);
            let eff_m_t2 = self.effective_mass(i, contact.tangent2);
            let mut tentative_t2 = contact.accum_tangent2;
            if eff_m_t2 > Fix128::ZERO {
                tentative_t2 = contact.accum_tangent2 + (-vt2 * eff_m_t2);
            }
            // Friction cone joint clamp.
            let limit = contact.friction * contact.accum_normal;
            let mag_sq = tentative_t1 * tentative_t1 + tentative_t2 * tentative_t2;
            let limit_sq = limit * limit;
            let (new_t1, new_t2) = if mag_sq > limit_sq && limit > Fix128::ZERO {
                let mag_sq_f = crate::det_math::max(mag_sq.to_f32(), 1e-12);
                let scale_f = limit.to_f32() / mag_sq_f.sqrt();
                let scale = Fix128::from_f32(scale_f);
                (tentative_t1 * scale, tentative_t2 * scale)
            } else if limit == Fix128::ZERO {
                (Fix128::ZERO, Fix128::ZERO)
            } else {
                (tentative_t1, tentative_t2)
            };
            let d_t1 = new_t1 - contact.accum_tangent1;
            let d_t2 = new_t2 - contact.accum_tangent2;
            if d_t1 != Fix128::ZERO || d_t2 != Fix128::ZERO {
                let impulse = v_add(
                    v_scale(contact.tangent1, d_t1),
                    v_scale(contact.tangent2, d_t2),
                );
                self.apply_impulse(i, impulse);
                self.contacts[i].accum_tangent1 = new_t1;
                self.contacts[i].accum_tangent2 = new_t2;
            }
        }
        // Bilateral distance joints: drive the relative velocity along the
        // joint's *current* axis to exactly zero (no restitution, no
        // one-sided clamp -- unlike a contact's normal impulse, a joint
        // pushes or pulls, whichever direction the current drift needs).
        for i in 0..self.joints.len() {
            let (normal, dist, r_a, r_b) = self.joint_geometry(i);
            if dist.is_zero() {
                continue; // degenerate: anchors coincide, axis undefined.
            }
            let joint = self.joints[i];
            let eff_m = self.effective_mass_between(joint.body_a, joint.body_b, r_a, r_b, normal);
            if eff_m <= Fix128::ZERO {
                continue;
            }
            let rel_v = self.rel_velocity_between(joint.body_a, joint.body_b, r_a, r_b);
            let vn = v_dot(rel_v, normal);
            let lambda = -vn * eff_m;
            if lambda != Fix128::ZERO {
                self.apply_impulse_between(
                    joint.body_a,
                    joint.body_b,
                    r_a,
                    r_b,
                    v_scale(normal, lambda),
                );
                self.joints[i].accum = self.joints[i].accum + lambda;
            }
        }
    }

    fn position_iteration(&mut self, _sub_dt: Fix128) {
        // Contacts: a positional impulse `λ = β (d − slop) m_eff` along `n` at
        // the contact's present arms, with `d` the penetration at the bodies'
        // present poses ([`Self::current_penetration`]) and `m_eff` the full
        // effective mass (linear and angular, at the same arms). Each body moves
        // by `±n λ / m` and turns by `±I⁻¹ (r × n λ)` (exact exponential map),
        // A away from B. Order per contact: depth, arms, effective mass, then A,
        // then B; contacts in slice order (Gauss–Seidel).
        for i in 0..self.contacts.len() {
            let contact = self.contacts[i];
            let excess = self.current_penetration(i) - self.cfg.slop;
            if excess <= Fix128::ZERO {
                continue;
            }
            let (r_a, r_b) = self.current_arms(i);
            let eff_m = self.effective_mass_between(
                contact.body_a,
                contact.body_b,
                r_a,
                r_b,
                contact.normal,
            );
            if eff_m <= Fix128::ZERO {
                continue;
            }
            let correction = self.cfg.baumgarte * excess * eff_m;
            let disp = v_scale(contact.normal, correction);
            if self.bodies[contact.body_a].is_dynamic {
                let body = &mut self.bodies[contact.body_a];
                body.position = v_sub(body.position, v_scale(disp, body.inv_mass));
                let turn =
                    inv_inertia_apply(body.orientation, body.inv_inertia_local, v_cross(r_a, disp));
                body.orientation = integrate_orientation(
                    body.orientation,
                    v_scale(turn, -Fix128::ONE),
                    Fix128::ONE,
                );
                body.turn =
                    integrate_orientation(body.turn, v_scale(turn, -Fix128::ONE), Fix128::ONE);
            }
            if self.bodies[contact.body_b].is_dynamic {
                let body = &mut self.bodies[contact.body_b];
                body.position = v_add(body.position, v_scale(disp, body.inv_mass));
                let turn =
                    inv_inertia_apply(body.orientation, body.inv_inertia_local, v_cross(r_b, disp));
                body.orientation = integrate_orientation(body.orientation, turn, Fix128::ONE);
                body.turn = integrate_orientation(body.turn, turn, Fix128::ONE);
            }
        }
        // Bilateral joints: Baumgarte position correction for whatever
        // drift (either sign) is left in `dist - target_distance` beyond
        // `slop`. `normal` points from A to B, so a positive `error`
        // (anchors too far apart) must move A *toward* B (+normal) and B
        // *toward* A (-normal) -- the opposite sense from the contact
        // correction above, which pushes two overlapping bodies *apart*.
        for i in 0..self.joints.len() {
            let (normal, dist, r_a, r_b) = self.joint_geometry(i);
            if dist.is_zero() {
                continue;
            }
            let joint = self.joints[i];
            let error = dist - joint.target_distance;
            if error.abs() <= self.cfg.slop {
                continue;
            }
            let eff_m = self.effective_mass_between(joint.body_a, joint.body_b, r_a, r_b, normal);
            if eff_m <= Fix128::ZERO {
                continue;
            }
            let slop_adjusted = if error.is_negative() {
                error + self.cfg.slop
            } else {
                error - self.cfg.slop
            };
            let correction = self.cfg.baumgarte * slop_adjusted * eff_m;
            let disp = v_scale(normal, correction);
            if self.bodies[joint.body_a].is_dynamic {
                let m = self.bodies[joint.body_a].inv_mass;
                self.bodies[joint.body_a].position =
                    v_add(self.bodies[joint.body_a].position, v_scale(disp, m));
            }
            if self.bodies[joint.body_b].is_dynamic {
                let m = self.bodies[joint.body_b].inv_mass;
                self.bodies[joint.body_b].position =
                    v_sub(self.bodies[joint.body_b].position, v_scale(disp, m));
            }
        }
    }

    fn end_substep(&mut self, sub_dt: Fix128) {
        // Advance position + orientation for every dynamic body.
        for (body, free) in self.bodies.iter_mut().zip(self.free_rotation.iter()) {
            match free {
                Some(f) => body.advance_split(sub_dt, *f),
                None => body.advance(sub_dt),
            }
        }
        // The speculative contacts that closed in this sub-step have landed:
        // the normal velocity is raised to the bounce (0 for an approach not
        // above the restitution threshold), never lowered.
        for i in 0..self.contacts.len() {
            if !self.lands[i] {
                continue;
            }
            let bounce = self.bounce_after[i];
            let contact = self.contacts[i];
            let vn = v_dot(self.contact_rel_velocity(i), contact.normal);
            let eff_m_n = self.effective_mass(i, contact.normal);
            if vn < bounce && eff_m_n > Fix128::ZERO {
                let applied = (bounce - vn) * eff_m_n;
                self.apply_impulse(i, v_scale(contact.normal, applied));
                self.contacts[i].accum_normal = contact.accum_normal + applied;
            }
        }
        for contact in self.contacts.iter() {
            self.cache.set(
                contact.stable_id,
                CachedImpulse {
                    normal: contact.accum_normal,
                    tangent1: contact.accum_tangent1,
                    tangent2: contact.accum_tangent2,
                },
            );
        }
        for joint in self.joints.iter() {
            self.cache.set(
                joint.stable_id,
                CachedImpulse {
                    normal: joint.accum,
                    tangent1: Fix128::ZERO,
                    tangent2: Fix128::ZERO,
                },
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_with_zero_omega_stays_identity() {
        let q = integrate_orientation(QuatFix::IDENTITY, V_ZERO, Fix128::from_f32(1.0 / 60.0));
        // Should remain the identity quaternion within Fix128 precision.
        assert_eq!(q.x, Fix128::ZERO);
        assert_eq!(q.y, Fix128::ZERO);
        assert_eq!(q.z, Fix128::ZERO);
        assert_eq!(q.w, Fix128::ONE);
    }

    #[test]
    fn spin_about_y_produces_positive_y_component() {
        // ω = 1 rad/s about +Y, integrated over a small step, gives a
        // quaternion with a small positive y component and w ≈ 1.
        let omega = [Fix128::ZERO, Fix128::ONE, Fix128::ZERO];
        let q = integrate_orientation(
            QuatFix::IDENTITY,
            omega,
            Fix128::from_f32(0.02), // 20 ms
        );
        assert!(q.y.to_f32() > 0.0, "y component should be positive");
        // Unit-length invariant.
        let mag = (q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w).to_f32();
        assert!((mag - 1.0).abs() < 1e-3, "quaternion must stay unit-length");
    }

    #[test]
    fn integrate_orientation_is_bit_perfect_deterministic() {
        let q = QuatFix::IDENTITY;
        let omega = [
            Fix128::from_f32(0.3),
            Fix128::from_f32(-0.5),
            Fix128::from_f32(0.7),
        ];
        let dt = Fix128::from_f32(1.0 / 60.0);
        let a = integrate_orientation(q, omega, dt);
        let b = integrate_orientation(q, omega, dt);
        assert_eq!(a.x, b.x);
        assert_eq!(a.y, b.y);
        assert_eq!(a.z, b.z);
        assert_eq!(a.w, b.w);
    }

    #[test]
    fn advance_moves_position_and_rotates() {
        let mut body = Body6DofOrientedState {
            is_dynamic: true,
            linear_velocity: [Fix128::ONE, Fix128::ZERO, Fix128::ZERO],
            angular_velocity: [Fix128::ZERO, Fix128::from_f32(0.5), Fix128::ZERO],
            inv_mass: Fix128::ONE,
            inv_inertia_local: [Fix128::ONE, Fix128::ONE, Fix128::ONE],
            stable_id: 1,
            ..Default::default()
        };
        let start_pos = body.position;
        let start_q = body.orientation;
        body.advance(Fix128::from_f32(1.0 / 60.0));
        assert!(
            body.position[0].to_f32() > start_pos[0].to_f32(),
            "position should advance along +X"
        );
        assert!(
            body.orientation.y.to_f32() > start_q.y.to_f32(),
            "orientation should pick up +Y component"
        );
    }

    #[test]
    fn static_body_advance_is_a_noop() {
        let mut body = Body6DofOrientedState {
            linear_velocity: [Fix128::ONE, Fix128::ONE, Fix128::ONE],
            angular_velocity: [Fix128::ONE, Fix128::ONE, Fix128::ONE],
            is_dynamic: false,
            ..Default::default()
        };
        let snapshot = body;
        body.advance(Fix128::from_f32(1.0 / 60.0));
        assert_eq!(body.position, snapshot.position);
        assert_eq!(body.orientation.x, snapshot.orientation.x);
        assert_eq!(body.orientation.w, snapshot.orientation.w);
    }

    // --- Pgs6DofOrientedHooks ---------------------------------------------

    use crate::solver_tgs::{tgs_step, ImpulseCache, TgsConfig};

    fn ori_dynamic(id: u64, inv_m: f32, inv_i: f32, y: f32) -> Body6DofOrientedState {
        Body6DofOrientedState {
            position: [Fix128::ZERO, Fix128::from_f32(y), Fix128::ZERO],
            inv_mass: Fix128::from_f32(inv_m),
            inv_inertia_local: [
                Fix128::from_f32(inv_i),
                Fix128::from_f32(inv_i),
                Fix128::from_f32(inv_i),
            ],
            is_dynamic: true,
            stable_id: id,
            ..Default::default()
        }
    }
    fn ori_ground(id: u64) -> Body6DofOrientedState {
        Body6DofOrientedState {
            is_dynamic: false,
            stable_id: id,
            ..Default::default()
        }
    }
    fn ori_floor_contact(
        a: usize,
        b: usize,
        id: u64,
        mu: f32,
        e: f32,
        pen: f32,
    ) -> ContactOriented {
        ContactOriented {
            body_a: a,
            body_b: b,
            stable_id: id,
            normal: [Fix128::ZERO, Fix128::ONE, Fix128::ZERO],
            tangent1: [Fix128::ONE, Fix128::ZERO, Fix128::ZERO],
            tangent2: [Fix128::ZERO, Fix128::ZERO, Fix128::ONE],
            r_a: V_ZERO,
            r_b: V_ZERO,
            penetration: Fix128::from_f32(pen),
            friction: Fix128::from_f32(mu),
            restitution: Fix128::from_f32(e),
            accum_normal: Fix128::ZERO,
            accum_tangent1: Fix128::ZERO,
            accum_tangent2: Fix128::ZERO,
            anchors: None,
        }
    }

    #[test]
    fn oriented_gravity_only_affects_dynamic_bodies() {
        let mut bodies = [ori_dynamic(1, 1.0, 1.0, 10.0), ori_ground(2)];
        let mut contacts: [ContactOriented; 0] = [];
        let mut cache = ImpulseCache::new();
        let cfg = Pgs6DofOrientedConfig {
            warmstart: false,
            ..Pgs6DofOrientedConfig::default()
        };
        let mut hooks =
            Pgs6DofOrientedHooks::new(&mut bodies, &mut contacts, &mut [], &mut cache, cfg);
        tgs_step(
            &mut hooks,
            &TgsConfig {
                substeps: 1,
                velocity_iters: 0,
                position_iters: 0,
                warmstart: false,
            },
            Fix128::from_f32(1.0 / 60.0),
        );
        assert!(bodies[0].linear_velocity[1].to_f32() < 0.0);
        assert_eq!(bodies[1].linear_velocity, V_ZERO);
    }

    #[test]
    fn oriented_restitution_bounces_body_off_floor() {
        let mut bodies = [ori_dynamic(1, 1.0, 1.0, 0.0), ori_ground(2)];
        bodies[0].linear_velocity = [Fix128::ZERO, Fix128::from_f32(-4.0), Fix128::ZERO];
        let mut contacts = [ori_floor_contact(1, 0, 100, 0.0, 1.0, 0.0)];
        let mut cache = ImpulseCache::new();
        let cfg = Pgs6DofOrientedConfig {
            gravity: V_ZERO,
            warmstart: false,
            ..Pgs6DofOrientedConfig::default()
        };
        let mut hooks =
            Pgs6DofOrientedHooks::new(&mut bodies, &mut contacts, &mut [], &mut cache, cfg);
        tgs_step(
            &mut hooks,
            &TgsConfig {
                substeps: 1,
                velocity_iters: 8,
                position_iters: 0,
                warmstart: false,
            },
            Fix128::from_f32(1.0 / 60.0),
        );
        assert!(bodies[0].linear_velocity[1].to_f32() > 3.5);
    }

    /// oracle: with no solve change the split's orientation is used as is;
    /// with a solve change `Δω = (0, 0, a)` from an identity free rotation
    /// the exact exponential map gives `exp(½ h a k)`, a turn about `z` by
    /// `h a`, i.e. the half-angle `atan2(q.z, q.w) = h a / 2 = 1/8`.
    #[test]
    fn advance_split_applies_the_solve_change_on_top_of_the_free_rotation() {
        let h = Fix128::from_ratio(1, 8);
        let mut body = Body6DofOrientedState {
            is_dynamic: true,
            inv_mass: Fix128::ONE,
            ..Body6DofOrientedState::default()
        };
        let turned = QuatFix::from_axis_angle(
            Vec3Fix::new(Fix128::ZERO, Fix128::ONE, Fix128::ZERO),
            Fix128::from_ratio(1, 3),
        );
        let free = FreeRotation {
            rotation: turned,
            omega: Vec3Fix::new(Fix128::ZERO, Fix128::ONE, Fix128::ZERO),
        };
        body.angular_velocity = from_vec3fix(free.omega);
        body.advance_split(h, free);
        assert_eq!(body.orientation, turned);

        let free = FreeRotation {
            rotation: QuatFix::IDENTITY,
            omega: Vec3Fix::ZERO,
        };
        body.orientation = QuatFix::IDENTITY;
        body.angular_velocity = [Fix128::ZERO, Fix128::ZERO, Fix128::from_int(2)];
        body.advance_split(h, free);
        let want = 0.125_f64; // half-angle h a / 2 = 1/8
        let got =
            alice_det_math::atan2_64(body.orientation.z.to_f64(), body.orientation.w.to_f64());
        assert!((got - want).abs() < 1e-14, "{got} vs {want}");
        assert!(body.orientation.x.is_zero() && body.orientation.y.is_zero());
    }

    #[test]
    fn oriented_end_substep_integrates_orientation() {
        let mut bodies = [ori_dynamic(1, 1.0, 1.0, 0.0)];
        bodies[0].angular_velocity = [Fix128::ZERO, Fix128::from_f32(0.5), Fix128::ZERO];
        let start_q = bodies[0].orientation;
        let mut contacts: [ContactOriented; 0] = [];
        let mut cache = ImpulseCache::new();
        let cfg = Pgs6DofOrientedConfig {
            gravity: V_ZERO,
            warmstart: false,
            ..Pgs6DofOrientedConfig::default()
        };
        let mut hooks =
            Pgs6DofOrientedHooks::new(&mut bodies, &mut contacts, &mut [], &mut cache, cfg);
        tgs_step(
            &mut hooks,
            &TgsConfig {
                substeps: 1,
                velocity_iters: 0,
                position_iters: 0,
                warmstart: false,
            },
            Fix128::from_f32(1.0 / 60.0),
        );
        // Orientation should have picked up a small +Y component.
        assert!(bodies[0].orientation.y.to_f32() > start_q.y.to_f32());
        // And the quaternion must still be unit length.
        let q = bodies[0].orientation;
        let mag = (q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w).to_f32();
        assert!((mag - 1.0).abs() < 1e-3);
    }

    #[test]
    fn oriented_solve_is_bit_perfect_deterministic() {
        fn run() -> [Body6DofOrientedState; 3] {
            let mut bodies = [
                ori_ground(1),
                ori_dynamic(2, 1.0, 1.0, 0.05),
                ori_dynamic(3, 1.0, 1.0, 0.15),
            ];
            let mut contacts = [
                ori_floor_contact(0, 1, 500, 0.4, 0.0, 0.05),
                ori_floor_contact(1, 2, 501, 0.4, 0.0, 0.05),
            ];
            let mut cache = ImpulseCache::new();
            let cfg = Pgs6DofOrientedConfig::default();
            let tcfg = TgsConfig::default();
            let dt = Fix128::from_f32(1.0 / 60.0);
            {
                let mut h =
                    Pgs6DofOrientedHooks::new(&mut bodies, &mut contacts, &mut [], &mut cache, cfg);
                for _ in 0..4 {
                    tgs_step(&mut h, &tcfg, dt);
                }
            }
            bodies
        }
        let a = run();
        let b = run();
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.position, y.position);
            assert_eq!(x.linear_velocity, y.linear_velocity);
            assert_eq!(x.angular_velocity, y.angular_velocity);
            assert_eq!(x.orientation.x, y.orientation.x);
            assert_eq!(x.orientation.y, y.orientation.y);
            assert_eq!(x.orientation.z, y.orientation.z);
            assert_eq!(x.orientation.w, y.orientation.w);
        }
    }
}
