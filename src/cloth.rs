//! Cloth / Shell Simulation (XPBD Triangle Mesh)
//!
//! Position-based cloth using distance + bending constraints
//! on a triangle mesh. Supports SDF collision.
//!
//! # Features
//!
//! - Distance constraints on mesh edges (stretch resistance)
//! - Bending constraints on adjacent triangles
//! - SDF collision for cloth-body interaction
//! - Pin constraints for attaching cloth to bodies
//! - Wind force and gravity
//!
//! # MODEL
//!
//! **Equations.** Particles of mass `m` under XPBD: a predicted position
//! `x* = x + v·h + a·h²` per substep `h`, then stretch constraints `|x_i − x_j| = l_0` on
//! every mesh edge and bending constraints on the dihedral angle of every edge shared by two
//! triangles, each with a compliance `α` (`Δλ = −(C + α̃·λ) / (Σ w·|∇C|² + α̃)`,
//! `α̃ = α / h²`); velocities `v = (x − x_prev) / h` after the solve. The rest tether
//! ([`Cloth::set_rest_tether`]) is the damped harmonic oscillator
//! `m·ẍ = −k·(x − x_rest) − c·ẋ + m·a` solved exactly over `h` (`ω = √(k/m)`,
//! `ζ = c / (2·√(k·m))`). Gravity and wind are a constant acceleration `a` per substep. The
//! triangle area constraint ([`Cloth::set_area_constraint`]), when on, is `C = A − A₀` per
//! triangle (`A = |(x₁ − x₀) × (x₂ − x₀)| / 2`) with its own compliance, solved in the same
//! iterations after the bending constraints: the sheet is then incompressible in its plane
//! (a strip pulled to `L` narrows to `W₀·L₀/L`, in-plane Poisson ratio 1).
//!
//! **Units.** SI: positions m, masses kg, time s, `k` N/m, `c` N·s/m, compliances m/N,
//! velocities m/s; every quantity is `Fix128` (Q64.64), so a run replays bit for bit.
//!
//! **Conservation.** A stretch correction moves the two particles in opposite directions
//! in proportion to their inverse masses, so the pair's linear momentum is unchanged by the
//! correction (exactly: `Fix128` addition is exact). The area correction's three gradients sum to
//! zero, so with equal masses it moves no momentum either (to rounding). Energy is not conserved: the tether's
//! `c` dissipates it (physically), and `config.damping` is a velocity retention per frame
//! (numerical, frame-rate dependent). The exact sleep ([`Cloth::set_sleep`]) skips a step
//! only when the previous step changed no bit under the same inputs, so it alters no
//! trajectory and conserves whatever the step conserves.
//!
//! **Valid range.** Stable for any `ω·h` on the tether (exact solution); the XPBD
//! constraints converge with `iterations` and `substeps` (the effective stiffness depends on
//! them unless the compliance is set). Positions, velocities and `k`, `c`, `m` must keep
//! `k/m`, `c/m` and the squared edge lengths inside `Fix128` (|value| < 2^63 with products
//! below 2^31.5 in magnitude); out of range the arithmetic wraps and the result is not a
//! simulation (no detection at this layer; the world's range checks apply to rigid bodies,
//! not to cloth particles). Negative `k` or `c` are treated as 0.
//!
//! **Approximations.** Position-based dynamics, not a discretised continuum: no material
//! model (no Young's modulus, thickness or Poisson ratio), so stress and strain are not
//! reported. Wind is a uniform acceleration, not a drag law. Contact with SDF colliders is a
//! position projection to `thickness` outside the surface (field evaluated in `f32`); the
//! normal velocity is dropped and the tangential one scaled by `1 − sdf_friction`: no
//! Coulomb friction, no restitution, no reaction on the collider's body; self-contact
//! likewise. Self-contact ends every frame with a fail-safe (rigid impact zones,
//! translation only): particles still crossing after the repair passes are merged into
//! zones that move by one common translation from their frame-start positions and take the
//! mass-weighted mean velocity; then the proximity passes run once more and the zones once
//! more. Linear momentum is kept and the end-of-frame no-crossing invariant holds by
//! construction, at any thickness (a thickness far above the local edge length cannot be
//! met by every pair, but the cloth still does not end a frame crossed), but **a zone does
//! not turn: its angular momentum about its centre and its relative kinetic energy are
//! removed** (an exact rotation is not available in `Fix128`; a zone with a pinned particle
//! stops). Measured on the 9x9 crumple sweep (`impact_zone_report_on_the_crumple_sweep`,
//! with the product floored toward −∞; zone calls that fired (a frame calls the zones at most
//! twice), largest zone in free particles of 49, and the kinetic energy and angular momentum
//! removed by the zones over the frames they fire in, out of what those frames had):
//!
//! | frames | zone calls that fired | largest zone | KE removed | angular momentum removed |
//! |---|---|---|---|---|
//! | 20 | 4 / 20 | 19 (39 %) | 1.3e3 of 3.2e3 J | 63 of 224 kg·m²/s |
//! | 40 | 7 / 40 | 15 (31 %) | 7.9e2 of 3.8e3 J | 64 of 316 kg·m²/s |
//! | 60 | 12 / 60 | 18 (37 %) | 5.9e3 of 1.4e4 J | 272 of 838 kg·m²/s |
//! | 80 | 0 / 80 | — | — | — |
//! | 100 | 2 / 100 | 4 (8 %) | 8.9e2 of 3.7e3 J | 23 of 104 kg·m²/s |
//! | 120 | 0 / 120 | — | — | — |
//!
//! So at coarse frame counts (frame chords of about an edge length) the zones fire on 0–20 %
//! of frame calls and remove a fifth to two fifths of the kinetic energy of those frames (no
//! zone took the whole cloth; with the product rounded to nearest, ties to even, the same sweep
//! fires on 12–30 % of calls); where the repair passes converge they are the identity
//! (`impact_zones_are_the_identity_where_the_repair_converges`). The zones guarantee no
//! crossing, not the contact thickness: pairs held against a particle the caller moves (a pinned
//! one) can end the frame inside the thickness.
//! The frame-end separation stops at a pass in which no correction moves anything (every
//! requested move exactly 0 in `Fix128`): such a pass and every pass after it leave the same
//! positions, so the stop changes no bit of the result, only the counters. Without it a
//! crumple at thickness 0.5 kept counting zero moves for its whole budget of 16 + 64 passes
//! (`a_correction_of_zero_moves_is_not_counted`, and the pass count of
//! `a_thickness_far_above_the_local_edge_length_still_ends_every_frame_without_crossing`).
//! **Approximation: bending through a fold.** The dihedral constraint uses the unsigned angle between the face
//! normals (Müller et al. 2007), whose gradient vanishes at the flat angle and at the fully
//! folded one; at a fold and next to it (measured on the test hinge exactly folded and one ulp
//! off) its correction rounds to zero in `Fix128`, so a sheet that stays exactly in its
//! plane kept a fold made by a drag for ever. The fold branch: on a hinge folded past a right
//! angle (`n̂₁ · n̂₂ > 0`), away from its rest angle, whose every correction rounded to zero, the
//! hinge is projected with the face-normal gradients of the signed angle (Bridson et al. 2003),
//! which have no degenerate point between flat and folded; everywhere else the unsigned formula
//! runs bit for bit as before. Replacing the whole bend term with the face-normal formula was
//! measured and not taken: it moved hinges away from the fold by up to 0.078 m in one solve
//! (not rounding), and a released sheet's tether + kinetic energy rose by 0.32 J in one step at
//! release with it, with or without more iterations.
//! A grabA grab ([`Cloth::grab`]) is a kinematic pin (infinite mass while held, no
//! reaction on the pointer; the throw velocity is the pointer's velocity over the last step).
//! An outline lattice ([`Cloth::from_outline`]) gives every particle the same mass (mass
//! per particle, not per area) and the sheet has no thickness. A cloth held by a world does
//! not collide with rigid bodies or static colliders.
//!
//! **Approximation: self-contact pairs near at rest.** Both contact stages (the substep solve and the
//! frame-end separation) drop a vertex-face or edge-edge pair whose distance in the rest
//! shape (the positions the edge rest lengths were measured on) is below the contact
//! distance and that is mesh-local (some cross pair of its vertices within the contact
//! distance plus the longer of the two vertices' longest rest edges, geodesically), and a
//! pair whose vertices are within the contact distance geodesically over the edge rest
//! lengths. Such a pair is in contact in the rest state itself because of the mesh's own
//! spacing; resolving it would push the cloth out of its rest shape, so a cloth at rest is
//! a fixed point of the step. The geodesic test alone is not enough: on a grid of spacing
//! `h` a vertex is `h/√2` from the triangle across the neighbouring diagonal while its
//! geodesic distance to every corner of it is at least `h`. The locality keeps the
//! contacts between parts far apart on the mesh that the given positions put in contact
//! (separate pieces, layers folded onto each other); the edge length in the bound is the
//! one at the two vertices, so a long edge elsewhere does not widen it.
//!
//! **Approximation: self-contact beyond the halving budget.** A frame-end correction is tried at full length
//! and halved until it creates no crossing, `CORRECTION_TRIALS` = 5 trials, so the
//! smallest trial is 1/16 of the full move. The projection moves vertex `k` by
//! `gap · w_k |c_k| / denom`; when that exceeds 16 gaps for some vertex, no trial brings it
//! down to the gap, and both contact stages skip the contact
//! (`requests_more_than_the_budget_delivers`, the constant derived from the trial
//! count). For one free particle with coefficient `b` against pinned ones the move is
//! `gap / b`, so the rule skips `b < 1/16` and keeps `b ≥ 1/16`. Stated case: at
//! `b = 1/32` the solve without the rule moves the free particle part of the way (to 0.037
//! of a 0.05 contact distance in 10 steps) and the rule skips the contact (it stays at
//! 0.02); neither resolves it. A floor on the contact's share of the free side
//! (`denom / max_k w_k |c_k|`) instead of the move would skip contacts the free side
//! resolves: a floor of 1/64 skips `b = 1/16`.
//!
//! **Validation.** `tests/analytic_cloth_rest_tether.rs` (oscillator closed form: period,
//! decay, critical damping), `tests/analytic_cloth_area_constraint.rs` (a pulled strip's
//! width against `W₀·L₀/L` and its area kept to 1e-6, the small area-preserving mode at the
//! tether's period and decay, no energy gain after release, momentum, off bit-identical), `tests/cloth_sleep_oracle.rs` (exact fixed point, wake on
//! input change, bit identity with sleep off), `tests/soft_letters_oracle.rs` (rest is
//! still, local stretch, throw velocity bit identity, recovery to rest within 600 frames,
//! digest coverage, frozen replay digest), `tests/cloth_state_digest.rs` (replay bit
//! identity, every state field moves the digest), `tests/determinism_cloth_step_digest.rs`,
//! `tests/analytic_self_contact.rs` (vertex-face and edge-edge closed forms, the crumple
//! sweep at 20–120 frames crossing-free, `noise_margin_holds_the_rounding_and_not_the_real_deficits`),
//! and in this file `impact_zones_are_the_identity_where_the_repair_converges`,
//! `two_patches_driven_together_merge_into_one_zone_with_the_closed_form_motion` (closed-form
//! translation, velocity and exact linear momentum),
//! `a_zone_whose_common_translation_is_not_a_hit_moves_in_closed_form`,
//! `a_vertex_that_meets_a_frozen_zone_in_a_later_round_is_frozen_with_it` (bit copy of the
//! frame start), `impact_zone_cost_of_near_miss_pairs_on_the_crumple` (zones from near misses),
//! `the_self_contact_stages_alone_reduce_the_edge_edge_violations` and
//! `impact_zone_report_on_the_crumple_sweep` (the per-scene cost); the fold branch:
//! `the_exact_fold_is_corrected_by_the_fold_branch`, `one_ulp_off_the_fold_is_corrected_by_the_fold_branch`,
//! `a_sweep_of_hinge_angles_to_the_fold_never_gives_a_zero_correction`,
//! `the_fold_branch_has_no_gap_and_no_overlap`,
//! `the_face_normal_gradients_are_the_derivatives_of_the_signed_angle` (in this file) and
//! `tests/analytic_touch_release_settle.rs` (a released sheet settles within the closed-form
//! tether decay over a 24-case drag sweep).
//!
//! **Tiers.** L0 only: no lighter tier yet (a coarser lattice would be one, with its error
//! against this lattice measured on the same outline).
//!
//! Author: Moroya Sakamoto

use crate::math::{Fix128, Vec3Fix};
#[cfg(feature = "std")]
use crate::sdf_collider::SdfCollider;

#[cfg(not(feature = "std"))]
use alloc::collections::{BTreeMap, BTreeSet};
#[cfg(not(feature = "std"))]
use alloc::vec;
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;
#[cfg(feature = "std")]
use std::collections::{BTreeMap, BTreeSet};

// ============================================================================
// Cloth Configuration
// ============================================================================

/// Cloth simulation configuration
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClothConfig {
    /// Solver iterations per substep
    pub iterations: usize,
    /// Number of substeps per step
    pub substeps: usize,
    /// Gravity vector
    pub gravity: Vec3Fix,
    /// Velocity retention over one reference frame ([`damping_reference_dt`], 1/60 s): a
    /// step of width `dt` keeps `damping^(dt / (1/60))` of the velocity (exactly `damping`
    /// for a 1/60 s step, as before), so the decay per second does not depend on how the
    /// time is cut into steps
    pub damping: Fix128,
    /// Stretch constraint compliance (0 = rigid edges)
    pub stretch_compliance: Fix128,
    /// Bending constraint compliance (higher = more flexible)
    pub bend_compliance: Fix128,
    /// SDF collision friction
    pub sdf_friction: Fix128,
    /// Cloth thickness for collision
    pub thickness: Fix128,
    /// Enable self-collision
    ///
    /// Covers the proximity passes (vertex-vs-face and edge-vs-edge) and the frame-level
    /// repair of tunnelling: vertex chords that pierced a triangle, and edge pairs that met
    /// inside the frame and ended on the far side of where edge `a` started (a swept test,
    /// `resolve_self_contact_over_frame`). ⚠️ The edge-edge repair triggers only on a
    /// **completed crossing** (`gap < 0`); a pair that met and separated again on its own
    /// side is left to the proximity pass. Two parallel (or, in `Fix128`, numerically
    /// parallel) edges are left to the vertex-face pass — see `closest_points_on_segments`.
    /// `remaining_self_contact_crossings` counts the same two kinds of event. Whatever the
    /// repair leaves is resolved by rigid impact zones (`resolve_impact_zones`), so a step
    /// ends with that count at 0 (see the module's MODEL section for what the zones cost).
    pub self_collision: bool,
    /// Contact thickness: the proximity passes push a vertex this far from every
    /// non-incident triangle (and an edge from every non-adjacent edge). The end-of-frame
    /// guarantee is no crossing, not this distance: a thickness above about half the local
    /// edge length cannot be satisfied by all pairs at once (the projections conflict), but
    /// the cloth still ends every frame without passing through itself.
    pub self_collision_distance: Fix128,
}

impl Default for ClothConfig {
    fn default() -> Self {
        Self {
            iterations: 8,
            substeps: 4,
            gravity: Vec3Fix::new(Fix128::ZERO, Fix128::from_int(-10), Fix128::ZERO),
            damping: Fix128::from_ratio(99, 100),
            stretch_compliance: Fix128::ZERO,
            bend_compliance: Fix128::from_ratio(1, 100),
            sdf_friction: Fix128::from_ratio(2, 10),
            thickness: Fix128::from_ratio(1, 100),
            self_collision: false,
            self_collision_distance: Fix128::from_ratio(2, 100), // 0.02
        }
    }
}

// ============================================================================
// Cloth Constraints
// ============================================================================

/// Edge (stretch) constraint
#[derive(Clone, Copy, Debug, PartialEq)]
struct EdgeConstraint {
    i0: usize,
    i1: usize,
    rest_length: Fix128,
}

/// Bending constraint between two triangles sharing an edge
#[derive(Clone, Copy, Debug, PartialEq)]
struct BendConstraint {
    /// The four vertices: shared edge (i0, i1) and opposite vertices (i2, i3)
    i0: usize,
    i1: usize,
    i2: usize,
    i3: usize,
    /// Rest dihedral angle
    rest_angle: Fix128,
    /// Rest signed angle between the face normals about the shared edge, for the fold branch
    /// (`hinge_signed_angle`): 0 when flat, ±π folded onto itself
    rest_signed: Fix128,
}

// ============================================================================
// Cloth
// ============================================================================

/// The step width [`ClothConfig::damping`] is stated for: 1/60 s.
#[must_use]
pub fn damping_reference_dt() -> Fix128 {
    Fix128::from_ratio(1, 60)
}

/// The velocity retention over a step of width `dt` for the retention `damping` per
/// [`damping_reference_dt`]: `damping^(dt / (1/60))`, exactly `damping` for a 1/60 s
/// step and 1 for a zero-width step (a retention outside `(0, 1]` is used per step as
/// it is, since a power of it has no meaning)
#[must_use]
pub fn damping_over(damping: Fix128, dt: Fix128) -> Fix128 {
    let reference = damping_reference_dt();
    if dt == reference || damping <= Fix128::ZERO || damping > Fix128::ONE {
        return damping;
    }
    if dt <= Fix128::ZERO {
        return Fix128::ONE;
    }
    damping.powf_pos(dt / reference)
}

/// Counters of the frame-end contact separation ([`Cloth::self_contact_stats`]).
///
/// A capped call stopped at its pass budget with corrections still being made; the
/// cluster stage then ran on the vertices still moving (its own budget). The counters
/// make every stop at a budget visible instead of silent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SelfContactStats {
    /// Separation calls (one or two per frame with self-contact on).
    pub separation_calls: u64,
    /// Calls that reached [`Cloth::SEPARATION_PASSES`] with corrections still being made.
    pub capped_calls: u64,
    /// Cluster stages run (one per capped call).
    pub cluster_solves: u64,
    /// Cluster stages that ended with no correction left before [`Cloth::CLUSTER_PASSES`].
    ///
    /// `cluster_solves - cluster_converged` counts cluster stages that stopped at their
    /// budget. That is not a failure: the remaining corrections are left to the
    /// separation of the next substep or frame, which absorbs them (in the 60-frame 9x9
    /// crumple at thickness 0.05, every frame ends with every edge pair at least the
    /// thickness apart, including the frames whose cluster stage stopped at its budget).
    pub cluster_converged: u64,
    /// Corrections dropped because every halving of them still crossed the surface.
    pub clipped_corrections: u64,
    /// Free particles (non-zero inverse mass) found away from where the last step left
    /// them at the start of a step: a direct write to `positions` between steps. Such a
    /// write stays an unswept jump at the frame start (only pinned particles are swept).
    pub raw_free_jumps: u64,
    /// Calls of [`Cloth::teleport_pins`] (pinned particles moved without a swept path).
    pub pin_teleports: u64,
    /// Particles put at rest by [`Cloth::settle_to_rest`] (every particle of the cloth,
    /// once per call that settled it). A reset is not swept: the next step starts there.
    pub settle_writes: u64,
    /// Impact-zone calls that stopped with pairs still crossing ([`SelfContactError::ZoneStall`],
    /// the last one kept in [`Cloth::last_self_contact_error`]).
    pub zone_stalls: u64,
}

/// A frame-end self-contact stage that stopped with crossings left. The step does not
/// return it (a step always completes); [`Cloth::last_self_contact_error`] keeps the last
/// one of the last step and [`SelfContactStats::zone_stalls`] counts them.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SelfContactError {
    /// A round of the impact zones neither merged two zones nor froze one, with pairs of
    /// the frame still hitting: the zones cannot clear them (a zone held by a pinned member
    /// that moves inside the frame is frozen around it, see the zone rule).
    ZoneStall {
        /// Every zone of the stalled call: its members (pinned included), ascending; the
        /// zones ordered by their smallest member.
        zones: Vec<Vec<usize>>,
        /// Rounds the call ran, the stalled one included.
        rounds: u32,
        /// The vertex sets still hitting (as the zones are built from them).
        pairs: Vec<[usize; 4]>,
    },
}

impl core::fmt::Display for SelfContactError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ZoneStall {
                zones,
                rounds,
                pairs,
            } => write!(
                f,
                "impact zones stalled after {rounds} rounds: {} zones, {} pairs still crossing",
                zones.len(),
                pairs.len()
            ),
        }
    }
}

/// Which lists after the body a rollback section carries (each version of a container
/// names its content: a list is written only when some cloth has an entry in it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RollbackLists {
    /// The particles written between steps.
    pub(crate) pending: bool,
    /// The targets given to [`Cloth::move_pin`] (only with `pending`).
    pub(crate) pin_moves: bool,
}

/// Read a `u64` count then per entry a `u64` index and a point, the indices below `n` and
/// ascending (as the writers list them). Absent (`present` false) reads as empty. `None`
/// when short or out of order; with `keep` false nothing is collected.
fn read_index_list(
    cur: &mut Cursor<'_>,
    n: usize,
    present: bool,
    keep: bool,
) -> Option<Vec<(usize, Vec3Fix)>> {
    let k = if present {
        usize::try_from(cur.u64()?).ok()?
    } else {
        0
    };
    if k > n {
        return None;
    }
    let mut out = Vec::with_capacity(if keep { k } else { 0 });
    let mut last: Option<usize> = None;
    for _ in 0..k {
        let i = usize::try_from(cur.u64()?)
            .ok()
            .filter(|&i| i < n && last.is_none_or(|l| i > l))?;
        last = Some(i);
        let at = cur.vec3()?;
        if keep {
            out.push((i, at));
        }
    }
    Some(out)
}

/// Why [`Cloth::move_pin`] wrote nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PinMoveError {
    /// The index is not a particle of the cloth.
    OutOfRange {
        /// The index given.
        index: usize,
        /// The cloth's particle count.
        count: usize,
    },
    /// The particle is not pinned (its inverse mass is not 0): the solver moves it.
    NotPinned {
        /// The index given.
        index: usize,
    },
}

impl core::fmt::Display for PinMoveError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::OutOfRange { index, count } => {
                write!(f, "particle {index} is out of range (count {count})")
            }
            Self::NotPinned { index } => write!(f, "particle {index} is not pinned"),
        }
    }
}

/// Cloth simulation
#[derive(Clone)]
#[repr(C, align(64))]
pub struct Cloth {
    /// Particle positions
    pub positions: Vec<Vec3Fix>,
    /// Previous positions
    pub prev_positions: Vec<Vec3Fix>,
    /// Velocities
    pub velocities: Vec<Vec3Fix>,
    /// Inverse mass per particle
    pub inv_masses: Vec<Fix128>,
    /// Triangle indices (i0, i1, i2)
    pub triangles: Vec<[usize; 3]>,
    /// Edge constraints
    edge_constraints: Vec<EdgeConstraint>,
    /// Bending constraints
    bend_constraints: Vec<BendConstraint>,
    /// Pinned particles
    pub pinned: Vec<usize>,
    /// Wind force
    pub wind: Vec3Fix,
    /// Configuration
    pub config: ClothConfig,
    /// Rest tether: per-particle spring-damper toward `rest_positions` (`None` = off)
    rest_tether: Option<RestTether>,
    /// Triangle area constraint (`None` = off, see [`Cloth::set_area_constraint`])
    area: Option<AreaConstraint>,
    /// The step this cloth was made with ([`Self::step`]): the world steps its cloths through it,
    /// so the cloth step is linked only into programs that make a cloth.
    step_fn: fn(&mut Cloth, Fix128),
    /// Rest positions the tether pulls toward (empty until set)
    rest_positions: Vec<Vec3Fix>,
    /// Inverse masses `pin` replaced, restored by `unpin`
    pin_released: Vec<(usize, Fix128)>,
    /// Sleep is enabled (`set_sleep`)
    sleep_enabled: bool,
    /// The state and inputs a `step` left unchanged (`Some` = asleep while they still match)
    sleeping: Option<SleepSnapshot>,
    /// Pointers holding particles ([`Cloth::grab`]).
    grabs: Vec<Grab>,
    /// `dt` of the last step (the throw velocity divides by it); zero before any step.
    last_dt: Fix128,
    /// Counters of the frame-end contact separation (not part of the state).
    self_contact_stats: SelfContactStats,
    /// The last self-contact stop of the last step ([`Cloth::last_self_contact_error`]);
    /// cleared when a step starts (an output of the step, not part of the state).
    last_self_contact_error: Option<SelfContactError>,
    /// The positions the edge rest lengths were measured on (the rest shape, taken when
    /// the constraints are built). The self-contact drops the pairs that are within the
    /// contact distance in this shape ([`Cloth::drop_rest_near_pairs`]).
    contact_rest: Vec<Vec3Fix>,
    /// The rest-geodesic near lists the frame-end separation filters with, with the
    /// inputs they were built from (a cache, not part of the state).
    near_cache: NearCache,
    /// The grid of the mesh's edge and triangle boxes the crossing check reads during one
    /// frame-end separation (`None` outside it; not part of the state).
    crossing_grid: Option<CrossingGrid>,
    /// Every particle's position at the end of the last step (set at construction, at the
    /// end of every step and by [`Cloth::teleport_pins`]). A pinned particle (inverse mass
    /// 0) found elsewhere at the start of a step was written there: the step moves it from
    /// here to the written position along a straight path inside the frame, so the
    /// substeps and the frame-end self-contact see the motion ([`Cloth::take_pin_paths`]).
    ///
    /// Invariant: equal to `positions` except at [`Cloth::pending_writes`] (free particles
    /// included), which is empty after a step. The state (digest, world snapshot,
    /// rollback) carries exactly that list, so a restored cloth is in the same state.
    pin_frame_end: Vec<Vec3Fix>,
    /// The targets given to [`Cloth::move_pin`] since the last step: particle and target, one
    /// entry per particle (the last call wins), ascending by particle. Cleared at the start of
    /// every step. Part of the state (digest, world snapshot, rollback).
    pin_moves: Vec<(usize, Vec3Fix)>,
}

/// A pinned particle written between steps: it starts the frame where the last step left it
/// ([`Cloth::pin_frame_end`], in the frame-start pose of the continuous test) and is held at
/// `target` for the solve (see [`Cloth::take_pin_paths`]).
#[derive(Clone, Copy, Debug)]
struct PinPath {
    particle: usize,
    target: Vec3Fix,
}

/// Per-particle sorted lists of the particles whose geodesic distance over the edge
/// rest lengths is below `thickness`, kept with the edges and thickness they were built
/// from; rebuilt when either differs (or the particle count changes).
#[derive(Clone, Debug, Default)]
struct NearCache {
    thickness: Fix128,
    edges: Vec<EdgeConstraint>,
    lists: Vec<Vec<u32>>,
    /// Per particle `x`, the sorted particles within geodesic distance
    /// `thickness + local_edge(x)` (`local_edge` = the longest rest edge at `x`): the
    /// mesh-local neighbourhood the rest-shape filter reads ([`Cloth::drop_rest_near_pairs`]).
    local: Vec<Vec<u32>>,
    builds: u64,
}

/// A uniform grid over the boxes of the mesh's triangles and edges (their current
/// positions), for the crossing check of the frame-end separation: a query returns, in
/// index order, every element whose box can overlap the query box (a superset of the
/// overlapping ones; the exact box test still follows). Cells are cubes of side `cell`
/// from `origin`, at most [`CrossingGrid::MAX_DIM`] per axis; a coordinate outside maps
/// to the border cell on its side, which keeps the mapping monotone, so two boxes that
/// overlap always share a cell. Only cells that hold an element are stored (a map from the
/// cell index), so the cell can be as small as the elements. An element whose box covers
/// more than [`CrossingGrid::BIG_CELLS`] cells is kept in a list that every query returns,
/// and a query whose box covers more cells than there are elements returns every element:
/// both only widen the superset. The boxes of the elements at a vertex are refreshed after
/// every correction that moved it ([`CrossingGrid::refresh`]).
#[derive(Clone, Debug)]
struct CrossingGrid {
    origin: Vec3Fix,
    cell: Fix128,
    inv_cell: Fix128,
    dim: [usize; 3],
    tri_cells: BTreeMap<u64, Vec<u32>>,
    edge_cells: BTreeMap<u64, Vec<u32>>,
    /// The triangles / edges whose range covers more than `BIG_CELLS` cells (filed nowhere).
    tri_big: Vec<u32>,
    edge_big: Vec<u32>,
    /// The cell range (`lo`, `hi` per axis) each triangle / edge is filed under.
    tri_range: Vec<[usize; 6]>,
    edge_range: Vec<[usize; 6]>,
    /// The triangles and edges at each vertex.
    vert_tris: Vec<Vec<u32>>,
    vert_edges: Vec<Vec<u32>>,
    /// The current box of each triangle / edge (its vertices' positions, no pad).
    tri_box: Vec<(Vec3Fix, Vec3Fix)>,
    edge_box: Vec<(Vec3Fix, Vec3Fix)>,
    /// The query that last returned each triangle / edge, to return it once per query.
    tri_mark: Vec<u32>,
    edge_mark: Vec<u32>,
    query_id: u32,
}

/// The grid's candidates of one correction's crossing check, made on the first trial that
/// needs each (see [`Cloth::move_creates_crossing_in`]): per vertex of the correction, per
/// moved edge, and the moved edges.
#[derive(Default)]
struct TrialCandidates {
    tris: Vec<Option<Vec<u32>>>,
    moved: Option<Vec<u32>>,
    edges: Vec<Option<Vec<u32>>>,
}

impl CrossingGrid {
    /// Cells per axis, at most (cell indices then fit a `u64` key).
    const MAX_DIM: usize = 4096;

    /// An element whose box covers more cells than this is kept in the always-returned list.
    const BIG_CELLS: usize = 4096;

    /// The grid of `tris` and `edges` at `pos`; the cell is the mean element box side (at
    /// least `floor`, and at least the largest extent over `MAX_DIM`). An element is filed
    /// under every cell its box meets, so the cell size changes only the cost of a query,
    /// never its answer.
    fn new(pos: &[Vec3Fix], tris: &[[usize; 3]], edges: &[[u32; 2]], floor: Fix128) -> Self {
        let n = pos.len();
        let (lo, hi) = if n == 0 {
            (Vec3Fix::ZERO, Vec3Fix::ZERO)
        } else {
            padded_bounds(pos, Fix128::ZERO)
        };
        let ext = hi - lo;
        let widest = max2(max2(ext.x, ext.y), ext.z);
        let mut cell = max2(floor, widest / Fix128::from_int(Self::MAX_DIM as i64));
        let side = |b: (Vec3Fix, Vec3Fix)| {
            let d = b.1 - b.0;
            max2(max2(d.x, d.y), d.z)
        };
        let tri_box: Vec<(Vec3Fix, Vec3Fix)> = tris
            .iter()
            .map(|t| padded_bounds(&[pos[t[0]], pos[t[1]], pos[t[2]]], Fix128::ZERO))
            .collect();
        let edge_box: Vec<(Vec3Fix, Vec3Fix)> = edges
            .iter()
            .map(|e| padded_bounds(&[pos[e[0] as usize], pos[e[1] as usize]], Fix128::ZERO))
            .collect();
        let count = tri_box.len() + edge_box.len();
        if count > 0 {
            let mut sum = Fix128::ZERO;
            for &b in tri_box.iter().chain(edge_box.iter()) {
                sum = sum + side(b);
            }
            cell = max2(cell, sum / Fix128::from_int(count as i64));
        }
        if cell <= Fix128::ZERO {
            cell = Fix128::ONE;
        }
        let axis_dim = |w: Fix128| {
            if w >= cell * Fix128::from_int(Self::MAX_DIM as i64) {
                Self::MAX_DIM
            } else {
                ((w / cell).hi as usize + 1).min(Self::MAX_DIM)
            }
        };
        let dim = [axis_dim(ext.x), axis_dim(ext.y), axis_dim(ext.z)];
        let mut g = Self {
            origin: lo,
            cell,
            inv_cell: Fix128::ONE / cell,
            dim,
            tri_cells: BTreeMap::new(),
            edge_cells: BTreeMap::new(),
            tri_big: Vec::new(),
            edge_big: Vec::new(),
            tri_range: vec![[0; 6]; tris.len()],
            edge_range: vec![[0; 6]; edges.len()],
            vert_tris: vec![Vec::new(); n],
            vert_edges: vec![Vec::new(); n],
            tri_mark: vec![0; tri_box.len()],
            edge_mark: vec![0; edge_box.len()],
            tri_box,
            edge_box,
            query_id: 0,
        };
        for (k, t) in tris.iter().enumerate() {
            for &v in t {
                g.vert_tris[v].push(k as u32);
            }
            let r = g.range(g.tri_box[k]);
            g.tri_range[k] = r;
            g.file(true, k as u32, r);
        }
        for (k, e) in edges.iter().enumerate() {
            for &v in e {
                g.vert_edges[v as usize].push(k as u32);
            }
            let r = g.range(g.edge_box[k]);
            g.edge_range[k] = r;
            g.file(false, k as u32, r);
        }
        g
    }

    /// The cell of coordinate `x` on an axis of `dim` cells from `o`: `floor((x − o) / cell)`
    /// clamped to `[0, dim − 1]` (monotone in `x`).
    fn axis(&self, x: Fix128, o: Fix128, dim: usize) -> usize {
        if x <= o {
            return 0;
        }
        let t = x - o;
        if t >= self.cell * Fix128::from_int(dim as i64) {
            return dim - 1;
        }
        ((t * self.inv_cell).hi.max(0) as usize).min(dim - 1)
    }

    /// The cell range of the box `(lo, hi)`.
    fn range(&self, b: (Vec3Fix, Vec3Fix)) -> [usize; 6] {
        let (o, d) = (self.origin, self.dim);
        [
            self.axis(b.0.x, o.x, d[0]),
            self.axis(b.0.y, o.y, d[1]),
            self.axis(b.0.z, o.z, d[2]),
            self.axis(b.1.x, o.x, d[0]),
            self.axis(b.1.y, o.y, d[1]),
            self.axis(b.1.z, o.z, d[2]),
        ]
    }

    /// Every cell key of the range `r`.
    fn cells_of(&self, r: [usize; 6]) -> impl Iterator<Item = u64> + '_ {
        let (dx, dy) = (self.dim[0] as u64, self.dim[1] as u64);
        (r[2]..=r[5]).flat_map(move |z| {
            (r[1]..=r[4]).flat_map(move |y| {
                (r[0]..=r[3]).map(move |x| x as u64 + dx * (y as u64 + dy * z as u64))
            })
        })
    }

    /// The number of cells of the range `r`, in `u64` (up to `MAX_DIM³` = 2³⁶, more than a
    /// 32-bit `usize` holds).
    fn cell_count(r: [usize; 6]) -> u64 {
        (r[3] - r[0] + 1) as u64 * (r[4] - r[1] + 1) as u64 * (r[5] - r[2] + 1) as u64
    }

    /// File element `k` (a triangle when `tri`) under every cell of `r`.
    fn file(&mut self, tri: bool, k: u32, r: [usize; 6]) {
        if Self::cell_count(r) > Self::BIG_CELLS as u64 {
            if tri {
                self.tri_big.push(k);
            } else {
                self.edge_big.push(k);
            }
            return;
        }
        let cells: Vec<u64> = self.cells_of(r).collect();
        let map = if tri {
            &mut self.tri_cells
        } else {
            &mut self.edge_cells
        };
        for c in cells {
            map.entry(c).or_default().push(k);
        }
    }

    /// Take element `k` out of every cell of `r`.
    fn unfile(&mut self, tri: bool, k: u32, r: [usize; 6]) {
        if Self::cell_count(r) > Self::BIG_CELLS as u64 {
            if tri {
                self.tri_big.retain(|&x| x != k);
            } else {
                self.edge_big.retain(|&x| x != k);
            }
            return;
        }
        let cells: Vec<u64> = self.cells_of(r).collect();
        let map = if tri {
            &mut self.tri_cells
        } else {
            &mut self.edge_cells
        };
        for c in cells {
            if let Some(list) = map.get_mut(&c) {
                list.retain(|&x| x != k);
                if list.is_empty() {
                    map.remove(&c);
                }
            }
        }
    }

    /// Re-file the triangles and edges at the vertices `verts` from the positions `pos`.
    fn refresh(
        &mut self,
        verts: impl Iterator<Item = usize>,
        pos: &[Vec3Fix],
        tris: &[[usize; 3]],
        edges: &[[u32; 2]],
    ) {
        let mut ts: Vec<u32> = Vec::new();
        let mut es: Vec<u32> = Vec::new();
        for v in verts {
            ts.extend_from_slice(&self.vert_tris[v]);
            es.extend_from_slice(&self.vert_edges[v]);
        }
        ts.sort_unstable();
        ts.dedup();
        es.sort_unstable();
        es.dedup();
        for k in ts {
            let t = tris[k as usize];
            let b = padded_bounds(&[pos[t[0]], pos[t[1]], pos[t[2]]], Fix128::ZERO);
            self.tri_box[k as usize] = b;
            let r = self.range(b);
            if r != self.tri_range[k as usize] {
                self.unfile(true, k, self.tri_range[k as usize]);
                self.file(true, k, r);
                self.tri_range[k as usize] = r;
            }
        }
        for k in es {
            let e = edges[k as usize];
            let b = padded_bounds(&[pos[e[0] as usize], pos[e[1] as usize]], Fix128::ZERO);
            self.edge_box[k as usize] = b;
            let r = self.range(b);
            if r != self.edge_range[k as usize] {
                self.unfile(false, k, self.edge_range[k as usize]);
                self.file(false, k, r);
                self.edge_range[k as usize] = r;
            }
        }
    }

    /// The triangles (`tri`) or edges filed under a cell of the box `b`, plus those at a
    /// vertex of `extra` (their filed boxes may be stale), each once, in no set order.
    fn query(
        &mut self,
        tri: bool,
        b: (Vec3Fix, Vec3Fix),
        extra: &[(usize, Vec3Fix, Vec3Fix)],
    ) -> Vec<u32> {
        if self.query_id == u32::MAX {
            self.tri_mark.iter_mut().for_each(|m| *m = 0);
            self.edge_mark.iter_mut().for_each(|m| *m = 0);
            self.query_id = 0;
        }
        self.query_id += 1;
        let id = self.query_id;
        let r = self.range(b);
        let wide = Self::cell_count(r) > (self.tri_box.len() + self.edge_box.len()) as u64;
        let keys: Vec<u64> = if wide {
            Vec::new()
        } else {
            self.cells_of(r).collect()
        };
        let (map, big, verts, mark, count) = if tri {
            (
                &self.tri_cells,
                &self.tri_big,
                &self.vert_tris,
                &mut self.tri_mark,
                self.tri_box.len(),
            )
        } else {
            (
                &self.edge_cells,
                &self.edge_big,
                &self.vert_edges,
                &mut self.edge_mark,
                self.edge_box.len(),
            )
        };
        let mut out: Vec<u32> = Vec::new();
        let mut take = |k: u32| {
            if mark[k as usize] != id {
                mark[k as usize] = id;
                out.push(k);
            }
        };
        if wide {
            // the box covers more cells than there are elements: every element
            (0..count as u32).for_each(&mut take);
        } else {
            for c in keys {
                if let Some(list) = map.get(&c) {
                    list.iter().copied().for_each(&mut take);
                }
            }
        }
        big.iter().copied().for_each(&mut take);
        for o in extra {
            verts[o.0].iter().copied().for_each(&mut take);
        }
        out
    }
}

/// A cloth's state and every input of `step`, kept when a `step` changed none of the state:
/// `step` is a function of exactly these, so while the cloth still matches it (and is
/// stepped with the same `dt`) every further `step` would be the identity.
#[derive(Clone, Debug, PartialEq)]
struct SleepSnapshot {
    positions: Vec<Vec3Fix>,
    prev_positions: Vec<Vec3Fix>,
    velocities: Vec<Vec3Fix>,
    inv_masses: Vec<Fix128>,
    triangles: Vec<[usize; 3]>,
    pinned: Vec<usize>,
    wind: Vec3Fix,
    config: ClothConfig,
    rest_tether: Option<RestTether>,
    area: Option<AreaConstraint>,
    rest_positions: Vec<Vec3Fix>,
    dt: Fix128,
}

/// `|(b − a) × (c − a)| / 2`.
fn triangle_area(a: Vec3Fix, b: Vec3Fix, c: Vec3Fix) -> Fix128 {
    (b - a).cross(c - a).length().half()
}

/// Compliance and rest areas of the triangle area constraint (see
/// [`Cloth::set_area_constraint`]).
#[derive(Clone, Debug, PartialEq, Eq)]
struct AreaConstraint {
    compliance: Fix128,
    /// One per triangle, in the order of `triangles`.
    rest_areas: Vec<Fix128>,
}

/// Stiffness / damping of the rest tether (see [`Cloth::set_rest_tether`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RestTether {
    stiffness: Fix128,
    damping: Fix128,
}

/// One exact step of the damped oscillator `ë = −ω² e − γ ė + a` (constant `a`) over `h`:
///
/// ```text
/// e(h) = A e0 + B v0 + C a          A = B' + γ B,   C = ∫₀ʰ B
/// v(h) = −ω² B e0 + B' v0 + B a     B = impulse response (B(0) = 0, B'(0) = 1)
/// ```
///
/// With `p = γh/2` and `q = (ω² − γ²/4) h²`, `B = h e^(−p) S(q)`, `A = e^(−p) (K(q) + p S(q))`,
/// `B' = e^(−p) (K(q) − p S(q))`, where `S(q) = sin √q / √q` and `K(q) = cos √q` (`sinh` /
/// `cosh` of `√−q` for `q < 0`) are entire in `q`. Three branches:
///
/// - `|q| <= 1/4` (near critical): `S`, `K` by their series, no division by `√q`;
/// - `q > 1/4` (underdamped): the series at `q / 4ᵐ <= 1/4`, then `m` doublings
///   `S(4q) = S(q) K(q)`, `K(4q) = 2 K(q)² − 1`;
/// - `q < −1/4` (overdamped): the two decay rates `λ₁ h = ω²h² / λ₂ h`, `λ₂ h = p + √−q`
///   (no cancellation) and their exponentials.
///
/// `C = h² (1 − A) / (ω²h²)` when `ω²h² >= 1/16`; below that (where the quotient would cancel)
/// by the Taylor series of `B` (near critical) or `h² (φ₁(λ₁h) − φ₁(λ₂h)) / (λ₂h − λ₁h)`,
/// `φ₁(x) = (1 − e^(−x)) / x` (overdamped). Every function is evaluated in `Fix128` with
/// fixed term counts, so the step is deterministic; `e^(−x)` is the crate's 2D-drive
/// `exp_neg` (a few units of 2⁻⁶⁴, the `Fix128::exp` CORDIC is only ~1e-6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OscillatorStep {
    /// `A`
    pos_e: Fix128,
    /// `B`
    pos_v: Fix128,
    /// `C`
    pos_a: Fix128,
    /// `−ω² B`
    vel_e: Fix128,
    /// `B'`
    vel_v: Fix128,
    /// `B`
    vel_a: Fix128,
}

impl OscillatorStep {
    /// Coefficients for `ω² = omega_sq >= 0`, `γ = gamma >= 0` and step `h > 0`.
    fn new(omega_sq: Fix128, gamma: Fix128, h: Fix128) -> Self {
        let quarter = Fix128::from_ratio(1, 4);
        let p = (gamma * h).half();
        let w2h2 = omega_sq * h * h;
        let q = w2h2 - p * p;
        let h2 = h * h;
        let (b_over_h, a, bd, c_over_h2) = if q > quarter {
            // underdamped
            let (s, k) = sinc_cos(q);
            let e = crate::physics2d::exp_neg(p);
            let a = e * (k + p * s);
            (e * s, a, e * (k - p * s), (Fix128::ONE - a) / w2h2)
        } else if q < Fix128::ZERO - quarter {
            // overdamped
            let r = (Fix128::ZERO - q).sqrt();
            let l2 = p + r;
            let l1 = w2h2 / l2;
            let d = r.double();
            let e1 = crate::physics2d::exp_neg(l1);
            let e2 = crate::physics2d::exp_neg(l2);
            let a = (l2 * e1 - l1 * e2) / d;
            let c = if w2h2 >= Fix128::from_ratio(1, 16) {
                (Fix128::ONE - a) / w2h2
            } else {
                (phi1(l1) - phi1(l2)) / d
            };
            ((e1 - e2) / d, a, (l2 * e2 - l1 * e1) / d, c)
        } else {
            // near critical
            let (s, k) = sinc_cos_series(q);
            let e = crate::physics2d::exp_neg(p);
            let a = e * (k + p * s);
            let c = if w2h2 >= Fix128::from_ratio(1, 16) {
                (Fix128::ONE - a) / w2h2
            } else {
                impulse_integral_series(p.double(), w2h2)
            };
            (e * s, a, e * (k - p * s), c)
        };
        let b = h * b_over_h;
        Self {
            pos_e: a,
            pos_v: b,
            pos_a: h2 * c_over_h2,
            vel_e: Fix128::ZERO - omega_sq * b,
            vel_v: bd,
            vel_a: b,
        }
    }
}

/// `(S(q), K(q))` = `(sin √q / √q, cos √q)` for `|q| <= 1/4` by their series (the remainder
/// after 14 terms is below `4⁻¹⁴ / 28!`).
fn sinc_cos_series(q: Fix128) -> (Fix128, Fix128) {
    let minus_q = Fix128::ZERO - q;
    let (mut s, mut k) = (Fix128::ONE, Fix128::ONE);
    let (mut ts, mut tk) = (Fix128::ONE, Fix128::ONE);
    for n in 1..=14_i64 {
        ts = ts * minus_q / Fix128::from_int((2 * n) * (2 * n + 1));
        tk = tk * minus_q / Fix128::from_int((2 * n - 1) * (2 * n));
        s = s + ts;
        k = k + tk;
    }
    (s, k)
}

/// `(S(q), K(q))` for `q > 0`: the series at `q / 4ᵐ <= 1/4`, then `m` doublings.
fn sinc_cos(q: Fix128) -> (Fix128, Fix128) {
    let quarter = Fix128::from_ratio(1, 4);
    let mut r = q;
    let mut m = 0_u32;
    while r > quarter {
        r = r.shr_bits(2);
        m += 1;
    }
    let (mut s, mut k) = sinc_cos_series(r);
    for _ in 0..m {
        s = s * k;
        k = (k * k).double() - Fix128::ONE;
    }
    (s, k)
}

/// `φ₁(x) = (1 − e^(−x)) / x` for `x >= 0` (series below 1/2, where the quotient cancels).
fn phi1(x: Fix128) -> Fix128 {
    if x > Fix128::from_ratio(1, 2) {
        return (Fix128::ONE - crate::physics2d::exp_neg(x)) / x;
    }
    // Σ (−x)ⁿ / (n+1)!
    let mut sum = Fix128::ONE;
    let mut term = Fix128::ONE;
    for n in 1..=26_i64 {
        term = Fix128::ZERO - term * x / Fix128::from_int(n + 1);
        sum = sum + term;
    }
    sum
}

/// `C / h² = ∫₀¹ B̃` for the scaled impulse response `B̃'' + g B̃' + s B̃ = 0`, `B̃(0) = 0`,
/// `B̃'(0) = 1` (`g = γh`, `s = ω²h²`), from its Taylor coefficients
/// `b_{n+2} = −(g (n+1) b_{n+1} + s b_n) / ((n+2)(n+1))`. Used near critical damping with
/// `s < 1/16` (so `g <= 1.12`), where 40 terms leave a remainder below 2⁻⁸⁰.
fn impulse_integral_series(g: Fix128, s: Fix128) -> Fix128 {
    let (mut b0, mut b1) = (Fix128::ZERO, Fix128::ONE);
    // Σ b_n / (n+1): n = 0 contributes 0, n = 1 contributes 1/2
    let mut sum = Fix128::ONE.half();
    for n in 0..40_i64 {
        let b2 = Fix128::ZERO
            - (g * b1 * Fix128::from_int(n + 1) + s * b0) / Fix128::from_int((n + 2) * (n + 1));
        sum = sum + b2 / Fix128::from_int(n + 3);
        b0 = b1;
        b1 = b2;
    }
    sum
}

/// Returned by [`Cloth::set_rest_positions`] when the slice does not have one position per
/// particle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RestPositionsMismatch {
    /// Number of particles in the cloth.
    pub expected: usize,
    /// Number of positions given.
    pub got: usize,
}

// ============================================================================
// Outline, grabs
// ============================================================================

/// What a cloth is cut from ([`Cloth::from_outline`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutlineDesc {
    /// Plane origin: lattice point `(x, y)` is placed at `origin + u·x + v·y`.
    pub origin: Vec3Fix,
    /// Plane axis of the contour's first coordinate.
    pub u: Vec3Fix,
    /// Plane axis of the contour's second coordinate.
    pub v: Vec3Fix,
    /// Closed polygons in plane coordinates (last point joins the first), any
    /// winding; the fill is the even-odd rule over all of them.
    pub contours: Vec<Vec<[Fix128; 2]>>,
    /// Lattice spacing in plane units (`> 0`).
    pub spacing: Fix128,
    /// Mass of every particle (`> 0`).
    pub mass_per_particle: Fix128,
    /// The cloth's configuration (iterations, substeps, gravity, damping, compliances).
    pub config: ClothConfig,
    /// `(stiffness, damping)` of the rest tether ([`Cloth::set_rest_tether`]), or none.
    pub tether: Option<(Fix128, Fix128)>,
}

/// Why an [`OutlineDesc`] was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum OutlineError {
    /// No contour, or every contour has fewer than three points.
    EmptyOutline,
    /// `spacing` is not positive.
    SpacingNotPositive,
    /// `mass_per_particle` is not positive.
    MassNotPositive,
    /// The lattice keeps no triangle (the outline is thinner than the spacing).
    NoTriangles,
}

impl core::fmt::Display for OutlineError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::EmptyOutline => "empty outline",
            Self::SpacingNotPositive => "spacing is not positive",
            Self::MassNotPositive => "mass per particle is not positive",
            Self::NoTriangles => "the lattice keeps no triangle",
        })
    }
}

#[cfg(feature = "std")]
impl std::error::Error for OutlineError {}

/// Handle of one grab, unique within its world.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GrabId(pub u32);

/// One pointer holding one particle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grab {
    /// The handle [`Cloth::grab`] returned.
    pub id: GrabId,
    /// The particle held.
    pub particle: usize,
    /// Where the next step places the particle.
    pub target: Vec3Fix,
    /// Targets applied at the last step and at the step before (the throw velocity).
    pub(crate) applied: [Vec3Fix; 2],
}

impl Cloth {
    /// Create a rectangular cloth grid
    ///
    /// `width` x `height` in world units, `res_x` x `res_y` particles
    #[must_use]
    pub fn new_grid(
        origin: Vec3Fix,
        width: Fix128,
        height: Fix128,
        res_x: usize,
        res_y: usize,
        mass_per_particle: Fix128,
    ) -> Self {
        let n = res_x * res_y;
        let inv_mass = if mass_per_particle.is_zero() {
            Fix128::ZERO
        } else {
            Fix128::ONE / mass_per_particle
        };

        // Precompute reciprocals for grid UV generation — avoids per-iteration division.
        let recip_res_x = if res_x > 1 {
            Fix128::ONE / Fix128::from_int((res_x - 1) as i64)
        } else {
            Fix128::ZERO
        };
        let recip_res_y = if res_y > 1 {
            Fix128::ONE / Fix128::from_int((res_y - 1) as i64)
        } else {
            Fix128::ZERO
        };

        // Generate particles
        let mut positions = Vec::with_capacity(n);
        for j in 0..res_y {
            for i in 0..res_x {
                let u = Fix128::from_int(i as i64) * recip_res_x;
                let v = Fix128::from_int(j as i64) * recip_res_y;
                positions.push(Vec3Fix::new(
                    origin.x + width * u,
                    origin.y,
                    origin.z + height * v,
                ));
            }
        }

        // Generate triangles
        let mut triangles = Vec::new();
        for j in 0..(res_y - 1) {
            for i in 0..(res_x - 1) {
                let i00 = j * res_x + i;
                let i10 = i00 + 1;
                let i01 = i00 + res_x;
                let i11 = i01 + 1;

                triangles.push([i00, i10, i01]);
                triangles.push([i10, i11, i01]);
            }
        }

        let mut cloth = Self {
            step_fn: Self::step,
            prev_positions: positions.clone(),
            velocities: vec![Vec3Fix::ZERO; n],
            positions,
            inv_masses: vec![inv_mass; n],
            triangles,
            edge_constraints: Vec::new(),
            bend_constraints: Vec::new(),
            pinned: Vec::new(),
            wind: Vec3Fix::ZERO,
            config: ClothConfig::default(),
            rest_tether: None,
            area: None,
            rest_positions: Vec::new(),
            pin_released: Vec::new(),
            sleep_enabled: false,
            sleeping: None,
            grabs: Vec::new(),
            last_dt: Fix128::ZERO,
            self_contact_stats: SelfContactStats::default(),
            last_self_contact_error: None,
            pin_moves: Vec::new(),
            contact_rest: Vec::new(),
            near_cache: NearCache::default(),
            crossing_grid: None,
            pin_frame_end: Vec::new(),
        };

        cloth.build_constraints();
        cloth.pin_frame_end = cloth.positions.clone();
        cloth
    }

    /// Build edge and bending constraints from triangle mesh
    /// A cloth over an arbitrary triangle mesh: `positions` are the rest shape (the edge
    /// lengths and dihedral angles are measured on them), every particle has `inv_mass`.
    /// Triangle indices must be below `positions.len()`.
    #[must_use]
    pub fn from_mesh(
        positions: Vec<Vec3Fix>,
        triangles: Vec<[usize; 3]>,
        inv_mass: Fix128,
    ) -> Self {
        let n = positions.len();
        let mut cloth = Self {
            step_fn: Self::step,
            prev_positions: positions.clone(),
            velocities: vec![Vec3Fix::ZERO; n],
            positions,
            inv_masses: vec![inv_mass; n],
            triangles,
            edge_constraints: Vec::new(),
            bend_constraints: Vec::new(),
            pinned: Vec::new(),
            wind: Vec3Fix::ZERO,
            config: ClothConfig::default(),
            rest_tether: None,
            area: None,
            rest_positions: Vec::new(),
            pin_released: Vec::new(),
            sleep_enabled: false,
            sleeping: None,
            grabs: Vec::new(),
            last_dt: Fix128::ZERO,
            self_contact_stats: SelfContactStats::default(),
            last_self_contact_error: None,
            pin_moves: Vec::new(),
            contact_rest: Vec::new(),
            near_cache: NearCache::default(),
            crossing_grid: None,
            pin_frame_end: Vec::new(),
        };
        cloth.build_constraints();
        cloth.pin_frame_end = cloth.positions.clone();
        cloth
    }

    /// Whether the exact sleep is on ([`set_sleep`]).
    ///
    /// [`set_sleep`]: Self::set_sleep
    #[must_use]
    pub fn sleep_enabled(&self) -> bool {
        self.sleep_enabled
    }

    /// The inverse masses [`pin`] replaced, `(particle, inverse mass)`, in pin order.
    ///
    /// [`pin`]: Self::pin
    #[must_use]
    pub fn pin_released(&self) -> &[(usize, Fix128)] {
        &self.pin_released
    }

    /// Set the inverse masses [`pin`] replaced (restore path).
    ///
    /// [`pin`]: Self::pin
    pub(crate) fn set_pin_released(&mut self, released: Vec<(usize, Fix128)>) {
        self.pin_released = released;
    }

    fn build_constraints(&mut self) {
        self.contact_rest.clone_from(&self.positions);
        // Edge constraints: collect unique edges from triangles
        let mut edge_set: Vec<(usize, usize)> = Vec::new();

        for tri in &self.triangles {
            let edges = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
            for (a, b) in edges {
                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                if !edge_set.contains(&(lo, hi)) {
                    edge_set.push((lo, hi));
                    let rest = (self.positions[a] - self.positions[b]).length();
                    self.edge_constraints.push(EdgeConstraint {
                        i0: a,
                        i1: b,
                        rest_length: rest,
                    });
                }
            }
        }

        // Bending constraints: find triangles sharing edges
        for i in 0..self.triangles.len() {
            for j in (i + 1)..self.triangles.len() {
                if let Some(bend) =
                    find_shared_edge(&self.triangles[i], &self.triangles[j], &self.positions)
                {
                    self.bend_constraints.push(bend);
                }
            }
        }
    }

    /// Number of particles
    #[inline(always)]
    #[must_use]
    pub fn particle_count(&self) -> usize {
        self.positions.len()
    }

    /// Pin a particle in place (its inverse mass becomes 0; [`unpin`] gives it back)
    ///
    /// [`unpin`]: Self::unpin
    pub fn pin(&mut self, idx: usize) {
        if !self.pinned.contains(&idx) {
            self.pin_released.push((idx, self.inv_masses[idx]));
            self.pinned.push(idx);
        }
        self.inv_masses[idx] = Fix128::ZERO;
    }

    /// Release a particle [`pin`] held: it leaves `pinned` and gets back the inverse mass it
    /// had when it was pinned. A particle that is not pinned is left as it is.
    ///
    /// [`pin`]: Self::pin
    pub fn unpin(&mut self, idx: usize) {
        let Some(k) = self.pinned.iter().position(|&i| i == idx) else {
            return;
        };
        self.pinned.remove(k);
        if let Some(r) = self.pin_released.iter().position(|&(i, _)| i == idx) {
            let (_, inv_mass) = self.pin_released.remove(r);
            self.inv_masses[idx] = inv_mass;
        }
    }

    /// Turn exact sleep on or off (off by default; turning it off forgets a sleep).
    ///
    /// With sleep on, a [`step`] that leaves the positions, previous positions and
    /// velocities unchanged bit for bit puts the cloth to sleep, and later `step` calls
    /// return at once while the cloth and `dt` are still exactly what that step saw. `step`
    /// depends only on those and on the masses, pins, wind, config, rest tether and rest
    /// shape, so the skipped steps are the identity: **sleep never changes a trajectory**,
    /// and a cloth woken by any change (a write to a public field, a config change, another
    /// `dt`) continues exactly as one that never slept. A tethered sheet reaches such a
    /// fixed point once its motion has decayed below the `Fix128` resolution (seconds, not
    /// frames). [`step_with_sdf`] never sleeps (its colliders are an input it cannot see
    /// change) and wakes the cloth.
    ///
    /// [`step`]: Self::step
    /// [`step_with_sdf`]: Self::step_with_sdf
    pub fn set_sleep(&mut self, enabled: bool) {
        self.sleep_enabled = enabled;
        if !enabled {
            self.sleeping = None;
        }
    }

    /// Whether the cloth is asleep: sleep is on, a `step` left this exact state unchanged,
    /// and nothing has changed since (the next `step` with the same `dt` is skipped).
    #[must_use]
    pub fn is_asleep(&self) -> bool {
        self.sleeping
            .as_ref()
            .is_some_and(|s| self.matches_snapshot(s, s.dt))
    }

    fn matches_snapshot(&self, s: &SleepSnapshot, dt: Fix128) -> bool {
        s.dt == dt
            && s.positions == self.positions
            && s.prev_positions == self.prev_positions
            && s.velocities == self.velocities
            && s.inv_masses == self.inv_masses
            && s.triangles == self.triangles
            && s.pinned == self.pinned
            && s.wind == self.wind
            && s.config == self.config
            && s.rest_tether == self.rest_tether
            && s.area == self.area
            && s.rest_positions == self.rest_positions
    }

    fn take_snapshot(&self, dt: Fix128) -> SleepSnapshot {
        SleepSnapshot {
            positions: self.positions.clone(),
            prev_positions: self.prev_positions.clone(),
            velocities: self.velocities.clone(),
            inv_masses: self.inv_masses.clone(),
            triangles: self.triangles.clone(),
            pinned: self.pinned.clone(),
            wind: self.wind,
            config: self.config,
            rest_tether: self.rest_tether,
            area: self.area.clone(),
            rest_positions: self.rest_positions.clone(),
            dt,
        }
    }

    /// Pin the top row (for curtain-like behavior)
    pub fn pin_top_row(&mut self, res_x: usize) {
        for i in 0..res_x {
            self.pin(i);
        }
    }

    /// Pull every particle toward its rest position with the spring-damper
    /// `F = stiffness·(rest − x) − damping·v` (a soft sheet springing back to its rest
    /// shape).
    ///
    /// `stiffness` is in N/m and `damping` in N·s/m, per particle; with particle mass `m`
    /// (`1 / inv_masses[i]`), angular frequency `ω = sqrt(k/m)` and damping ratio
    /// `ζ = c / (2 sqrt(k m))`. `ζ < 1` springs back through the rest position and
    /// oscillates, `ζ = 1` returns without overshoot. Each substep advances every free
    /// particle's `(x − rest, v)` by the exact solution of the damped oscillator over the
    /// substep (with gravity and wind as a constant acceleration), evaluated in `Fix128`
    /// (see `OscillatorStep`), so a particle without constraints follows the continuous
    /// law for any `substeps` and `iterations` — no numerical damping, no stability limit
    /// on `ω h`. The edge, bending and self-contact constraints then act as before, and add
    /// what they moved the particle by to its velocity. Pinned particles (`inv_mass = 0`)
    /// are not affected.
    ///
    /// The rest positions are the current positions unless [`set_rest_positions`] was
    /// called before. Negative values are treated as 0; `stiffness = damping = 0` is
    /// equivalent to no tether. `config.damping` is applied on top (set it to 1 for the
    /// pure law).
    ///
    /// [`set_rest_positions`]: Self::set_rest_positions
    pub fn set_rest_tether(&mut self, stiffness: Fix128, damping: Fix128) {
        if self.rest_positions.len() != self.positions.len() {
            self.rest_positions = self.positions.clone();
        }
        let clamp = |x: Fix128| if x.is_negative() { Fix128::ZERO } else { x };
        self.rest_tether = Some(RestTether {
            stiffness: clamp(stiffness),
            damping: clamp(damping),
        });
    }

    /// Set the rest positions the tether pulls toward (one per particle). Does not enable
    /// the tether by itself.
    ///
    /// # Errors
    ///
    /// [`RestPositionsMismatch`] if `rest.len()` is not the particle count; the rest
    /// positions are then left unchanged.
    pub fn set_rest_positions(&mut self, rest: &[Vec3Fix]) -> Result<(), RestPositionsMismatch> {
        if rest.len() != self.positions.len() {
            return Err(RestPositionsMismatch {
                expected: self.positions.len(),
                got: rest.len(),
            });
        }
        self.rest_positions.clear();
        self.rest_positions.extend_from_slice(rest);
        Ok(())
    }

    /// Turn the rest tether off (the rest positions are kept).
    pub fn clear_rest_tether(&mut self) {
        self.rest_tether = None;
    }

    /// `(stiffness, damping)` of the rest tether, if enabled.
    #[must_use]
    pub fn rest_tether(&self) -> Option<(Fix128, Fix128)> {
        self.rest_tether.map(|t| (t.stiffness, t.damping))
    }

    /// Rest positions the tether pulls toward (empty until set or enabled).
    #[must_use]
    pub fn rest_positions(&self) -> &[Vec3Fix] {
        &self.rest_positions
    }

    /// Turn on the triangle area constraint: every triangle keeps its rest area
    /// `A₀`, `C = A − A₀` with `A = |(x₁ − x₀) × (x₂ − x₀)| / 2`, solved with the stretch
    /// and bending constraints inside every iteration (so what it moves a particle by
    /// enters the particle's velocity like every other constraint). `compliance` is in
    /// m²/N (0 = the area is kept exactly at convergence; negative values are treated as
    /// 0). The rest areas are those of the rest positions when they are set (one per
    /// particle, [`set_rest_positions`] or the tether), else of the current positions.
    /// A sheet that keeps each triangle's area is incompressible in its plane: pulled to
    /// `L` it narrows to `W₀·L₀/L` (in-plane Poisson ratio 1).
    ///
    /// [`set_rest_positions`]: Self::set_rest_positions
    pub fn set_area_constraint(&mut self, compliance: Fix128) {
        let shape = if self.rest_positions.len() == self.positions.len() {
            &self.rest_positions
        } else {
            &self.positions
        };
        let rest_areas = self
            .triangles
            .iter()
            .map(|&[a, b, c]| triangle_area(shape[a], shape[b], shape[c]))
            .collect();
        self.area = Some(AreaConstraint {
            compliance: if compliance.is_negative() {
                Fix128::ZERO
            } else {
                compliance
            },
            rest_areas,
        });
    }

    /// Install a triangle area constraint with the exact rest areas a world snapshot
    /// carried (one per triangle, compliance not negative); `Err` leaves the cloth as it was.
    pub(crate) fn restore_area_constraint(
        &mut self,
        compliance: Fix128,
        rest_areas: Vec<Fix128>,
    ) -> Result<(), ()> {
        if rest_areas.len() != self.triangles.len() || compliance.is_negative() {
            return Err(());
        }
        self.area = Some(AreaConstraint {
            compliance,
            rest_areas,
        });
        Ok(())
    }

    /// Turn the triangle area constraint off.
    pub fn clear_area_constraint(&mut self) {
        self.area = None;
    }

    /// The compliance of the triangle area constraint, if enabled.
    #[must_use]
    pub fn area_constraint(&self) -> Option<Fix128> {
        self.area.as_ref().map(|a| a.compliance)
    }

    /// The sum of the triangles' areas at the current positions.
    #[must_use]
    pub fn total_area(&self) -> Fix128 {
        self.triangles.iter().fold(Fix128::ZERO, |sum, &[a, b, c]| {
            sum + triangle_area(self.positions[a], self.positions[b], self.positions[c])
        })
    }

    /// Step through the step this cloth was made with (the world's cloth step uses it)
    pub(crate) fn step_by_its_own(&mut self, dt: Fix128) {
        let step = self.step_fn;
        step(self, dt);
    }

    /// Step cloth simulation
    #[inline(always)]
    pub fn step(&mut self, dt: Fix128) {
        self.place_grabs();
        if !self.sleep_enabled {
            self.step_awake(dt, &mut []);
            self.record_grabs(dt);
            return;
        }
        if let Some(s) = &self.sleeping {
            if self.matches_snapshot(s, dt) {
                self.record_grabs(dt);
                return;
            }
        }
        let before = self.take_snapshot(dt);
        self.step_awake(dt, &mut []);
        let unchanged = before.positions == self.positions
            && before.prev_positions == self.prev_positions
            && before.velocities == self.velocities;
        self.sleeping = unchanged.then_some(before);
        self.record_grabs(dt);
    }

    /// One step of width `dt` with contact against `spheres` solved inside the
    /// iterations (the resident cloth's contact with the world's bodies, see
    /// [`ContactSphere`]). With no sphere this is [`Self::step`] bit for bit; with
    /// spheres the sleep shortcut is not taken (a body may arrive at a still cloth).
    pub(crate) fn step_with_spheres(&mut self, dt: Fix128, spheres: &mut [ContactSphere]) {
        if spheres.is_empty() {
            self.step(dt);
            return;
        }
        self.place_grabs();
        self.sleeping = None;
        self.step_awake(dt, spheres);
        self.record_grabs(dt);
    }

    fn step_awake(&mut self, dt: Fix128, spheres: &mut [ContactSphere]) {
        self.last_self_contact_error = None;
        let paths = self.take_pin_paths();
        let frame_start = self.snapshot_for_self_contact();
        #[cfg(all(test, feature = "std"))]
        subframe_probe::clear();
        let substeps = self.config.substeps;
        let substep_dt = dt / Fix128::from_int(substeps as i64);
        self.place_pins_on_paths(&paths);
        for _ in 0..substeps {
            self.substep(substep_dt, spheres);
            #[cfg(all(test, feature = "std"))]
            subframe_probe::push(&self.positions);
        }
        if let Some(start) = frame_start {
            self.resolve_self_contact_over_frame(&start, dt);
        }
        self.finish_pin_paths();
        self.apply_frame_damping(dt);
    }

    /// Start of a step: every pinned particle found away from where the last step left it
    /// ([`Self::pin_frame_end`]) was written there between steps. It is put back at its
    /// last-step end for the frame-start pose and returned as a path to that written target;
    /// [`Self::place_pins_on_paths`] holds it at the target for the whole solve, and the
    /// path is used only by the frame's continuous self-contact test. Its previous position
    /// and its velocity are not touched: a pinned particle's velocity is its writer's (the
    /// sweep never sets it, and no `(target − start)/dt` is formed), and the frame damping acts
    /// on it as on a frame without a written pin.
    /// A free particle found elsewhere is left where it was written (an unswept jump) and
    /// counted in [`SelfContactStats::raw_free_jumps`].
    fn take_pin_paths(&mut self) -> Vec<PinPath> {
        // the step does not read the targets yet: every write of a pinned particle is swept
        self.pin_moves.clear();
        let n = self.particle_count();
        if self.pin_frame_end.len() != n {
            self.pin_frame_end = self.positions.clone();
            return Vec::new();
        }
        let mut paths = Vec::new();
        for i in 0..n {
            let (at, end) = (self.positions[i], self.pin_frame_end[i]);
            if at == end {
                continue;
            }
            if self.inv_masses[i].is_zero() {
                paths.push(PinPath {
                    particle: i,
                    target: at,
                });
                self.positions[i] = end;
            } else {
                self.self_contact_stats.raw_free_jumps += 1;
            }
        }
        paths
    }

    /// Put each path's particle back at its target before the substeps, where it stays for the
    /// solve as on a tree without the sweep (with self-contact off the step is then that
    /// tree's step, bit for bit). Its previous position is not touched.
    fn place_pins_on_paths(&mut self, paths: &[PinPath]) {
        for p in paths {
            self.positions[p.particle] = p.target;
        }
    }

    /// End of a step: every particle's end position is recorded (the frame damping moves
    /// none).
    fn finish_pin_paths(&mut self) {
        self.pin_frame_end.clone_from(&self.positions);
    }

    /// Move pinned particle `i` to `to` within the next step: the step sweeps it on the straight
    /// path from where the last step left it to `to` (the frame's continuous self-contact test
    /// sees the motion) and holds it at `to` for the solve. Its previous position and its
    /// velocity are not touched (a pinned particle's velocity is the caller's). A later call
    /// for the same particle before the step replaces the target. On `Err` nothing is
    /// written.
    ///
    /// # Errors
    /// [`PinMoveError::OutOfRange`] when `i` is not a particle, [`PinMoveError::NotPinned`]
    /// when its inverse mass is not 0.
    pub fn move_pin(&mut self, i: usize, to: Vec3Fix) -> Result<(), PinMoveError> {
        let count = self.particle_count();
        if i >= count {
            return Err(PinMoveError::OutOfRange { index: i, count });
        }
        if !self.inv_masses[i].is_zero() {
            return Err(PinMoveError::NotPinned { index: i });
        }
        // the constructors record the last step's end; it is missing only when `positions`
        // was replaced by one of another length, and is then taken as the pose before this
        // move, as `teleport_pins` does (`take_pin_paths` takes the pose after a raw write)
        if self.pin_frame_end.len() != count {
            self.pin_frame_end = self.positions.clone();
        }
        self.positions[i] = to;
        match self.pin_moves.binary_search_by_key(&i, |&(k, _)| k) {
            Ok(at) => self.pin_moves[at].1 = to,
            Err(at) => self.pin_moves.insert(at, (i, to)),
        }
        Ok(())
    }

    /// The targets given to [`Self::move_pin`] since the last step (particle, target),
    /// ascending by particle.
    #[must_use]
    pub fn pin_moves(&self) -> &[(usize, Vec3Fix)] {
        &self.pin_moves
    }

    /// Drop the recorded [`Self::move_pin`] target of particle `i` (a write that is not that
    /// target replaced it).
    fn forget_pin_move(&mut self, i: usize) {
        if let Ok(at) = self.pin_moves.binary_search_by_key(&i, |&(k, _)| k) {
            self.pin_moves.remove(at);
        }
    }

    /// Move pinned particles to new positions without a swept path: the next step starts
    /// them there (no continuous test sees the jump). Counted in
    /// [`SelfContactStats::pin_teleports`]. A direct write to `positions` is swept instead.
    pub fn teleport_pins(&mut self, moves: &[(usize, Vec3Fix)]) {
        if self.pin_frame_end.len() != self.particle_count() {
            self.pin_frame_end = self.positions.clone();
        }
        for &(i, at) in moves {
            self.positions[i] = at;
            self.prev_positions[i] = at;
            self.pin_frame_end[i] = at;
            self.forget_pin_move(i);
        }
        self.self_contact_stats.pin_teleports += 1;
    }

    /// Put every particle exactly at its rest position with zero velocity, as a reset: the
    /// next step starts there (no path is swept to it) and nothing is left pending. A
    /// pinned particle is moved to its rest position too and stays pinned there (its
    /// inverse mass is unchanged). Each particle written is counted in
    /// [`SelfContactStats::settle_writes`]. Returns `false`, writing nothing, when the
    /// cloth has no rest shape of one position per particle.
    #[must_use]
    pub fn settle_to_rest(&mut self) -> bool {
        let n = self.particle_count();
        if self.rest_positions.len() != n
            || self.prev_positions.len() != n
            || self.velocities.len() != n
        {
            return false;
        }
        self.positions.clone_from(&self.rest_positions);
        self.prev_positions.clone_from(&self.rest_positions);
        self.velocities.iter_mut().for_each(|v| *v = Vec3Fix::ZERO);
        self.pin_frame_end.clone_from(&self.rest_positions);
        self.pin_moves.clear();
        self.self_contact_stats.settle_writes += n as u64;
        true
    }

    /// The particles written between steps: index and the end of the last step, for each
    /// particle whose position differs from [`Self::pin_frame_end`] (in index order). Empty
    /// right after a step. Saved with the state so a restored cloth sweeps the same paths.
    pub(crate) fn pending_writes(&self) -> Vec<(usize, Vec3Fix)> {
        if self.pin_frame_end.len() != self.particle_count() {
            return Vec::new();
        }
        (0..self.particle_count())
            .filter(|&i| self.positions[i] != self.pin_frame_end[i])
            .map(|i| (i, self.pin_frame_end[i]))
            .collect()
    }

    /// Set [`Self::pin_frame_end`] from a saved state: the current positions, except the
    /// listed particles, which were written between steps and ended the last step at the
    /// given point. Every index must be in range (the readers check it).
    pub(crate) fn restore_pending_writes(&mut self, pending: &[(usize, Vec3Fix)]) {
        self.pin_frame_end = self.positions.clone();
        for &(i, end) in pending {
            self.pin_frame_end[i] = end;
        }
    }

    /// Set the [`Self::move_pin`] record from a saved state (indices in range and ascending,
    /// as the readers check).
    pub(crate) fn restore_pin_moves(&mut self, moves: Vec<(usize, Vec3Fix)>) {
        self.pin_moves = moves;
    }

    /// Step with SDF collision
    #[cfg(feature = "std")]
    #[inline(always)]
    pub fn step_with_sdf(&mut self, dt: Fix128, sdf_colliders: &[SdfCollider]) {
        self.place_grabs();
        self.sleeping = None;
        self.last_self_contact_error = None;
        let paths = self.take_pin_paths();
        let frame_start = self.snapshot_for_self_contact();
        let substeps = self.config.substeps;
        let substep_dt = dt / Fix128::from_int(substeps as i64);
        self.place_pins_on_paths(&paths);
        for _ in 0..substeps {
            self.substep(substep_dt, &mut []);
            self.resolve_sdf_collisions(sdf_colliders);
        }
        if let Some(start) = frame_start {
            self.resolve_self_contact_over_frame(&start, dt);
        }
        self.finish_pin_paths();
        self.apply_frame_damping(dt);
        self.record_grabs(dt);
    }

    /// Frame-start positions, kept only when self-contact is enabled.
    ///
    /// `None` (rather than an unconditional clone) so that `self_collision = false`
    /// allocates nothing and stays bit-identical to the pre-1.4.x behaviour.
    fn snapshot_for_self_contact(&self) -> Option<Vec<Vec3Fix>> {
        if self.config.self_collision && !self.config.self_collision_distance.is_zero() {
            Some(self.positions.clone())
        } else {
            None
        }
    }

    /// `config.damping` once per frame (velocity retention per `step()` call).
    ///
    /// 1.2.0: applied per substep before, which made the terminal velocity
    /// depend on `substeps` (`g·h·d/(1−d)`, `h = dt/substeps`) — the same
    /// defect as the rigid-body solver's frame damping fix.
    fn apply_frame_damping(&mut self, dt: Fix128) {
        let d = damping_over(self.config.damping, dt);
        for v in &mut self.velocities {
            *v = *v * d;
        }
    }

    /// Single substep
    #[inline(always)]
    fn substep(&mut self, dt: Fix128, spheres: &mut [ContactSphere]) {
        let n = self.particle_count();
        // positions at the step start: the side of each face a sphere starts on
        let start = if spheres.is_empty() {
            Vec::new()
        } else {
            self.positions.clone()
        };

        // 1. Predict positions (with the rest tether: the exact damped-oscillator step,
        //    which also returns the predicted positions for the velocity update)
        let tether = self
            .rest_tether
            .filter(|t| !(t.stiffness.is_zero() && t.damping.is_zero()));
        let predicted = match tether {
            Some(t) => self.predict_with_rest_tether(t, dt),
            None => {
                for i in 0..n {
                    if self.inv_masses[i].is_zero() {
                        continue;
                    }
                    self.prev_positions[i] = self.positions[i];

                    // Gravity + wind
                    let wind_force = self.compute_wind_force(i);
                    self.velocities[i] = self.velocities[i]
                        + (self.config.gravity + wind_force * self.inv_masses[i]) * dt;
                    self.positions[i] = self.positions[i] + self.velocities[i] * dt;
                }
                Vec::new()
            }
        };

        // 2. Solve constraints
        //
        // Self-contact candidates are collected once here rather than once per
        // iteration: the AABB margin (2·thickness) covers how far the iterations can
        // move a particle, and the collection is the O(V·T) part.
        let margin = self.config.self_collision_distance.double();
        let (candidates, edge_candidates) = if self.config.self_collision {
            let mut vf = self.collect_vertex_face_candidates(margin);
            let mut ee = self.collect_edge_edge_candidates(margin);
            self.drop_rest_near_pairs(self.config.self_collision_distance, &mut vf, &mut ee);
            (vf, ee)
        } else {
            (Vec::new(), Vec::new())
        };
        let sphere_candidates = self.collect_sphere_candidates(&start, spheres);
        let mut normal_lambda = vec![Fix128::ZERO; sphere_candidates.len()];
        let mut tangential_lambda = vec![Fix128::ZERO; sphere_candidates.len()];
        for _ in 0..self.config.iterations {
            self.solve_edge_constraints(dt);
            self.solve_bend_constraints(dt);
            self.solve_area_constraints(dt);
            if self.config.self_collision {
                self.solve_self_collision(&candidates, &edge_candidates);
            }
            self.solve_sphere_contacts(
                &sphere_candidates,
                spheres,
                &start,
                &mut normal_lambda,
                &mut tangential_lambda,
            );
        }

        // 3. Update velocities
        let inv_dt = Fix128::ONE / dt;
        if predicted.is_empty() {
            for i in 0..n {
                if self.inv_masses[i].is_zero() {
                    continue;
                }
                self.velocities[i] = (self.positions[i] - self.prev_positions[i]) * inv_dt;
            }
        } else {
            // The exact step left the oscillator's velocity in `velocities`; the
            // constraints add what they moved the particle by (for the plain symplectic
            // Euler prediction this is the same as `(x − x_prev) / h`).
            for (i, x_pred) in predicted.iter().enumerate() {
                if self.inv_masses[i].is_zero() {
                    continue;
                }
                self.velocities[i] = self.velocities[i] + (self.positions[i] - *x_pred) * inv_dt;
            }
        }
    }

    /// Predict step with the rest tether: every free particle's error `e = x − rest` and
    /// velocity `v` advance by the exact solution of `ë = −ω² e − γ ė + a` over `h`
    /// (`ω² = k w`, `γ = c w`, `a` = gravity + wind · w, constant over the substep).
    /// Returns the predicted positions; `velocities` holds the oscillator's velocity.
    fn predict_with_rest_tether(&mut self, tether: RestTether, h: Fix128) -> Vec<Vec3Fix> {
        let n = self.particle_count();
        let mut predicted = Vec::with_capacity(n);
        // The coefficients depend only on the inverse mass; a cloth usually has one.
        let mut cache: Option<(Fix128, OscillatorStep)> = None;
        for i in 0..n {
            let w = self.inv_masses[i];
            let x = self.positions[i];
            if w.is_zero() {
                predicted.push(x);
                continue;
            }
            let step = match cache {
                Some((cw, s)) if cw == w => s,
                _ => {
                    let s = OscillatorStep::new(tether.stiffness * w, tether.damping * w, h);
                    cache = Some((w, s));
                    s
                }
            };
            self.prev_positions[i] = x;
            let accel = self.config.gravity + self.compute_wind_force(i) * w;
            let rest = self.rest_positions[i];
            let e0 = x - rest;
            let v0 = self.velocities[i];
            let x1 = rest + e0 * step.pos_e + v0 * step.pos_v + accel * step.pos_a;
            let v1 = e0 * step.vel_e + v0 * step.vel_v + accel * step.vel_a;
            self.positions[i] = x1;
            self.velocities[i] = v1;
            predicted.push(x1);
        }
        predicted
    }

    /// Compute approximate wind force on a particle
    #[inline(always)]
    const fn compute_wind_force(&self, _particle_idx: usize) -> Vec3Fix {
        // LIMITATION(COV-SOFT-071): Simplified: uniform wind force
        // Simplified: uniform wind force
        self.wind
    }

    /// Solve edge (stretch) constraints
    #[inline(always)]
    fn solve_edge_constraints(&mut self, dt: Fix128) {
        let compliance = self.config.stretch_compliance / (dt * dt);

        for c_idx in 0..self.edge_constraints.len() {
            let c = self.edge_constraints[c_idx];
            let p0 = self.positions[c.i0];
            let p1 = self.positions[c.i1];
            let w0 = self.inv_masses[c.i0];
            let w1 = self.inv_masses[c.i1];

            let w_sum = w0 + w1 + compliance;
            if w_sum.is_zero() {
                continue;
            }

            let delta = p1 - p0;
            let dist = delta.length();
            if dist.is_zero() {
                continue;
            }

            let error = dist - c.rest_length;
            let lambda = error / w_sum;
            let inv_dist = Fix128::ONE / dist;
            let correction = delta * inv_dist * lambda;

            if !w0.is_zero() {
                self.positions[c.i0] = self.positions[c.i0] + correction * w0;
            }
            if !w1.is_zero() {
                self.positions[c.i1] = self.positions[c.i1] - correction * w1;
            }
        }
    }

    /// Solve the triangle area constraints ([`Self::set_area_constraint`]), if enabled.
    ///
    /// With `n = (x₁ − x₀) × (x₂ − x₀)` and `n̂ = n / |n|`, `A = |n| / 2` and
    /// `∇₁A = (x₂ − x₀) × n̂ / 2`, `∇₂A = n̂ × (x₁ − x₀) / 2`, `∇₀A = −∇₁A − ∇₂A`; the
    /// correction is `Δxᵢ = −wᵢ (A − A₀) / (Σ wⱼ |∇ⱼA|² + α / h²) · ∇ᵢA`, the same form
    /// as the stretch constraint. The gradients sum to zero, so with equal masses the
    /// correction moves no momentum. A degenerate triangle (`|n| = 0`) has no direction
    /// and is skipped.
    fn solve_area_constraints(&mut self, dt: Fix128) {
        let Some(area) = self.area.take() else {
            return;
        };
        let alpha = area.compliance / (dt * dt);
        for (t, &rest) in self.triangles.iter().zip(&area.rest_areas) {
            let [i0, i1, i2] = *t;
            let (p0, p1, p2) = (self.positions[i0], self.positions[i1], self.positions[i2]);
            let (w0, w1, w2) = (
                self.inv_masses[i0],
                self.inv_masses[i1],
                self.inv_masses[i2],
            );
            let e1 = p1 - p0;
            let e2 = p2 - p0;
            let n = e1.cross(e2);
            let len = n.length();
            if len.is_zero() {
                continue;
            }
            // n̂ / 2
            let half_n_hat = n * (Fix128::ONE / len).half();
            let g1 = e2.cross(half_n_hat);
            let g2 = half_n_hat.cross(e1);
            let g0 = -(g1 + g2);
            let denom = w0 * g0.dot(g0) + w1 * g1.dot(g1) + w2 * g2.dot(g2) + alpha;
            if denom.is_zero() {
                continue;
            }
            let lambda = (len.half() - rest) / denom;
            if !w0.is_zero() {
                self.positions[i0] = self.positions[i0] - g0 * (w0 * lambda);
            }
            if !w1.is_zero() {
                self.positions[i1] = self.positions[i1] - g1 * (w1 * lambda);
            }
            if !w2.is_zero() {
                self.positions[i2] = self.positions[i2] - g2 * (w2 * lambda);
            }
        }
        self.area = Some(area);
    }

    /// Solve bending constraints (dihedral angle).
    ///
    /// Standard position-based dihedral constraint (Müller et al. 2007,
    /// "Position Based Dynamics", Appendix A): with the shared edge `p0 p1`
    /// and the opposite vertices `p2 p3`,
    ///
    /// ```text
    /// n1 = normalize((p1-p0) × (p2-p0)),  n2 = normalize((p1-p0) × (p3-p0)),
    /// d  = n1·n2,  C = atan2(|n1×n2|, d) - φ0
    /// ```
    ///
    /// and the four gradients `q_i` of Appendix A. The correction is
    /// `Δp_i = -w_i · sin(angle) · C / (Σ w_j |q_j|² + α/dt²) · q_i`, so a
    /// flat rest configuration (`d = -1`, `sin = 0`) produces **no** correction
    /// and cannot pump energy.
    ///
    /// Before 1.1.1 this used the simplified `cos(angle) - cos(φ0)` push along
    /// the face normals. With the correct `atan2` (fixed in 1.1.1) the flat rest
    /// angle is exactly `π`, so that error term became `1 + cos(angle) ≥ 0` —
    /// sign-blind — and the cloth accumulated energy until it flew upward.
    #[inline(always)]
    fn solve_bend_constraints(&mut self, dt: Fix128) {
        self.solve_bend(dt, true);
    }

    /// The bending pass, with or without the fold branch (`fold_branch = false` is the formula
    /// alone, kept for the tests that compare the two)
    fn solve_bend(&mut self, dt: Fix128, fold_branch: bool) {
        let compliance = self.config.bend_compliance / (dt * dt);

        for c_idx in 0..self.bend_constraints.len() {
            let c = self.bend_constraints[c_idx];
            let p0 = self.positions[c.i0];
            // Translate so that p0 is the origin (Appendix A convention p1 = 0)
            let p1 = self.positions[c.i1] - p0;
            let p2 = self.positions[c.i2] - p0;
            let p3 = self.positions[c.i3] - p0;

            let c12 = p1.cross(p2);
            let c13 = p1.cross(p3);
            let len12 = c12.length();
            let len13 = c13.length();
            if len12.is_zero() || len13.is_zero() {
                continue;
            }
            let inv12 = Fix128::ONE / len12;
            let inv13 = Fix128::ONE / len13;
            let n1 = c12 * inv12;
            let n2 = c13 * inv13;

            let d = n1.dot(n2);
            let sin_angle = n1.cross(n2).length();
            let angle = Fix128::atan2(sin_angle, d);
            let error = angle - c.rest_angle;

            // Gradients (Appendix A, with p1 := our p1 (edge end), p3 := p2, p4 := p3)
            let q2 = (p1.cross(n2) + (n1.cross(p1)) * d) * inv12;
            let q3 = (p1.cross(n1) + (n2.cross(p1)) * d) * inv13;
            let q1 = (p2.cross(n2) + (n1.cross(p2)) * d) * (-inv12)
                + (p3.cross(n1) + (n2.cross(p3)) * d) * (-inv13);
            let q0 = -(q1 + q2 + q3);

            let w0 = self.inv_masses[c.i0];
            let w1 = self.inv_masses[c.i1];
            let w2 = self.inv_masses[c.i2];
            let w3 = self.inv_masses[c.i3];
            let denom = w0 * q0.length_squared()
                + w1 * q1.length_squared()
                + w2 * q2.length_squared()
                + w3 * q3.length_squared()
                + compliance;
            if denom.is_zero() {
                continue;
            }

            // s = sin(angle) · C / denom (sqrt(1 - d²) == |n1 × n2|)
            let scale = sin_angle * error / denom;
            let deltas = [
                q0 * (w0 * scale),
                q1 * (w1 * scale),
                q2 * (w2 * scale),
                q3 * (w3 * scale),
            ];
            // The fold branch: the gradient of the unsigned angle vanishes at the fold (as at
            // flat), so near a hinge folded onto itself the correction rounds to nothing and a
            // sheet that stays in its plane keeps the fold. Where the hinge is folded past a right
            // angle (d > 0), away from its rest angle, and every correction rounded to zero, it is
            // solved with the face-normal gradients instead, which are defined through the fold.
            if fold_branch
                && d > Fix128::ZERO
                && !error.is_zero()
                && deltas.iter().all(|v| *v == Vec3Fix::ZERO)
            {
                self.solve_hinge_face_normal(c, compliance);
                continue;
            }
            if scale.is_zero() {
                continue;
            }

            if !w0.is_zero() {
                self.positions[c.i0] = self.positions[c.i0] - deltas[0];
            }
            if !w1.is_zero() {
                self.positions[c.i1] = self.positions[c.i1] - deltas[1];
            }
            if !w2.is_zero() {
                self.positions[c.i2] = self.positions[c.i2] - deltas[2];
            }
            if !w3.is_zero() {
                self.positions[c.i3] = self.positions[c.i3] - deltas[3];
            }
        }
    }

    /// One hinge by the signed angle between the face normals and the face-normal gradients
    /// (Bridson et al. 2003), which are defined from flat through folded onto itself. Edge
    /// `(x3, x4) = (i0, i1)`, opposite vertices `x1 = i2`, `x2 = i3`, `E = x4 − x3`,
    /// `N1 = (x1 − x3) × (x1 − x4)`, `N2 = (x2 − x4) × (x2 − x3)`,
    /// `θ = atan2((N̂1 × N̂2) · Ê, N̂1 · N̂2)`, `C = θ − θ_rest` wrapped to `(−π, π]`, and
    /// `Δx_i = −w_i C / (Σ w_j |u_j|² + α / dt²) · u_i` with `u1 = |E| N1 / |N1|²`,
    /// `u2 = |E| N2 / |N2|²`, `u3 = ((x1 − x4)·E / |E|) N1 / |N1|² + ((x2 − x4)·E / |E|) N2 / |N2|²`,
    /// `u4 = −((x1 − x3)·E / |E|) N1 / |N1|² − ((x2 − x3)·E / |E|) N2 / |N2|²` (`u_i = ∂θ / ∂x_i`).
    fn solve_hinge_face_normal(&mut self, c: BendConstraint, compliance: Fix128) {
        let (x3, x4) = (self.positions[c.i0], self.positions[c.i1]);
        let (x1, x2) = (self.positions[c.i2], self.positions[c.i3]);
        let Some((theta, [u1, u2, u3, u4])) = hinge_signed_angle(x1, x2, x3, x4) else {
            return;
        };
        let mut err = theta - c.rest_signed;
        let two_pi = Fix128::PI + Fix128::PI;
        if err > Fix128::PI {
            err = err - two_pi;
        } else if err <= -Fix128::PI {
            err = err + two_pi;
        }
        if err.is_zero() {
            return;
        }
        let (w1, w2, w3, w4) = (
            self.inv_masses[c.i2],
            self.inv_masses[c.i3],
            self.inv_masses[c.i0],
            self.inv_masses[c.i1],
        );
        let denom = w1 * u1.length_squared()
            + w2 * u2.length_squared()
            + w3 * u3.length_squared()
            + w4 * u4.length_squared()
            + compliance;
        if denom.is_zero() {
            return;
        }
        let lambda = -err / denom;
        self.positions[c.i2] = self.positions[c.i2] + u1 * (w1 * lambda);
        self.positions[c.i3] = self.positions[c.i3] + u2 * (w2 * lambda);
        self.positions[c.i0] = self.positions[c.i0] + u3 * (w3 * lambda);
        self.positions[c.i1] = self.positions[c.i1] + u4 * (w4 * lambda);
    }

    /// Candidate (vertex, triangle) pairs for vertex-face self-contact.
    ///
    /// Built **once per substep** (not once per solver iteration) from the predicted
    /// positions: the iterations only move particles by the constraint residual, so an
    /// AABB inflated by `margin` covers the whole iteration sweep. A pair is kept when
    /// the vertex lies inside the triangle's AABB grown by `margin` on every axis.
    ///
    /// Excluded: vertices incident to the triangle (they are handled by the stretch and
    /// bending constraints), and pairs in which all four participants are pinned
    /// (`inv_mass == 0`), which can produce no correction.
    ///
    /// ⚠️ **Pinned vertices are kept as collision participants.** They cannot move, but a
    /// kinematically driven vertex sweeping into a free triangle must still push that
    /// triangle away; dropping them was the reason the old particle-particle pass never
    /// saw the driven boundary of a crumpling sheet.
    fn collect_vertex_face_candidates(&self, margin: Fix128) -> Vec<(u32, u32)> {
        let n = self.particle_count();
        let mut out: Vec<(u32, u32)> = Vec::new();
        for (ti, tri) in self.triangles.iter().enumerate() {
            let (a, b, c) = (
                self.positions[tri[0]],
                self.positions[tri[1]],
                self.positions[tri[2]],
            );
            let tri_box = padded_bounds(&[a, b, c], margin);
            for i in 0..n {
                if i == tri[0] || i == tri[1] || i == tri[2] {
                    continue;
                }
                if self.all_pinned(&[tri[0], tri[1], tri[2], i]) {
                    continue; // nothing in this pair can move
                }
                let p = self.positions[i];
                if boxes_disjoint(tri_box, (p, p)) {
                    continue;
                }
                out.push((i as u32, ti as u32));
            }
        }
        out
    }

    /// Unique undirected mesh edges, as sorted `[lo, hi]` vertex pairs.
    ///
    /// Rebuilt from `triangles` rather than read off `edge_constraints`, because the two
    /// are not the same set in practice: a caller (or a test) may clear the stretch
    /// constraints to look at collision in isolation, and collision topology must not
    /// disappear with them. The result is sorted, so the pair enumeration below is a
    /// function of the mesh alone and not of triangle insertion order.
    fn mesh_edges(&self) -> Vec<[u32; 2]> {
        let mut edges: Vec<[u32; 2]> = Vec::with_capacity(self.triangles.len() * 3);
        for tri in &self.triangles {
            for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                edges.push([lo as u32, hi as u32]);
            }
        }
        edges.sort_unstable();
        edges.dedup();
        edges
    }

    /// Edge pairs whose `margin`-expanded AABBs overlap, as `[i0, i1, j0, j1]`.
    ///
    /// Two exclusions, both load-bearing:
    ///
    /// - ⚠️ **Edges that share a vertex are dropped.** Their closest distance is zero by
    ///   construction, so every one of them would report a contact at every iteration and
    ///   the pass would do nothing but fight the stretch constraints
    ///   (`edge_edge_candidates_never_pair_two_edges_that_share_a_vertex` pins this; the
    ///   mutation that removes it moves the vertices of a scene whose closed form says
    ///   they must not move).
    /// - Pairs in which all four participants are pinned, which can produce no correction.
    ///
    /// Collinear and parallel pairs are *not* excluded here — they are rejected inside
    /// `closest_points_on_segments`, which is where "no isolated closest pair" is decided.
    /// A flat grid's row-mates are exactly that case, which is why this pass does not fire
    /// on an undeformed sheet.
    fn collect_edge_edge_candidates(&self, margin: Fix128) -> Vec<[u32; 4]> {
        let edges: Vec<([usize; 2], _)> = self
            .mesh_edges()
            .iter()
            .map(|&[a, b]| {
                let ends = [self.positions[a as usize], self.positions[b as usize]];
                let boxes = (
                    padded_bounds(&ends, margin),
                    padded_bounds(&ends, Fix128::ZERO),
                );
                ([a as usize, b as usize], boxes)
            })
            .collect();
        let mut out: Vec<[u32; 4]> = Vec::new();
        self.for_each_movable_edge_pair(
            &edges,
            |([a0, a1], (padded, _)), ([b0, b1], (_, tight))| {
                if !boxes_disjoint(padded, tight) {
                    out.push([a0 as u32, a1 as u32, b0 as u32, b1 as u32]);
                }
            },
        );
        out
    }

    /// Whether every particle in `idx` is pinned (`inv_mass == 0`): a contact made only
    /// of pinned particles can produce no correction, so the broad phases skip it.
    fn all_pinned(&self, idx: &[usize]) -> bool {
        idx.iter().all(|&i| self.inv_masses[i].is_zero())
    }

    /// Calls `f` for every unordered pair of distinct entries of `edges` that can need an
    /// edge-edge correction, first entry ascending and then second, each entry carrying
    /// the caller's per-edge data (its bounding boxes).
    ///
    /// Skipped: edges that share a vertex (their distance is 0 by construction, and the
    /// pass would do nothing but fight the stretch constraints) and pairs whose four
    /// particles are all pinned. The enumeration walks `split_first` rather than index
    /// ranges, so there is no index arithmetic to get wrong.
    fn for_each_movable_edge_pair<B: Copy>(
        &self,
        edges: &[([usize; 2], B)],
        mut f: impl FnMut(([usize; 2], B), ([usize; 2], B)),
    ) {
        let mut rest = edges;
        while let Some((&first, tail)) = rest.split_first() {
            rest = tail;
            let [a0, a1] = first.0;
            for &second in tail {
                let [b0, b1] = second.0;
                if a0 == b0 || a0 == b1 || a1 == b0 || a1 == b1 {
                    continue; // shares a vertex: distance is 0 by construction
                }
                if self.all_pinned(&[a0, a1, b0, b1]) {
                    continue; // nothing in this pair can move
                }
                f(first, second);
            }
        }
    }

    /// Edge pairs whose **swept** AABBs overlap over the frame `start → positions`.
    ///
    /// The box of an edge covers both of its endpoints at both ends of the frame, so a pair
    /// that passes through each other somewhere inside the frame is always in the result —
    /// which is the property the frame repair needs, and the reason the proximity broad
    /// phase (`collect_edge_edge_candidates`, current positions only) cannot be reused here:
    /// a pair that tunnels is typically far apart at both of the instants that one looks at.
    ///
    /// The same two exclusions apply as in the proximity broad phase, for the same reasons:
    /// edges sharing a vertex are at distance zero by construction, and a pair in which all
    /// four participants are pinned can produce no correction.
    ///
    /// ⚠️ Built **once per frame** rather than once per repair pass. The passes only move
    /// vertices by their own corrections, and the box already spans the whole frame, so
    /// rebuilding it between passes narrows a set that is deliberately a superset.
    fn collect_swept_edge_edge_candidates(
        &self,
        start: &[Vec3Fix],
        margin: Fix128,
    ) -> Vec<[u32; 4]> {
        let edges = self.mesh_edges();
        let n = self.particle_count().min(start.len());
        let swept_box = |i: usize, j: usize| {
            padded_bounds(
                &[start[i], start[j], self.positions[i], self.positions[j]],
                margin,
            )
        };

        // An edge with an endpoint that has no recorded start position is left out.
        // `mesh_edges` gives `[lo, hi]` with `lo < hi`, so the high end alone decides.
        let edges: Vec<([usize; 2], _)> = edges
            .iter()
            .map(|&[a, b]| [a as usize, b as usize])
            .filter(|&[_, hi]| hi < n)
            .map(|[a, b]| ([a, b], swept_box(a, b)))
            .collect();
        let mut out: Vec<[u32; 4]> = Vec::new();
        self.for_each_movable_edge_pair(&edges, |([a0, a1], box_a), ([b0, b1], box_b)| {
            if !boxes_disjoint(box_a, box_b) {
                out.push([a0 as u32, a1 as u32, b0 as u32, b1 as u32]);
            }
        });
        out
    }

    /// Solve vertex-face (point-triangle) self-contact, Jacobi accumulation.
    ///
    /// For every candidate pair the constraint is `C = |p − q| − thickness ≥ 0`, where
    /// `q` is the closest point of the triangle to `p` and `thickness` is
    /// `config.self_collision_distance`. With the barycentric weights `w` of `q`
    /// (`q = w₀a + w₁b + w₂c`, `Σw = 1`, `w ≥ 0`) the gradients are `∇_p C = n`,
    /// `∇_a C = −w₀n`, … with `n = (p − q)/|p − q|`, so the projection is
    ///
    /// ```text
    /// s   = (thickness − |p − q|) / (w_p + w_a w₀² + w_b w₁² + w_c w₂²)
    /// Δp  = +s·w_p·n,   Δa = −s·w_a·w₀·n,   Δb = −s·w_b·w₁·n,   Δc = −s·w_c·w₂·n
    /// ```
    ///
    /// # Determinism
    ///
    /// Corrections are accumulated into a per-vertex `Δ` buffer with `+` and applied
    /// after the whole sweep, then averaged by the number of contacts that touched the
    /// vertex. `Fix128` addition is the exact group operation of `Z/2¹²⁸`, so the sum is
    /// bit-identical for **any** enumeration order of the pairs
    /// (`tests/reduction_order_independence.rs`); the pair order is not load-bearing and
    /// does not need to be sorted. Each contact normal is computed **once** and reused
    /// for all four gradients — `Fix128::Mul` is not associative, so a normal built by
    /// accumulation would depend on the order it was summed in.
    ///
    /// Before 1.4.x this was a Gauss-Seidel particle-particle pass (`positions[i]`
    /// written in place and read by later pairs). Point-point is subsumed: the distance
    /// from `p` to a triangle containing `q` is never larger than `|p − q|`, and in this
    /// mesh every pair of vertices that share a triangle is also joined by an edge, so
    /// any non-adjacent pair closer than `thickness` is reported by at least one
    /// vertex-face pair at the same threshold. `test_point_triangle_subsumes_point_point`
    /// pins that inequality.
    ///
    /// Edge-edge contact is accumulated by `accumulate_edge_edge_contacts` into the **same**
    /// `Δ`/`hits` buffer: a vertex can be within `thickness` of no face at all while two
    /// edges interpenetrate (the X crossing), so neither stage subsumes the other, and
    /// ⚠️ **they must not average separately** (see `solve_self_collision`).
    fn accumulate_vertex_face_contacts(
        &self,
        candidates: &[(u32, u32)],
        thickness: Fix128,
        delta: &mut [Vec3Fix],
        hits: &mut [u32],
    ) {
        let thickness_sq = thickness * thickness;
        for &(vi, ti) in candidates {
            let vi = vi as usize;
            let tri = self.triangles[ti as usize];
            let p = self.positions[vi];
            let (a, b, c) = (
                self.positions[tri[0]],
                self.positions[tri[1]],
                self.positions[tri[2]],
            );
            let Some((q, w)) = closest_point_on_triangle(p, a, b, c) else {
                continue; // degenerate (zero-area) triangle
            };
            let diff = p - q;
            let dist_sq = diff.length_squared();
            if dist_sq >= thickness_sq {
                continue;
            }
            // One independent computation of the normal, reused for all four gradients.
            let (normal, dist) = if dist_sq.is_zero() {
                // `p` sits exactly on the triangle: no separation direction survives, so
                // fall back to the face normal. `closest_point_on_triangle` already
                // rejected a zero-area triangle, but the normalisation can still
                // underflow, and a pair with no normal is a pair with no correction.
                match (b - a).cross(c - a).try_normalize() {
                    Some(nrm) => (nrm, Fix128::ZERO),
                    None => continue,
                }
            } else {
                let d = dist_sq.sqrt();
                (diff * (Fix128::ONE / d), d)
            };

            let (wp, wa, wb, wc) = (
                self.inv_masses[vi],
                self.inv_masses[tri[0]],
                self.inv_masses[tri[1]],
                self.inv_masses[tri[2]],
            );
            let denom = wp + wa * w[0] * w[0] + wb * w[1] * w[1] + wc * w[2] * w[2];
            if denom.is_zero() {
                continue;
            }
            let reach = wp
                .max(wa * w[0].abs())
                .max(wb * w[1].abs())
                .max(wc * w[2].abs());
            if requests_more_than_the_budget_delivers(reach, denom) {
                continue;
            }
            let s = (thickness - dist) / denom;

            delta[vi] = delta[vi] + normal * (s * wp);
            hits[vi] += 1;
            for (k, &idx) in tri.iter().enumerate() {
                let wk = self.inv_masses[idx];
                delta[idx] = delta[idx] - normal * (s * wk * w[k]);
                hits[idx] += 1;
            }
        }
    }

    /// Accumulate edge-edge (segment-segment) self-contact, Jacobi accumulation.
    ///
    /// This is the half of cloth self-contact that vertex-face cannot see. Two sheets can
    /// cross so that each sheet's vertices stay far from every triangle of the other while
    /// an edge of one passes within `thickness` of an edge of the other — the X crossing.
    /// The vertex-face pass reports nothing there, because the closest feature pair is
    /// (edge, edge) and neither edge's endpoints are the witnesses.
    ///
    /// For every candidate pair the constraint is `C = |pₐ − p_b| − thickness ≥ 0` with
    /// `pₐ = p₁ + s(q₁ − p₁)`, `p_b = p₂ + t(q₂ − p₂)` at the closest parameters `(s, t)`.
    /// Holding `(s, t)` fixed (the usual treatment: they are stationary, so their
    /// derivatives do not enter `∇C` to first order) the gradients are
    ///
    /// ```text
    /// ∇_{p₁}C = (1−s)n   ∇_{q₁}C = s·n   ∇_{p₂}C = −(1−t)n   ∇_{q₂}C = −t·n
    /// n       = (pₐ − p_b)/|pₐ − p_b|
    /// λ       = (thickness − |pₐ − p_b|) / (w₁(1−s)² + w_{q₁}s² + w₂(1−t)² + w_{q₂}t²)
    /// Δp₁     = +λ·w₁·(1−s)·n   …   Δq₂ = −λ·w_{q₂}·t·n
    /// ```
    ///
    /// # Determinism
    ///
    /// Same construction as the vertex-face stage, into the **same** buffer: each pair's
    /// normal is computed **once** and reused for all four gradients, corrections are summed
    /// into a per-vertex `Δ` with `+` (the exact group operation of `Z/2¹²⁸`) and applied
    /// after the sweep, averaged by the number of contacts that touched the vertex. The pair
    /// order is therefore not load-bearing
    /// (`edge_edge_result_is_independent_of_the_pair_order`,
    /// `self_collision_is_independent_of_the_pair_order_across_both_stages`). No
    /// Gauss-Seidel in-place write, so no dependence on the traversal order of the edge list.
    ///
    /// # What it does not cover
    ///
    /// ⚠️ **Proximity only — there is no swept edge-edge test.** A crossing that both
    /// begins and ends inside one frame, with the edges more than `thickness` apart at the
    /// end of it, is not detected; the frame-level repair
    /// (`resolve_self_contact_over_frame`) tests vertex chords against triangles, not edge
    /// pairs against each other. ⚠️ **Parallel pairs are skipped** by
    /// `closest_points_on_segments`.
    fn accumulate_edge_edge_contacts(
        &self,
        candidates: &[[u32; 4]],
        thickness: Fix128,
        delta: &mut [Vec3Fix],
        hits: &mut [u32],
    ) {
        let thickness_sq = thickness * thickness;
        for &[i0, i1, j0, j1] in candidates {
            let (i0, i1, j0, j1) = (i0 as usize, i1 as usize, j0 as usize, j1 as usize);
            let (p1, q1) = (self.positions[i0], self.positions[i1]);
            let (p2, q2) = (self.positions[j0], self.positions[j1]);
            let Some((s, t)) = closest_points_on_segments(p1, q1, p2, q2) else {
                continue; // degenerate or parallel: no isolated closest pair
            };
            let (d1, d2) = (q1 - p1, q2 - p2);
            let pa = p1 + d1 * s;
            let pb = p2 + d2 * t;
            let diff = pa - pb;
            let dist_sq = diff.length_squared();
            if dist_sq >= thickness_sq {
                continue;
            }
            // One independent computation of the normal, reused for all four gradients.
            let (normal, dist) = if dist_sq.is_zero() {
                // The segments meet. The direction that separates them without rotating
                // either one is their common perpendicular; it exists because
                // `closest_points_on_segments` already rejected the parallel case, but the
                // normalisation can still underflow, and a pair with no normal is a pair
                // with no correction.
                match d1.cross(d2).try_normalize() {
                    Some(nrm) => (nrm, Fix128::ZERO),
                    None => continue,
                }
            } else {
                let d = dist_sq.sqrt();
                (diff * (Fix128::ONE / d), d)
            };

            let (w0, w1, w2, w3) = (
                self.inv_masses[i0],
                self.inv_masses[i1],
                self.inv_masses[j0],
                self.inv_masses[j1],
            );
            let (u, v) = (Fix128::ONE - s, Fix128::ONE - t);
            let denom = w0 * u * u + w1 * s * s + w2 * v * v + w3 * t * t;
            if denom.is_zero() {
                continue;
            }
            let reach = (w0 * u).max(w1 * s).max(w2 * v).max(w3 * t);
            if requests_more_than_the_budget_delivers(reach, denom) {
                continue;
            }
            let lambda = (thickness - dist) / denom;

            delta[i0] = delta[i0] + normal * (lambda * w0 * u);
            delta[i1] = delta[i1] + normal * (lambda * w1 * s);
            delta[j0] = delta[j0] - normal * (lambda * w2 * v);
            delta[j1] = delta[j1] - normal * (lambda * w3 * t);
            hits[i0] += 1;
            hits[i1] += 1;
            hits[j0] += 1;
            hits[j1] += 1;
        }
    }

    /// One self-contact iteration: both stages into **one** `Δ`/`hits` buffer, applied once.
    ///
    /// ⚠️ **The shared buffer is load-bearing, not a tidiness choice.** With a buffer per
    /// stage, a vertex touched by 5 vertex-face contacts and 1 edge-edge contact receives
    /// `(Σ_vf)/5 + (Σ_ee)/1`, so the single edge-edge contact is weighted five times what
    /// each vertex-face contact gets. The averaging denominator is supposed to be "the
    /// number of contacts that touched **the vertex**", which is 6, not "the number that
    /// touched it within its own stage".
    ///
    /// Measured on the 9x9 crumple scene (`tests/analytic_self_contact.rs`, radius 0.05,
    /// 60 steps) when edge-edge was first wired as a second, separately averaged pass:
    ///
    /// | | vertex-face only | separate buffers | shared buffer |
    /// |---|---|---|---|
    /// | min vertex-face distance², self-contact ON | 8.64e-4 | **1.79e-5** | see the test |
    /// | same, OFF | 6.08e-5 | 6.08e-5 | 6.08e-5 |
    ///
    /// ⚠️ With separate buffers, **turning self-contact on made the vertex-face separation
    /// worse than turning it off** — and 61 of 61 firing edge-edge contacts were genuine
    /// long-range pairs (0 in-surface neighbours), so it was the weighting, not spurious
    /// contacts. `self_collision_improves_the_vertex_face_separation_it_constrains` is the
    /// test that catches it.
    ///
    /// ⚠️ **Two guards, and they cover different things.** The single-stage entry points are
    /// `#[cfg(test)]`, so a release build has exactly one way in and cannot average per
    /// stage by accident. The *wiring* in `substep` is guarded only by the crumple
    /// integration test: the mutation that replaces the one call with two
    /// (`SPLIT-average-per-stage`) leaves `cargo test --lib cloth::` **green** — including
    /// `the_averaging_denominator_counts_contacts_from_both_stages`, which pins this
    /// function's contract and not its caller — and turns
    /// `self_collision_improves_the_vertex_face_separation_it_constrains` red. Do not delete
    /// that integration test as redundant.
    fn solve_self_collision(&mut self, vertex_face: &[(u32, u32)], edge_edge: &[[u32; 4]]) {
        let thickness = self.config.self_collision_distance;
        if thickness.is_zero() || (vertex_face.is_empty() && edge_edge.is_empty()) {
            return;
        }
        let n = self.particle_count();
        let mut delta = vec![Vec3Fix::ZERO; n];
        let mut hits = vec![0u32; n];

        self.accumulate_vertex_face_contacts(vertex_face, thickness, &mut delta, &mut hits);
        self.accumulate_edge_edge_contacts(edge_edge, thickness, &mut delta, &mut hits);

        for i in 0..n {
            if hits[i] == 0 || self.inv_masses[i].is_zero() {
                continue;
            }
            self.positions[i] = self.positions[i] + delta[i] / Fix128::from_int(i64::from(hits[i]));
        }
    }

    /// Vertex-face stage on its own — the closed-form tests drive one stage at a time
    #[cfg(test)]
    fn solve_vertex_face_self_collision(&mut self, candidates: &[(u32, u32)]) {
        self.solve_self_collision(candidates, &[]);
    }

    /// Edge-edge stage on its own — the closed-form tests drive one stage at a time
    #[cfg(test)]
    fn solve_edge_edge_self_collision(&mut self, candidates: &[[u32; 4]]) {
        self.solve_self_collision(&[], candidates);
    }

    /// Number of repair passes `resolve_self_contact_over_frame` is allowed.
    ///
    /// Each pass shortens the offending chords (a pierced vertex is pulled back toward
    /// where it started), so the passes are contractive and in the crumple scene the
    /// loop reaches its fixed point well inside this budget. The cap exists so a
    /// pathological configuration degrades into "some tunnelling survives this frame"
    /// instead of hanging; `remaining_self_contact_crossings` makes that observable.
    const SELF_CONTACT_PASSES: usize = 16;

    /// Push back every **edge pair** that met inside the frame, Jacobi accumulation.
    ///
    /// The edge-edge half of the frame repair, and the counterpart of the vertex-face half
    /// in the body of `resolve_self_contact_over_frame`. Neither subsumes the other: two
    /// edges can pass through each other while every vertex stays far from every face (the
    /// X crossing), and a vertex can tunnel through the middle of a triangle without any
    /// edge pair meeting.
    ///
    /// For each pair `edge_pair_frame_contact` supplies the instant they met, the side edge
    /// `a` started the frame on, and the end-of-frame closest-point parameters. The
    /// constraint is then the same one the proximity pass projects, with one difference
    /// that is the whole point of this stage:
    ///
    /// ```text
    /// C = n·(pₐ − p_b) − thickness ≥ 0        (n fixed from the START of the frame)
    /// ∇_{a₀}C = (1−s)n   ∇_{a₁}C = s·n   ∇_{b₀}C = −(1−t)n   ∇_{b₁}C = −t·n
    /// ```
    ///
    /// ⚠️ **`n·(pₐ − p_b)` is signed, where the proximity pass reads `|pₐ − p_b|`.** An
    /// unsigned distance is the same whichever side the edges are on, so a pair that has
    /// already passed through looks to the proximity pass like a pair that is merely
    /// separating, and it pushes them further apart in the wrong direction. Reading the
    /// gap against the starting side turns the same projection into one that brings them
    /// back.
    ///
    /// # Determinism
    ///
    /// Corrections go into the caller's `Δ`/`hits` buffer with `+`, and `Fix128` addition
    /// is the exact group operation of `Z/2¹²⁸`, so the result does not depend on the order
    /// the pairs are enumerated in. The normal is computed once per pair and reused for all
    /// four gradients, because `Fix128::Mul` is not associative.
    ///
    /// # What triggers it
    ///
    /// Only a pair that **completed a crossing**: it met inside the frame and ended it with
    /// `gap < 0`, on the far side of where edge `a` started. This is the same trigger
    /// `remaining_self_contact_crossings` counts, so the repair acts on exactly the events
    /// the invariant reports, and the projection then restores the full `thickness` just as
    /// the vertex-face half does after a pierce.
    ///
    /// ⚠️ **Proximity is deliberately left to the substep pass.** Triggering on
    /// `gap < thickness` here would make this stage a second, frame-scale copy of
    /// `accumulate_edge_edge_contacts` running for all `SELF_CONTACT_PASSES` — see the
    /// measured regression recorded at the early-out below.
    ///
    /// Returns the number of pairs that produced a correction, which the caller uses to
    /// decide whether another pass is worth running. A pair that met but ended clear on its
    /// starting side is not progress and is not counted.
    fn accumulate_swept_edge_edge_repairs(
        &self,
        candidates: &[[u32; 4]],
        start: &[Vec3Fix],
        thickness: Fix128,
        delta: &mut [Vec3Fix],
        hits: &mut [u32],
    ) -> usize {
        let mut corrected = 0usize;
        for &[i0, i1, j0, j1] in candidates {
            let (i0, i1, j0, j1) = (i0 as usize, i1 as usize, j0 as usize, j1 as usize);
            let Some(contact) = edge_pair_frame_contact(
                (start[i0], self.positions[i0]),
                (start[i1], self.positions[i1]),
                (start[j0], self.positions[j0]),
                (start[j1], self.positions[j1]),
                thickness,
            ) else {
                continue;
            };
            if contact.gap >= Fix128::ZERO {
                // Met inside the frame but ended on the side it started on: a near miss,
                // not a crossing. ⚠️ **Acting here instead would duplicate the proximity
                // pass at frame scope and lose this stage's purpose.** Measured on the
                // folded 5x5 scene of `test_cloth_self_collision`
                // (`thickness = 3/2` against a grid spacing of `1`, so most in-layer edge
                // pairs are both coplanar and within `thickness`): with the threshold at
                // `thickness` the stage fired on the bulk of the mesh and re-applied the
                // proximity correction for all 16 passes, and the layer gap with
                // self-contact ON came out at 2.0035 against 2.7589 with it OFF — turning
                // self-contact on made the layers *closer*. The vertex-face half does not
                // have this failure mode because its trigger, `segment_pierces_triangle`,
                // is a crossing test and not a distance test; `gap < 0` is the edge-edge
                // statement of the same thing.
                continue;
            }
            let (s, t) = (contact.s, contact.t);
            let (u, v) = (Fix128::ONE - s, Fix128::ONE - t);
            let (w0, w1, w2, w3) = (
                self.inv_masses[i0],
                self.inv_masses[i1],
                self.inv_masses[j0],
                self.inv_masses[j1],
            );
            let denom = w0 * u * u + w1 * s * s + w2 * v * v + w3 * t * t;
            if denom.is_zero() {
                continue;
            }
            // ⚠️ Restore to `gap = 0`, **not** to `gap = thickness`. The invariant this
            // stage exists to maintain is "the cloth did not pass through itself", which is
            // `gap ≥ 0` and is exactly what `remaining_self_contact_crossings` counts;
            // establishing a `thickness` clearance on top of that is the substep proximity
            // pass's job. Overshooting to `thickness` makes the correction
            // `thickness − gap`, which for a deep tunnel is far larger than a mesh edge:
            // measured at `gap = −1.07` against `thickness = 3/2`, a single move of 2.57.
            // That is past the point where the constraint set is satisfiable, so particles
            // are thrown and *new* tunnelling appears — on the 9x9 crumple scene the
            // vertex-face count went 0 → 3 and the edge-edge violation count went from
            // 3 (self-contact OFF) to 8 (ON), i.e. the repair made both halves worse.
            let lambda = -contact.gap / denom;
            let normal = contact.normal;

            delta[i0] = delta[i0] + normal * (lambda * w0 * u);
            delta[i1] = delta[i1] + normal * (lambda * w1 * s);
            delta[j0] = delta[j0] - normal * (lambda * w2 * v);
            delta[j1] = delta[j1] - normal * (lambda * w3 * t);
            hits[i0] += 1;
            hits[i1] += 1;
            hits[j0] += 1;
            hits[j1] += 1;
            corrected += 1;
        }
        corrected
    }

    /// Push back every vertex whose **frame chord** pierced a non-incident triangle.
    ///
    /// This is the discrete-collision half of the pair (Bridson et al. 2002, *Robust
    /// Treatment of Collisions, Contact and Friction for Cloth Animation*): the
    /// proximity repulsion inside the substeps keeps surfaces apart while they are
    /// close, and this pass catches what a large time step let through anyway. It runs
    /// on the **frame**, not the substep, because the frame is the interval the caller
    /// integrates over — a vertex that ends the frame on the far side of a triangle has
    /// tunnelled regardless of which substep it happened in.
    ///
    /// For every pierce it takes the entry point `q` on the triangle, orients the face
    /// normal `n` toward the side the chord started on, and projects the constraint
    /// `C = n·(p − q) − thickness ≥ 0` exactly as the proximity pass does (same
    /// gradients, same Jacobi accumulation, same averaging). Both endpoints of the chord
    /// then lie strictly on the entry side of the triangle's plane, and a segment whose
    /// endpoints share a side cannot cross it.
    ///
    // LIMITATION(COV-SOFT-062): This repair is a **position** projection: it can stretch an edge past what `solve_edge_constraints` would allow, and it does not build rigid impact zones, so a pile-up of simultaneous contacts is resolved approximately rather than exactly.
    /// ⚠️ This repair is a **position** projection: it can stretch an edge past what
    /// `solve_edge_constraints` would allow, and it does not build rigid impact zones,
    /// so a pile-up of simultaneous contacts is resolved approximately rather than
    /// exactly. The invariant it does guarantee is the one
    /// `remaining_self_contact_crossings` measures.
    ///
    /// The correction is mirrored into the velocities (`Δ/dt`), otherwise the next frame
    /// re-integrates the velocity that caused the tunnelling and the cloth jitters
    /// against the repair.
    fn resolve_self_contact_over_frame(&mut self, start: &[Vec3Fix], dt: Fix128) {
        let thickness = self.config.self_collision_distance;
        let inv_dt = self.repair_frame_crossings(start, dt);
        // The repair restores a crossed pair to gap 0, not to the thickness, and the
        // substep passes have already run, so the thickness is restored here, every
        // frame; the zones then restore the crossing invariant if separation broke it,
        // and the zones' frame-start spacing is separated once more.
        self.separate_contacts(thickness, inv_dt);
        // A stalled call reports and counts its stop and is still followed by the second
        // separation and zone call, as a call that acted
        let acted = match self.resolve_impact_zones(start) {
            Ok(acted) => acted,
            Err(e) => {
                self.record_self_contact_error(e);
                true
            }
        };
        if acted {
            self.separate_contacts(thickness, inv_dt);
            if let Err(e) = self.resolve_impact_zones(start) {
                self.record_self_contact_error(e);
            }
        }
    }

    /// The swept repair passes of [`Self::resolve_self_contact_over_frame`]: every pierce
    /// of the frame projected to gap 0 on its entry side (Jacobi, averaged), the
    /// correction mirrored into the velocities. Returns `1 / dt` (zero for `dt = 0`).
    fn repair_frame_crossings(&mut self, start: &[Vec3Fix], dt: Fix128) -> Fix128 {
        let thickness = self.config.self_collision_distance;
        let n = self.particle_count();
        let inv_dt = if dt.is_zero() {
            Fix128::ZERO
        } else {
            Fix128::ONE / dt
        };
        let mut delta = vec![Vec3Fix::ZERO; n];
        let mut hits = vec![0u32; n];
        let mut total = vec![Vec3Fix::ZERO; n];
        let edge_pairs = self.collect_swept_edge_edge_candidates(start, thickness);

        for _ in 0..Self::SELF_CONTACT_PASSES {
            delta.fill(Vec3Fix::ZERO);
            hits.fill(0);
            // Corrections actually accumulated this pass — not pierces detected. A pierce
            // the projection cannot act on is not a reason to run another pass.
            let mut found = 0usize;

            found += self.accumulate_swept_edge_edge_repairs(
                &edge_pairs,
                start,
                thickness,
                &mut delta,
                &mut hits,
            );

            // Every pair adds its own terms to `delta` / `hits` / `found` from the
            // positions as they stand at the start of the pass, and those sums are exact
            // (wrapping) additions, so the pairs may be visited in any order.
            let tri_side: Vec<Option<((Vec3Fix, Vec3Fix), Vec3Fix)>> = self
                .triangles
                .iter()
                .map(|tri| {
                    let (a, b, c) = (
                        self.positions[tri[0]],
                        self.positions[tri[1]],
                        self.positions[tri[2]],
                    );
                    // zero-area triangle has no side to be on
                    (b - a)
                        .cross(c - a)
                        .try_normalize()
                        .map(|face| (padded_bounds(&[a, b, c], thickness), face))
                })
                .collect();
            self.for_chord_triangle_candidates(start, n, thickness, |k, i| {
                let tri = self.triangles[k];
                let Some((tri_box, face)) = tri_side[k] else {
                    return;
                };
                let (a, b, c) = (
                    self.positions[tri[0]],
                    self.positions[tri[1]],
                    self.positions[tri[2]],
                );
                if i == tri[0] || i == tri[1] || i == tri[2] {
                    return;
                }
                let p0 = start[i];
                let p1 = self.positions[i];
                // Chord AABB vs triangle AABB (cheap reject before the predicate)
                if boxes_disjoint(tri_box, padded_bounds(&[p0, p1], Fix128::ZERO)) {
                    return;
                }
                let Some(t) = segment_pierces_triangle(p0, p1, a, b, c) else {
                    return;
                };

                // Entry point, and the barycentric weights the gradients need
                let entry = p0 + (p1 - p0) * t;
                let Some((q, w)) = closest_point_on_triangle(entry, a, b, c) else {
                    return;
                };
                // One independent computation, oriented toward the side the chord
                // started on (accumulating a normal would make it order-dependent).
                let normal = if face.dot(p0 - q) < Fix128::ZERO {
                    -face
                } else {
                    face
                };

                let (wp, wa, wb, wc) = (
                    self.inv_masses[i],
                    self.inv_masses[tri[0]],
                    self.inv_masses[tri[1]],
                    self.inv_masses[tri[2]],
                );
                let denom = wp + wa * w[0] * w[0] + wb * w[1] * w[1] + wc * w[2] * w[2];
                if denom.is_zero() {
                    return;
                }
                let c_val = normal.dot(p1 - q) - thickness;
                if c_val >= Fix128::ZERO {
                    // The chord only grazed the plane at its start (`p0` exactly on
                    // it), so the end is already clear and there is nothing to undo.
                    // This does **not** count as progress: counting it would keep the
                    // loop spinning for all `SELF_CONTACT_PASSES` with no correction.
                    return;
                }
                let s = c_val / denom;
                found += 1;

                delta[i] = delta[i] - normal * (s * wp);
                hits[i] += 1;
                for (k, &idx) in tri.iter().enumerate() {
                    delta[idx] = delta[idx] + normal * (s * self.inv_masses[idx] * w[k]);
                    hits[idx] += 1;
                }
            });

            if found == 0 {
                break;
            }
            for i in 0..n {
                // A pinned particle needs no guard here: every term added to `delta` is
                // scaled by that particle's own inverse mass, so its `delta` is exactly zero
                // (`a_pinned_corner_hit_by_a_chord_stays_put`).
                if hits[i] == 0 {
                    continue;
                }
                let applied = delta[i] / Fix128::from_int(i64::from(hits[i]));
                self.positions[i] = self.positions[i] + applied;
                total[i] = total[i] + applied;
            }
        }

        for (i, moved) in total.iter().enumerate() {
            if self.inv_masses[i].is_zero() {
                continue;
            }
            self.velocities[i] = self.velocities[i] + *moved * inv_dt;
        }
        inv_dt
    }

    /// Pass budget of the frame-end contact separation (counted in
    /// [`SelfContactStats::capped_calls`] when reached).
    pub const SEPARATION_PASSES: usize = 16;
    /// Pass budget of the cluster stage (counted in [`SelfContactStats::cluster_solves`]
    /// minus [`SelfContactStats::cluster_converged`] when reached).
    pub const CLUSTER_PASSES: usize = 64;

    /// The counters of the frame-end contact separation since the cloth was made.
    #[must_use]
    pub fn self_contact_stats(&self) -> SelfContactStats {
        self.self_contact_stats
    }

    /// The last self-contact stage of the last step that stopped with crossings left
    /// (`None` when every stage of that step ended clear, or before any step).
    #[must_use]
    pub fn last_self_contact_error(&self) -> Option<&SelfContactError> {
        self.last_self_contact_error.as_ref()
    }

    fn record_self_contact_error(&mut self, e: SelfContactError) {
        match e {
            SelfContactError::ZoneStall { .. } => self.self_contact_stats.zone_stalls += 1,
        }
        self.last_self_contact_error = Some(e);
    }

    /// Restore the thickness at the end of the frame: Gauss-Seidel over the proximity
    /// contacts (vertex-face and edge-edge within `2 thickness`) in sorted index order,
    /// each correction applied only as far as it creates no crossing (halved up to 4
    /// times, else dropped and counted), up to [`Self::SEPARATION_PASSES`] passes; a pass
    /// in which no correction moves anything (every move exactly 0) ends the separation,
    /// since every pass after it would leave the same positions.
    /// Pairs whose rest geodesic distance (over the edge rest lengths) is below the
    /// thickness are left out: they cannot be separated by the thickness at rest. When the
    /// budget is reached with corrections still being made, the contacts touching the
    /// vertices still moving get up to [`Self::CLUSTER_PASSES`] more passes with
    /// over-relaxation `3/2`. Velocities change by the displacement over `1 / inv_dt`.
    /// Pinned particles neither move nor change velocity.
    fn separate_contacts(&mut self, thickness: Fix128, inv_dt: Fix128) {
        let before = self.positions.clone();
        let margin = thickness.double();
        let tris = self.triangles.clone();
        let mut vf = self.collect_vertex_face_candidates(margin);
        let mut ee = self.collect_edge_edge_candidates(margin);
        self.drop_rest_near_pairs(thickness, &mut vf, &mut ee);
        vf.sort_unstable();
        ee.sort_unstable();
        let edges = self.mesh_edges();
        #[cfg(test)]
        let brute = crossing_verify::force_brute();
        #[cfg(not(test))]
        let brute = false;
        if !brute {
            self.crossing_grid = Some(CrossingGrid::new(
                &self.positions,
                &self.triangles,
                &edges,
                thickness,
            ));
        }
        self.self_contact_stats.separation_calls += 1;
        let (converged, moving) = self.separation_passes(
            &vf,
            &ee,
            thickness,
            &edges,
            Self::SEPARATION_PASSES,
            Fix128::ONE,
        );
        if !converged {
            self.self_contact_stats.capped_calls += 1;
            self.self_contact_stats.cluster_solves += 1;
            let vf2: Vec<(u32, u32)> = vf
                .iter()
                .copied()
                .filter(|&(v, t)| moving[v as usize] || tris[t as usize].iter().any(|&k| moving[k]))
                .collect();
            let ee2: Vec<[u32; 4]> = ee
                .iter()
                .copied()
                .filter(|c| c.iter().any(|&k| moving[k as usize]))
                .collect();
            let (done, _) = self.separation_passes(
                &vf2,
                &ee2,
                thickness,
                &edges,
                Self::CLUSTER_PASSES,
                Fix128::from_ratio(3, 2),
            );
            if done {
                self.self_contact_stats.cluster_converged += 1;
            }
        }
        self.crossing_grid = None;
        for (i, &b) in before.iter().enumerate() {
            if !self.inv_masses[i].is_zero() {
                self.velocities[i] = self.velocities[i] + (self.positions[i] - b) * inv_dt;
            }
        }
    }

    /// Up to `budget` Gauss-Seidel passes over `vf` / `ee` with step `omega`; returns
    /// whether a pass made no correction that moves anything, and the vertices the last
    /// pass marked moving.
    fn separation_passes(
        &mut self,
        vf: &[(u32, u32)],
        ee: &[[u32; 4]],
        thickness: Fix128,
        edges: &[[u32; 2]],
        budget: usize,
        omega: Fix128,
    ) -> (bool, Vec<bool>) {
        let n = self.particle_count();
        let mut delta = vec![Vec3Fix::ZERO; n];
        let mut hits = vec![0u32; n];
        let mut moving = vec![false; n];
        for _ in 0..budget {
            moving.fill(false);
            let mut corrected = 0usize;
            for k in 0..vf.len() {
                self.accumulate_vertex_face_contacts(
                    &vf[k..k + 1],
                    thickness,
                    &mut delta,
                    &mut hits,
                );
                let (v, t) = vf[k];
                let tri = self.triangles[t as usize];
                corrected += self.apply_clipped(
                    &[v as usize, tri[0], tri[1], tri[2]],
                    &mut delta,
                    &mut hits,
                    thickness,
                    edges,
                    omega,
                    &mut moving,
                );
            }
            for k in 0..ee.len() {
                self.accumulate_edge_edge_contacts(&ee[k..k + 1], thickness, &mut delta, &mut hits);
                let e = ee[k];
                let ix = [e[0] as usize, e[1] as usize, e[2] as usize, e[3] as usize];
                corrected += self.apply_clipped(
                    &ix,
                    &mut delta,
                    &mut hits,
                    thickness,
                    edges,
                    omega,
                    &mut moving,
                );
            }
            if corrected == 0 {
                return (true, moving);
            }
        }
        (false, moving)
    }

    /// Rebuild the near lists when the thickness, the edges (their ends and rest
    /// lengths) or the particle count differ from the ones they were built from.
    /// Drop the contact candidates that are near **at rest**: a vertex-face pair or an
    /// edge pair whose distance in the rest shape (`contact_rest`, the positions the edge
    /// rest lengths were measured on) is below `thickness` **and** that is mesh-local (some
    /// cross pair of its vertices is within `thickness` plus the longer of the two
    /// vertices' local edge lengths, geodesically: `rest_local_lists`), and, as before, a
    /// pair whose vertex or cross pair of endpoints is within `thickness` geodesically over
    /// the edge rest lengths (`rest_geodesic_lists`).
    ///
    /// The locality keeps the contacts the rest shape itself holds between parts that are
    /// far apart on the mesh: two separate pieces, or two layers of one sheet folded onto
    /// each other in the given positions. Those are contacts to resolve, not the mesh's
    /// own discretisation.
    ///
    /// Such a pair is closer than the contact distance in the rest state itself, so a
    /// contact on it would push the cloth out of its own rest shape. The geodesic test
    /// alone does not see all of them: on a grid of spacing `h` a vertex is `h/√2` from
    /// the triangle across the neighbouring diagonal while every corner of it is at least
    /// `h` away along the edges, so a contact distance in `(h/√2, h)` pushed a flat cloth at
    /// rest. The one rule serves both places that resolve contacts: the substep solve
    /// (`solve_self_collision`) and the frame-end separation (`separate_contacts`), so a
    /// cloth at rest is a fixed point of the step
    /// (`a_cloth_at_rest_with_pairs_inside_the_contact_distance_is_a_fixed_point`).
    fn drop_rest_near_pairs(
        &mut self,
        thickness: Fix128,
        vf: &mut Vec<(u32, u32)>,
        ee: &mut Vec<[u32; 4]>,
    ) {
        self.refresh_near_cache(thickness);
        let tris = &self.triangles;
        let lists = &self.near_cache.lists;
        let local = &self.near_cache.local;
        let near = |a: usize, b: usize| lists[a].binary_search(&(b as u32)).is_ok();
        let within = |l: &[u32], b: usize| l.binary_search(&(b as u32)).is_ok();
        // mesh-local: some cross pair of vertices is within `thickness` plus the longer of
        // the two vertices' local edge lengths, geodesically
        let local_pair = |a: usize, b: usize| within(&local[a], b) || within(&local[b], a);
        let rest = &self.contact_rest;
        let has_rest = rest.len() == self.positions.len();
        let t2 = thickness * thickness;
        vf.retain(|&(v, t)| {
            let tri = tris[t as usize];
            let v = v as usize;
            if tri.iter().any(|&k| near(v, k)) {
                return false;
            }
            !(has_rest
                && tri.iter().any(|&k| local_pair(v, k))
                && rest_point_triangle_distance_sq(
                    rest[v],
                    rest[tri[0]],
                    rest[tri[1]],
                    rest[tri[2]],
                ) < t2)
        });
        ee.retain(|c| {
            let cross = [(c[0], c[2]), (c[0], c[3]), (c[1], c[2]), (c[1], c[3])];
            if cross.iter().any(|&(a, b)| near(a as usize, b as usize)) {
                return false;
            }
            let r = |k: u32| rest[k as usize];
            !(has_rest
                && cross
                    .iter()
                    .any(|&(a, b)| local_pair(a as usize, b as usize))
                && rest_segment_distance_sq(r(c[0]), r(c[1]), r(c[2]), r(c[3])) < t2)
        });
    }

    fn refresh_near_cache(&mut self, thickness: Fix128) {
        let c = &self.near_cache;
        if c.builds > 0
            && c.thickness == thickness
            && c.lists.len() == self.particle_count()
            && c.edges == self.edge_constraints
        {
            return;
        }
        let lists = self.rest_geodesic_lists(thickness);
        let local = self.rest_local_lists(thickness);
        let c = &mut self.near_cache;
        c.thickness = thickness;
        c.edges.clone_from(&self.edge_constraints);
        c.lists = lists;
        c.local = local;
        c.builds += 1;
    }

    /// For each particle, the sorted particles (itself included) whose geodesic distance
    /// over the edge rest lengths is below `thickness` (so the rest Euclidean distance is
    /// too). Each search stops at the thickness, so the lists hold the particles within
    /// it, not all `n`.
    fn rest_geodesic_lists(&self, thickness: Fix128) -> Vec<Vec<u32>> {
        self.rest_geodesic_lists_within(|_| thickness)
    }

    /// For each particle `x`, the sorted particles (itself included) whose geodesic
    /// distance is below `thickness + local_edge(x)`, where `local_edge(x)` is the longest
    /// rest edge at `x` (0 for a particle on no edge). A pair of vertices is mesh-local
    /// when either is in the other's list, i.e. their geodesic distance is below
    /// `thickness` plus the longer of their two local edges. Using the edges at the two
    /// vertices, not the longest edge of the mesh, keeps one long edge from widening the
    /// neighbourhood everywhere else.
    fn rest_local_lists(&self, thickness: Fix128) -> Vec<Vec<u32>> {
        let mut local_edge = vec![Fix128::ZERO; self.particle_count()];
        for e in &self.edge_constraints {
            for k in [e.i0, e.i1] {
                local_edge[k] = local_edge[k].max(e.rest_length);
            }
        }
        self.rest_geodesic_lists_within(|x| thickness + local_edge[x])
    }

    /// For each particle `src`, the sorted particles (itself included) whose geodesic
    /// distance over the edge rest lengths is below `radius(src)`.
    fn rest_geodesic_lists_within(&self, radius: impl Fn(usize) -> Fix128) -> Vec<Vec<u32>> {
        let n = self.particle_count();
        let mut adj: Vec<Vec<(usize, Fix128)>> = vec![Vec::new(); n];
        for e in &self.edge_constraints {
            adj[e.i0].push((e.i1, e.rest_length));
            adj[e.i1].push((e.i0, e.rest_length));
        }
        let mut dist: Vec<Option<Fix128>> = vec![None; n];
        let mut reached: Vec<usize> = Vec::new();
        let mut stack = Vec::new();
        let mut out = Vec::with_capacity(n);
        for src in 0..n {
            let thickness = radius(src);
            for &k in &reached {
                dist[k] = None;
            }
            reached.clear();
            dist[src] = Some(Fix128::ZERO);
            reached.push(src);
            stack.clear();
            stack.push(src);
            while let Some(u) = stack.pop() {
                let du = dist[u].unwrap_or(Fix128::ZERO);
                for &(w, l) in &adj[u] {
                    let nd = du + l;
                    if nd >= thickness {
                        continue;
                    }
                    match dist[w] {
                        None => {
                            dist[w] = Some(nd);
                            reached.push(w);
                            stack.push(w);
                        }
                        Some(dw) if nd < dw => {
                            dist[w] = Some(nd);
                            stack.push(w);
                        }
                        Some(_) => {}
                    }
                }
            }
            let mut row: Vec<u32> = reached.iter().map(|&k| k as u32).collect();
            row.sort_unstable();
            out.push(row);
        }
        out
    }

    /// Apply the correction one contact accumulated in `delta` / `hits` (indices `idx`),
    /// scaled by `omega`, only as far as it creates no crossing: halved up to 4 times,
    /// else dropped (counted). Clears the touched entries; returns the vertices moved by a
    /// nonzero amount (a vertex whose move is exactly 0 is marked moving but not counted).
    #[allow(
        clippy::too_many_arguments,
        reason = "the contact indices, the two accumulators, the thickness, the edge list, the step and the moved flags are separate borrows of the caller's state"
    )]
    fn apply_clipped(
        &mut self,
        idx: &[usize],
        delta: &mut [Vec3Fix],
        hits: &mut [u32],
        thickness: Fix128,
        edges: &[[u32; 2]],
        omega: Fix128,
        moving: &mut [bool],
    ) -> usize {
        let mut old: Vec<(usize, Vec3Fix, Vec3Fix)> = Vec::with_capacity(4);
        for &i in idx {
            if hits[i] == 0 {
                continue;
            }
            if !self.inv_masses[i].is_zero() && !old.iter().any(|o| o.0 == i) {
                old.push((
                    i,
                    self.positions[i],
                    delta[i] / Fix128::from_int(i64::from(hits[i])),
                ));
            }
            delta[i] = Vec3Fix::ZERO;
            hits[i] = 0;
        }
        if old.is_empty() {
            return 0;
        }
        // a correction whose every move is exactly zero moves nothing, so it is not counted:
        // a pass of such corrections leaves every position as it was, and so would every
        // pass after it (the flags and the crossing check stay as for any correction)
        let moves = old.iter().filter(|o| o.2 != Vec3Fix::ZERO).count();
        let mut f = omega;
        let mut grid = self.crossing_grid.take();
        let mut cands = TrialCandidates::default();
        for _ in 0..CORRECTION_TRIALS {
            for &(i, p, d) in &old {
                self.positions[i] = p + d * f;
            }
            if !self.move_creates_crossing_in(&old, thickness, edges, grid.as_mut(), &mut cands) {
                for &(i, _, _) in &old {
                    moving[i] = true;
                }
                if let Some(g) = grid.as_mut() {
                    g.refresh(
                        old.iter().map(|o| o.0),
                        &self.positions,
                        &self.triangles,
                        edges,
                    );
                }
                self.crossing_grid = grid;
                return moves;
            }
            f = f.half();
        }
        self.crossing_grid = grid;
        for &(i, p, _) in &old {
            self.positions[i] = p;
        }
        self.self_contact_stats.clipped_corrections += 1;
        0
    }

    /// Whether moving the vertices of `old` (index, previous position, -) to their current
    /// positions makes a vertex chord pierce a triangle, or an edge pair meet within
    /// `thickness` and end on the far side, checking every element (the check outside a
    /// frame-end separation); [`Self::move_creates_crossing_in`] gives the same answer
    /// from the grid's candidates.
    #[cfg(test)]
    fn move_creates_crossing(
        &self,
        old: &[(usize, Vec3Fix, Vec3Fix)],
        thickness: Fix128,
        edges: &[[u32; 2]],
    ) -> bool {
        self.move_creates_crossing_in(old, thickness, edges, None, &mut TrialCandidates::default())
    }

    /// [`Self::move_creates_crossing`], with the candidates from `grid` when it is the grid
    /// of this mesh. Exact box rejects come first. A query is made once per vertex chord
    /// and per moved edge of a correction and kept in `cands` for its later trials: a
    /// trial moves the same vertices by a halved step `d·f` (`f ≥ 0`, multiplication by
    /// `f` monotone per component), so its chord and edge boxes lie inside those of the
    /// trial that made the query, and no other position or filed box changes between the
    /// trials ([`CrossingGrid::refresh`] runs only on the accepted one). The boxes of the
    /// elements at no vertex of `old` are read from the grid (they equal the ones computed
    /// from the positions). With or without the grid the same elements pass the box test,
    /// and every element's test is a pure function of the positions, so the answer — any
    /// of them true — is the same in any order.
    fn move_creates_crossing_in(
        &self,
        old: &[(usize, Vec3Fix, Vec3Fix)],
        thickness: Fix128,
        edges: &[[u32; 2]],
        grid: Option<&mut CrossingGrid>,
        cands: &mut TrialCandidates,
    ) -> bool {
        let from = |i: usize| {
            old.iter()
                .find(|o| o.0 == i)
                .map_or(self.positions[i], |o| o.1)
        };
        let mut grid = grid.filter(|g| {
            g.tri_range.len() == self.triangles.len() && g.edge_range.len() == edges.len()
        });
        #[cfg(test)]
        let used_grid = grid.is_some();
        let in_old = |i: usize| old.iter().any(|o| o.0 == i);
        let tri_box = |g: Option<&CrossingGrid>, k: usize| {
            let t = self.triangles[k];
            match g {
                Some(g) if !t.iter().any(|&i| in_old(i)) => g.tri_box[k],
                _ => padded_bounds(
                    &[
                        self.positions[t[0]],
                        self.positions[t[1]],
                        self.positions[t[2]],
                    ],
                    Fix128::ZERO,
                ),
            }
        };
        let edge_box = |g: Option<&CrossingGrid>, k: usize| {
            let (f0, f1) = (edges[k][0] as usize, edges[k][1] as usize);
            match g {
                Some(g) if !in_old(f0) && !in_old(f1) => g.edge_box[k],
                _ => padded_bounds(
                    &[from(f0), self.positions[f0], from(f1), self.positions[f1]],
                    Fix128::ZERO,
                ),
            }
        };
        if cands.tris.len() != old.len() {
            cands.tris = vec![None; old.len()];
        }
        for (j, &(v, p0, _)) in old.iter().enumerate() {
            let chord = padded_bounds(&[p0, self.positions[v]], Fix128::ZERO);
            let tris: Vec<u32> = match grid.as_deref_mut() {
                Some(g) => {
                    let q = cands.tris[j].get_or_insert_with(|| g.query(true, chord, old));
                    let g = &*g;
                    q.iter()
                        .copied()
                        .filter(|&k| {
                            let k = k as usize;
                            !self.triangles[k].contains(&v)
                                && !boxes_disjoint(chord, tri_box(Some(g), k))
                        })
                        .collect()
                }
                None => (0..self.triangles.len() as u32)
                    .filter(|&k| {
                        let k = k as usize;
                        !self.triangles[k].contains(&v) && !boxes_disjoint(chord, tri_box(None, k))
                    })
                    .collect(),
            };
            #[cfg(test)]
            crossing_verify::same(used_grid, &tris, || {
                (0..self.triangles.len() as u32)
                    .filter(|&k| {
                        let k = k as usize;
                        !self.triangles[k].contains(&v) && !boxes_disjoint(chord, tri_box(None, k))
                    })
                    .collect()
            });
            for k in tris {
                let tri = self.triangles[k as usize];
                let (a, b, c) = (
                    self.positions[tri[0]],
                    self.positions[tri[1]],
                    self.positions[tri[2]],
                );
                if segment_pierces_triangle(p0, self.positions[v], a, b, c).is_some() {
                    return true;
                }
            }
        }
        let moved: Vec<u32> = match grid.as_deref() {
            Some(g) => cands
                .moved
                .get_or_insert_with(|| {
                    let mut m: Vec<u32> = old
                        .iter()
                        .flat_map(|o| g.vert_edges[o.0].iter().copied())
                        .collect();
                    m.sort_unstable();
                    m.dedup();
                    m
                })
                .clone(),
            None => (0..edges.len() as u32)
                .filter(|&k| edge_moved(old, &edges[k as usize]))
                .collect(),
        };
        if cands.edges.len() != moved.len() {
            cands.edges = vec![None; moved.len()];
        }
        for (j, ei) in moved.into_iter().enumerate() {
            let e = &edges[ei as usize];
            let (e0, e1) = (e[0] as usize, e[1] as usize);
            let eb = padded_bounds(
                &[from(e0), self.positions[e0], from(e1), self.positions[e1]],
                thickness,
            );
            let fs: Vec<u32> = match grid.as_deref_mut() {
                Some(g) => {
                    let q = cands.edges[j].get_or_insert_with(|| g.query(false, eb, old));
                    let g = &*g;
                    q.iter()
                        .copied()
                        .filter(|&k| {
                            let f = &edges[k as usize];
                            !edges_share_a_vertex(e, f)
                                && !boxes_disjoint(eb, edge_box(Some(g), k as usize))
                        })
                        .collect()
                }
                None => (0..edges.len() as u32)
                    .filter(|&k| {
                        let f = &edges[k as usize];
                        !edges_share_a_vertex(e, f)
                            && !boxes_disjoint(eb, edge_box(None, k as usize))
                    })
                    .collect(),
            };
            #[cfg(test)]
            crossing_verify::same(used_grid, &fs, || {
                (0..edges.len() as u32)
                    .filter(|&k| {
                        let f = &edges[k as usize];
                        !edges_share_a_vertex(e, f)
                            && !boxes_disjoint(eb, edge_box(None, k as usize))
                    })
                    .collect()
            });
            for fi in fs {
                let f = &edges[fi as usize];
                let (f0, f1) = (f[0] as usize, f[1] as usize);
                if let Some(c) = edge_pair_frame_contact(
                    (from(e0), self.positions[e0]),
                    (from(e1), self.positions[e1]),
                    (from(f0), self.positions[f0]),
                    (from(f1), self.positions[f1]),
                    thickness,
                ) {
                    if c.gap < Fix128::ZERO {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Fail-safe of the frame repair: rigid impact zones, translation only.
    ///
    /// The repair passes above are Jacobi projections; with frame chords as long as a mesh
    /// edge they need not reach a fixed point (measured on the 9x9 crumple scene: every frame
    /// that left a crossing still had 8–22 corrections on its last pass, and 2000 passes
    /// still cycled). This stage makes the end-of-frame invariant hold by construction, after
    /// Bridson, Fedkiw and Anderson (2002) and Harmon et al. (2008):
    ///
    /// 1. every pair whose continuous test over the frame is a hit (`zone_pairs`: a
    ///    vertex–triangle or edge pair that comes within the test's `eps_b`, crossing or not)
    ///    merges its four vertices into one zone; zones that share a particle merge. The
    ///    zones follow the trajectory, as in Harmon et al. (2008, Sec. 3, Algorithm 1: one
    ///    constraint per impending collision, zones merged when they share vertices), not the
    ///    end pose: a vertex that passes wholly through a sheet in one frame leaves no
    ///    intersection at the end and is still caught;
    /// 2. a zone moves as one rigid body from its frame-start positions: every member ends at
    ///    `start[i] + d` with one translation `d`, the mass-weighted mean of the members'
    ///    displacements, and takes the mass-weighted mean velocity (linear momentum kept);
    /// 3. a zone is **frozen** (every member back on its frame-start value, copied bit for
    ///    bit, at rest) when it contains a pinned particle, when a pair lies wholly inside a
    ///    zone that already existed (a translation the test still flags), or when it merges
    ///    with a frozen zone: a zone that holds a frozen particle is never translated;
    /// 4. repeat until no pair is a hit.
    ///
    /// The end-pose count (`remaining_self_contact_crossings`) measures the result and does
    /// not choose the zones.
    ///
    /// A common translation is exact in `Fix128` (the same vector is added to every member,
    /// so the members' differences are the frame-start differences bit for bit); a rotation
    /// is not, which is why the zone does not turn and its angular momentum is not kept.
    ///
    /// Termination: zones only merge or freeze, and a frozen particle does not move at all.
    /// A pair whose four points do not move is never a hit (its test is `Clear` or
    /// `StartsInside`), so once every pair left sits in frozen zones the loop ends; the
    /// worst case, every free particle in one frozen zone, is the frame start itself.
    fn resolve_impact_zones(&mut self, start: &[Vec3Fix]) -> Result<bool, SelfContactError> {
        #[cfg(all(test, feature = "std"))]
        if zone_probe::off() {
            return Ok(false);
        }
        let n = self.particle_count().min(start.len());
        let mut offenders = self.zone_pairs(start);
        if offenders.is_empty() {
            return Ok(false);
        }
        let mut rounds = 0u32;
        #[cfg(all(test, feature = "std"))]
        let before = zone_probe::energy_and_momentum(self);
        // union-find over particle indices; `frozen` is kept on the root
        let mut parent: Vec<usize> = (0..n).collect();
        let mut frozen = vec![false; n];
        let mut in_zone = vec![false; n];
        // A parent chain visits each index at most once, so `parent.len()` steps always
        // reach the root: the walk is bounded by construction, not by the data.
        fn root(parent: &mut [usize], mut i: usize) -> usize {
            for _ in 0..parent.len() {
                if parent[i] == i {
                    return i;
                }
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            // not reached: unions only link a root under another root, so the links have no
            // cycle and the walk above ends at the root within `parent.len()` steps. This is an
            // invariant of the structure, not of the input, so a release build drops the check
            debug_assert!(
                parent[i] == i,
                "a union-find parent chain is longer than its index count"
            );
            i
        }
        // Each round that acts merges two zones or freezes one that was not frozen, so
        // `2 · (zones and loose particles) + (zones not frozen)` falls by at least one per
        // round and the loop ends. A zone that holds a frozen particle is frozen as a whole
        // (the merge keeps the flag), and a frozen particle is put back on its frame-start
        // value by copy, so it does not move at all. A round that neither merges nor freezes
        // can only meet pairs whose four points all sit in frozen zones; such a pair does not
        // move, so its continuous test is `Clear` or `StartsInside` and it is not a zone pair:
        // the next round finds no pair and the loop ends.
        loop {
            if offenders.is_empty() {
                return Ok(true);
            }
            rounds += 1;
            let mut progress = false;
            // An offender wholly inside one zone as it stood at the start of this round: that
            // zone's translation is what the chord test flags, so it stops. Judged on the
            // zones before this round's merges, which only join what was apart.
            let zone_at_start: Vec<Option<usize>> = (0..n)
                .map(|v| in_zone[v].then(|| root(&mut parent, v)))
                .collect();
            for set in &offenders {
                if let Some(z) = zone_at_start[set[0]] {
                    if set.iter().all(|&v| zone_at_start[v] == Some(z)) {
                        let r = root(&mut parent, z);
                        if !frozen[r] {
                            frozen[r] = true;
                            progress = true;
                        }
                    }
                }
            }
            for set in &offenders {
                for &v in set {
                    in_zone[v] = true;
                }
                for &v in &set[1..] {
                    let (a, b) = (root(&mut parent, set[0]), root(&mut parent, v));
                    if a != b {
                        parent[b] = a;
                        frozen[a] = frozen[a] || frozen[b];
                        progress = true;
                    }
                }
            }
            // per zone: Σm, Σm·Δ, Σm·v, and whether a pinned particle is a member
            let mut mass = vec![Fix128::ZERO; n];
            let mut moment = vec![Vec3Fix::ZERO; n];
            let mut momentum = vec![Vec3Fix::ZERO; n];
            for i in 0..n {
                if !in_zone[i] {
                    continue;
                }
                let r = root(&mut parent, i);
                // not progress of its own: a pinned particle enters the zones only in a round
                // that merges it (it was its own root, the other vertices of its offender
                // were not)
                if self.inv_masses[i].is_zero() {
                    frozen[r] = true;
                    #[cfg(all(test, feature = "std"))]
                    if self.positions[i] != start[i] {
                        zone_probe::record_moving_pin();
                    }
                    continue;
                }
                let m = Fix128::ONE / self.inv_masses[i];
                mass[r] = mass[r] + m;
                moment[r] = moment[r] + (self.positions[i] - start[i]) * m;
                momentum[r] = momentum[r] + self.velocities[i] * m;
            }
            if !progress {
                #[cfg(all(test, feature = "std"))]
                zone_probe::record_stall();
                let mut by_root: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
                for (i, &z) in in_zone.iter().enumerate() {
                    if z {
                        by_root.entry(root(&mut parent, i)).or_default().push(i);
                    }
                }
                let mut zones: Vec<Vec<usize>> = by_root.into_values().collect();
                zones.sort_unstable_by_key(|z| z[0]);
                return Err(SelfContactError::ZoneStall {
                    zones,
                    rounds,
                    pairs: offenders,
                });
            }
            for i in 0..n {
                if !in_zone[i] || self.inv_masses[i].is_zero() {
                    continue;
                }
                let r = root(&mut parent, i);
                if frozen[r] || mass[r].is_zero() {
                    self.positions[i] = start[i];
                    self.velocities[i] = Vec3Fix::ZERO;
                } else {
                    let inv_m = Fix128::ONE / mass[r];
                    self.positions[i] = start[i] + moment[r] * inv_m;
                    self.velocities[i] = momentum[r] * inv_m;
                }
            }
            offenders = self.zone_pairs(start);
            #[cfg(all(test, feature = "std"))]
            if offenders.is_empty() {
                let mut size = vec![0usize; n];
                for (i, &z) in in_zone.iter().enumerate() {
                    if z && !self.inv_masses[i].is_zero() {
                        let r = root(&mut parent, i);
                        size[r] += 1;
                    }
                }
                let max_zone = size.iter().copied().max().unwrap_or(0);
                let zones = size.iter().filter(|&&k| k > 0).count();
                let frozen_free: usize = size
                    .iter()
                    .enumerate()
                    .filter(|&(r, _)| frozen[r])
                    .map(|(_, &k)| k)
                    .sum();
                zone_probe::record(
                    before,
                    zone_probe::energy_and_momentum(self),
                    max_zone,
                    zones,
                    frozen_free,
                );
            }
        }
    }

    /// Calls `f(triangle, vertex)` for every vertex `i < n` and every triangle whose box
    /// (at `positions`) meets the box of the vertex's chord `start[i] → positions[i]` grown
    /// by `pad`, each pair once and in no set order; the pairs it leaves out are exactly
    /// those whose boxes are apart. (Under the test switch `force_brute`, every pair.)
    fn for_chord_triangle_candidates(
        &self,
        start: &[Vec3Fix],
        n: usize,
        pad: Fix128,
        mut f: impl FnMut(usize, usize),
    ) {
        #[cfg(test)]
        if crossing_verify::force_brute() {
            for k in 0..self.triangles.len() {
                for i in 0..n {
                    f(k, i);
                }
            }
            return;
        }
        let mut grid = CrossingGrid::new(&self.positions, &self.triangles, &[], pad);
        for (i, (&from, &to)) in start.iter().zip(&self.positions).enumerate().take(n) {
            let chord = padded_bounds(&[from, to], pad);
            let got: Vec<u32> = grid
                .query(true, chord, &[])
                .into_iter()
                .filter(|&k| !boxes_disjoint(chord, grid.tri_box[k as usize]))
                .collect();
            #[cfg(test)]
            crossing_verify::same(true, &got, || {
                (0..self.triangles.len() as u32)
                    .filter(|&k| {
                        let t = self.triangles[k as usize];
                        let b = padded_bounds(
                            &[
                                self.positions[t[0]],
                                self.positions[t[1]],
                                self.positions[t[2]],
                            ],
                            Fix128::ZERO,
                        );
                        !boxes_disjoint(chord, b)
                    })
                    .collect()
            });
            for k in got {
                f(k as usize, i);
            }
        }
    }

    /// The vertex sets the impact zones are built from: every pair whose continuous test over
    /// the frame `start → positions` is a hit ([`Self::self_contact_hits`]), as
    /// `[p, a, b, c]` or `[p, q, r, s]`, sorted and deduplicated. The zones follow the
    /// trajectory, not the end pose: a vertex that passes wholly through a sheet in one frame
    /// leaves no intersection at the end, and its pair is still a zone pair. A particle
    /// without a recorded start did not move in this frame.
    fn zone_pairs(&self, start: &[Vec3Fix]) -> Vec<[usize; 4]> {
        let from: Vec<Vec3Fix> = (0..self.particle_count())
            .map(|i| start.get(i).copied().unwrap_or(self.positions[i]))
            .collect();
        let mut out: Vec<[usize; 4]> = self
            .self_contact_hits(&from)
            .into_iter()
            .map(|(quad, _)| quad)
            .collect();
        #[cfg(all(test, feature = "std"))]
        if zone_probe::crossing_only() {
            let vol = |x: &[Vec3Fix], q: [usize; 4]| {
                let (a, b, c, d) = (x[q[0]], x[q[1]], x[q[2]], x[q[3]]);
                (b - a).cross(c - a).dot(d - a)
            };
            out.retain(|&q| {
                let (v0, v1) = (vol(&from, q), vol(&self.positions, q));
                (v0 > Fix128::ZERO && v1 < Fix128::ZERO) || (v0 < Fix128::ZERO && v1 > Fix128::ZERO)
            });
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The vertex sets behind each **new** key of the frame (`[p, a, b, c]` for a
    /// vertex–triangle pair, `[p, q, r, s]` for an edge pair), sorted and deduplicated.
    /// Carried keys (tangles already present at `start`) are not listed. The tests read the
    /// end-pose offenders through it; the zones do not (they take `zone_pairs`).
    #[cfg(test)]
    fn self_contact_offenders(&self, start: &[Vec3Fix]) -> Vec<[usize; 4]> {
        let mut out: Vec<[usize; 4]> = self
            .self_contact_keys(start)
            .new
            .into_iter()
            .map(|(_, quad)| quad)
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Test premise "the frame crosses", counted by methods that share no code: the
    /// continuous-test pairs the zones are built from (`zone_pairs`), the sampled
    /// vertex–triangle crossings ([`Self::sampled_vf_crossings`], `PREMISE_SAMPLES` samples),
    /// and the vertex chords `start[i] → positions[i]` that pierce a non-incident triangle at
    /// its end position (exact `segment_pierces_triangle`, brute force). A scene that means
    /// to cross asserts the first two are positive, so a pass-through the continuous test
    /// misses cannot certify itself. The chord count is reported but not required: it cannot
    /// see a triangle sweeping past a vertex that stays put (pinned in
    /// `the_chord_count_misses_a_sheet_sweeping_past_static_vertices`).
    #[cfg(test)]
    fn crossing_premise(&self, start: &[Vec3Fix]) -> (usize, usize, usize) {
        let mut chords = 0usize;
        for (i, (&from, &to)) in start.iter().zip(&self.positions).enumerate() {
            for t in &self.triangles {
                if t.contains(&i) {
                    continue;
                }
                let (a, b, c) = (
                    self.positions[t[0]],
                    self.positions[t[1]],
                    self.positions[t[2]],
                );
                if segment_pierces_triangle(from, to, a, b, c).is_some() {
                    chords += 1;
                }
            }
        }
        (
            self.zone_pairs(start).len(),
            self.sampled_vf_crossings(start, PREMISE_SAMPLES),
            chords,
        )
    }

    /// Test-only count of vertex–triangle crossings over the frame `start → positions`,
    /// independent of the continuous test and of the chord test: every vertex against every
    /// triangle that does not contain it (brute force, no grid), all four points moving
    /// linearly, sampled at `t = k / samples`, `k = 0..=samples`. The side of the vertex is
    /// the sign of `det(b − a, c − a, p − a)` and "inside" is the sign agreement of the three
    /// edge tests `((e_{j+1} − e_j) × (p − e_j)) · n` against the face normal `n`; both are
    /// computed exactly on the raw `Fix128` integers scaled by `samples` (`num_bigint`), so
    /// the sampled positions are exact and so is every sign. A crossing is a change of side
    /// between two consecutive samples with a non-zero side (samples whose volume is exactly
    /// zero are skipped, so a touch-and-continue across them is counted as a candidate) where
    /// the vertex is inside the triangle at both bracketing samples.
    ///
    /// Exact for net crossings (side at `t = 0` differs from side at `t = 1`) of a vertex that
    /// stays away from the triangle's edges; a lower bound otherwise (two crossings between
    /// two samples cancel). A crossing whose bracketing samples disagree on "inside" lies
    /// within one sample's relative motion of an edge: the count refuses it (panics), so a
    /// scene must keep its crossing point more than `Δ = max relative displacement / samples`
    /// from the edges, and asserts that. Vertex–triangle only: edge–edge passes are not
    /// counted.
    #[cfg(test)]
    fn sampled_vf_crossings(&self, start: &[Vec3Fix], samples: u32) -> usize {
        let n = self.particle_count().min(start.len());
        let mut count = 0usize;
        for p in 0..n {
            for &t in &self.triangles {
                if t.contains(&p) {
                    continue;
                }
                let mut last: Option<(i8, bool)> = None;
                for k in 0..=samples {
                    let at = |i: usize| scaled_sample(start[i], self.positions[i], k, samples);
                    let (side, inside) =
                        exact_vf_probe_scaled(&at(p), &at(t[0]), &at(t[1]), &at(t[2]));
                    if side == 0 {
                        continue;
                    }
                    if let Some((s0, in0)) = last {
                        if s0 != side {
                            assert!(
                                in0 == inside,
                                "sampled_vf_crossings: vertex {p} against {t:?} changes side near an edge between samples (more samples, or move the crossing)"
                            );
                            if inside {
                                count += 1;
                            }
                        }
                    }
                    last = Some((side, inside));
                }
            }
        }
        count
    }

    /// Test-only end-pose check that pairs with [`Self::sampled_vf_crossings`] in every
    /// "no crossing left" assertion: vertex–triangle pairs whose vertex starts strictly on
    /// one side of the triangle's plane (exact `orient3d` on the start pose) and ends strictly
    /// on the other while inside the triangle (exact predicates on the end pose). It looks at
    /// the two poses only, never at the path between them, so it bounds the crossings from
    /// above: 0 here means no vertex ends crossed, a positive count does not certify one.
    #[cfg(test)]
    fn end_pose_wrong_side(&self, start: &[Vec3Fix]) -> usize {
        let n = self.particle_count().min(start.len());
        let mut count = 0usize;
        for p in 0..n {
            for &t in &self.triangles {
                if t.contains(&p) {
                    continue;
                }
                let pose = |x: &[Vec3Fix]| exact_vf_probe(x[p], x[t[0]], x[t[1]], x[t[2]]);
                let ((s0, _), (s1, inside1)) = (pose(start), pose(&self.positions));
                if s0 != 0 && s1 == -s0 && inside1 {
                    count += 1;
                }
            }
        }
        count
    }

    /// The self-intersection keys of the frame `start → positions`.
    ///
    /// # MODEL
    ///
    /// A key names one intersection segment of a triangle pair `(A, B)` at one pose
    /// ([`tri_pair_key`]): a vertex poking through a triangle, an edge pair, a fold through
    /// a neighbour, or (not in general position) the pair itself. The keys of a frame are
    ///
    /// - **new**: end-pose keys found next to a continuous-test hit and absent from the
    ///   start pose. A vertex–triangle hit `(p, T)` looks at the edges incident to `p`
    ///   against `T` and its 1-ring (the triangles sharing a vertex with `T`); an edge–edge
    ///   hit `(e1, e2)` looks at each edge against the triangles incident to the other
    ///   edge's endpoints. The continuous test runs with `delta = 0` (a crossing is a sign
    ///   change, not proximity) and `eps_b = h / 1024`, `h` the self-contact distance
    ///   (never below `2^-40`); a near miss inside `eps_b` reports a hit, which only adds a
    ///   neighbourhood to look in, never a key by itself. A `Capped` pair counts as a hit.
    /// - **carried**: keys of a global static scan of `start` that a global static scan of
    ///   the end pose still holds.
    ///
    /// Each new key carries the vertices of the first hit, in hit order, that found it.
    #[cfg(test)]
    fn self_contact_keys(&self, start: &[Vec3Fix]) -> SelfContactKeys {
        let n = self.particle_count();
        // a particle without a recorded start did not move in this frame
        let from: Vec<Vec3Fix> = (0..n)
            .map(|i| start.get(i).copied().unwrap_or(self.positions[i]))
            .collect();
        let before = self.static_self_keys(&from);
        let after = self.static_self_keys(&self.positions);
        let carried: Vec<SelfKey> = before.intersection(&after).copied().collect();

        let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (k, t) in self.triangles.iter().enumerate() {
            for &v in t {
                vert_tris[v].push(k);
            }
        }
        let ring = |vs: &[usize]| {
            let mut r: Vec<usize> = vs
                .iter()
                .flat_map(|&v| vert_tris[v].iter().copied())
                .collect();
            r.sort_unstable();
            r.dedup();
            r
        };
        let pos = &self.positions;
        let mut new: BTreeMap<SelfKey, [usize; 4]> = BTreeMap::new();
        let mut look = |edge: [usize; 2], sides: &[usize], near: &[usize], quad: [usize; 4]| {
            for &a in sides {
                for &b in near {
                    if a == b
                        || edge_pierces_triangle(pos, edge, self.triangles[b]) == StaticPierce::No
                    {
                        continue;
                    }
                    if let Some(key) = tri_pair_key(pos, a, self.triangles[a], b, self.triangles[b])
                    {
                        if !before.contains(&key) {
                            new.entry(key).or_insert(quad);
                        }
                    }
                }
            }
        };

        let hits = self.self_contact_hits(&from);
        for &(quad, is_vf) in &hits {
            if is_vf {
                let [p, t0, t1, t2] = quad;
                let near = ring(&[t0, t1, t2]);
                for &a in &vert_tris[p] {
                    let ta = self.triangles[a];
                    for &q in &ta {
                        if q != p {
                            look([p, q], &[a], &near, quad);
                        }
                    }
                }
            } else {
                let [i0, i1, j0, j1] = quad;
                let sides = |a: usize, b: usize| -> Vec<usize> {
                    vert_tris[a]
                        .iter()
                        .copied()
                        .filter(|k| vert_tris[b].contains(k))
                        .collect()
                };
                let (s1, s2) = (sides(i0, i1), sides(j0, j1));
                look([i0, i1], &s1, &ring(&[j0, j1]), quad);
                look([j0, j1], &s2, &ring(&[i0, i1]), quad);
            }
        }
        SelfContactKeys {
            new: new.into_iter().collect(),
            carried,
        }
    }

    /// The continuous-test hits of the frame `from → positions`: every vertex–triangle pair
    /// (`[p, a, b, c]`, flag `true`) and every edge pair (`[p, q, r, s]`, flag `false`) whose
    /// test returns `Hit` or `Capped`, in scan order (vertex–triangle pairs by vertex then
    /// triangle, then edge pairs in candidate order). The test runs with `delta = 0` and
    /// `eps_b = h / 1024` (`h` the self-contact distance, never below `2^-40`), so a pair
    /// that comes within `eps_b` without crossing is a hit too; `StartsInside` and `Clear`
    /// are not hits. A pair whose four points do not move (start and end equal bit for bit)
    /// is never a hit: its test is `Clear` or `StartsInside`
    /// (`a_pair_with_zero_motion_is_clear_above_delta_and_starts_inside_at_or_below`).
    fn self_contact_hits(&self, from: &[Vec3Fix]) -> Vec<([usize; 4], bool)> {
        let n = self.particle_count().min(from.len());
        let pos = &self.positions;
        let params = ccd::CcdParams {
            delta: Fix128::ZERO,
            eps_b: max2(
                self.config.self_collision_distance / Fix128::from_int(1024),
                Fix128::from_raw(0, 1 << 24),
            ),
            t_depth: 20,
            max_boxes: 4096,
        };
        let hit = |c: ccd::Ccd| matches!(c, ccd::Ccd::Hit { .. } | ccd::Ccd::Capped { .. });
        let mut out = Vec::new();
        let tri_swept: Vec<(Vec3Fix, Vec3Fix)> = self
            .triangles
            .iter()
            .map(|t| {
                padded_bounds(
                    &[
                        from[t[0]], from[t[1]], from[t[2]], pos[t[0]], pos[t[1]], pos[t[2]],
                    ],
                    params.eps_b,
                )
            })
            .collect();
        for p in 0..n {
            let chord = padded_bounds(&[from[p], pos[p]], Fix128::ZERO);
            for (k, t) in self.triangles.iter().enumerate() {
                if t.contains(&p)
                    || boxes_disjoint(chord, tri_swept[k])
                    || self.all_pinned(&[p, t[0], t[1], t[2]])
                {
                    continue;
                }
                let m = |i: usize| [from[i], pos[i]];
                if hit(ccd::vertex_face(m(p), m(t[0]), m(t[1]), m(t[2]), &params)) {
                    out.push(([p, t[0], t[1], t[2]], true));
                }
            }
        }
        for [i0, i1, j0, j1] in self.collect_swept_edge_edge_candidates(from, params.eps_b) {
            let (i0, i1, j0, j1) = (i0 as usize, i1 as usize, j0 as usize, j1 as usize);
            let m = |i: usize| [from[i], pos[i]];
            if hit(ccd::edge_edge(m(i0), m(i1), m(j0), m(j1), &params)) {
                out.push(([i0, i1, j0, j1], false));
            }
        }
        out
    }

    /// The keys of every intersecting triangle pair at the pose `pos` (exact static test).
    fn static_self_keys(&self, pos: &[Vec3Fix]) -> BTreeSet<SelfKey> {
        let mut out = BTreeSet::new();
        if self.triangles.is_empty() {
            return out;
        }
        let mut grid = CrossingGrid::new(pos, &self.triangles, &[], Fix128::ZERO);
        for (ia, &ta) in self.triangles.iter().enumerate() {
            let bx = grid.tri_box[ia];
            for ib in grid.query(true, bx, &[]) {
                let ib = ib as usize;
                if ib <= ia || boxes_disjoint(bx, grid.tri_box[ib]) {
                    continue;
                }
                if let Some(key) = tri_pair_key(pos, ia, ta, ib, self.triangles[ib]) {
                    out.insert(key);
                }
            }
        }
        out
    }

    /// The frame's self-crossings in two halves, each a full geometric scan that uses no
    /// continuous-test hit: see [`SelfCrossingCounts`].
    #[must_use]
    pub fn self_contact_crossing_counts(&self, start: &[Vec3Fix]) -> SelfCrossingCounts {
        let n = self.particle_count();
        // a particle without a recorded start did not move in this frame
        let from: Vec<Vec3Fix> = (0..n)
            .map(|i| start.get(i).copied().unwrap_or(self.positions[i]))
            .collect();
        let before = self.static_self_keys(&from);
        let after = self.static_self_keys(&self.positions);
        let scan = self.self_contact_frame_scan(&from, None);
        let state: BTreeSet<SelfKey> = after.difference(&before).copied().collect();
        // an event on a key crossed at the start un-crosses a carried crossing (an odd
        // meeting count flips the side): printed apart, never a new crossing
        // an event flips its pair's side: F = the vertex-triangle / edge-edge keys of
        // K_before Δ K_after, matched against K_event in both directions
        let flipped: BTreeSet<SelfKey> = before
            .symmetric_difference(&after)
            .filter(|k| k[0] == KEY_VERTEX_TRIANGLE || k[0] == KEY_EDGE_EDGE)
            .copied()
            .collect();
        let new_events: BTreeSet<SelfKey> = scan.keys.difference(&before).copied().collect();
        SelfCrossingCounts {
            events: new_events.len(),
            new_intersections: state.len(),
            crossings: new_events.union(&state).count(),
            uncrossings: scan.keys.intersection(&before).count(),
            events_without_flip: scan.keys.difference(&flipped).count(),
            flips_without_event: flipped.difference(&scan.keys).count(),
            coplanar_edge_pairs: scan.coplanar,
            undecided_edge_pairs: scan.undecided,
            degenerate_edges: scan.zero_length,
            degenerate_triangles: scan.degenerate_triangles,
            coplanar_vertex_faces: scan.coplanar_faces,
        }
    }

    /// Number of self-crossings of the frame `start → positions`: the sum of the two halves
    /// of [`Self::self_contact_crossing_counts`] (frame events, and end-pose intersections
    /// absent from the start pose). `0` means no chord pierced a non-incident triangle and
    /// ended past it, no edge pair met and ended on the far side, and the end pose holds no
    /// intersection the start pose did not. A positive value counts events and
    /// intersection segments together; the halves say which.
    ///
    /// Both halves are stated at the end of the frame: a pair that passes through and comes
    /// back inside one frame is counted by neither
    /// (`a_pair_that_crosses_and_returns_inside_one_interval_is_not_counted`).
    #[must_use]
    pub fn remaining_self_contact_crossings(&self, start: &[Vec3Fix]) -> usize {
        self.self_contact_crossing_counts(start).total()
    }

    /// The event list of [`Self::self_contact_frame_scan`], each with its kind.
    #[cfg(test)]
    fn self_contact_frame_events(&self, from: &[Vec3Fix]) -> Vec<(EventKind, [usize; 4])> {
        let mut events = Vec::new();
        let _ = self.self_contact_frame_scan(from, Some(&mut events));
        events
    }

    /// Every (triangle, vertex) pair whose boxes over the frame `from → positions` overlap:
    /// the vertex's box is the per-axis min/max of its two poses, the triangle's the
    /// per-axis min/max of its six (start and end poses of its three vertices). A superset
    /// of the pairs that meet: at a meeting instant `t*` every point lies on its own
    /// start-end segment, so inside its own box, and `p(t*)` is a convex combination of
    /// `a(t*)`, `b(t*)`, `c(t*)`, so inside the triangle's box too. (The set union of the
    /// start box and the end box is not enough: when the two are apart, `a(t*)` lies
    /// between them.) Sweep and prune on x; pairs sorted by (triangle, vertex).
    fn vertex_face_candidates(&self, from: &[Vec3Fix], n: usize) -> Vec<(usize, usize)> {
        let vbox: Vec<(Vec3Fix, Vec3Fix)> = (0..n)
            .map(|i| padded_bounds(&[from[i], self.positions[i]], Fix128::ZERO))
            .collect();
        let tbox: Vec<Option<(Vec3Fix, Vec3Fix)>> = self
            .triangles
            .iter()
            .map(|t| {
                (t[0] < n && t[1] < n && t[2] < n).then(|| {
                    padded_bounds(
                        &[
                            from[t[0]],
                            from[t[1]],
                            from[t[2]],
                            self.positions[t[0]],
                            self.positions[t[1]],
                            self.positions[t[2]],
                        ],
                        Fix128::ZERO,
                    )
                })
            })
            .collect();
        // (lo.x, is_vertex, index); a triangle and a vertex that start at one x both see
        // the other active
        let mut order: Vec<(Fix128, bool, usize)> = (0..n)
            .map(|i| (vbox[i].0.x, true, i))
            .chain(
                tbox.iter()
                    .enumerate()
                    .filter_map(|(k, b)| b.map(|b| (b.0.x, false, k))),
            )
            .collect();
        order.sort_unstable();
        let (mut live_v, mut live_t): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
        let mut out = Vec::new();
        for (x, is_vertex, idx) in order {
            live_v.retain(|&i| vbox[i].1.x >= x);
            live_t.retain(|&k| tbox[k].is_some_and(|b| b.1.x >= x));
            if is_vertex {
                for &k in &live_t {
                    if tbox[k].is_some_and(|b| !boxes_disjoint(vbox[idx], b)) {
                        out.push((k, idx));
                    }
                }
                live_v.push(idx);
            } else if let Some(b) = tbox[idx] {
                for &i in &live_v {
                    if !boxes_disjoint(vbox[i], b) {
                        out.push((idx, i));
                    }
                }
                live_t.push(idx);
            }
        }
        out.sort_unstable();
        out
    }

    /// The frame's self-crossing events over `from → positions`, each with its kind and the
    /// vertices it involves:
    /// - [`EventKind::VertexFace`] `[i, a, b, c]`: vertex `i` and a triangle not holding it
    ///   share a point an odd number of times (with multiplicity) in the frame interval
    ///   `(0, 1]`, every point moving linearly, the triangle too
    ///   (`edge_meet::vertex_face_meet`, exact);
    /// - [`EventKind::EdgeEdge`] `[p, q, r, s]`: a non-adjacent edge pair that shares a point
    ///   an odd number of times in `(0, 1]` (`edge_meet::edge_pair_meet`, exact).
    ///
    /// Vertex-triangle pairs come from [`Self::vertex_face_candidates`], edge pairs from every
    /// pair whose swept boxes meet; no continuous-test hit and no predicate of the repair
    /// selects or decides a pair. Pairs coplanar for the whole frame, and pairs past the
    /// exact test's width bound, are counted apart.
    ///
    /// With `events`, the events are also written there (vertex-face first, then edge pairs
    /// in candidate order).
    fn self_contact_frame_scan(
        &self,
        from: &[Vec3Fix],
        mut events: Option<&mut Vec<(EventKind, [usize; 4])>>,
    ) -> FrameEventScan {
        let n = self.particle_count().min(from.len());
        let (mut coplanar, mut undecided, mut zero_length) = (0usize, 0usize, 0usize);
        let (mut degenerate_triangles, mut coplanar_faces) = (0usize, 0usize);
        let mut meter = edge_meet::Meter::default();
        let id = |v: usize| v as u32;
        let sorted2 = |a: usize, b: usize| [id(a.min(b)), id(a.max(b))];
        // the event keys, in the state half's key space (a vertex through a triangle, an edge
        // pair), so that an event that leaves its intersection is one crossing
        let mut keys: BTreeSet<SelfKey> = BTreeSet::new();
        for (k, i) in self.vertex_face_candidates(from, n) {
            let tri = self.triangles[k];
            if i == tri[0] || i == tri[1] || i == tri[2] {
                continue;
            }
            let pose = |v: usize| (from[v], self.positions[v]);
            match edge_meet::vertex_face_meet(
                pose(i),
                pose(tri[0]),
                pose(tri[1]),
                pose(tri[2]),
                &mut meter,
            ) {
                Ok(face) => {
                    degenerate_triangles += usize::from(face.zero_area);
                    match face.meet {
                        edge_meet::EdgeMeet::Event => {
                            let mut t = [id(tri[0]), id(tri[1]), id(tri[2])];
                            t.sort_unstable();
                            keys.insert([KEY_VERTEX_TRIANGLE, id(i), t[0], t[1], t[2], 0]);
                            if let Some(e) = events.as_deref_mut() {
                                e.push((EventKind::VertexFace, [i, tri[0], tri[1], tri[2]]));
                            }
                        }
                        edge_meet::EdgeMeet::NoEvent => {}
                        edge_meet::EdgeMeet::Coplanar => coplanar_faces += 1,
                    }
                }
                Err(edge_meet::EdgeMeetError::WidthExceeded) => undecided += 1,
            }
        }
        let thickness = self.config.self_collision_distance;
        for [i0, i1, j0, j1] in self.collect_swept_edge_edge_candidates(from, thickness) {
            let (i0, i1, j0, j1) = (i0 as usize, i1 as usize, j0 as usize, j1 as usize);
            match edge_meet::edge_pair_meet(
                (from[i0], self.positions[i0]),
                (from[i1], self.positions[i1]),
                (from[j0], self.positions[j0]),
                (from[j1], self.positions[j1]),
                &mut meter,
            ) {
                Ok(pair) => {
                    zero_length += usize::from(pair.zero_length);
                    match pair.meet {
                        edge_meet::EdgeMeet::Event => {
                            let ([a0, a1], [b0, b1]) = (sorted2(i0, i1), sorted2(j0, j1));
                            let (lo, hi) = if [a0, a1] <= [b0, b1] {
                                ([a0, a1], [b0, b1])
                            } else {
                                ([b0, b1], [a0, a1])
                            };
                            keys.insert([KEY_EDGE_EDGE, lo[0], lo[1], hi[0], hi[1], 0]);
                            if let Some(e) = events.as_deref_mut() {
                                e.push((EventKind::EdgeEdge, [i0, i1, j0, j1]));
                            }
                        }
                        edge_meet::EdgeMeet::NoEvent => {}
                        edge_meet::EdgeMeet::Coplanar => coplanar += 1,
                    }
                }
                Err(edge_meet::EdgeMeetError::WidthExceeded) => undecided += 1,
            }
        }
        FrameEventScan {
            keys,
            coplanar,
            undecided,
            zero_length,
            degenerate_triangles,
            coplanar_faces,
        }
    }

    /// Resolve SDF collisions for all particles
    #[cfg(feature = "std")]
    #[inline(always)]
    fn resolve_sdf_collisions(&mut self, sdf_colliders: &[SdfCollider]) {
        let thickness = self.config.thickness.to_f32();

        for i in 0..self.particle_count() {
            if self.inv_masses[i].is_zero() {
                continue;
            }

            for sdf in sdf_colliders {
                let (lx, ly, lz) = sdf.world_to_local(self.positions[i]);
                let dist = sdf.field.distance(lx, ly, lz) * sdf.scale_f32;

                if dist < thickness {
                    let (nx, ny, nz) = sdf.field.normal(lx, ly, lz);
                    let normal = sdf.local_normal_to_world(nx, ny, nz);
                    let push = Fix128::from_f32(thickness - dist);

                    self.positions[i] = self.positions[i] + normal * push;

                    // Friction
                    let vel = self.velocities[i];
                    let vn = normal * vel.dot(normal);
                    let vt = vel - vn;
                    self.velocities[i] = vt * (Fix128::ONE - self.config.sdf_friction);
                }
            }
        }
    }

    /// Compute per-triangle normals (for rendering)
    #[must_use]
    pub fn compute_normals(&self) -> Vec<Vec3Fix> {
        let mut normals = vec![Vec3Fix::ZERO; self.particle_count()];

        for tri in &self.triangles {
            let e1 = self.positions[tri[1]] - self.positions[tri[0]];
            let e2 = self.positions[tri[2]] - self.positions[tri[0]];
            let face_normal = e1.cross(e2);

            normals[tri[0]] = normals[tri[0]] + face_normal;
            normals[tri[1]] = normals[tri[1]] + face_normal;
            normals[tri[2]] = normals[tri[2]] + face_normal;
        }

        for n in &mut normals {
            *n = n.normalize();
        }

        normals
    }
}

impl Cloth {
    /// A cloth cut from a planar outline: the lattice points of `desc.spacing` inside the
    /// even-odd fill or within `spacing / 2` of the outline, a cell's two triangles when all
    /// three corners are kept, the rest shape = the lattice, the rest tether of `desc`, and
    /// the exact sleep on. Strokes thinner than the spacing keep no triangle.
    ///
    /// # Errors
    ///
    /// [`OutlineError`] when the outline, spacing or mass is unusable, or no
    /// triangle is kept.
    pub fn from_outline(desc: &OutlineDesc) -> Result<Self, OutlineError> {
        let contours: Vec<&[[Fix128; 2]]> = desc
            .contours
            .iter()
            .filter(|c| c.len() >= 3)
            .map(Vec::as_slice)
            .collect();
        if contours.is_empty() {
            return Err(OutlineError::EmptyOutline);
        }
        if desc.spacing.is_negative() || desc.spacing.is_zero() {
            return Err(OutlineError::SpacingNotPositive);
        }
        if desc.mass_per_particle.is_negative() || desc.mass_per_particle.is_zero() {
            return Err(OutlineError::MassNotPositive);
        }
        let (mut lo, mut hi) = (contours[0][0], contours[0][0]);
        for c in &contours {
            for p in c.iter() {
                for k in 0..2 {
                    if p[k] < lo[k] {
                        lo[k] = p[k];
                    }
                    if p[k] > hi[k] {
                        hi[k] = p[k];
                    }
                }
            }
        }
        let s = desc.spacing;
        let count = |span: Fix128| -> usize {
            // lattice points lo, lo + s, … while ≤ hi
            let mut n = 1usize;
            let mut x = s;
            while x <= span {
                n += 1;
                x = x + s;
            }
            n
        };
        let (nx, ny) = (count(hi[0] - lo[0]), count(hi[1] - lo[1]));
        let half = s.half();
        let r2 = half * half;
        // kept lattice points, row-major; `index[j * nx + i]` is the particle index or usize::MAX
        let mut index = Vec::with_capacity(nx * ny);
        let mut lattice: Vec<[Fix128; 2]> = Vec::new();
        for j in 0..ny {
            let y = lo[1] + s * Fix128::from_int(j as i64);
            for i in 0..nx {
                let x = lo[0] + s * Fix128::from_int(i as i64);
                let p = [x, y];
                let keep = inside_even_odd(p, &contours) || within_of_outline(p, &contours, r2);
                if keep {
                    index.push(lattice.len());
                    lattice.push(p);
                } else {
                    index.push(usize::MAX);
                }
            }
        }
        let mut triangles: Vec<[usize; 3]> = Vec::new();
        for j in 0..ny.saturating_sub(1) {
            for i in 0..nx.saturating_sub(1) {
                let k00 = index[j * nx + i];
                let k10 = index[j * nx + i + 1];
                let k01 = index[(j + 1) * nx + i];
                let k11 = index[(j + 1) * nx + i + 1];
                if k00 != usize::MAX && k10 != usize::MAX && k01 != usize::MAX {
                    triangles.push([k00, k10, k01]);
                }
                if k10 != usize::MAX && k11 != usize::MAX && k01 != usize::MAX {
                    triangles.push([k10, k11, k01]);
                }
            }
        }
        if triangles.is_empty() {
            return Err(OutlineError::NoTriangles);
        }
        // drop the particles no triangle uses, keeping the order
        let mut used = vec![false; lattice.len()];
        for t in &triangles {
            for &k in t {
                used[k] = true;
            }
        }
        let mut remap = vec![usize::MAX; lattice.len()];
        let mut positions = Vec::new();
        for (k, p) in lattice.iter().enumerate() {
            if used[k] {
                remap[k] = positions.len();
                positions.push(desc.origin + desc.u * p[0] + desc.v * p[1]);
            }
        }
        for t in &mut triangles {
            for k in t.iter_mut() {
                *k = remap[*k];
            }
        }
        let inv_mass = Fix128::ONE / desc.mass_per_particle;
        let mut cloth = Cloth::from_mesh(positions, triangles, inv_mass);
        cloth.config = desc.config;
        let rest = cloth.positions.clone();
        cloth
            .set_rest_positions(&rest)
            .expect("rest positions are the particles");
        if let Some((k, c)) = desc.tether {
            cloth.set_rest_tether(k, c);
        }
        cloth.set_sleep(true);
        Ok(cloth)
    }

    /// The grabs holding this cloth, in the order they were taken.
    #[must_use]
    pub fn grabs(&self) -> &[Grab] {
        &self.grabs
    }

    /// The particle a grab holds, if the grab is on this cloth.
    #[must_use]
    pub fn grab_particle(&self, id: GrabId) -> Option<usize> {
        self.grabs.iter().find(|g| g.id == id).map(|g| g.particle)
    }

    /// `dt` of the last step (zero before any).
    #[must_use]
    pub fn last_dt(&self) -> Fix128 {
        self.last_dt
    }

    /// Restore path: the grabs and the last step's `dt` as saved.
    pub(crate) fn set_grab_state(&mut self, grabs: Vec<Grab>, last_dt: Fix128) {
        self.grabs = grabs;
        self.last_dt = last_dt;
    }

    /// Nearest particle to `point` within `reach` that no grab holds (ties: the lowest
    /// index), or `None`.
    #[must_use]
    pub fn nearest_free(&self, point: Vec3Fix, reach: Fix128) -> Option<usize> {
        let mut best: Option<(usize, Fix128)> = None;
        for (i, p) in self.positions.iter().enumerate() {
            if self.grabs.iter().any(|g| g.particle == i) {
                continue;
            }
            let d = (*p - point).length();
            if d <= reach && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((i, d));
            }
        }
        best.map(|(i, _)| i)
    }

    /// Pin the nearest free particle within `reach` of `point` to a pointer under `id`
    /// (ids are the caller's; [`PhysicsWorld::cloth_grab`](crate::solver::PhysicsWorld::cloth_grab)
    /// hands out world-unique ones). The next step places the particle at the pointer.
    pub fn grab(&mut self, id: GrabId, point: Vec3Fix, reach: Fix128) -> Option<GrabId> {
        let particle = self.nearest_free(point, reach)?;
        self.pin(particle);
        self.grabs.push(Grab {
            id,
            particle,
            target: point,
            applied: [point, point],
        });
        Some(id)
    }

    /// Move grab `id`'s pointer; `false` when no grab has that id.
    pub fn move_grab(&mut self, id: GrabId, point: Vec3Fix) -> bool {
        match self.grabs.iter_mut().find(|g| g.id == id) {
            Some(g) => {
                g.target = point;
                true
            }
            None => false,
        }
    }

    /// Release grab `id`: the particle gets its mass back and the pointer's velocity over
    /// the last step, `(target applied at the last step − target applied at the step
    /// before) / dt` (zero before any step); `false` when no grab has that id.
    pub fn release_grab(&mut self, id: GrabId) -> bool {
        self.release_grab_inner(id, None)
    }

    /// Release grab `id` giving the particle exactly `velocity`.
    pub fn release_grab_with_velocity(&mut self, id: GrabId, velocity: Vec3Fix) -> bool {
        self.release_grab_inner(id, Some(velocity))
    }

    fn release_grab_inner(&mut self, id: GrabId, velocity: Option<Vec3Fix>) -> bool {
        let Some(k) = self.grabs.iter().position(|g| g.id == id) else {
            return false;
        };
        let g = self.grabs.remove(k);
        self.unpin(g.particle);
        let v = velocity.unwrap_or_else(|| {
            if self.last_dt.is_zero() {
                Vec3Fix::ZERO
            } else {
                (g.applied[0] - g.applied[1]) / self.last_dt
            }
        });
        self.velocities[g.particle] = v;
        true
    }

    /// Whether this cloth holds grab `id`.
    #[must_use]
    pub fn has_grab(&self, id: GrabId) -> bool {
        self.grabs.iter().any(|g| g.id == id)
    }

    /// Place every grabbed particle at its pointer (position, previous position; velocity
    /// zero) before a step.
    fn place_grabs(&mut self) {
        for g in &self.grabs {
            let i = g.particle;
            self.positions[i] = g.target;
            self.prev_positions[i] = g.target;
            self.velocities[i] = Vec3Fix::ZERO;
        }
    }

    /// Record the targets a step applied and its `dt` (the throw velocity reads them).
    fn record_grabs(&mut self, dt: Fix128) {
        for g in &mut self.grabs {
            g.applied = [g.target, g.applied[0]];
        }
        self.last_dt = dt;
    }
}

impl Cloth {
    /// Domain separation of [`Self::state_digest`]: the SHA-256 of the text
    /// `alice-physics/cloth-digest/v1`, as 32 fixed bytes (the text is not in the binary).
    pub const CLOTH_DIGEST_DOMAIN: [u8; 32] = [
        0x9c, 0x4d, 0x6b, 0x74, 0xbf, 0xe7, 0x55, 0x82, 0x30, 0x59, 0x70, 0xba, 0xcb, 0x02, 0x44,
        0x93, 0xaf, 0xda, 0x3e, 0x7e, 0xa1, 0xc1, 0x6e, 0x2c, 0xfe, 0x50, 0x48, 0x32, 0x9a, 0xe8,
        0x13, 0xa9,
    ];

    /// Every piece of state a step reads or writes, as one little-endian byte string:
    /// `particles: u64`, positions / previous positions / velocities (`Vec3Fix` each, 48
    /// bytes) and inverse masses (`Fix128`, 16 bytes), `triangles: u64` then `u64 × 3`
    /// each, `pinned: u64` then `u64` each, `pin_released: u64` then (`u64`, `Fix128`)
    /// each, `wind`, the configuration (`iterations: u64`, `substeps: u64`, `gravity`,
    /// `damping`, `stretch_compliance`, `bend_compliance`, `sdf_friction`, `thickness`,
    /// `self_collision: u8`, `self_collision_distance`), a flag byte (bit 0 the rest
    /// tether, bit 1 the area constraint), then `stiffness`, `damping` when the tether is
    /// on and `compliance`, `areas: u64`, `Fix128` each when the area constraint is on, `rest: u64` then `Vec3Fix` each, `grabs: u64` then
    /// per grab `id: u32`, `particle: u64`, `target`, the two applied targets, then
    /// `last_dt`. This is the cloth's section of
    /// [`PhysicsWorld::snapshot_world`](crate::solver::PhysicsWorld::snapshot_world).
    /// Not included: the exact sleep's flag and snapshot (they change no bit) and the
    /// edge / bend constraints (a function of the triangles and the rest shape).
    pub fn write_state(&self, out: &mut Vec<u8>) {
        let u = |out: &mut Vec<u8>, n: usize| out.extend_from_slice(&(n as u64).to_le_bytes());
        u(out, self.positions.len());
        for p in &self.positions {
            push_vec3(out, *p);
        }
        for p in &self.prev_positions {
            push_vec3(out, *p);
        }
        for v in &self.velocities {
            push_vec3(out, *v);
        }
        for m in &self.inv_masses {
            push_fix(out, *m);
        }
        u(out, self.triangles.len());
        for t in &self.triangles {
            for &k in t {
                u(out, k);
            }
        }
        u(out, self.pinned.len());
        for &i in &self.pinned {
            u(out, i);
        }
        u(out, self.pin_released.len());
        for &(i, m) in &self.pin_released {
            u(out, i);
            push_fix(out, m);
        }
        push_vec3(out, self.wind);
        u(out, self.config.iterations);
        u(out, self.config.substeps);
        push_vec3(out, self.config.gravity);
        push_fix(out, self.config.damping);
        push_fix(out, self.config.stretch_compliance);
        push_fix(out, self.config.bend_compliance);
        push_fix(out, self.config.sdf_friction);
        push_fix(out, self.config.thickness);
        out.push(u8::from(self.config.self_collision));
        push_fix(out, self.config.self_collision_distance);
        // bit 0: tether, bit 1: area constraint (a cloth without one writes the byte as
        // before the area constraint existed)
        // bit 2: particles written between steps (a cloth with none writes the byte and the
        // sections as before the bit existed)
        // bit 3: targets given to `move_pin` since the last step (likewise)
        let pending = self.pending_writes();
        let flags = u8::from(self.rest_tether.is_some())
            | (u8::from(self.area.is_some()) << 1)
            | (u8::from(!pending.is_empty()) << 2)
            | (u8::from(!self.pin_moves.is_empty()) << 3);
        out.push(flags);
        if let Some(t) = self.rest_tether {
            push_fix(out, t.stiffness);
            push_fix(out, t.damping);
        }
        if let Some(a) = &self.area {
            push_fix(out, a.compliance);
            u(out, a.rest_areas.len());
            for &r in &a.rest_areas {
                push_fix(out, r);
            }
        }
        if !pending.is_empty() {
            u(out, pending.len());
            for &(i, end) in &pending {
                u(out, i);
                push_vec3(out, end);
            }
        }
        if !self.pin_moves.is_empty() {
            u(out, self.pin_moves.len());
            for &(i, to) in &self.pin_moves {
                u(out, i);
                push_vec3(out, to);
            }
        }
        u(out, self.rest_positions.len());
        for p in &self.rest_positions {
            push_vec3(out, *p);
        }
        u(out, self.grabs.len());
        for g in &self.grabs {
            out.extend_from_slice(&g.id.0.to_le_bytes());
            u(out, g.particle);
            push_vec3(out, g.target);
            push_vec3(out, g.applied[0]);
            push_vec3(out, g.applied[1]);
        }
        push_fix(out, self.last_dt);
    }

    /// [`Self::write_state`] as a new vector.
    #[must_use]
    pub fn state_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.write_state(&mut out);
        out
    }

    /// SHA-256 of [`Self::CLOTH_DIGEST_DOMAIN`] followed by [`Self::state_bytes`]: one
    /// value two runs agree on exactly when their cloths are in the same state under
    /// the same configuration, for a replay to be checked by its result. An independent
    /// implementation recomputes it with any SHA-256.
    #[must_use]
    pub fn state_digest(&self) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(Self::CLOTH_DIGEST_DOMAIN);
        h.update(self.state_bytes());
        h.finalize().into()
    }

    /// FNV-1a 64 of what the rollback blob does not carry: triangles, rest shape,
    /// configuration, tether.
    pub(crate) fn structure_hash(&self) -> u64 {
        let c = self;
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        fold(&mut h, &(c.triangles.len() as u64).to_le_bytes());
        for t in &c.triangles {
            for &k in t {
                fold(&mut h, &(k as u64).to_le_bytes());
            }
        }
        fold(&mut h, &(c.rest_positions().len() as u64).to_le_bytes());
        for p in c.rest_positions() {
            fold_vec3(&mut h, *p);
        }
        fold(&mut h, &(c.config.iterations as u64).to_le_bytes());
        fold(&mut h, &(c.config.substeps as u64).to_le_bytes());
        fold_vec3(&mut h, c.config.gravity);
        fold_fix(&mut h, c.config.damping);
        fold_fix(&mut h, c.config.stretch_compliance);
        fold_fix(&mut h, c.config.bend_compliance);
        fold_fix(&mut h, c.config.sdf_friction);
        fold_fix(&mut h, c.config.thickness);
        fold(&mut h, &[u8::from(c.config.self_collision)]);
        fold_fix(&mut h, c.config.self_collision_distance);
        let flags = u8::from(c.rest_tether.is_some()) | (u8::from(c.area.is_some()) << 1);
        fold(&mut h, &[flags]);
        if let Some((k, d)) = c.rest_tether() {
            fold_fix(&mut h, k);
            fold_fix(&mut h, d);
        }
        if let Some(a) = &c.area {
            fold_fix(&mut h, a.compliance);
            fold(&mut h, &(a.rest_areas.len() as u64).to_le_bytes());
            for &r in &a.rest_areas {
                fold_fix(&mut h, r);
            }
        }
        h
    }

    /// Append this body's motion state to a rollback blob
    /// ([`PhysicsWorld::serialize_state`](crate::solver::PhysicsWorld::serialize_state)):
    /// particle count `u32`, [`Self::structure_hash`] `u64`, per particle position /
    /// previous position / velocity / inverse mass, the pinned list, the inverse masses
    /// pins replaced, the grabs, `last_dt`. The sleep flag is not carried (it changes
    /// no bit): a restored body has the exact sleep on. With `with_pending` the
    /// particles written between steps follow (`u64` count, then ascending index `u64`
    /// and where the last step ended it); a format without them (an empty list) writes
    /// the bytes of the format before the list existed.
    pub(crate) fn write_rollback(&self, out: &mut Vec<u8>, lists: RollbackLists) {
        let c = self;
        out.extend_from_slice(&(c.positions.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.structure_hash().to_le_bytes());
        for i in 0..c.positions.len() {
            push_vec3(out, c.positions[i]);
            push_vec3(out, c.prev_positions[i]);
            push_vec3(out, c.velocities[i]);
            push_fix(out, c.inv_masses[i]);
        }
        out.extend_from_slice(&(c.pinned.len() as u32).to_le_bytes());
        for &i in &c.pinned {
            out.extend_from_slice(&(i as u32).to_le_bytes());
        }
        out.extend_from_slice(&(c.pin_released().len() as u32).to_le_bytes());
        for &(i, m) in c.pin_released() {
            out.extend_from_slice(&(i as u32).to_le_bytes());
            push_fix(out, m);
        }
        out.extend_from_slice(&(self.grabs.len() as u32).to_le_bytes());
        for g in &self.grabs {
            out.extend_from_slice(&g.id.0.to_le_bytes());
            out.extend_from_slice(&(g.particle as u32).to_le_bytes());
            push_vec3(out, g.target);
            push_vec3(out, g.applied[0]);
            push_vec3(out, g.applied[1]);
        }
        push_fix(out, self.last_dt);
        if !lists.pending {
            return;
        }
        // the writes made between steps, `u64` count and index as in the digest
        let pending = self.pending_writes();
        out.extend_from_slice(&(pending.len() as u64).to_le_bytes());
        for &(i, end) in &pending {
            out.extend_from_slice(&(i as u64).to_le_bytes());
            push_vec3(out, end);
        }
        if !lists.pin_moves {
            return;
        }
        // the targets given to `move_pin` since the last step, likewise
        out.extend_from_slice(&(self.pin_moves.len() as u64).to_le_bytes());
        for &(i, to) in &self.pin_moves {
            out.extend_from_slice(&(i as u64).to_le_bytes());
            push_vec3(out, to);
        }
    }

    /// Read one body's section written by [`Self::write_rollback`]. With `apply`
    /// false nothing is written: the section is only checked against this body
    /// (particle count, structure hash, every index in range). Returns `None` when
    /// the blob is short, mismatched or holds an index out of range. `with_pending`
    /// says whether the section carries the list of particles written between steps;
    /// without it the cloth restores with none pending.
    pub(crate) fn read_rollback(
        &mut self,
        cur: &mut Cursor<'_>,
        apply: bool,
        lists: RollbackLists,
    ) -> Option<()> {
        let n = self.positions.len();
        if usize::try_from(cur.u32()?).ok()? != n || cur.u64()? != self.structure_hash() {
            return None;
        }
        for i in 0..n {
            let (p, q, v, m) = (cur.vec3()?, cur.vec3()?, cur.vec3()?, cur.fix()?);
            if apply {
                self.positions[i] = p;
                self.prev_positions[i] = q;
                self.velocities[i] = v;
                self.inv_masses[i] = m;
            }
        }
        let k = usize::try_from(cur.u32()?).ok()?;
        let mut pinned = Vec::with_capacity(if apply { k } else { 0 });
        for _ in 0..k {
            let i = cur.index(n)?;
            if apply {
                pinned.push(i);
            }
        }
        let k = usize::try_from(cur.u32()?).ok()?;
        let mut released = Vec::with_capacity(if apply { k } else { 0 });
        for _ in 0..k {
            let (i, m) = (cur.index(n)?, cur.fix()?);
            if apply {
                released.push((i, m));
            }
        }
        let k = usize::try_from(cur.u32()?).ok()?;
        let mut grabs = Vec::with_capacity(if apply { k } else { 0 });
        for _ in 0..k {
            let id = GrabId(cur.u32()?);
            let particle = cur.index(n)?;
            let (target, a0, a1) = (cur.vec3()?, cur.vec3()?, cur.vec3()?);
            if apply {
                grabs.push(Grab {
                    id,
                    particle,
                    target,
                    applied: [a0, a1],
                });
            }
        }
        let last_dt = cur.fix()?;
        let pending = read_index_list(cur, n, lists.pending, apply)?;
        // in range and ascending; any other content is a state the API can reach (a
        // pinned particle written again, or unpinned, after `move_pin`) and is kept as is.
        // A count of 0 is read: the solver's state writes the list for every cloth once any
        // cloth holds a target (`PhysicsWorld::serialize_state`), so a cloth without one
        // writes 0 there. A reader whose writer never emits 0 refuses it itself
        // (`ClothParticipant::check_state`).
        let moves = read_index_list(cur, n, lists.pin_moves, apply)?;
        if apply {
            self.restore_pending_writes(&pending);
            self.pin_moves = moves;
            self.pinned = pinned;
            self.pin_released = released;
            self.grabs = grabs;
            self.last_dt = last_dt;
            // a restored body wakes with the exact sleep on; if its state is the
            // fixed point the next step is the identity and puts it back to sleep
            self.set_sleep(false);
            self.set_sleep(true);
        }
        Some(())
    }
}

impl core::fmt::Debug for Cloth {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Cloth")
            .field(
                "positions",
                &format_args!("[{} items]", self.positions.len()),
            )
            .field(
                "prev_positions",
                &format_args!("[{} items]", self.prev_positions.len()),
            )
            .field(
                "velocities",
                &format_args!("[{} items]", self.velocities.len()),
            )
            .field(
                "inv_masses",
                &format_args!("[{} items]", self.inv_masses.len()),
            )
            .field(
                "triangles",
                &format_args!("[{} items]", self.triangles.len()),
            )
            .field(
                "edge_constraints",
                &format_args!("[{} items]", self.edge_constraints.len()),
            )
            .field(
                "bend_constraints",
                &format_args!("[{} items]", self.bend_constraints.len()),
            )
            .field("pinned", &format_args!("[{} items]", self.pinned.len()))
            .field("wind", &self.wind)
            .field("config", &self.config)
            .field("rest_tether", &self.rest_tether)
            .field(
                "rest_positions",
                &format_args!("[{} items]", self.rest_positions.len()),
            )
            .finish()
    }
}

/// Smaller of two `Fix128`
fn min2(a: Fix128, b: Fix128) -> Fix128 {
    if a < b {
        a
    } else {
        b
    }
}

/// Larger of two `Fix128`
fn max2(a: Fix128, b: Fix128) -> Fix128 {
    if a > b {
        a
    } else {
        b
    }
}

/// One self-intersection segment of a triangle pair, as `[kind, ids…]` (see
/// [`tri_pair_key`]); ordered lexicographically.
type SelfKey = [u32; 6];

/// `SelfKey` kind: a vertex poking through a triangle, `[0, v, t0, t1, t2, 0]`.
const KEY_VERTEX_TRIANGLE: u32 = 0;
/// `SelfKey` kind: an edge of each triangle through the other, `[1, a0, a1, b0, b1, 0]`.
const KEY_EDGE_EDGE: u32 = 1;
/// `SelfKey` kind: two triangles sharing a vertex, one edge through the other triangle,
/// `[2, e0, e1, t0, t1, t2]`.
const KEY_FOLD: u32 = 2;
/// `SelfKey` kind: an intersection not in general position (an endpoint through a vertex
/// or along an edge), keyed by the triangle pair, `[3, ia, ib, 0, 0, 0]`.
const KEY_DEGENERATE: u32 = 3;

/// The frame events of [`Cloth::self_contact_frame_scan`] and the edge pairs it set apart.
struct FrameEventScan {
    /// The events as state keys (`[KEY_VERTEX_TRIANGLE, v, tri]`, `[KEY_EDGE_EDGE, e, f]`).
    keys: BTreeSet<SelfKey>,
    coplanar: usize,
    undecided: usize,
    /// Edge pairs with a coplanar instant at which an edge had zero length.
    zero_length: usize,
    /// Vertex-triangle pairs with a coplanar instant at which the triangle had zero area.
    degenerate_triangles: usize,
    /// Vertex-triangle pairs coplanar for the whole frame.
    coplanar_faces: usize,
}

/// What kind of frame event a vertex list names (`Cloth::self_contact_frame_scan`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum EventKind {
    /// `[i, a, b, c]`: vertex `i` through triangle `abc`.
    VertexFace,
    /// `[p, q, r, s]`: edge `pq` through edge `rs`.
    EdgeEdge,
}

/// The self-crossings of a frame `start → positions` in two halves that share no code with
/// the continuous test (`Cloth::self_contact_crossing_counts`).
///
/// - `events`: chords that pierce a non-incident triangle and end past it, and edge pairs
///   that meet and end on the far side (a vertex pushed through a sheet and left below it
///   is an event and leaves no intersection in the end pose);
/// - `new_intersections`: intersecting triangle-pair keys of a full static scan of the end
///   pose that a full static scan of the start pose does not hold (a fold or an edge left
///   through a face).
///
/// Both halves are keyed alike (a vertex through a triangle, an edge pair, a fold, a
/// degenerate triangle pair), and the total is the number of distinct keys in their union,
/// leaving out keys already intersecting at the frame start: an event that leaves its
/// intersection is counted by both halves and once in the total, and an event on a carried
/// crossing (an odd meeting count un-crosses it) is printed as `uncrossings`, not counted.
/// A collapsed edge (zero length) has no edge meeting; a collapsed triangle (zero area) has
/// no plane, so a chord never crosses it (`chord_crosses_triangle` needs the chord's start
/// strictly off the triangle's plane, and every point is on a degenerate one).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SelfCrossingCounts {
    /// Frame events on keys not intersecting at the start: pierced triangles and crossed
    /// edge pairs (`K_event \ K_before`).
    pub events: usize,
    /// End-pose intersection keys absent from the start pose.
    pub new_intersections: usize,
    /// Edge pairs whose four points are coplanar for the whole frame: not events, reported
    /// apart (the state half counts what they leave at the end).
    pub coplanar_edge_pairs: usize,
    /// Vertex-triangle pairs whose four points are coplanar for the whole frame: not
    /// events, reported apart (as for edge pairs).
    pub coplanar_vertex_faces: usize,
    /// Edge pairs and vertex-triangle pairs the exact tests could not decide inside their
    /// width bound (not counted).
    pub undecided_edge_pairs: usize,
    /// Edge pairs with a coplanar instant at which one edge had zero length: a point is not
    /// a segment, so the instant is no edge meeting (not counted; a whole cloth collapsing
    /// to one point gives these and no event).
    pub degenerate_edges: usize,
    /// Vertex-triangle pairs with a coplanar instant at which the triangle had zero area:
    /// it has no plane there, so the instant is no meeting (not counted).
    pub degenerate_triangles: usize,
    /// `|(K_event \ K_before) ∪ (K_after \ K_before)|`: the distinct keys not crossed at the
    /// start that had a frame event or intersect at the end, so a pair that crosses and
    /// stays crossed is one crossing.
    pub crossings: usize,
    /// Events on keys already intersecting at the start (`K_event ∩ K_before`): an odd
    /// meeting count on a carried crossing un-crosses it. Not in [`Self::crossings`].
    pub uncrossings: usize,
    /// With `F` = the vertex-triangle and edge-edge keys of `K_before Δ K_after` (pairs that
    /// changed side): `|K_event \ F|`. The halves key one crossing by different rules (the
    /// event by the moving primitive, the state by the triangle pair's edge–triangle
    /// points), so the same crossing can carry two keys; for the total this counts twice,
    /// never zero (an over-count only).
    pub events_without_flip: usize,
    /// `|F \ K_event|`: a pair that changed side with no event, the only place an
    /// event-half under-count shows. Fold and degenerate flips are outside both numbers and
    /// reach the total through `K_after \ K_before`.
    pub flips_without_event: usize,
}

impl SelfCrossingCounts {
    /// `(events_without_flip, flips_without_event)`, both 0 when the halves agree.
    #[must_use]
    pub fn halves_disagree(&self) -> (usize, usize) {
        (self.events_without_flip, self.flips_without_event)
    }

    /// The number of crossings of the frame: [`Self::crossings`].
    #[must_use]
    pub fn total(&self) -> usize {
        self.crossings
    }
}

#[cfg(test)]
/// The self-intersection keys of one frame (`Cloth::self_contact_keys`).
struct SelfContactKeys {
    /// Keys made in the frame, each with the vertices of the continuous-test hit that found it.
    new: Vec<(SelfKey, [usize; 4])>,
    /// Keys present at the frame start and still present at its end.
    carried: Vec<SelfKey>,
}

/// How the static segment `edge` meets triangle `tri` at `pos`: the state half's own
/// exact test ([`static_pierce`]), sharing nothing with the repair. A triangle that contains
/// either endpoint of the edge is not tested (the pair shares a vertex).
fn edge_pierces_triangle(pos: &[Vec3Fix], edge: [usize; 2], tri: [usize; 3]) -> StaticPierce {
    if tri.contains(&edge[0]) || tri.contains(&edge[1]) {
        return StaticPierce::No;
    }
    static_pierce(
        pos[edge[0]],
        pos[edge[1]],
        pos[tri[0]],
        pos[tri[1]],
        pos[tri[2]],
    )
}

/// The answer of [`static_pierce`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StaticPierce {
    /// The segment does not cross the triangle (or lies in its plane: ROOT 3's coplanar rule).
    No,
    /// It crosses the triangle's interior at one point.
    Yes,
    /// It goes through an edge or a vertex of the triangle (not general position).
    Degenerate,
}

/// Whether segment `pq` crosses triangle `abc`, exactly (orientation signs only): the
/// endpoints are on strictly opposite sides of the plane, or exactly one is on it; and the
/// segment's orientations against the three edges are all `≥ 0` or all `≤ 0` (closed), a
/// zero among them meaning the crossing point is on an edge or a vertex. Both endpoints on
/// the plane is not a pierce.
fn static_pierce(p: Vec3Fix, q: Vec3Fix, a: Vec3Fix, b: Vec3Fix, c: Vec3Fix) -> StaticPierce {
    let (op, oq) = (orient3d_sign(a, b, c, p), orient3d_sign(a, b, c, q));
    if (op == 0 && oq == 0) || op * oq > 0 {
        return StaticPierce::No;
    }
    let o = [
        orient3d_sign(p, q, a, b),
        orient3d_sign(p, q, b, c),
        orient3d_sign(p, q, c, a),
    ];
    if !(o.iter().all(|&v| v >= 0) || o.iter().all(|&v| v <= 0)) {
        return StaticPierce::No;
    }
    if o.contains(&0) {
        StaticPierce::Degenerate
    } else {
        StaticPierce::Yes
    }
}

/// The key of the intersection of triangles `ta` (index `ia`) and `tb` (index `ib`) at
/// `pos`, or `None` when they do not intersect (or share an edge).
///
/// In general position two intersecting triangles meet in one segment whose two endpoints
/// are edge–triangle points: both from edges of `A` (they share a vertex `v`: key `(v, B)`),
/// both from `B` (`(w, A)`), or one from each (the edge pair). Triangles sharing a vertex
/// `s` meet in a segment from `s` to one edge–triangle point: a fold key `(e, B)`. Any other
/// count of edge–triangle points (an endpoint through a vertex or along an edge) is keyed by
/// the triangle pair. A coplanar overlap has no transversal point and is not seen here.
fn tri_pair_key(
    pos: &[Vec3Fix],
    ia: usize,
    ta: [usize; 3],
    ib: usize,
    tb: [usize; 3],
) -> Option<SelfKey> {
    let shared = ta.iter().filter(|v| tb.contains(v)).count();
    if shared >= 2 {
        return None;
    }
    let edges = |t: [usize; 3]| [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]];
    let mut degenerate_point = false;
    let mut through = |t: [usize; 3], other: [usize; 3]| -> Vec<[usize; 2]> {
        let mut out = Vec::new();
        for e in edges(t) {
            match edge_pierces_triangle(pos, e, other) {
                StaticPierce::Yes => out.push(e),
                StaticPierce::No => {}
                StaticPierce::Degenerate => degenerate_point = true,
            }
        }
        out
    };
    let (a, b) = (through(ta, tb), through(tb, ta));
    let total = a.len() + b.len();
    if total == 0 {
        return None;
    }
    let id = |v: usize| v as u32;
    let tri = |t: [usize; 3]| {
        let mut s = [id(t[0]), id(t[1]), id(t[2])];
        s.sort_unstable();
        s
    };
    let edge = |e: [usize; 2]| {
        let (lo, hi) = (e[0].min(e[1]), e[0].max(e[1]));
        [id(lo), id(hi)]
    };
    let degenerate = || Some([KEY_DEGENERATE, id(ia.min(ib)), id(ia.max(ib)), 0, 0, 0]);
    // a segment through an edge or a vertex of the other triangle: not general position
    if degenerate_point {
        return degenerate();
    }
    let common = |e: [usize; 2], f: [usize; 2]| if f.contains(&e[0]) { e[0] } else { e[1] };
    if shared == 1 {
        if total != 1 {
            return degenerate();
        }
        let (e, t) = if a.len() == 1 { (a[0], tb) } else { (b[0], ta) };
        let (e, t) = (edge(e), tri(t));
        return Some([KEY_FOLD, e[0], e[1], t[0], t[1], t[2]]);
    }
    match (a.len(), b.len()) {
        (2, 0) => {
            let t = tri(tb);
            Some([
                KEY_VERTEX_TRIANGLE,
                id(common(a[0], a[1])),
                t[0],
                t[1],
                t[2],
                0,
            ])
        }
        (0, 2) => {
            let t = tri(ta);
            Some([
                KEY_VERTEX_TRIANGLE,
                id(common(b[0], b[1])),
                t[0],
                t[1],
                t[2],
                0,
            ])
        }
        (1, 1) => {
            let (x, y) = (edge(a[0]), edge(b[0]));
            let (lo, hi) = if x <= y { (x, y) } else { (y, x) };
            Some([KEY_EDGE_EDGE, lo[0], lo[1], hi[0], hi[1], 0])
        }
        _ => degenerate(),
    }
}

/// Axis-aligned bounds of `points`, every side moved out by `pad`: `(min − pad, max + pad)`
/// per axis. The one box builder of the self-contact broad phases (edge pairs, swept edge
/// pairs, chord against triangle), pinned by `padded_bounds_take_each_axis_from_its_own_point`.
/// `points` is never empty at a call site.
fn padded_bounds(points: &[Vec3Fix], pad: Fix128) -> (Vec3Fix, Vec3Fix) {
    let mut lo = points[0];
    let mut hi = points[0];
    for p in &points[1..] {
        lo = Vec3Fix::new(min2(lo.x, p.x), min2(lo.y, p.y), min2(lo.z, p.z));
        hi = Vec3Fix::new(max2(hi.x, p.x), max2(hi.y, p.y), max2(hi.z, p.z));
    }
    let pad = Vec3Fix::new(pad, pad, pad);
    (lo - pad, hi + pad)
}

/// Are the closed boxes `(lo, hi)` `a` and `b` disjoint? A shared face, edge or corner is an
/// overlap, so the broad phases built on it reject only pairs that are strictly apart on
/// some axis (`boxes_disjoint_only_when_strictly_apart_on_an_axis`).
fn boxes_disjoint(a: (Vec3Fix, Vec3Fix), b: (Vec3Fix, Vec3Fix)) -> bool {
    let ((lo_a, hi_a), (lo_b, hi_b)) = (a, b);
    lo_b.x > hi_a.x
        || hi_b.x < lo_a.x
        || lo_b.y > hi_a.y
        || hi_b.y < lo_a.y
        || lo_b.z > hi_a.z
        || hi_b.z < lo_a.z
}

/// Does the segment `p0 → p1` pass through the triangle `(a, b, c)` (its closed interior,
/// and the closed segment)? If so, the crossing parameter `t ∈ [0, 1]` along the segment.
///
/// The decision is exact. Möller–Trumbore's determinant and its three numerators are
/// triple products of coordinate differences. They are computed on the raw `Fix128`
/// integers in [`exact_wide`] (no rounding), so the answer is the one exact geometry
/// gives. In particular a segment and a triangle whose closed boxes are apart are never
/// reported, which the box filters of the grid rely on. With products rounded to `Fix128`, a
/// segment one raw unit below an axis-aligned edge could round a numerator to 0 and be
/// accepted.
///
/// The returned `t` is `t_scaled / det` from the rounded `Fix128` products as before (so
/// the entry point of an accepted crossing is unchanged), clamped into `[0, 1]`: it is not
/// exact (the products round, and overflow far outside cloth scale, from coordinates near
/// 2^36). Where those rounded values cannot give it (the rounded determinant is not
/// positive), `t` is the exact quotient rounded down. Only the decision is exact.
///
/// `None` covers three distinct rejections that a caller never needs to tell apart:
/// parallel to the plane, outside the barycentric triangle, outside the segment's
/// parameter range. In all three the segment does not cross this triangle and there is
/// nothing to repair.
fn segment_pierces_triangle(
    p0: Vec3Fix,
    p1: Vec3Fix,
    a: Vec3Fix,
    b: Vec3Fix,
    c: Vec3Fix,
) -> Option<Fix128> {
    use exact_wide::Wide;
    let d = |x: Vec3Fix, y: Vec3Fix| {
        [
            Wide::diff(x.x, y.x),
            Wide::diff(x.y, y.y),
            Wide::diff(x.z, y.z),
        ]
    };
    let cross = |x: &[Wide; 3], y: &[Wide; 3]| {
        [
            x[1].mul(&y[2]).sub(&x[2].mul(&y[1])),
            x[2].mul(&y[0]).sub(&x[0].mul(&y[2])),
            x[0].mul(&y[1]).sub(&x[1].mul(&y[0])),
        ]
    };
    let dot =
        |x: &[Wide; 3], y: &[Wide; 3]| x[0].mul(&y[0]).add(&x[1].mul(&y[1])).add(&x[2].mul(&y[2]));
    let (dir, e1, e2, s) = (d(p1, p0), d(b, a), d(c, a), d(p0, a));
    let h = cross(&dir, &e2);
    let q = cross(&s, &e1);
    let mut det = dot(&e1, &h);
    if det.is_zero() {
        return None; // segment parallel to the triangle's plane
    }
    let (mut u, mut v, mut t) = (dot(&s, &h), dot(&dir, &q), dot(&e2, &q));
    if det.is_negative() {
        det = det.neg();
        u = u.neg();
        v = v.neg();
        t = t.neg();
    }
    if u.is_negative() || v.is_negative() || u.add(&v).cmp_value(&det).is_gt() {
        return None; // outside the triangle
    }
    if t.is_negative() || t.cmp_value(&det).is_gt() {
        return None; // outside the segment
    }
    // the parameter as the rounded products give it, where they can
    let (rdir, re1, re2) = (p1 - p0, b - a, c - a);
    let mut rdet = re1.dot(rdir.cross(re2));
    let mut rt = re2.dot((p0 - a).cross(re1));
    if rdet < Fix128::ZERO {
        rdet = Fix128::ZERO - rdet;
        rt = Fix128::ZERO - rt;
    }
    if rdet > Fix128::ZERO {
        return Some(max2(Fix128::ZERO, min2(rt / rdet, Fix128::ONE)));
    }
    Some(t.ratio_in_unit(&det))
}

/// The sign of `det[y − x, z − x, w − x]` (`orient3d`), exactly: `1`, `0` or `-1`. The raw
/// differences need 129 bits and the determinant, a sum of six triple products, at most 390,
/// inside the 512 of [`exact_wide::Wide`].
fn orient3d_sign(x: Vec3Fix, y: Vec3Fix, z: Vec3Fix, w: Vec3Fix) -> i8 {
    use exact_wide::Wide;
    let d = |p: Vec3Fix| {
        [
            Wide::diff(p.x, x.x),
            Wide::diff(p.y, x.y),
            Wide::diff(p.z, x.z),
        ]
    };
    let (e1, e2, e3) = (d(y), d(z), d(w));
    let c = [
        e2[1].mul(&e3[2]).sub(&e2[2].mul(&e3[1])),
        e2[2].mul(&e3[0]).sub(&e2[0].mul(&e3[2])),
        e2[0].mul(&e3[1]).sub(&e2[1].mul(&e3[0])),
    ];
    let det = e1[0]
        .mul(&c[0])
        .add(&e1[1].mul(&c[1]))
        .add(&e1[2].mul(&c[2]));
    if det.is_zero() {
        0
    } else if det.is_negative() {
        -1
    } else {
        1
    }
}

/// Whether the chord `p0 → p1` crosses triangle `abc` in the frame interval `(0, 1]`, decided
/// by orientation signs only and independent of [`segment_pierces_triangle`] (the repair's
/// test), which the crossings counter must not share.
///
/// With `oP = o(a,b,c,p0)` and `oQ = o(a,b,c,p1)`: the chord counts when `oP ≠ 0` and `oQ`
/// is `0` or of the other sign, and the chord's line passes the three edges on one side
/// (`o(p0,p1,a,b)`, `o(p0,p1,b,c)`, `o(p0,p1,c,a)` all `≥ 0` or all `≤ 0`, closed at an edge
/// or a corner). A chord that ends on the plane crosses in this frame (`t = 1` belongs to
/// it); a chord that starts on the plane does not (`t = 0` was the previous frame's end).
/// That start rule is the one place it decides otherwise than the repair's test, which is
/// closed at both ends (`the_orientation_chord_test_agrees_with_the_repair_test_off_the_start_plane`).
#[cfg(test)]
fn chord_crosses_triangle(p0: Vec3Fix, p1: Vec3Fix, a: Vec3Fix, b: Vec3Fix, c: Vec3Fix) -> bool {
    let (o0, o1) = (orient3d_sign(a, b, c, p0), orient3d_sign(a, b, c, p1));
    if o0 == 0 || o1 == o0 {
        return false;
    }
    let s = [
        orient3d_sign(p0, p1, a, b),
        orient3d_sign(p0, p1, b, c),
        orient3d_sign(p0, p1, c, a),
    ];
    s.iter().all(|&v| v >= 0) || s.iter().all(|&v| v <= 0)
}

/// Exact signed integers wide enough for triple products of `Fix128` raw differences
/// (a difference needs 129 bits, a triple product 387, a sum of three 389), as sign and
/// magnitude in eight 64-bit limbs. Only what [`segment_pierces_triangle`] needs.
mod exact_wide {
    use super::Fix128;
    use core::cmp::Ordering;

    const LIMBS: usize = 8;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct Wide {
        neg: bool,
        mag: [u64; LIMBS],
    }

    fn raw(f: Fix128) -> i128 {
        (i128::from(f.hi) << 64) | i128::from(f.lo)
    }

    fn cmp_mag(a: &[u64; LIMBS], b: &[u64; LIMBS]) -> Ordering {
        for k in (0..LIMBS).rev() {
            match a[k].cmp(&b[k]) {
                Ordering::Equal => {}
                o => return o,
            }
        }
        Ordering::Equal
    }

    fn add_mag(a: &[u64; LIMBS], b: &[u64; LIMBS]) -> [u64; LIMBS] {
        let mut out = [0u64; LIMBS];
        let mut carry = 0u128;
        for k in 0..LIMBS {
            let s = u128::from(a[k]) + u128::from(b[k]) + carry;
            out[k] = s as u64;
            carry = s >> 64;
        }
        debug_assert!(carry == 0, "exact_wide: sum overflows {LIMBS} limbs");
        out
    }

    /// `a - b` for `a ≥ b`.
    fn sub_mag(a: &[u64; LIMBS], b: &[u64; LIMBS]) -> [u64; LIMBS] {
        let mut out = [0u64; LIMBS];
        let mut borrow = 0u64;
        for k in 0..LIMBS {
            let (d1, o1) = a[k].overflowing_sub(b[k]);
            let (d2, o2) = d1.overflowing_sub(borrow);
            out[k] = d2;
            borrow = u64::from(o1 || o2);
        }
        out
    }

    impl Wide {
        fn from_i128(r: i128) -> Self {
            let m = r.unsigned_abs();
            let mut mag = [0u64; LIMBS];
            mag[0] = m as u64;
            mag[1] = (m >> 64) as u64;
            Self { neg: r < 0, mag }
        }

        /// The raw integer of `f` (`f · 2^64`), exactly.
        pub(super) fn from_raw(f: Fix128) -> Self {
            Self::from_i128(raw(f))
        }

        /// A non-negative integer.
        pub(super) fn from_u128(m: u128) -> Self {
            let mut mag = [0u64; LIMBS];
            mag[0] = m as u64;
            mag[1] = (m >> 64) as u64;
            Self { neg: false, mag }
        }

        /// `self · 2^n`; `None` when the result does not fit the limbs (the caller refuses).
        pub(super) fn shl(&self, n: u32) -> Option<Self> {
            let (limbs, bits) = ((n / 64) as usize, n % 64);
            let mut mag = [0u64; LIMBS];
            for k in 0..LIMBS {
                if self.mag[k] == 0 {
                    continue;
                }
                let lo = k + limbs;
                if lo >= LIMBS {
                    return None;
                }
                mag[lo] |= self.mag[k] << bits;
                if bits > 0 {
                    let carry = self.mag[k] >> (64 - bits);
                    if carry != 0 {
                        if lo + 1 >= LIMBS {
                            return None;
                        }
                        mag[lo + 1] |= carry;
                    }
                }
            }
            // keep one bit of headroom below the top limb for the sums that follow
            if mag[LIMBS - 1] >> 62 != 0 {
                return None;
            }
            Some(Self { neg: self.neg, mag })
        }

        /// `x − y` of the raw integers, exactly.
        pub(super) fn diff(x: Fix128, y: Fix128) -> Self {
            Self::from_i128(raw(x)).sub(&Self::from_i128(raw(y)))
        }

        pub(super) fn is_zero(&self) -> bool {
            self.mag.iter().all(|&l| l == 0)
        }

        pub(super) fn is_negative(&self) -> bool {
            self.neg && !self.is_zero()
        }

        pub(super) fn neg(&self) -> Self {
            Self {
                neg: !self.neg,
                mag: self.mag,
            }
        }

        pub(super) fn add(&self, o: &Self) -> Self {
            if self.neg == o.neg {
                return Self {
                    neg: self.neg,
                    mag: add_mag(&self.mag, &o.mag),
                };
            }
            match cmp_mag(&self.mag, &o.mag) {
                Ordering::Less => Self {
                    neg: o.neg,
                    mag: sub_mag(&o.mag, &self.mag),
                },
                _ => Self {
                    neg: self.neg,
                    mag: sub_mag(&self.mag, &o.mag),
                },
            }
        }

        pub(super) fn sub(&self, o: &Self) -> Self {
            self.add(&o.neg())
        }

        pub(super) fn mul(&self, o: &Self) -> Self {
            let mut out = [0u64; LIMBS];
            for i in 0..LIMBS {
                if self.mag[i] == 0 {
                    continue;
                }
                let mut carry = 0u128;
                for j in 0..LIMBS - i {
                    let cur = u128::from(out[i + j])
                        + u128::from(self.mag[i]) * u128::from(o.mag[j])
                        + carry;
                    out[i + j] = cur as u64;
                    carry = cur >> 64;
                }
                debug_assert!(carry == 0, "exact_wide: product overflows {LIMBS} limbs");
            }
            Self {
                neg: self.neg != o.neg,
                mag: out,
            }
        }

        /// The order of the values (sign included).
        pub(super) fn cmp_value(&self, o: &Self) -> Ordering {
            match (self.is_negative(), o.is_negative()) {
                (false, true) => Ordering::Greater,
                (true, false) => Ordering::Less,
                (false, false) => cmp_mag(&self.mag, &o.mag),
                (true, true) => cmp_mag(&o.mag, &self.mag),
            }
        }

        /// `self / den` as a `Fix128` rounded down, for `0 ≤ self ≤ den`, `den > 0`.
        pub(super) fn ratio_in_unit(&self, den: &Self) -> Fix128 {
            if self.cmp_value(den).is_ge() {
                return Fix128::ONE;
            }
            let mut rem = self.mag;
            let mut q: u64 = 0;
            for _ in 0..64 {
                // rem <<= 1 (rem < den < 2^(64·LIMBS − 1), so the shift does not overflow)
                let mut c = 0u64;
                for l in &mut rem {
                    let n = (*l << 1) | c;
                    c = *l >> 63;
                    *l = n;
                }
                q <<= 1;
                if cmp_mag(&rem, &den.mag).is_ge() {
                    rem = sub_mag(&rem, &den.mag);
                    q |= 1;
                }
            }
            Fix128::from_raw(0, q)
        }
    }
}

/// A body as a resident cloth sees it for contact: a sphere of `reach` (the body's
/// collision radius plus the cloth's thickness) whose centre goes from `start` (the
/// body at the start of the cloth's step) to `centre` (the body predicted over the
/// step). The contact moves `centre` by `inv_mass`; what it moved is the reaction the
/// body receives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ContactSphere {
    /// The centre at the start of the step: the side of each face it starts on
    pub(crate) start: Vec3Fix,
    /// The predicted centre, moved by the contact during the iterations
    pub(crate) centre: Vec3Fix,
    /// Body collision radius plus the cloth's thickness
    pub(crate) reach: Fix128,
    /// The body's inverse mass (0: the cloth cannot move it)
    pub(crate) inv_mass: Fix128,
    /// Coulomb coefficient between the body and the cloth (the body's `friction`)
    pub(crate) friction: Fix128,
}

/// A face a sphere may touch during a step, with the side it starts the step on.
#[derive(Clone, Copy, Debug)]
struct SphereCandidate {
    sphere: usize,
    triangle: usize,
    /// `true` when the sphere starts on the side the face's normal `(b−a)×(c−a)` points to
    above: bool,
}

impl Cloth {
    /// The faces each sphere may touch during this step: a face whose box over its
    /// start and predicted corners overlaps the sphere's box over its start and
    /// predicted centre grown by twice its reach (the iterations move both by less),
    /// with the side the sphere's start centre is on relative to the face at the step
    /// start. A face that cannot be projected onto at the start (zero area) is left out.
    fn collect_sphere_candidates(
        &self,
        start: &[Vec3Fix],
        spheres: &[ContactSphere],
    ) -> Vec<SphereCandidate> {
        let mut out = Vec::new();
        if spheres.is_empty() {
            return out;
        }
        for (si, s) in spheres.iter().enumerate() {
            let grow = s.reach.double();
            let lo = Vec3Fix::new(
                s.start.x.min(s.centre.x) - grow,
                s.start.y.min(s.centre.y) - grow,
                s.start.z.min(s.centre.z) - grow,
            );
            let hi = Vec3Fix::new(
                s.start.x.max(s.centre.x) + grow,
                s.start.y.max(s.centre.y) + grow,
                s.start.z.max(s.centre.z) + grow,
            );
            for (ti, tri) in self.triangles.iter().enumerate() {
                let corners = [
                    start[tri[0]],
                    start[tri[1]],
                    start[tri[2]],
                    self.positions[tri[0]],
                    self.positions[tri[1]],
                    self.positions[tri[2]],
                ];
                let outside = |axis: fn(&Vec3Fix) -> Fix128| {
                    let (mut cmin, mut cmax) = (axis(&corners[0]), axis(&corners[0]));
                    for c in &corners[1..] {
                        cmin = cmin.min(axis(c));
                        cmax = cmax.max(axis(c));
                    }
                    cmax < axis(&lo) || cmin > axis(&hi)
                };
                if outside(|v| v.x) || outside(|v| v.y) || outside(|v| v.z) {
                    continue;
                }
                let (a, b, c) = (start[tri[0]], start[tri[1]], start[tri[2]]);
                let Some((q, _)) = closest_point_on_triangle(s.start, a, b, c) else {
                    continue;
                };
                let normal = (b - a).cross(c - a);
                if normal == Vec3Fix::ZERO {
                    continue;
                }
                out.push(SphereCandidate {
                    sphere: si,
                    triangle: ti,
                    above: (s.start - q).dot(normal) >= Fix128::ZERO,
                });
            }
        }
        out
    }

    /// One Gauss–Seidel pass of sphere–face contact, in candidate order.
    ///
    /// The face keeps the sphere's centre `c` at least `reach` from its closest point
    /// `q = w₀a + w₁b + w₂c₂` on the side the sphere started the step on (`n` the face's
    /// unit normal toward that side): when `c` is on that side, `C = |c − q| − reach`
    /// along `(c − q)/|c − q|`; when it has crossed the face's plane, `C = (c − q)·n −
    /// reach` along `n`, so a sphere that crossed within the step is pushed back, not
    /// through. The correction is mass-weighted, `λ = −C / (w_s + Σ wᵢ wᵢ'²)`: the sphere
    /// moves by `+w_s λ n`, each corner by `−wᵢ wᵢ' λ n` (`wᵢ` inverse masses, `wᵢ'` the
    /// barycentric weights), so `M Δc + Σ mᵢ Δpᵢ = 0` for every correction.
    ///
    /// Feature ownership: when `q` lies on an edge or a vertex of the face and
    /// another candidate face of the same sphere shares that edge or vertex and has
    /// the projection of `c` on its own plane inside it, the contact belongs to that
    /// face and this one is skipped; the direction `c − q` is used only where no
    /// neighbour owns the feature (the sheet's boundary, a fold the sphere is past).
    /// Without it a flat sheet's shared edges and vertices push a sphere along the
    /// surface.
    ///
    /// Friction is the rigid contacts' Coulomb law
    /// ([`crate::xpbd_contact::static_hold`], eq. (26–27)): the tangential relative
    /// displacement of the centre and the face point over the step,
    /// `Δp_t = ((c − c₀) − (q − q₀))_t` (`q₀` the same barycentric point on the
    /// step-start corners), is cancelled while `|Δp_t| / w < μ λ_n` (`λ_n` the
    /// pair's normal multiplier summed over the step's iterations); past the cone
    /// the point slides, and the pair's tangential correction summed over the
    /// step's iterations is capped at `μ λ_n`. It is weighted like
    /// the normal correction, so it keeps the momentum balance.
    fn solve_sphere_contacts(
        &mut self,
        candidates: &[SphereCandidate],
        spheres: &mut [ContactSphere],
        start: &[Vec3Fix],
        normal_lambda: &mut [Fix128],
        tangential_lambda: &mut [Fix128],
    ) {
        for (kk, k) in candidates.iter().enumerate() {
            let s = spheres[k.sphere];
            let tri = self.triangles[k.triangle];
            let (a, b, c) = (
                self.positions[tri[0]],
                self.positions[tri[1]],
                self.positions[tri[2]],
            );
            let Some((q, bary)) = closest_point_on_triangle(s.centre, a, b, c) else {
                continue;
            };
            let (face_n, area2) = (b - a).cross(c - a).normalize_with_length_scaled();
            if area2.is_zero() {
                continue;
            }
            let n_side = if k.above { face_n } else { -face_n };
            let diff = s.centre - q;
            let height = diff.dot(n_side);
            if height >= s.reach {
                continue;
            }
            let lateral = diff - n_side * height;
            if lateral.length() >= s.reach {
                continue;
            }
            // feature ownership: a closest point on an edge or a vertex of this
            // face belongs to a neighbour sharing that feature whose own plane
            // has the centre's projection inside it; that face holds the sphere
            // along its normal, and this one stays out (on a smooth sheet the
            // edge's direction `c − q` would push the sphere along the surface)
            if height > Fix128::ZERO
                && bary.iter().any(|x| x.is_zero())
                && self.feature_owned_elsewhere(candidates, kk, tri, bary, s.centre)
            {
                continue;
            }
            let (n, violation) = if height > Fix128::ZERO {
                let (dir, dist) = diff.normalize_with_length_scaled();
                if dist >= s.reach {
                    continue;
                }
                if dist.is_zero() {
                    (n_side, -s.reach)
                } else {
                    (dir, dist - s.reach)
                }
            } else {
                (n_side, height - s.reach)
            };
            let w = [
                self.inv_masses[tri[0]],
                self.inv_masses[tri[1]],
                self.inv_masses[tri[2]],
            ];
            let denom = s.inv_mass
                + w[0] * bary[0] * bary[0]
                + w[1] * bary[1] * bary[1]
                + w[2] * bary[2] * bary[2];
            if denom.is_zero() {
                continue;
            }
            let lambda = -violation / denom;
            self.move_sphere_and_face(spheres, k.sphere, tri, bary, w, n, lambda);
            normal_lambda[kk] = normal_lambda[kk] + lambda;
            let limit = s.friction * normal_lambda[kk];
            if limit <= Fix128::ZERO {
                continue;
            }
            let q_now = self.positions[tri[0]] * bary[0]
                + self.positions[tri[1]] * bary[1]
                + self.positions[tri[2]] * bary[2];
            let q_start =
                start[tri[0]] * bary[0] + start[tri[1]] * bary[1] + start[tri[2]] * bary[2];
            let dp = (spheres[k.sphere].centre - s.start) - (q_now - q_start);
            let dp_t = dp - n * dp.dot(n);
            let (t_dir, len) = dp_t.normalize_with_length_scaled();
            if len.is_zero() {
                continue;
            }
            // the cone bounds the step's total: what earlier iterations held counts
            let budget = limit - tangential_lambda[kk];
            if budget <= Fix128::ZERO {
                continue;
            }
            let hold = crate::xpbd_contact::static_hold(len, denom, budget).unwrap_or(budget);
            tangential_lambda[kk] = tangential_lambda[kk] + hold;
            self.move_sphere_and_face(spheres, k.sphere, tri, bary, w, t_dir, -hold);
        }
    }

    /// Whether another candidate face of the same sphere owns the feature of `tri`
    /// that holds the closest point
    /// ([`crate::xpbd_contact::feature_owned_by_neighbour`]).
    fn feature_owned_elsewhere(
        &self,
        candidates: &[SphereCandidate],
        own: usize,
        tri: [usize; 3],
        bary: [Fix128; 3],
        p: Vec3Fix,
    ) -> bool {
        let sphere = candidates[own].sphere;
        let mut feature = [0usize; 3];
        let mut len = 0;
        for i in 0..3 {
            if !bary[i].is_zero() {
                feature[len] = tri[i];
                len += 1;
            }
        }
        let neighbours = candidates
            .iter()
            .enumerate()
            .filter(|(jj, o)| *jj != own && o.sphere == sphere)
            .map(|(_, o)| {
                let t = self.triangles[o.triangle];
                (
                    t,
                    [
                        self.positions[t[0]],
                        self.positions[t[1]],
                        self.positions[t[2]],
                    ],
                )
            });
        let own = [
            self.positions[tri[0]],
            self.positions[tri[1]],
            self.positions[tri[2]],
        ];
        crate::xpbd_contact::feature_owned_by_neighbour(own, &feature[..len], neighbours, p)
    }

    /// Move sphere `si` by `+w_s λ d` and each corner of `tri` by `−wᵢ wᵢ' λ d`.
    #[allow(
        clippy::too_many_arguments,
        reason = "the sphere, the face and the projection each come as separate values from the solver loop; a struct would only regroup them for this one call"
    )]
    fn move_sphere_and_face(
        &mut self,
        spheres: &mut [ContactSphere],
        si: usize,
        tri: [usize; 3],
        bary: [Fix128; 3],
        w: [Fix128; 3],
        d: Vec3Fix,
        lambda: Fix128,
    ) {
        let s = spheres[si];
        spheres[si].centre = s.centre + d * (s.inv_mass * lambda);
        for corner in 0..3 {
            if w[corner].is_zero() {
                continue;
            }
            let i = tri[corner];
            self.positions[i] = self.positions[i] - d * (w[corner] * bary[corner] * lambda);
        }
    }
}

/// Closest point of triangle `(a, b, c)` to `p`, with its barycentric weights.
///
/// Voronoi-region form (Ericson, *Real-Time Collision Detection* §5.1.5): the seven
/// regions (3 vertex, 3 edge, 1 face) are separated by sign tests on dot products, so
/// only the region that actually wins performs a division.
///
/// Returns `(q, [w₀, w₁, w₂])` with `q = w₀a + w₁b + w₂c`, `Σw = 1` and `w ≥ 0`. The
/// weights are what the contact gradients are built from, so they are returned rather
/// than recomputed: `q` alone cannot distinguish "on edge `ab`" from "inside the face
/// next to `ab`", and those two have different gradients.
///
/// `None` means one thing only: **this triangle cannot be projected onto in `Fix128`** —
/// it has zero area, or an edge so short that its squared length underflows Q64.64 (the
/// region denominators are `|ab|²`, `|ac|²`, `|bc|²` and `2·area`). The caller's action is
/// the same in every case: skip the pair. It is deliberately not "return vertex `a`",
/// which used to be four separate silent fallbacks returning a point that is not the
/// closest one.
///
/// ⚠️ The clamping into vertex and edge regions is load-bearing: without it an
/// unclamped face-region solve returns a point outside the triangle, and the contact is
/// reported against a plane instead of against the triangle
/// (`closest_point_clamps_into_the_edge_and_vertex_regions` pins each region).
fn closest_point_on_triangle(
    p: Vec3Fix,
    a: Vec3Fix,
    b: Vec3Fix,
    c: Vec3Fix,
) -> Option<(Vec3Fix, [Fix128; 3])> {
    const ZERO: Fix128 = Fix128::ZERO;
    const ONE: Fix128 = Fix128::ONE;
    let ab = b - a;
    let ac = c - a;

    // A zero-area triangle has no face to project onto. Rejecting it here is what makes
    // every `den.is_zero()` below a genuine underflow guard rather than a silent answer.
    let area2 = ab.cross(ac);
    if area2.x.is_zero() && area2.y.is_zero() && area2.z.is_zero() {
        return None;
    }

    // Vertex region A
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= ZERO && d2 <= ZERO {
        return Some((a, [ONE, ZERO, ZERO]));
    }

    // Vertex region B
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= ZERO && d4 <= d3 {
        return Some((b, [ZERO, ONE, ZERO]));
    }

    // Edge region AB
    let vc = d1 * d4 - d3 * d2;
    if vc <= ZERO && d1 >= ZERO && d3 <= ZERO {
        let den = d1 - d3;
        if den.is_zero() {
            return None; // |ab|² underflowed
        }
        let v = d1 / den;
        return Some((a + ab * v, [ONE - v, v, ZERO]));
    }

    // Vertex region C
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= ZERO && d5 <= d6 {
        return Some((c, [ZERO, ZERO, ONE]));
    }

    // Edge region AC
    let vb = d5 * d2 - d1 * d6;
    if vb <= ZERO && d2 >= ZERO && d6 <= ZERO {
        let den = d2 - d6;
        if den.is_zero() {
            return None; // |ac|² underflowed
        }
        let w = d2 / den;
        return Some((a + ac * w, [ONE - w, ZERO, w]));
    }

    // Edge region BC
    let va = d3 * d6 - d5 * d4;
    let e_b = d4 - d3;
    let e_c = d5 - d6;
    if va <= ZERO && e_b >= ZERO && e_c >= ZERO {
        let den = e_b + e_c;
        if den.is_zero() {
            return None; // |bc|² underflowed
        }
        let w = e_b / den;
        return Some((b + (c - b) * w, [ZERO, ONE - w, w]));
    }

    // Face region
    let den = va + vb + vc;
    if den.is_zero() {
        return None; // 2·area underflowed
    }
    let inv = ONE / den;
    let v = vb * inv;
    let w = vc * inv;
    Some((a + ab * v + ac * w, [ONE - v - w, v, w]))
}

/// Closest parameters `(s, t)` of segments `p₁→q₁` and `p₂→q₂`, both in `[0, 1]`.
///
/// Ericson, *Real-Time Collision Detection* §5.1.9: solve the unconstrained 2x2 system,
/// clamp `s` into the segment, recompute `t`, and if `t` left its range pin it and resolve
/// `s`. The clamping is what turns a line-line answer into a segment-segment one.
///
/// ⚠️ The clamping is load-bearing. Without it the returned point can lie off the end of
/// the segment, and the contact is then reported between two infinite lines — in a mesh
/// that means a correction applied to an edge that is nowhere near the other one
/// (`closest_points_on_segments_clamps_into_the_endpoint_regions` pins each region).
///
/// `None` means one thing only: **this pair has no isolated closest point pair in
/// `Fix128`**. Three inputs produce it and the caller's action is the same for all three
/// (skip the pair):
///
/// - either segment has zero length, or a length whose square underflows Q64.64
///   (`|d|² < 2⁻⁶⁴`, i.e. `|d| < 2⁻³²`) — there is no direction to parametrise along;
/// - the two directions are parallel, so `a·e − b² = 0` and the minimum is attained on a
///   whole interval rather than at a point. Returning an arbitrary member of that interval
///   would make the contact gradients a function of which member was picked, not of the
///   geometry. ⚠️ Parallel pairs are therefore **not** covered by the edge-edge pass; they
///   are covered by vertex-face, where two parallel sheets put each sheet's vertices over
///   the other's triangles. A flat grid's row-mates are the common instance, and this
///   rejection is why the pass is silent on an undeformed sheet;
/// - the same determinant underflowing to zero for a merely near-parallel pair, which is
///   the fixed-point form of the previous case and gets the same answer.
fn closest_points_on_segments(
    p1: Vec3Fix,
    q1: Vec3Fix,
    p2: Vec3Fix,
    q2: Vec3Fix,
) -> Option<(Fix128, Fix128)> {
    const ZERO: Fix128 = Fix128::ZERO;
    const ONE: Fix128 = Fix128::ONE;

    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let a = d1.length_squared();
    let e = d2.length_squared();
    if a.is_zero() || e.is_zero() {
        return None; // zero-length (or underflowed) segment
    }
    let b = d1.dot(d2);
    let denom = a * e - b * b;
    if denom.is_zero() {
        return None; // parallel: the minimum is an interval, not a point
    }

    let r = p1 - p2;
    let c = d1.dot(r);
    let f = d2.dot(r);

    let clamp01 = |x: Fix128| {
        if x < ZERO {
            ZERO
        } else if x > ONE {
            ONE
        } else {
            x
        }
    };

    let mut s = clamp01((b * f - c * e) / denom);
    let mut t = (b * s + f) / e;
    if t < ZERO {
        t = ZERO;
        s = clamp01(-c / a);
    } else if t > ONE {
        t = ONE;
        s = clamp01((b - c) / a);
    }
    Some((s, t))
}

/// Trials of one clipped correction in the frame-end separation: the full move, then
/// halved until it creates no crossing (`Cloth::apply_clipped`), so the smallest trial is
/// `2^-(CORRECTION_TRIALS - 1)` of the full move.
const CORRECTION_TRIALS: u32 = 5;

/// The largest move of a contact's vertex, per unit of its gap, that the halving budget
/// can bring down to the gap: `2^(CORRECTION_TRIALS - 1)` (16). A contact whose
/// projection asks a vertex to move more than this many gaps is skipped by both contact
/// stages ([`requests_more_than_the_budget_delivers`]), so changing the budget moves the
/// rule with it.
const MAX_MOVE_PER_GAP: i64 = 1 << (CORRECTION_TRIALS - 1);

/// Whether a contact asks more than the halving budget can deliver.
///
/// The projection `λ = gap / denom` moves vertex `k` by `gap · w_k |c_k| / denom`
/// (inverse mass `w_k`, coefficient `c_k` of the vertex in the constraint), so the largest
/// move per unit gap is `reach / denom` with `reach = max_k w_k |c_k|`. When it exceeds
/// [`MAX_MOVE_PER_GAP`] even the smallest trial moves that vertex more than the gap. For a
/// single free particle with coefficient `b` this is `b < 2^-(CORRECTION_TRIALS - 1)` =
/// 1/16 (the contact's share of the free side, `denom / reach = b²`, below 1/256). See the
/// module's MODEL section, "Approximation: self-contact beyond the halving budget".
fn requests_more_than_the_budget_delivers(reach: Fix128, denom: Fix128) -> bool {
    reach > denom * Fix128::from_int(MAX_MOVE_PER_GAP)
}

/// Squared distance from `p` to the segment `a`–`b` (a zero-length segment is its point).
fn point_segment_distance_sq(p: Vec3Fix, a: Vec3Fix, b: Vec3Fix) -> Fix128 {
    let ab = b - a;
    let l = ab.length_squared();
    if l.is_zero() {
        return (p - a).length_squared();
    }
    let t = ((p - a).dot(ab) / l).max(Fix128::ZERO).min(Fix128::ONE);
    (p - (a + ab * t)).length_squared()
}

/// Squared distance from `p` to the triangle `a b c`, for the rest-shape filter of the
/// self-contact. Total: a triangle `closest_point_on_triangle` rejects (zero area) is
/// measured as its three edges.
fn rest_point_triangle_distance_sq(p: Vec3Fix, a: Vec3Fix, b: Vec3Fix, c: Vec3Fix) -> Fix128 {
    match closest_point_on_triangle(p, a, b, c) {
        Some((q, _)) => (p - q).length_squared(),
        None => point_segment_distance_sq(p, a, b)
            .min(point_segment_distance_sq(p, b, c))
            .min(point_segment_distance_sq(p, c, a)),
    }
}

/// Squared distance between the segments `p1`–`q1` and `p2`–`q2`, for the rest-shape
/// filter of the self-contact. Total: for the parallel and degenerate pairs that
/// `closest_points_on_segments` rejects, the minimum is reached at an endpoint, so it is
/// the least of the four endpoint-to-segment distances.
fn rest_segment_distance_sq(p1: Vec3Fix, q1: Vec3Fix, p2: Vec3Fix, q2: Vec3Fix) -> Fix128 {
    match closest_points_on_segments(p1, q1, p2, q2) {
        Some((s, t)) => ((p1 + (q1 - p1) * s) - (p2 + (q2 - p2) * t)).length_squared(),
        None => point_segment_distance_sq(p1, p2, q2)
            .min(point_segment_distance_sq(q1, p2, q2))
            .min(point_segment_distance_sq(p2, p1, q1))
            .min(point_segment_distance_sq(q2, p1, q1)),
    }
}

/// Position of a linearly moving point at frame parameter `t ∈ [0, 1]`
#[inline]
fn at_frame_time(start: Vec3Fix, end: Vec3Fix, t: Fix128) -> Vec3Fix {
    start + (end - start) * t
}

/// Is a closest-point parameter strictly inside its segment?
///
/// `closest_points_on_segments` returns the **clamped** parameter, so `0` and `1` are
/// exactly the values it produces when the unconstrained solution fell outside the segment
/// — the vertex and edge Voronoi regions. An unconstrained solution landing exactly on an
/// endpoint has measure zero, so reading the clamped boundary as "outside" loses nothing
/// real.
#[inline]
fn is_interior(x: Fix128) -> bool {
    x > Fix128::ZERO && x < Fix128::ONE
}

/// How finely the coplanarity cubic is subdivided before a bracket is accepted as a root.
///
/// `2⁻¹²` of a frame. The bracket width only sets *where* the geometry below is sampled; it
/// does not gate whether the pair is considered, because the convex-hull rejection is
/// applied at every level and is exact regardless of depth.
const COPLANARITY_SUBDIVISION_DEPTH: u32 = 12;

/// Bernstein control points (scaled by 3) of the edge-edge coplanarity cubic over one frame.
///
/// Each argument is one vertex as `(start, end)`; the edges are `a₀→a₁` and `b₀→b₁`. With
/// every endpoint moving linearly over `t ∈ [0, 1]`,
///
/// ```text
/// f(t) = ((a₁(t) − a₀(t)) × (b₁(t) − b₀(t))) · (b₀(t) − a₀(t))
/// ```
///
/// is a cubic, and `f(t) = 0` is a **necessary** condition for the two segments to touch:
/// two segments that meet are coplanar at that instant. Every edge-edge crossing therefore
/// passes through a root of `f` inside the frame.
///
/// ⚠️ Returning the **Bernstein** rather than the power coefficients is what makes the
/// rejection usable as a conservative filter. A Bézier curve lies inside the convex hull of
/// its control points, so *all four strictly positive (or all strictly negative) proves
/// there is no root in the interval* — double roots included, which is the case a sign test
/// on `f(0)`/`f(1)` alone silently misses. The power coefficients admit no such bound.
///
/// The ×3 keeps every value exact: `c₁ = k₀ + k₁/3` is not a dyadic rational and would round
/// in `Fix128`, while `3c₁ = 3k₀ + k₁` is a sum of exact products. Scaling all four by the
/// same positive constant leaves every sign — the only thing read — unchanged.
fn coplanarity_control_points(
    a0: (Vec3Fix, Vec3Fix),
    a1: (Vec3Fix, Vec3Fix),
    b0: (Vec3Fix, Vec3Fix),
    b1: (Vec3Fix, Vec3Fix),
) -> [Fix128; 4] {
    // Each of the three difference vectors is affine in `t`: value at 0 and derivative.
    let av = a1.0 - a0.0;
    let ad = (a1.1 - a1.0) - (a0.1 - a0.0);
    let bv = b1.0 - b0.0;
    let bd = (b1.1 - b1.0) - (b0.1 - b0.0);
    let cv = b0.0 - a0.0;
    let cd = (b0.1 - b0.0) - (a0.1 - a0.0);

    let p0 = av.cross(bv);
    let p1 = av.cross(bd) + ad.cross(bv);
    let p2 = ad.cross(bd);

    let k0 = p0.dot(cv);
    let k1 = p0.dot(cd) + p1.dot(cv);
    let k2 = p1.dot(cd) + p2.dot(cv);
    let k3 = p2.dot(cd);

    let two = Fix128::from_int(2);
    let three = Fix128::from_int(3);
    [
        three * k0,
        three * k0 + k1,
        three * k0 + two * k1 + k2,
        three * (k0 + k1 + k2 + k3),
    ]
}

/// De Casteljau split of a cubic Bézier at its midpoint.
///
/// Only halvings, so the subdivision stays in the dyadic rationals that `Fix128` represents
/// exactly down to its last bit.
fn bezier_split_half(c: [Fix128; 4]) -> ([Fix128; 4], [Fix128; 4]) {
    let h = Fix128::from_ratio(1, 2);
    let l1 = (c[0] + c[1]) * h;
    let m = (c[1] + c[2]) * h;
    let r2 = (c[2] + c[3]) * h;
    let l2 = (l1 + m) * h;
    let r1 = (m + r2) * h;
    let mid = (l2 + r1) * h;
    ([c[0], l1, l2, mid], [mid, r1, r2, c[3]])
}

/// Bracket the roots of the coplanarity cubic in `[lo, hi]`, appending their midpoints.
///
/// ⚠️ **Conservative in one direction on purpose**: a bracket is discarded only when the
/// convex-hull test *proves* the cubic cannot reach zero inside it, so no crossing is ever
/// filtered out here. The opposite error — reporting a bracket that holds no crossing — is
/// accepted, and the geometric test in `edge_pair_frame_contact` is what removes those.
///
/// A cubic has at most three roots, so the four-slot buffer cannot overflow for a
/// non-degenerate curve. It is read as a budget rather than a count: a cubic that is
/// identically zero (two edges that stay coplanar for the whole frame) makes every bracket
/// survive, and filling the buffer stops the descent instead of walking `2¹²` leaves.
fn push_coplanarity_root_times(
    c: [Fix128; 4],
    lo: Fix128,
    hi: Fix128,
    depth: u32,
    out: &mut [Fix128; 4],
    n: &mut usize,
) {
    if *n == out.len() {
        return;
    }
    let all_positive = c.iter().all(|v| *v > Fix128::ZERO);
    let all_negative = c.iter().all(|v| *v < Fix128::ZERO);
    if all_positive || all_negative {
        return; // convex hull of the control points misses zero: no root in [lo, hi]
    }
    let mid = (lo + hi) * Fix128::from_ratio(1, 2);
    if depth == 0 {
        out[*n] = mid;
        *n += 1;
        return;
    }
    let (left, right) = bezier_split_half(c);
    push_coplanarity_root_times(left, lo, mid, depth - 1, out, n);
    push_coplanarity_root_times(right, mid, hi, depth - 1, out, n);
}

/// Whether edge `e` has an end among the vertices of `old` (index, previous position, -):
/// the edges a clipped correction moved.
fn edge_moved(old: &[(usize, Vec3Fix, Vec3Fix)], e: &[u32; 2]) -> bool {
    old.iter()
        .any(|o| o.0 == e[0] as usize || o.0 == e[1] as usize)
}

/// Whether edges `e` and `f` have an end in common (an edge shares its ends with itself).
fn edges_share_a_vertex(e: &[u32; 2], f: &[u32; 2]) -> bool {
    e[0] == f[0] || e[0] == f[1] || e[1] == f[0] || e[1] == f[1]
}

/// Contact data for an edge pair that met at some point inside the frame.
///
/// `gap` is **signed against the side edge `a` started the frame on**, which is what lets a
/// completed crossing be told apart from a near miss: a pair that passed through each other
/// ends with `gap < 0`, a pair that merely came close ends with `0 ≤ gap < thickness`. The
/// proximity pass cannot express the first case, because it reads an unsigned distance.
struct FrameEdgeContact {
    /// Closest-point parameter on edge `a` at the end of the frame
    s: Fix128,
    /// Closest-point parameter on edge `b` at the end of the frame
    t: Fix128,
    /// Unit separation direction, oriented toward the side `a` started on
    normal: Vec3Fix,
    /// `normal · (a_closest − b_closest)` at the end of the frame
    gap: Fix128,
}

/// Swept edge-edge test over one frame: did these two edges meet, and where did that leave
/// them?
///
/// Each argument is one vertex as `(start, end)`. This is the **shared predicate**: the
/// frame repair (`resolve_self_contact_over_frame`) and the invariant check
/// (`Cloth::remaining_self_contact_crossings`) both go through it, exactly as the
/// vertex-face side of both shares `segment_pierces_triangle`. They differ only in the
/// threshold they then apply to `gap`, so the two can never disagree about *whether* a pair
/// met.
///
/// ⚠️⚠️ **The sharing is deliberate, and it has a cost: this function is a common-mode
/// failure point.** Sharing is what stops the repair and the check from drifting into
/// "fixes one thing, measures another" — an error in here reaches both, which is the point.
/// But *the death of this function* also reaches both: if it stops reporting contacts, the
/// repair never fires (so the cloth tunnels) **and** the invariant never counts (so it
/// reports `0`). ⚠️ **An oracle that asserts "the invariant is `0`" cannot distinguish a
/// clean cloth from a dead predicate.**
///
/// Measured 2026-10-01 with `return None` inserted at the top of this function
/// (`W3-predicate-always-none`): the whole of `tests/analytic_self_contact.rs` passed,
/// **15 passed / 0 failed**, including the target oracle
/// `a_crumpled_cloth_does_not_pass_through_itself`.
///
/// ⚠️ **The only things that caught it are the two positive controls** — the lib tests
/// `an_edge_pair_that_swaps_sides_in_one_frame_is_seen_by_the_crossings_invariant` and
/// `a_pair_that_crosses_and_returns_inside_one_interval_is_not_counted`, both of which
/// assert a **non-zero** count under a known-bad condition. Changing this function's
/// contract without checking that those two still fail for the right reason removes the
/// only evidence that it is alive.
///
/// # Which way it is conservative
///
/// ⚠️ **Toward false positives, in both of its two stages**, because a missed crossing is
/// a hole in the invariant while a spurious one costs a correction that the proximity pass
/// would have made anyway:
///
/// - the coplanarity stage discards a bracket only when the convex hull of the Bernstein
///   control points proves the cubic has no root in it;
/// - the geometric stage accepts the pair when the segments come within `thickness` at a
///   bracketed instant, not when they are exactly incident. At a true crossing that distance
///   is zero, so the margin only admits extra pairs.
///
/// Both statements hold up to `Fix128` rounding in the products — the same standard as the
/// rest of this module, not an exact-arithmetic claim.
///
/// # ⚠️ Endpoint contacts are excluded, and that is not a weakening
///
/// The closest points must be **strictly interior** to both segments at the instant they
/// meet. A clamped parameter means the closest approach is at a vertex, so the
/// configuration is vertex-vertex or vertex-edge rather than edge-edge, and it is the
/// vertex-face stage that owns it. "Which side was edge `a` on" is not even well defined
/// there: for two coplanar neighbours in the same sheet the separation direction lies *in*
/// the sheet, and its sign flips on any slight deformation.
///
/// Measured on the folded 5x5 scene of `test_cloth_self_collision`: without this condition
/// the stage fired on in-sheet neighbours with `s = 1, t = 0` (several pairs meeting at one
/// shared vertex, reported with identical gaps), and the layer gap with self-contact ON
/// dropped to 1.8748 against 2.7589 with it OFF. Every pair it fired on had a clamped
/// parameter; none were interior crossings.
///
/// # What it still does not see
///
/// A pair that crosses and crosses back inside one frame ends on the side it started on, so
/// `gap` comes out positive and the instrument does not count it. It is also not
/// interpenetrating at the end of the frame, which is the property `step` maintains.
///
/// `None` means the pair never met: either no coplanarity root survives, or no bracketed
/// instant brings the segments within `thickness`, or the end configuration is parallel and
/// has no isolated closest pair to state the constraint on.
fn edge_pair_frame_contact(
    a0: (Vec3Fix, Vec3Fix),
    a1: (Vec3Fix, Vec3Fix),
    b0: (Vec3Fix, Vec3Fix),
    b1: (Vec3Fix, Vec3Fix),
    thickness: Fix128,
) -> Option<FrameEdgeContact> {
    let control = coplanarity_control_points(a0, a1, b0, b1);
    let mut times = [Fix128::ZERO; 4];
    let mut found = 0usize;
    push_coplanarity_root_times(
        control,
        Fix128::ZERO,
        Fix128::ONE,
        COPLANARITY_SUBDIVISION_DEPTH,
        &mut times,
        &mut found,
    );
    if found == 0 {
        return None; // the two edges are never coplanar inside this frame
    }

    // Coplanar is not the same as touching: two edges in a common plane can still be far
    // apart. Require that one of the bracketed instants actually brings them together.
    let thickness_sq = thickness * thickness;
    let mut met = false;
    for tau in &times[..found] {
        let pa0 = at_frame_time(a0.0, a0.1, *tau);
        let pa1 = at_frame_time(a1.0, a1.1, *tau);
        let pb0 = at_frame_time(b0.0, b0.1, *tau);
        let pb1 = at_frame_time(b1.0, b1.1, *tau);
        let Some((s, t)) = closest_points_on_segments(pa0, pa1, pb0, pb1) else {
            continue; // degenerate or parallel at this instant
        };
        if !is_interior(s) || !is_interior(t) {
            continue; // endpoint contact: not this stage's to resolve (see below)
        }
        let ca = pa0 + (pa1 - pa0) * s;
        let cb = pb0 + (pb1 - pb0) * t;
        if (ca - cb).length_squared() < thickness_sq {
            met = true;
            break;
        }
    }
    if !met {
        return None;
    }

    // The separation direction is read off the **start** of the frame. Reading it from the
    // end instead would point the wrong way for exactly the pairs this stage exists for: a
    // pair that tunnelled has its end-of-frame difference on the far side, so a correction
    // built from it would push the two edges further through each other.
    let start_difference = closest_points_on_segments(a0.0, a1.0, b0.0, b1.0).map(|(s, t)| {
        let ca = a0.0 + (a1.0 - a0.0) * s;
        let cb = b0.0 + (b1.0 - b0.0) * t;
        ca - cb
    });
    let normal = match start_difference.and_then(Vec3Fix::try_normalize) {
        Some(n) => n,
        // The edges already met at the start of the frame (or were parallel then): fall back
        // to their common perpendicular, the direction that separates them without rotating
        // either one. A pair with no normal is a pair with no correction.
        None => (a1.0 - a0.0).cross(b1.0 - b0.0).try_normalize()?,
    };

    // The constraint is stated on the end-of-frame configuration, which is what the solver
    // is allowed to move.
    let (s, t) = closest_points_on_segments(a0.1, a1.1, b0.1, b1.1)?;
    let ca = a0.1 + (a1.1 - a0.1) * s;
    let cb = b0.1 + (b1.1 - b0.1) * t;
    Some(FrameEdgeContact {
        s,
        t,
        normal,
        gap: normal.dot(ca - cb),
    })
}

/// The signed angle between the face normals of hinge `(x3, x4)` with opposite vertices `x1`,
/// `x2`, and its gradients `[∂θ/∂x1, ∂θ/∂x2, ∂θ/∂x3, ∂θ/∂x4]` (Bridson et al. 2003); `None` for a
/// degenerate face or edge
fn hinge_signed_angle(
    x1: Vec3Fix,
    x2: Vec3Fix,
    x3: Vec3Fix,
    x4: Vec3Fix,
) -> Option<(Fix128, [Vec3Fix; 4])> {
    let e = x4 - x3;
    let e_len = e.length();
    let big_n1 = (x1 - x3).cross(x1 - x4);
    let big_n2 = (x2 - x4).cross(x2 - x3);
    let l1 = big_n1.length_squared();
    let l2 = big_n2.length_squared();
    if e_len.is_zero() || l1.is_zero() || l2.is_zero() {
        return None;
    }
    let n1 = big_n1 / big_n1.length();
    let n2 = big_n2 / big_n2.length();
    let e_hat = e / e_len;
    let theta = Fix128::atan2(n1.cross(n2).dot(e_hat), n1.dot(n2));
    let a1 = big_n1 / l1;
    let a2 = big_n2 / l2;
    let inv_e = Fix128::ONE / e_len;
    let u1 = a1 * e_len;
    let u2 = a2 * e_len;
    let u3 = a1 * ((x1 - x4).dot(e) * inv_e) + a2 * ((x2 - x4).dot(e) * inv_e);
    let u4 = -(a1 * ((x1 - x3).dot(e) * inv_e) + a2 * ((x2 - x3).dot(e) * inv_e));
    // Bridson's modes point against the increase of this θ: the gradients are their negatives
    Some((theta, [-u1, -u2, -u3, -u4]))
}

/// Find shared edge between two triangles and create a bending constraint
fn find_shared_edge(
    tri_a: &[usize; 3],
    tri_b: &[usize; 3],
    positions: &[Vec3Fix],
) -> Option<BendConstraint> {
    for ia in 0..3 {
        for ib in 0..3 {
            let a0 = tri_a[ia];
            let a1 = tri_a[(ia + 1) % 3];
            let b0 = tri_b[ib];
            let b1 = tri_b[(ib + 1) % 3];

            if (a0 == b0 && a1 == b1) || (a0 == b1 && a1 == b0) {
                // Shared edge found
                let opposite_a = tri_a[(ia + 2) % 3];
                let opposite_b = tri_b[(ib + 2) % 3];

                // Compute rest dihedral angle
                let edge = positions[a1] - positions[a0];
                let n1 = edge.cross(positions[opposite_a] - positions[a0]);
                let n2 = edge.cross(positions[opposite_b] - positions[a0]);

                let n1_len = n1.length();
                let n2_len = n2.length();
                let rest_angle = if n1_len.is_zero() || n2_len.is_zero() {
                    Fix128::ZERO
                } else {
                    // Compute actual dihedral angle via atan2(sin, cos)
                    let n1u = n1 / n1_len;
                    let n2u = n2 / n2_len;
                    let cos_val = n1u.dot(n2u);
                    let sin_val = n1u.cross(n2u).length();
                    Fix128::atan2(sin_val, cos_val)
                };

                let rest_signed = hinge_signed_angle(
                    positions[opposite_a],
                    positions[opposite_b],
                    positions[a0],
                    positions[a1],
                )
                .map_or(Fix128::ZERO, |(theta, _)| theta);
                return Some(BendConstraint {
                    i0: a0,
                    i1: a1,
                    i2: opposite_a,
                    i3: opposite_b,
                    rest_angle,
                    rest_signed,
                });
            }
        }
    }
    None
}

// ============================================================================
// Tests
// ============================================================================

/// Test-only record of the poses at every substep boundary of the last step on this
/// thread, the frame-end pose of the substeps last (the simulated path, for path-sampled
/// crossing counts). Kept out of the cloth so the state has no test-only field.
#[cfg(all(test, feature = "std"))]
pub(crate) mod subframe_probe {
    use super::Vec3Fix;
    use std::cell::RefCell;
    use std::vec::Vec;

    std::thread_local! {
        static POSES: RefCell<Vec<Vec<Vec3Fix>>> = const { RefCell::new(Vec::new()) };
    }

    /// Start of a step: forget the last step's poses.
    pub(crate) fn clear() {
        POSES.with(|p| p.borrow_mut().clear());
    }

    /// One substep boundary.
    pub(crate) fn push(positions: &[Vec3Fix]) {
        POSES.with(|p| p.borrow_mut().push(positions.to_vec()));
    }

    /// The last step's poses, in order (empties the record).
    pub(crate) fn take() -> Vec<Vec<Vec3Fix>> {
        POSES.with(|p| core::mem::take(&mut *p.borrow_mut()))
    }
}

/// Test-only view of the impact-zone stage: a switch to turn it off (to compare against the
/// repair passes alone) and a log of the frames it fired in, with the kinetic energy and the
/// angular momentum about the origin before and after it, and the largest zone.
#[cfg(all(test, feature = "std"))]
pub(crate) mod zone_probe {
    use super::{Cloth, Fix128};
    use std::cell::{Cell, RefCell};
    use std::vec::Vec;

    /// (kinetic energy, angular momentum about the origin), as f64 for reporting
    pub(crate) type Measure = (f64, [f64; 3]);

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Fired {
        pub before: Measure,
        pub after: Measure,
        /// free (not pinned) particles in the largest zone
        pub max_zone: usize,
        /// zones (distinct roots holding a free particle) at the end of the call
        pub zones: usize,
        /// free particles in frozen zones at the end of the call
        pub frozen: usize,
    }

    std::thread_local! {
        static OFF: Cell<bool> = const { Cell::new(false) };
        static LOG: RefCell<Vec<Fired>> = const { RefCell::new(Vec::new()) };
        static STALLS: Cell<usize> = const { Cell::new(0) };
        static MOVING_PINS: Cell<usize> = const { Cell::new(0) };
        static CROSSING_ONLY: Cell<bool> = const { Cell::new(false) };
    }

    /// Measurement arm of rev 18 (c), "Z5 off": the zones take only the hit pairs whose
    /// trajectory crosses (the sign of the pair's signed volume differs between the frame
    /// start and the trial positions). The sign is a rounded `Fix128` product, not an exact
    /// predicate: this arm measures a cost and decides nothing in production.
    pub(crate) fn crossing_only() -> bool {
        CROSSING_ONLY.with(Cell::get)
    }
    pub(crate) fn set_crossing_only(v: bool) {
        CROSSING_ONLY.with(|c| c.set(v));
    }

    /// A zone call stopped on a round that neither merged nor froze (the frame started
    /// crossed among frozen particles).
    pub(crate) fn record_stall() {
        STALLS.with(|c| c.set(c.get() + 1));
    }
    /// Stalls since the last call, and reset.
    pub(crate) fn take_stalls() -> usize {
        STALLS.with(|c| c.replace(0))
    }
    /// A zone round froze a zone around a pinned member that is not at its frame-start
    /// value (a pin on its path): the free members go back to the start, the pin does not.
    pub(crate) fn record_moving_pin() {
        MOVING_PINS.with(|c| c.set(c.get() + 1));
    }
    /// Moving pins met by zone freezes since the last call, and reset.
    pub(crate) fn take_moving_pins() -> usize {
        MOVING_PINS.with(|c| c.replace(0))
    }

    pub(crate) fn off() -> bool {
        OFF.with(Cell::get)
    }
    pub(crate) fn set_off(v: bool) {
        OFF.with(|c| c.set(v));
    }
    pub(crate) fn count() -> usize {
        LOG.with(|l| l.borrow().len())
    }
    pub(crate) fn take() -> Vec<Fired> {
        LOG.with(|l| core::mem::take(&mut *l.borrow_mut()))
    }
    pub(crate) fn record(
        before: Measure,
        after: Measure,
        max_zone: usize,
        zones: usize,
        frozen: usize,
    ) {
        LOG.with(|l| {
            l.borrow_mut().push(Fired {
                before,
                after,
                max_zone,
                zones,
                frozen,
            })
        });
    }
    pub(crate) fn energy_and_momentum(c: &Cloth) -> Measure {
        let mut ke = 0.0;
        let mut am = [0.0f64; 3];
        for i in 0..c.particle_count() {
            if c.inv_masses[i].is_zero() {
                continue;
            }
            let m = (Fix128::ONE / c.inv_masses[i]).to_f64();
            let v = c.velocities[i];
            let x = c.positions[i];
            let (vx, vy, vz) = (v.x.to_f64(), v.y.to_f64(), v.z.to_f64());
            let (px, py, pz) = (x.x.to_f64(), x.y.to_f64(), x.z.to_f64());
            ke += 0.5 * m * (vx * vx + vy * vy + vz * vz);
            am[0] += m * (py * vz - pz * vy);
            am[1] += m * (pz * vx - px * vz);
            am[2] += m * (px * vy - py * vx);
        }
        (ke, am)
    }
}

/// Samples per frame of the sampled crossing counter in the test premises.
#[cfg(test)]
const PREMISE_SAMPLES: u32 = 64;

/// "No crossing left" over the frame `start → positions`, by two counts: the sampled
/// vertex–triangle count over the path is 0, and no vertex ends inside a triangle on the
/// other side of its plane from where it started (end-pose orient3d). The two look at
/// different poses but share the exact predicate [`exact_vf_probe_scaled`], so a fault in
/// that predicate would hide in both; it is pinned on its own integer closed forms in
/// `the_exact_vertex_triangle_probe_matches_its_closed_forms`. The end-pose count is an upper
/// check, not a crossing count: a vertex that passes the plane outside the triangle and ends
/// under it counts there without a crossing.
#[cfg(test)]
fn assert_nothing_left(cloth: &Cloth, start: &[Vec3Fix]) {
    let sampled = cloth.sampled_vf_crossings(start, PREMISE_SAMPLES);
    let wrong = cloth.end_pose_wrong_side(start);
    assert!(
        sampled == 0 && wrong == 0,
        "a crossing is left (sampled {sampled}, wrong side at the end {wrong})"
    );
}

/// The premise counters' resolution: no vertex moves relative to another by more than
/// `2 · max |displacement| / PREMISE_SAMPLES` between two samples, so a scene whose crossing
/// points lie at least `edge_distance` (m) from every triangle edge involved, with
/// `edge_distance` above that bound, cannot hit the counter's ambiguous case. The distance is
/// the scene's own closed form, stated where it is passed.
#[cfg(test)]
fn assert_clear_of_edges(cloth: &Cloth, start: &[Vec3Fix], edge_distance: f64) {
    let reach = start
        .iter()
        .zip(&cloth.positions)
        .map(|(a, b)| (*b - *a).length().to_f64())
        .fold(0.0f64, f64::max)
        * 2.0
        / f64::from(PREMISE_SAMPLES);
    assert!(
        edge_distance > reach,
        "the crossing is {edge_distance} m from an edge, within the sampling reach {reach} m"
    );
}

/// A point in raw `Fix128` units times `samples`: `start · (samples − k) + end · k`, exact
/// (test-only, for the sampled crossing counter).
#[cfg(test)]
fn scaled_sample(start: Vec3Fix, end: Vec3Fix, k: u32, samples: u32) -> [num_bigint::BigInt; 3] {
    use num_bigint::BigInt;
    let raw = |f: Fix128| (i128::from(f.hi) << 64) | i128::from(f.lo);
    let w = |a: Fix128, b: Fix128| {
        BigInt::from(raw(a)) * BigInt::from(samples - k) + BigInt::from(raw(b)) * BigInt::from(k)
    };
    [w(start.x, end.x), w(start.y, end.y), w(start.z, end.z)]
}

/// (side, inside) of vertex `x` against triangle `[a, b, c]`, exact on integer points:
/// side = sign of `det(b − a, c − a, x − a)`; inside = the three edge tests
/// `((v − u) × (x − u)) · n` are all `≥ 0` and not all zero, `n = (b − a) × (c − a)`.
#[cfg(test)]
fn exact_vf_probe_scaled(
    x: &[num_bigint::BigInt; 3],
    a: &[num_bigint::BigInt; 3],
    b: &[num_bigint::BigInt; 3],
    c: &[num_bigint::BigInt; 3],
) -> (i8, bool) {
    use num_bigint::{BigInt, Sign};
    type P = [BigInt; 3];
    let sub = |u: &P, v: &P| -> P { [&u[0] - &v[0], &u[1] - &v[1], &u[2] - &v[2]] };
    let cross = |u: &P, v: &P| -> P {
        [
            &u[1] * &v[2] - &u[2] * &v[1],
            &u[2] * &v[0] - &u[0] * &v[2],
            &u[0] * &v[1] - &u[1] * &v[0],
        ]
    };
    let dot = |u: &P, v: &P| -> BigInt { &u[0] * &v[0] + &u[1] * &v[1] + &u[2] * &v[2] };
    let sign = |v: &BigInt| match v.sign() {
        Sign::Minus => -1i8,
        Sign::NoSign => 0,
        Sign::Plus => 1,
    };
    let n = cross(&sub(b, a), &sub(c, a));
    let side = sign(&dot(&n, &sub(x, a)));
    let edge = |u: &P, v: &P| sign(&dot(&cross(&sub(v, u), &sub(x, u)), &n));
    let e = [edge(a, b), edge(b, c), edge(c, a)];
    (side, e.iter().all(|&s| s >= 0) && e.iter().any(|&s| s > 0))
}

/// [`exact_vf_probe_scaled`] on one pose.
#[cfg(test)]
fn exact_vf_probe(x: Vec3Fix, a: Vec3Fix, b: Vec3Fix, c: Vec3Fix) -> (i8, bool) {
    let one = |v: Vec3Fix| scaled_sample(v, v, 0, 1);
    exact_vf_probe_scaled(&one(x), &one(a), &one(b), &one(c))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(feature = "std"))]
    use alloc::format;

    /// One hinge: shared edge (0, 1), opposite vertices 2 (z > 0) and 3 (z < 0), flat at rest in y = 0
    fn hinge() -> Cloth {
        let h = Fix128::from_ratio(1, 2);
        let rest = vec![
            Vec3Fix::new(Fix128::ZERO, Fix128::ZERO, Fix128::ZERO),
            Vec3Fix::new(Fix128::ONE, Fix128::ZERO, Fix128::ZERO),
            Vec3Fix::new(h, Fix128::ZERO, Fix128::ONE),
            Vec3Fix::new(h, Fix128::ZERO, -Fix128::ONE),
        ];
        Cloth::from_mesh(rest, vec![[0, 1, 2], [1, 0, 3]], Fix128::ONE)
    }

    /// The hinge folded exactly onto itself: vertex 3 mirrored to the side of vertex 2, `y` off
    /// the plane by `y_off`
    fn folded(y_off: Fix128) -> Cloth {
        let mut c = hinge();
        assert_eq!(c.bend_constraints.len(), 1, "one hinge");
        c.positions[3] = Vec3Fix::new(
            Fix128::from_ratio(1, 2),
            y_off,
            Fix128::ONE / Fix128::from_int(2),
        );
        c
    }

    /// One bend pass of a hinge with vertex 3 at `(1/2, y, z)`, with or without the fold branch;
    /// whether it moved and the positions
    fn bend_pass(y: Fix128, z: Fix128, fold_branch: bool) -> (bool, Vec<Vec3Fix>) {
        let mut c = hinge();
        c.positions[3] = Vec3Fix::new(Fix128::from_ratio(1, 2), y, z);
        let before = c.positions.clone();
        c.solve_bend(Fix128::from_ratio(1, 60), fold_branch);
        (c.positions != before, c.positions)
    }

    /// Folded exactly onto itself: the unsigned-angle formula alone leaves it (zero gradient);
    /// with the fold branch the hinge is projected, out of the plane
    #[test]
    fn the_exact_fold_is_corrected_by_the_fold_branch() {
        let half = Fix128::from_ratio(1, 2);
        let (alone, _) = bend_pass(Fix128::ZERO, half, false);
        assert!(!alone, "the formula alone: no correction at the exact fold");
        let (moved, p) = bend_pass(Fix128::ZERO, half, true);
        assert!(moved, "the fold branch projects the exact fold");
        assert!(p.iter().any(|v| !v.y.is_zero()), "it leaves the plane");
    }

    /// One ulp (2^-64) off the fold: the formula alone rounds its correction to nothing (the band
    /// an exact-fold test would miss); with the fold branch it is projected and repeated passes
    /// open the hinge
    #[test]
    fn one_ulp_off_the_fold_is_corrected_by_the_fold_branch() {
        let half = Fix128::from_ratio(1, 2);
        let ulp = Fix128::from_raw(0, 1);
        let (alone, _) = bend_pass(ulp, half, false);
        assert!(
            !alone,
            "measured: the formula alone underflows one ulp off the fold"
        );
        let mut c = folded(ulp);
        let start = c.positions[3];
        c.solve_bend(Fix128::from_ratio(1, 60), true);
        assert_ne!(c.positions[3], start, "one ulp off the fold is projected");
        for _ in 0..400 {
            c.solve_bend(Fix128::from_ratio(1, 60), true);
        }
        let opened = (c.positions[3] - start).length();
        assert!(
            opened > Fix128::from_ratio(1, 100),
            "opened {}",
            opened.to_f64()
        );
    }

    /// Hinge angles from 2^-1 down to one ulp off the fold (vertex 3 at `(1/2, 2^-k, 1/2)`):
    /// with the fold branch every one of the 64 gets a non-zero correction (nothing compared
    /// fails), and the formula alone leaves a band of them
    #[test]
    fn a_sweep_of_hinge_angles_to_the_fold_never_gives_a_zero_correction() {
        let half = Fix128::from_ratio(1, 2);
        let mut compared = 0;
        let mut zero_alone = 0;
        for k in 1..=64u32 {
            let y = Fix128::from_raw(0, 1u64 << (64 - k));
            let (moved, _) = bend_pass(y, half, true);
            assert!(moved, "zero correction 2^-{k} off the fold");
            compared += 1;
            if !bend_pass(y, half, false).0 {
                zero_alone += 1;
            }
        }
        assert_eq!(compared, 64);
        assert!(
            zero_alone > 0,
            "the formula alone leaves a band next to the fold"
        );
    }

    /// No gap and no overlap: on the 64 angles next to the fold and on both sides of the right
    /// angle (d = 0, vertex 3 straight above the edge), the pass with the branch equals the pass
    /// without it whenever that moves anything, and moves when it does not (the branch condition
    /// as the code tests it: d > 0, error not zero, every correction rounded to zero)
    #[test]
    fn the_fold_branch_has_no_gap_and_no_overlap() {
        let half = Fix128::from_ratio(1, 2);
        let mut configs: Vec<(Fix128, Fix128)> = (1..=64u32)
            .map(|k| (Fix128::from_raw(0, 1u64 << (64 - k)), half))
            .collect();
        for k in [1u32, 8, 32, 63] {
            let z = Fix128::from_raw(0, 1u64 << (64 - k));
            configs.push((half, z));
            configs.push((half, -z));
        }
        configs.push((half, Fix128::ZERO));
        let (mut by_formula, mut by_branch) = (0, 0);
        for (y, z) in configs {
            let (alone_moved, alone) = bend_pass(y, z, false);
            let (moved, with) = bend_pass(y, z, true);
            if alone_moved {
                assert_eq!(
                    with,
                    alone,
                    "y {} z {}: the branch replaced a working pass",
                    y.to_f64(),
                    z.to_f64()
                );
                by_formula += 1;
            } else {
                assert!(
                    moved,
                    "y {} z {}: neither the formula nor the branch moved it",
                    y.to_f64(),
                    z.to_f64()
                );
                by_branch += 1;
            }
        }
        assert!(
            by_formula > 0 && by_branch > 0,
            "both sides compared: {by_formula} / {by_branch}"
        );
    }

    /// A hinge at exactly a right angle (d = 0, vertex 3 straight above the edge) whose rest is the
    /// same right angle on the mirror side, one raw unit wider, is left as it is. The MODEL
    /// (module doc, "Approximation: bending through a fold") solves the unsigned dihedral angle,
    /// which cannot tell a hinge from its mirror: the unsigned error here is one raw unit, and at
    /// d = 0 the unsigned gradient is at its largest (sin = 1), so a correction that rounds to
    /// zero means the constraint is met to `Fix128` resolution, not the vanishing gradient the
    /// fold branch repairs. The fold branch is scoped to hinges folded past a right angle
    /// (`n̂₁ · n̂₂ > 0`); projecting a hinge outside that scope by the signed angle (error near π
    /// here) is what the MODEL measured and rejected
    #[test]
    fn a_right_angle_hinge_met_to_resolution_is_not_projected() {
        let half = Fix128::from_ratio(1, 2);
        let mut c = hinge();
        c.positions[3] = Vec3Fix::new(half, half, Fix128::ZERO);
        let p = &c.positions;
        let (theta, _) = hinge_signed_angle(p[2], p[3], p[0], p[1]).expect("a hinge");
        assert_eq!(theta.abs(), Fix128::HALF_PI, "exactly a right angle");
        let wider = Fix128::HALF_PI + Fix128::from_raw(0, 1);
        let mirrored = if theta.is_negative() { wider } else { -wider };
        c.bend_constraints[0].rest_angle = wider;
        c.bend_constraints[0].rest_signed = mirrored;
        let before = c.positions.clone();
        let mut alone = c.clone();
        alone.solve_bend(Fix128::from_ratio(1, 60), false);
        assert_eq!(
            alone.positions, before,
            "the formula rounds the correction to zero"
        );
        c.solve_bend(Fix128::from_ratio(1, 60), true);
        assert_eq!(c.positions, before, "a right-angle hinge is not projected");
    }

    /// The face-normal gradients are the gradients of the signed angle: every vertex and axis
    /// against a central difference (f64), on hinges near flat, in between, past a right angle and
    /// near the fold
    #[test]
    fn the_face_normal_gradients_are_the_derivatives_of_the_signed_angle() {
        let r = |n: i64, d: i64| Fix128::from_ratio(n, d);
        let base = [
            Vec3Fix::ZERO,
            Vec3Fix::new(Fix128::ONE, Fix128::ZERO, r(1, 10)),
        ];
        let a = Vec3Fix::new(r(1, 2), r(1, 3), Fix128::ONE);
        // vertex 2 (y, z): near flat, in between, past a right angle, near the fold
        let cases = [
            (r(1, 64), -Fix128::ONE),
            (r(1, 2), -r(1, 2)),
            (r(1, 2), r(1, 4)),
            (r(1, 64), Fix128::ONE),
        ];
        let h = Fix128::from_ratio(1, 1 << 20);
        let mut compared = 0;
        for (y, z) in cases {
            let p = [a, Vec3Fix::new(r(2, 5), y, z), base[0], base[1]];
            let (_, grads) = hinge_signed_angle(p[0], p[1], p[2], p[3]).expect("hinge");
            for (i, g) in grads.iter().enumerate() {
                for axis in 0..3 {
                    let shift = |s: Fix128| {
                        let mut q = p;
                        let d = match axis {
                            0 => Vec3Fix::new(s, Fix128::ZERO, Fix128::ZERO),
                            1 => Vec3Fix::new(Fix128::ZERO, s, Fix128::ZERO),
                            _ => Vec3Fix::new(Fix128::ZERO, Fix128::ZERO, s),
                        };
                        q[i] = q[i] + d;
                        hinge_signed_angle(q[0], q[1], q[2], q[3])
                            .expect("hinge")
                            .0
                            .to_f64()
                    };
                    let fd = (shift(h) - shift(-h)) / (2.0 * h.to_f64());
                    let an = [g.x, g.y, g.z][axis].to_f64();
                    let tol = 1e-6 * (1.0 + an.abs());
                    assert!(
                        (fd - an).abs() < tol,
                        "case ({}, {}) x{i} axis {axis}: difference {fd} vs gradient {an}",
                        y.to_f64(),
                        z.to_f64()
                    );
                    compared += 1;
                }
            }
        }
        assert_eq!(compared, 48);
    }

    #[test]
    fn test_cloth_creation() {
        let cloth = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::from_int(2),
            Fix128::from_int(2),
            5,
            5,
            Fix128::from_ratio(1, 100),
        );

        assert_eq!(cloth.particle_count(), 25);
        assert!(
            !cloth.edge_constraints.is_empty(),
            "Should have edge constraints"
        );
    }

    #[test]
    fn test_cloth_pinning() {
        let mut cloth = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::from_int(2),
            Fix128::from_int(2),
            5,
            5,
            Fix128::from_ratio(1, 100),
        );

        cloth.pin_top_row(5);
        assert_eq!(cloth.pinned.len(), 5);

        for i in 0..5 {
            assert!(cloth.inv_masses[i].is_zero(), "Top row should be pinned");
        }
    }

    #[test]
    fn test_cloth_drape() {
        let mut cloth = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::from_int(2),
            Fix128::from_int(2),
            5,
            5,
            Fix128::from_ratio(1, 100),
        );
        cloth.pin_top_row(5);

        let dt = Fix128::from_ratio(1, 60);
        for _ in 0..120 {
            cloth.step(dt);
        }

        // Bottom row should drape below starting position
        // With constraints, the cloth stretches slowly; verify it moved downward
        let initial_y = cloth.positions[0].y.to_f32(); // top row (pinned)
        let bottom_y = cloth.positions[20].y.to_f32(); // bottom row
        assert!(
            bottom_y < initial_y,
            "Bottom should be below top, top={initial_y}, bottom={bottom_y}"
        );
    }

    /// 折り返して 2 層が重なった布で、自己接触が層を引き離すことを確かめる
    ///
    /// ⚠️ **旧 scene (5x5 を上端 pin で吊るす) は自己交差しなかったので、
    /// `self_collision = false` にしても green だった** (2026-09-29 破壊試験で実測:
    /// 最小粒子間距離 0.49994 に対し判定閾値 0.025 = 余裕 20 倍、`too_close` は 0 で
    /// assert は `0 < 25`) 余裕を締め直しても「自己交差しない場面で自己接触を測っている」
    /// ことは変わらないので、**scene を置換**した
    ///
    /// 折り返しは**等長**なので辺拘束と喧嘩しない (行 3 → `(y=1, z=2)`、行 4 → `(y=1, z=1)`
    /// で全ての辺と対角が元の長さを保つ) 行 1 と行 4 は辺で繋がっていない重なり対になる
    ///
    /// ⚠️ この test が言えるのは **粒子-粒子の斥力が働いていること**だけです
    /// 頂点が三角形の内部を通り抜ける経路は粒子-粒子では原理的に見られないので、
    /// そちらは `tests/analytic_self_contact.rs` の目標 oracle が担当する
    #[test]
    fn test_cloth_self_collision() {
        fn folded(self_collision: bool) -> Fix128 {
            const R: usize = 5;
            let mut cloth = Cloth::new_grid(
                Vec3Fix::ZERO,
                Fix128::from_int(4),
                Fix128::from_int(4),
                R,
                R,
                Fix128::from_ratio(1, 100),
            );
            cloth.config.self_collision = self_collision;
            // 層間 (1.0) より大きく取って、重なりが判定に入るようにする
            cloth.config.self_collision_distance = Fix128::from_ratio(3, 2);
            cloth.config.gravity = Vec3Fix::ZERO;
            for x in 0..R {
                cloth.positions[3 * R + x] =
                    Vec3Fix::new(cloth.positions[x].x, Fix128::ONE, Fix128::from_int(2));
                cloth.positions[4 * R + x] =
                    Vec3Fix::new(cloth.positions[x].x, Fix128::ONE, Fix128::ONE);
            }
            cloth.prev_positions = cloth.positions.clone();
            for x in 0..R {
                cloth.inv_masses[x] = Fix128::ZERO;
            }
            cloth.step(Fix128::from_ratio(1, 60));
            // 行 1 と行 4 の層間最小距離
            let mut gap = Fix128::from_int(1 << 20);
            for x in 0..R {
                let d = (cloth.positions[4 * R + x] - cloth.positions[R + x]).length();
                if d < gap {
                    gap = d;
                }
            }
            gap
        }

        let gap_on = folded(true);
        let gap_off = folded(false);
        assert!(
            gap_on > gap_off,
            "自己接触を有効にしても層が引き離されていない (ON {} <= OFF {})",
            gap_on.to_f32(),
            gap_off.to_f32()
        );
    }

    // ---- vertex-face self-contact -----------------------------------

    /// `closest_point_on_triangle` の 7 領域を閉形式で固定する
    ///
    /// 三角形は `a = (0,0,0)`, `b = (1,0,0)`, `c = (0,0,1)` (XZ 平面) 座標は全て 2 進小数
    /// なので `Fix128` で厳密、許容差なしの等値で比較できる
    ///
    /// ⚠️ **重心座標も一緒に pin する** 最近接点だけを見ると「辺 `ab` の上」と「面領域で
    /// 辺 `ab` のすぐ内側」が区別できないが、この 2 つは**勾配が違う** (前者は `c` に
    /// 補正が行かない) 出所: 手計算
    #[test]
    fn closest_point_clamps_into_the_edge_and_vertex_regions() {
        let a = Vec3Fix::from_int(0, 0, 0);
        let b = Vec3Fix::from_int(1, 0, 0);
        let c = Vec3Fix::from_int(0, 0, 1);
        let h = Fix128::from_ratio(1, 2);
        let q = Fix128::from_ratio(1, 4);
        let two = Fix128::from_int(2);
        let neg_h = Fix128::ZERO - h;
        let neg_one = Fix128::from_int(-1);
        let o = Fix128::ZERO;
        let i = Fix128::ONE;

        let cases: [(Vec3Fix, Vec3Fix, [Fix128; 3], &str); 7] = [
            // 面領域: 垂線の足 (1/4, 0, 1/4)、w = (1/2, 1/4, 1/4)
            (
                Vec3Fix::new(q, h, q),
                Vec3Fix::new(q, o, q),
                [h, q, q],
                "face",
            ),
            // 辺 ab: p は -z 側に外れる
            (
                Vec3Fix::new(h, h, neg_one),
                Vec3Fix::new(h, o, o),
                [h, h, o],
                "edge ab",
            ),
            // 辺 bc (斜辺): 平面への投影は u + v = 2 > 1
            (
                Vec3Fix::new(i, h, i),
                Vec3Fix::new(h, o, h),
                [o, h, h],
                "edge bc",
            ),
            // 辺 ca: p は -x 側に外れる
            (
                Vec3Fix::new(neg_one, h, h),
                Vec3Fix::new(o, o, h),
                [h, o, h],
                "edge ca",
            ),
            // 頂点 a: ab·ap = ac·ap = -1/2 < 0
            (Vec3Fix::new(neg_h, h, neg_h), a, [i, o, o], "vertex a"),
            // 頂点 b
            (Vec3Fix::new(two, h, neg_h), b, [o, i, o], "vertex b"),
            // 頂点 c
            (Vec3Fix::new(neg_h, h, two), c, [o, o, i], "vertex c"),
        ];

        for (p, expect_q, expect_w, name) in cases {
            let Some((got_q, got_w)) = closest_point_on_triangle(p, a, b, c) else {
                panic!("{name}: 退化していない三角形で None が返った");
            };
            assert_eq!(got_q, expect_q, "{name}: 最近接点");
            assert_eq!(got_w, expect_w, "{name}: 重心座標");
            // 重心座標と最近接点が同じ点を指していること (勾配の整合性の前提)
            assert_eq!(
                a * got_w[0] + b * got_w[1] + c * got_w[2],
                expect_q,
                "{name}: w が最近接点を再構成しない"
            );
        }

        // 退化 (面積 0) は None `Some(a)` 等の「最近接でない点」で誤魔化さない
        for (x, y, z, name) in [
            (a, b, b, "b と c が同一"),
            (a, a, a, "3 頂点が同一"),
            (a, b, Vec3Fix::from_int(2, 0, 0), "3 頂点が同一直線上"),
        ] {
            assert!(
                closest_point_on_triangle(Vec3Fix::new(q, h, q), x, y, z).is_none(),
                "{name}: 面積 0 の三角形で Some が返った"
            );
        }
    }

    /// 頂点-面の判定が頂点-頂点の判定を含む (同じ閾値で取りこぼさない)
    ///
    /// 2 つの根拠を一緒に pin する:
    ///
    /// 1. 点-三角形距離 ≤ 点-頂点距離 (三角形の頂点も三角形の一部なので自明だが、
    ///    `closest_point_on_triangle` の領域分岐が壊れるとここが破れる)
    /// 2. `new_grid` の mesh では、**同じ三角形に属する頂点対は必ず辺拘束にもなっている**
    ///    ので、旧 particle-particle 判定が除外していた対 (= 辺で繋がった対) と、
    ///    新判定が除外する対 (= 三角形に属する頂点) が一致する
    #[test]
    fn point_triangle_subsumes_point_point() {
        let cloth = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::from_int(2),
            Fix128::from_int(2),
            3,
            3,
            Fix128::from_ratio(1, 100),
        );

        // (2) 三角形内の頂点対は全て辺拘束にある
        let mut edges: Vec<(usize, usize)> = cloth
            .edge_constraints
            .iter()
            .map(|c| (c.i0.min(c.i1), c.i0.max(c.i1)))
            .collect();
        edges.sort_unstable();
        for tri in &cloth.triangles {
            for (x, y) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                assert!(
                    edges.binary_search(&(x.min(y), x.max(y))).is_ok(),
                    "三角形 {tri:?} の頂点対 ({x}, {y}) が辺拘束に無い"
                );
            }
        }

        // (1) どの頂点から測っても、三角形までの距離の方が近い
        let a = Vec3Fix::from_int(0, 0, 0);
        let b = Vec3Fix::from_int(1, 0, 0);
        let c = Vec3Fix::from_int(0, 0, 1);
        let probes = [
            Vec3Fix::new(
                Fix128::from_ratio(1, 4),
                Fix128::from_ratio(1, 2),
                Fix128::from_ratio(1, 4),
            ),
            Vec3Fix::new(
                Fix128::from_int(3),
                Fix128::from_int(1),
                Fix128::from_int(-2),
            ),
            Vec3Fix::new(
                Fix128::from_ratio(-3, 4),
                Fix128::ZERO,
                Fix128::from_ratio(7, 8),
            ),
            Vec3Fix::new(
                Fix128::from_int(2),
                Fix128::from_int(2),
                Fix128::from_int(2),
            ),
        ];
        for p in probes {
            let (q, _) = closest_point_on_triangle(p, a, b, c).expect("退化していない");
            let face_d2 = (p - q).length_squared();
            for v in [a, b, c] {
                assert!(
                    face_d2 <= (p - v).length_squared(),
                    "点 {p:?}: 三角形までの距離² {face_d2:?} が頂点までの距離²より大きい"
                );
            }
        }
    }

    /// 接触対の列挙順が結果を変えない (Jacobi 蓄積の決定性)
    ///
    /// ⚠️ **これは「単一スレッドで順序が固定だから決定的」とは別の主張です** 順序が
    /// **どうであっても**同じ、を要求している broad-phase の実装を差し替えても、
    /// SIMD で分割しても、結果が動かないことがここで担保される
    /// (`Fix128` の加算は `Z/2¹²⁸` の厳密な群演算、`tests/reduction_order_independence.rs`)
    #[test]
    fn self_contact_result_is_independent_of_the_pair_order() {
        fn folded_cloth() -> Cloth {
            const R: usize = 5;
            let mut cloth = Cloth::new_grid(
                Vec3Fix::ZERO,
                Fix128::from_int(4),
                Fix128::from_int(4),
                R,
                R,
                Fix128::from_ratio(1, 100),
            );
            cloth.config.self_collision = true;
            cloth.config.self_collision_distance = Fix128::from_ratio(3, 2);
            for x in 0..R {
                cloth.positions[3 * R + x] =
                    Vec3Fix::new(cloth.positions[x].x, Fix128::ONE, Fix128::from_int(2));
                cloth.positions[4 * R + x] =
                    Vec3Fix::new(cloth.positions[x].x, Fix128::ONE, Fix128::ONE);
            }
            cloth
        }

        let mut forward = folded_cloth();
        let mut reverse = folded_cloth();
        let margin = forward.config.self_collision_distance.double();
        let mut candidates = forward.collect_vertex_face_candidates(margin);
        assert!(
            !candidates.is_empty(),
            "折り返した布で接触候補が 0 件 この scene は順序非依存性を試せない"
        );
        forward.solve_vertex_face_self_collision(&candidates);
        candidates.reverse();
        reverse.solve_vertex_face_self_collision(&candidates);

        assert_eq!(
            forward.positions, reverse.positions,
            "接触対を逆順に処理すると結果が変わる = 蓄積が順序依存"
        );
    }

    /// 1 frame で布を貫くはずの頂点が、貫かずに入射側へ戻される
    ///
    /// # scene (閉形式)
    ///
    /// 5x5 の格子を XZ 平面 (`y = 0`) に置き、**辺拘束と曲げ拘束を外して**衝突だけを見る
    /// 粒子 0 以外は全て pin、粒子 0 は far corner の三角形の**内部**の真上
    /// `(3.5, 2, 3.25)` に置いて `v = (0, -240, 0)` で落とす (`dt = 1/60` なので 1 frame の
    /// 変位は `-4`) 落下線 `x + z = 6.75 < 7` は対角線 `x + z = 7` の内側なので、
    /// 三角形 `[(3,3), (4,3), (3,4)]` の内部を通る 粒子 0 はこの三角形の頂点ではない
    ///
    /// 期待: 自己接触 OFF なら `y < 0` (素通り)、ON なら `y > 0` (入射側に残る) で
    /// `remaining_self_contact_crossings` が 0
    #[test]
    fn a_vertex_driven_through_the_sheet_is_pushed_back_to_the_entry_side() {
        fn scene(self_collision: bool) -> (Cloth, Vec<Vec3Fix>) {
            let mut cloth = Cloth::new_grid(
                Vec3Fix::ZERO,
                Fix128::from_int(4),
                Fix128::from_int(4),
                5,
                5,
                Fix128::from_ratio(1, 100),
            );
            // 衝突だけを測るため、内力を外す (布としてでなく三角形集合として見る)
            cloth.edge_constraints.clear();
            cloth.bend_constraints.clear();
            cloth.config.gravity = Vec3Fix::ZERO;
            cloth.config.damping = Fix128::ONE;
            cloth.config.self_collision = self_collision;
            cloth.config.self_collision_distance = Fix128::from_ratio(1, 10);
            for i in 1..cloth.particle_count() {
                cloth.inv_masses[i] = Fix128::ZERO;
            }
            cloth.positions[0] = Vec3Fix::new(
                Fix128::from_ratio(7, 2),
                Fix128::from_int(2),
                Fix128::from_ratio(13, 4),
            );
            cloth.prev_positions[0] = cloth.positions[0];
            cloth.velocities[0] = Vec3Fix::new(Fix128::ZERO, Fix128::from_int(-240), Fix128::ZERO);
            let start = cloth.positions.clone();
            cloth.step(Fix128::from_ratio(1, 60));
            (cloth, start)
        }

        let (off, start_off) = scene(false);
        assert!(
            off.positions[0].y < Fix128::ZERO,
            "自己接触 OFF で粒子が布を素通りしなかった (y = {}) この scene は貫通を試せていない",
            off.positions[0].y.to_f32()
        );
        // 1 frame で布を丸ごと抜けるので終端の交差 (key) は無い: 貫通は軌跡で 2 通りに数える
        let (pairs, sampled, chords) = off.crossing_premise(&start_off);
        assert!(
            pairs > 0 && sampled > 0,
            "自己接触 OFF で貫通が検出されない (pairs {pairs}, sampled {sampled}, chords {chords})"
        );
        // the fall line x + z = 6.75 is 0.25/√2 ≈ 0.177 from the diagonal x + z = 7 and
        // 0.25 from the edge z = 3 of the triangle it crosses
        assert_clear_of_edges(&off, &start_off, 0.17);

        let (on, start_on) = scene(true);
        assert_nothing_left(&on, &start_on);
        assert_eq!(
            on.remaining_self_contact_crossings(&start_on),
            0,
            "自己接触 ON で貫通が残った (y = {})",
            on.positions[0].y.to_f32()
        );
        assert!(
            on.positions[0].y > Fix128::ZERO,
            "自己接触 ON で粒子が布の裏側に居る (y = {}) 押し戻しの向きが入射側でない",
            on.positions[0].y.to_f32()
        );
    }

    // -----------------------------------------------------------------------
    // 近接斥力段の強さ — 自分自身の三角形を除外していることを測る
    //
    // ⚠️ 2026-10-01 の破壊試験で、変異 `M3` (`collect_vertex_face_candidates` から
    // `if i == tri[0] || ... { continue }` を外す) が **lib / 統合 oracle とも green**
    // で生き残りました 自分自身の対では最近接点が頂点自身になり、`delta` への寄与が
    // 同じ index で厳密に相殺するので、**位置の差として出るのは `hits` の水増しによる
    // 平均化の弱まりだけ**です 以下 2 本はその弱まりを直接測ります
    // -----------------------------------------------------------------------

    /// 候補対に「その三角形自身の頂点」が現れない (契約)
    ///
    /// ⚠️ **これは `collect_vertex_face_candidates` の内部条件の言い換えですが、それが
    /// 言い換えでしか固定できない契約です** 下の閉形式 test が「水増しの量」を測り、
    /// 本 test が「水増しが 1 件でも起きていないこと」を測ります 片方だけでは
    /// `M3` が生き残ります (統合 scene では相殺して見えない)
    #[test]
    fn candidate_pairs_never_contain_a_vertex_of_their_own_triangle() {
        let mut cloth = folded_cloth_with_contacts();
        let margin = cloth.config.self_collision_distance.double();
        let candidates = cloth.collect_vertex_face_candidates(margin);
        assert!(
            !candidates.is_empty(),
            "折り返した布で接触候補が 0 件 この scene は契約を試せない"
        );
        for &(vi, ti) in &candidates {
            let tri = cloth.triangles[ti as usize];
            assert!(
                vi as usize != tri[0] && vi as usize != tri[1] && vi as usize != tri[2],
                "候補対 ({vi}, {ti}) が三角形 {tri:?} 自身の頂点を含む \
                 自分の面に対する斥力は delta では相殺するが hits を水増しして \
                 他の接触の補正を薄める"
            );
        }
        // 自己対が混ざっていないことを件数でも押さえる (不在でなく数で判定する)
        let self_pairs = cloth
            .triangles
            .iter()
            .enumerate()
            .map(|(ti, tri)| {
                candidates
                    .iter()
                    .filter(|&&(vi, cti)| {
                        cti as usize == ti
                            && (vi as usize == tri[0]
                                || vi as usize == tri[1]
                                || vi as usize == tri[2])
                    })
                    .count()
            })
            .sum::<usize>();
        assert_eq!(self_pairs, 0, "自己対が {self_pairs} 件混ざっている");
        // 実際に解いても三角形の頂点が自分の面から押されない (念のため後段でも測る)
        let before = cloth.positions.clone();
        cloth.solve_vertex_face_self_collision(&candidates);
        assert!(
            before != cloth.positions,
            "折り返した布で斥力が 1 bit も発火しない この scene は判別に向かない"
        );
    }

    /// 近接斥力 1 回で、頂点-面の隙間が **厳密に** `thickness` になる (閉形式)
    ///
    /// # scene (全ての値が 2 進小数なので許容差なしの等値 assert が書ける)
    ///
    /// 三角形 `a = (0,0,0)`, `b = (1,0,0)`, `c = (0,0,1)` (XZ 平面)、頂点
    /// `p = (1/4, 1/8, 1/4)` 最近接点は面領域の `q = (1/4, 0, 1/4)` で重心座標は
    /// `(w₀, w₁, w₂) = (1/2, 1/4, 1/4)` (`tests/analytic_self_contact.rs` 節 A と同じ配置)
    ///
    /// 逆質量を `w_p = 1/2`, `w_a = 1`, `w_b = w_c = 2` に選ぶと分母が **厳密に 1** になる:
    ///
    /// ```text
    /// denom = w_p + w_a w₀² + w_b w₁² + w_c w₂² = 1/2 + 1/4 + 2/16 + 2/16 = 1
    /// s     = (thickness − |p−q|) / denom = (1/4 − 1/8) / 1 = 1/8
    /// Δp    = +s·w_p·n = +1/16·n      (n = (0,1,0))
    /// Δa    = −s·w_a·w₀·n = −1/16·n   Δb = −s·w_b·w₁·n = −1/16·n   Δc = −1/16·n
    /// ```
    ///
    /// `Δa = Δb = Δc` なので三角形は XZ 平面に平行なまま `−1/16` 平行移動し、隙間は
    /// `1/8 + 1/16 + 1/16 = 1/4 = thickness` に**なるはず**です
    ///
    /// # ⚠️ 変異 `M3` でこの等式が壊れる量
    ///
    /// 自己対 3 件が加わると `hits[a] = hits[b] = hits[c] = 1 + 4 = 5` になり
    /// (`delta` は相殺するので値は変わらない)、三角形の移動量が `1/16` → `1/80` に
    /// 縮んで隙間が `1/8 + 1/16 + 1/80 ≠ 1/4` になります **`delta` でなく `hits` を
    /// 測るのが本 test の役目**です
    #[test]
    fn the_proximity_projection_restores_exactly_the_contact_thickness() {
        let eighth = Fix128::from_ratio(1, 8);
        let quarter = Fix128::from_ratio(1, 4);
        let sixteenth = Fix128::from_ratio(1, 16);

        let mut cloth = Cloth::new_grid(Vec3Fix::ZERO, Fix128::ONE, Fix128::ONE, 2, 2, Fix128::ONE);
        cloth.edge_constraints.clear();
        cloth.bend_constraints.clear();
        cloth.triangles = vec![[1, 2, 3]];
        cloth.config.self_collision = true;
        cloth.config.self_collision_distance = quarter;
        cloth.positions[0] = Vec3Fix::new(quarter, eighth, quarter);
        cloth.positions[1] = Vec3Fix::from_int(0, 0, 0);
        cloth.positions[2] = Vec3Fix::from_int(1, 0, 0);
        cloth.positions[3] = Vec3Fix::from_int(0, 0, 1);
        cloth.inv_masses[0] = Fix128::from_ratio(1, 2);
        cloth.inv_masses[1] = Fix128::ONE;
        cloth.inv_masses[2] = Fix128::from_int(2);
        cloth.inv_masses[3] = Fix128::from_int(2);

        let candidates = cloth.collect_vertex_face_candidates(quarter.double());
        // ⚠️ `M3` を入れるとここが 4 件 ((1,0) / (2,0) / (3,0) が増える) になり red
        assert_eq!(
            candidates,
            vec![(0u32, 0u32)],
            "候補は (頂点 0, 三角形 0) の 1 件だけであるべき"
        );

        cloth.solve_vertex_face_self_collision(&candidates);

        let neg_sixteenth = -sixteenth;
        assert_eq!(
            cloth.positions[0],
            Vec3Fix::new(quarter, eighth + sixteenth, quarter),
            "oracle: Δp = +1/16 (手計算、denom = 1 なので厳密)"
        );
        for (i, expected) in [
            (
                1usize,
                Vec3Fix::new(Fix128::ZERO, neg_sixteenth, Fix128::ZERO),
            ),
            (2, Vec3Fix::new(Fix128::ONE, neg_sixteenth, Fix128::ZERO)),
            (3, Vec3Fix::new(Fix128::ZERO, neg_sixteenth, Fix128::ONE)),
        ] {
            assert_eq!(
                cloth.positions[i], expected,
                "oracle: 三角形は −1/16 平行移動する (頂点 {i})"
            );
        }
        // 三角形は XZ 平面に平行なままなので、隙間は y 差がそのまま距離になる
        assert_eq!(
            cloth.positions[0].y - cloth.positions[1].y,
            quarter,
            "oracle: 1 回の投影で隙間が厳密に thickness = 1/4 になる"
        );
    }

    // -----------------------------------------------------------------------
    // 辺-辺の自己接触
    // -----------------------------------------------------------------------

    /// 辺-辺の最近接パラメータが閉形式と厳密一致する (内部点で最小を取る場合)
    ///
    /// 線分 A `(-1,0,0) → (1,0,0)`、線分 B `(0,1/8,-1) → (0,1/8,1)` は直交し、
    /// 最近接は両方の**中点** `s* = t* = 1/2`、最近接点は `(0,0,0)` と `(0,1/8,0)`、
    /// 距離² は `1/64` (手計算: `a = e = 4`, `b = 0`, `c = −2`, `f = 2`, `denom = 16`、
    /// `s = (bf − ce)/denom = 8/16`、`t = (bs + f)/e = 2/4`)
    #[test]
    fn closest_points_on_segments_matches_the_closed_form_in_the_interior() {
        let eighth = Fix128::from_ratio(1, 8);
        let half = Fix128::from_ratio(1, 2);
        let a0 = Vec3Fix::from_int(-1, 0, 0);
        let a1 = Vec3Fix::from_int(1, 0, 0);
        let b0 = Vec3Fix::new(Fix128::ZERO, eighth, Fix128::from_int(-1));
        let b1 = Vec3Fix::new(Fix128::ZERO, eighth, Fix128::ONE);

        let Some((s, t)) = closest_points_on_segments(a0, a1, b0, b1) else {
            panic!("直交する 2 線分で最近接対が得られなかった");
        };
        assert_eq!(s, half, "oracle: s* = 1/2");
        assert_eq!(t, half, "oracle: t* = 1/2");
        let pa = a0 + (a1 - a0) * s;
        let pb = b0 + (b1 - b0) * t;
        assert_eq!(pa, Vec3Fix::ZERO, "oracle: 最近接点 A = (0,0,0)");
        assert_eq!(
            pb,
            Vec3Fix::new(Fix128::ZERO, eighth, Fix128::ZERO),
            "oracle: 最近接点 B = (0,1/8,0)"
        );
        assert_eq!(
            (pa - pb).length_squared(),
            Fix128::from_ratio(1, 64),
            "oracle: 最近接距離² = 1/64"
        );
    }

    /// `s` / `t` が区間外に出る配置で端点へ clamp される (閉形式)
    ///
    /// | 配置 | 閉形式の素の解 | clamp 後 |
    /// |---|---|---|
    /// | A `(0,0,0)→(1,0,0)` / B `(2,1,-1)→(2,1,1)` | `s = 2` | `(s, t) = (1, 1/2)` |
    /// | A `(0,0,0)→(1,0,0)` / B `(1/2,1,2)→(1/2,1,3)` | `t = −2` | `(s, t) = (1/2, 0)` |
    ///
    /// ⚠️ **clamp を外すと線分でなく無限直線の答えになります** 変異 `EE1`
    /// (`clamp01` を恒等関数にする) では 1 行目が `s = 2` を返して red
    #[test]
    fn closest_points_on_segments_clamps_into_the_endpoint_regions() {
        let half = Fix128::from_ratio(1, 2);
        let a0 = Vec3Fix::from_int(0, 0, 0);
        let a1 = Vec3Fix::from_int(1, 0, 0);

        // s が 1 を超える: 線分 B は A の先 (x = 2) にある
        let Some((s, t)) = closest_points_on_segments(
            a0,
            a1,
            Vec3Fix::from_int(2, 1, -1),
            Vec3Fix::from_int(2, 1, 1),
        ) else {
            panic!("端点領域の配置で最近接対が得られなかった");
        };
        assert_eq!(
            s,
            Fix128::ONE,
            "oracle: 素の s = 2 が端点 1 へ clamp される"
        );
        assert_eq!(t, half, "oracle: t = 1/2 は区間内なので動かない");

        // t が 0 を下回る: 線分 B は z = 2..3 にあり A から見て手前の端点が最近接
        let Some((s, t)) = closest_points_on_segments(
            a0,
            a1,
            Vec3Fix::new(half, Fix128::ONE, Fix128::from_int(2)),
            Vec3Fix::new(half, Fix128::ONE, Fix128::from_int(3)),
        ) else {
            panic!("端点領域の配置で最近接対が得られなかった");
        };
        assert_eq!(
            t,
            Fix128::ZERO,
            "oracle: 素の t = −2 が端点 0 へ clamp される"
        );
        assert_eq!(s, half, "oracle: t を固定して解き直した s = 1/2");
    }

    /// 退化入力と平行入力は `None` (「もっともらしい値」を返さない契約)
    ///
    /// ⚠️ 退化は統合 scene では作られないので、**専用の契約 test でしか固定できません**
    /// (実測: 入口の退化判定を落としても crumple の統合 oracle は green)
    #[test]
    fn closest_points_on_segments_rejects_degenerate_and_parallel_pairs() {
        let o = Vec3Fix::ZERO;
        let x1 = Vec3Fix::from_int(1, 0, 0);
        let half = Fix128::from_ratio(1, 2);

        // (a) 片方が長さ 0
        assert!(
            closest_points_on_segments(
                o,
                o,
                Vec3Fix::from_int(0, 1, 0),
                Vec3Fix::from_int(1, 1, 0)
            )
            .is_none(),
            "長さ 0 の線分が受け付けられた"
        );
        // (b) 平行 (直交する離れた 2 直線でなく、同じ向き)
        assert!(
            closest_points_on_segments(
                o,
                x1,
                Vec3Fix::from_int(0, 1, 0),
                Vec3Fix::from_int(1, 1, 0)
            )
            .is_none(),
            "平行な 2 線分が受け付けられた 最小は区間なので (s,t) は幾何で決まらない"
        );
        // (c) 同一直線上 (平行の特別な場合)
        assert!(
            closest_points_on_segments(
                o,
                x1,
                Vec3Fix::new(half, Fix128::ZERO, Fix128::ZERO),
                Vec3Fix::new(Fix128::from_ratio(3, 2), Fix128::ZERO, Fix128::ZERO)
            )
            .is_none(),
            "同一直線上の 2 線分が受け付けられた"
        );
        // (d) 長さ² が Q64.64 で underflow する (|d| = 2⁻³³ < 2⁻³²)
        let tiny = Fix128::from_raw(0, 1 << 31);
        assert!(
            !tiny.is_zero() && (tiny * tiny).is_zero(),
            "この scene の前提 (|d| ≠ 0 だが |d|² が underflow) が崩れた"
        );
        assert!(
            closest_points_on_segments(
                o,
                Vec3Fix::new(tiny, Fix128::ZERO, Fix128::ZERO),
                Vec3Fix::from_int(0, 1, 0),
                Vec3Fix::from_int(0, 1, 1)
            )
            .is_none(),
            "長さ² が underflow した線分が受け付けられた"
        );
    }

    /// **2 本目**の線分の退化を `e.is_zero()` が拾う (`denom` の判定では拾えない領域がある)
    ///
    /// ⚠️ `closest_points_on_segments_rejects_degenerate_and_parallel_pairs` の (a) / (d) は
    /// どちらも **1 本目**を退化させるので、入口の判定が `a.is_zero() || e.is_zero()` から
    /// `a.is_zero()` に減っても green のまま通ります (変異
    /// `EE24-only-first-segment-zero-check`)
    ///
    /// # ⚠️ `e.is_zero()` が死んで**いない**領域は狭い
    ///
    /// 2 本目が素直に長さ 0 なら `d₂ = 0` ⇒ `b = d₁·d₂ = 0` ⇒
    /// `denom = a·e − b² = 0` なので、**平行の判定が先に拾います** ⇒ そこを突いても
    /// `e.is_zero()` の有無は観測できません (実測: 本 test の初版はこの配置だったため
    /// 変異が green で生き残りました)
    ///
    /// `e` だけが 0 になるには、`|d₂|²` が Q64.64 で underflow する一方で `b²` が
    /// 生き残る必要があります `|d₂| = 2⁻³³` のとき `|d₂|² = 2⁻⁶⁶ → 0` で、
    /// `b² = (|d₁|·2⁻³³)² = |d₁|²·2⁻⁶⁶ ≥ 2⁻⁶⁴` は **`|d₁| ≥ 2`** で成立します
    /// ⇒ 1 本目を長さ 4 に取ると `denom = 16·0 − 2⁻⁶² = −2⁻⁶² ≠ 0` で平行判定を素通りします
    ///
    /// ⚠️ **素通りした先は panic でなく silent な誤答**です `Fix128::div` は 0 除算で
    /// `ZERO` を返すので (`src/math.rs` の `impl Div`)、`t = (b·s + f)/e` が無言で 0 になり
    /// `Some((s, 0))` という**もっともらしい値**が返ります
    ///
    /// # 過剰 pin の線引き
    ///
    /// 固定するのは **「孤立した最近接対を持たない入力は `None`」という契約だけ**で、
    /// **どの guard が拒否するかは固定しません** ⇒ 退化の判定を `denom` 側へ寄せる /
    /// `d₂` を先に正規化する等の実装変更は `None` を返す限り green のままです
    /// red にするのは「もっともらしい値を返すようになった時」だけです
    #[test]
    fn closest_points_on_segments_rejects_a_degenerate_second_segment() {
        let o = Vec3Fix::ZERO;
        let x4 = Vec3Fix::from_int(4, 0, 0);
        let up = Vec3Fix::from_int(0, 1, 0);
        let tiny = Fix128::from_raw(0, 1 << 31); // 2⁻³³
        assert!(
            !tiny.is_zero() && (tiny * tiny).is_zero(),
            "この scene の前提 (|d| ≠ 0 だが |d|² が underflow) が崩れた"
        );

        // 前提: 1 本目を長さ 4 に取ると b² が生き残り、`denom` は 0 にならない
        // (= 平行判定では拾えない ⇒ `e.is_zero()` だけが防いでいる領域)
        let b = Fix128::from_int(4) * tiny;
        assert!(
            !(b * b).is_zero(),
            "b² まで underflow した この配置では denom = 0 なので平行判定が先に拾ってしまう"
        );

        // (a) 2 本目の長さ² だけが underflow する (1 本目は長さ 4)
        assert!(
            closest_points_on_segments(o, x4, up, Vec3Fix::new(tiny, Fix128::ONE, Fix128::ZERO))
                .is_none(),
            "2 本目の長さ² が underflow した対が受け付けられた \
             (e = 0 のまま t = (b·s + f)/e を踏むと 0 除算が silent に 0 を返す)"
        );
        // (b) 2 本目が素直に長さ 0 (こちらは平行判定でも拾えるが、契約として固定する)
        assert!(
            closest_points_on_segments(o, x4, up, up).is_none(),
            "2 本目が長さ 0 の線分が受け付けられた"
        );
        // (c) 退化の拒否は引数の順序に依らない
        assert!(
            closest_points_on_segments(up, Vec3Fix::new(tiny, Fix128::ONE, Fix128::ZERO), o, x4)
                .is_none(),
            "同じ退化対を引数順を入れ替えると受け付けられた = 判定が非対称"
        );
    }

    /// `t` を端点に固定した後、`s` を**解き直す** (clamp したままにしない)
    ///
    /// ⚠️ `closest_points_on_segments_clamps_into_the_endpoint_regions` は
    /// **解き直しの前後で `s` が一致する配置**しか持っていません (2 件目は素の `s = 1/2` を
    /// clamp せず、`t = 0` に固定した後の `−c/a` も 1/2) ⇒ 解き直しを丸ごと落としても
    /// green のまま通ります (変異 `EE7-no-resolve-s-after-pinning-t`)
    ///
    /// # 閉形式 (2 本とも `|d₁| = 1` の x 軸線分 A `(0,0,0) → (1,0,0)` に対して)
    ///
    /// | 枝 | 線分 B | `a, e, b` | 素の `s` | 固定後の `t` | **解き直した `s`** |
    /// |---|---|---|---|---|---|
    /// | `t > 1` | `(-5/2, 1/8, -5/2) → (1/2, 1/8, -3/2)` | `1, 10, 3` | `5 → 1` | `1` | `(b − c)/a = 1/2` |
    /// | `t < 0` | `(1/4, 1/8, -5/2) → (-11/4, 1/8, -11/2)` | `1, 18, −3` | `11/4 → 1` | `0` | `−c/a = 1/4` |
    ///
    /// 幾何でも同じ: どちらの枝でも最近接は **B の端点**で、その端点の `x` 座標
    /// (`1/2` と `1/4`、どちらも `[0, 1]` の内部) が `s` になります 解き直さないと
    /// `s` は clamp された `1` に居残り、A 上の最近接点が端点 `(1,0,0)` にずれます
    ///
    /// # 過剰 pin の線引き
    ///
    /// 期待値は **Ericson の手順でなく幾何そのもの** (真の最近接点) から来ているので、
    /// アルゴリズムを別形式 (例: 端点 clamp 4 候補 + 内部解の総当たり) に差し替えても
    /// **正しければ同じ値になります** ⇒ 実装の自由度 (clamp の書き方 / 中間変数 / 分岐順) は
    /// 固定していません 対照 `CTL3-closest-points-equivalent-rewrite` (同関数の等価な
    /// 書き換え) は green であることを実測済みです
    #[test]
    fn closest_points_on_segments_resolves_s_again_after_pinning_t() {
        let half = Fix128::from_ratio(1, 2);
        let quarter = Fix128::from_ratio(1, 4);
        let eighth = Fix128::from_ratio(1, 8);
        let a0 = Vec3Fix::from_int(0, 0, 0);
        let a1 = Vec3Fix::from_int(1, 0, 0);

        // 枝 t > 1: B の端点 q₂ = (1/2, 1/8, -3/2) が最近接 ⇒ s = 1/2
        let b0 = Vec3Fix::new(-Fix128::from_ratio(5, 2), eighth, -Fix128::from_ratio(5, 2));
        let b1 = Vec3Fix::new(half, eighth, -Fix128::from_ratio(3, 2));
        let Some((s, t)) = closest_points_on_segments(a0, a1, b0, b1) else {
            panic!("t > 1 の枝で最近接対が得られなかった");
        };
        assert_eq!(
            t,
            Fix128::ONE,
            "oracle: 素の t = 13/10 が端点 1 へ固定される"
        );
        assert_eq!(
            s, half,
            "oracle: t を 1 に固定した後 s は (b − c)/a = 1/2 に解き直される \
             (clamp 後の 1 に居残ってはいけない)"
        );
        // 幾何の裏取り: 最近接点は B の端点 q₂、A 側はその x 座標
        assert_eq!(
            a0 + (a1 - a0) * s,
            Vec3Fix::new(half, Fix128::ZERO, Fix128::ZERO)
        );
        assert_eq!(b0 + (b1 - b0) * t, b1);

        // 枝 t < 0: B の端点 p₂ = (1/4, 1/8, -5/2) が最近接 ⇒ s = 1/4
        let b0 = Vec3Fix::new(quarter, eighth, -Fix128::from_ratio(5, 2));
        let b1 = Vec3Fix::new(
            -Fix128::from_ratio(11, 4),
            eighth,
            -Fix128::from_ratio(11, 2),
        );
        let Some((s, t)) = closest_points_on_segments(a0, a1, b0, b1) else {
            panic!("t < 0 の枝で最近接対が得られなかった");
        };
        assert_eq!(
            t,
            Fix128::ZERO,
            "oracle: 素の t = −13/24 が端点 0 へ固定される"
        );
        assert_eq!(
            s, quarter,
            "oracle: t を 0 に固定した後 s は −c/a = 1/4 に解き直される"
        );
        assert_eq!(
            a0 + (a1 - a0) * s,
            Vec3Fix::new(quarter, Fix128::ZERO, Fix128::ZERO)
        );
        assert_eq!(b0 + (b1 - b0) * t, b0);
    }

    /// 辺-辺の候補対が、頂点を共有する辺対を含まない (契約)
    ///
    /// ⚠️ 共有頂点の対は距離 0 が**構成上の事実**なので、残すと毎 iteration 発火して
    /// 伸び拘束と喧嘩するだけになります 変異 `EE2` でここが red
    #[test]
    fn edge_edge_candidates_never_pair_two_edges_that_share_a_vertex() {
        let cloth = folded_cloth_with_contacts();
        let margin = cloth.config.self_collision_distance.double();
        let candidates = cloth.collect_edge_edge_candidates(margin);
        assert!(
            !candidates.is_empty(),
            "折り返した布で辺-辺候補が 0 件 この scene は契約を試せない"
        );
        let shared = candidates
            .iter()
            .filter(|&&[i0, i1, j0, j1]| i0 == j0 || i0 == j1 || i1 == j0 || i1 == j1)
            .count();
        assert_eq!(shared, 0, "頂点を共有する辺対が {shared} 件混ざっている");

        // 辺集合そのものが mesh から正しく作られていること (重複なし / 昇順)
        let edges = cloth.mesh_edges();
        let mut sorted = edges.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(edges, sorted, "mesh_edges が昇順かつ重複なしでない");
        for e in &edges {
            assert!(e[0] < e[1], "辺 {e:?} が [lo, hi] に正規化されていない");
        }
    }

    /// X 字交差の scene — **どの頂点もどの面にも近づかないまま、辺どうしが交差する**
    ///
    /// ```text
    ///   T0 = [0,1,2]   0 = (-1, 0, 0)   1 = (1, 0, 0)   2 = (0, -8, 0)      (XY 平面)
    ///   T1 = [3,4,5]   3 = (0, h, -1)   4 = (0, h, 1)   5 = (0, h+8, 0)     (YZ 平面)
    /// ```
    ///
    /// 辺 `(0,1)` は x 軸に沿い、辺 `(3,4)` は z 軸に沿って高さ `h` を通るので、
    /// 2 辺は上から見て直交して交差し、距離はちょうど `h` です
    ///
    /// # なぜ頂点-面では見えないか (閉形式)
    ///
    /// `T1` は平面 `x = 0` に載り `y ≥ h` なので、頂点 0 = `(-1,0,0)` の最近接点は
    /// 辺 `(3,4)` 上の `(0,h,0)` で距離² は `1 + h²` 頂点 1 も対称に同じ 頂点 3 / 4 も
    /// `T0` (平面 `z = 0`、`y ≤ 0`) に対して同じ値 残る頂点 2 / 5 は `|y|` が 8 以上
    /// 離れています **`h = 1/8`、`thickness = 1/4` では `1 + h² = 65/64 ≫ 1/16 = thickness²`
    /// なので、頂点-面の対は 1 つも閾値に入りません**
    fn x_crossing_scene(h: Fix128, thickness: Fix128) -> Cloth {
        let mut cloth = Cloth::new_grid(Vec3Fix::ZERO, Fix128::ONE, Fix128::ONE, 3, 2, Fix128::ONE);
        assert_eq!(cloth.particle_count(), 6);
        cloth.edge_constraints.clear();
        cloth.bend_constraints.clear();
        cloth.triangles = vec![[0, 1, 2], [3, 4, 5]];
        cloth.config.gravity = Vec3Fix::ZERO;
        cloth.config.damping = Fix128::ONE;
        cloth.config.self_collision = true;
        cloth.config.self_collision_distance = thickness;
        let eight = Fix128::from_int(8);
        cloth.positions[0] = Vec3Fix::from_int(-1, 0, 0);
        cloth.positions[1] = Vec3Fix::from_int(1, 0, 0);
        cloth.positions[2] = Vec3Fix::new(Fix128::ZERO, -eight, Fix128::ZERO);
        cloth.positions[3] = Vec3Fix::new(Fix128::ZERO, h, Fix128::from_int(-1));
        cloth.positions[4] = Vec3Fix::new(Fix128::ZERO, h, Fix128::ONE);
        cloth.positions[5] = Vec3Fix::new(Fix128::ZERO, h + eight, Fix128::ZERO);
        cloth.prev_positions = cloth.positions.clone();
        cloth.velocities.fill(Vec3Fix::ZERO);
        cloth
    }

    /// 2 辺が軸平行なままである限り、符号付き隙間は `y₃ − y₀` そのもの
    ///
    /// ⚠️ **実装の距離関数を呼ばずに測るための独立な量です** 辺 `(0,1)` は x 軸、
    /// 辺 `(3,4)` は z 軸に沿い、上から見て交差しているので、`y₀ = y₁` かつ `y₃ = y₄`
    /// である限り 2 辺の最近接距離は `|y₃ − y₀|` に等しくなります (符号は交差の有無を
    /// 表すので捨てません) 前提の 2 つの等式は呼び出し側で assert します
    fn x_crossing_signed_gap(cloth: &Cloth) -> Fix128 {
        assert_eq!(
            cloth.positions[0].y, cloth.positions[1].y,
            "辺 (0,1) が x 軸に平行でなくなった この計器は使えない"
        );
        assert_eq!(
            cloth.positions[3].y, cloth.positions[4].y,
            "辺 (3,4) が z 軸に平行でなくなった この計器は使えない"
        );
        cloth.positions[3].y - cloth.positions[0].y
    }

    /// 辺-辺の投影 1 回で、辺どうしの隙間が **厳密に** `thickness` になる (閉形式)
    ///
    /// # 閉形式 (`h = 1/8`, `thickness = 1/4`、逆質量は全て 1)
    ///
    /// ```text
    /// s = t = 1/2        n = (pₐ − p_b)/|pₐ − p_b| = (0,−1,0)
    /// denom = 1·(1/2)² + 1·(1/2)² + 1·(1/2)² + 1·(1/2)² = 1
    /// λ     = (1/4 − 1/8) / 1 = 1/8
    /// Δ₀ = Δ₁ = +λ·1·(1/2)·n = (0,−1/16,0)   Δ₃ = Δ₄ = −λ·1·(1/2)·n = (0,+1/16,0)
    /// ```
    ///
    /// 隙間は `1/8 + 1/16 + 1/16 = 1/4 = thickness` になり、接触に参加しない頂点 2 / 5 は
    /// `hits = 0` なので 1 bit も動きません
    ///
    /// ⚠️ **この 1 本が辺-辺側の変異 3 つを全部捕まえます** `EE1` (clamp 除去) は
    /// `s = 2` 側に飛んで Δ が変わる、`EE2` (共有頂点の除外を落とす) は T0 / T1 の
    /// 隣接辺対が距離 0 で発火して頂点 2 / 5 まで動く、`EE3` (閾値の比較反転) は
    /// 接触が skip されて 1 bit も動かない
    #[test]
    fn the_edge_edge_projection_restores_exactly_the_contact_thickness() {
        let eighth = Fix128::from_ratio(1, 8);
        let quarter = Fix128::from_ratio(1, 4);
        let sixteenth = Fix128::from_ratio(1, 16);
        let mut cloth = x_crossing_scene(eighth, quarter);
        let before = cloth.positions.clone();
        assert_eq!(
            x_crossing_signed_gap(&cloth),
            eighth,
            "scene の初期隙間は h = 1/8"
        );

        // ⚠️ 頂点-面の段は、この scene では 1 bit も動かせない (閉形式で距離² = 65/64)
        let margin = quarter.double();
        let vf = cloth.collect_vertex_face_candidates(margin);
        cloth.solve_vertex_face_self_collision(&vf);
        assert_eq!(
            cloth.positions,
            before,
            "頂点-面の段がこの scene を動かした X 字交差の盲点を示す scene になっていない \
             (候補 {} 件)",
            vf.len()
        );

        let ee = cloth.collect_edge_edge_candidates(margin);
        assert_eq!(
            ee.iter()
                .filter(|&&[i0, i1, j0, j1]| [i0, i1, j0, j1] == [0, 1, 3, 4])
                .count(),
            1,
            "辺 (0,1) × (3,4) の対が候補に 1 件だけ入っていない (候補 {ee:?})"
        );
        cloth.solve_edge_edge_self_collision(&ee);

        let neg_sixteenth = -sixteenth;
        assert_eq!(
            cloth.positions[0],
            Vec3Fix::new(Fix128::from_int(-1), neg_sixteenth, Fix128::ZERO),
            "oracle: Δ₀ = −1/16 (denom = 1 なので厳密)"
        );
        assert_eq!(
            cloth.positions[1],
            Vec3Fix::new(Fix128::ONE, neg_sixteenth, Fix128::ZERO),
            "oracle: Δ₁ = −1/16"
        );
        assert_eq!(
            cloth.positions[3],
            Vec3Fix::new(Fix128::ZERO, eighth + sixteenth, Fix128::from_int(-1)),
            "oracle: Δ₃ = +1/16"
        );
        assert_eq!(
            cloth.positions[4],
            Vec3Fix::new(Fix128::ZERO, eighth + sixteenth, Fix128::ONE),
            "oracle: Δ₄ = +1/16"
        );
        assert_eq!(
            cloth.positions[2], before[2],
            "接触に参加しない頂点 2 が動いた (hits = 0 のはず)"
        );
        assert_eq!(
            cloth.positions[5], before[5],
            "接触に参加しない頂点 5 が動いた (hits = 0 のはず)"
        );
        assert_eq!(
            x_crossing_signed_gap(&cloth),
            quarter,
            "oracle: 1 回の投影で辺-辺の隙間が厳密に thickness = 1/4 になる"
        );
    }

    /// 辺-辺の投影が `s` と `t` を**別々に**使い、逆質量で重み付けする (非対称な閉形式)
    ///
    /// ⚠️ `the_edge_edge_projection_restores_exactly_the_contact_thickness` の scene は
    /// `s = t = 1/2` かつ逆質量が全て 1 なので、**`s` と `t` を取り違えても / 逆質量を
    /// 無視して等分しても同じ答えになります** 実測でその 2 変異
    /// (`EE18-use-s-in-place-of-t` / `EE15-ignore-inv-mass-equal-split`) を red にしていたのは
    /// `test_cloth_self_collision` の `gap_on > gap_off` だけで、**閉形式の歯が無い**状態でした
    /// 本 test は `s ≠ t` かつ逆質量 4 種を全て違う値にして、その層に歯を置きます
    ///
    /// # scene
    ///
    /// ```text
    /// T0 = [0,1,2]   0 = (0,0,0)        1 = (1,0,0)        2 = (0,-8,0)
    /// T1 = [3,4,5]   3 = (1/4,1/8,-1/2) 4 = (1/4,1/8,1/2)  5 = (1/4,1/8+8,0)
    /// ```
    ///
    /// 辺 A = `(0,1)` は x 軸、辺 B = `(3,4)` は x = 1/4 を通る z 方向 ⇒ A 上の最近接は
    /// `x = 1/4` (= `s = 1/4`)、B 上の最近接は `z = 0` (= `t = 1/2`) で **`s ≠ t`**
    ///
    /// 距離は y 差の `1/8` のみ `thickness = 1/4` に対し他の対は全て閾値外です
    /// (頂点 0 → 辺 (3,4) が `1/16 + 1/64 = 5/64 > 4/64 = thickness²` で最接近、
    /// 辺 (0,2) × (3,4) も同じ `5/64`)
    ///
    /// # 閉形式 (逆質量 `w₀ = 0`, `w₁ = 8`, `w₂ = 1/2`, `w₃ = 3/2`)
    ///
    /// ```text
    /// u = 1 − s = 3/4   v = 1 − t = 1/2   n = (pₐ − p_b)/|pₐ − p_b| = (0,−1,0)
    /// denom = 0·(3/4)² + 8·(1/4)² + (1/2)·(1/2)² + (3/2)·(1/2)² = 1/2 + 1/8 + 3/8 = 1
    /// λ     = (1/4 − 1/8) / 1 = 1/8
    /// Δ₀ = +λ·0·u·n     = 0          Δ₁ = +λ·8·s·n   = (0,−1/4,0)
    /// Δ₃ = −λ·(1/2)·v·n = (0,1/32,0) Δ₄ = −λ·(3/2)·t·n = (0,3/32,0)
    /// ```
    ///
    /// `hits` は 4 頂点とも 1 なので平均で値は変わらず、頂点 0 は `inv_mass = 0` のため
    /// 適用時に skip されます `denom = 1` は偶然でなく重みの選び方で、全段が 2 進小数です
    ///
    /// # 過剰 pin の線引き
    ///
    /// 固定するのは `accumulate_edge_edge_contacts` の doc が宣言している **XPBD の投影式**
    /// (`(s, t)` を固定した 1 次の勾配 + 逆質量重み) の値です 候補の列挙順 / 法線の求め方 /
    /// 平均の実装は固定していません (本 scene は `hits = 1` なので平均の寄与が無い)
    /// ⚠️ **拘束の定式化そのものを変えると red になります** (例: `(s, t)` の微分項を入れる)
    /// それは近似モデルの変更なので、red は差し戻しでなく**裁定を求める合図**として正しい形です
    /// 対照として辺-辺の外側の変異 (`CTL1-bend-constraint-gradient-sign-flipped` /
    /// `CTL2-stretch-rest-length-doubled`) では本 test は green のままです (誤爆なしを実測)
    #[test]
    fn the_edge_edge_projection_weights_s_t_and_the_inverse_masses_separately() {
        let quarter = Fix128::from_ratio(1, 4);
        let half = Fix128::from_ratio(1, 2);
        let eighth = Fix128::from_ratio(1, 8);
        let eight = Fix128::from_int(8);

        let scene = || {
            let mut c = Cloth::new_grid(Vec3Fix::ZERO, Fix128::ONE, Fix128::ONE, 3, 2, Fix128::ONE);
            assert_eq!(c.particle_count(), 6);
            c.edge_constraints.clear();
            c.bend_constraints.clear();
            c.triangles = vec![[0, 1, 2], [3, 4, 5]];
            c.config.gravity = Vec3Fix::ZERO;
            c.config.damping = Fix128::ONE;
            c.config.self_collision = true;
            c.config.self_collision_distance = quarter;
            c.positions[0] = Vec3Fix::from_int(0, 0, 0);
            c.positions[1] = Vec3Fix::from_int(1, 0, 0);
            c.positions[2] = Vec3Fix::new(Fix128::ZERO, -eight, Fix128::ZERO);
            c.positions[3] = Vec3Fix::new(quarter, eighth, -half);
            c.positions[4] = Vec3Fix::new(quarter, eighth, half);
            c.positions[5] = Vec3Fix::new(quarter, eighth + eight, Fix128::ZERO);
            // ⚠️ 4 つとも違う値 これが等分との差を作る
            c.inv_masses[0] = Fix128::ZERO;
            c.inv_masses[1] = eight;
            c.inv_masses[3] = half;
            c.inv_masses[4] = Fix128::from_ratio(3, 2);
            c.prev_positions = c.positions.clone();
            c.velocities.fill(Vec3Fix::ZERO);
            c
        };

        // 契約: 最近接パラメータが閉形式どおり **s ≠ t** であること (scene の前提)
        let probe = scene();
        let Some((s, t)) = closest_points_on_segments(
            probe.positions[0],
            probe.positions[1],
            probe.positions[3],
            probe.positions[4],
        ) else {
            panic!("辺 (0,1) × (3,4) で最近接対が得られなかった");
        };
        assert_eq!(s, quarter, "oracle: s = 1/4");
        assert_eq!(t, half, "oracle: t = 1/2");
        assert!(
            s != t,
            "この scene は s = t なので s / t の取り違えを試せない"
        );

        // ⚠️ 頂点-面の段はこの scene を 1 bit も動かせない (最接近が 5/64 > 4/64)
        let mut cloth = scene();
        let before = cloth.positions.clone();
        let margin = quarter.double();
        let vf = cloth.collect_vertex_face_candidates(margin);
        cloth.solve_vertex_face_self_collision(&vf);
        assert_eq!(
            cloth.positions,
            before,
            "頂点-面の段がこの scene を動かした (候補 {} 件) 辺-辺だけを測れていない",
            vf.len()
        );

        // 発火するのは辺 (0,1) × (3,4) の 1 対だけ
        let ee = cloth.collect_edge_edge_candidates(margin);
        assert_eq!(
            ee.iter()
                .filter(|&&[i0, i1, j0, j1]| [i0, i1, j0, j1] == [0, 1, 3, 4])
                .count(),
            1,
            "辺 (0,1) × (3,4) の対が候補に 1 件だけ入っていない (候補 {ee:?})"
        );
        cloth.solve_edge_edge_self_collision(&ee);

        let thirty_second = Fix128::from_ratio(1, 32);
        assert_eq!(
            cloth.positions[0], before[0],
            "oracle: 頂点 0 は inv_mass = 0 なので 1 bit も動かない"
        );
        assert_eq!(
            cloth.positions[1],
            Vec3Fix::new(Fix128::ONE, -quarter, Fix128::ZERO),
            "oracle: Δ₁ = −1/4 (= λ·w₁·s、w₁ = 8 と s = 1/4 の積)"
        );
        assert_eq!(
            cloth.positions[3],
            Vec3Fix::new(quarter, eighth + thirty_second, -half),
            "oracle: Δ₃ = +1/32 (= λ·w₂·v、w₂ = 1/2 と v = 1 − t = 1/2 の積)"
        );
        assert_eq!(
            cloth.positions[4],
            Vec3Fix::new(quarter, eighth + thirty_second * Fix128::from_int(3), half),
            "oracle: Δ₄ = +3/32 (= λ·w₃·t、w₃ = 3/2 と t = 1/2 の積)"
        );
        assert_eq!(
            cloth.positions[2], before[2],
            "接触に参加しない頂点 2 が動いた (hits = 0 のはず)"
        );
        assert_eq!(
            cloth.positions[5], before[5],
            "接触に参加しない頂点 5 が動いた (hits = 0 のはず)"
        );
        // 4 つの Δ は全部違う大きさ = 重みが潰れていない (等分だと |Δ| が揃う)
        assert!(
            (cloth.positions[1].y - before[1].y) != (cloth.positions[3].y - before[3].y)
                && (cloth.positions[3].y - before[3].y) != (cloth.positions[4].y - before[4].y),
            "Δ の大きさが揃っている = 逆質量 / s / t の重みが潰れている"
        );
    }

    /// 辺-辺の対の列挙順が結果を変えない (Jacobi 蓄積の決定性)
    #[test]
    fn edge_edge_result_is_independent_of_the_pair_order() {
        let mut forward = folded_cloth_with_contacts();
        let mut reverse = folded_cloth_with_contacts();
        let margin = forward.config.self_collision_distance.double();
        let mut candidates = forward.collect_edge_edge_candidates(margin);
        assert!(
            candidates.len() > 1,
            "辺-辺候補が {} 件では順序非依存性を試せない",
            candidates.len()
        );
        let before = forward.positions.clone();
        forward.solve_edge_edge_self_collision(&candidates);
        assert!(
            forward.positions != before,
            "辺-辺の斥力が 1 bit も発火しない この scene は判別に向かない"
        );
        candidates.reverse();
        reverse.solve_edge_edge_self_collision(&candidates);
        assert_eq!(
            forward.positions, reverse.positions,
            "辺-辺の対を逆順に処理すると結果が変わる = 蓄積が順序依存"
        );
    }

    /// 2 段を 1 本の buffer に統合しても、両方の対の列挙順が結果を変えない
    ///
    /// ⚠️ **buffer を統合すると蓄積の順序が変わる**ので、段ごとの順序非依存
    /// (`self_contact_result_is_independent_of_the_pair_order` /
    /// `edge_edge_result_is_independent_of_the_pair_order`) とは別に測り直す必要があります
    /// 成立の根拠は `Fix128` の加算が `Z/2¹²⁸` の厳密な群演算であること
    /// (`tests/reduction_order_independence.rs`) で、段をまたいでも同じです
    #[test]
    fn self_collision_is_independent_of_the_pair_order_across_both_stages() {
        let mut forward = folded_cloth_with_contacts();
        let mut reverse = folded_cloth_with_contacts();
        let margin = forward.config.self_collision_distance.double();
        let mut vf = forward.collect_vertex_face_candidates(margin);
        let mut ee = forward.collect_edge_edge_candidates(margin);
        assert!(
            vf.len() > 1 && ee.len() > 1,
            "候補が 頂点-面 {} 件 / 辺-辺 {} 件 では順序非依存性を試せない",
            vf.len(),
            ee.len()
        );
        let before = forward.positions.clone();
        forward.solve_self_collision(&vf, &ee);
        assert!(
            forward.positions != before,
            "2 段を統合した投影が 1 bit も発火しない この scene は判別に向かない"
        );
        vf.reverse();
        ee.reverse();
        reverse.solve_self_collision(&vf, &ee);
        assert_eq!(
            forward.positions, reverse.positions,
            "両段の対を逆順に処理すると結果が変わる = 統合 buffer の蓄積が順序依存"
        );
    }

    /// 統合 buffer では、同じ頂点に触れた**両段**の件数で割る (段ごとに割らない)
    ///
    /// # 閉形式
    ///
    /// `x_crossing_scene` に、辺 `(0,1)` の両端 0 / 1 を巻き込む頂点-面接触を 1 件
    /// 追加した状態で 1 回投影します 頂点 0 / 1 は **辺-辺 1 件 + 頂点-面 1 件 = 2 件**に
    /// 触られるので、統合 buffer なら両方の寄与の和を **2** で割ります
    ///
    /// ⚠️ 段ごとに割ると `(Σ_ee)/1 + (Σ_vf)/1` になって **辺-辺の寄与が 2 倍**残ります
    /// それが crumple で「自己接触 ON が OFF より悪い」を生んだ形です
    /// (詳細は `solve_self_collision` の doc の表)
    #[test]
    fn the_averaging_denominator_counts_contacts_from_both_stages() {
        let eighth = Fix128::from_ratio(1, 8);
        let quarter = Fix128::from_ratio(1, 4);
        let ee_pair = [[0u32, 1, 3, 4]];
        let vf_pair = [(0u32, 1u32)]; // 頂点 0 と三角形 T1 = [3,4,5]

        // 頂点 0 を x = −1 から x = −1/8 に寄せる T1 は平面 x = 0 に載るので、
        // 頂点 0 から辺 (3,4) までの距離² は (1/8)² + (1/8)² = 1/32 < 1/16 = thickness²
        // になり、頂点-面の接触が 1 件立つ 辺 (0,1) x (3,4) の交差は保たれる
        let scene = || {
            let mut c = x_crossing_scene(eighth, quarter);
            c.positions[0] = Vec3Fix::new(-eighth, Fix128::ZERO, Fix128::ZERO);
            c.prev_positions = c.positions.clone();
            c
        };

        let base = scene().positions[0];
        let margin = quarter.double();
        let probe = scene();
        assert!(
            probe
                .collect_vertex_face_candidates(margin)
                .contains(&(0, 1)),
            "頂点 0 と三角形 1 の対が候補に入らない"
        );
        assert!(
            probe
                .collect_edge_edge_candidates(margin)
                .contains(&ee_pair[0]),
            "辺 (0,1) x (3,4) の対が候補に入らない"
        );

        let mut vf_only = scene();
        vf_only.solve_self_collision(&vf_pair, &[]);
        let d_vf = vf_only.positions[0] - base;
        let mut ee_only = scene();
        ee_only.solve_self_collision(&[], &ee_pair);
        let d_ee = ee_only.positions[0] - base;
        assert!(
            d_vf != Vec3Fix::ZERO && d_ee != Vec3Fix::ZERO,
            "片方の段が発火していない (頂点-面 {d_vf:?} / 辺-辺 {d_ee:?}) この scene は判別に向かない"
        );

        let mut both = scene();
        both.solve_self_collision(&vf_pair, &ee_pair);
        assert_eq!(
            both.positions[0] - base,
            (d_vf + d_ee) / Fix128::from_int(2),
            "統合 buffer の補正が「段ごとの寄与の和の 1/2」になっていない \
             = 平均の分母が両段の件数 2 になっていない \
             (段ごとに割ると和そのものが残り、辺-辺が 2 倍過大評価される)"
        );
    }

    /// 1 frame で辺どうしが入れ替わる X 字交差が、辺-辺の段だけで止まる
    ///
    /// # scene
    ///
    /// `x_crossing_scene(h = 1/2, thickness = 1/4)` の `T1` を 1 frame で `−3/4`
    /// 平行移動させる (`v = (0, −48, 0)`, `dt = 1/64`) 符号付き隙間は `+1/2` から
    /// 自由落下なら `−1/4` になる = **2 辺が入れ替わる (貫通する)**
    ///
    /// ⚠️ **`dt = 1/64` は「60 fps を模す」よりも厳密性を優先した選択です** `1/60` は
    /// 2 進小数でないので `Fix128::from_ratio(1, 60)` が切り捨てられ、`substep_dt = dt/4`
    /// と `v·dt` を経た変位が閉形式から **12 ulp** ずれます (実測、`-0.25` と表示される
    /// のに `assert_eq!` が red) `1/64` なら `substep_dt = 1/256`、1 substep の変位は
    /// `−48/256 = −3/16` で全て厳密です
    ///
    /// # ⚠️ この test は 1.5.x で「盲点の記録」から「効果の測定」に変わりました
    ///
    /// 旧版の `remaining_self_contact_crossings` が測るのは「頂点の掃過線分が三角形を
    /// 貫いたか」だけだったので、辺どうしの交差は **自己接触 OFF でも 0** を返して
    /// いました 旧 assert はその `0` を pin しており、message は
    /// 「頂点-面の不変量が辺-辺の交差を検出した この scene は盲点を示していない」=
    /// **検出する方が誤りである**と読める文面でした
    ///
    /// ⚠️ **その message は doc と逆向きで、誤っていたのは message の方です** 同 doc が
    /// 当時から「`0` なのは正しいからでなく、その量を見ていないから」と正しく書いて
    /// います 不変量に辺-辺が入って盲点が閉じたので、`0` を pin する理由は無くなり、
    /// **OFF → `1` (貫通が見える) / ON → `0` (辺-辺の段が止めた)** の効果 test に
    /// 反転させました (計器が消えるのでなく、測る対象が盲点から効果に移った形)
    ///
    /// # ⚠️⚠️ `OFF → 1` を消さないこと — 共通モード故障を見る唯一の経路です
    ///
    /// この `OFF → 1` の assert は、**共有述語 `edge_pair_frame_contact` の共通モード
    /// 故障を検出する唯一の経路**です 修復と計器が同じ述語を通るので、⚠️ **述語が死ぬと
    /// 両方が同時に盲目になります** — 修復が発火しないので貫通が起きるのに、計器も
    /// 数えないので不変量は `0` を報告します ⇒ 「`0` = 貫通なし」と読む oracle は
    /// **原理的に検出できません**
    ///
    /// ⚠️ **`ON → 0` だけに弱めると、述語を殺す変異が全 test を素通りします** 実測
    /// (2026-10-01、変異 `W3-predicate-always-none` = `edge_pair_frame_contact` の先頭に
    /// `return None`):
    ///
    /// ```text
    /// tests/analytic_self_contact.rs: 15 passed; 0 failed   ← 目標 oracle も green
    /// 捕らえたのは本 test と a_pair_that_crosses_and_returns_inside_one_interval_is_not_counted の 2 本だけ
    /// ```
    ///
    /// ⚠️ **両方とも「非 `0` を assert する陽性対照」を持つから効いています** 冗長に
    /// 見えても消さないこと (`ON → 0` 側は対象の健全を、`OFF → 1` 側は**計器が生きて
    /// いること**を見ており、別のものを測っています)
    #[test]
    fn an_edge_pair_that_swaps_sides_in_one_frame_is_seen_by_the_crossings_invariant() {
        let half = Fix128::from_ratio(1, 2);
        let quarter = Fix128::from_ratio(1, 4);
        let dt = Fix128::from_ratio(1, 64);

        let run = |self_collision: bool| -> (Fix128, usize) {
            let mut cloth = x_crossing_scene(half, quarter);
            cloth.config.self_collision = self_collision;
            // T1 を 1 frame で −3/4 平行移動 (剛体的に動かすので T1 の形は変わらない)
            for i in 3..6 {
                cloth.velocities[i] =
                    Vec3Fix::new(Fix128::ZERO, Fix128::from_int(-48), Fix128::ZERO);
            }
            let start = cloth.positions.clone();
            cloth.step(dt);
            let crossings = cloth.remaining_self_contact_crossings(&start);
            assert_eq!(
                cloth.self_contact_crossing_counts(&start).halves_disagree(),
                (0, 0),
                "the halves key the swap differently"
            );
            (x_crossing_signed_gap(&cloth), crossings)
        };

        let (gap_off, crossings_off) = run(false);
        assert_eq!(
            gap_off,
            -quarter,
            "自己接触 OFF で符号付き隙間が −1/4 (= 2 辺が入れ替わった) にならない \
             この scene は貫通を試せていない (実測 {})",
            gap_off.to_f32()
        );
        assert_eq!(
            crossings_off, 1,
            "自己接触 OFF で 2 辺が入れ替わった (符号付き隙間 +1/2 → −1/4) のに \
             不変量が辺-辺の交差を数えていない 1.5.x 以前の盲点が再発している"
        );

        let (gap_on, crossings_on) = run(true);
        assert!(
            gap_on >= quarter,
            "自己接触 ON で辺-辺の隙間が thickness = 1/4 を下回った (実測 {})",
            gap_on.to_f32()
        );
        assert_eq!(
            crossings_on, 0,
            "自己接触 ON で貫通が残った (頂点-面 / 辺-辺 の合算)"
        );
    }

    /// 退化入力で panic しないこと (辺-辺の掃過 CCD 経路)
    ///
    /// 対象は `remaining_self_contact_crossings` → `collect_swept_edge_edge_candidates`
    /// → `edge_pair_frame_contact` の経路で、`start` の長さと幾何の両方を退化させます
    /// **正とする挙動は「panic しない」** (この API は `Result` を返さないので、測れない
    /// 入力は数えないのが契約です)
    ///
    /// # 歯 (この test が空振りでないことの実測)
    ///
    /// ⚠️ `collect_swept_edge_edge_candidates` の境界 guard `if a0 >= n || a1 >= n` を
    /// 外すと、**`start` が粒子数より短い case 3 本が panic (index out of bounds) で red**
    /// になります (2026-10-01 実測、変異 `F1-drop-start-bounds-guard`)
    /// 幾何の退化側は `closest_points_on_segments` / `try_normalize` の `None` 経路が
    /// 受けるので、そちらは既存の退化 test が歯になります
    #[test]
    fn the_crossings_invariant_does_not_panic_on_degenerate_input() {
        let quarter = Fix128::from_ratio(1, 4);

        // 1. start が空
        let cloth = x_crossing_scene(Fix128::from_ratio(1, 2), quarter);
        assert_eq!(
            cloth.remaining_self_contact_crossings(&[]),
            0,
            "start が空の時は測れる対が 1 つも無いので 0"
        );

        // 2. start が粒子数より短い (1 要素 / 粒子数 − 1 要素)
        for take in [1usize, cloth.particle_count() - 1] {
            let short: Vec<Vec3Fix> = cloth.positions.iter().copied().take(take).collect();
            let _ = cloth.remaining_self_contact_crossings(&short);
        }

        // 3. start が粒子数より長い (余分は無視される)
        let mut long = cloth.positions.clone();
        long.push(Vec3Fix::ZERO);
        long.push(Vec3Fix::ZERO);
        let _ = cloth.remaining_self_contact_crossings(&long);

        // 4. 全粒子が同一点 = 全辺が長さ 0 (`closest_points_on_segments` が None を返す側)
        let mut collapsed = x_crossing_scene(Fix128::from_ratio(1, 2), quarter);
        let start = collapsed.positions.clone();
        collapsed.positions.fill(Vec3Fix::ZERO);
        assert_eq!(
            collapsed.remaining_self_contact_crossings(&start),
            0,
            "長さ 0 の辺しか無い時に対を数えている"
        );

        // 5. 接触厚 0 (thickness_sq が 0 になり「出会った」が成立しなくなる経路)
        let mut zero_thickness = x_crossing_scene(Fix128::from_ratio(1, 2), quarter);
        zero_thickness.config.self_collision_distance = Fix128::ZERO;
        let start = zero_thickness.positions.clone();
        assert_eq!(
            zero_thickness.remaining_self_contact_crossings(&start),
            0,
            "接触厚 0 で辺-辺の交差を数えている"
        );

        // 6. start と現在位置が完全に同一 (frame 中に何も動いていない = 3 次式が定数)
        let still = x_crossing_scene(Fix128::from_ratio(1, 2), quarter);
        let same = still.positions.clone();
        assert_eq!(
            still.remaining_self_contact_crossings(&same),
            0,
            "静止した frame で交差を数えている"
        );

        // 7. 三角形を持たない cloth (辺集合が空、二重 loop が 0 回)
        let mut no_tris = x_crossing_scene(Fix128::from_ratio(1, 2), quarter);
        let start = no_tris.positions.clone();
        no_tris.triangles.clear();
        assert_eq!(
            no_tris.remaining_self_contact_crossings(&start),
            0,
            "三角形が無いのに対を数えている"
        );
    }

    /// ⚠️ **限界の記録** — 1 つの区間の中で通り抜けて戻った対は、不変量に出ない
    ///
    /// `remaining_self_contact_crossings` は **区間の終端** で貫通側に居るかを数えます
    /// (doc の § The invariant is stated at the end of the frame) ⇒ 行って戻った対は
    /// 終端では元の側に居るので **`0`** になります
    ///
    /// # scene (閉形式、`x_crossing_scene(h = 1/2, thickness = 1/4)`、自己接触 OFF)
    ///
    /// `T1` を `dt = 1/64` の 2 frame で往復させます (`v = ∓48`、変位 `∓3/4`)
    ///
    /// ```text
    /// 符号付き隙間:  +1/2  ──frame 1──▶  −1/4  ──frame 2──▶  +1/2
    /// frame ごとに測る:      1 件 (貫通)        1 件 (戻り)
    /// 2 frame を 1 区間として測る:         0 件  ← 本 test が pin する限界
    /// ```
    ///
    /// ⚠️ **これは辺-辺で新たに生じた弱点ではありません** 頂点-面の弦判定も同じ規約で、
    /// 出て戻った頂点は終端で弦がどの三角形も貫きません 区間を粗く取るほど見落とす
    /// 幅が広がるので、**呼び出し側は `step` 1 回ぶんの `start` を渡すこと**が使用条件です
    ///
    /// 実害が出るのは**修復が働かなかった時だけ**です 修復 (`resolve_self_contact_over_frame`)
    /// は終端の符号でなく検出段 (coplanarity 根) で発火するので、往復の最中に押し戻します
    ///
    /// # ⚠️⚠️ frame 単独の `1` を消さないこと — 共通モード故障を見る唯一の経路です
    ///
    /// 本 test が測る主題は「2 frame を 1 区間にすると `0`」ですが、⚠️ **その手前の
    /// 「frame 単独なら `1` ずつ数える」2 本の assert の方が、別の役目で load-bearing
    /// です** 共有述語 `edge_pair_frame_contact` が死ぬと修復と計器が同時に盲目になり、
    /// 貫通しているのに不変量が `0` を報告します ⇒ **非 `0` を assert するここだけが
    /// それを見ます**
    ///
    /// 実測 (2026-10-01、変異 `W3-predicate-always-none`): 統合 `analytic_self_contact.rs`
    /// は **15 passed / 0 failed** で素通りし、捕らえたのは本 test と
    /// `an_edge_pair_that_swaps_sides_in_one_frame_is_seen_by_the_crossings_invariant`
    /// の 2 本だけでした ⚠️ **`0` を assert する側だけ残して簡約しないこと**
    /// The frame interval `(0, 1]` on the total, over 2 frames (ROOT 3's boundary teeth):
    /// triangle 0 in `y = 0` (`(−4, 0, −4)`, `(4, 0, −4)`, `(0, 0, 4)`), triangle 1 with
    /// vertex 3 moved by hand and vertices 4, 5 above at `y = 5`.
    ///
    /// - Pass at the boundary: vertex 3 goes `(0, 1, 0) → (0, 0, 0)` (ends on the plane at the
    ///   origin, inside triangle 0), then `→ (0, −1, 0)`. Frame 1: the chord counts (it ends on
    ///   the plane), and the end pose holds the vertex-triangle key (its two edges each have
    ///   exactly one endpoint on the plane, inside: a pierce): total 1, one key. Frame 2 starts
    ///   on the plane: no event, the key is carried: total 0.
    /// - Graze ending at `t = 1`: the same frame 1, then back up to `(0, 1, 0)`: frame 1 total 1
    ///   (the stated over-count: a single frame cannot tell a pass from a graze at `t = 1`),
    ///   frame 2 total 0 (the key leaves, with no event: printed as a flip without event).
    #[test]
    fn a_vertex_through_a_triangle_at_the_frame_boundary_totals_once_over_two_frames() {
        let v = |x: i64, y: i64, z: i64| Vec3Fix::from_int(x, y, z);
        let mut cloth = x_crossing_scene(Fix128::from_ratio(1, 2), Fix128::from_ratio(1, 4));
        cloth.positions[0] = v(-4, 0, -4);
        cloth.positions[1] = v(4, 0, -4);
        cloth.positions[2] = v(0, 0, 4);
        cloth.positions[3] = v(0, 1, 0);
        cloth.positions[4] = v(1, 5, 0);
        cloth.positions[5] = v(-1, 5, 1);
        let s0 = cloth.positions.clone();
        cloth.positions[3] = v(0, 0, 0);
        let c = cloth.self_contact_crossing_counts(&s0);
        assert_eq!(
            (
                c.total(),
                c.events,
                c.new_intersections,
                c.halves_disagree()
            ),
            (1, 1, 1, (0, 0)),
            "frame 1 ends on the plane: {c:?}"
        );
        let s1 = cloth.positions.clone();

        let mut pass = cloth.clone();
        pass.positions[3] = v(0, -1, 0);
        let c = pass.self_contact_crossing_counts(&s1);
        assert_eq!(
            (c.total(), c.events, c.halves_disagree()),
            (0, 0, (0, 0)),
            "frame 2 of the pass starts on the plane: {c:?}"
        );

        let mut graze = cloth.clone();
        graze.positions[3] = v(0, 1, 0);
        let c = graze.self_contact_crossing_counts(&s1);
        assert_eq!(
            (c.total(), c.events, c.uncrossings, c.halves_disagree()),
            (0, 0, 0, (0, 1)),
            "frame 2 of the graze leaves the plane upward: {c:?}"
        );
    }

    /// A pair crossed at the frame start: meeting twice in the frame keeps it carried (no
    /// event, total 0, no un-crossing); meeting once un-crosses it (total 0, 1 un-crossing).
    ///
    /// Scene (closed form): `x_crossing_scene`'s edge `(0, 1)` on the x axis, triangle 0 in
    /// `z = 0`; triangle 1 in `x = 0` with `a = 3`, `b = 4` moved by hand and vertex 5 at
    /// `(0, 8, 0)`. Over the frame `a(t) = (0, −1/4 − t, −1)`,
    /// `b(t) = (0, −1/8 + 7t/2, 1 + 2t)`. The edges meet when the origin is on segment `ab`:
    /// `a_z < 0 < b_z` always, so when `a_y b_z − a_z b_y = 0`, i.e.
    /// `(−1/4 − t)(1 + 2t) + (−1/8 + 7t/2) = −2(t − 1/4)(t − 3/4)`: twice, at `t = 1/4` and
    /// `3/4`, each a simple root. At `t = 0` and `t = 1` the segment crosses `z = 0` at
    /// `y = −3/16` and `−3/32` (inside triangle 0, origin inside triangle 1): crossed at both
    /// ends. Stopping at `t = 1/2` (`a = (0, −3/4, −1)`, `b = (0, 13/8, 2)`, uncrossed at
    /// `y = +1/24`) meets once.
    #[test]
    fn a_carried_crossing_that_meets_twice_stays_carried_and_meets_once_uncrosses() {
        let r = |n: i64, d: i64| Fix128::from_ratio(n, d);
        let p = |y: Fix128, z: Fix128| Vec3Fix::new(Fix128::ZERO, y, z);
        let mut cloth = x_crossing_scene(r(-1, 4), r(1, 4));
        cloth.positions[3] = p(r(-1, 4), r(-1, 1));
        cloth.positions[4] = p(r(-1, 8), Fix128::ONE);
        cloth.positions[5] = p(Fix128::from_int(8), Fix128::ZERO);
        let start = cloth.positions.clone();
        assert!(
            !cloth.static_self_keys(&start).is_empty(),
            "the pair is not crossed at the start: this scene tests nothing"
        );

        let mut twice = cloth.clone();
        twice.positions[3] = p(r(-5, 4), r(-1, 1));
        twice.positions[4] = p(r(27, 8), Fix128::from_int(3));
        assert!(
            !twice.static_self_keys(&twice.positions).is_empty(),
            "crossed at t = 1"
        );
        let c = twice.self_contact_crossing_counts(&start);
        assert_eq!(
            (c.total(), c.uncrossings, c.events, c.halves_disagree()),
            (0, 0, 0, (0, 0)),
            "meets twice: {c:?}"
        );

        let mut once = cloth.clone();
        once.positions[3] = p(r(-3, 4), r(-1, 1));
        once.positions[4] = p(r(13, 8), Fix128::from_int(2));
        assert!(
            once.static_self_keys(&once.positions).is_empty(),
            "uncrossed at t = 1/2"
        );
        let c = once.self_contact_crossing_counts(&start);
        assert_eq!(
            (c.total(), c.uncrossings, c.halves_disagree()),
            (0, 1, (0, 0)),
            "meets once: {c:?}"
        );
    }

    #[test]
    fn a_pair_that_crosses_and_returns_inside_one_interval_is_not_counted() {
        let half = Fix128::from_ratio(1, 2);
        let quarter = Fix128::from_ratio(1, 4);
        let dt = Fix128::from_ratio(1, 64);
        let speed = Fix128::from_int(48);

        let mut cloth = x_crossing_scene(half, quarter);
        cloth.config.self_collision = false; // 修復を止めて計器の規約だけを見る
        let origin = cloth.positions.clone();
        assert_eq!(
            x_crossing_signed_gap(&cloth),
            half,
            "開始時の符号付き隙間が +1/2 でない"
        );

        // frame 1: T1 を −3/4 動かして 2 辺を入れ替える
        for i in 3..6 {
            cloth.velocities[i] = Vec3Fix::new(Fix128::ZERO, -speed, Fix128::ZERO);
        }
        let start1 = cloth.positions.clone();
        cloth.step(dt);
        assert_eq!(
            x_crossing_signed_gap(&cloth),
            -quarter,
            "frame 1 で 2 辺が入れ替わっていない この scene は往復を試せていない"
        );
        assert_eq!(
            cloth
                .self_contact_crossing_counts(&start1)
                .halves_disagree(),
            (0, 0),
            "frame 1: the halves key the swap differently"
        );
        assert_eq!(
            cloth.remaining_self_contact_crossings(&start1),
            1,
            "frame 1 を単独で測った時に貫通が数えられていない"
        );

        // frame 2: 同じだけ戻す
        for i in 3..6 {
            cloth.velocities[i] = Vec3Fix::new(Fix128::ZERO, speed, Fix128::ZERO);
        }
        let start2 = cloth.positions.clone();
        cloth.step(dt);
        assert_eq!(
            x_crossing_signed_gap(&cloth),
            half,
            "frame 2 で元の隙間 +1/2 に戻っていない 往復が閉じていない"
        );
        // 計数は終端の key (交差の線分) なので、元の側へ戻った frame 2 は 0 (戻りは交差を
        // 解消する移動で、終端に交差を残さない) 戻りそのものは軌跡で見る: ゾーンが組む連続
        // 判定の組は frame 2 でも非 0 (非 0 を見る経路をここに残す)
        assert_eq!(
            cloth
                .self_contact_crossing_counts(&start2)
                .halves_disagree(),
            (0, 0),
            "frame 2: the halves key the swap back differently"
        );
        assert_eq!(
            cloth.remaining_self_contact_crossings(&start2),
            0,
            "frame 2 の終端は元の側なのに交差が数えられた"
        );
        assert!(
            !cloth.zone_pairs(&start2).is_empty(),
            "frame 2 の戻りを連続判定が見ていない"
        );

        // ⚠️ 2 frame を 1 区間として測ると 0 — これが記録したい限界
        assert_eq!(
            cloth.remaining_self_contact_crossings(&origin),
            0,
            "往復を 1 区間として測った時に 0 以外が返った \
             終端の符号で数える規約が変わっている (doc § The invariant is stated at the end)"
        );
    }

    /// 折り返して自己接触させた 5x5 の布 (頂点-面 / 辺-辺 の両方に候補が出る)
    fn folded_cloth_with_contacts() -> Cloth {
        const R: usize = 5;
        let mut cloth = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::from_int(4),
            Fix128::from_int(4),
            R,
            R,
            Fix128::from_ratio(1, 100),
        );
        cloth.config.self_collision = true;
        cloth.config.self_collision_distance = Fix128::from_ratio(3, 2);
        for x in 0..R {
            cloth.positions[3 * R + x] =
                Vec3Fix::new(cloth.positions[x].x, Fix128::ONE, Fix128::from_int(2));
            cloth.positions[4 * R + x] =
                Vec3Fix::new(cloth.positions[x].x, Fix128::ONE, Fix128::ONE);
        }
        cloth
    }

    #[test]
    fn test_cloth_normals() {
        let cloth = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::from_int(2),
            Fix128::from_int(2),
            3,
            3,
            Fix128::from_ratio(1, 100),
        );

        let normals = cloth.compute_normals();
        assert_eq!(normals.len(), 9);

        // For a flat grid in XZ plane, normals should point in Y
        for n in &normals {
            let (_, ny, _) = n.to_f32();
            assert!(
                ny.abs() > 0.5,
                "Normals should point mostly in Y for flat grid"
            );
        }
    }

    // ---- bending (dihedral) constraint, 1.1.1 ------------------------

    /// 2 三角形 (0,1,2) / (1,0,3) が edge 0-1 を共有する最小 cloth、全 particle 質量 1
    fn two_triangle_cloth() -> Cloth {
        let mut cloth = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::ONE,
            Fix128::ONE,
            2,
            2,
            Fix128::from_ratio(1, 100),
        );
        assert_eq!(cloth.particle_count(), 4);
        assert_eq!(
            cloth.bend_constraints.len(),
            1,
            "2x2 grid = 2 triangles = 1 shared edge"
        );
        cloth.config.bend_compliance = Fix128::ZERO;
        cloth
    }

    fn dihedral(cloth: &Cloth) -> Fix128 {
        let c = cloth.bend_constraints[0];
        let p0 = cloth.positions[c.i0];
        let e = cloth.positions[c.i1] - p0;
        let n1 = e.cross(cloth.positions[c.i2] - p0).normalize();
        let n2 = e.cross(cloth.positions[c.i3] - p0).normalize();
        Fix128::atan2(n1.cross(n2).length(), n1.dot(n2))
    }

    #[test]
    fn bend_flat_rest_is_pi_and_flat_cloth_is_a_fixed_point() {
        let mut cloth = two_triangle_cloth();
        // 平面の隣接三角形: 法線は逆向き → rest = π (1.1.1 の atan2 修正で正確になった)
        let rest = cloth.bend_constraints[0].rest_angle;
        assert!(
            (rest - Fix128::PI).abs() < Fix128::from_ratio(1, 1_000_000),
            "rest {rest:?}"
        );
        let before = cloth.positions.clone();
        for _ in 0..50 {
            cloth.solve_bend_constraints(Fix128::from_ratio(1, 60));
        }
        // sin(π) = 0 → 補正 0、bit 単位で不動 (旧実装は 1 + cos ≥ 0 で押し続けた)
        assert_eq!(cloth.positions, before);
    }

    #[test]
    fn bend_folded_cloth_relaxes_monotonically_toward_flat() {
        let mut cloth = two_triangle_cloth();
        let c = cloth.bend_constraints[0];
        // grid は x-z 平面なので法線方向 = y に持ち上げて折る
        cloth.positions[c.i3].y = Fix128::from_ratio(1, 2);
        let rest = cloth.bend_constraints[0].rest_angle;
        let mut prev_err = (dihedral(&cloth) - rest).abs();
        assert!(
            prev_err > Fix128::from_ratio(1, 10),
            "初期折れ角 {prev_err:?}"
        );
        for iter in 0..40 {
            cloth.solve_bend_constraints(Fix128::from_ratio(1, 60));
            let err = (dihedral(&cloth) - rest).abs();
            assert!(
                err <= prev_err,
                "iter {iter}: error grew {prev_err:?} -> {err:?}"
            );
            prev_err = err;
        }
        assert!(
            prev_err < Fix128::from_ratio(1, 100),
            "40 iter 後も {prev_err:?}"
        );
        // 位置が有限範囲に留まる (発散なし)
        for p in &cloth.positions {
            assert!(p.length() < Fix128::from_int(4), "{p:?}");
        }
    }

    #[test]
    fn bend_pinned_vertices_do_not_move() {
        let mut cloth = two_triangle_cloth();
        let c = cloth.bend_constraints[0];
        cloth.inv_masses[c.i0] = Fix128::ZERO;
        cloth.inv_masses[c.i1] = Fix128::ZERO;
        cloth.inv_masses[c.i2] = Fix128::ZERO;
        cloth.positions[c.i3].y = Fix128::from_ratio(1, 2);
        let fixed = [
            cloth.positions[c.i0],
            cloth.positions[c.i1],
            cloth.positions[c.i2],
        ];
        let before_i3 = cloth.positions[c.i3];
        for _ in 0..10 {
            cloth.solve_bend_constraints(Fix128::from_ratio(1, 60));
        }
        assert_eq!(cloth.positions[c.i0], fixed[0]);
        assert_eq!(cloth.positions[c.i1], fixed[1]);
        assert_eq!(cloth.positions[c.i2], fixed[2]);
        assert!(cloth.positions[c.i3] != before_i3, "自由頂点だけが動く");
    }

    #[test]
    fn drape_bottom_row_ends_below_pinned_top_and_above_free_fall() {
        // 上段 pin、120 step: 下段は下がる (drape) が、拘束があるので自由落下 (y = -g t²/2) より上
        let mut cloth = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::from_int(2),
            Fix128::from_int(2),
            5,
            5,
            Fix128::from_ratio(1, 100),
        );
        cloth.pin_top_row(5);
        let start_bottom = cloth.positions[20].y;
        let dt = Fix128::from_ratio(1, 60);
        for _ in 0..120 {
            cloth.step(dt);
        }
        let bottom = cloth.positions[20].y;
        assert!(
            bottom < start_bottom,
            "下がる: {start_bottom:?} -> {bottom:?}"
        );
        assert!(bottom < cloth.positions[0].y, "top より下");
        // 2 秒の自由落下 = -19.6 より上 (布は吊られている)
        assert!(bottom > Fix128::from_int(-20), "発散していない {bottom:?}");
        for p in &cloth.positions {
            assert!(p.length() < Fix128::from_int(30), "{p:?}");
        }
    }

    /// 原点中心の単位球 SDF (f32 sqrt のみ、det_math gate 対象外)
    #[cfg(feature = "std")]
    fn unit_sphere_collider() -> crate::sdf_collider::SdfCollider {
        use crate::sdf_collider::{ClosureSdf, SdfCollider};
        let field = ClosureSdf::new(
            |x, y, z| (x * x + y * y + z * z).sqrt() - 1.0,
            |x, y, z| {
                let len = (x * x + y * y + z * z).sqrt();
                if len > 1e-6 {
                    (x / len, y / len, z / len)
                } else {
                    (0.0, 1.0, 0.0)
                }
            },
        );
        SdfCollider::new_static(
            Box::new(field),
            Vec3Fix::ZERO,
            crate::math::QuatFix::IDENTITY,
        )
    }

    /// 単位球からの符号付き距離 (f32 oracle)
    #[cfg(feature = "std")]
    fn sphere_dist(p: Vec3Fix) -> f32 {
        let (x, y, z) = p.to_f32();
        (x * x + y * y + z * z).sqrt() - 1.0
    }

    #[cfg(feature = "std")]
    #[test]
    fn step_with_sdf_drapes_cloth_over_unit_sphere_without_penetration() {
        // 2×2 の 5×5 grid を y = 2 に水平配置、中心 particle (index 12) が (0, 2, 0)
        let make = || {
            Cloth::new_grid(
                Vec3Fix::from_int(-1, 2, -1),
                Fix128::from_int(2),
                Fix128::from_int(2),
                5,
                5,
                Fix128::from_ratio(1, 100),
            )
        };
        let sphere = [unit_sphere_collider()];
        let mut cloth = make();
        let thickness = cloth.config.thickness.to_f32();
        let dt = Fix128::from_ratio(1, 60);
        let mut min_dist = f32::MAX;
        for frame in 0..60 {
            cloth.step_with_sdf(dt, &sphere);
            // 各 frame 終了時: 全 free particle は thickness 以上 球の外 (push-out は substep 末尾)
            for (i, p) in cloth.positions.iter().enumerate() {
                let d = sphere_dist(*p);
                min_dist = min_dist.min(d);
                assert!(
                    d >= thickness - 1e-3,
                    "frame {frame} particle {i} dist {d} < thickness {thickness}"
                );
            }
        }
        // 実際に接触している (自明に真ではない)
        assert!(
            min_dist < thickness + 0.05,
            "never touched: min dist {min_dist}"
        );
        // 中心 particle は球頂点 (y = 1 + thickness) 付近で静止
        let (cx, cy, cz) = cloth.positions[12].to_f32();
        assert!(
            (0.99..=1.1).contains(&cy),
            "center particle y {cy} (x {cx}, z {cz})"
        );
        assert!(
            cx.abs() < 0.1 && cz.abs() < 0.1,
            "center drifted: ({cx}, {cz})"
        );

        // SDF なしなら同じ布は球を素通りして落下する (1 s、-10 m/s² → y ≈ -3)
        let mut free = make();
        for _ in 0..60 {
            free.step(dt);
        }
        let (_, fy, _) = free.positions[12].to_f32();
        assert!(
            fy < 0.0,
            "without SDF the cloth should fall through: y {fy}"
        );

        // collider が空なら step と bit 一致
        let mut a = make();
        let mut b = make();
        for _ in 0..10 {
            a.step_with_sdf(dt, &[]);
            b.step(dt);
        }
        assert_eq!(a.positions, b.positions);
        assert_eq!(a.velocities, b.velocities);
    }

    // ---- rest tether (closed-form checks; the full oracles are in
    // tests/analytic_cloth_rest_tether.rs) ----

    fn lone_particle() -> Cloth {
        let mut c = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::ONE,
            Fix128::ONE,
            1,
            1,
            Fix128::from_int(2),
        );
        c.config.gravity = Vec3Fix::ZERO;
        c.config.damping = Fix128::ONE;
        c.config.substeps = 1;
        c
    }

    /// `(sin x, cos x)` for `|x| <= π` by Taylor series (reference only).
    fn sin_cos_ref(x: f64) -> (f64, f64) {
        let (mut s, mut c, mut term) = (0.0_f64, 0.0_f64, 1.0_f64);
        for n in 0..40_u32 {
            match n % 4 {
                0 => c += term,
                1 => s += term,
                2 => c -= term,
                _ => s -= term,
            }
            term *= x / f64::from(n + 1);
        }
        (s, c)
    }

    /// `(A, B, C, B')` of one exact step from the closed forms in `f64` (reference only):
    /// underdamped via sin / cos, critical, overdamped via the two rates.
    fn oscillator_ref(w2: f64, g: f64, h: f64) -> (f64, f64, f64, f64) {
        use crate::det_math::exp64;
        let al = g / 2.0;
        let disc = w2 - al * al;
        let (b, bd) = if disc.abs() < 1e-300 {
            (h * exp64(-al * h), exp64(-al * h) * (1.0 - al * h))
        } else if disc > 0.0 {
            let wd = disc.sqrt();
            let (s, c) = sin_cos_ref(wd * h);
            let e = exp64(-al * h);
            (e * s / wd, e * (c - al * s / wd))
        } else {
            let r = (-disc).sqrt();
            let (l1, l2) = (al - r, al + r);
            let (e1, e2) = (exp64(-l1 * h), exp64(-l2 * h));
            ((e1 - e2) / (l2 - l1), (l2 * e2 - l1 * e1) / (l2 - l1))
        };
        let a = bd + g * b;
        (a, b, (1.0 - a) / w2, bd)
    }

    /// The coefficients of all three branches against the `f64` closed forms, including both
    /// sides of the branch boundaries `q = ±1/4` and the critical point: the `Fix128` step is
    /// at least as accurate as the `f64` reference (< 2e-15 relative to the coefficient's
    /// scale). Also `det [[A, B], [−ω²B, B']] = e^(−γh)` (Liouville) to 1e-17.
    #[test]
    fn oscillator_step_matches_the_closed_forms() {
        let h = Fix128::from_ratio(1, 60);
        let hf = 1.0 / 60.0;
        let mut checked = 0;
        // ω h ∈ {0.3, 0.9, 1.2, 2, 6}, ζ from undamped to strongly overdamped
        for wh in [3_i64, 9, 12, 20, 60] {
            for zeta_milli in [0_i64, 200, 420, 900, 960, 1000, 1040, 1200, 3000] {
                let w = Fix128::from_ratio(wh * 60, 10);
                let w2 = w * w;
                let g = Fix128::from_ratio(2 * zeta_milli, 1000) * w;
                let s = OscillatorStep::new(w2, g, h);
                let (a, b, c, bd) = oscillator_ref(w2.to_f64(), g.to_f64(), hf);
                let tol = 2e-15;
                assert!(
                    (s.pos_e.to_f64() - a).abs() < tol,
                    "A wh {wh} ζ {zeta_milli}"
                );
                assert!(
                    (s.pos_v.to_f64() - b).abs() < tol * hf,
                    "B wh {wh} ζ {zeta_milli}"
                );
                assert!(
                    (s.vel_v.to_f64() - bd).abs() < tol,
                    "B' wh {wh} ζ {zeta_milli}"
                );
                assert!(
                    (s.pos_a.to_f64() - c).abs() < tol * hf * hf,
                    "C wh {wh} ζ {zeta_milli}: {} vs {c}",
                    s.pos_a.to_f64()
                );
                assert_eq!(s.vel_a, s.pos_v);
                assert_eq!(s.vel_e, Fix128::ZERO - w2 * s.pos_v);
                let det = s.pos_e * s.vel_v - s.pos_v * s.vel_e;
                let want = crate::physics2d::exp_neg(g * h);
                assert!(
                    (det - want).abs().to_f64() < 1e-17,
                    "det wh {wh} ζ {zeta_milli}: {}",
                    (det - want).to_f64()
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 45);
    }

    /// Small `ω h` (the series branches of `C`) and `k = 0`: `C = h²/2 − γh³/6 + …` (Taylor to h⁵),
    /// `B = h − γh²/2 + …`; and the step tends to free flight as `k, c → 0`.
    #[test]
    fn oscillator_step_small_arguments() {
        // 4 units of 2⁻⁶⁴: the grid of Fix128 (h = 1/1000 itself is rounded to it),
        // plus one f64 spacing of the reference: the comparison goes through
        // `to_f64()`, whose spacing at the compared value (6.9e-18 near e⁻³, 2.2e-16
        // near 1) is far wider than 4 units, so without it the test only passes when
        // both sides happen to round to the same f64
        const ULP4: f64 = 2.2e-19;
        let tol = |want: f64| ULP4 + want.abs() * f64::EPSILON;
        let h = Fix128::from_ratio(1, 1000);
        // ω² h² = 1e-6, γ h = 2e-4 (near critical branch, series for C)
        let s = OscillatorStep::new(Fix128::ONE, Fix128::from_ratio(1, 5), h);
        let (a, b, c, bd) = oscillator_ref(1.0, 0.2, 1e-3);
        assert!((s.pos_e.to_f64() - a).abs() < tol(a));
        assert!((s.pos_v.to_f64() - b).abs() < tol(b));
        assert!((s.vel_v.to_f64() - bd).abs() < tol(bd));
        // the f64 reference's (1 − A)/ω² cancels here; compare with the series directly
        // Taylor of C to h⁵: b₂ = −γ/2, b₃ = (γ² − ω²)/6, b₄ = −(3γ b₃ + ω² b₂)/12
        let want_c = 1e-6 / 2.0 - 0.2 * 1e-9 / 6.0
            + (0.04 - 1.0) * 1e-12 / 24.0
            + (0.096 + 0.1) / 12.0 * 1e-15 / 5.0;
        assert!(
            (s.pos_a.to_f64() - want_c).abs() < tol(want_c),
            "{} vs {want_c} ({c})",
            s.pos_a.to_f64()
        );
        // overdamped with ω² h² < 1/16: φ₁ branch; k = 0 is the pure damper
        let g = Fix128::from_int(3000);
        let s = OscillatorStep::new(Fix128::ZERO, g, h);
        let e = crate::det_math::exp64(-3.0);
        assert!((s.pos_e.to_f64() - 1.0).abs() < tol(1.0));
        assert!((s.vel_v.to_f64() - e).abs() < tol(e));
        assert!((s.pos_v.to_f64() - (1.0 - e) / 3000.0).abs() < tol((1.0 - e) / 3000.0));
        let want_c = (1e-3 - (1.0 - e) / 3000.0) / 3000.0;
        assert!(
            (s.pos_a.to_f64() - want_c).abs() < tol(want_c),
            "{} vs {want_c}",
            s.pos_a.to_f64()
        );
        // φ₁ below and above its switch
        assert_eq!(phi1(Fix128::ZERO), Fix128::ONE);
        let x = Fix128::from_ratio(1, 2);
        assert!((phi1(x).to_f64() - (1.0 - crate::det_math::exp64(-0.5)) / 0.5).abs() < 1e-16);
        // free flight limit
        let s = OscillatorStep::new(Fix128::ZERO, Fix128::ZERO, h);
        assert_eq!(s.pos_e, Fix128::ONE);
        assert_eq!(s.vel_v, Fix128::ONE);
        assert!((s.pos_v - h).abs().to_f64() < ULP4);
        assert!((s.pos_a.to_f64() - 0.5e-6).abs() < tol(0.5e-6));
    }

    /// `sinc_cos` for large `q` (many doublings): cos √q against the reduced reference; the
    /// doublings cost about `4ᵐ` units of 2⁻⁶⁴ (`m = 15` here, θ = 2⁷·π·100).
    #[test]
    fn sinc_cos_large_argument() {
        for theta in [1.0_f64, 3.0, 40.0, 1000.0, 12_345.0] {
            let tf = Fix128::from_f64(theta);
            let (s, k) = sinc_cos(tf * tf);
            let tq = tf.to_f64();
            let r = tq.rem_euclid(2.0 * core::f64::consts::PI);
            let r = if r > core::f64::consts::PI {
                r - 2.0 * core::f64::consts::PI
            } else {
                r
            };
            let (sr, cr) = sin_cos_ref(r);
            let tol = 1e-15 + theta * 4e-16;
            assert!(
                (k.to_f64() - cr).abs() < tol,
                "θ {theta}: {} vs {cr}",
                k.to_f64()
            );
            assert!((s.to_f64() * tq - sr).abs() < tol, "θ {theta}");
        }
    }

    #[test]
    fn rest_tether_one_substep_is_the_exact_oscillator() {
        // m = 2, ω = 6, ζ = 0.5, h = 1/60 (ω h = 0.1): from rest at e0 = 1,
        // e = e^(−ζωh) (cos ω_d h + ζω/ω_d sin ω_d h), ω_d = ω sqrt(3)/2
        let mut c = lone_particle();
        c.set_rest_tether(Fix128::from_int(72), Fix128::from_int(12));
        assert_eq!(
            c.rest_tether(),
            Some((Fix128::from_int(72), Fix128::from_int(12)))
        );
        assert_eq!(c.rest_positions(), &[Vec3Fix::ZERO]);
        c.positions[0] = Vec3Fix::from_int(1, 0, 0);
        c.step(Fix128::from_ratio(1, 60));
        let (zw, wd) = (0.05_f64, 0.05 * 3.0_f64.sqrt());
        let (s, co) = sin_cos_ref(wd);
        let d = crate::det_math::exp64(-zw);
        let want = d * (co + zw / wd * s);
        let want_v = -d * (36.0 / 60.0 / 60.0) / wd * s * 60.0;
        assert!((c.positions[0].x.to_f64() - want).abs() < 1e-15);
        assert!((c.velocities[0].x.to_f64() - want_v).abs() < 1e-13);
    }

    #[test]
    fn rest_tether_explicit_rest_clear_and_rejects() {
        let mut c = lone_particle();
        let err = c.set_rest_positions(&[]).unwrap_err();
        assert_eq!(
            err,
            RestPositionsMismatch {
                expected: 1,
                got: 0
            }
        );
        c.set_rest_positions(&[Vec3Fix::from_int(0, 4, 0)]).unwrap();
        c.set_rest_tether(Fix128::from_int(-1), Fix128::from_int(-1));
        assert_eq!(c.rest_tether(), Some((Fix128::ZERO, Fix128::ZERO)));
        assert_eq!(c.rest_positions(), &[Vec3Fix::from_int(0, 4, 0)]);
        // critically damped and far stiffer than the step: lands on rest within the frame
        c.set_rest_tether(
            Fix128::from_int(1_000_000_000_000),
            Fix128::from_int(4_000_000),
        );
        c.step(Fix128::from_ratio(1, 60));
        assert!((c.positions[0].y.to_f64() - 4.0).abs() < 1e-12);
        c.clear_rest_tether();
        assert_eq!(c.rest_tether(), None);
        // a pinned particle is not pulled
        let mut p = lone_particle();
        p.pin(0);
        p.set_rest_positions(&[Vec3Fix::from_int(1, 1, 1)]).unwrap();
        p.set_rest_tether(Fix128::from_int(50), Fix128::ONE);
        p.step(Fix128::from_ratio(1, 60));
        assert_eq!(p.positions[0], Vec3Fix::ZERO);
        assert!(format!("{p:?}").contains("rest_tether"));
    }
}

/// FNV-1a 64 over `bytes` into `hash`.
fn fold(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0000_0001_0000_01b3);
    }
}

fn fold_fix(hash: &mut u64, f: Fix128) {
    fold(hash, &f.hi.to_le_bytes());
    fold(hash, &f.lo.to_le_bytes());
}

fn fold_vec3(hash: &mut u64, v: Vec3Fix) {
    fold_fix(hash, v.x);
    fold_fix(hash, v.y);
    fold_fix(hash, v.z);
}

fn push_fix(out: &mut Vec<u8>, f: Fix128) {
    out.extend_from_slice(&f.hi.to_le_bytes());
    out.extend_from_slice(&f.lo.to_le_bytes());
}

fn push_vec3(out: &mut Vec<u8>, v: Vec3Fix) {
    push_fix(out, v.x);
    push_fix(out, v.y);
    push_fix(out, v.z);
}

/// A cursor over a rollback blob; every read is bounds-checked.
pub(crate) struct Cursor<'a> {
    data: &'a [u8],
    pub(crate) pos: usize,
}

impl<'a> Cursor<'a> {
    pub(crate) fn new(data: &'a [u8], pos: usize) -> Self {
        Self { data, pos }
    }
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let s = self.data.get(self.pos..end)?;
        self.pos = end;
        Some(s)
    }
    pub(crate) fn u32(&mut self) -> Option<u32> {
        self.take(4)
            .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn u64(&mut self) -> Option<u64> {
        let s = self.take(8)?;
        let mut b = [0u8; 8];
        b.copy_from_slice(s);
        Some(u64::from_le_bytes(b))
    }
    fn fix(&mut self) -> Option<Fix128> {
        let s = self.take(16)?;
        let mut hi = [0u8; 8];
        let mut lo = [0u8; 8];
        hi.copy_from_slice(&s[..8]);
        lo.copy_from_slice(&s[8..]);
        Some(Fix128 {
            hi: i64::from_le_bytes(hi),
            lo: u64::from_le_bytes(lo),
        })
    }
    fn vec3(&mut self) -> Option<Vec3Fix> {
        Some(Vec3Fix::new(self.fix()?, self.fix()?, self.fix()?))
    }
    fn index(&mut self, below: usize) -> Option<usize> {
        let i = usize::try_from(self.u32()?).ok()?;
        (i < below).then_some(i)
    }
}

/// Even-odd fill: a horizontal ray from `p` crosses an odd number of edges. The
/// crossing test is exact (`(p.x − a.x)(b.y − a.y) < (p.y − a.y)(b.x − a.x)` with the
/// edge oriented upward), half-open in `y` so a vertex is counted once.
fn inside_even_odd(p: [Fix128; 2], contours: &[&[[Fix128; 2]]]) -> bool {
    let mut odd = false;
    for c in contours {
        let n = c.len();
        for i in 0..n {
            let (mut a, mut b) = (c[i], c[(i + 1) % n]);
            if a[1] == b[1] {
                continue;
            }
            if a[1] > b[1] {
                core::mem::swap(&mut a, &mut b);
            }
            // upward edge a → b: crosses the ray when a.y <= p.y < b.y
            if !(a[1] <= p[1] && p[1] < b[1]) {
                continue;
            }
            let lhs = (p[0] - a[0]) * (b[1] - a[1]);
            let rhs = (p[1] - a[1]) * (b[0] - a[0]);
            if lhs < rhs {
                odd = !odd;
            }
        }
    }
    odd
}

/// Whether `p` is within `sqrt(r2)` of some edge of the outline.
fn within_of_outline(p: [Fix128; 2], contours: &[&[[Fix128; 2]]], r2: Fix128) -> bool {
    for c in contours {
        let n = c.len();
        for i in 0..n {
            let (a, b) = (c[i], c[(i + 1) % n]);
            let e = [b[0] - a[0], b[1] - a[1]];
            let d = [p[0] - a[0], p[1] - a[1]];
            let len2 = e[0] * e[0] + e[1] * e[1];
            let t = if len2.is_zero() {
                Fix128::ZERO
            } else {
                let t = (d[0] * e[0] + d[1] * e[1]) / len2;
                if t.is_negative() {
                    Fix128::ZERO
                } else if t > Fix128::ONE {
                    Fix128::ONE
                } else {
                    t
                }
            };
            let q = [d[0] - e[0] * t, d[1] - e[1] * t];
            if q[0] * q[0] + q[1] * q[1] <= r2 {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod outline_tests {
    use super::*;

    fn square() -> Vec<[Fix128; 2]> {
        let r = |n: i64| Fix128::from_ratio(n, 10);
        vec![[r(0), r(0)], [r(10), r(0)], [r(10), r(10)], [r(0), r(10)]]
    }

    #[test]
    fn even_odd_counts_a_vertex_once() {
        let sq = square();
        let c: Vec<&[[Fix128; 2]]> = vec![sq.as_slice()];
        let r = |n: i64| Fix128::from_ratio(n, 10);
        assert!(inside_even_odd([r(5), r(5)], &c));
        assert!(!inside_even_odd([r(15), r(5)], &c));
        // the ray through the top vertices' y = 1.0 is outside (half-open)
        assert!(!inside_even_odd([r(5), r(10)], &c));
        assert!(inside_even_odd([r(5), r(0)], &c));
    }

    #[test]
    fn outline_distance_is_a_band() {
        let sq = square();
        let c: Vec<&[[Fix128; 2]]> = vec![sq.as_slice()];
        let r = |n: i64| Fix128::from_ratio(n, 100);
        let r2 = r(5) * r(5);
        assert!(within_of_outline([r(-4), r(50)], &c, r2));
        assert!(!within_of_outline([r(-6), r(50)], &c, r2));
        assert!(within_of_outline([r(103), r(103)], &c, r2));
        assert!(!within_of_outline([r(104), r(104)], &c, r2));
    }
}

/// Small, fast versions of the soft-letters oracles (`tests/soft_letters_oracle.rs`,
/// `tests/cloth_state_digest.rs`, `tests/cloth_sleep_oracle.rs`): a 1 × 1 square with a
/// 0.4 × 0.4 hole at spacing 0.1, a few frames each, so the outline, grab, pin, sleep,
/// digest and rollback paths count in the `--lib` coverage without the long scripts.
#[cfg(test)]
mod soft_letters_lib_tests {
    use super::*;
    use crate::solver::{PhysicsWorld, SolverConfig};

    fn r(n: i64, d: i64) -> Fix128 {
        Fix128::from_ratio(n, d)
    }

    fn square_with_hole() -> Vec<Vec<[Fix128; 2]>> {
        let p = |x: i64, y: i64| [r(x, 10), r(y, 10)];
        vec![
            vec![p(0, 0), p(10, 0), p(10, 10), p(0, 10)],
            vec![p(3, 3), p(7, 3), p(7, 7), p(3, 7)],
        ]
    }

    fn desc(contours: Vec<Vec<[Fix128; 2]>>) -> OutlineDesc {
        OutlineDesc {
            origin: Vec3Fix::ZERO,
            u: Vec3Fix::new(Fix128::ONE, Fix128::ZERO, Fix128::ZERO),
            v: Vec3Fix::new(Fix128::ZERO, Fix128::ZERO, Fix128::ONE),
            contours,
            spacing: r(1, 10),
            mass_per_particle: Fix128::ONE,
            config: ClothConfig {
                iterations: 2,
                substeps: 1,
                gravity: Vec3Fix::ZERO,
                damping: r(98, 100),
                ..ClothConfig::default()
            },
            tether: Some((Fix128::from_int(40), Fix128::from_int(4))),
        }
    }

    fn cloth() -> Cloth {
        Cloth::from_outline(&desc(square_with_hole())).expect("the square keeps triangles")
    }

    fn dt() -> Fix128 {
        r(1, 60)
    }

    fn at(x: i64, z: i64) -> Vec3Fix {
        Vec3Fix::new(r(x, 10), Fix128::ZERO, r(z, 10))
    }

    /// Grab the corner, drag it for 10 frames, throw it, run on to `frames`; the digest
    /// after each frame.
    fn script(c: &mut Cloth, frames: usize) -> Vec<[u8; 32]> {
        let id = GrabId(3);
        assert_eq!(c.grab(id, at(0, 0), r(1, 10)), Some(id));
        let mut out = Vec::with_capacity(frames);
        for f in 0..frames {
            if f < 10 {
                assert!(c.move_grab(id, at(-(f as i64), -1)));
            } else if f == 10 {
                assert!(c.release_grab_with_velocity(
                    id,
                    Vec3Fix::new(Fix128::ONE, Fix128::ZERO, Fix128::ZERO)
                ));
            }
            c.step(dt());
            out.push(c.state_digest());
        }
        out
    }

    /// The even-odd fill: no particle and no triangle centroid sits deeper than half a
    /// spacing inside the hole, and every centroid lies inside the square.
    #[test]
    fn an_outline_with_a_hole_keeps_the_lattice_of_its_fill() {
        let c = cloth();
        assert!(c.particle_count() > 0 && !c.triangles.is_empty());
        let (lo, hi) = (r(3, 10) + r(1, 20), r(7, 10) - r(1, 20));
        for p in &c.positions {
            let deep = p.x > lo && p.x < hi && p.z > lo && p.z < hi;
            assert!(!deep, "a particle deep in the hole at {p:?}");
        }
        let three = Fix128::from_int(3);
        for t in &c.triangles {
            let g = (c.positions[t[0]] + c.positions[t[1]] + c.positions[t[2]]) / three;
            // the kept band reaches half a spacing into the hole, so may a centroid
            let in_hole = g.x > lo && g.x < hi && g.z > lo && g.z < hi;
            let in_square = g.x >= Fix128::ZERO
                && g.x <= Fix128::ONE
                && g.z >= Fix128::ZERO
                && g.z <= Fix128::ONE;
            assert!(
                in_square && !in_hole,
                "triangle centroid {g:?} outside the fill"
            );
        }
        assert_eq!(
            c.rest_positions, c.positions,
            "the tether's rest shape is the lattice"
        );
    }

    #[test]
    fn a_bad_outline_is_refused_with_its_reason() {
        assert_eq!(
            Cloth::from_outline(&desc(Vec::new())).err(),
            Some(OutlineError::EmptyOutline)
        );
        let mut d = desc(square_with_hole());
        d.spacing = Fix128::ZERO;
        assert_eq!(
            Cloth::from_outline(&d).err(),
            Some(OutlineError::SpacingNotPositive)
        );
        let mut d = desc(square_with_hole());
        d.mass_per_particle = Fix128::ZERO;
        assert_eq!(
            Cloth::from_outline(&d).err(),
            Some(OutlineError::MassNotPositive)
        );
        let sliver = vec![vec![
            [r(0, 1), r(0, 1)],
            [r(10, 1), r(0, 1)],
            [r(10, 1), r(1, 100)],
            [r(0, 1), r(1, 100)],
        ]];
        assert_eq!(
            Cloth::from_outline(&desc(sliver)).err(),
            Some(OutlineError::NoTriangles)
        );
        assert_eq!(
            OutlineError::NoTriangles.to_string(),
            "the lattice keeps no triangle"
        );
    }

    /// A grab holds the nearest free particle exactly on its target after a step, a moved
    /// grab moves it, and a release with a velocity gives the particle that velocity.
    #[test]
    fn a_grab_holds_moves_and_throws_one_particle() {
        let mut c = cloth();
        let id = GrabId(9);
        let near = c
            .nearest_free(at(0, 0), r(1, 10))
            .expect("the corner is in reach");
        assert_eq!(
            c.nearest_free(Vec3Fix::from_int(5, 0, 5), r(1, 10)),
            None,
            "nothing in reach"
        );
        assert_eq!(c.grab(id, at(0, 0), r(1, 10)), Some(id));
        assert_eq!(c.grab_particle(id), Some(near));
        assert_eq!(c.grabs().len(), 1);
        assert_ne!(
            c.nearest_free(at(0, 0), r(1, 10)),
            Some(near),
            "a held particle is not free"
        );
        let target = at(-2, -1);
        assert!(c.move_grab(id, target));
        assert!(!c.move_grab(GrabId(99), target), "an unknown grab");
        c.step(dt());
        assert_eq!(c.positions[near], target);
        assert_eq!(c.last_dt(), dt());
        let v = Vec3Fix::new(Fix128::ZERO, Fix128::ONE, Fix128::ZERO);
        assert!(c.release_grab_with_velocity(id, v));
        assert_eq!(c.velocities[near], v);
        assert!(c.grabs().is_empty());
        assert!(!c.release_grab(id), "released already");
    }

    /// A pin keeps the inverse mass it replaced and `unpin` gives back exactly that.
    #[test]
    fn unpin_gives_back_the_inverse_mass_the_pin_took() {
        let mut c = Cloth::from_mesh(
            vec![
                Vec3Fix::ZERO,
                Vec3Fix::from_int(1, 0, 0),
                Vec3Fix::from_int(1, 0, 1),
                Vec3Fix::from_int(0, 0, 1),
            ],
            vec![[0, 1, 2], [0, 2, 3]],
            r(1, 2),
        );
        assert_eq!(
            c.edge_constraints.len(),
            5,
            "a quad of two triangles has five edges"
        );
        c.pin(2);
        c.pin(2);
        assert_eq!(c.inv_masses[2], Fix128::ZERO);
        assert_eq!(c.pin_released(), &[(2, r(1, 2))]);
        c.unpin(2);
        c.unpin(1);
        assert_eq!(c.inv_masses[2], r(1, 2));
        assert!(c.pinned.is_empty() && c.pin_released().is_empty());
    }

    /// Sleep is exact: a run with sleep on and one with it off give the same digest every
    /// frame; a cloth at rest falls asleep and turning sleep off forgets it.
    #[test]
    fn sleep_never_changes_a_digest() {
        let (mut a, mut b) = (cloth(), cloth());
        a.set_sleep(true);
        b.set_sleep(false);
        assert!(a.sleep_enabled() && !b.sleep_enabled());
        assert_eq!(script(&mut a, 30), script(&mut b, 30));
        let mut rest = cloth();
        rest.set_sleep(true);
        rest.step(dt());
        rest.step(dt());
        assert!(rest.is_asleep(), "a cloth at rest is a fixed point");
        let d = rest.state_digest();
        rest.step(dt());
        assert_eq!(rest.state_digest(), d);
        rest.set_sleep(false);
        assert!(!rest.is_asleep());
    }

    /// The digest is the SHA-256 of the domain and the state bytes, a replay gives the same digests, and
    /// the state moves it.
    #[test]
    fn the_digest_replays_and_is_the_hash_of_the_domain_and_state_bytes() {
        use sha2::{Digest, Sha256};
        let (mut a, mut b) = (cloth(), cloth());
        let (da, db) = (script(&mut a, 20), script(&mut b, 20));
        assert_eq!(da, db);
        assert_ne!(da[0], da[19], "the cloth moved");
        let mut hasher = Sha256::new();
        hasher.update(Cloth::CLOTH_DIGEST_DOMAIN);
        hasher.update(a.state_bytes());
        let h: [u8; 32] = hasher.finalize().into();
        assert_eq!(h, a.state_digest());
        let mut out = Vec::new();
        a.write_state(&mut out);
        assert_eq!(out, a.state_bytes());
    }

    /// A world with a cloth: the world snapshot and the rollback state both bring the cloth
    /// back to its digest, and the restored world steps on to the same digest.
    #[test]
    fn a_world_snapshot_and_a_rollback_bring_the_cloth_back() {
        let mut w = PhysicsWorld::new(SolverConfig {
            gravity: Vec3Fix::ZERO,
            ..SolverConfig::default()
        });
        let i = w.add_cloth(cloth());
        let id = w
            .cloth_grab(i, at(0, 0), r(1, 10))
            .expect("the corner is in reach");
        for f in 0..8 {
            assert!(w.cloth_move_grab(id, at(-f, -1)));
            w.step(dt());
        }
        let d = w.cloths[i].state_digest();
        let blob = w.snapshot_world();
        let mut t = PhysicsWorld::new(SolverConfig::default());
        t.restore_world(&blob).expect("restore");
        assert_eq!(t.cloths[i].state_digest(), d);
        let saved = w.serialize_state();
        assert!(w.cloth_release(id));
        w.step(dt());
        assert_ne!(w.cloths[i].state_digest(), d);
        assert!(w.deserialize_state(&saved), "the rollback applies");
        assert_eq!(w.cloths[i].state_digest(), d);
        w.step(dt());
        t.step(dt());
        assert_eq!(t.cloths[i].state_digest(), w.cloths[i].state_digest());
    }
}

/// The impact-zone fail-safe (`resolve_impact_zones`): where it fires, what it costs, and
/// that it is the identity where the repair passes already converge.
#[cfg(all(test, feature = "std"))]
mod impact_zone_tests {
    use super::*;
    use std::eprintln;

    /// Positions and velocities after each frame.
    type Frames = Vec<(Vec<Vec3Fix>, Vec<Vec3Fix>)>;
    /// A named scene and the frames it runs.
    type Scene = (&'static str, fn() -> Frames);

    /// The stall counter adds one per stalled zone call and `take_stalls` returns the
    /// count and resets it: two stalls read as 2, then 0.
    #[test]
    fn two_stalls_read_as_two_then_zero() {
        zone_probe::take_stalls();
        zone_probe::record_stall();
        zone_probe::record_stall();
        assert_eq!(zone_probe::take_stalls(), 2);
        assert_eq!(zone_probe::take_stalls(), 0);
    }

    /// The 9x9 crumple of `tests/analytic_self_contact.rs` (`run_crumple`): the boundary is
    /// pinned and pulled toward the centre over `steps` frames, the centre lifted by 1/8 to
    /// break the symmetry. Returns the per-frame state and the crossings left.
    fn crumple(steps: usize) -> (Frames, usize) {
        crumple_with(steps, true)
    }

    fn crumple_with(steps: usize, self_collision: bool) -> (Frames, usize) {
        const RES: usize = 9;
        let mut cloth = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::from_int(8),
            Fix128::from_int(8),
            RES,
            RES,
            Fix128::from_ratio(1, 100),
        );
        cloth.config.self_collision = self_collision;
        cloth.config.self_collision_distance = Fix128::from_ratio(5, 100);
        let bump = Fix128::from_ratio(1, 8);
        cloth.positions[4 * RES + 4].y = bump;
        cloth.prev_positions[4 * RES + 4].y = bump;
        let is_boundary = |i: usize| {
            let (r, c) = (i / RES, i % RES);
            r == 0 || c == 0 || r == RES - 1 || c == RES - 1
        };
        let rest = cloth.positions.clone();
        for i in 0..RES * RES {
            if is_boundary(i) {
                cloth.inv_masses[i] = Fix128::ZERO;
            }
        }
        FIRST_FIRE.with(|f| f.set(None));
        let dt = Fix128::from_ratio(1, 60);
        let center = Fix128::from_int(4);
        let total = Fix128::from_int(steps as i64);
        let mut frames = Vec::with_capacity(steps);
        let mut left = 0usize;
        for s in 0..steps {
            let shrink =
                Fix128::ONE - Fix128::from_ratio(7, 8) * Fix128::from_int(s as i64) / total;
            for (i, r) in rest.iter().enumerate() {
                if is_boundary(i) {
                    cloth.positions[i].x = center + (r.x - center) * shrink;
                    cloth.positions[i].z = center + (r.z - center) * shrink;
                }
            }
            let before = cloth.positions.clone();
            cloth.step(dt);
            left += cloth.remaining_self_contact_crossings(&before);
            frames.push((cloth.positions.clone(), cloth.velocities.clone()));
            if zone_probe::count() > 0 && FIRST_FIRE.with(|f| f.get().is_none()) {
                FIRST_FIRE.with(|f| f.set(Some(s)));
            }
        }
        ZONE_STALLS.with(|z| z.set(cloth.self_contact_stats().zone_stalls));
        (frames, left)
    }

    std::thread_local! {
        /// the first frame of the last `crumple_with` run in which the zones fired
        static FIRST_FIRE: core::cell::Cell<Option<usize>> = const { core::cell::Cell::new(None) };
        /// the named stalls ([`SelfContactStats::zone_stalls`]) of the last `crumple_with` run
        static ZONE_STALLS: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
    }

    /// A 9x9 cloth pinned along its top row, swinging in a side wind, self-contact on.
    fn hanging(steps: usize) -> Frames {
        let mut cloth = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::from_int(2),
            Fix128::from_int(2),
            9,
            9,
            Fix128::from_ratio(1, 10),
        );
        cloth.pin_top_row(9);
        cloth.config.self_collision = true;
        cloth.wind = Vec3Fix::new(Fix128::from_int(3), Fix128::ZERO, Fix128::ONE);
        let dt = Fix128::from_ratio(1, 60);
        (0..steps)
            .map(|_| {
                cloth.step(dt);
                (cloth.positions.clone(), cloth.velocities.clone())
            })
            .collect()
    }

    fn with_zones<T>(on: bool, f: impl FnOnce() -> T) -> (T, Vec<zone_probe::Fired>) {
        zone_probe::set_off(!on);
        zone_probe::take();
        zone_probe::take_stalls();
        let out = f();
        zone_probe::set_off(false);
        (out, zone_probe::take())
    }

    /// Where the repair passes converge the stage returns before touching anything, so
    /// every frame is bit-identical to a run without it and the existing goldens stand.
    /// Two forms, frame by frame on positions and velocities:
    /// - whole runs the stage never fires in (asserted: the log is empty): the hanging cloth
    ///   at 120 and 240 frames;
    /// - the crumple at 60 and 120 frames up to the first frame the stage fires: checked in
    ///   `impact_zone_report_on_the_crumple_sweep`, which runs those scenes with and without
    ///   the stage anyway (one run of each instead of two).
    #[test]
    fn impact_zones_are_the_identity_where_the_repair_converges() {
        let mut compared = 0usize;
        let scenes: [Scene; 2] = [
            ("hanging 120", || hanging(120)),
            ("hanging 240", || hanging(240)),
        ];
        for (name, scene) in scenes {
            let (on, fired) = with_zones(true, scene);
            assert!(
                fired.is_empty(),
                "{name}: the stage fired {} times",
                fired.len()
            );
            let (off, _) = with_zones(false, scene);
            assert_eq!(on.len(), off.len());
            for (k, (a, b)) in on.iter().zip(&off).enumerate() {
                assert!(a == b, "{name}: frame {k} differs with the stage on");
                compared += 1;
            }
        }
        assert_eq!(compared, 360, "compared {compared} frames");
    }

    /// Per crumple scene: how often the stage fires, its largest zone, and what it costs in
    /// kinetic energy and angular momentum in the frames it fires (the stage's own change,
    /// measured before and after it in that frame). A whole-cloth freeze would show as a zone
    /// of every free particle. Also: with the stage the scenes end crossing-free, without it
    /// they do not (the stage is what makes the invariant hold). At 60 and 120 frames, the
    /// identity of `impact_zones_are_the_identity_where_the_repair_converges` on the frames
    /// before the stage first fires.
    #[test]
    fn impact_zone_report_on_the_crumple_sweep() {
        const FREE: usize = 7 * 7;
        let mut fired_somewhere = 0usize;
        let mut left_without = 0usize;
        for steps in [20usize, 40, 60, 80, 100, 120] {
            zone_probe::take_stalls();
            let ((on, left), fired) = with_zones(true, || crumple(steps));
            let first = FIRST_FIRE.with(core::cell::Cell::get).unwrap_or(steps);
            // the stalls as the step reports them (named result) and as the test probe
            // counts them: both are set at the same `!progress` branch, so their equality
            // checks the wiring (the named result reaches the stats), not whether a stall
            // happened (not an independent count)
            let named_stalls = ZONE_STALLS.with(core::cell::Cell::get);
            let probe_stalls = zone_probe::take_stalls() as u64;
            let ((off, left_off), _) = with_zones(false, || crumple(steps));
            if steps == 60 || steps == 120 {
                // the identity up to the first frame the stage fires (asserted to be after
                // some frames of contact, so the prefix is not empty): the frames where
                // self-contact works but converges
                assert!(!fired.is_empty() || first == steps);
                assert!(
                    first >= 5,
                    "crumple {steps}: the stage fired in frame {first}, no prefix to compare"
                );
                for k in 0..first {
                    assert!(
                        on[k] == off[k],
                        "crumple {steps}: frame {k} differs before the stage fired"
                    );
                }
                // the frame the stage fired in is where the runs part
                if first < steps {
                    assert!(
                        on[first] != off[first],
                        "crumple {steps}: the stage fired in frame {first} but changed nothing"
                    );
                }
            }
            let max_zone = fired.iter().map(|f| f.max_zone).max().unwrap_or(0);
            let ke_lost: f64 = fired.iter().map(|f| f.before.0 - f.after.0).sum();
            let ke_in: f64 = fired.iter().map(|f| f.before.0).sum();
            let am = |m: [f64; 3]| (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
            let am_lost: f64 = fired
                .iter()
                .map(|f| {
                    let d = [
                        f.before.1[0] - f.after.1[0],
                        f.before.1[1] - f.after.1[1],
                        f.before.1[2] - f.after.1[2],
                    ];
                    am(d)
                })
                .sum();
            let am_in: f64 = fired.iter().map(|f| am(f.before.1)).sum();
            eprintln!(
                "crumple {steps:>3}: zone calls that fired {:>3} in {steps} frames ({:.0}%), max zone {max_zone} \
                 particles ({:.0}% of {FREE} free), KE lost {ke_lost:.3e} of {ke_in:.3e} J, \
                 |ΔL| {am_lost:.3e} of {am_in:.3e} kg·m²/s, crossings with {left} / without {left_off}, \
                 zone stalls {named_stalls}",
                fired.len(),
                100.0 * fired.len() as f64 / steps as f64,
                100.0 * max_zone as f64 / FREE as f64,
            );
            assert_eq!(
                named_stalls, probe_stalls,
                "crumple {steps}: the named stall did not reach the stats (wiring)"
            );
            assert_eq!(left, 0, "crumple {steps}: crossings left with the stage");
            assert_eq!(
                named_stalls, 0,
                "crumple {steps}: a zone call stopped on a round that did nothing"
            );
            assert!(
                max_zone < FREE,
                "crumple {steps}: a zone took every free particle (whole-cloth freeze)"
            );
            fired_somewhere += usize::from(!fired.is_empty());
            left_without += left_off;
        }
        assert!(
            fired_somewhere > 0,
            "the stage never fired: the sweep tests nothing"
        );
        assert!(
            left_without > 0,
            "without the stage the sweep is already clean"
        );
    }

    /// Item 35 rev 18 (c): what the near-miss zone pairs cost (Z5 on: every hit forms a zone;
    /// Z5 off: only hit pairs whose trajectory crosses), on the crumple of 20 frames, same
    /// scene, same frames. Printed per arm: zone calls, zones, free particles frozen and KE
    /// lost, summed over the frames. Both arms must end every call with no crossing left
    /// (an arm that leaves one fails outright); the switch line (frozen-particle-frames
    /// above 1.25x, or KE lost above 1.10x, of Z5 off) is read from the print, not asserted,
    /// since it chooses the rule rather than checks it.
    #[test]
    fn impact_zone_cost_of_near_miss_pairs_on_the_crumple() {
        let arm = |crossing_only: bool| {
            zone_probe::set_crossing_only(crossing_only);
            let ((_, left), fired) = with_zones(true, || crumple(20));
            zone_probe::set_crossing_only(false);
            let zones: usize = fired.iter().map(|f| f.zones).sum();
            let frozen: usize = fired.iter().map(|f| f.frozen).sum();
            let ke: f64 = fired.iter().map(|f| f.before.0 - f.after.0).sum();
            eprintln!(
                "Z5 {}: zone calls {:>3}, zones {zones:>4}, frozen particle-frames {frozen:>4}, \
                 KE lost {ke:.6e} J, crossings left {left}",
                if crossing_only { "off" } else { "on " },
                fired.len()
            );
            (left, frozen, ke)
        };
        let (left_on, frozen_on, ke_on) = arm(false);
        let (left_off, frozen_off, ke_off) = arm(true);
        eprintln!(
            "Z5 on / off: frozen particle-frames {:.4}, KE lost {:.4} (switch above 1.25 or 1.10)",
            frozen_on as f64 / frozen_off.max(1) as f64,
            if ke_off > 0.0 {
                ke_on / ke_off
            } else {
                f64::NAN
            }
        );
        assert_eq!(left_on, 0, "Z5 on leaves a crossing");
        assert_eq!(left_off, 0, "Z5 off leaves a crossing");
    }

    /// Two separate patches (two squares, two triangles each) driven into each other: patch
    /// A (four particles of 1 kg) at rest at y = 0, patch B (4, 4, 2, 2 kg) a quarter above it,
    /// moving down by 1/2 over the frame at −32 m/s so every vertex of B ends below A. The
    /// stage merges both patches into one zone and moves it by the mass-weighted mean
    /// displacement, closed form (total mass 16 kg): `d = (12·(−1/2)) / 16 = −3/8` in y; each
    /// particle ends at `start + d`, takes the mean velocity `12·(−32) / 16 = −24` m/s, and
    /// the total momentum `−384` kg·m/s is unchanged to the bit. The masses are unequal so
    /// an unweighted mean (`−1/4`, `−16`) is a different answer.
    #[test]
    fn two_patches_driven_together_merge_into_one_zone_with_the_closed_form_motion() {
        let mut cloth = Cloth::new_grid(Vec3Fix::ZERO, Fix128::ONE, Fix128::ONE, 2, 2, Fix128::ONE);
        cloth.config.self_collision = true;
        // patch B: a smaller square inside A's footprint, a quarter above it
        let q = Fix128::from_ratio(1, 4);
        for (x, z) in [(1i64, 3i64), (3, 3), (1, 6), (3, 6)] {
            let p = Vec3Fix::new(Fix128::from_ratio(x, 8), q, Fix128::from_ratio(z, 8));
            cloth.positions.push(p);
            cloth.prev_positions.push(p);
            cloth.velocities.push(Vec3Fix::ZERO);
            cloth.inv_masses.push(Fix128::ONE);
        }
        cloth.triangles.push([4, 5, 6]);
        cloth.triangles.push([5, 7, 6]);
        // A: 1 kg each; B: 4, 4, 2, 2 kg (inverse masses exact in Fix128)
        let inv = [1i64, 1, 1, 1, 4, 4, 2, 2];
        for (w, m) in cloth.inv_masses.iter_mut().zip(inv) {
            *w = Fix128::from_ratio(1, m);
        }
        assert_eq!((cloth.positions.len(), cloth.triangles.len()), (8, 4));
        let start = cloth.positions.clone();
        let fall = Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(-1, 2), Fix128::ZERO);
        let v_b = Vec3Fix::new(Fix128::ZERO, Fix128::from_int(-32), Fix128::ZERO);
        for (i, &s0) in start.iter().enumerate().skip(4) {
            cloth.positions[i] = s0 + fall;
            cloth.velocities[i] = v_b;
        }
        let momentum = |c: &Cloth| {
            c.velocities
                .iter()
                .zip(&c.inv_masses)
                .fold(Vec3Fix::ZERO, |s, (v, w)| s + *v * (Fix128::ONE / *w))
        };
        let p_before = momentum(&cloth);
        // the patches pass wholly through each other: the end pose holds no intersection
        // (no key), the trajectory does (rev 17 Z1); counted by the zones' test and by chords
        let (pairs, sampled, chords) = cloth.crossing_premise(&start);
        assert!(
            pairs > 0 && sampled > 0,
            "the patches must cross for the case to test the stage (pairs {pairs}, sampled {sampled}, chords {chords})"
        );
        // B's corners lie at least 1/8 from A's edges x = 0 and z = 0 and at x + z ∈
        // {4/8 .. 9/8} \ {1}, at least (1/8)/√2 ≈ 0.088 from A's diagonal x + z = 1
        assert_clear_of_edges(&cloth, &start, 0.088);

        let (_, fired) = with_zones(true, || {
            let _ = cloth.resolve_impact_zones(&start);
        });

        assert_eq!(fired.len(), 1);
        assert_eq!(fired[0].max_zone, 8, "both patches in one zone");
        // the stage's own change, closed form: KE ½·12·32² = 6144 J → ½·16·24² = 4608 J;
        // L = Σ m (x × v) with v = (0, v_y, 0) is (−v_y Σ m z, 0, v_y Σ m x): before
        // Σ m z = 6, Σ m x = 3 over B, v_y = −32; after Σ m z = 8, Σ m x = 5 over all, −24
        assert_eq!(fired[0].before, (6144.0, [192.0, 0.0, -96.0]));
        assert_eq!(fired[0].after, (4608.0, [192.0, 0.0, -120.0]));
        let d = Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(-3, 8), Fix128::ZERO);
        let v = Vec3Fix::new(Fix128::ZERO, Fix128::from_int(-24), Fix128::ZERO);
        for (i, &s0) in start.iter().enumerate() {
            assert_eq!(cloth.positions[i], s0 + d, "particle {i} position");
            assert_eq!(cloth.velocities[i], v, "particle {i} velocity");
        }
        assert_eq!(momentum(&cloth), p_before, "total linear momentum");
        assert_eq!(
            p_before,
            Vec3Fix::new(Fix128::ZERO, Fix128::from_int(-384), Fix128::ZERO)
        );
        assert_nothing_left(&cloth, &start);
    }

    /// Segment-segment distance², written here independently of the crate's
    /// `closest_points_on_segments` (the four endpoint projections, then the interior solution
    /// of the normal equations when it falls inside both open intervals; parallel pairs are
    /// measured, not skipped). Same construction as `tests/analytic_self_contact.rs`.
    fn segment_d2(p1: Vec3Fix, q1: Vec3Fix, p2: Vec3Fix, q2: Vec3Fix) -> Fix128 {
        fn point_seg(p: Vec3Fix, a: Vec3Fix, b: Vec3Fix) -> Fix128 {
            let ab = b - a;
            let den = ab.length_squared();
            if den.is_zero() {
                return (p - a).length_squared();
            }
            let t = ((p - a).dot(ab) / den).max(Fix128::ZERO).min(Fix128::ONE);
            (p - (a + ab * t)).length_squared()
        }
        let mut best = point_seg(p1, p2, q2)
            .min(point_seg(q1, p2, q2))
            .min(point_seg(p2, p1, q1))
            .min(point_seg(q2, p1, q1));
        let (d1, d2) = (q1 - p1, q2 - p2);
        let r = p1 - p2;
        let (a, e, b) = (d1.dot(d1), d2.dot(d2), d1.dot(d2));
        let den = a * e - b * b;
        if !den.is_zero() {
            let (c, f) = (d1.dot(r), d2.dot(r));
            let s = (b * f - c * e) / den;
            let t = (a * f - b * c) / den;
            if s > Fix128::ZERO && s < Fix128::ONE && t > Fix128::ZERO && t < Fix128::ONE {
                best = best.min(((p1 + d1 * s) - (p2 + d2 * t)).length_squared());
            }
        }
        best
    }

    /// Non-adjacent mesh edge pairs closer than `threshold` (every pair, pinned or not)
    fn edge_edge_violations(positions: &[Vec3Fix], threshold: Fix128) -> (usize, usize) {
        let grid = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::from_int(8),
            Fix128::from_int(8),
            9,
            9,
            Fix128::from_ratio(1, 100),
        );
        let mut edges: Vec<(usize, usize)> = Vec::new();
        for t in &grid.triangles {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                edges.push((a.min(b), a.max(b)));
            }
        }
        edges.sort_unstable();
        edges.dedup();
        let t2 = threshold * threshold;
        let (mut violations, mut population) = (0usize, 0usize);
        for (i, &(a0, a1)) in edges.iter().enumerate() {
            for &(b0, b1) in &edges[i + 1..] {
                if a0 == b0 || a0 == b1 || a1 == b0 || a1 == b1 {
                    continue;
                }
                population += 1;
                let d2 = segment_d2(positions[a0], positions[a1], positions[b0], positions[b1]);
                if d2 < t2 {
                    violations += 1;
                }
            }
        }
        (violations, population)
    }

    /// The self-contact stages on their own (zones off) reduce the edge-edge violations they
    /// constrain: the 60-frame crumple ends with fewer non-adjacent edge pairs inside the
    /// 0.05 thickness with self-contact on than off. Moved here from
    /// `tests/analytic_self_contact.rs` (`self_collision_improves_the_edge_edge_separation_it_constrains`),
    /// where it compared the whole step with self-contact on and off: with the zones in the
    /// step the comparison mixed two stages, and the off side ends with the surface crossed,
    /// so its count is taken on a crossed surface. Measured with the floored product: on 2 /
    /// off 3 (with the product rounded to nearest, ties to even, on < off also holds).
    ///
    /// The count is strict (`d² < t²`), without the rounding margin that
    /// `tests/analytic_self_contact.rs` (`noise_margin_d2`) subtracts: a pair the projection
    /// left a few units under the threshold can only add to the **on** side, which is the
    /// side the assertion requires to be smaller, so the strict count cannot pass it falsely.
    #[test]
    fn the_self_contact_stages_alone_reduce_the_edge_edge_violations() {
        let r = Fix128::from_ratio(5, 100);
        let ((on, _), _) = with_zones(false, || crumple_with(60, true));
        let ((off, _), _) = with_zones(false, || crumple_with(60, false));
        let (v_on, pop) = edge_edge_violations(&on.last().expect("frames").0, r);
        let (v_off, _) = edge_edge_violations(&off.last().expect("frames").0, r);
        assert!(pop > 0, "no edge pair measured");
        assert!(
            v_off > 0,
            "the scene has no edge-edge violation with self-contact off"
        );
        assert!(
            v_on < v_off,
            "the self-contact stages did not reduce the edge-edge violations (on {v_on} / off {v_off}, measured 2 / 3)"
        );
    }

    /// A zone's own translation is not a hit, so the zone moves instead of freezing. The
    /// former chord rule compared a vertex's frame chord with the triangle at the end of the
    /// frame and flagged a zone's common translation as a crossing, which froze it. The
    /// continuous test the zones now take (rev 17 Z1) sees relative motion only. Here patch A
    /// (the unit square) rises by 3/4 through patch B (a smaller square 1/4 above it, at rest,
    /// straddling A's diagonal), so A passes wholly through B and the end pose holds no
    /// intersection. The trajectory pairs merge A and B into one zone; its translation, closed
    /// form with eight particles of 1 kg (four moved 3/4, four did not), is `d = 3/8` upward,
    /// and its velocity is the mean `(4 · 45) / 8 = 45/2` m/s. After that move A and B keep
    /// their start offsets bit for bit, no pair moves relative to another, the next round
    /// finds no hit, and the frame ends with no crossing and the momentum unchanged.
    #[test]
    fn a_zone_whose_common_translation_is_not_a_hit_moves_in_closed_form() {
        let (mut cloth, start) = sweep_past_static_patch(STRADDLE);
        let (pairs, sampled, chords) = cloth.crossing_premise(&start);
        assert!(
            pairs > 0 && sampled > 0,
            "the patches must cross for the case to test the stage (pairs {pairs}, sampled {sampled}, chords {chords})"
        );
        // B's corners lie at least 2/8 from A's edges x = 0 and z = 0 and at x + z ∈
        // {5/8, 7/8, 9/8}, at least (1/8)/√2 ≈ 0.088 from A's diagonal x + z = 1
        assert_clear_of_edges(&cloth, &start, 0.088);

        let (_, fired) = with_zones(true, || {
            let _ = cloth.resolve_impact_zones(&start);
        });

        assert_eq!(fired.len(), 1);
        let d = Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(3, 8), Fix128::ZERO);
        let v = Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(45, 2), Fix128::ZERO);
        for (i, &s0) in start.iter().enumerate() {
            assert_eq!(
                cloth.positions[i],
                s0 + d,
                "particle {i}: not at start + 3/8"
            );
            assert_eq!(
                cloth.velocities[i], v,
                "particle {i}: not at the mean velocity"
            );
        }
        assert!(
            cloth.zone_pairs(&start).is_empty(),
            "the moved zone still has a hit"
        );
        assert_nothing_left(&cloth, &start);
    }

    const STRADDLE: (i64, i64) = (2, 3);
    const INSIDE: (i64, i64) = (1, 1);

    /// Patch A (the unit square, 1 kg each) rises by 3/4 at 45 m/s over a frame of 1/60 s,
    /// sweeping past patch B (a 2/8 square with its low corner at `(corner.0, corner.1)/8`,
    /// 1 kg each) a quarter above it, which stays put. Self-contact on, thickness 1/100, no
    /// edge or bend constraints. A ends 1/2 above B, beyond the thickness.
    /// - `STRADDLE` (B at (2/8, 3/8)–(4/8, 5/8)) crosses A's diagonal: every particle of A
    ///   meets B, so the zone holds all eight (the closed form of
    ///   `a_zone_whose_common_translation_is_not_a_hit_moves_in_closed_form`).
    /// - `INSIDE` (B at (1/8, 1/8)–(3/8, 3/8)) lies inside A's first triangle, clear of the
    ///   diagonal (`x + z ≤ 6/8`): no edge of A meets an edge of B, the only hits are A's face
    ///   against B's vertices, which the chord repair does not see, and separation leaves no
    ///   end-pose key, so the zone stage alone decides the frame.
    fn sweep_past_static_patch(corner: (i64, i64)) -> (Cloth, Vec<Vec3Fix>) {
        let mut cloth = Cloth::new_grid(Vec3Fix::ZERO, Fix128::ONE, Fix128::ONE, 2, 2, Fix128::ONE);
        cloth.config.self_collision = true;
        cloth.config.self_collision_distance = Fix128::from_ratio(1, 100);
        cloth.edge_constraints.clear();
        cloth.bend_constraints.clear();
        let q = Fix128::from_ratio(1, 4);
        let (x0, z0) = corner;
        for (x, z) in [(x0, z0), (x0 + 2, z0), (x0, z0 + 2), (x0 + 2, z0 + 2)] {
            let p = Vec3Fix::new(Fix128::from_ratio(x, 8), q, Fix128::from_ratio(z, 8));
            cloth.positions.push(p);
            cloth.prev_positions.push(p);
            cloth.velocities.push(Vec3Fix::ZERO);
            cloth.inv_masses.push(Fix128::ONE);
        }
        cloth.triangles.push([4, 5, 6]);
        cloth.triangles.push([5, 7, 6]);
        cloth.inv_masses.fill(Fix128::ONE);
        let start = cloth.positions.clone();
        let rise = Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(3, 4), Fix128::ZERO);
        for (i, &s0) in start.iter().enumerate().take(4) {
            cloth.positions[i] = s0 + rise;
            cloth.velocities[i] = rise * Fix128::from_int(60);
        }
        (cloth, start)
    }

    /// The exact vertex–triangle predicate both premise counts rest on, against integer
    /// closed forms. Triangle `a = (0, 0, 0)`, `b = (4, 0, 0)`, `c = (0, 4, 0)` in z = 0, so
    /// `n = (b − a) × (c − a) = (0, 0, 16)` and the side of `x` is the sign of `16 · x_z`.
    /// Edge tests `((v − u) × (x − u)) · n`, worked by hand:
    /// - `(1, 1, ±1)`: ab 64, bc 128, ca 64, all > 0 → inside, side ±1;
    /// - `(1, 1, 0)`: the same edge values, side 0, inside;
    /// - `(2, 0, 1)` on edge ab: ab 0, bc 128, ca 128 → inside (≥ 0, not all 0), side +1;
    /// - `(0, 0, 1)` on vertex a: ab 0, bc 256, ca 0 → inside, side +1;
    /// - `(5, 5, 1)`: bc `(−4, 4, 0) × (1, 5, 1) · n = −384` → outside, side +1.
    ///
    /// A degenerate triangle `(0, 0, 0)`, `(4, 0, 0)`, `(8, 0, 0)` has `n = 0`: side 0 and
    /// every edge test 0, so not inside (the "not all zero" clause).
    #[test]
    fn the_exact_vertex_triangle_probe_matches_its_closed_forms() {
        use num_bigint::BigInt;
        let pt = |x: i64, y: i64, z: i64| [BigInt::from(x), BigInt::from(y), BigInt::from(z)];
        let (a, b, c) = (pt(0, 0, 0), pt(4, 0, 0), pt(0, 4, 0));
        let probe = |x: [BigInt; 3]| exact_vf_probe_scaled(&x, &a, &b, &c);
        assert_eq!(probe(pt(1, 1, 1)), (1, true), "interior, above");
        assert_eq!(probe(pt(1, 1, -1)), (-1, true), "interior, below");
        assert_eq!(probe(pt(1, 1, 0)), (0, true), "interior, in the plane");
        assert_eq!(probe(pt(2, 0, 1)), (1, true), "over edge ab");
        assert_eq!(probe(pt(0, 0, 1)), (1, true), "over vertex a");
        assert_eq!(probe(pt(5, 5, 1)), (1, false), "outside edge bc");
        let line = (pt(0, 0, 0), pt(4, 0, 0), pt(8, 0, 0));
        assert_eq!(
            exact_vf_probe_scaled(&pt(1, 1, 1), &line.0, &line.1, &line.2),
            (0, false),
            "a degenerate triangle has no inside"
        );
    }

    /// The sampled count refuses a crossing it cannot place: a lone vertex moves from
    /// `(3/8, 1/4, 3/8)` to `(5/8, −1/4, 5/8)` over the frame while the unit square A stays
    /// at y = 0. It meets the plane at `t = 1/2` at `(1/2, 0, 1/2)`, on A's diagonal
    /// `x + z = 1`, so the samples bracketing the crossing (`k = 31`, `x + z ≈ 0.992`, and
    /// `k = 33`, `x + z ≈ 1.008`; `k = 32` lies in the plane and is skipped) lie in different
    /// triangles. Against either triangle the side changes while "inside" does not hold at
    /// both brackets, and the count panics instead of guessing.
    #[test]
    #[should_panic(expected = "changes side near an edge")]
    fn the_sampled_count_refuses_a_crossing_on_an_edge() {
        let mut cloth = Cloth::new_grid(Vec3Fix::ZERO, Fix128::ONE, Fix128::ONE, 2, 2, Fix128::ONE);
        let from = Vec3Fix::new(
            Fix128::from_ratio(3, 8),
            Fix128::from_ratio(1, 4),
            Fix128::from_ratio(3, 8),
        );
        let to = Vec3Fix::new(
            Fix128::from_ratio(5, 8),
            -Fix128::from_ratio(1, 4),
            Fix128::from_ratio(5, 8),
        );
        cloth.positions.push(from);
        let mut start = cloth.positions.clone();
        start[4] = from;
        cloth.positions[4] = to;
        let _ = cloth.sampled_vf_crossings(&start, PREMISE_SAMPLES);
    }

    /// The vertex-chord count is blind to a triangle that sweeps past a vertex that stays
    /// put: B's vertices do not move (their chords are points) and A's vertices pass outside
    /// B, so no chord pierces a triangle, while A's triangles pass through all four of B's
    /// vertices. The sampled count sees the four crossings and the continuous test reports
    /// the pairs. This is why the test premises take the sampled count, not the chords.
    #[test]
    fn the_chord_count_misses_a_sheet_sweeping_past_static_vertices() {
        let (cloth, start) = sweep_past_static_patch(INSIDE);
        // B's corners: at least 1/8 from A's edges x = 0 and z = 0, ≈ 0.177 from its diagonal
        assert_clear_of_edges(&cloth, &start, 0.125);
        let (pairs, sampled, chords) = cloth.crossing_premise(&start);
        assert_eq!(chords, 0, "a chord saw the sweep: the case shows nothing");
        assert_eq!(sampled, 4, "each of B's four vertices is crossed once");
        assert!(pairs > 0, "the continuous test reports no pair");
    }

    /// The zone stage decides this scene; the swept repair cannot. With the zones off, the
    /// frame's self-contact stages (repair over the frame, separation) leave A on the far
    /// side of B: the repair looks at vertex chords, which do not see the sweep (see
    /// `the_chord_count_misses_a_sheet_sweeping_past_static_vertices`). With the zones on,
    /// nothing is left, counted over the path and on the end pose. Under the former rule
    /// (zones only from the end-pose keys, of which a whole pass-through has none) the zones
    /// do not fire and the crossing stays: the rule's tooth for item (b).
    #[test]
    fn a_sheet_swept_past_static_vertices_is_kept_on_its_side_by_the_zones() {
        let dt = Fix128::from_ratio(1, 60);
        let (mut off, start) = sweep_past_static_patch(INSIDE);
        // as in the_chord_count_misses_a_sheet_sweeping_past_static_vertices
        assert_clear_of_edges(&off, &start, 0.125);
        let ((), _) = with_zones(false, || off.resolve_self_contact_over_frame(&start, dt));
        let left = off.sampled_vf_crossings(&start, PREMISE_SAMPLES);
        assert!(
            left > 0,
            "the repair alone resolved the sweep: the scene does not test the zones"
        );
        let keys = off.self_contact_keys(&start);
        assert!(
            keys.new.is_empty() && keys.carried.is_empty(),
            "the frame leaves an end-pose key: a rule built on those keys could fire on it"
        );

        let (mut on, start) = sweep_past_static_patch(INSIDE);
        let ((), fired) = with_zones(true, || on.resolve_self_contact_over_frame(&start, dt));
        assert!(!fired.is_empty(), "the zone stage did not fire");
        assert_nothing_left(&on, &start);
    }

    /// A square patch of four particles (two triangles) at height `y`, corners `(x0, z0)` and
    /// `(x1, z1)` in eighths of a metre, at rest, with inverse masses `inv`; returns the index
    /// of its first particle.
    fn push_patch(cloth: &mut Cloth, y: Fix128, corners: [i64; 4], inv: [Fix128; 4]) -> usize {
        let [x0, z0, x1, z1] = corners;
        let base = cloth.positions.len();
        for ((x, z), w) in [(x0, z0), (x1, z0), (x0, z1), (x1, z1)]
            .into_iter()
            .zip(inv)
        {
            let p = Vec3Fix::new(Fix128::from_ratio(x, 8), y, Fix128::from_ratio(z, 8));
            cloth.positions.push(p);
            cloth.prev_positions.push(p);
            cloth.velocities.push(Vec3Fix::ZERO);
            cloth.inv_masses.push(w);
        }
        cloth.triangles.push([base, base + 1, base + 2]);
        cloth.triangles.push([base + 1, base + 3, base + 2]);
        base
    }

    /// The two-patch scene of the closed-form test, built from `push_patch`: patch A (1 kg
    /// each) at y = 0 with corners `a`, patch B (inverse masses `inv_b`) a quarter above with
    /// corners `b`, B moved down by 1/2 over the frame at −32 m/s.
    fn drive_patches(cloth: &mut Cloth, a: [i64; 4], b: [i64; 4], inv_b: [Fix128; 4]) {
        push_patch(cloth, Fix128::ZERO, a, [Fix128::ONE; 4]);
        let first_b = push_patch(cloth, Fix128::from_ratio(1, 4), b, inv_b);
        for i in first_b..first_b + 4 {
            cloth.positions[i].y = Fix128::from_ratio(-1, 4);
            cloth.velocities[i] = Vec3Fix::new(Fix128::ZERO, Fix128::from_int(-32), Fix128::ZERO);
        }
    }

    fn empty_cloth() -> Cloth {
        let mut cloth = Cloth::new_grid(Vec3Fix::ZERO, Fix128::ONE, Fix128::ONE, 2, 2, Fix128::ONE);
        cloth.positions.clear();
        cloth.prev_positions.clear();
        cloth.velocities.clear();
        cloth.inv_masses.clear();
        cloth.triangles.clear();
        cloth.config.self_collision = true;
        cloth
    }

    fn quarter_kg() -> [Fix128; 4] {
        [
            Fix128::from_ratio(1, 4),
            Fix128::from_ratio(1, 4),
            Fix128::from_ratio(1, 2),
            Fix128::from_ratio(1, 2),
        ]
    }

    /// Two collisions 4 m apart in one frame are two zones, each moved by its own
    /// mass-weighted mean. Zone 1 is the closed-form scene (A 4 × 1 kg, B 4, 4, 2, 2 kg):
    /// `d = −3/8`, `v = −24` m/s. Zone 2 has every particle at 1 kg: `d = 4·(−1/2)/8 = −1/4`,
    /// `v = 4·(−32)/8 = −16` m/s. One zone over all sixteen would move everything by
    /// `(12 + 4)·(−1/2)/24 = −1/3`, a different answer for both.
    #[test]
    fn two_separate_collisions_are_two_zones_each_with_its_own_closed_form() {
        let mut cloth = empty_cloth();
        drive_patches(&mut cloth, [0, 0, 8, 8], [1, 3, 3, 6], quarter_kg());
        drive_patches(&mut cloth, [32, 0, 40, 8], [33, 3, 35, 6], [Fix128::ONE; 4]);
        let mut start = cloth.positions.clone();
        for (i, p) in start.iter_mut().enumerate() {
            if (4..8).contains(&i) || i >= 12 {
                p.y = Fix128::from_ratio(1, 4);
            }
        }
        let (pairs, sampled, chords) = cloth.crossing_premise(&start);
        assert!(
            pairs > 0 && sampled > 0,
            "the patches must cross (pairs {pairs}, sampled {sampled}, chords {chords})"
        );
        // B's corners lie at least 1/8 from A's edges x = 0 and z = 0 and at x + z ∈
        // {4/8 .. 9/8} \ {1}, at least (1/8)/√2 ≈ 0.088 from A's diagonal x + z = 1
        assert_clear_of_edges(&cloth, &start, 0.088);

        let (_, fired) = with_zones(true, || {
            let _ = cloth.resolve_impact_zones(&start);
        });

        assert_eq!(fired.len(), 1);
        assert_eq!(
            fired[0].max_zone, 8,
            "two zones of eight, not one of sixteen"
        );
        let y =
            |r: (i64, i64)| Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(r.0, r.1), Fix128::ZERO);
        for (i, &s0) in start.iter().enumerate() {
            let (d, v) = if i < 8 {
                (y((-3, 8)), y((-24, 1)))
            } else {
                (y((-1, 4)), y((-16, 1)))
            };
            assert_eq!(cloth.positions[i], s0 + d, "particle {i} position");
            assert_eq!(cloth.velocities[i], v, "particle {i} velocity");
        }
        assert_nothing_left(&cloth, &start);
    }

    /// A zone with a pinned member is frozen: the free members end at their start, at rest,
    /// the pinned one is untouched, and the zone is reported with its seven free particles.
    #[test]
    fn a_zone_with_a_pinned_member_is_frozen_and_counts_its_free_particles() {
        let mut cloth = empty_cloth();
        drive_patches(&mut cloth, [0, 0, 8, 8], [1, 3, 3, 6], quarter_kg());
        cloth.inv_masses[0] = Fix128::ZERO;
        let mut start = cloth.positions.clone();
        for p in start.iter_mut().skip(4) {
            p.y = Fix128::from_ratio(1, 4);
        }
        let (pairs, sampled, chords) = cloth.crossing_premise(&start);
        assert!(
            pairs > 0 && sampled > 0,
            "the patches must cross (pairs {pairs}, sampled {sampled}, chords {chords})"
        );
        // B's corners lie at least 1/8 from A's edges x = 0 and z = 0 and at x + z ∈
        // {4/8 .. 9/8} \ {1}, at least (1/8)/√2 ≈ 0.088 from A's diagonal x + z = 1
        assert_clear_of_edges(&cloth, &start, 0.088);

        let (_, fired) = with_zones(true, || {
            let _ = cloth.resolve_impact_zones(&start);
        });

        assert_eq!(fired.len(), 1);
        assert_eq!(fired[0].max_zone, 7, "the pinned particle is not counted");
        assert_eq!(fired[0].after.0, 0.0, "a frozen zone ends at rest");
        for (i, &s0) in start.iter().enumerate() {
            assert_eq!(cloth.positions[i], s0, "particle {i} position");
            assert_eq!(cloth.velocities[i], Vec3Fix::ZERO, "particle {i} velocity");
        }
    }

    fn v3(x: (i64, i64), y: (i64, i64), z: (i64, i64)) -> Vec3Fix {
        Vec3Fix::new(
            Fix128::from_ratio(x.0, x.1),
            Fix128::from_ratio(y.0, y.1),
            Fix128::from_ratio(z.0, z.1),
        )
    }

    /// `padded_bounds` takes each axis's minimum and maximum from whichever point holds it
    /// (here a different point for every one of the six) and moves every side out by `pad`.
    #[test]
    fn padded_bounds_take_each_axis_from_its_own_point() {
        let pts = [
            v3((0, 1), (5, 1), (-1, 1)),
            v3((3, 1), (-2, 1), (4, 1)),
            v3((-4, 1), (1, 1), (2, 1)),
        ];
        let (lo, hi) = padded_bounds(&pts, Fix128::from_ratio(1, 4));
        assert_eq!(lo, v3((-17, 4), (-9, 4), (-5, 4)));
        assert_eq!(hi, v3((13, 4), (21, 4), (17, 4)));
        // one point, no pad: the point itself on both sides
        assert_eq!(padded_bounds(&pts[1..2], Fix128::ZERO), (pts[1], pts[1]));
    }

    /// Closed boxes: a unit box moved by exactly its width along one axis touches the
    /// original (not disjoint), moved by 9/8 it is strictly apart (disjoint), on each of the
    /// six sides separately, so every side of the test decides on its own.
    #[test]
    fn boxes_disjoint_only_when_strictly_apart_on_an_axis() {
        let unit = (Vec3Fix::ZERO, v3((1, 1), (1, 1), (1, 1)));
        assert!(!boxes_disjoint(unit, unit));
        for axis in 0..3 {
            for (num, apart) in [(8, false), (9, true), (-8, false), (-9, true)] {
                let d = Fix128::from_ratio(num, 8);
                let shift = match axis {
                    0 => Vec3Fix::new(d, Fix128::ZERO, Fix128::ZERO),
                    1 => Vec3Fix::new(Fix128::ZERO, d, Fix128::ZERO),
                    _ => Vec3Fix::new(Fix128::ZERO, Fix128::ZERO, d),
                };
                let moved = (unit.0 + shift, unit.1 + shift);
                assert_eq!(
                    boxes_disjoint(unit, moved),
                    apart,
                    "axis {axis}, shift {num}/8"
                );
                assert_eq!(
                    boxes_disjoint(moved, unit),
                    apart,
                    "axis {axis}, shift {num}/8, swapped"
                );
            }
        }
    }

    /// One vertex chord through one triangle, everything else out of reach: the scene of the
    /// closed-form projection tests. Triangle (0) `a = (0, ½, 0)`, (1) `b = (0, ½, 1)`,
    /// (2) `c = (1, ½, 0)` at the end of the frame (wound so `(b − a) × (c − a)` is `+y`),
    /// inverse masses `inv`; the free vertex (3) with inverse mass 2. Thickness 1/16.
    fn chord_scene(
        tri_start_y: Fix128,
        inv: [Fix128; 3],
        p0: Vec3Fix,
        p1: Vec3Fix,
    ) -> (Cloth, Vec<Vec3Fix>) {
        let mut cloth = empty_cloth();
        cloth.config.self_collision_distance = Fix128::from_ratio(1, 16);
        let half = Fix128::from_ratio(1, 2);
        let corners = [(0, 0), (0, 1), (1, 0)];
        let mut start = Vec::new();
        for (k, (x, z)) in corners.into_iter().enumerate() {
            let end = Vec3Fix::new(Fix128::from_int(x), half, Fix128::from_int(z));
            start.push(Vec3Fix::new(end.x, tri_start_y, end.z));
            cloth.positions.push(end);
            cloth.prev_positions.push(end);
            cloth.velocities.push(Vec3Fix::ZERO);
            cloth.inv_masses.push(inv[k]);
        }
        cloth.triangles.push([0, 1, 2]);
        start.push(p0);
        cloth.positions.push(p1);
        cloth.prev_positions.push(p1);
        cloth.velocities.push(Vec3Fix::ZERO);
        cloth.inv_masses.push(Fix128::from_int(2));
        (cloth, start)
    }

    /// The projection of `chord_scene` in closed form: the entry point `e` has barycentric
    /// weights `w`, the constraint is `n·(p − Σ wₖxₖ) − h ≥ 0` with `n` the face normal turned
    /// toward the side the chord started on, so (PBD, one pass, linear constraint) with
    /// `C = n·(p₁ − e) − h` and `D = w_p + Σ wₖ² inv_k` the vertex moves by `−n·w_p·C/D` and
    /// corner `k` by `n·inv_k·wₖ·C/D`; velocities change by displacement / dt. Returns
    /// `(dy_vertex, [dy_corner; 3])` along y (the normal is ±y, nothing moves in x or z).
    fn closed_form_dy(n_y: f64, c_val: f64, w: [f64; 3], inv: [f64; 3]) -> (f64, [f64; 3]) {
        let d = 2.0 + (0..3).map(|k| inv[k] * w[k] * w[k]).sum::<f64>();
        let s = c_val / d;
        (-n_y * 2.0 * s, [0, 1, 2].map(|k| n_y * inv[k] * w[k] * s))
    }

    fn assert_moved_by(cloth: &Cloth, start_end: &[Vec3Fix], dy: (f64, [f64; 3]), dt_inv: f64) {
        let expect = [dy.1[0], dy.1[1], dy.1[2], dy.0];
        for (i, &e) in expect.iter().enumerate() {
            let (p, was) = (cloth.positions[i], start_end[i]);
            assert_eq!(
                (p.x, p.z),
                (was.x, was.z),
                "particle {i} moved off the normal"
            );
            let got = (p.y - was.y).to_f64();
            assert!(
                (got - e).abs() < 1e-12,
                "particle {i}: dy {got}, closed form {e}"
            );
            let v = cloth.velocities[i];
            assert_eq!((v.x, v.z), (Fix128::ZERO, Fix128::ZERO), "particle {i}");
            let vy = v.y.to_f64();
            assert!(
                (vy - e * dt_inv).abs() < 1e-9,
                "particle {i}: vy {vy}, closed form {}",
                e * dt_inv
            );
        }
    }

    /// An oblique chord through a moving, unequally weighted triangle, starting on the
    /// triangle's `−face` side: the vertex goes from `(1/8, 1/4, 1/8)` to `(3/8, 3/4, 1/4)`
    /// and the triangle falls from y = 5/8 to 1/2. The chord crosses y = ½ at t = ½, at
    /// `e = (1/4, ½, 3/16)`, weights `(9/16, 3/16, 1/4)`; the start is below, so `n = −y` and
    /// `C = −(3/4 − ½) − 1/16 = −5/16`. One pass corrects it (the constraint is linear in
    /// the positions) and the second finds nothing, so the repair passes give the closed form
    /// (`closed_form_dy`); the frame then separates the pair to the thickness, which the
    /// frame-level tests check.
    #[test]
    fn an_oblique_chord_through_a_weighted_triangle_is_projected_in_closed_form() {
        let inv = [
            Fix128::ONE,
            Fix128::from_ratio(1, 2),
            Fix128::from_ratio(1, 4),
        ];
        let (mut cloth, start) = chord_scene(
            Fix128::from_ratio(5, 8),
            inv,
            v3((1, 8), (1, 4), (1, 8)),
            v3((3, 8), (3, 4), (1, 4)),
        );
        let end = cloth.positions.clone();
        let _ = cloth.repair_frame_crossings(&start, Fix128::from_ratio(1, 8));
        let dy = closed_form_dy(
            -1.0,
            -5.0 / 16.0,
            [9.0 / 16.0, 3.0 / 16.0, 0.25],
            [1.0, 0.5, 0.25],
        );
        assert_moved_by(&cloth, &end, dy, 8.0);
    }

    /// The chord starts exactly on the plane of a resting triangle and ends 1/4 below it:
    /// `n · (p₀ − e) = 0`, and the tie goes to the face normal (`+y`), so the vertex is
    /// projected to the face side, `C = (1/4 − ½) − 1/16 = −5/16` at `e = (1/4, ½, 3/16)`. A
    /// tie read the other way would find the end already clear (`C = 3/16 ≥ 0`).
    #[test]
    fn a_chord_from_the_plane_is_projected_to_the_face_side() {
        let inv = [
            Fix128::ONE,
            Fix128::from_ratio(1, 2),
            Fix128::from_ratio(1, 4),
        ];
        let (mut cloth, start) = chord_scene(
            Fix128::from_ratio(1, 2),
            inv,
            v3((1, 4), (1, 2), (3, 16)),
            v3((1, 4), (1, 4), (3, 16)),
        );
        let end = cloth.positions.clone();
        let _ = cloth.repair_frame_crossings(&start, Fix128::from_ratio(1, 8));
        let dy = closed_form_dy(
            1.0,
            -5.0 / 16.0,
            [9.0 / 16.0, 3.0 / 16.0, 0.25],
            [1.0, 0.5, 0.25],
        );
        assert_moved_by(&cloth, &end, dy, 8.0);
    }

    /// A pinned corner (inverse mass 0) hit by the chord of the oblique test does not move and
    /// keeps zero velocity: its share of the correction is scaled by its own inverse mass, so
    /// it is exactly zero, and the other two corners and the vertex take the closed form with
    /// `inv = (0, ½, ¼)`.
    #[test]
    fn a_pinned_corner_hit_by_a_chord_stays_put() {
        let inv = [
            Fix128::ZERO,
            Fix128::from_ratio(1, 2),
            Fix128::from_ratio(1, 4),
        ];
        let (mut cloth, start) = chord_scene(
            Fix128::from_ratio(1, 2),
            inv,
            v3((1, 8), (1, 4), (1, 8)),
            v3((3, 8), (3, 4), (1, 4)),
        );
        let end = cloth.positions.clone();
        cloth.resolve_self_contact_over_frame(&start, Fix128::from_ratio(1, 8));
        assert_eq!(cloth.positions[0], end[0]);
        assert_eq!(cloth.velocities[0], Vec3Fix::ZERO);
        let dy = closed_form_dy(
            -1.0,
            -5.0 / 16.0,
            [9.0 / 16.0, 3.0 / 16.0, 0.25],
            [0.0, 0.5, 0.25],
        );
        assert_moved_by(&cloth, &end, dy, 8.0);
    }

    /// `edge_pair_frame_contact` on edge `a` from `(−1, 0, 0)` to `(1, 0, 0)` at rest and an
    /// edge `b` along z (`z ∈ [z0, z0 + 2]` at x = 0) falling from `y = y0` to `y0 − 2·y_drop`.
    fn falling_cross(
        y0: Fix128,
        drop: Fix128,
        z0: Fix128,
        thickness: Fix128,
    ) -> Option<FrameEdgeContact> {
        let at = |y: Fix128, z: Fix128| Vec3Fix::new(Fix128::ZERO, y, z);
        let a0 = Vec3Fix::new(Fix128::from_int(-1), Fix128::ZERO, Fix128::ZERO);
        let a1 = Vec3Fix::new(Fix128::ONE, Fix128::ZERO, Fix128::ZERO);
        let y1 = y0 - drop - drop;
        let z1 = z0 + Fix128::from_int(2);
        edge_pair_frame_contact(
            (a0, a0),
            (a1, a1),
            (at(y0, z0), at(y1, z0)),
            (at(y0, z1), at(y1, z1)),
            thickness,
        )
    }

    /// The meeting test is `|a − b|² < h²` at the sampled instant. `b` falls from `y = Y` to
    /// `−Y`, coplanar with `a` at t = ½; the sampled instant is the midpoint of a `2⁻¹²`
    /// bracket next to it, `2⁻¹³` away, where `|a − b| = 2Y · 2⁻¹³ = Y / 4096`. With
    /// h = 1/16: Y = 1 meets (and the contact reads its normal off the start, `−y`, and
    /// ends `Y` through: gap −1 at s = t = ½); Y = 256 is exactly h apart, which is not
    /// `< h`; Y = 512 is 1/8 apart (`1/64` against `h² = 1/256`, not against `2h = 1/8` or
    /// `h/h = 1`).
    #[test]
    fn edge_pairs_meet_only_strictly_inside_the_thickness() {
        let h = Fix128::from_ratio(1, 16);
        let minus_one = Fix128::from_int(-1);
        let met =
            falling_cross(Fix128::ONE, Fix128::ONE, minus_one, h).expect("passes 1/4096 apart");
        assert_eq!(
            (met.s, met.t),
            (Fix128::from_ratio(1, 2), Fix128::from_ratio(1, 2))
        );
        assert_eq!(
            met.normal,
            Vec3Fix::new(Fix128::ZERO, minus_one, Fix128::ZERO)
        );
        assert_eq!(met.gap, minus_one);
        for y in [256, 512] {
            let y = Fix128::from_int(y);
            assert!(falling_cross(y, y, minus_one, h).is_none(), "Y = {y:?}");
        }
    }

    /// Two edges crossing at the start of the frame have no start difference to read a normal
    /// from; the contact falls back to their common perpendicular `(2, 0, 0) × (0, 0, 2)`,
    /// i.e. `−y`. `b` ends 1 below `a`, so `a − b = (0, 1, 0)` and the gap is `−1`: the pair
    /// ends crossed, as a tunnelled pair must read.
    #[test]
    fn edges_touching_at_the_start_separate_along_their_common_perpendicular() {
        let half = Fix128::from_ratio(1, 2);
        let met = falling_cross(
            Fix128::ZERO,
            half,
            Fix128::from_int(-1),
            Fix128::from_ratio(1, 16),
        )
        .expect("they meet at the start");
        assert_eq!(
            met.normal,
            Vec3Fix::new(Fix128::ZERO, Fix128::from_int(-1), Fix128::ZERO)
        );
        assert_eq!(met.gap, Fix128::from_int(-1));
    }

    /// An edge whose end touches the other edge's interior is an endpoint contact, not this
    /// stage's: `b` spans z ∈ [0, 2], so its closest point to `a` is its end (t = 0) while
    /// `a`'s is interior; one interior parameter is not enough.
    #[test]
    fn an_endpoint_contact_is_not_an_edge_pair_contact() {
        let h = Fix128::from_ratio(1, 16);
        assert!(falling_cross(Fix128::ONE, Fix128::ONE, Fix128::ZERO, h).is_none());
        // the same fall with b centred on a is a contact: the scene does reach the test
        assert!(falling_cross(Fix128::ONE, Fix128::ONE, Fix128::from_int(-1), h).is_some());
    }

    /// `zone_probe::energy_and_momentum` on one 2 kg particle at `x = (4, 5, 6)` with
    /// `v = (1, 2, 3)`, beside a pinned one (skipped though it moves): `KE = ½·2·14 = 14`,
    /// `L = m x × v = 2·(3, −6, 3) = (6, −12, 6)`.
    #[test]
    fn energy_and_momentum_is_the_closed_form_over_free_particles() {
        let mut cloth = empty_cloth();
        let int = |x: i64, y: i64, z: i64| {
            Vec3Fix::new(
                Fix128::from_int(x),
                Fix128::from_int(y),
                Fix128::from_int(z),
            )
        };
        for (x, v, w) in [
            (int(4, 5, 6), int(1, 2, 3), Fix128::from_ratio(1, 2)),
            (int(7, -1, 2), int(3, 1, -2), Fix128::ZERO),
        ] {
            cloth.positions.push(x);
            cloth.prev_positions.push(x);
            cloth.velocities.push(v);
            cloth.inv_masses.push(w);
        }
        assert_eq!(
            zone_probe::energy_and_momentum(&cloth),
            (14.0, [6.0, -12.0, 6.0])
        );
    }

    /// A zone that holds a frozen particle is frozen as a whole, also when a later round
    /// merges a new pair into it (rev 18, Z4 CHANGE 1). Patch A (pinned corner 0) lies at
    /// y = 0; patch B falls from 1/4 to −1/4 through it; a loose particle C (no triangle)
    /// falls from 1/2 to 1/8 above B's middle. Over the frame C stays above B (their gap is
    /// `1/4 + t/8`) and above A, so round 1's pairs are A–B only: their zone holds the pinned
    /// corner and freezes, B goes back to y = 1/4. Round 2 sees C's fall through the frozen
    /// B: C joins the frozen zone and is frozen with it, never translated. Round 3 meets no
    /// moving pair (a pair that does not move is not a hit) and the stage ends. Every free
    /// particle ends on its frame-start value bit for bit and at rest; the zone is A's three
    /// free corners, B's four and C: eight.
    #[test]
    fn a_vertex_that_meets_a_frozen_zone_in_a_later_round_is_frozen_with_it() {
        let mut cloth = empty_cloth();
        push_patch(&mut cloth, Fix128::ZERO, [0, 0, 8, 8], [Fix128::ONE; 4]);
        let b = push_patch(
            &mut cloth,
            Fix128::from_ratio(1, 4),
            [2, 2, 5, 5],
            [Fix128::ONE; 4],
        );
        cloth.inv_masses[0] = Fix128::ZERO;
        let c = cloth.positions.len();
        let pc = Vec3Fix::new(
            Fix128::from_ratio(7, 16),
            Fix128::from_ratio(1, 2),
            Fix128::from_ratio(7, 16),
        );
        cloth.positions.push(pc);
        cloth.prev_positions.push(pc);
        cloth.velocities.push(Vec3Fix::ZERO);
        cloth.inv_masses.push(Fix128::ONE);
        let start = cloth.positions.clone();
        for i in b..b + 4 {
            cloth.positions[i].y = Fix128::from_ratio(-1, 4);
            cloth.velocities[i] = Vec3Fix::new(Fix128::ZERO, Fix128::from_int(-30), Fix128::ZERO);
        }
        cloth.positions[c].y = Fix128::from_ratio(1, 8);
        cloth.velocities[c] = Vec3Fix::new(Fix128::ZERO, Fix128::from_int(-22), Fix128::ZERO);
        let first = cloth.zone_pairs(&start);
        assert!(!first.is_empty(), "A and B must meet in round 1");
        assert!(
            first.iter().all(|set| !set.contains(&c)),
            "C must not be a pair in round 1: {first:?}"
        );

        let (_, fired) = with_zones(true, || {
            let _ = cloth.resolve_impact_zones(&start);
        });

        assert_eq!(fired.len(), 1);
        assert_eq!(
            fired[0].max_zone, 8,
            "A's three free corners, B's four and C"
        );
        for (i, &s0) in start.iter().enumerate() {
            // bit for bit: the freeze copies the frame-start value (rev 18, Z4 CHANGE 2)
            assert!(
                cloth.positions[i].x.hi == s0.x.hi
                    && cloth.positions[i].x.lo == s0.x.lo
                    && cloth.positions[i].y.hi == s0.y.hi
                    && cloth.positions[i].y.lo == s0.y.lo
                    && cloth.positions[i].z.hi == s0.z.hi
                    && cloth.positions[i].z.lo == s0.z.lo,
                "particle {i} is not on its frame-start bits"
            );
            assert_eq!(
                cloth.velocities[i],
                Vec3Fix::ZERO,
                "particle {i} is not at rest"
            );
        }
        assert!(cloth.zone_pairs(&start).is_empty());
        assert_eq!(zone_probe::take_stalls(), 0);
    }

    /// The re-separation after the zones fired: the proximity passes push apart two patches
    /// left 1/128 apart (under the 0.02 thickness), and each free particle's velocity changes
    /// by its displacement times `1/dt` (`dt = 1/64`, so the product is exact); a pinned
    /// particle neither moves nor changes velocity.
    #[test]
    fn separation_after_the_zones_turns_each_displacement_into_velocity() {
        let mut cloth = empty_cloth();
        push_patch(&mut cloth, Fix128::ZERO, [0, 0, 8, 8], [Fix128::ONE; 4]);
        push_patch(
            &mut cloth,
            Fix128::from_ratio(1, 128),
            [2, 2, 5, 5],
            [Fix128::ONE; 4],
        );
        cloth.inv_masses[0] = Fix128::ZERO;
        let v0 = Vec3Fix::new(
            Fix128::from_ratio(1, 8),
            Fix128::from_ratio(-2, 8),
            Fix128::from_ratio(3, 8),
        );
        cloth.velocities.fill(v0);
        let (x_before, v_before) = (cloth.positions.clone(), cloth.velocities.clone());
        let inv_dt = Fix128::from_int(64);

        cloth.separate_contacts(cloth.config.self_collision_distance, inv_dt);

        let moved = (1..x_before.len())
            .filter(|&i| cloth.positions[i] != x_before[i])
            .count();
        assert!(
            moved > 0,
            "the passes moved nothing: the case tests nothing"
        );
        assert_eq!(cloth.positions[0], x_before[0], "the pinned particle moved");
        assert_eq!(
            cloth.velocities[0], v_before[0],
            "the pinned particle's velocity changed"
        );
        for i in 1..x_before.len() {
            let dx = cloth.positions[i] - x_before[i];
            assert_eq!(
                cloth.velocities[i],
                v_before[i] + Vec3Fix::new(dx.x * inv_dt, dx.y * inv_dt, dx.z * inv_dt),
                "particle {i}"
            );
        }
    }

    /// An edge pair that meets and ends exactly touching (gap 0, both edges' closest points
    /// interior) has not crossed: it is not an offender, and its meeting is a zone pair. Edge a lies
    /// along x at z = 1/2, y = 0; edge b along z at x = 1/2 moves down from y = 1/4.
    #[test]
    fn an_edge_pair_that_ends_exactly_touching_is_not_an_offender() {
        let build = |end_y: Fix128| {
            let mut cloth = empty_cloth();
            let h = Fix128::from_ratio(1, 2);
            let pts = [
                Vec3Fix::new(Fix128::ZERO, Fix128::ZERO, h),
                Vec3Fix::new(Fix128::ONE, Fix128::ZERO, h),
                Vec3Fix::new(h, Fix128::ZERO, Fix128::from_ratio(1, 4)),
                Vec3Fix::new(h, Fix128::from_ratio(1, 4), Fix128::ZERO),
                Vec3Fix::new(h, Fix128::from_ratio(1, 4), Fix128::ONE),
                Vec3Fix::new(Fix128::ONE, Fix128::from_ratio(1, 4), Fix128::ONE),
            ];
            for p in pts {
                cloth.positions.push(p);
                cloth.prev_positions.push(p);
                cloth.velocities.push(Vec3Fix::ZERO);
                cloth.inv_masses.push(Fix128::ONE);
            }
            cloth.triangles.push([0, 1, 2]);
            cloth.triangles.push([3, 4, 5]);
            let start = cloth.positions.clone();
            for i in 3..6 {
                cloth.positions[i].y = end_y;
            }
            (cloth, start)
        };

        let (touching, start) = build(Fix128::ZERO);
        let contact = edge_pair_frame_contact(
            (start[0], touching.positions[0]),
            (start[1], touching.positions[1]),
            (start[3], touching.positions[3]),
            (start[4], touching.positions[4]),
            touching.config.self_collision_distance,
        )
        .expect("the edges meet inside the frame");
        assert_eq!(contact.gap, Fix128::ZERO, "the pair ends exactly touching");
        assert!(touching.self_contact_offenders(&start).is_empty());
        // the meeting is an impending collision of the trajectory: a zone pair (Harmon's rule)
        assert!(!touching.zone_pairs(&start).is_empty());

        // One 1/64 further the edges have passed over each other, but the two triangles lie
        // in parallel planes (y = 0 and y = −1/64) and do not intersect: the end pose holds no
        // intersection segment, so no offender either (the count is of end-pose keys). The
        // pass is still a zone pair.
        let (crossed, start) = build(Fix128::from_ratio(-1, 64));
        assert!(crossed.self_contact_offenders(&start).is_empty());
        assert!(!crossed.zone_pairs(&start).is_empty());
    }

    /// The zones' stop on a round that does nothing is never taken: such a round would need
    /// an offender whose four vertices all sit in frozen zones or are pinned, i.e. at their
    /// frame-start positions, and a configuration that does not move over the frame has no
    /// offender, crossed or not (a vertex's chord is a point, an edge pair's end gap is
    /// measured along its own start separation). Checked on the crumple without
    /// self-contact, whose surface ends crossed: every frame's end, taken as its own start,
    /// has no offender, while some frames have offenders against the frame before.
    #[test]
    fn a_configuration_that_does_not_move_has_no_offender_even_when_crossed() {
        let ((frames, _), _) = with_zones(false, || crumple_with(120, false));
        let mut cloth = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::from_int(8),
            Fix128::from_int(8),
            9,
            9,
            Fix128::from_ratio(1, 100),
        );
        cloth.config.self_collision_distance = Fix128::from_ratio(5, 100);
        let mut crossed = 0usize;
        for k in 1..frames.len() {
            cloth.positions.clone_from(&frames[k].0);
            crossed += usize::from(!cloth.self_contact_offenders(&frames[k - 1].0).is_empty());
            assert!(
                cloth.self_contact_offenders(&frames[k].0).is_empty(),
                "frame {k}: a configuration that does not move has an offender"
            );
            // rev 18 Z4: a configuration that does not move has no zone pair either, crossed
            // or not, so a round whose pairs all sit in frozen zones forms none
            assert!(
                cloth.zone_pairs(&frames[k].0).is_empty(),
                "frame {k}: a configuration that does not move has a zone pair"
            );
        }
        assert!(
            crossed > 0,
            "no frame of the crumple crosses: the case tests nothing"
        );
    }

    /// Two parallel triangles 1/64 apart: `0 1 2` at `y = 0` and `3 4 5` above it, every
    /// particle pinned. Edge `0-1` and edge `3-4` (and vertex 3 over triangle 0) are inside
    /// every margin used below, so whether they are paired depends only on pinning.
    /// A frame that starts crossed among pinned particles is a stall: a pinned vertex the
    /// caller drives through a pinned triangle is an offender in every round (pinned
    /// particles keep their driven positions), so after the round that merges and freezes
    /// the zone no round can act. The loop stops there instead of re-running: one stall is
    /// recorded, the free member of the frozen zone ends at its frame start and at rest, and
    /// the pinned particles keep their positions
    #[test]
    fn a_frame_started_crossed_among_pinned_particles_stops_on_the_stalled_round() {
        let tri = [
            v3((0, 1), (0, 1), (0, 1)),
            v3((1, 1), (0, 1), (0, 1)),
            v3((0, 1), (0, 1), (1, 1)),
        ];
        let mut positions = tri.to_vec();
        positions.push(v3((1, 4), (-1, 8), (1, 4)));
        positions.push(v3((3, 1), (1, 8), (3, 1)));
        positions.push(v3((3, 1), (1, 8), (4, 1)));
        let mut cloth = Cloth::from_mesh(positions, vec![[0, 1, 2], [3, 4, 5]], Fix128::ZERO);
        // particle 4 is free (2 kg); the others stay pinned
        cloth.inv_masses[4] = Fix128::from_ratio(1, 2);
        let mut start = cloth.positions.clone();
        start[3].y = Fix128::from_ratio(1, 8);
        start[4].y = Fix128::from_ratio(1, 4);
        cloth.velocities[4] = v3((0, 1), (-3, 1), (0, 1));
        let driven = cloth.positions.clone();
        // the pinned vertex 3 is driven through the pinned triangle: the free particle 4 is
        // in a hit pair with them, so the zones see the frame (rev 17 Z1)
        assert!(!cloth.zone_pairs(&start).is_empty());

        let ((stalls, stall), fired) = with_zones(true, || {
            let r = cloth.resolve_impact_zones(&start);
            (zone_probe::take_stalls(), r)
        });
        // the named result: the round count, the zones (members ascending, every member of
        // every pair left in exactly one zone) and the pairs, recounted after the call
        let Err(SelfContactError::ZoneStall {
            zones,
            rounds,
            pairs,
        }) = stall
        else {
            panic!("the stalled call returns no named stall: {stall:?}");
        };
        assert_eq!(
            rounds, 2,
            "one round merges and freezes, the next does nothing"
        );
        assert_eq!(pairs, cloth.zone_pairs(&start), "the pairs still hitting");
        assert!(!pairs.is_empty());
        let mut seen = Vec::new();
        for z in &zones {
            assert!(
                z.windows(2).all(|w| w[0] < w[1]),
                "members ascending: {z:?}"
            );
            seen.extend_from_slice(z);
        }
        assert!(
            zones.windows(2).all(|w| w[0][0] < w[1][0]),
            "zones by smallest member"
        );
        let total = seen.len();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), total, "a particle in two zones: {zones:?}");
        for q in &pairs {
            assert!(
                q.iter().all(|v| seen.contains(v)),
                "pair {q:?} outside the zones"
            );
        }

        assert_eq!(
            stalls, 1,
            "the loop stops on the first round that does nothing"
        );
        assert!(fired.is_empty(), "a stalled call reports no resolved zone");
        assert!(
            !cloth.zone_pairs(&start).is_empty(),
            "the driven pinned vertex still moves, so its pair is still a hit"
        );
        assert_eq!(
            cloth.positions[4], start[4],
            "the free member ends at its frame start"
        );
        assert_eq!(
            cloth.velocities[4],
            Vec3Fix::ZERO,
            "the free member ends at rest"
        );
        for i in [0usize, 1, 2, 3, 5] {
            assert_eq!(
                cloth.positions[i], driven[i],
                "pinned particle {i} keeps its position"
            );
        }
    }

    /// The step keeps the stall: the frame pass of the scene above records it as the last
    /// self-contact error and counts it in the stats; the next step clears the error (the
    /// count stays, it is since the cloth was made).
    #[test]
    fn a_stalled_frame_is_named_on_the_cloth_and_cleared_by_the_next_step() {
        let tri = [
            v3((0, 1), (0, 1), (0, 1)),
            v3((1, 1), (0, 1), (0, 1)),
            v3((0, 1), (0, 1), (1, 1)),
        ];
        let mut positions = tri.to_vec();
        positions.push(v3((1, 4), (-1, 8), (1, 4)));
        positions.push(v3((3, 1), (1, 8), (3, 1)));
        positions.push(v3((3, 1), (1, 8), (4, 1)));
        let mut cloth = Cloth::from_mesh(positions, vec![[0, 1, 2], [3, 4, 5]], Fix128::ZERO);
        cloth.inv_masses[4] = Fix128::from_ratio(1, 2);
        let mut start = cloth.positions.clone();
        start[3].y = Fix128::from_ratio(1, 8);
        start[4].y = Fix128::from_ratio(1, 4);
        assert_eq!(cloth.last_self_contact_error(), None);
        assert_eq!(cloth.self_contact_stats().zone_stalls, 0);
        cloth.resolve_self_contact_over_frame(&start, Fix128::from_ratio(1, 60));
        let stalls = cloth.self_contact_stats().zone_stalls;
        assert!(stalls >= 1, "the stall is counted");
        assert!(
            matches!(
                cloth.last_self_contact_error(),
                Some(SelfContactError::ZoneStall { .. })
            ),
            "the stall is kept on the cloth"
        );
        cloth.config.self_collision = false;
        cloth.step(Fix128::from_ratio(1, 60));
        assert_eq!(
            cloth.last_self_contact_error(),
            None,
            "the next step clears it"
        );
        assert_eq!(
            cloth.self_contact_stats().zone_stalls,
            stalls,
            "the count stays"
        );
    }

    fn stacked_pinned_triangles() -> Cloth {
        let lo = [
            v3((0, 1), (0, 1), (0, 1)),
            v3((1, 1), (0, 1), (0, 1)),
            v3((0, 1), (0, 1), (1, 1)),
        ];
        let up = Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(1, 64), Fix128::ZERO);
        let mut positions = lo.to_vec();
        positions.extend(lo.iter().map(|&p| p + up));
        Cloth::from_mesh(positions, vec![[0, 1, 2], [3, 4, 5]], Fix128::ZERO)
    }

    /// A contact is skipped exactly when **all** of its particles are pinned: freeing any
    /// single one of them — whichever position it holds in the pair — brings it back, in
    /// the vertex-face, edge-edge and swept edge-edge broad phases alike
    #[test]
    fn a_contact_is_skipped_only_when_every_participant_is_pinned() {
        let margin = Fix128::from_ratio(1, 16);
        let pinned = stacked_pinned_triangles();
        let start = pinned.positions.clone();
        let pair = [0u32, 1, 3, 4];
        assert!(!pinned.collect_edge_edge_candidates(margin).contains(&pair));
        assert!(!pinned
            .collect_swept_edge_edge_candidates(&start, margin)
            .contains(&pair));
        assert!(!pinned
            .collect_vertex_face_candidates(margin)
            .contains(&(3, 0)));
        for free in [0usize, 1, 3, 4] {
            let mut cloth = stacked_pinned_triangles();
            cloth.inv_masses[free] = Fix128::ONE;
            assert!(
                cloth.collect_edge_edge_candidates(margin).contains(&pair),
                "freeing particle {free} did not bring the edge pair back"
            );
            assert!(
                cloth
                    .collect_swept_edge_edge_candidates(&start, margin)
                    .contains(&pair),
                "freeing particle {free} did not bring the swept edge pair back"
            );
        }
        for free in [0usize, 1, 2, 3] {
            let mut cloth = stacked_pinned_triangles();
            cloth.inv_masses[free] = Fix128::ONE;
            assert!(
                cloth
                    .collect_vertex_face_candidates(margin)
                    .contains(&(3, 0)),
                "freeing particle {free} did not bring the vertex-face pair back"
            );
        }
    }

    /// The swept broad phase drops every edge that has an endpoint without a start
    /// position, whichever end it is, and keeps the rest: with particle 5 missing from
    /// `start`, edges `3-5` and `4-5` are gone and `0-1` against `3-4` is still paired
    #[test]
    fn the_swept_broad_phase_drops_edges_without_a_start_position() {
        let margin = Fix128::from_ratio(1, 16);
        let mut cloth = stacked_pinned_triangles();
        cloth.inv_masses.fill(Fix128::ONE);
        let start: Vec<Vec3Fix> = cloth.positions[..5].to_vec();
        let pairs = cloth.collect_swept_edge_edge_candidates(&start, margin);
        assert!(
            pairs.contains(&[0, 1, 3, 4]),
            "an edge inside the start range was dropped"
        );
        assert!(
            pairs.iter().all(|p| !p.contains(&5)),
            "an edge without a start position was paired: {pairs:?}"
        );
    }

    /// Every edge pair is visited once, never against itself or in both orders: the
    /// candidates are exactly the vertex-disjoint pairs of distinct mesh edges, in
    /// ascending order of the first edge and then the second
    #[test]
    fn each_edge_pair_is_listed_once_in_mesh_order() {
        let margin = Fix128::from_ratio(1, 16);
        let mut cloth = stacked_pinned_triangles();
        cloth.inv_masses.fill(Fix128::ONE);
        let edges = cloth.mesh_edges();
        let mut expected = Vec::new();
        for (i, a) in edges.iter().enumerate() {
            for b in &edges[i + 1..] {
                if a.iter().all(|v| !b.contains(v)) {
                    expected.push([a[0], a[1], b[0], b[1]]);
                }
            }
        }
        assert_eq!(
            expected.len(),
            9,
            "two disjoint triangles have 3 x 3 cross pairs"
        );
        assert_eq!(cloth.collect_edge_edge_candidates(margin), expected);
        let start = cloth.positions.clone();
        assert_eq!(
            cloth.collect_swept_edge_edge_candidates(&start, margin),
            expected
        );
    }
}

/// Lib tests of the cloth's side of the body contact ([`Cloth::step_with_spheres`]): the
/// closed forms of one step against one sphere, so the contact's branches are measured by
/// the `--lib` coverage (the world-level oracles are `tests/cloth_body_contact.rs`).
#[cfg(test)]
mod sphere_contact_tests {
    use super::*;

    fn r(n: i64, d: i64) -> Fix128 {
        Fix128::from_ratio(n, d)
    }

    fn f(x: Fix128) -> f64 {
        x.to_f64()
    }

    /// A 1 m sheet in the `xz` plane at `y = 0`, 5 × 5 particles of 1 kg (spacing 1/4 m),
    /// no gravity, no frame damping, one substep; every particle pinned when `pinned`.
    fn sheet(pinned: bool) -> Cloth {
        let mut c = Cloth::new_grid(Vec3Fix::ZERO, Fix128::ONE, Fix128::ONE, 5, 5, Fix128::ONE);
        c.config.gravity = Vec3Fix::ZERO;
        c.config.damping = Fix128::ONE;
        c.config.substeps = 1;
        c.config.iterations = 8;
        c.config.self_collision = false;
        if pinned {
            for i in 0..c.particle_count() {
                c.pin(i);
            }
        }
        c
    }

    fn sphere(
        start: Vec3Fix,
        centre: Vec3Fix,
        inv_mass: Fix128,
        friction: Fix128,
    ) -> ContactSphere {
        ContactSphere {
            start,
            centre,
            reach: r(1, 5),
            inv_mass,
            friction,
        }
    }

    fn v(x: Fix128, y: Fix128, z: Fix128) -> Vec3Fix {
        Vec3Fix::new(x, y, z)
    }

    const DT: (i64, i64) = (1, 60);

    #[test]
    fn with_no_sphere_the_contact_step_is_the_plain_step() {
        let mut a = sheet(false);
        a.velocities[12] = v(Fix128::ZERO, -Fix128::ONE, Fix128::ZERO);
        let mut b = a.clone();
        a.step(r(DT.0, DT.1));
        b.step_with_spheres(r(DT.0, DT.1), &mut []);
        assert_eq!(a.positions, b.positions);
        assert_eq!(a.velocities, b.velocities);
    }

    #[test]
    fn a_sphere_out_of_reach_changes_nothing() {
        let mut a = sheet(false);
        let mut b = a.clone();
        let c = v(r(1, 2), r(1, 4), r(1, 2));
        let mut s = [sphere(c, c, Fix128::ONE, Fix128::ZERO)];
        a.step(r(DT.0, DT.1));
        b.step_with_spheres(r(DT.0, DT.1), &mut s);
        assert_eq!(a.positions, b.positions);
        assert_eq!(s[0].centre, c);
    }

    /// Over an interior vertex and over an interior edge of a pinned flat sheet, a
    /// frictionless sphere predicted `0.05` inside its reach is pushed straight up to
    /// `y = R` (the face under the projection owns the feature, so the edge and vertex
    /// directions `c − q` push nothing along the sheet).
    #[test]
    fn on_a_shared_vertex_or_edge_of_a_flat_sheet_the_push_is_along_the_normal_only() {
        for (x, z) in [(r(1, 2), r(1, 2)), (r(1, 2), r(3, 8)), (r(3, 8), r(1, 4))] {
            let mut cloth = sheet(true);
            let start = v(x, r(3, 10), z);
            let pred = v(x, r(3, 20), z);
            let mut s = [sphere(start, pred, Fix128::ONE, Fix128::ZERO)];
            cloth.step_with_spheres(r(DT.0, DT.1), &mut s);
            let c = s[0].centre;
            assert_eq!(c.x, x, "no push along x at ({}, {})", f(x), f(z));
            assert_eq!(c.z, z, "no push along z at ({}, {})", f(x), f(z));
            assert!(
                (f(c.y) - 0.2).abs() < 1e-12,
                "held at the reach: {}",
                f(c.y)
            );
        }
    }

    /// Past the sheet's corner nothing owns the vertex: the sphere is held at `R` from it
    /// along `c − q`, the rounded direction.
    #[test]
    fn past_the_boundary_the_sphere_is_held_at_its_reach_from_the_corner() {
        let mut cloth = sheet(true);
        let start = v(-r(1, 10), r(1, 5), -r(1, 10));
        let pred = v(-r(1, 20), r(1, 20), -r(1, 20));
        let mut s = [sphere(start, pred, Fix128::ONE, Fix128::ZERO)];
        cloth.step_with_spheres(r(DT.0, DT.1), &mut s);
        let d = s[0].centre.length();
        assert!((f(d) - 0.2).abs() < 1e-12, "|c − corner| = R: {}", f(d));
        // along the start direction: the three components keep their ratio 1 : 1 : 1
        assert_eq!(s[0].centre.x, s[0].centre.z);
        assert_eq!(s[0].centre.x, -s[0].centre.y);
    }

    /// A free sheet and a 1 kg sphere: the sphere ends at its reach from the sheet under
    /// it, both sides moved (the sheet down, the sphere up), and the two momenta balance:
    /// `m_s Δc + Σ m Δx = 0` (every particle and the sphere start at rest, so each move
    /// is the contact's or a stretch constraint's, both momentum-free).
    #[test]
    fn a_sphere_pressed_into_a_free_sheet_moves_both_with_balanced_momentum() {
        let mut cloth = sheet(false);
        let before = cloth.positions.clone();
        let start = v(r(1, 2), r(3, 10), r(1, 2));
        let pred = v(r(1, 2), r(3, 20), r(1, 2));
        let mut s = [sphere(start, pred, Fix128::ONE, Fix128::ZERO)];
        cloth.step_with_spheres(r(DT.0, DT.1), &mut s);
        let moved = cloth
            .positions
            .iter()
            .zip(&before)
            .fold(Vec3Fix::ZERO, |sum, (p, q)| sum + (*p - *q));
        let balance = moved + (s[0].centre - pred);
        assert!(
            f(balance.length()) < 1e-15,
            "momentum balance: {:e}",
            f(balance.length())
        );
        assert!(s[0].centre.y > pred.y, "the sphere is pushed up");
        assert!(
            cloth.positions[12].y < Fix128::ZERO,
            "the sheet is pushed down"
        );
        let gap = f(s[0].centre.y) - f(cloth.positions[12].y);
        assert!(
            gap > 0.2 - 1e-3,
            "held near the reach after 8 iterations: {gap}"
        );
    }

    /// A body the cloth cannot move (`inv_mass = 0`): the sheet alone gives way.
    #[test]
    fn a_static_sphere_is_not_moved_and_the_sheet_gives_way() {
        let mut cloth = sheet(false);
        let c = v(r(1, 2), r(3, 20), r(1, 2));
        let mut s = [sphere(
            v(r(1, 2), r(3, 10), r(1, 2)),
            c,
            Fix128::ZERO,
            Fix128::ZERO,
        )];
        cloth.step_with_spheres(r(DT.0, DT.1), &mut s);
        assert_eq!(s[0].centre, c);
        assert!(
            f(cloth.positions[12].y) < -0.04,
            "pushed below: {}",
            f(cloth.positions[12].y)
        );
    }

    /// A sphere that starts below the sheet is held below it (the side comes from the
    /// start), whatever side its prediction reached.
    #[test]
    fn a_sphere_from_below_is_held_below() {
        let mut cloth = sheet(true);
        let start = v(r(1, 2), -r(3, 10), r(1, 2));
        let pred = v(r(1, 2), r(1, 20), r(1, 2));
        let mut s = [sphere(start, pred, Fix128::ONE, Fix128::ZERO)];
        cloth.step_with_spheres(r(DT.0, DT.1), &mut s);
        assert!(
            (f(s[0].centre.y) + 0.2).abs() < 1e-12,
            "held at −R: {}",
            f(s[0].centre.y)
        );
    }

    /// Coulomb friction against a pinned sheet: a slip of 0.01 m with a normal push of
    /// 0.05 m is inside the cone for `μ = 1` (held: the centre keeps its start `x`) and
    /// outside it for `μ = 0.1` (slides by `0.01 − μ·0.05`).
    #[test]
    fn a_slip_inside_the_cone_is_held_and_outside_it_slides_by_the_cone() {
        let start = v(r(1, 2), r(1, 5), r(1, 2));
        let pred = v(r(51, 100), r(3, 20), r(1, 2));
        let mut held = sheet(true);
        let mut s = [sphere(start, pred, Fix128::ONE, Fix128::ONE)];
        held.step_with_spheres(r(DT.0, DT.1), &mut s);
        assert!(
            (f(s[0].centre.x) - 0.5).abs() < 1e-12,
            "held: {}",
            f(s[0].centre.x)
        );
        let mut slid = sheet(true);
        let mut s = [sphere(start, pred, Fix128::ONE, r(1, 10))];
        slid.step_with_spheres(r(DT.0, DT.1), &mut s);
        let dx = f(s[0].centre.x) - 0.5;
        assert!(
            (dx - (0.01 - 0.1 * 0.05)).abs() < 1e-12,
            "slides by the cone: {dx}"
        );
    }
}

/// Lib tests of the triangle area constraint ([`Cloth::set_area_constraint`]): closed forms
/// of one triangle, so its branches count in the `--lib` coverage (the sheet-level oracles
/// are `tests/analytic_cloth_area_constraint.rs`).
#[cfg(test)]
mod area_constraint_tests {
    use super::*;

    fn r(n: i64, d: i64) -> Fix128 {
        Fix128::from_ratio(n, d)
    }

    /// One triangle `(0,0,0) (1,0,0) (0,0,1)` (area 1/2) of three 1 kg particles. The grid's
    /// fourth particle stays joined by edges; their compliance `1e12` makes their pull per
    /// pass `h² w / α ≈ 1e-17`, below what the assertions see.
    fn triangle() -> Cloth {
        let mut c = Cloth::new_grid(Vec3Fix::ZERO, Fix128::ONE, Fix128::ONE, 2, 2, Fix128::ONE);
        c.triangles.truncate(1);
        c.config.gravity = Vec3Fix::ZERO;
        c.config.damping = Fix128::ONE;
        c.config.stretch_compliance = Fix128::from_int(1_000_000_000_000);
        c.config.bend_compliance = Fix128::ONE;
        c.config.self_collision = false;
        c
    }

    #[test]
    fn the_rest_area_is_kept_and_the_centroid_does_not_move() {
        let mut c = triangle();
        c.set_area_constraint(Fix128::ZERO);
        let tri = c.triangles[0];
        let a0 = c.total_area();
        assert_eq!(a0, r(1, 2));
        // stretch the triangle to twice its area, at rest
        for &i in &tri {
            c.positions[i].x = c.positions[i].x.double();
        }
        c.prev_positions = c.positions.clone();
        let centroid =
            |c: &Cloth| (c.positions[tri[0]] + c.positions[tri[1]] + c.positions[tri[2]]) * r(1, 3);
        let g0 = centroid(&c);
        let start = c.positions.clone();
        c.config.iterations = 40;
        c.config.substeps = 1;
        c.step(r(1, 60));
        let rel = ((c.total_area() - a0) / a0).abs().to_f64();
        assert!(rel < 1e-9, "area back to A0: {rel:e}");
        let dg = (centroid(&c) - g0).length().to_f64();
        assert!(dg < 1e-15, "equal masses: the centroid stays: {dg:e}");
        // solved inside the iterations, the correction is part of the step's motion:
        // `v = (x − x₀) / h` for the corners that moved
        for &i in &tri {
            let moved = c.positions[i] - start[i];
            assert!(moved.length().to_f64() > 1e-3, "corner {i} moved");
            let dv = (c.velocities[i] - moved * Fix128::from_int(60))
                .length()
                .to_f64();
            assert!(
                dv < 1e-12,
                "corner {i}: velocity carries the correction ({dv:e})"
            );
        }
    }

    #[test]
    fn a_compliant_constraint_keeps_less_than_a_rigid_one() {
        let run = |compliance: Fix128| {
            let mut c = triangle();
            c.set_area_constraint(compliance);
            let tri = c.triangles[0];
            for &i in &tri {
                c.positions[i].x = c.positions[i].x.double();
            }
            c.prev_positions = c.positions.clone();
            c.step(r(1, 60));
            (c.total_area() - r(1, 2)).to_f64()
        };
        let rigid = run(Fix128::ZERO);
        let soft = run(r(1, 100));
        assert!(
            soft > rigid,
            "the compliance leaves more of the error: {soft} vs {rigid}"
        );
        assert!(rigid >= 0.0 && soft < 0.5);
    }

    #[test]
    fn pinned_corners_and_degenerate_triangles_are_left_alone() {
        // every corner pinned: nothing can move
        let mut c = triangle();
        c.set_area_constraint(Fix128::ZERO);
        for i in 0..c.particle_count() {
            c.pin(i);
        }
        let tri = c.triangles[0];
        c.positions[tri[1]].x = Fix128::from_int(2);
        let before = c.positions.clone();
        c.step(r(1, 60));
        assert_eq!(c.positions, before);
        // a collapsed triangle has no direction: skipped, so the step is the step without
        // the constraint
        let collapsed = |area: bool| {
            let mut d = triangle();
            if area {
                d.set_area_constraint(Fix128::ZERO);
            }
            let t = d.triangles[0];
            d.positions[t[1]] = d.positions[t[0]];
            d.positions[t[2]] = d.positions[t[0]];
            d.prev_positions = d.positions.clone();
            d.step(r(1, 60));
            d.positions
        };
        assert_eq!(collapsed(true), collapsed(false));
    }

    #[test]
    fn negative_compliance_is_zero_and_clear_turns_it_off() {
        let mut c = triangle();
        c.set_area_constraint(-Fix128::ONE);
        assert_eq!(c.area_constraint(), Some(Fix128::ZERO));
        c.clear_area_constraint();
        assert_eq!(c.area_constraint(), None);
    }

    #[test]
    fn the_rest_areas_come_from_the_rest_positions_when_set() {
        let mut c = triangle();
        let rest: Vec<Vec3Fix> = c
            .positions
            .iter()
            .map(|p| *p * Fix128::from_int(2))
            .collect();
        c.set_rest_positions(&rest).unwrap();
        c.set_area_constraint(Fix128::ZERO);
        c.config.iterations = 40;
        c.step(r(1, 60));
        // pulled toward the rest shape's area (4 × 1/2), not the current 1/2
        assert!(
            c.total_area() > r(1, 2),
            "grows toward 2: {}",
            c.total_area().to_f64()
        );
    }
}

#[cfg(test)]
mod near_cache_tests {
    use super::*;

    fn grid(res: usize, thickness: Fix128) -> Cloth {
        let mut c = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::ONE,
            Fix128::ONE,
            res,
            res,
            Fix128::ONE,
        );
        c.config.self_collision_distance = thickness;
        c
    }

    /// The cached near lists equal a fresh search after repeated separations, are built
    /// once while the thickness and edges stay, and are rebuilt (to the fresh answer) when
    /// the thickness or an edge rest length changes.
    #[test]
    fn near_cache_matches_a_fresh_search_and_rebuilds_on_input_change() {
        // Spacing 1/4: thickness 3/10 reaches one grid step, 6/10 reaches two.
        let t1 = Fix128::from_ratio(3, 10);
        let mut c = grid(5, t1);
        let inv_dt = Fix128::from_int(64);
        for _ in 0..3 {
            c.separate_contacts(t1, inv_dt);
        }
        assert_eq!(c.near_cache.builds, 1, "rebuilt with unchanged inputs");
        assert_eq!(c.near_cache.lists, c.rest_geodesic_lists(t1));
        // binary_search over a row needs it strictly increasing; each row holds its own index
        for (i, l) in c.near_cache.lists.iter().enumerate() {
            assert!(
                l.windows(2).all(|w| w[0] < w[1]),
                "row {i} is not strictly increasing: {l:?}"
            );
            assert!(
                l.binary_search(&(i as u32)).is_ok(),
                "row {i} lacks its own index: {l:?}"
            );
        }
        assert!(
            c.near_cache.lists.iter().any(|l| l.len() > 1),
            "no particle has a neighbour within the thickness: the case tests nothing"
        );

        let t2 = Fix128::from_ratio(6, 10);
        c.separate_contacts(t2, inv_dt);
        assert_eq!(c.near_cache.builds, 2, "not rebuilt on a thickness change");
        let fresh2 = c.rest_geodesic_lists(t2);
        assert_ne!(
            fresh2,
            c.rest_geodesic_lists(t1),
            "the two thicknesses give the same lists"
        );
        assert_eq!(c.near_cache.lists, fresh2);

        c.edge_constraints[0].rest_length = Fix128::from_ratio(1, 1000);
        c.separate_contacts(t2, inv_dt);
        assert_eq!(
            c.near_cache.builds, 3,
            "not rebuilt on an edge rest length change"
        );
        assert_eq!(c.near_cache.lists, c.rest_geodesic_lists(t2));
    }

    /// The near lists stay local: on a 32 x 32 grid (spacing 1/31) with thickness 1/10,
    /// a geodesic within the thickness spans at most 3 grid steps along each axis, so each
    /// list holds at most 7 x 7 particles, not all 1024.
    #[test]
    fn near_lists_hold_a_bounded_number_of_entries_per_particle() {
        let t = Fix128::from_ratio(1, 10);
        let mut c = grid(32, t);
        c.refresh_near_cache(t);
        let lists = &c.near_cache.lists;
        assert_eq!(lists.len(), 1024);
        let max = lists.iter().map(Vec::len).max().unwrap_or(0);
        assert!(
            max > 1,
            "no neighbours within the thickness: the case tests nothing"
        );
        assert!(max <= 49, "a near list holds {max} entries");
        let total: usize = lists.iter().map(Vec::len).sum();
        assert!(total <= 49 * 1024, "the near lists hold {total} entries");
    }
}

#[cfg(test)]
mod separation_stage_tests {
    use super::*;

    /// `k` square sheets (two triangles each) stacked `gap` apart, sheet `j` with corners
    /// `(j, j)` and `(2w - j, 2w - j)` in eighths, so each vertex sits over the interior of
    /// the sheet below; the bottom sheet (stored last, so the Gauss-Seidel order meets it
    /// last) is pinned. No edge constraints: the near lists hold only each particle.
    fn stack(k: i64, w: i64, gap: Fix128, thickness: Fix128) -> Cloth {
        let mut c = Cloth::new_grid(Vec3Fix::ZERO, Fix128::ONE, Fix128::ONE, 2, 2, Fix128::ONE);
        c.positions.clear();
        c.prev_positions.clear();
        c.velocities.clear();
        c.inv_masses.clear();
        c.triangles.clear();
        c.edge_constraints.clear();
        c.bend_constraints.clear();
        c.config.self_collision = true;
        c.config.self_collision_distance = thickness;
        for j in (0..k).rev() {
            let y = gap * Fix128::from_int(j);
            let inv = if j == 0 { Fix128::ZERO } else { Fix128::ONE };
            let base = c.positions.len();
            let (lo, hi) = (j, 2 * w - j);
            for (x, z) in [(lo, lo), (hi, lo), (lo, hi), (hi, hi)] {
                let p = Vec3Fix::new(Fix128::from_ratio(x, 8), y, Fix128::from_ratio(z, 8));
                c.positions.push(p);
                c.prev_positions.push(p);
                c.velocities.push(Vec3Fix::ZERO);
                c.inv_masses.push(inv);
            }
            c.triangles.push([base, base + 1, base + 2]);
            c.triangles.push([base + 1, base + 3, base + 2]);
        }
        c
    }

    fn filtered(c: &mut Cloth, t: Fix128) -> (Vec<(u32, u32)>, Vec<[u32; 4]>) {
        let margin = t.double();
        c.refresh_near_cache(t);
        let tris = c.triangles.clone();
        let mut vf = c.collect_vertex_face_candidates(margin);
        let mut ee = c.collect_edge_edge_candidates(margin);
        let lists = &c.near_cache.lists;
        let near = |a: usize, b: usize| lists[a].binary_search(&(b as u32)).is_ok();
        vf.retain(|&(v, tt)| !tris[tt as usize].iter().any(|&k| near(v as usize, k)));
        ee.retain(|e| {
            ![(e[0], e[2]), (e[0], e[3]), (e[1], e[2]), (e[1], e[3])]
                .iter()
                .any(|&(a, b)| near(a as usize, b as usize))
        });
        vf.sort_unstable();
        ee.sort_unstable();
        (vf, ee)
    }

    fn inside(c: &Cloth, vf: &[(u32, u32)], ee: &[[u32; 4]], t: Fix128) -> u32 {
        let n = c.particle_count();
        let mut d = vec![Vec3Fix::ZERO; n];
        let mut h = vec![0u32; n];
        c.accumulate_vertex_face_contacts(vf, t, &mut d, &mut h);
        c.accumulate_edge_edge_contacts(ee, t, &mut d, &mut h);
        h.iter().sum()
    }

    /// The smallest stack that reaches the pass budget: three sheets a half thickness
    /// apart, thickness 1/8, the bottom pinned.
    fn capped_stack() -> (Cloth, Fix128) {
        let t = Fix128::from_ratio(1, 8);
        (stack(3, 12, t.half(), t), t)
    }

    /// On a stack that reaches the pass budget, the cluster stage takes every contact
    /// touching a vertex still moving (the vertex or any corner of the face, either edge
    /// end) and ends with no contact inside the thickness. Stopping at the budget leaves
    /// contacts inside, and so does a cluster stage that takes only the contacts whose
    /// vertex and face both still move.
    #[test]
    fn the_cluster_stage_takes_every_contact_touching_a_moving_vertex() {
        let (mut c, t) = capped_stack();
        let (vf, ee) = filtered(&mut c, t);
        let edges = c.mesh_edges();
        let mut budget_only = c.clone();
        let (converged, _) = budget_only.separation_passes(
            &vf,
            &ee,
            t,
            &edges,
            Cloth::SEPARATION_PASSES,
            Fix128::ONE,
        );
        assert!(
            !converged,
            "the budget is not reached: the case tests nothing"
        );
        let left = inside(&budget_only, &vf, &ee, t);
        assert!(
            left > 0,
            "the budget alone separates everything: the case tests nothing"
        );

        c.separate_contacts(t, Fix128::from_int(64));

        assert_eq!(
            inside(&c, &vf, &ee, t),
            0,
            "contacts left inside the thickness after the cluster stage ({left} at the budget)"
        );
        assert_ne!(
            c.positions, budget_only.positions,
            "the cluster stage moved nothing"
        );
    }

    /// The counters of a call that reaches the budget and whose cluster stage converges,
    /// then of a second call on the separated stack, exactly.
    #[test]
    fn the_counters_of_a_capped_call_are_exact() {
        let (mut c, t) = capped_stack();
        let inv_dt = Fix128::from_int(64);
        assert_eq!(c.self_contact_stats(), SelfContactStats::default());
        c.separate_contacts(t, inv_dt);
        let first = c.self_contact_stats();
        c.separate_contacts(t, inv_dt);
        let second = c.self_contact_stats();
        let capped = SelfContactStats {
            separation_calls: 1,
            capped_calls: 1,
            cluster_solves: 1,
            cluster_converged: 1,
            clipped_corrections: 0,
            raw_free_jumps: 0,
            pin_teleports: 0,
            settle_writes: 0,
            zone_stalls: 0,
        };
        assert_eq!(first, capped, "after the capped call");
        // the separated stack converges within the budget: only the call is counted
        assert_eq!(
            second,
            SelfContactStats {
                separation_calls: 2,
                ..capped
            },
            "after the second call"
        );
    }
}

/// The crossing check reads its candidates from [`CrossingGrid`] during a separation: on
/// three crumples (one far outside the stated thickness range, two inside it) every
/// check's candidates past the box test equal every element's (`crossing_verify`), and
/// the run with the grid ends in the same bits as the run without it.
#[cfg(test)]
mod exact_pierce_tests {
    use super::*;

    /// The pierce test as it was before it was made exact: every product rounded to
    /// `Fix128`. Kept here to show where the two decide differently.
    fn rounded(p0: Vec3Fix, p1: Vec3Fix, a: Vec3Fix, b: Vec3Fix, c: Vec3Fix) -> bool {
        let (dir, e1, e2) = (p1 - p0, b - a, c - a);
        let h = dir.cross(e2);
        let mut det = e1.dot(h);
        if det.is_zero() {
            return false;
        }
        let s = p0 - a;
        let q = s.cross(e1);
        let (mut u, mut v, mut t) = (s.dot(h), dir.dot(q), e2.dot(q));
        if det < Fix128::ZERO {
            det = Fix128::ZERO - det;
            u = Fix128::ZERO - u;
            v = Fix128::ZERO - v;
            t = Fix128::ZERO - t;
        }
        !(u < Fix128::ZERO || v < Fix128::ZERO || u + v > det || t < Fix128::ZERO || t > det)
    }

    /// The same Möller–Trumbore decision on plain `i128` integers: an oracle independent of
    /// both `Fix128` and the wide integers, exact while the triple products fit (here the
    /// coordinates are integers below 2^20, so they stay below 2^66).
    fn oracle(p: [[i128; 3]; 5]) -> bool {
        let sub = |x: [i128; 3], y: [i128; 3]| [x[0] - y[0], x[1] - y[1], x[2] - y[2]];
        let cross = |x: [i128; 3], y: [i128; 3]| {
            [
                x[1] * y[2] - x[2] * y[1],
                x[2] * y[0] - x[0] * y[2],
                x[0] * y[1] - x[1] * y[0],
            ]
        };
        let dot = |x: [i128; 3], y: [i128; 3]| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
        let [p0, p1, a, b, c] = p;
        let (dir, e1, e2, s) = (sub(p1, p0), sub(b, a), sub(c, a), sub(p0, a));
        let h = cross(dir, e2);
        let q = cross(s, e1);
        let mut det = dot(e1, h);
        if det == 0 {
            return false;
        }
        let (mut u, mut v, mut t) = (dot(s, h), dot(dir, q), dot(e2, q));
        if det < 0 {
            det = -det;
            u = -u;
            v = -v;
            t = -t;
        }
        !(u < 0 || v < 0 || u + v > det || t < 0 || t > det)
    }

    /// An integer `n` as `n` raw units (`n · 2⁻⁶⁴`).
    fn raw_units(n: i128) -> Fix128 {
        Fix128::from_raw((n >> 64) as i64, n as u64)
    }

    fn v_raw(p: [i128; 3]) -> Vec3Fix {
        Vec3Fix::new(raw_units(p[0]), raw_units(p[1]), raw_units(p[2]))
    }

    /// A chord one raw unit below the axis-aligned edge `ab` of a triangle in the plane
    /// z = 0, crossing that plane. The chord misses the triangle (and its box), but the
    /// rounded product `s_y · e1_x = −2⁻⁶⁶` becomes 0, so the rounded test accepted it.
    #[test]
    fn a_chord_one_raw_unit_off_an_axis_aligned_edge_is_not_a_pierce() {
        let q = Fix128::from_ratio(1, 4);
        let (a, b, c) = (
            Vec3Fix::ZERO,
            Vec3Fix::new(q, Fix128::ZERO, Fix128::ZERO),
            Vec3Fix::new(Fix128::ZERO, q, Fix128::ZERO),
        );
        let y = raw_units(-1);
        let p0 = Vec3Fix::new(Fix128::from_ratio(1, 20), y, Fix128::from_ratio(1, 2));
        let p1 = Vec3Fix::new(Fix128::from_ratio(1, 20), y, Fix128::from_ratio(-1, 2));
        assert!(
            rounded(p0, p1, a, b, c),
            "the rounded test no longer accepts it: the case shows nothing"
        );
        assert_eq!(segment_pierces_triangle(p0, p1, a, b, c), None);
        assert!(boxes_disjoint(
            padded_bounds(&[p0, p1], Fix128::ZERO),
            padded_bounds(&[a, b, c], Fix128::ZERO)
        ));
        // on the edge (y = 0) it is a pierce, at t = 1/2
        let (p0, p1) = (
            Vec3Fix::new(
                Fix128::from_ratio(1, 20),
                Fix128::ZERO,
                Fix128::from_ratio(1, 2),
            ),
            Vec3Fix::new(
                Fix128::from_ratio(1, 20),
                Fix128::ZERO,
                Fix128::from_ratio(-1, 2),
            ),
        );
        assert_eq!(
            segment_pierces_triangle(p0, p1, a, b, c),
            Some(Fix128::from_ratio(1, 2))
        );
    }

    /// The end-pose key scan through the grid finds what a scan over every triangle pair
    /// finds, one raw unit either side of an edge. Triangle A lies in z = 0 with an edge on
    /// the x axis; triangle B is vertical in y = `off`, its edge from z = 1/2 to −1/2 at
    /// x = 1/20 passing one raw unit outside A's x-axis edge (`off = −1`) or inside it
    /// (`off = +1`), its third vertex at x = 1/20 − 1 so its other edges stay clear of A.
    /// Outside: no key. Inside: one key, the same for both scans.
    #[test]
    fn the_grid_and_every_pair_give_the_same_keys_one_raw_unit_off_an_edge() {
        let q = Fix128::from_ratio(1, 4);
        let (a, b, c) = (
            Vec3Fix::ZERO,
            Vec3Fix::new(q, Fix128::ZERO, Fix128::ZERO),
            Vec3Fix::new(Fix128::ZERO, q, Fix128::ZERO),
        );
        let x = Fix128::from_ratio(1, 20);
        let keys = |off: Fix128| {
            let half = Fix128::from_ratio(1, 2);
            let pos = vec![
                a,
                b,
                c,
                Vec3Fix::new(x, off, half),
                Vec3Fix::new(x, off, -half),
                Vec3Fix::new(x - Fix128::ONE, off, half),
            ];
            let cloth = Cloth::from_mesh(pos.clone(), vec![[0, 1, 2], [3, 4, 5]], Fix128::ONE);
            let grid = cloth.static_self_keys(&pos);
            let mut every = BTreeSet::new();
            for (ia, &ta) in cloth.triangles.iter().enumerate() {
                for (ib, &tb) in cloth.triangles.iter().enumerate().skip(ia + 1) {
                    if let Some(key) = tri_pair_key(&pos, ia, ta, ib, tb) {
                        every.insert(key);
                    }
                }
            }
            assert_eq!(grid, every, "keys differ between the grid and every pair");
            grid.len()
        };
        assert_eq!(keys(raw_units(-1)), 0, "one raw unit outside the edge");
        assert_eq!(keys(raw_units(1)), 1, "one raw unit inside the edge");
    }

    /// Chords and triangles on integer coordinates of a few raw units, many of them on or
    /// one unit off an edge, a vertex or the plane: the exact test agrees with the `i128`
    /// oracle on every case, the rounded test does not, and every accepted chord meets the
    /// triangle's box.
    #[test]
    fn the_pierce_test_is_exact_near_edges_and_vertices() {
        let mut seed: u64 = 0x2545_f491_4f6c_dd1d;
        let mut next = |span: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % (2 * span + 1)) as i128 - span as i128
        };
        let (mut cases, mut accepted, mut rounded_wrong) = (0usize, 0usize, 0usize);
        for k in 0..20_000 {
            // a triangle with an axis-aligned edge, at a scale of 2^10..2^19 raw units
            let sc = 1i128 << (10 + k % 10);
            let a = [next(4) * sc, next(4) * sc, 0];
            let b = [a[0] + sc * (1 + next(3).abs()), a[1], next(2)];
            let c = [a[0], a[1] + sc * (1 + next(3).abs()), next(2)];
            // a chord through the plane, its foot near an edge or a vertex (offset −1..1)
            let anchor = [a, b, c][(k % 3) as usize];
            let foot = [
                anchor[0] + next(1) + sc * next(1) / 2,
                anchor[1] + next(1),
                0,
            ];
            let p0 = [
                foot[0] + next(2),
                foot[1] + next(2),
                sc * (1 + next(2).abs()),
            ];
            let p1 = [
                foot[0] + next(2),
                foot[1] + next(2),
                -sc * (1 + next(2).abs()),
            ];
            let want = oracle([p0, p1, a, b, c]);
            let (vp0, vp1, va, vb, vc) = (v_raw(p0), v_raw(p1), v_raw(a), v_raw(b), v_raw(c));
            let got = segment_pierces_triangle(vp0, vp1, va, vb, vc);
            assert_eq!(
                got.is_some(),
                want,
                "case {k}: {p0:?} {p1:?} {a:?} {b:?} {c:?}"
            );
            if let Some(t) = got {
                assert!(t >= Fix128::ZERO && t <= Fix128::ONE);
                assert!(!boxes_disjoint(
                    padded_bounds(&[vp0, vp1], Fix128::ZERO),
                    padded_bounds(&[va, vb, vc], Fix128::ZERO)
                ));
                accepted += 1;
            }
            if rounded(vp0, vp1, va, vb, vc) != want {
                rounded_wrong += 1;
            }
            cases += 1;
        }
        assert_eq!(cases, 20_000);
        assert!(
            accepted > 1_000,
            "too few pierces to test the acceptance: {accepted}"
        );
        assert!(
            rounded_wrong > 0,
            "the rounded test agrees everywhere: the cases are not near enough to an edge"
        );
    }
}

#[cfg(test)]
mod crossing_grid_tests {
    use super::*;

    /// A deterministic xorshift stream for the corpora below.
    fn xorshift(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// `the chord half's own test` vs the repair's test (Möller–Trumbore, closed at both
    /// ends): equal on every chord whose start is off the triangle's plane, different exactly
    /// on chords that start on the plane and reach the triangle (the `(0, 1]` frame rule).
    /// A hand table of boundary rows, then a seeded corpus on a 1/4 lattice, with raw-unit
    /// offsets so the near-boundary rows are not all on the lattice.
    /// The state half's static test ([`static_pierce`]) against the repair's
    /// ([`segment_pierces_triangle`]) over a seeded lattice corpus plus named rows: every
    /// disagreement is on a degenerate row (an endpoint on the plane, both on it, or the
    /// crossing point on an edge or a vertex), never on a general-position one; the corpus
    /// holds at least one row of each degenerate kind; nothing compared fails.
    #[test]
    fn the_static_pierce_agrees_with_the_repair_test_except_on_degenerate_rows() {
        let v = |x: i64, y: i64, z: i64| {
            Vec3Fix::new(
                Fix128::from_int(x),
                Fix128::from_int(y),
                Fix128::from_int(z),
            )
        };
        let raw = Fix128::from_raw(0, 1);
        let mut rows: Vec<[Vec3Fix; 5]> = Vec::new();
        let (a, b, c) = (v(0, 0, 0), v(4, 0, 0), v(0, 0, 4));
        // named rows: inside, ends on the plane inside, through an edge, through a corner,
        // in the plane, outside
        for (p, q) in [
            (v(1, 1, 1), v(1, -1, 1)),
            (v(1, 1, 1), v(1, 0, 1)),
            (v(2, 1, 0), v(2, -1, 0)),
            (v(0, 1, 0), v(0, -1, 0)),
            (v(1, 0, 1), v(2, 0, 1)),
            (v(3, 1, 3), v(3, -1, 3)),
        ] {
            rows.push([p, q, a, b, c]);
        }
        let mut st = 0x2545_f491_4f6c_dd1du64;
        let q = |st: &mut u64| {
            let r = xorshift(st);
            let lattice = (r % 9) as i64 - 4; // halves in [-2, 2]
            let nudge = ((r >> 8) % 5) as i64 - 2; // mostly on the lattice
            Fix128::from_ratio(lattice, 2)
                + match nudge {
                    -1 => Fix128::ZERO - raw,
                    1 => raw,
                    _ => Fix128::ZERO,
                }
        };
        for _ in 0..40_000 {
            let mut p = || Vec3Fix::new(q(&mut st), q(&mut st), q(&mut st));
            rows.push([p(), p(), p(), p(), p()]);
        }
        let (mut compared, mut agree_general) = (0usize, 0usize);
        let mut kinds = [0usize; 4]; // on the plane, coplanar, through an edge, through a corner
        let mut differ = [0usize; 4];
        for [p, q, a, b, c] in rows {
            let (op, oq) = (orient3d_sign(a, b, c, p), orient3d_sign(a, b, c, q));
            let axis = |k: usize| {
                let mut e = [Fix128::ZERO; 3];
                e[k] = Fix128::ONE;
                a + Vec3Fix::new(e[0], e[1], e[2])
            };
            if (0..3).all(|k| orient3d_sign(a, b, c, axis(k)) == 0) {
                continue; // a zero-area triangle has no plane: neither test applies
            }
            let mine = static_pierce(p, q, a, b, c);
            let repair = segment_pierces_triangle(p, q, a, b, c).is_some();
            let o = [
                orient3d_sign(p, q, a, b),
                orient3d_sign(p, q, b, c),
                orient3d_sign(p, q, c, a),
            ];
            let zeros = o.iter().filter(|&&x| x == 0).count();
            let kind = if op == 0 && oq == 0 {
                Some(1)
            } else if mine == StaticPierce::Degenerate {
                Some(if zeros == 1 { 2 } else { 3 })
            } else if (op == 0) != (oq == 0) && mine == StaticPierce::Yes {
                Some(0)
            } else {
                None
            };
            compared += 1;
            let mine_meets = mine != StaticPierce::No;
            match kind {
                Some(k) => {
                    kinds[k] += 1;
                    differ[k] += usize::from(mine_meets != repair);
                }
                None => {
                    assert_eq!(
                        mine_meets, repair,
                        "general position: {p:?} {q:?} {a:?} {b:?} {c:?}"
                    );
                    agree_general += 1;
                }
            }
        }
        std::eprintln!(
            "static pierce: {compared} compared, {agree_general} general agree; degenerate \
             kinds (on plane, coplanar, edge, corner) {kinds:?}, differing {differ:?}"
        );
        assert!(
            compared >= 30_000 && agree_general >= 10_000,
            "{compared} {agree_general}"
        );
        assert!(
            kinds.iter().all(|&k| k >= 1),
            "a degenerate kind is missing: {kinds:?}"
        );
        // On every degenerate kind the two tests still agree on "meets or not": both treat the
        // triangle as closed and a segment ending on the plane as reaching it; they differ only
        // in the label (`Degenerate` routes the key to KEY_DEGENERATE, `Yes` to a vertex key).
        assert_eq!(differ, [0; 4], "meets differ on a degenerate kind");
    }

    #[test]
    fn the_orientation_chord_test_agrees_with_the_repair_test_off_the_start_plane() {
        let v = |x: i64, y: i64, z: i64| {
            Vec3Fix::new(
                Fix128::from_int(x),
                Fix128::from_int(y),
                Fix128::from_int(z),
            )
        };
        let raw = Fix128::from_raw(0, 1);
        let (a, b, c) = (v(0, 0, 0), v(4, 0, 0), v(0, 0, 4));
        // (p0, p1, the orientation test's answer)
        let table: [(Vec3Fix, Vec3Fix, bool); 12] = [
            (v(1, 1, 1), v(1, -1, 1), true),  // through the inside
            (v(1, -1, 1), v(1, 1, 1), true),  // the other direction
            (v(2, 1, 0), v(2, -1, 0), true),  // through an edge
            (v(0, 1, 0), v(0, -1, 0), true),  // through a corner
            (v(1, 1, 1), v(1, 0, 1), true),   // ends on the plane (t = 1, this frame)
            (v(1, 0, 1), v(1, -1, 1), false), // starts on the plane (t = 0, previous frame)
            (v(1, 1, 1), v(1, 2, 1), false),  // stays above
            (v(3, 1, 3), v(3, -1, 3), false), // outside the hypotenuse
            (v(1, 0, 1), v(2, 0, 1), false),  // in the plane (parallel)
            (
                Vec3Fix::new(Fix128::from_int(2), Fix128::from_int(1), Fix128::ZERO - raw),
                Vec3Fix::new(
                    Fix128::from_int(2),
                    Fix128::from_int(-1),
                    Fix128::ZERO - raw,
                ),
                false,
            ), // 1 raw unit outside an edge
            (
                v(1, 1, 1),
                Vec3Fix::new(Fix128::ONE, raw, Fix128::ONE),
                false,
            ), // stops 1 raw unit short of the plane
            (
                v(1, 1, 1),
                Vec3Fix::new(Fix128::ONE, Fix128::ZERO - raw, Fix128::ONE),
                true,
            ), // 1 raw unit past it
        ];
        let (mut same, mut start_on_plane) = (0usize, 0usize);
        for (k, &(p0, p1, want)) in table.iter().enumerate() {
            assert_eq!(chord_crosses_triangle(p0, p1, a, b, c), want, "row {k}");
            let repair = segment_pierces_triangle(p0, p1, a, b, c).is_some();
            if orient3d_sign(a, b, c, p0) == 0 {
                start_on_plane += 1;
                if k == 5 {
                    assert!(repair && !want, "row 5: the repair test is closed at t = 0");
                }
            } else {
                assert_eq!(
                    repair, want,
                    "row {k}: the two tests differ off the start plane"
                );
                same += 1;
            }
        }
        assert_eq!((same, start_on_plane), (10, 2));

        let mut st = 0x9e37_79b9_7f4a_7c15u64;
        let q = |st: &mut u64| {
            let r = xorshift(st);
            let lattice = (r % 17) as i64 - 8; // quarters in [-2, 2]
            let nudge = ((r >> 8) % 3) as i64 - 1; // -1, 0, 1 raw units
            Fix128::from_ratio(lattice, 4)
                + if nudge < 0 {
                    Fix128::ZERO - raw
                } else if nudge > 0 {
                    raw
                } else {
                    Fix128::ZERO
                }
        };
        let (mut rows, mut hits, mut misses, mut differ) = (0usize, 0usize, 0usize, 0usize);
        for _ in 0..20_000 {
            let mut p = || Vec3Fix::new(q(&mut st), q(&mut st), q(&mut st));
            let (p0, p1, ta, tb, tc) = (p(), p(), p(), p(), p());
            let mine = chord_crosses_triangle(p0, p1, ta, tb, tc);
            let repair = segment_pierces_triangle(p0, p1, ta, tb, tc).is_some();
            if orient3d_sign(ta, tb, tc, p0) == 0 {
                assert!(
                    !mine,
                    "a chord starting on the plane counts in the previous frame"
                );
                differ += usize::from(repair);
                continue;
            }
            assert_eq!(mine, repair, "{p0:?} {p1:?} {ta:?} {tb:?} {tc:?}");
            rows += 1;
            if mine {
                hits += 1;
            } else {
                misses += 1;
            }
        }
        eprintln!("chord corpus: {rows} compared, {hits} crossing, {misses} not, {differ} start-on-plane rows the repair test counts");
        assert!(
            rows >= 15_000 && hits >= 500 && misses >= 5_000,
            "{rows} {hits} {misses}"
        );
    }

    /// The crossings counter decides with its own predicates: no function on its path calls
    /// the repair's tests (`segment_pierces_triangle`, `edge_pair_frame_contact`), the
    /// continuous test (`ccd::`) or the old end-pose chord test (`chord_crosses_triangle`), in
    /// either half. The path is the counter's functions in
    /// this file (the state half's static scan included) plus the whole exact edge test
    /// (`cloth_edge_meet.rs` above its tests: the edge-pair and the vertex-face tests), read from the source with comments removed; a
    /// function that is not found, or nothing scanned, fails.
    #[test]
    fn the_crossings_counter_path_calls_no_repair_or_continuous_test_predicate() {
        const FORBIDDEN: [&str; 4] = [
            "segment_pierces_triangle",
            "edge_pair_frame_contact",
            "ccd::",
            "chord_crosses_triangle",
        ];
        const PATH: [&str; 9] = [
            "fn self_contact_crossing_counts(",
            "fn remaining_self_contact_crossings(",
            "fn self_contact_frame_scan(",
            "fn vertex_face_candidates(",
            "fn orient3d_sign(",
            "fn static_self_keys(",
            "fn tri_pair_key(",
            "fn edge_pierces_triangle(",
            "fn static_pierce(",
        ];
        fn code_only(src: &str) -> String {
            src.lines()
                .map(|l| l.split("//").next().unwrap_or(""))
                .collect::<Vec<_>>()
                .join("\n")
        }
        fn body<'a>(src: &'a str, head: &str) -> &'a str {
            let at = src.find(head).unwrap_or_else(|| panic!("{head} not found"));
            let open = at + src[at..].find('{').expect("a body");
            let mut depth = 0usize;
            for (k, ch) in src[open..].char_indices() {
                match ch {
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            return &src[at..open + k + 1];
                        }
                    }
                    _ => {}
                }
            }
            panic!("{head}: unbalanced body")
        }
        let cloth = code_only(include_str!("cloth.rs"));
        let edge = include_str!("cloth_edge_meet.rs");
        let edge = code_only(&edge[..edge.find("#[cfg(all(test").expect("the tests module")]);
        let mut scanned = Vec::new();
        for head in PATH {
            scanned.push((head, body(&cloth, head).to_string()));
        }
        scanned.push(("cloth_edge_meet.rs", edge));
        let mut bytes = 0usize;
        for (name, code) in &scanned {
            bytes += code.len();
            for f in FORBIDDEN {
                assert!(!code.contains(f), "{name} calls {f}");
            }
        }
        assert_eq!(scanned.len(), PATH.len() + 1);
        assert!(bytes > 2000, "scanned {bytes} bytes");
    }

    /// The frame interval `(0, 1]` on the chord half, over 2 frames: a vertex of a 5 x 5 sheet
    /// (y = 0, [0, 4]^2) is carried from above to exactly onto the sheet inside a triangle it
    /// does not share (frame 1), then on to below it (frame 2). The pass counts once in total:
    /// in frame 1, whose end is on the plane (`t = 1` belongs to it), and not in frame 2, whose
    /// start is on the plane (`t = 0` was frame 1's end). Open at `t = 1` would total 0, closed
    /// at `t = 0` would total 2. The point (3.25, 0, 3.5) is off both diagonals of its cell.
    /// Particle 0 is moved by hand between frames, as in `analytic_cloth_crossings_wiring`.
    #[test]
    fn a_chord_ending_exactly_on_the_plane_inside_the_triangle_counts_once_over_two_frames() {
        let mut c = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::from_int(4),
            Fix128::from_int(4),
            5,
            5,
            Fix128::from_ratio(1, 100),
        );
        let at = |y: i64| {
            Vec3Fix::new(
                Fix128::from_ratio(13, 4),
                Fix128::from_int(y),
                Fix128::from_ratio(7, 2),
            )
        };
        let mut start = c.positions.clone();
        start[0] = at(1);
        c.positions[0] = at(0);
        let first = c.self_contact_frame_events(&start);
        let start = c.positions.clone();
        c.positions[0] = at(-1);
        let second = c.self_contact_frame_events(&start);
        // the vertex-face entry of particle 0's chord against the triangle (18, 19, 23) of the
        // cell [3, 4]^2 holding (3.25, 3.5); the edges incident to particle 0 lie in the sheet
        // at the end of frame 1 and cross its edges in the plane, which the edge-pair half
        // reports separately, so only this entry is counted here
        let pierce = [0usize, 18, 19, 23];
        assert!(c.triangles.contains(&[18, 19, 23]), "the cell's triangle");
        let count = |ev: &[(EventKind, [usize; 4])]| {
            ev.iter()
                .filter(|e| **e == (EventKind::VertexFace, pierce))
                .count()
        };
        assert_eq!(
            count(&first),
            1,
            "frame 1 ends on the plane inside the triangle: {first:?}"
        );
        assert_eq!(count(&second), 0, "frame 2 starts on the plane: {second:?}");
    }

    /// Two edges pass beside each other within the contact thickness and never share a
    /// point: edge 0-1 and edge 2-3 (each in a triangle with a still far vertex, 4 and 5).
    /// Their coplanarity cubic has one simple root in (0, 1], at which the lines cross outside
    /// the segments, so the exact test decides no meeting; the repair's swept predicate
    /// (`edge_pair_frame_contact` at thickness 1/2) reports them met with a negative end gap.
    /// The scene's events, decided independently with the exact rational generators over
    /// every non-incident pair (scripts/gen_edge_pair_event_corpus.py and
    /// scripts/gen_vertex_face_event_corpus.py `truth`), are 0. So the counter reports
    /// 0 events and 0 crossings; an edge half that used the repair's predicate would count 1.
    #[test]
    fn two_edges_passing_beside_within_the_thickness_are_no_crossing() {
        let mut c = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::from_int(2),
            Fix128::from_int(2),
            3,
            3,
            Fix128::from_ratio(1, 100),
        );
        c.config.self_collision_distance = Fix128::from_ratio(1, 2);
        c.triangles = vec![[0, 1, 4], [2, 3, 5]];
        let q = |x: i64, y: i64, z: i64| {
            Vec3Fix::new(
                Fix128::from_ratio(x, 4),
                Fix128::from_ratio(y, 4),
                Fix128::from_ratio(z, 4),
            )
        };
        let mut start = c.positions.clone();
        let moves = [
            (0usize, q(1, 3, 3), q(-8, -6, 7)),
            (1, q(-6, -3, -4), q(7, 7, 7)),
            (2, q(-1, -8, 7), q(2, -6, 4)),
            (3, q(-3, 4, -2), q(-1, 2, 0)),
            (4, q(40, 0, 0), q(40, 0, 0)),
            (5, q(-40, 0, 0), q(-40, 0, 0)),
        ];
        for (i, s0, s1) in moves {
            start[i] = s0;
            c.positions[i] = s1;
        }
        for i in 6..9 {
            start[i] = q(100 + 8 * i as i64, 100, 100);
            c.positions[i] = start[i];
        }
        let repair = edge_pair_frame_contact(
            (start[0], c.positions[0]),
            (start[1], c.positions[1]),
            (start[2], c.positions[2]),
            (start[3], c.positions[3]),
            c.config.self_collision_distance,
        )
        .expect("the repair's predicate reports a meeting");
        assert!(repair.gap < Fix128::ZERO, "end gap {:?}", repair.gap);
        let counts = c.self_contact_crossing_counts(&start);
        assert_eq!((counts.events, counts.total()), (0, 0), "{counts:?}");
    }

    /// B1 at cloth level: every particle of a 3 x 3 sheet (with a non-flat start, so the
    /// pairs are not coplanar for the whole frame) goes to one point at the end of the
    /// frame. Every edge then has zero length and every triangle zero area at `t = 1`: no
    /// meeting is counted, the zero-length and zero-area instants are reported apart, and
    /// the end pose's static scan holds no degenerate-pair key.
    #[test]
    fn a_whole_sheet_collapsing_to_one_point_is_no_crossing() {
        let mut c = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::from_int(2),
            Fix128::from_int(2),
            3,
            3,
            Fix128::from_ratio(1, 100),
        );
        let mut start = c.positions.clone();
        for (i, p) in start.iter_mut().enumerate() {
            p.y = Fix128::from_ratio(((i * i) % 5) as i64, 4);
        }
        let m = Vec3Fix::new(Fix128::ONE, Fix128::ONE, Fix128::ONE);
        for p in &mut c.positions {
            *p = m;
        }
        let counts = c.self_contact_crossing_counts(&start);
        assert_eq!((counts.events, counts.total()), (0, 0), "{counts:?}");
        assert!(counts.degenerate_edges > 0, "{counts:?}");
        assert!(counts.degenerate_triangles > 0, "{counts:?}");
        let keys = c.static_self_keys(&c.positions);
        assert!(keys.iter().all(|k| k[0] != KEY_DEGENERATE), "{keys:?}");
    }

    /// Every row of the vertex-face reference corpus
    /// (`tests/fixtures/cloth_vertex_face_events.txt`, written by
    /// `scripts/gen_vertex_face_event_corpus.py` with exact algebraic roots and a 3D inside
    /// test that share nothing with `edge_meet`) gets the reference decision from
    /// `edge_meet::vertex_face_meet`, with no undecided row. Teeth named by family:
    /// `frame53` (the crumple's vertex 48 vs triangle [49, 58, 57], raw values: no coplanar
    /// instant in (0, 1], so no event; an end-pose chord counts it), `sweep` (the vertex is
    /// still, the triangle passes over it), `together` (one rigid motion: never an event),
    /// `disjoint_hull` (the triangle's start and end boxes are apart). On every `static` row
    /// (the triangle does not move) the decision also equals the end-pose chord test
    /// `chord_crosses_triangle`. Fewer rows than the stated minimums fails.
    #[test]
    fn every_row_of_the_vertex_face_corpus_gets_the_reference_decision() {
        const CORPUS: &str = include_str!("../tests/fixtures/cloth_vertex_face_events.txt");
        let fix = |int: i128, shift: u32| {
            let raw = int << (64 - shift);
            Fix128::from_raw((raw >> 64) as i64, raw as u64)
        };
        let mut meter = edge_meet::Meter::default();
        let mut per_family: BTreeMap<String, usize> = BTreeMap::new();
        let (mut rows, mut events, mut statics, mut together, mut wrong) =
            (0usize, 0usize, 0usize, 0usize, Vec::new());
        for line in CORPUS
            .lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
        {
            let f: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(f.len(), 31, "{line}");
            let shift: u32 = f[1].parse().unwrap();
            let v: Vec<i128> = f[2..26].iter().map(|x| x.parse().unwrap()).collect();
            let p = |k: usize| {
                Vec3Fix::new(
                    fix(v[3 * k], shift),
                    fix(v[3 * k + 1], shift),
                    fix(v[3 * k + 2], shift),
                )
            };
            let (event, fzero, degen) = (f[26] == "1", f[27] == "1", f[30] == "1");
            let want = edge_meet::FaceMeet {
                meet: if fzero {
                    edge_meet::EdgeMeet::Coplanar
                } else if event {
                    edge_meet::EdgeMeet::Event
                } else {
                    edge_meet::EdgeMeet::NoEvent
                },
                zero_area: degen,
            };
            let got = edge_meet::vertex_face_meet(
                (p(0), p(1)),
                (p(2), p(3)),
                (p(4), p(5)),
                (p(6), p(7)),
                &mut meter,
            );
            if got != Ok(want) {
                wrong.push(format!("{line}: {got:?} != {want:?}"));
            }
            if f[0] == "static" {
                assert!(p(2) == p(3) && p(4) == p(5) && p(6) == p(7), "{line}");
                if chord_crosses_triangle(p(0), p(1), p(3), p(5), p(7)) != event {
                    wrong.push(format!("{line}: end-pose chord test != reference"));
                }
                statics += 1;
            }
            if f[0] == "together" {
                assert!(!event, "{line}");
                together += 1;
            }
            if f[0] == "frame53" {
                assert!(!event && !fzero, "{line}");
            }
            rows += 1;
            events += usize::from(event);
            *per_family.entry(String::from(f[0])).or_default() += 1;
        }
        eprintln!(
            "vertex-face corpus: {rows} rows, {events} events, {statics} static rows checked against the chord test, {together} rigid rows, families {per_family:?}, max bits {} (bound {}), max depth {} (bound {})",
            meter.max_bits,
            edge_meet::MAX_BITS,
            meter.max_depth,
            edge_meet::MAX_DEPTH
        );
        assert!(
            wrong.is_empty(),
            "{} rows differ:\n{}",
            wrong.len(),
            wrong.join("\n")
        );
        assert!(
            rows >= 2000 && events >= 300,
            "{rows} rows, {events} events"
        );
        assert!(statics >= 300 && together >= 100, "{statics} {together}");
        assert_eq!(per_family.len(), 17, "{per_family:?}");
        for name in ["frame53", "sweep", "disjoint_hull", "static", "together"] {
            assert!(per_family.contains_key(name), "{name}");
        }
    }

    /// A flat triangle passes over a still vertex: the triangle (particles 0, 1, 3 of a 3 x 3
    /// sheet, left as the only triangle) lies in y = 1 at the start and in y = -1 at the end,
    /// and particle 8, in no triangle, stays at y = 0 inside its footprint. The motion
    /// crosses once, so the counter reports one event and one crossing. The vertex's box is
    /// a point and the triangle's start and end boxes are apart in y: a broad phase that
    /// takes the end-pose triangle box, or the set union of the start and end boxes,
    /// misses it, and so does an end-pose chord (zero length).
    #[test]
    fn a_triangle_sweeping_over_a_still_vertex_is_one_crossing() {
        let mut c = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::from_int(2),
            Fix128::from_int(2),
            3,
            3,
            Fix128::from_ratio(1, 100),
        );
        c.triangles = vec![[0, 1, 3]];
        let at = |x: i64, y: i64, z: i64| {
            Vec3Fix::new(
                Fix128::from_int(x),
                Fix128::from_int(y),
                Fix128::from_int(z),
            )
        };
        let mut start = c.positions.clone();
        for (i, (x, z)) in [(0usize, (0, 0)), (1, (4, 0)), (3, (0, 4))] {
            start[i] = at(x, 1, z);
            c.positions[i] = at(x, -1, z);
        }
        for i in [2usize, 4, 5, 6, 7] {
            start[i] = at(20 + i as i64, 0, 20);
            c.positions[i] = start[i];
        }
        start[8] = at(1, 0, 1);
        c.positions[8] = start[8];
        let counts = c.self_contact_crossing_counts(&start);
        assert_eq!(counts.events, 1, "{counts:?}");
        assert_eq!(counts.total(), 1, "{counts:?}");
        assert_eq!(
            c.self_contact_frame_events(&start),
            vec![(EventKind::VertexFace, [8, 0, 1, 3])]
        );
    }

    /// Known defect, pinned red first: on the crumple at thickness 1/100 with bump 3, frame
    /// 53 (0-based) of 60 carries one edge-pair event for edges [48, 49] x [58, 57] under the
    /// event half (`self_contact_frame_events`). Every frame of a self-contact step should
    /// end with 0 events. Whether this one is a real continuous-test miss or a pair passing
    /// beside within the thickness is decided once the event half has its own exact edge test.
    #[test]
    #[ignore = "known defect: crumple 1/100 bump 3 frame 53 keeps an edge-pair event [48,49]x[58,57]"]
    fn every_frame_of_the_crumple_ends_with_no_crossing_event() {
        const RES: usize = 9;
        let mut c = crumple(Fix128::from_ratio(1, 100), 3, 0);
        let border = |i: usize| {
            let (r, k) = (i / RES, i % RES);
            r == 0 || k == 0 || r == RES - 1 || k == RES - 1
        };
        let rest = c.positions.clone();
        let (dt, centre, total) = (
            Fix128::from_ratio(1, 60),
            Fix128::from_int(4),
            Fix128::from_int(60),
        );
        let (mut frames, mut per_frame, mut late) = (0usize, Vec::new(), Vec::new());
        for s in 0..60 {
            let shrink =
                Fix128::ONE - Fix128::from_ratio(7, 8) * Fix128::from_int(s as i64) / total;
            for (i, r) in rest.iter().enumerate() {
                if border(i) {
                    c.positions[i].x = centre + (r.x - centre) * shrink;
                    c.positions[i].z = centre + (r.z - centre) * shrink;
                }
            }
            let start = c.positions.clone();
            c.step(dt);
            let events = c.self_contact_frame_events(&start);
            per_frame.push(events.len());
            if !events.is_empty() {
                late.push((s, events));
            }
            frames += 1;
        }
        eprintln!("crumple events per frame: {per_frame:?}");
        assert_eq!(frames, 60);
        assert!(late.is_empty(), "{late:?}");
    }

    /// The 9x9 crumple of the self-contact oracles: an 8 x 8 sheet, pinned border, a bump
    /// of `bump` eighths at its centre, the border drawn toward the centre by 7/8 over 60
    /// frames; the first `frames` frames at contact thickness `thickness`.
    fn crumple(thickness: Fix128, bump: i64, frames: usize) -> Cloth {
        const RES: usize = 9;
        let mut c = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::from_int(8),
            Fix128::from_int(8),
            RES,
            RES,
            Fix128::from_ratio(1, 100),
        );
        c.config.self_collision = true;
        c.config.self_collision_distance = thickness;
        let lift = Fix128::from_ratio(bump, 8);
        c.positions[4 * RES + 4].y = lift;
        c.prev_positions[4 * RES + 4].y = lift;
        let border = |i: usize| {
            let (r, k) = (i / RES, i % RES);
            r == 0 || k == 0 || r == RES - 1 || k == RES - 1
        };
        let rest = c.positions.clone();
        for i in 0..RES * RES {
            if border(i) {
                c.inv_masses[i] = Fix128::ZERO;
            }
        }
        let (dt, centre, total) = (
            Fix128::from_ratio(1, 60),
            Fix128::from_int(4),
            Fix128::from_int(60),
        );
        for s in 0..frames {
            let shrink =
                Fix128::ONE - Fix128::from_ratio(7, 8) * Fix128::from_int(s as i64) / total;
            for (i, r) in rest.iter().enumerate() {
                if border(i) {
                    c.positions[i].x = centre + (r.x - centre) * shrink;
                    c.positions[i].z = centre + (r.z - centre) * shrink;
                }
            }
            c.step(dt);
        }
        c
    }

    fn run(thickness: Fix128, bump: i64, frames: usize, verify: bool, brute: bool) -> (Cloth, u64) {
        crossing_verify::set(verify, brute);
        let c = crumple(thickness, bump, frames);
        let n = crossing_verify::checked();
        crossing_verify::set(false, false);
        (c, n)
    }

    #[test]
    fn the_grid_gives_every_candidate_and_the_same_bits() {
        for (thickness, bump, frames) in [
            (Fix128::from_ratio(1, 2), 1, 30),
            (Fix128::from_ratio(5, 100), 1, 60),
            (Fix128::from_ratio(2, 100), 2, 60),
        ] {
            let (grid, checked) = run(thickness, bump, frames, true, false);
            assert!(
                checked > 0,
                "no crossing check ran: the case tests nothing ({thickness:?})"
            );
            let (brute, _) = run(thickness, bump, frames, false, true);
            assert_eq!(grid.positions, brute.positions, "positions ({thickness:?})");
            assert_eq!(
                grid.velocities, brute.velocities,
                "velocities ({thickness:?})"
            );
            assert_eq!(
                grid.self_contact_stats(),
                brute.self_contact_stats(),
                "counters ({thickness:?})"
            );
        }
    }

    /// Two sheets, one at rest and one whose 36 vertices over it fall through it over the
    /// frame (one pierce each), the second sheet's rows in the opposite order so the list
    /// has to be sorted into triangle order: the chord broad phase of the swept repair finds
    /// the pairs of a scan over every triangle and every vertex, so both give the same bits;
    /// every pierce is a zone pair, and the end pose of the pass-through holds no key.
    #[test]
    fn the_chord_grid_gives_the_repair_of_the_full_scan_and_every_pierce_is_a_zone_pair() {
        const RES: usize = 7;
        let mut pos: Vec<Vec3Fix> = Vec::new();
        let mut tris: Vec<[usize; 3]> = Vec::new();
        // sheet 0 at y = 0; sheet 1 at y = 1/2, shifted so no vertex sits over an edge
        for (sheet, y, dx, dz) in [(0usize, 0, 0, 0), (1, 8, 5, 6)] {
            let o = sheet * RES * RES;
            for r in 0..RES {
                for k in 0..RES {
                    pos.push(Vec3Fix::new(
                        Fix128::from_ratio(16 * k as i64 + dx, 16),
                        Fix128::from_ratio(y, 16),
                        // sheet 1 runs its rows the other way, so its vertex order and
                        // the order of the triangles it pierces disagree
                        Fix128::from_ratio(
                            16 * (if sheet == 0 { r } else { RES - 1 - r }) as i64 + dz,
                            16,
                        ),
                    ));
                }
            }
            for r in 0..RES - 1 {
                for k in 0..RES - 1 {
                    let v = o + r * RES + k;
                    tris.push([v, v + 1, v + RES]);
                    tris.push([v + 1, v + RES + 1, v + RES]);
                }
            }
        }
        let mut moved = Cloth::from_mesh(pos.clone(), tris, Fix128::ONE);
        moved.config.self_collision = true;
        moved.config.self_collision_distance = Fix128::from_ratio(1, 20);
        let start = pos;
        // sheet 1 falls to y = -1/2, each vertex with a small own sideways drift
        for (i, (p, &from)) in moved
            .positions
            .iter_mut()
            .zip(&start)
            .enumerate()
            .skip(RES * RES)
        {
            let d = Fix128::from_ratio((i % 5) as i64 - 2, 64);
            *p = from + Vec3Fix::new(d, Fix128::from_int(-1), -d);
        }
        // the pierces a scan over every triangle and every vertex finds
        let mut pierces = 0usize;
        for tri in &moved.triangles {
            for (i, &from) in start.iter().enumerate() {
                if tri.contains(&i) {
                    continue;
                }
                let (a, b, c) = (
                    moved.positions[tri[0]],
                    moved.positions[tri[1]],
                    moved.positions[tri[2]],
                );
                if segment_pierces_triangle(from, moved.positions[i], a, b, c).is_some() {
                    pierces += 1;
                }
            }
        }
        assert!(
            pierces > 20,
            "the scene crosses too little to test the scan: {pierces}"
        );

        // the zones take the trajectory pairs: every chord pierce is a vertex–triangle hit
        // (rev 17 Z1); the end pose of a whole pass-through holds no key
        let pairs = moved.zone_pairs(&start);
        assert!(pairs.len() >= pierces, "{} < {pierces}", pairs.len());
        // The repair's chord half: sheet 1's vertex (k, r) sits at x = k + 5/16,
        // z = (6 - r) + 6/16, over sheet 0's [0, 6]^2 for k <= 5 and r >= 1: 6 x 6 = 36
        // vertices. The drift moves x by +d and z by -d, so the fractional sum stays
        // 11/16 < 1 at every instant: each chord crosses y = 0 strictly inside the lower
        // triangle of its cell, one pierce each.
        assert_eq!(pierces, 36, "the repair's chord count, closed form");
        // The counter's event half decides every point moving, the triangles too, so it
        // also sees sheet 1's triangles sweep over sheet 0's still vertices. Its counts for
        // this scene are computed independently from the scene's description by
        // `scripts/gen_vertex_face_event_corpus.py --chord-grid` (exact rationals, over ALL
        // non-incident pairs, no broad phase): vertex-face V = 36 (sheet-1 vertices through
        // sheet-0 triangles) + 36 (sheet-1 triangles over sheet-0 vertices) = 72, and edge
        // pairs E = 276 (sheet 0 x sheet 1; 0 within a sheet), over 13680 vertex-triangle
        // pairs and 27674 edge pairs.
        const VERTEX_FACE_EVENTS: usize = 36 + 36;
        const EDGE_EVENTS: usize = 276;
        // the end pose of a whole pass-through holds no new key; every event is counted once
        let counts = moved.self_contact_crossing_counts(&start);
        assert_eq!(counts.new_intersections, 0, "{counts:?}");
        assert_eq!(
            counts.events,
            VERTEX_FACE_EVENTS + EDGE_EVENTS,
            "{counts:?}"
        );

        let dt = Fix128::from_ratio(1, 60);
        let (mut g, mut b) = (moved.clone(), moved.clone());
        crossing_verify::set(true, false);
        let inv_g = g.repair_frame_crossings(&start, dt);
        let checked = crossing_verify::checked();
        assert!(
            checked >= start.len() as u64,
            "candidate lists compared: {checked}"
        );
        crossing_verify::set(false, true);
        let inv_b = b.repair_frame_crossings(&start, dt);
        crossing_verify::set(false, false);
        assert_ne!(
            b.positions, moved.positions,
            "the repair moved nothing: the case tests nothing"
        );
        assert_eq!(inv_g, inv_b);
        assert_eq!(g.positions, b.positions, "repair positions");
        assert_eq!(g.velocities, b.velocities, "repair velocities");
    }

    /// Short edges on a lattice and one long diagonal edge, with the cell sized to the mean
    /// box: the long edge covers more than `BIG_CELLS` cells, so it is kept in the list every
    /// query returns, and a query box over the whole set covers more cells than there are
    /// elements, so it returns every element; both still return every overlapping element.
    #[test]
    fn a_big_element_and_a_wide_query_still_return_every_overlapping_element() {
        let mut pos: Vec<Vec3Fix> = Vec::new();
        let mut edges: Vec<[u32; 2]> = Vec::new();
        for k in 0..64i64 {
            let (x, y, z) = (k % 4, (k / 4) % 4, k / 16);
            let p = Vec3Fix::new(
                Fix128::from_int(x),
                Fix128::from_int(y),
                Fix128::from_int(z),
            );
            pos.push(p);
            pos.push(p + Vec3Fix::new(Fix128::from_ratio(1, 100), Fix128::ZERO, Fix128::ZERO));
            edges.push([2 * k as u32, 2 * k as u32 + 1]);
        }
        let n = pos.len() as u32;
        pos.push(Vec3Fix::ZERO);
        pos.push(Vec3Fix::new(
            Fix128::from_int(3),
            Fix128::from_int(3),
            Fix128::from_int(3),
        ));
        edges.push([n, n + 1]);
        let mut g = CrossingGrid::new(&pos, &[], &edges, Fix128::from_ratio(1, 1000));
        let big = (edges.len() - 1) as u32;
        let r = g.range(g.edge_box[big as usize]);
        assert!(
            CrossingGrid::cell_count(r) > CrossingGrid::BIG_CELLS as u64,
            "the long edge is not big: {r:?}"
        );
        assert_eq!(g.edge_big, vec![big]);
        let mut compared = 0;
        for (k, &p) in pos.iter().enumerate().take(n as usize) {
            for pad in [0, 1, 40] {
                let q = padded_bounds(&[p], Fix128::from_ratio(pad, 20));
                let got = g.query(false, q, &[]);
                for (i, e) in edges.iter().enumerate() {
                    let b = padded_bounds(&[pos[e[0] as usize], pos[e[1] as usize]], Fix128::ZERO);
                    if !boxes_disjoint(q, b) {
                        assert!(
                            got.contains(&(i as u32)),
                            "edge {i} overlaps query {k}/{pad} but is not returned"
                        );
                        compared += 1;
                    }
                }
            }
        }
        assert!(compared > 200, "{compared}");
        // a box over everything covers more cells than there are elements: all of them
        let all = padded_bounds(&pos, Fix128::ONE);
        assert!(CrossingGrid::cell_count(g.range(all)) > edges.len() as u64);
        let mut got = g.query(false, all, &[]);
        got.sort_unstable();
        assert_eq!(got, (0..edges.len() as u32).collect::<Vec<_>>());
    }

    /// The grid's query is a superset of the boxes that overlap the query box, here over
    /// boxes on a lattice that straddle cell borders and leave the grid on every side.
    #[test]
    fn a_query_returns_every_overlapping_element() {
        let pos: Vec<Vec3Fix> = (0..64)
            .map(|k| {
                let (x, y, z) = ((k % 4) as i64, ((k / 4) % 4) as i64, (k / 16) as i64);
                Vec3Fix::new(
                    Fix128::from_ratio(3 * x, 2),
                    Fix128::from_ratio(5 * y, 4),
                    Fix128::from_ratio(7 * z, 4),
                )
            })
            .collect();
        let edges: Vec<[u32; 2]> = (0..63).map(|k| [k, k + 1]).collect();
        let mut g = CrossingGrid::new(&pos, &[], &edges, Fix128::from_ratio(1, 4));
        let mut compared = 0;
        for k in 0..64 {
            for pad in [0, 1, 3] {
                let q = padded_bounds(&[pos[k]], Fix128::from_ratio(pad, 2));
                let got = g.query(false, q, &[]);
                for (i, e) in edges.iter().enumerate() {
                    let b = padded_bounds(&[pos[e[0] as usize], pos[e[1] as usize]], Fix128::ZERO);
                    if !boxes_disjoint(q, b) {
                        assert!(
                            got.contains(&(i as u32)),
                            "edge {i} overlaps query {k}/{pad} but is not returned"
                        );
                        compared += 1;
                    }
                }
            }
        }
        assert!(compared > 100, "{compared}");
    }
}

/// Test switches of the crossing check: `verify` makes every check during a separation
/// compare the grid's candidates (past the box test) with every element's, and
/// `force_brute` makes the separation run without the grid.
#[cfg(test)]
pub(crate) mod crossing_verify {
    use std::cell::Cell;

    std::thread_local! {
        static VERIFY: Cell<bool> = const { Cell::new(false) };
        static BRUTE: Cell<bool> = const { Cell::new(false) };
        static CHECKED: Cell<u64> = const { Cell::new(0) };
    }

    pub(crate) fn set(verify: bool, brute: bool) {
        VERIFY.with(|c| c.set(verify));
        BRUTE.with(|c| c.set(brute));
        CHECKED.with(|c| c.set(0));
    }

    pub(crate) fn force_brute() -> bool {
        BRUTE.with(Cell::get)
    }

    /// Candidate lists compared so far (since `set`).
    pub(crate) fn checked() -> u64 {
        CHECKED.with(Cell::get)
    }

    pub(crate) fn same(used_grid: bool, got: &[u32], all: impl FnOnce() -> Vec<u32>) {
        if used_grid && VERIFY.with(Cell::get) {
            let mut got = got.to_vec();
            got.sort_unstable();
            assert_eq!(
                got,
                all(),
                "the grid's candidates differ from every element's"
            );
            CHECKED.with(|c| c.set(c.get() + 1));
        }
    }
}

#[cfg(test)]
mod separation_unit_tests {
    use super::*;

    /// A cloth of the points `(x, y, z)` in eighths with the given triangles, every
    /// particle free, no edge or bend constraints.
    fn bare(points: &[(i64, i64, i64)], triangles: &[[usize; 3]]) -> Cloth {
        let mut c = Cloth::new_grid(Vec3Fix::ZERO, Fix128::ONE, Fix128::ONE, 2, 2, Fix128::ONE);
        c.positions.clear();
        c.prev_positions.clear();
        c.velocities.clear();
        c.inv_masses.clear();
        c.edge_constraints.clear();
        c.bend_constraints.clear();
        c.triangles = triangles.to_vec();
        for &(x, y, z) in points {
            let p = eighths(x, y, z);
            c.positions.push(p);
            c.prev_positions.push(p);
            c.velocities.push(Vec3Fix::ZERO);
            c.inv_masses.push(Fix128::ONE);
        }
        c
    }

    fn eighths(x: i64, y: i64, z: i64) -> Vec3Fix {
        Vec3Fix::new(
            Fix128::from_ratio(x, 8),
            Fix128::from_ratio(y, 8),
            Fix128::from_ratio(z, 8),
        )
    }

    /// `n` particles joined by edges `(i0, i1, rest length)`.
    fn graph(n: usize, edges: &[(usize, usize, Fix128)]) -> Cloth {
        let mut c = bare(&vec![(0, 0, 0); n], &[]);
        for &(i0, i1, rest_length) in edges {
            c.edge_constraints.push(EdgeConstraint {
                i0,
                i1,
                rest_length,
            });
        }
        c
    }

    /// The first refresh builds the lists even when the cache's empty inputs already
    /// equal the cloth's (no particles, no edges, the default thickness); the second is
    /// served from the cache; a new thickness rebuilds.
    #[test]
    fn the_first_near_refresh_builds_even_when_the_inputs_match_the_empty_cache() {
        let mut c = bare(&[], &[]);
        c.refresh_near_cache(Fix128::ZERO);
        assert_eq!(c.near_cache.builds, 1, "the first refresh did not build");
        c.refresh_near_cache(Fix128::ZERO);
        assert_eq!(c.near_cache.builds, 1, "an unchanged refresh rebuilt");
        c.refresh_near_cache(Fix128::ONE);
        assert_eq!(c.near_cache.builds, 2, "a new thickness did not rebuild");
    }

    /// The depth-first search meets particle 3 first over the long way (0-2-3, length 4)
    /// and later over the short way (0-1-3, length 2); only the shorter distance lets it
    /// reach particle 4 (2 + 2 < 9/2 < 4 + 2). A search that keeps the first distance
    /// leaves 4 out.
    #[test]
    fn a_shorter_way_found_later_replaces_the_first_distance() {
        let l = Fix128::from_int;
        let c = graph(
            5,
            &[
                (0, 1, l(1)),
                (0, 2, l(1)),
                (2, 3, l(3)),
                (1, 3, l(1)),
                (3, 4, l(2)),
            ],
        );
        let lists = c.rest_geodesic_lists(Fix128::from_ratio(9, 2));
        assert_eq!(lists[0], vec![0, 1, 2, 3, 4]);
    }

    /// The search meets particle 3 first over the short way (0-3, length 1) and later
    /// over a longer one (0-2-3, length 4); keeping the shorter distance reaches particle
    /// 4 (1 + 2 < 9/2), a search that takes the later distance leaves it out. Particle 1
    /// has no edge.
    #[test]
    fn a_longer_way_found_later_keeps_the_first_distance() {
        let l = Fix128::from_int;
        let c = graph(5, &[(0, 3, l(1)), (0, 2, l(1)), (2, 3, l(3)), (3, 4, l(2))]);
        let lists = c.rest_geodesic_lists(Fix128::from_ratio(9, 2));
        assert_eq!(lists[0], vec![0, 2, 3, 4]);
        assert_eq!(lists[1], vec![1]);
    }

    /// Two coincident particles joined by a zero-length edge (a mesh with a repeated
    /// vertex): each is at distance 0 from the other, and the search ends. A search that
    /// also takes an equal distance as an improvement goes back and forth forever, so the
    /// lists are built on a thread and waited for.
    #[test]
    fn a_zero_length_edge_ends_the_search() {
        let c = graph(2, &[(0, 1, Fix128::ZERO)]);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(c.rest_geodesic_lists(Fix128::ONE));
        });
        let lists = rx
            .recv_timeout(std::time::Duration::from_secs(20))
            .expect("the near lists were not built within 20 s");
        assert_eq!(lists, vec![vec![0, 1], vec![0, 1]]);
    }

    /// A triangle in `y = 0` and particle 3 a quarter above it (inside its outline).
    fn over_a_triangle(height: i64) -> Cloth {
        bare(
            &[(0, 0, 0), (32, 0, 0), (0, 0, 32), (8, height, 8)],
            &[[0, 1, 2]],
        )
    }

    /// A correction that creates no crossing is applied whole: the accumulated `delta`
    /// over the `hits` (two here), times `omega`; a pinned particle of the contact stays
    /// out (not moved, not counted, not marked moving) and every touched entry is cleared.
    #[test]
    fn a_free_correction_is_applied_whole_and_the_pinned_particle_stays_out() {
        let mut c = over_a_triangle(2);
        c.inv_masses[0] = Fix128::ZERO;
        let edges = c.mesh_edges();
        let mut delta = vec![Vec3Fix::ZERO; 4];
        let mut hits = vec![0u32; 4];
        delta[3] = eighths(0, 16, 0);
        hits[3] = 2;
        delta[0] = eighths(0, 8, 0);
        hits[0] = 1;
        let mut moving = vec![false; 4];
        let before = c.positions.clone();
        let moved = c.apply_clipped(
            &[3, 0],
            &mut delta,
            &mut hits,
            Fix128::from_ratio(1, 8),
            &edges,
            Fix128::from_ratio(1, 2),
            &mut moving,
        );
        assert_eq!(moved, 1, "moved vertices");
        assert_eq!(
            c.positions[3],
            before[3] + eighths(0, 4, 0),
            "delta / hits * omega"
        );
        assert_eq!(
            c.positions[..3],
            before[..3],
            "the pinned particle or the face moved"
        );
        assert_eq!(moving, vec![false, false, false, true]);
        assert_eq!(hits, vec![0; 4], "hits not cleared");
        assert_eq!(delta, vec![Vec3Fix::ZERO; 4], "delta not cleared");
        assert_eq!(c.self_contact_stats().clipped_corrections, 0);
    }

    /// A correction whose every move is exactly zero (a contact touched, `delta` 0) moves
    /// nothing and is not counted, so a pass made only of such corrections ends the
    /// separation; its vertices are still marked moving (the cluster stage's selection
    /// is as before) and the entries are cleared. With one nonzero move beside a zero one
    /// the correction counts the nonzero move alone.
    #[test]
    fn a_correction_of_zero_moves_is_not_counted() {
        let mut c = over_a_triangle(2);
        let edges = c.mesh_edges();
        let mut delta = vec![Vec3Fix::ZERO; 4];
        let mut hits = vec![0u32; 4];
        hits[3] = 1;
        hits[0] = 2;
        let mut moving = vec![false; 4];
        let before = c.positions.clone();
        let moved = c.apply_clipped(
            &[3, 0],
            &mut delta,
            &mut hits,
            Fix128::from_ratio(1, 8),
            &edges,
            Fix128::ONE,
            &mut moving,
        );
        assert_eq!(moved, 0, "zero moves counted as corrections");
        assert_eq!(c.positions, before, "a zero correction moved the cloth");
        assert_eq!(moving, vec![true, false, false, true]);
        assert_eq!(hits, vec![0; 4], "hits not cleared");
        delta[3] = eighths(0, 1, 0);
        hits[3] = 1;
        hits[0] = 1;
        let moved = c.apply_clipped(
            &[3, 0],
            &mut delta,
            &mut hits,
            Fix128::from_ratio(1, 8),
            &edges,
            Fix128::ONE,
            &mut moving,
        );
        assert_eq!(moved, 1, "the nonzero move alone counts");
        assert_eq!(c.positions[3], before[3] + eighths(0, 1, 0));
        assert_eq!(c.positions[0], before[0]);
    }

    /// Every free vertex of the contact gets its own correction: with two free vertices
    /// (particle 3 and face corner 0, both moved up, the face staying below the particle)
    /// both are applied and both are marked moving, not only the first one listed.
    #[test]
    fn each_free_vertex_of_a_contact_is_corrected() {
        let mut c = over_a_triangle(2);
        let edges = c.mesh_edges();
        let mut delta = vec![Vec3Fix::ZERO; 4];
        let mut hits = vec![0u32; 4];
        delta[3] = eighths(0, 4, 0);
        hits[3] = 1;
        delta[0] = eighths(0, 1, 0);
        hits[0] = 1;
        let mut moving = vec![false; 4];
        let before = c.positions.clone();
        let moved = c.apply_clipped(
            &[3, 0],
            &mut delta,
            &mut hits,
            Fix128::from_ratio(1, 8),
            &edges,
            Fix128::ONE,
            &mut moving,
        );
        assert_eq!(moved, 2, "moved vertices");
        assert_eq!(c.positions[3], before[3] + eighths(0, 4, 0), "particle 3");
        assert_eq!(c.positions[0], before[0] + eighths(0, 1, 0), "corner 0");
        assert_eq!(c.positions[1..3], before[1..3], "corners 1 and 2 moved");
        assert_eq!(moving, vec![true, false, false, true]);
        assert_eq!(c.self_contact_stats().clipped_corrections, 0);
    }

    /// A correction that pierces the face below even at a sixteenth (particle 1/32 above
    /// it, moved 1 down) is dropped: the particle goes back, nothing is marked moving, the
    /// drop is counted once and the entries are cleared.
    #[test]
    fn a_correction_that_pierces_at_every_halving_is_dropped_and_counted() {
        let mut c = over_a_triangle(0);
        c.positions[3] =
            c.positions[3] + Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(1, 32), Fix128::ZERO);
        let edges = c.mesh_edges();
        let mut delta = vec![Vec3Fix::ZERO; 4];
        let mut hits = vec![0u32; 4];
        delta[3] = eighths(0, -8, 0);
        hits[3] = 1;
        let mut moving = vec![false; 4];
        let before = c.positions.clone();
        let moved = c.apply_clipped(
            &[3],
            &mut delta,
            &mut hits,
            Fix128::from_ratio(1, 8),
            &edges,
            Fix128::ONE,
            &mut moving,
        );
        assert_eq!(moved, 0, "moved vertices");
        assert_eq!(c.positions, before, "a dropped correction moved the cloth");
        assert_eq!(moving, vec![false; 4]);
        assert_eq!(hits, vec![0; 4]);
        assert_eq!(delta, vec![Vec3Fix::ZERO; 4]);
        assert_eq!(c.self_contact_stats().clipped_corrections, 1);
    }

    /// Edge 0-1 along z over edge 2-3 along x, moved down from `y = 1` to `y = end / 8`
    /// (the cloth holds the end positions, `old` the start of 0 and 1).
    fn edge_over_edge(end: i64) -> (Cloth, Vec<(usize, Vec3Fix, Vec3Fix)>) {
        let c = bare(&[(0, end, -16), (0, end, 16), (-16, 0, 0), (16, 0, 0)], &[]);
        let old = vec![
            (0, eighths(0, 8, -16), Vec3Fix::ZERO),
            (1, eighths(0, 8, 16), Vec3Fix::ZERO),
        ];
        (c, old)
    }

    /// Moving an edge through another is a crossing; stopping exactly on it (gap 0) or
    /// short of it is not.
    #[test]
    fn an_edge_moved_through_another_is_a_crossing_and_one_stopped_on_it_is_not() {
        let t = Fix128::from_ratio(1, 8);
        let edges = [[0u32, 1], [2, 3]];
        for (end, crossing) in [(-8, true), (0, false), (4, false)] {
            let (c, old) = edge_over_edge(end);
            assert_eq!(
                c.move_creates_crossing(&old, t, &edges),
                crossing,
                "end y = {end}/8"
            );
        }
    }

    #[test]
    fn edges_share_a_vertex_exactly_when_an_end_is_common() {
        let e = [3u32, 5];
        for (f, shared) in [
            ([3u32, 5], true),
            ([3, 9], true),
            ([9, 3], true),
            ([5, 9], true),
            ([9, 5], true),
            ([5, 3], true),
            ([7, 9], false),
        ] {
            assert_eq!(edges_share_a_vertex(&e, &f), shared, "{e:?} {f:?}");
        }
    }

    #[test]
    fn an_edge_moved_has_an_end_among_the_moved_vertices() {
        let z = Vec3Fix::ZERO;
        let old = [(3usize, z, z), (8, z, z)];
        for (e, moved) in [
            ([3u32, 4], true),
            ([4, 3], true),
            ([8, 1], true),
            ([1, 8], true),
            ([1, 4], false),
        ] {
            assert_eq!(edge_moved(&old, &e), moved, "{e:?}");
        }
        assert!(!edge_moved(&[], &[3, 4]), "nothing moved");
    }
}

/// [`damping_over`]: the retention per reference step raised to the number of reference
/// steps, and a retention outside `(0, 1]` used as it is.
#[cfg(test)]
mod damping_unit_tests {
    use super::*;

    fn close(a: Fix128, b: f64) -> bool {
        (a.to_f64() - b).abs() < 1e-12
    }

    /// oracle: 0.5 per 1/60 s over 1/30 s is 0.5^2 = 0.25; one reference step keeps 0.5
    #[test]
    fn half_retention_over_two_reference_steps_is_a_quarter() {
        let half = Fix128::from_ratio(1, 2);
        let two_steps = Fix128::from_ratio(1, 30);
        assert!(
            close(damping_over(half, two_steps), 0.25),
            "{}",
            damping_over(half, two_steps).to_f64()
        );
        assert_eq!(damping_over(half, damping_reference_dt()), half);
    }

    /// a retention at or below 0 is used per step as it is (no power of it is taken)
    #[test]
    fn a_non_positive_retention_is_used_as_it_is() {
        let two_steps = Fix128::from_ratio(1, 30);
        let neg = Fix128::from_ratio(-1, 2);
        assert_eq!(damping_over(neg, two_steps), neg);
        assert_eq!(damping_over(Fix128::ZERO, two_steps), Fix128::ZERO);
    }

    /// a retention above 1 is used per step as it is (1.5 over two steps stays 1.5, not 2.25)
    #[test]
    fn a_retention_above_one_is_used_as_it_is() {
        let more = Fix128::from_ratio(3, 2);
        assert_eq!(damping_over(more, Fix128::from_ratio(1, 30)), more);
    }

    /// a retention of exactly 1 stays 1 for any step width, whether taken as a power or as
    /// it is: why `damping > ONE` and `damping >= ONE` give the same result
    #[test]
    fn a_retention_of_one_stays_one_for_any_step() {
        for (n, d) in [(1, 30), (1, 120), (7, 60), (1, 7), (0, 1), (-1, 60)] {
            assert_eq!(
                damping_over(Fix128::ONE, Fix128::from_ratio(n, d)),
                Fix128::ONE,
                "{n}/{d}"
            );
        }
    }
}

/// Tests of the forces of the predict step and the compliance of the stretch solve: each case
/// compares with a closed form a mutation of the step's arithmetic would change
#[cfg(test)]
mod predict_and_stretch_unit_tests {
    use super::*;

    fn close(a: Fix128, b: f64) -> bool {
        (a.to_f64() - b).abs() < 1e-12
    }

    /// 2×2 sheet of side 1 with one substep per step, gravity off and no velocity damping: a
    /// motion that is the same for every particle leaves every constraint exactly satisfied, so
    /// the step is the predict step alone
    fn sheet(mass_per_particle: Fix128) -> Cloth {
        let mut c = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::ONE,
            Fix128::ONE,
            2,
            2,
            mass_per_particle,
        );
        c.config.gravity = Vec3Fix::ZERO;
        c.config.substeps = 1;
        c.config.damping = Fix128::ONE;
        c
    }

    /// oracle: a constant force F on a particle of mass m, from rest, moves it by (F/m)·h² in one
    /// symplectic Euler step of width h (v = (F/m)·h, then x += v·h). The wind is a force:
    /// F = (1, 0, 0) on m = 2 over h = 1/4 moves each particle by 0.5/16 along x
    #[test]
    fn wind_moves_a_particle_by_force_over_mass() {
        let mut c = sheet(Fix128::from_int(2));
        c.wind = Vec3Fix::new(Fix128::ONE, Fix128::ZERO, Fix128::ZERO);
        let before = c.positions.clone();
        c.step(Fix128::from_ratio(1, 4));
        for (a, b) in before.iter().zip(&c.positions) {
            let d = *b - *a;
            assert!(close(d.x, 0.5 / 16.0), "x moved {}", d.x.to_f64());
            assert!(close(d.y, 0.0) && close(d.z, 0.0), "moved off x");
        }
    }

    /// oracle: an undamped spring of stiffness k on a particle of mass m oscillates at
    /// ω = sqrt(k/m): from offset e0 at rest, e(h) = e0·cos(ω·h). A tether with stiffness 4 and no
    /// damping on m = 1 over h = 1/4: e = 0.1·cos(0.5). A tether with only a stiffness is a tether
    #[test]
    fn a_tether_with_stiffness_alone_pulls_toward_rest() {
        let mut c = sheet(Fix128::ONE);
        c.set_rest_tether(Fix128::from_int(4), Fix128::ZERO);
        let rest = c.positions.clone();
        let e0 = Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(1, 10), Fix128::ZERO);
        for p in &mut c.positions {
            *p = *p + e0;
        }
        c.step(Fix128::from_ratio(1, 4));
        // 0.1·cos(0.5), cos(0.5) = 0.877582561890372716… (the crate bans platform libm in tests)
        let expect = 0.087_758_256_189_037_28;
        for (r, p) in rest.iter().zip(&c.positions) {
            let e = *p - *r;
            assert!(
                close(e.y, expect),
                "offset {} (expected {expect})",
                e.y.to_f64()
            );
        }
    }

    /// oracle: a damper of coefficient c alone on a particle of mass m slows it as
    /// v(t) = v0·e^(−(c/m)·t), so it travels v0·(1 − e^(−(c/m)·h))/(c/m) in a step of width h.
    /// Damping 2 on m = 1, v0 = 1, h = 1/4: (1 − e^(−0.5))/2 (an undamped particle travels 0.25).
    /// A tether with only a damping is a tether
    #[test]
    fn a_tether_with_damping_alone_slows_the_particle() {
        let mut c = sheet(Fix128::ONE);
        c.set_rest_tether(Fix128::ZERO, Fix128::from_int(2));
        let before = c.positions.clone();
        for v in &mut c.velocities {
            *v = Vec3Fix::new(Fix128::ONE, Fix128::ZERO, Fix128::ZERO);
        }
        c.step(Fix128::from_ratio(1, 4));
        // (1 − e^(−0.5))/2, e^(−0.5) = 0.606530659712633423… (the crate bans platform libm in tests)
        let expect = 0.196_734_670_143_683_3;
        for (a, b) in before.iter().zip(&c.positions) {
            let d = *b - *a;
            assert!(
                close(d.x, expect),
                "travelled {} (expected {expect})",
                d.x.to_f64()
            );
        }
    }

    /// oracle: one XPBD pass from λ = 0 (Macklin, Müller, Chentanez 2016, eq. 18) moves each end
    /// of an edge of rest length L, stretched to d between particles of inverse mass w, by
    /// w·(d − L)/(2w + α/h²) toward the other end. α = 1/4, h = 1/2 (α/h² = 1), w = 1, d − L = 1:
    /// 1/3 per end
    #[test]
    fn a_compliant_edge_moves_each_end_by_the_xpbd_step() {
        let mut c = sheet(Fix128::ONE);
        c.config.stretch_compliance = Fix128::from_ratio(1, 4);
        c.edge_constraints = vec![EdgeConstraint {
            i0: 0,
            i1: 1,
            rest_length: Fix128::ONE,
        }];
        c.positions[0] = Vec3Fix::ZERO;
        c.positions[1] = Vec3Fix::new(Fix128::from_int(2), Fix128::ZERO, Fix128::ZERO);
        c.solve_edge_constraints(Fix128::from_ratio(1, 2));
        assert!(
            close(c.positions[0].x, 1.0 / 3.0),
            "{}",
            c.positions[0].x.to_f64()
        );
        assert!(
            close(c.positions[1].x, 2.0 - 1.0 / 3.0),
            "{}",
            c.positions[1].x.to_f64()
        );
    }
}

#[cfg(test)]
#[path = "cloth_killing_tests.rs"]
mod killing_tests;

// ALLOW-DEAD: continuous collision detection and its oracles land first; the next change wires it into the offender test and the frame repair
#[allow(
    dead_code,
    reason = "continuous collision detection lands with its oracles before the offender test and the repair call it"
)]
#[path = "cloth_ccd.rs"]
mod ccd;

// ALLOW-DEAD: the contour energy and its gradient land with their oracle first; the carried-key repair step calls them next
#[allow(
    dead_code,
    reason = "the contour gradient lands with its oracle before the carried-key repair step calls it"
)]
#[path = "cloth_contour.rs"]
mod contour;

#[path = "cloth_edge_meet.rs"]
mod edge_meet;

/// Pinned particles written between steps are swept inside the step (the pin paths of
/// [`Cloth::take_pin_paths`]): the crumple's raw boundary writes cross nothing along the
/// path the step simulates.
#[cfg(all(test, feature = "std"))]
mod pin_path_tests {
    use super::*;
    use std::eprintln;

    /// Sampled vertex–triangle crossings of one straight segment `a → b` of the simulated
    /// path, with the counter of [`Cloth::sampled_vf_crossings`] (exact side and inside
    /// tests at `t = k / samples`). A pair whose bracketing samples disagree on "inside"
    /// at a side change is a refusal at that `samples`; the segment is recounted with
    /// `samples` doubled, from 64 up to 1024. Returns (crossings, refusals left, samples
    /// used). Pairs whose swept boxes do not overlap are skipped (no crossing is possible).
    fn segment_crossings(
        triangles: &[[usize; 3]],
        a: &[Vec3Fix],
        b: &[Vec3Fix],
    ) -> (usize, usize, u32) {
        let vmin = |u: Vec3Fix, v: Vec3Fix| {
            Vec3Fix::new(
                if u.x < v.x { u.x } else { v.x },
                if u.y < v.y { u.y } else { v.y },
                if u.z < v.z { u.z } else { v.z },
            )
        };
        let vmax = |u: Vec3Fix, v: Vec3Fix| {
            Vec3Fix::new(
                if u.x > v.x { u.x } else { v.x },
                if u.y > v.y { u.y } else { v.y },
                if u.z > v.z { u.z } else { v.z },
            )
        };
        let lo = |i: usize| vmin(a[i], b[i]);
        let hi = |i: usize| vmax(a[i], b[i]);
        let mut samples = 64u32;
        loop {
            let (mut crossings, mut refusals) = (0usize, 0usize);
            for p in 0..a.len() {
                let (plo, phi) = (lo(p), hi(p));
                for t in triangles {
                    if t.contains(&p) {
                        continue;
                    }
                    let tlo = vmin(vmin(lo(t[0]), lo(t[1])), lo(t[2]));
                    let thi = vmax(vmax(hi(t[0]), hi(t[1])), hi(t[2]));
                    if phi.x < tlo.x
                        || phi.y < tlo.y
                        || phi.z < tlo.z
                        || plo.x > thi.x
                        || plo.y > thi.y
                        || plo.z > thi.z
                    {
                        continue;
                    }
                    let mut last: Option<(i8, bool)> = None;
                    for k in 0..=samples {
                        let at = |i: usize| scaled_sample(a[i], b[i], k, samples);
                        let (side, inside) =
                            exact_vf_probe_scaled(&at(p), &at(t[0]), &at(t[1]), &at(t[2]));
                        if side == 0 {
                            continue;
                        }
                        if let Some((s0, in0)) = last {
                            if s0 != side {
                                if in0 != inside {
                                    refusals += 1;
                                } else if inside {
                                    crossings += 1;
                                }
                            }
                        }
                        last = Some((side, inside));
                    }
                }
            }
            if refusals == 0 || samples >= 1024 {
                return (crossings, refusals, samples);
            }
            samples *= 2;
        }
    }

    /// One crumple frame on the simulated path: crossings and refusals summed over its
    /// segments, the largest `samples` a segment needed, and the strict end-pose pierces.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct PathFrame {
        frame: usize,
        /// The chord from the previous frame end to this end (the motion the frame-end
        /// self-contact works on): crossings, refusals, samples used.
        chord: (usize, usize, u32),
        crossings: usize,
        refusals: usize,
        max_samples: u32,
        segments: usize,
    }

    /// The 9x9 crumple with raw pin writes (as `tests/analytic_self_contact.rs`), measured
    /// along the simulated path: the previous frame's end, every substep boundary
    /// ([`subframe_probe`]), and this frame's end.
    fn crumple_on_path(steps: usize) -> Vec<PathFrame> {
        const RES: usize = 9;
        let mut cloth = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::from_int(8),
            Fix128::from_int(8),
            RES,
            RES,
            Fix128::from_ratio(1, 100),
        );
        cloth.config.self_collision = true;
        cloth.config.self_collision_distance = Fix128::from_ratio(5, 100);
        let bump = Fix128::from_ratio(1, 8);
        cloth.positions[4 * RES + 4].y = bump;
        cloth.prev_positions[4 * RES + 4].y = bump;
        let pinned = |i: usize| {
            let (r, c) = (i / RES, i % RES);
            r == 0 || c == 0 || r == RES - 1 || c == RES - 1
        };
        let rest = cloth.positions.clone();
        for i in 0..RES * RES {
            if pinned(i) {
                cloth.inv_masses[i] = Fix128::ZERO;
            }
        }
        let dt = Fix128::from_ratio(1, 60);
        let center = Fix128::from_int(4);
        let total = Fix128::from_int(steps as i64);
        let mut prev_end = cloth.positions.clone();
        let mut rows = Vec::with_capacity(steps);
        for s in 0..steps {
            let shrink =
                Fix128::ONE - Fix128::from_ratio(7, 8) * Fix128::from_int(s as i64) / total;
            for (i, r) in rest.iter().enumerate() {
                if pinned(i) {
                    cloth.positions[i].x = center + (r.x - center) * shrink;
                    cloth.positions[i].z = center + (r.z - center) * shrink;
                }
            }
            zone_probe::take_stalls();
            zone_probe::take_moving_pins();
            cloth.step(dt);
            eprintln!(
                "frame {s}: zone stalls {}, zone rounds holding a pin off its start {}",
                zone_probe::take_stalls(),
                zone_probe::take_moving_pins()
            );
            let mut poses = vec![prev_end.clone()];
            poses.extend(subframe_probe::take());
            poses.push(cloth.positions.clone());
            let mut row = PathFrame {
                frame: s,
                chord: segment_crossings(&cloth.triangles, &prev_end, &cloth.positions),
                crossings: 0,
                refusals: 0,
                max_samples: 0,
                segments: poses.len() - 1,
            };
            for w in poses.windows(2) {
                let (c, r, k) = segment_crossings(&cloth.triangles, &w[0], &w[1]);
                row.crossings += c;
                row.refusals += r;
                row.max_samples = row.max_samples.max(k);
            }
            eprintln!("{row:?}");
            prev_end = cloth.positions.clone();
            rows.push(row);
        }
        rows
    }

    /// The crumple's raw boundary writes are swept inside each step: along the simulated
    /// path (previous end, each substep boundary, this end; every segment sampled with
    /// exact side and inside tests), no vertex passes through a triangle in any of the 20
    /// frames, and no segment is refused (a refusal is not a 0). Today without the pin
    /// paths the writes jump at the frame start and the crumple ends pierced at frames
    /// 17-19 (5, 10, 15 strict pierces).
    #[test]
    fn the_crumple_pin_writes_cross_nothing_along_the_simulated_path() {
        let rows = crumple_on_path(20);
        assert_eq!(rows.len(), 20);
        assert!(
            rows.iter().all(|r| r.segments >= 2),
            "no substep pose was recorded"
        );
        let bad: Vec<_> = rows
            .iter()
            .filter(|r| r.crossings + r.refusals > 0)
            .collect();
        assert!(
            bad.is_empty(),
            "frames crossing on the path or refused: {bad:?}"
        );
    }
}

#[cfg(test)]
mod settle_tests {
    use super::*;

    fn sheet() -> Cloth {
        let mut c = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::ONE,
            Fix128::ONE,
            3,
            3,
            Fix128::from_ratio(1, 100),
        );
        c.config.gravity = Vec3Fix::ZERO;
        c.set_rest_tether(Fix128::ONE, Fix128::ZERO);
        c
    }

    /// The reset contract (oracle: the doc of `settle_to_rest`): every particle, pinned
    /// ones included, at its rest position with zero velocity, nothing pending, all 9
    /// particles of the 3 × 3 sheet counted once; the pinned particle keeps its pin and
    /// stays at rest through the next step (no path is swept, no jump is counted).
    #[test]
    fn settle_to_rest_puts_every_particle_at_rest_with_nothing_pending() {
        let mut c = sheet();
        c.pin(0);
        let rest = c.rest_positions().to_vec();
        let off = Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(1, 10), Fix128::ZERO);
        for p in &mut c.positions {
            *p = *p + off;
        }
        c.velocities[4] = off;
        assert_eq!(c.pending_writes().len(), 9, "every particle written");
        assert!(c.settle_to_rest());
        assert_eq!(c.positions, rest);
        assert_eq!(c.prev_positions, rest);
        assert!(c.velocities.iter().all(|v| *v == Vec3Fix::ZERO));
        assert!(c.pending_writes().is_empty(), "nothing left pending");
        assert_eq!(c.self_contact_stats().settle_writes, 9);
        assert!(c.inv_masses[0].is_zero(), "the pin is kept");
        c.step(Fix128::from_ratio(1, 60));
        assert_eq!(c.positions[0], rest[0], "the pinned particle stays at rest");
        let st = c.self_contact_stats();
        assert_eq!((st.raw_free_jumps, st.pin_teleports), (0, 0));
        assert!(c.settle_to_rest());
        assert_eq!(c.self_contact_stats().settle_writes, 18, "counted per call");
    }

    /// A cloth with no rest shape is not settled: nothing is written or counted.
    #[test]
    fn settle_to_rest_without_a_rest_shape_writes_nothing() {
        let mut c = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::ONE,
            Fix128::ONE,
            3,
            3,
            Fix128::from_ratio(1, 100),
        );
        let before = c.positions.clone();
        assert!(!c.settle_to_rest());
        assert_eq!(c.positions, before);
        assert_eq!(c.self_contact_stats().settle_writes, 0);
    }
}

/// [`Cloth::move_pin`]: what it writes, what it refuses, and that the step does not read
/// the record (item 35 step 2: an API move and a raw write of the same point are the same
/// step, bit for bit; the record only differs in the state until the step clears it).
#[cfg(all(test, feature = "std"))]
mod move_pin_tests {
    use super::*;

    const RES: usize = 6;

    fn grid(self_collision: bool) -> Cloth {
        let mut c = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::from_int(5),
            Fix128::from_int(5),
            RES,
            RES,
            Fix128::from_ratio(1, 100),
        );
        c.config.self_collision = self_collision;
        c.config.self_collision_distance = Fix128::from_ratio(5, 100);
        c.positions[2 * RES + 3].y = Fix128::from_ratio(1, 8);
        c.prev_positions[2 * RES + 3].y = Fix128::from_ratio(1, 8);
        for i in 0..RES * RES {
            if is_boundary(i) {
                c.inv_masses[i] = Fix128::ZERO;
            }
        }
        c
    }

    fn is_boundary(i: usize) -> bool {
        let (r, k) = (i / RES, i % RES);
        r == 0 || k == 0 || r == RES - 1 || k == RES - 1
    }

    /// Frame `s` of 30: every boundary particle pulled toward the centre, as the crumple.
    fn boundary_target(rest: Vec3Fix, s: usize) -> Vec3Fix {
        let c = Fix128::from_ratio(5, 2);
        let k = Fix128::ONE
            - Fix128::from_ratio(3, 4) * Fix128::from_int(s as i64) / Fix128::from_int(30);
        Vec3Fix::new(c + (rest.x - c) * k, rest.y, c + (rest.z - c) * k)
    }

    /// The twin: one cloth driven by raw writes of `positions`, one by `move_pin` with the
    /// same points, with self-contact off and on. Every frame both end with the same
    /// positions, previous positions, velocities and state bytes (the step does not read
    /// the record); between the writes and the step they differ only in the record.
    #[test]
    fn a_move_pin_steps_as_the_raw_write_of_the_same_point() {
        let dt = Fix128::from_ratio(1, 60);
        let mut frames = 0usize;
        for self_collision in [false, true] {
            let (mut raw, mut api) = (grid(self_collision), grid(self_collision));
            let rest = raw.positions.clone();
            for s in 1..=30 {
                for (i, r) in rest.iter().enumerate() {
                    if is_boundary(i) {
                        let to = boundary_target(*r, s);
                        raw.positions[i] = to;
                        api.move_pin(i, to).expect("boundary particles are pinned");
                    }
                }
                assert_eq!(raw.positions, api.positions, "frame {s}: the writes");
                assert!(raw.pin_moves().is_empty());
                assert_eq!(
                    api.pin_moves().len(),
                    4 * (RES - 1),
                    "one entry per particle"
                );
                assert_ne!(raw.state_bytes(), api.state_bytes(), "the record is state");
                raw.step(dt);
                api.step(dt);
                assert!(api.pin_moves().is_empty(), "frame {s}: the step clears it");
                assert_eq!(raw.positions, api.positions, "frame {s} ({self_collision})");
                assert_eq!(raw.prev_positions, api.prev_positions, "frame {s}");
                assert_eq!(raw.velocities, api.velocities, "frame {s}");
                assert_eq!(raw.state_bytes(), api.state_bytes(), "frame {s}: state");
                frames += 1;
            }
            let moved = (0..RES * RES)
                .filter(|&i| !is_boundary(i) && raw.positions[i] != rest[i])
                .count();
            assert!(
                moved > 0,
                "the free particles moved: the twin compares a motion"
            );
        }
        assert_eq!(frames, 60);
    }

    /// On `Err` nothing is written: an index out of range and a free particle.
    #[test]
    fn a_refused_move_writes_nothing() {
        let mut c = grid(false);
        let before = c.state_bytes();
        let n = c.particle_count();
        let to = Vec3Fix::new(Fix128::ONE, Fix128::ONE, Fix128::ONE);
        assert_eq!(
            c.move_pin(n, to),
            Err(PinMoveError::OutOfRange { index: n, count: n })
        );
        let free = 2 * RES + 2;
        assert!(!is_boundary(free));
        assert_eq!(
            c.move_pin(free, to),
            Err(PinMoveError::NotPinned { index: free })
        );
        assert_eq!(c.state_bytes(), before, "a refused move wrote");
        assert!(c.pin_moves().is_empty());
    }

    /// A second move of the same particle replaces its target (one entry, the last
    /// target); entries stay ascending whatever the call order.
    #[test]
    fn a_second_move_replaces_the_target() {
        let mut c = grid(false);
        let (a, b) = (
            Vec3Fix::new(Fix128::ONE, Fix128::ZERO, Fix128::ZERO),
            Vec3Fix::new(Fix128::from_int(2), Fix128::ZERO, Fix128::ZERO),
        );
        c.move_pin(5, a).unwrap();
        c.move_pin(1, a).unwrap();
        c.move_pin(5, b).unwrap();
        assert_eq!(c.pin_moves(), &[(1, a), (5, b)]);
        assert_eq!(c.positions[5], b);
    }

    /// A cloth never stepped has its built pose as the last step's end (the constructors
    /// record it), so a move before the first step is swept from there as a raw write is,
    /// and the two step alike.
    #[test]
    fn before_the_first_step_a_move_is_the_raw_write_of_the_same_point() {
        let built = || {
            let mut c = Cloth::new_grid(
                Vec3Fix::ZERO,
                Fix128::from_int(5),
                Fix128::from_int(5),
                RES,
                RES,
                Fix128::from_ratio(1, 100),
            );
            c.config.self_collision = true;
            c.config.self_collision_distance = Fix128::from_ratio(5, 100);
            c.pin(0);
            c
        };
        let to = Vec3Fix::new(Fix128::ONE, Fix128::ONE, Fix128::ZERO);
        let (mut moved, mut written) = (built(), built());
        let start = moved.positions[0];
        moved.move_pin(0, to).unwrap();
        written.positions[0] = to;
        assert_eq!(moved.pending_writes(), vec![(0, start)]);
        assert_eq!(written.pending_writes(), moved.pending_writes());
        for _ in 0..3 {
            moved.step(Fix128::from_ratio(1, 60));
            written.step(Fix128::from_ratio(1, 60));
            assert_eq!(moved.state_bytes(), written.state_bytes());
        }
        assert_eq!(moved.positions[0], to);
    }

    /// `teleport_pins` and `settle_to_rest` write the particles themselves, so the
    /// targets the API gave them are dropped (the others stay).
    #[test]
    fn a_teleport_or_a_settle_drops_the_targets_it_overwrites() {
        let mut c = grid(false);
        // the grid as built is its rest shape (settle refuses a cloth without one)
        let rest = c.positions.clone();
        c.set_rest_positions(&rest).unwrap();
        let a = Vec3Fix::new(Fix128::ONE, Fix128::ZERO, Fix128::ZERO);
        c.move_pin(0, a).unwrap();
        c.move_pin(1, a).unwrap();
        c.teleport_pins(&[(0, a)]);
        assert_eq!(c.pin_moves(), &[(1, a)]);
        assert!(c.settle_to_rest());
        assert!(c.pin_moves().is_empty());
        assert_eq!(c.positions, rest);
    }
}

#[cfg(all(test, feature = "std"))]
mod pin_velocity_tests {
    use super::*;
    use crate::touch::{Hand, Touch};

    fn sheet() -> Cloth {
        let mut c = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::ONE,
            Fix128::ONE,
            3,
            3,
            Fix128::from_ratio(1, 100),
        );
        c.config.gravity = Vec3Fix::ZERO;
        c.set_rest_tether(Fix128::ONE, Fix128::ZERO);
        c
    }

    fn dt() -> Fix128 {
        Fix128::from_ratio(1, 60)
    }

    fn d() -> Vec3Fix {
        Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(1, 50), Fix128::ZERO)
    }

    /// The sweep moves positions only; the velocity of a pinned particle is the writer's,
    /// then damped by the frame as on main (0 stays 0). Written 0 by the
    /// sheet, moved in one frame and held still for 4: 0 after every step and at release.
    #[test]
    fn a_pin_moved_then_held_still_keeps_the_writers_zero_velocity() {
        let mut c = sheet();
        c.pin(0);
        c.positions[0] = c.positions[0] + d();
        c.step(dt());
        assert_eq!(c.velocities[0], Vec3Fix::ZERO, "the moving frame");
        for k in 1..=4 {
            c.step(dt());
            assert_eq!(c.velocities[0], Vec3Fix::ZERO, "still frame {k}");
        }
        c.unpin(0);
        assert_eq!(c.velocities[0], Vec3Fix::ZERO, "at release");
    }

    #[test]
    fn a_particle_moved_then_pinned_in_one_frame_ends_at_the_write_with_its_velocity() {
        let mut c = sheet();
        c.step(dt());
        let (at, vel) = (c.positions[4] + d() + d(), c.velocities[4]);
        c.positions[4] = c.positions[4] + d();
        c.positions[4] = c.positions[4] + d();
        c.pin(4);
        c.step(dt());
        assert_eq!(c.positions[4], at);
        assert_eq!(c.velocities[4], vel);
    }

    /// Release twins through the hand (the drag writes the point and sets its velocity to 0,
    /// src/touch.rs). (i) drag, one still frame, release: 0. (ii) drag in the last frame
    /// before the release (the point is still pinned when that frame is stepped): 0, the
    /// drag's value; main gives 0 for both (the pinned velocity is never updated there).
    #[test]
    fn a_dragged_point_is_released_with_the_drags_zero_velocity() {
        let at = |x: i64, y: i64| {
            Vec3Fix::new(
                Fix128::from_ratio(x, 10),
                Fix128::from_ratio(y, 10),
                Fix128::ZERO,
            )
        };
        // (i)
        let mut bodies = vec![sheet()];
        let mut hand = Hand::new(Fix128::from_ratio(1, 2));
        assert!(hand.apply(&mut bodies, &Touch::grab(0, at(1, 0))));
        hand.apply(&mut bodies, &Touch::drag(at(0, 2)));
        bodies[0].step(dt());
        bodies[0].step(dt());
        hand.apply(&mut bodies, &Touch::Release);
        assert_eq!(
            bodies[0].velocities[0],
            Vec3Fix::ZERO,
            "(i) held one still frame"
        );
        // (ii)
        let mut bodies = vec![sheet()];
        let mut hand = Hand::new(Fix128::from_ratio(1, 2));
        assert!(hand.apply(&mut bodies, &Touch::grab(0, at(1, 0))));
        hand.apply(&mut bodies, &Touch::drag(at(0, 1)));
        bodies[0].step(dt());
        hand.apply(&mut bodies, &Touch::drag(at(0, 2)));
        bodies[0].step(dt());
        hand.apply(&mut bodies, &Touch::Release);
        assert_eq!(
            bodies[0].velocities[0],
            Vec3Fix::ZERO,
            "(ii) moved in the last frame"
        );
    }

    /// The velocity written on a pinned particle (0.3, 0, 0) is kept by the sweep and damped
    /// by each frame exactly as on a tree without the sweep: the expected values are that
    /// tree's output, bit for bit (`1ec84752`, the same scene and both substep counts give the
    /// same `x`). Frames 2..=5 and 10..=11 move the pin between steps, frame 9 writes the
    /// velocity again. Restoring the velocity after the frame damping instead of before it
    /// leaves frames 2..=8 and 10..=15 undamped by one frame and fails here.
    #[test]
    fn a_written_pin_velocity_is_damped_each_frame_as_without_the_sweep() {
        const MAIN_X_LO: [u64; 16] = [
            0x4c08_3126_e978_d4fd,
            0x4b45_8cd2_0afa_2f04,
            0x4a84_dac5_b3d3_d781,
            0x49c6_1606_4911_b930,
            0x4909_39a4_f14c_6d18,
            0x484e_40bf_7401_6c00,
            0x4795_2680_193e_d900,
            0x46dd_e61d_89a2_0f26,
            0x4628_7ada_aea8_1e5b,
            0x4c08_3126_e978_d4fd,
            0x4b45_8cd2_0afa_2f04,
            0x4a84_dac5_b3d3_d781,
            0x49c6_1606_4911_b930,
            0x4909_39a4_f14c_6d18,
            0x484e_40bf_7401_6c00,
            0x4795_2680_193e_d900,
        ];
        for substeps in [1, 4] {
            let mut c = sheet();
            c.config.substeps = substeps;
            let v = Vec3Fix::new(Fix128::from_ratio(3, 10), Fix128::ZERO, Fix128::ZERO);
            c.pin(0);
            c.velocities[0] = v;
            for (f, lo) in MAIN_X_LO.iter().enumerate() {
                if f == 9 {
                    c.velocities[0] = v;
                }
                if (2..=5).contains(&f) || (10..=11).contains(&f) {
                    c.positions[0] = c.positions[0] + d();
                }
                c.step(dt());
                assert_eq!(
                    c.velocities[0],
                    Vec3Fix::new(Fix128::from_raw(0, *lo), Fix128::ZERO, Fix128::ZERO),
                    "substeps {substeps}, frame {f}"
                );
            }
        }
    }
}

#[cfg(test)]
mod vertex_half_probe {
    use super::*;

    /// Replays the 9x9 lifted crumple of tests/analytic_self_contact.rs and, per frame,
    /// splits the counter's vertex half: N = the exact moving-triangle events (current),
    /// O = the chord against the end-pose triangle (the vertex half before bb5519d7).
    fn replay(self_collision: bool, steps: usize, extra: u64) {
        const RES: usize = 9;
        let mut cloth = Cloth::new_grid(
            Vec3Fix::ZERO,
            Fix128::from_int(8),
            Fix128::from_int(8),
            RES,
            RES,
            Fix128::from_ratio(1, 100),
        );
        cloth.config.self_collision = self_collision;
        cloth.config.self_collision_distance = Fix128::from_ratio(5, 100);
        let bump = Fix128::from_ratio(1, 8) + Fix128::from_raw(0, extra);
        cloth.positions[4 * RES + 4].y = bump;
        cloth.prev_positions[4 * RES + 4].y = bump;
        let is_boundary = |i: usize| {
            let (r, c) = (i / RES, i % RES);
            r == 0 || c == 0 || r == RES - 1 || c == RES - 1
        };
        let rest = cloth.positions.clone();
        for i in 0..RES * RES {
            if is_boundary(i) {
                cloth.inv_masses[i] = Fix128::ZERO;
            }
        }
        let dt = Fix128::from_ratio(1, 60);
        let center = Fix128::from_int(4);
        let total = Fix128::from_int(steps as i64);
        let (mut new_sum, mut old_sum) = (0usize, 0usize);
        for s in 0..steps {
            let shrink =
                Fix128::ONE - Fix128::from_ratio(7, 8) * Fix128::from_int(s as i64) / total;
            for (i, r) in rest.iter().enumerate() {
                if !is_boundary(i) {
                    continue;
                }
                cloth.positions[i].x = center + (r.x - center) * shrink;
                cloth.positions[i].z = center + (r.z - center) * shrink;
            }
            let from = cloth.positions.clone();
            cloth.step(dt);
            let n = cloth.particle_count();
            // the test file's own loop (crumple_lifted_cloth): chord from[p] -> positions[p]
            // against the END-pose triangle, segment_pierces_triangle
            for (pi, &bp) in from.iter().enumerate() {
                for tri in &cloth.triangles {
                    if pi == tri[0] || pi == tri[1] || pi == tri[2] {
                        continue;
                    }
                    let q = &cloth.positions;
                    if segment_pierces_triangle(bp, q[pi], q[tri[0]], q[tri[1]], q[tri[2]])
                        .is_some()
                    {
                        let mut meter = edge_meet::Meter::default();
                        let pose = |v: usize| (from[v], cloth.positions[v]);
                        let exact = edge_meet::vertex_face_meet(
                            pose(pi),
                            pose(tri[0]),
                            pose(tri[1]),
                            pose(tri[2]),
                            &mut meter,
                        )
                        .map(|f| format!("{:?}", f.meet));
                        println!(
                            "TESTLOOP extra={extra} on={self_collision} frame={s} vertex={pi} tri={tri:?} exact={exact:?}"
                        );
                    }
                }
            }
            let before = cloth.static_self_keys(&from);
            let after = cloth.static_self_keys(&cloth.positions);
            let state: BTreeSet<SelfKey> = after.difference(&before).copied().collect();
            let scan = cloth.self_contact_frame_scan(&from, None);
            let ee: BTreeSet<SelfKey> = scan
                .keys
                .iter()
                .filter(|k| k[0] == KEY_EDGE_EDGE)
                .copied()
                .collect();
            let nvf: BTreeSet<SelfKey> = scan
                .keys
                .iter()
                .filter(|k| k[0] == KEY_VERTEX_TRIANGLE)
                .copied()
                .collect();
            let mut ovf: BTreeSet<SelfKey> = BTreeSet::new();
            for tri in &cloth.triangles {
                for i in 0..n {
                    if i == tri[0] || i == tri[1] || i == tri[2] {
                        continue;
                    }
                    let p = &cloth.positions;
                    if chord_crosses_triangle(from[i], p[i], p[tri[0]], p[tri[1]], p[tri[2]]) {
                        let mut t = [tri[0] as u32, tri[1] as u32, tri[2] as u32];
                        t.sort_unstable();
                        ovf.insert([KEY_VERTEX_TRIANGLE, i as u32, t[0], t[1], t[2], 0]);
                    }
                }
            }
            let rest_new: BTreeSet<SelfKey> = ee.union(&state).copied().collect();
            let new_set: BTreeSet<SelfKey> = nvf
                .difference(&before)
                .chain(ee.difference(&before))
                .chain(state.iter())
                .copied()
                .collect();
            let old_set: BTreeSet<SelfKey> = ovf
                .difference(&before)
                .chain(ee.difference(&before))
                .chain(state.iter())
                .copied()
                .collect();
            assert_eq!(new_set.len(), cloth.remaining_self_contact_crossings(&from));
            new_sum += new_set.len();
            old_sum += old_set.len();
            for k in new_set.difference(&old_set) {
                let (i, tri) = (k[1] as usize, [k[2] as usize, k[3] as usize, k[4] as usize]);
                let moved = tri
                    .iter()
                    .filter(|&&v| from[v] != cloth.positions[v])
                    .count();
                let pinned = tri
                    .iter()
                    .filter(|&&v| cloth.inv_masses[v] == Fix128::ZERO)
                    .count()
                    + usize::from(cloth.inv_masses[i] == Fix128::ZERO);
                let p = &cloth.positions;
                let chord_end =
                    chord_crosses_triangle(from[i], p[i], p[tri[0]], p[tri[1]], p[tri[2]]);
                let chord_start =
                    chord_crosses_triangle(from[i], p[i], from[tri[0]], from[tri[1]], from[tri[2]]);
                println!(
                    "PROBE extra={extra} on={self_collision} frame={s} NEW_ONLY {k:?} tri_vertices_moved={moved} pinned_of_4={pinned} chord_vs_end={chord_end} chord_vs_start={chord_start} in_rest={}",
                    rest_new.contains(k)
                );
            }
            for k in old_set.difference(&new_set) {
                let (i, tri) = (k[1] as usize, [k[2] as usize, k[3] as usize, k[4] as usize]);
                let mut meter = edge_meet::Meter::default();
                let pose = |v: usize| (from[v], cloth.positions[v]);
                let exact = edge_meet::vertex_face_meet(
                    pose(i),
                    pose(tri[0]),
                    pose(tri[1]),
                    pose(tri[2]),
                    &mut meter,
                )
                .map(|f| format!("{:?}", f.meet));
                let pinned = tri
                    .iter()
                    .filter(|&&v| cloth.inv_masses[v] == Fix128::ZERO)
                    .count()
                    + usize::from(cloth.inv_masses[i] == Fix128::ZERO);
                println!(
                    "PROBE extra={extra} on={self_collision} frame={s} OLD_ONLY {k:?} exact={exact:?} pinned_of_4={pinned} in_before={}",
                    before.contains(k)
                );
            }
        }
        println!("PROBE_SUM extra={extra} on={self_collision} new={new_sum} old={old_sum}");
    }

    #[test]
    #[ignore = "diagnostic probe"]
    fn vertex_half_old_new_probe_runs() {
        for k in 0..10u64 {
            replay(false, 60, k << 24);
            replay(true, 60, k << 24);
        }
        for k in 1..6u64 {
            replay(false, 60, k << 44);
            replay(true, 60, k << 44);
        }
        replay(true, 60, 34 << 24);
    }
}
