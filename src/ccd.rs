//! Continuous Collision Detection (CCD)
//!
//! Prevents fast-moving objects from tunneling through thin geometry.
//!
//! # Algorithms
//!
//! - **Conservative Advancement**: Iteratively advance along trajectory
//! - **Sphere-Sphere TOI**: Exact time of impact for two moving spheres
//! - **Sphere-Plane TOI**: Exact time of impact for sphere vs infinite plane

use crate::collider::AABB;
use crate::math::{Fix128, Vec3Fix};

/// Time of Impact result
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TOI {
    /// Time of first impact [0, 1], where 0=start, 1=end of timestep
    pub t: Fix128,
    /// Contact point at time of impact (world space)
    pub point: Vec3Fix,
    /// Contact normal at time of impact
    pub normal: Vec3Fix,
}

/// CCD configuration
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CcdConfig {
    /// Maximum iterations for conservative advancement
    pub max_iterations: usize,
    /// Convergence threshold (stop when remaining gap < this)
    pub tolerance: Fix128,
    /// Minimum velocity magnitude to trigger CCD
    pub velocity_threshold: Fix128,
}

impl Default for CcdConfig {
    fn default() -> Self {
        Self {
            max_iterations: 32,
            tolerance: Fix128::from_ratio(1, 1000),
            velocity_threshold: Fix128::from_int(5),
        }
    }
}

/// Check if a body needs CCD based on its velocity
#[inline]
#[must_use]
pub fn needs_ccd(velocity: Vec3Fix, radius: Fix128, dt: Fix128, config: &CcdConfig) -> bool {
    let speed = velocity.length();
    // CCD needed if displacement > half the body's radius
    speed * dt > radius.half() && speed > config.velocity_threshold
}

/// Exact TOI for two moving spheres
///
/// Sphere A moves from `center_a` by `vel_a * t`
/// Sphere B moves from `center_b` by `vel_b * t`
/// Returns t in [0, 1] or None if no collision in this timestep.
///
/// # Method
///
/// 1. **Swept boxes.** The box around the whole relative movement and the box
///    around the summed radius are compared first; two spheres whose boxes
///    are apart do not meet. Boxes that touch count as meeting.
/// 2. **Quadratic.** With `p` the start offset, `v` the relative movement and
///    `R` the summed radius, the first root of `|p + v t|² = R²` is the time
///    of impact, and the spheres meet only when the discriminant
///    `(2 p·v)² − 4 |v|² (|p|² − R²)` is not negative. Its two terms are
///    fourth powers of a length: they pass `2⁶³` at ordinary lengths (15 m of
///    movement at 100 m, in millimetres) although their difference is small.
///    The terms are therefore subtracted with as many bits as they have. The
///    difference itself is `4 (R² |v|² − |p × v|²)`, head-on `(2 |v| R)²`: it
///    passes `2⁶³` from `|v| R = 1.52e9` (20 m of movement onto a summed
///    radius of 100 m, in millimetres), and step 3 takes over.
/// 3. **Lengths whose squares do not fit.** When `|p|²`, `|v|²`, `R²` or the
///    discriminant itself is `2⁶³` or more (lengths from about `3.0e9`), the
///    quadratic is solved in integers wide enough to hold every term exactly.
///    No input makes a term wrap, and no such pair is passed over in silence.
///
/// # Precision
///
/// `t` has a resolution of `2⁻⁶⁴`, so the place of the contact is known to
/// `2⁻⁶⁴` times the movement: finer than `10⁻⁹` up to a movement of `10¹⁰`,
/// and a quarter of a length unit at `2⁶²`. Whether the spheres meet does not
/// depend on that resolution.
#[must_use]
pub fn sphere_sphere_toi(
    center_a: Vec3Fix,
    radius_a: Fix128,
    vel_a: Vec3Fix,
    center_b: Vec3Fix,
    radius_b: Fix128,
    vel_b: Vec3Fix,
) -> Option<TOI> {
    let position = [center_a, center_b];
    let movement = [vel_a, vel_b];
    let radius = [radius_a, radius_b];
    if swept_boxes_apart(position, movement, radius) {
        return None;
    }
    let (t, squares_fit) = match first_touch(position, movement, radius) {
        Ok(t) => (t?, true),
        Err(TooLarge) => (first_touch_wide(position, movement, radius)?, false),
    };

    let pos_a = center_a + vel_a * t;
    let pos_b = center_b + vel_b * t;
    let normal = if squares_fit {
        (pos_b - pos_a).normalize()
    } else {
        // an offset past the range is halved: the direction is the same
        pos_b
            .checked_sub(pos_a)
            .unwrap_or_else(|| half_of(pos_b) - half_of(pos_a))
            .try_normalize_scaled()
            .unwrap_or(Vec3Fix::ZERO)
    };
    let point = pos_a + normal * radius_a;
    Some(TOI { t, point, normal })
}

/// A square (or the discriminant) of [`first_touch`] is outside `Fix128`.
struct TooLarge;

fn half_of(v: Vec3Fix) -> Vec3Fix {
    Vec3Fix::new(v.x.half(), v.y.half(), v.z.half())
}

/// The 128 bits of `x` as one integer (`x · 2⁶⁴`).
fn raw_of(x: Fix128) -> i128 {
    (i128::from(x.hi) << 64) | i128::from(x.lo)
}

/// Whether the boxes around the relative movement and around the summed
/// radius are apart on some axis, for `[a, b]` each.
///
/// Compared in quarters, so that no sum leaves `i128`. `SLACK` (`2⁻¹⁶`)
/// covers the bits the quarters drop and the rounding of the quadratic, so
/// a pair that touches within that rounding is left to the quadratic.
fn swept_boxes_apart(position: [Vec3Fix; 2], movement: [Vec3Fix; 2], radius: [Fix128; 2]) -> bool {
    const SLACK: u128 = 1 << 46;
    let quarter = |x: Fix128| raw_of(x) >> 2;
    let reach = (quarter(radius[0]) + quarter(radius[1])).unsigned_abs() + SLACK;
    let apart = |axis: fn(Vec3Fix) -> Fix128| {
        let start = quarter(axis(position[1])) - quarter(axis(position[0]));
        let end = start + (quarter(axis(movement[1])) - quarter(axis(movement[0])));
        // the same side of the summed radius at the start and at the end
        (start.is_negative() == end.is_negative())
            && start.unsigned_abs().min(end.unsigned_abs()) > reach
    };
    apart(|v| v.x) || apart(|v| v.y) || apart(|v| v.z)
}

/// The first touch in `[0, 1]`, by the quadratic in `Fix128`.
///
/// Every operation is the plain one in the same order; only the discriminant
/// is formed with more bits when its terms do not fit. `Err` when a square,
/// the discriminant or the numerator does not fit.
fn first_touch(
    position: [Vec3Fix; 2],
    movement: [Vec3Fix; 2],
    radius: [Fix128; 2],
) -> Result<Option<Fix128>, TooLarge> {
    let rel_pos = position[1].checked_sub(position[0]).ok_or(TooLarge)?;
    let rel_vel = movement[1].checked_sub(movement[0]).ok_or(TooLarge)?;
    let combined_r = radius[0].checked_add(radius[1]).ok_or(TooLarge)?;

    // Quadratic: |rel_pos + rel_vel * t|^2 = combined_r^2
    let a = rel_vel.checked_length_squared().ok_or(TooLarge)?;
    let half_b = rel_pos.checked_dot(rel_vel).ok_or(TooLarge)?;
    let b = half_b.checked_add(half_b).ok_or(TooLarge)?;
    let dist_sq = rel_pos.checked_length_squared().ok_or(TooLarge)?;
    let r_sq = combined_r.checked_mul(combined_r).ok_or(TooLarge)?;
    let c = dist_sq.checked_sub(r_sq).ok_or(TooLarge)?;

    // Already overlapping
    if c <= Fix128::ZERO {
        return Ok(Some(Fix128::ZERO));
    }
    // No relative motion
    if a.is_zero() {
        return Ok(None);
    }

    let discriminant = discriminant(a, b, c)?;
    if discriminant < Fix128::ZERO {
        return Ok(None);
    }

    let two_a = a.checked_add(a).ok_or(TooLarge)?;
    let numerator = Fix128::ZERO
        .checked_sub(b)
        .and_then(|n| n.checked_sub(discriminant.sqrt()))
        .ok_or(TooLarge)?;
    let t = numerator / two_a;
    Ok((t >= Fix128::ZERO && t <= Fix128::ONE).then_some(t))
}

/// `b² − 4 a c` for `a, c ≥ 0`: the difference of the two products, each
/// rounded to `Fix128` precision, whether or not they fit `Fix128` alone.
/// `Err` when the difference itself is `2⁶³` or more; a difference below
/// `−2⁶³` is given as `−1` (only its sign is read).
fn discriminant(a: Fix128, b: Fix128, c: Fix128) -> Result<Fix128, TooLarge> {
    let narrow = || {
        let b_sq = b.checked_mul(b)?;
        let four_ac = Fix128::from_int(4).checked_mul(a)?.checked_mul(c)?;
        b_sq.checked_sub(four_ac)
    };
    if let Some(d) = narrow() {
        return Ok(d);
    }
    let magnitude = |x: Fix128| raw_of(x).unsigned_abs();
    let b_sq = Wide::product(magnitude(b), magnitude(b)).rounded_to_fix128();
    let ac = Wide::product(magnitude(a), magnitude(c));
    let four_ac = ac.doubled().doubled().rounded_to_fix128();
    if b_sq < four_ac {
        return Ok(Fix128::NEG_ONE);
    }
    let d = b_sq.minus(&four_ac);
    let (hi, lo) = d.low_u128().ok_or(TooLarge)?;
    let hi = i64::try_from(hi).map_err(|_| TooLarge)?;
    Ok(Fix128::from_raw(hi, lo))
}

/// The first touch in `[0, 1]` for lengths whose squares do not fit
/// `Fix128`, by the same quadratic in exact integers.
///
/// Offsets are below `2¹²⁸` units of `2⁻⁶⁴`, their dot products below
/// `2²⁵⁸` and the products of those below `2⁵¹⁶`; [`Wide`] holds 640 bits.
fn first_touch_wide(
    position: [Vec3Fix; 2],
    movement: [Vec3Fix; 2],
    radius: [Fix128; 2],
) -> Option<Fix128> {
    // b − a on each axis, as (is negative, magnitude)
    let offset = |[a, b]: [Vec3Fix; 2]| {
        [(a.x, b.x), (a.y, b.y), (a.z, b.z)].map(|(a, b)| {
            let (a, b) = (raw_of(a), raw_of(b));
            (b < a, b.abs_diff(a))
        })
    };
    let p = offset(position);
    let v = offset(movement);
    let r = raw_of(radius[0]).abs_diff(raw_of(radius[1]).saturating_neg());

    let square = |u: [(bool, u128); 3]| {
        u.iter()
            .fold(Wide::ZERO, |sum, &(_, m)| sum.plus(&Wide::product(m, m)))
    };
    let dist_sq = square(p);
    let r_sq = Wide::product(r, r);
    // Already overlapping
    if dist_sq <= r_sq {
        return Some(Fix128::ZERO);
    }
    let c = dist_sq.minus(&r_sq);

    // −p·v, positive for spheres that close in
    let (mut apart, mut closing) = (Wide::ZERO, Wide::ZERO);
    for (&(p_negative, pm), &(v_negative, vm)) in p.iter().zip(&v) {
        let side = if p_negative == v_negative {
            &mut apart
        } else {
            &mut closing
        };
        *side = side.plus(&Wide::product(pm, vm));
    }
    if closing <= apart {
        return None;
    }
    let closing = closing.minus(&apart);

    let a = square(v);
    let (closing_sq, ac) = (closing.times(&closing), a.times(&c));
    if closing_sq < ac {
        return None;
    }
    // t = (−p·v − √(…)) / |v|²; the root is at most −p·v because a c ≥ 0
    let numerator = closing.minus(&closing_sq.minus(&ac).sqrt());
    if numerator >= a {
        return (numerator == a).then_some(Fix128::ONE);
    }
    // 64 bits of the quotient, one at a time
    let mut rest = numerator;
    let mut bits = 0u64;
    for _ in 0..64 {
        rest = rest.doubled();
        bits <<= 1;
        if rest >= a {
            rest = rest.minus(&a);
            bits |= 1;
        }
    }
    Some(Fix128::from_raw(0, bits))
}

/// An unsigned integer of 640 bits, lowest word first.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Wide([u64; 10]);

impl PartialOrd for Wide {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Wide {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.0.iter().rev().cmp(other.0.iter().rev())
    }
}

impl Wide {
    const ZERO: Self = Self([0; 10]);

    fn from_u128(x: u128) -> Self {
        let mut out = Self::ZERO;
        out.0[0] = x as u64;
        out.0[1] = (x >> 64) as u64;
        out
    }

    fn product(x: u128, y: u128) -> Self {
        Self::from_u128(x).times(&Self::from_u128(y))
    }

    /// The low 640 bits of the product (every use stays below them).
    fn times(&self, other: &Self) -> Self {
        let mut out = Self::ZERO;
        for (i, &x) in self.0.iter().enumerate() {
            let mut carry = 0u128;
            for (o, &y) in out.0[i..].iter_mut().zip(&other.0) {
                let sum = u128::from(x) * u128::from(y) + u128::from(*o) + carry;
                *o = sum as u64;
                carry = sum >> 64;
            }
        }
        out
    }

    fn plus(&self, other: &Self) -> Self {
        let mut out = *self;
        let mut carry = false;
        for (o, &y) in out.0.iter_mut().zip(&other.0) {
            let (sum, c1) = o.overflowing_add(y);
            let (sum, c2) = sum.overflowing_add(u64::from(carry));
            *o = sum;
            carry = c1 || c2;
        }
        out
    }

    /// `self − other` for `other ≤ self`.
    fn minus(&self, other: &Self) -> Self {
        let mut out = *self;
        let mut borrow = false;
        for (o, &y) in out.0.iter_mut().zip(&other.0) {
            let (rest, b1) = o.overflowing_sub(y);
            let (rest, b2) = rest.overflowing_sub(u64::from(borrow));
            *o = rest;
            borrow = b1 || b2;
        }
        out
    }

    fn doubled(&self) -> Self {
        self.plus(self)
    }

    /// A product of two raw values brought back to units of `2⁻⁶⁴`, rounded to
    /// the nearest, ties to even, as the product of two `Fix128`.
    fn rounded_to_fix128(&self) -> Self {
        const TIE: u64 = 1 << 63;
        let mut out = Self::ZERO;
        out.0[..9].copy_from_slice(&self.0[1..]);
        let dropped = self.0[0];
        if dropped > TIE || (dropped == TIE && out.0[0] & 1 == 1) {
            out = out.plus(&Self::from_u128(1));
        }
        out
    }

    /// The two low words as `(high, low)`, `None` when a higher one is set.
    fn low_u128(&self) -> Option<(u64, u64)> {
        self.0[2..]
            .iter()
            .all(|&w| w == 0)
            .then_some((self.0[1], self.0[0]))
    }

    /// The integer square root, rounded down, of a value below `2⁵²⁰`.
    fn sqrt(&self) -> Self {
        let mut root = Self::ZERO;
        for bit in (0..260usize).rev() {
            let mut next = root;
            next.0[bit / 64] |= 1 << (bit % 64);
            if next.times(&next) <= *self {
                root = next;
            }
        }
        root
    }
}

/// Exact TOI for a moving sphere against a static plane
///
/// Plane: dot(normal, p) = offset. Two-sided: a sphere on the back side
/// (`dist < −r`) moving towards the plane hits it at
/// `t = (−r − dist) / v·n`, and the returned normal points towards the
/// sphere's side (`−n` from behind). Before 1.2.0 the back side used the
/// front-side formula and reported the *exit* time (when the far surface
/// crossed the plane) with the front normal.
#[must_use]
pub fn sphere_plane_toi(
    center: Vec3Fix,
    radius: Fix128,
    velocity: Vec3Fix,
    plane_normal: Vec3Fix,
    plane_offset: Fix128,
) -> Option<TOI> {
    let dist = center.dot(plane_normal) - plane_offset;
    let vel_toward = velocity.dot(plane_normal);

    // Moving away from plane
    if vel_toward >= Fix128::ZERO && dist > radius {
        return None;
    }

    // +1 in front of the plane, −1 behind: the contact normal and the
    // touching surface point are on the sphere's side
    let side = if dist.is_negative() {
        -Fix128::ONE
    } else {
        Fix128::ONE
    };

    // Already penetrating
    if dist.abs() <= radius {
        let point = center - plane_normal * dist;
        return Some(TOI {
            t: Fix128::ZERO,
            point,
            normal: plane_normal * side,
        });
    }

    if vel_toward.is_zero() {
        return None;
    }

    // t when the near surface of the sphere touches the plane
    let t = (side * radius - dist) / vel_toward;

    if t >= Fix128::ZERO && t <= Fix128::ONE {
        let point = center + velocity * t - plane_normal * (side * radius);
        Some(TOI {
            t,
            point,
            normal: plane_normal * side,
        })
    } else {
        None
    }
}

/// Conservative advancement for convex shapes
///
/// Iteratively advances along trajectory, using distance function
/// to determine safe step sizes.
pub fn conservative_advancement<F>(
    start_pos: Vec3Fix,
    displacement: Vec3Fix,
    radius: Fix128,
    distance_fn: F,
    config: &CcdConfig,
) -> Option<TOI>
where
    F: Fn(Vec3Fix) -> (Fix128, Vec3Fix), // (signed_distance, normal)
{
    let mut t = Fix128::ZERO;

    for _ in 0..config.max_iterations {
        let pos = start_pos + displacement * t;
        let (dist, normal) = distance_fn(pos);

        // Account for sphere radius
        let gap = dist - radius;

        if gap <= config.tolerance {
            let point = pos - normal * dist;
            return Some(TOI { t, point, normal });
        }

        // Safe advance: we can move at most `gap` along the trajectory
        let speed = displacement.length();
        if speed.is_zero() {
            return None;
        }

        let dt = gap / speed;
        t = t + dt;

        if t > Fix128::ONE {
            return None; // No collision this timestep
        }
    }

    None
}

/// Swept AABB test (moving AABB vs static AABB)
///
/// Returns t in [0, 1] for first overlap, or None.
#[must_use]
pub fn swept_aabb(moving: &AABB, velocity: Vec3Fix, target: &AABB) -> Option<Fix128> {
    let mut t_enter = Fix128::from_int(-1000000);
    let mut t_exit = Fix128::from_int(1000000);

    // X axis
    if let Some((te, tx)) = slab_test(
        moving.min.x,
        moving.max.x,
        target.min.x,
        target.max.x,
        velocity.x,
    ) {
        t_enter = if te > t_enter { te } else { t_enter };
        t_exit = if tx < t_exit { tx } else { t_exit };
        if t_enter > t_exit {
            return None;
        }
    } else {
        return None;
    }

    // Y axis
    if let Some((te, tx)) = slab_test(
        moving.min.y,
        moving.max.y,
        target.min.y,
        target.max.y,
        velocity.y,
    ) {
        t_enter = if te > t_enter { te } else { t_enter };
        t_exit = if tx < t_exit { tx } else { t_exit };
        if t_enter > t_exit {
            return None;
        }
    } else {
        return None;
    }

    // Z axis
    if let Some((te, tx)) = slab_test(
        moving.min.z,
        moving.max.z,
        target.min.z,
        target.max.z,
        velocity.z,
    ) {
        t_enter = if te > t_enter { te } else { t_enter };
        t_exit = if tx < t_exit { tx } else { t_exit };
        if t_enter > t_exit {
            return None;
        }
    } else {
        return None;
    }

    if t_enter >= Fix128::ZERO && t_enter <= Fix128::ONE {
        Some(t_enter)
    } else if t_enter < Fix128::ZERO && t_exit >= Fix128::ZERO {
        Some(Fix128::ZERO) // Already overlapping
    } else {
        None
    }
}

/// Slab test for one axis of swept AABB
fn slab_test(
    a_min: Fix128,
    a_max: Fix128,
    b_min: Fix128,
    b_max: Fix128,
    vel: Fix128,
) -> Option<(Fix128, Fix128)> {
    if vel.is_zero() {
        // Static on this axis - check overlap
        if a_max < b_min || a_min > b_max {
            return None;
        }
        return Some((Fix128::from_int(-1000000), Fix128::from_int(1000000)));
    }

    let inv_vel = Fix128::ONE / vel;
    let mut t0 = (b_min - a_max) * inv_vel;
    let mut t1 = (b_max - a_min) * inv_vel;

    if t0 > t1 {
        core::mem::swap(&mut t0, &mut t1);
    }

    Some((t0, t1))
}

/// Speculative contact for CCD integration with the solver
///
/// Instead of rewinding time to TOI, creates a contact constraint
/// at the predicted collision point with a negative depth (gap).
/// Adaptive TOI-aware sub-step count for a pair of moving bodies
/// (Phase F 11.1 CCD integration).
///
/// Combines the sub-stepping policy from
/// `crate::solver_tgs::adaptive_substeps_for_ccd` (crate-internal since
/// v0.14.0-preview.8) with the speculative contact TOI so that
/// fast-moving pairs receive extra sub-steps proportional to their own
/// speed. This prevents tunneling through thin walls.
///
/// # Behavior
///
/// 1. `speculative_contact` decides whether the pair is on a collision
///    course within `dt` at all; if not, a single sub-step (`1`) is
///    returned — no reason to pay for extra sub-stepping on a pair that
///    is not closing.
/// 2. Otherwise the two bodies' own velocities (L∞ norm, see
///    `solver_tgs::HasVelocity`) are handed to
///    `solver_tgs::adaptive_substeps_for_ccd`, with the per-sub-step
///    travel cap set to half the *smaller* collider's radius — a body
///    must not advance more than that in a single sub-step or it can
///    skip clean through the other body's cross-section — clamped into
///    `[1, max_substeps]`.
///
/// # Determinism
/// No floating-point comparison, closed-form
/// clamp, deterministic sub-step count. `speculative_contact` and
/// `solver_tgs::adaptive_substeps_for_ccd` are both pure Fix128
/// functions of their inputs with index-ordered iteration.
///
/// # `no_std`
/// `solver_tgs` (and therefore step 2 above) is `std`-gated, the same as
/// the rest of the `solver_tgs` family (it uses `std::collections::HashMap`).
/// In a build without the `std` feature this function keeps the
/// pre-wiring behavior for step 2 — `max_substeps.max(1)` once a
/// collision course is confirmed — the same documented, defined fallback
/// shape as [`crate::solver::SolverBackend::Tgs`]'s own `no_std` note (a
/// coarser-but-correct policy, not silently ignored or state corruption).
#[must_use]
#[allow(
    clippy::too_many_arguments,
    reason = "public signature since 1.0.0 on crates.io; folding the arguments into a struct is a semver-major API change"
)]
pub fn adaptive_toi_substeps(
    pos_a: Vec3Fix,
    vel_a: Vec3Fix,
    radius_a: Fix128,
    pos_b: Vec3Fix,
    vel_b: Vec3Fix,
    radius_b: Fix128,
    dt: Fix128,
    max_substeps: u32,
) -> u32 {
    // 1. Not on a collision course within `dt` at all → no extra
    //    sub-stepping is warranted. `std`-independent.
    if speculative_contact(pos_a, vel_a, radius_a, pos_b, vel_b, radius_b, dt).is_none() {
        return 1;
    }
    // 2. On a collision course: see each cfg-gated variant's own doc.
    on_collision_course_substeps(vel_a, radius_a, vel_b, radius_b, dt, max_substeps)
}

/// Step 2 of [`adaptive_toi_substeps`] (`std` build): delegate the actual
/// count to `solver_tgs`'s CCD-aware adaptive formula instead of blindly
/// returning `max_substeps`. `HasVelocity` only needs each body's raw
/// velocity vector (L∞ norm), not its full rigid-body state.
#[cfg(feature = "std")]
fn on_collision_course_substeps(
    vel_a: Vec3Fix,
    radius_a: Fix128,
    vel_b: Vec3Fix,
    radius_b: Fix128,
    dt: Fix128,
    max_substeps: u32,
) -> u32 {
    struct CcdVelocityBody(Vec3Fix);
    impl crate::solver_tgs::HasVelocity for CcdVelocityBody {
        fn velocity_l_inf(&self) -> Fix128 {
            let ax = self.0.x.abs();
            let ay = self.0.y.abs();
            let az = self.0.z.abs();
            let m = if ax > ay { ax } else { ay };
            if az > m {
                az
            } else {
                m
            }
        }
    }

    let bodies = [CcdVelocityBody(vel_a), CcdVelocityBody(vel_b)];
    let smallest_radius = if radius_a < radius_b {
        radius_a
    } else {
        radius_b
    };
    // Half the smaller collider's radius: the hard per-sub-step travel
    // cap a fast body must respect so it cannot pass clean through the
    // other body within one sub-step.
    let ccd_safety_factor = Fix128::from_ratio(1, 2);
    let cfg = crate::solver_tgs::AdaptiveSubStepConfig {
        max_substeps: max_substeps.max(1),
        min_substeps: 1,
        ..crate::solver_tgs::AdaptiveSubStepConfig::default()
    };
    crate::solver_tgs::adaptive_substeps_for_ccd(
        &bodies,
        dt,
        smallest_radius,
        ccd_safety_factor,
        &cfg,
    )
}

/// Step 2 of [`adaptive_toi_substeps`] (`no_std` build): `solver_tgs` is
/// unavailable, so this keeps the pre-wiring constant-on-collision
/// behavior — see [`adaptive_toi_substeps`]'s `# no_std` doc.
#[cfg(not(feature = "std"))]
fn on_collision_course_substeps(
    _vel_a: Vec3Fix,
    _radius_a: Fix128,
    _vel_b: Vec3Fix,
    _radius_b: Fix128,
    _dt: Fix128,
    max_substeps: u32,
) -> u32 {
    max_substeps.max(1)
}

/// The solver then prevents penetration by maintaining the gap.
///
/// The returned [`crate::collider::Contact::normal`] follows the crate-wide
/// contact convention: it points from B to A (`(pos_a - pos_b) / dist`), so
/// translating A by `depth * normal` separates the pair.
#[must_use]
pub fn speculative_contact(
    pos_a: Vec3Fix,
    vel_a: Vec3Fix,
    radius_a: Fix128,
    pos_b: Vec3Fix,
    vel_b: Vec3Fix,
    radius_b: Fix128,
    dt: Fix128,
) -> Option<crate::collider::Contact> {
    let rel_pos = pos_b - pos_a;
    let dist = rel_pos.length();
    let combined_r = radius_a + radius_b;

    if dist.is_zero() {
        return None;
    }

    // Unit direction A -> B; the reported contact normal is its negation (B -> A).
    let dir_ab = rel_pos / dist;
    let normal = -dir_ab;
    let gap = dist - combined_r;

    // Already overlapping — regular contact
    if gap <= Fix128::ZERO {
        return Some(crate::collider::Contact {
            depth: -gap,
            normal,
            point_a: pos_a + dir_ab * radius_a,
            point_b: pos_b - dir_ab * radius_b,
        });
    }

    // Check if closing velocity will breach the gap within dt
    let rel_vel = vel_b - vel_a;
    let closing_speed = -rel_vel.dot(dir_ab);

    if closing_speed <= Fix128::ZERO {
        return None; // Moving apart
    }

    let predicted_gap = gap - closing_speed * dt;

    if predicted_gap < Fix128::ZERO {
        // Speculative contact: depth = predicted penetration
        Some(crate::collider::Contact {
            depth: -predicted_gap,
            normal,
            point_a: pos_a + dir_ab * radius_a,
            point_b: pos_b - dir_ab * radius_b,
        })
    } else {
        None
    }
}

/// TOI for a moving capsule against a static plane
///
/// Capsule defined by two endpoints and radius, moving with given velocity.
/// Plane in Hessian normal form: dot(normal, p) = offset.
#[must_use]
pub fn capsule_plane_toi(
    cap_a: Vec3Fix,
    cap_b: Vec3Fix,
    radius: Fix128,
    velocity: Vec3Fix,
    plane_normal: Vec3Fix,
    plane_offset: Fix128,
) -> Option<TOI> {
    // Closest capsule endpoint to the plane determines first contact
    let dist_a = cap_a.dot(plane_normal) - plane_offset;
    let dist_b = cap_b.dot(plane_normal) - plane_offset;
    // Use the endpoint closer to the plane
    let (center, _dist) = if dist_a < dist_b {
        (cap_a, dist_a)
    } else {
        (cap_b, dist_b)
    };
    sphere_plane_toi(center, radius, velocity, plane_normal, plane_offset)
}

/// TOI for a moving sphere against a static capsule
///
/// Reduces to sphere-sphere TOI against the closest point on capsule segment.
#[must_use]
pub fn sphere_capsule_toi(
    sphere_center: Vec3Fix,
    sphere_radius: Fix128,
    sphere_vel: Vec3Fix,
    cap_a: Vec3Fix,
    cap_b: Vec3Fix,
    cap_radius: Fix128,
) -> Option<TOI> {
    // Find closest point on capsule segment to sphere center
    let ab = cap_b - cap_a;
    let ab_len_sq = ab.dot(ab);
    let closest = if ab_len_sq.is_zero() {
        cap_a
    } else {
        let t = (sphere_center - cap_a).dot(ab) / ab_len_sq;
        let t_clamped = if t < Fix128::ZERO {
            Fix128::ZERO
        } else if t > Fix128::ONE {
            Fix128::ONE
        } else {
            t
        };
        cap_a + ab * t_clamped
    };
    sphere_sphere_toi(
        sphere_center,
        sphere_radius,
        sphere_vel,
        closest,
        cap_radius,
        Vec3Fix::ZERO, // Static capsule
    )
}

/// TOI for a moving AABB against a static plane
///
/// The plane is two-sided, as in [`sphere_plane_toi`]: the side is the one the
/// box's centre is on at the start of the motion, and the vertex nearest the
/// plane on that side is the one that meets it (`t = 0` when the box already
/// overlaps the plane from that side; a box behind the plane moving away from it
/// is a miss). The normal points to the box's side.
#[must_use]
pub fn aabb_plane_toi(
    aabb: &AABB,
    velocity: Vec3Fix,
    plane_normal: Vec3Fix,
    plane_offset: Fix128,
) -> Option<TOI> {
    let centre = (aabb.min + aabb.max) * Fix128::from_ratio(1, 2);
    let front = !(centre.dot(plane_normal) - plane_offset).is_negative();
    let n = if front { plane_normal } else { -plane_normal };
    let offset = if front { plane_offset } else { -plane_offset };
    // the vertex most in the direction of −n (nearest the plane on the box's side)
    let pick = |c: Fix128, lo: Fix128, hi: Fix128| if c < Fix128::ZERO { hi } else { lo };
    let support = Vec3Fix::new(
        pick(n.x, aabb.min.x, aabb.max.x),
        pick(n.y, aabb.min.y, aabb.max.y),
        pick(n.z, aabb.min.z, aabb.max.z),
    );

    let dist = support.dot(n) - offset;
    let vel_toward = velocity.dot(n);

    // Moving away from the plane on its own side
    if vel_toward >= Fix128::ZERO && dist > Fix128::ZERO {
        return None;
    }

    // Already overlapping from its side
    if dist <= Fix128::ZERO {
        return Some(TOI {
            t: Fix128::ZERO,
            point: support,
            normal: n,
        });
    }

    if vel_toward.is_zero() {
        return None;
    }

    // Time when the support vertex touches the plane
    let t = -dist / vel_toward;

    if t >= Fix128::ZERO && t <= Fix128::ONE {
        let point = support + velocity * t;
        Some(TOI {
            t,
            point,
            normal: n,
        })
    } else {
        None
    }
}

// ============================================================================
// World time of impact
// ============================================================================

impl crate::solver::PhysicsWorld {
    /// The first time in a step at which body `body`, translating with
    /// `velocity` for `dt`, touches any other geometry the world collides with
    /// (body shapes, compound children, static colliders and, with `std`, SDF
    /// colliders), as a [`TOI`].
    ///
    /// - **Shape.** The body is swept as the sphere of its collision radius about
    ///   its position ([`crate::solver::PhysicsWorld::cast_sphere`]). For a body
    ///   with only a collision radius that is its exact geometry. For a body with
    ///   a [`crate::shape::Shape`] or a compound collider the radius is the
    ///   bounding radius about its centre of mass, so the reported time is never
    ///   later than the true shape's first contact (it can be earlier). A body
    ///   with no collision radius collides with nothing: `None`.
    /// - **Time.** [`TOI::t`] is the fraction of the step, `0` at the start and
    ///   `1` at `velocity · dt`: the distance travelled to the contact divided by
    ///   `|velocity · dt|`.
    /// - **Point and normal.** The contact point on the other geometry and its
    ///   surface normal there, toward the moving body: the convention of
    ///   [`sphere_plane_toi`], and of [`sphere_sphere_toi`] with the obstacle as
    ///   sphere A and the moving body as sphere B (moving by `velocity · dt`). A
    ///   body that already overlaps something reports `t = 0`, its own centre as
    ///   the point and `−velocity` (normalized) as the normal
    ///   (see [`crate::world_shape_query`]).
    /// - **What is seen.** `filter` decides, except that the body itself (and any
    ///   SDF collider attached to it) is always excluded: the filter's
    ///   [`RayFilter::exclude_body`](crate::shape_raycast::RayFilter::exclude_body)
    ///   is replaced by `body`. Everything else is taken at its current pose and
    ///   treated as still; pass a relative velocity for a moving target.
    ///
    /// An index out of range, `dt ≤ 0` or a zero displacement gives `None`.
    ///
    /// # Errors
    ///
    /// As [`PhysicsWorld::cast_sphere`](crate::solver::PhysicsWorld::cast_sphere):
    /// the filter admits an SDF collider with walls.
    pub fn time_of_impact(
        &self,
        body: usize,
        velocity: Vec3Fix,
        dt: Fix128,
        filter: &crate::shape_raycast::RayFilter,
    ) -> Result<Option<TOI>, crate::world_shape_query::WalledQueryRefusal> {
        if dt <= Fix128::ZERO {
            return Ok(None);
        }
        let Some((radius, _)) = self.ray_geometry(body) else {
            return Ok(None);
        };
        let Some(start) = self.bodies.get(body).map(|b| b.position) else {
            return Ok(None);
        };
        let displacement = velocity * dt;
        let travel = displacement.length();
        if travel.is_zero() {
            return Ok(None);
        }
        let filter = filter.excluding_body(body);
        let Some(hit) = self.cast_sphere(start, radius, displacement, travel, &filter)? else {
            return Ok(None);
        };
        let t = if hit.t >= travel {
            Fix128::ONE
        } else {
            hit.t / travel
        };
        Ok(Some(TOI {
            t,
            point: hit.point,
            normal: hit.normal,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sphere_sphere_toi() {
        // Two spheres moving toward each other
        let toi = sphere_sphere_toi(
            Vec3Fix::from_int(-5, 0, 0),
            Fix128::ONE,
            Vec3Fix::from_int(10, 0, 0),
            Vec3Fix::from_int(5, 0, 0),
            Fix128::ONE,
            Vec3Fix::from_int(-10, 0, 0),
        );

        let toi = toi.expect("Should find collision");
        // Distance = 10, combined_r = 2, relative_speed = 20
        // t = (10 - 2) / 20 = 0.4
        let expected = Fix128::from_ratio(4, 10);
        let error = (toi.t - expected).abs();
        assert!(
            error < Fix128::from_ratio(1, 10),
            "TOI should be ~0.4, got {:?}",
            toi.t
        );
    }

    #[test]
    fn test_sphere_sphere_miss() {
        // Spheres moving apart
        let toi = sphere_sphere_toi(
            Vec3Fix::from_int(-5, 0, 0),
            Fix128::ONE,
            Vec3Fix::from_int(-10, 0, 0),
            Vec3Fix::from_int(5, 0, 0),
            Fix128::ONE,
            Vec3Fix::from_int(10, 0, 0),
        );
        assert!(toi.is_none());
    }

    /// Head-on along x with `gap` between the surfaces, `t = gap / speed`.
    fn head_on(gap: i64, speed: i64, radius: i64) -> Option<TOI> {
        sphere_sphere_toi(
            Vec3Fix::ZERO,
            Fix128::from_int(radius),
            Vec3Fix::ZERO,
            Vec3Fix::from_int(gap + 2 * radius, 0, 0),
            Fix128::from_int(radius),
            Vec3Fix::from_int(-speed, 0, 0),
        )
    }

    #[test]
    fn sphere_pair_with_squares_past_the_range_is_solved_exactly() {
        let quarter = Fix128::from_ratio(1, 4);
        for speed in [1i64 << 14, 1 << 31, 1 << 32, 1 << 60] {
            for radius in [1i64, 1 << 33] {
                let hit = head_on(speed / 4, speed, radius).expect("they meet");
                assert!((hit.t - quarter).abs() <= Fix128::from_raw(0, 1));
                assert_eq!(hit.normal, Vec3Fix::UNIT_X);
                let end = head_on(speed, speed, radius).expect("they meet at the end");
                assert_eq!(end.t, Fix128::ONE);
                assert!(head_on(speed + 1, speed, radius).is_none());
                assert!(head_on(speed, -speed, radius).is_none());
                let start = head_on(0, speed, radius).expect("they touch at the start");
                assert_eq!(start.t, Fix128::ZERO);
            }
        }
    }

    /// Paths beside each other inside the box of the summed radius: only the
    /// discriminant tells them apart. `(80, 80)` is `113.1` from the centre,
    /// `(70, 70)` is `98.99`, the summed radius `100`.
    #[test]
    fn sphere_pair_inside_the_box_is_told_apart_by_the_discriminant() {
        for l in [1i64 << 10, 1 << 17, 1 << 29, 1 << 33, 1 << 60] {
            let pass = |aside: i64| {
                sphere_sphere_toi(
                    Vec3Fix::ZERO,
                    Fix128::from_int(50),
                    Vec3Fix::ZERO,
                    Vec3Fix::from_int(-l, aside, aside),
                    Fix128::from_int(50),
                    Vec3Fix::from_int(2 * l, 0, 0),
                )
            };
            assert!(pass(80).is_none(), "movement 2 x {l}");
            assert!(pass(70).is_some(), "movement 2 x {l}");
        }
    }

    #[test]
    fn sphere_pair_farther_apart_than_the_range_keeps_its_normal() {
        let far = 1i64 << 62;
        let at = |radius: i64| {
            sphere_sphere_toi(
                Vec3Fix::from_int(-far, 0, 0),
                Fix128::from_int(radius),
                Vec3Fix::ZERO,
                Vec3Fix::from_int(far, 0, 0),
                Fix128::from_int(radius),
                Vec3Fix::ZERO,
            )
        };
        let touching = at(far).expect("the radii reach");
        assert_eq!(
            (touching.t, touching.normal),
            (Fix128::ZERO, Vec3Fix::UNIT_X)
        );
        assert!(at(far - 1).is_none());
    }

    /// The boxes: `|p|` of 100 and a movement of 60 toward the other sphere,
    /// on each axis; apart exactly while the summed radius is below 40.
    #[test]
    fn swept_boxes_are_apart_until_radius_and_both_movements_reach() {
        for unit in [Vec3Fix::UNIT_X, Vec3Fix::UNIT_Y, Vec3Fix::UNIT_Z] {
            for side in [1i64, -1] {
                let along = |x: i64| unit * Fix128::from_int(side * x);
                let apart = |va: i64, vb: i64, r: i64| {
                    swept_boxes_apart(
                        [along(5), along(105)],
                        [along(va), along(-vb)],
                        [Fix128::from_int(r), Fix128::from_int(10)],
                    )
                };
                for (va, vb) in [(60, 0), (0, 60), (20, 40)] {
                    assert!(apart(va, vb, 29));
                    assert!(!apart(va, vb, 30));
                }
                // through and past the other side
                assert!(!apart(500, 0, 1));
                // away from it
                assert!(apart(-60, 0, 89));
                assert!(!apart(-60, 0, 90));
            }
        }
    }

    /// `b² − 4ac` against the closed form where each term is far outside.
    #[test]
    fn discriminant_is_the_difference_of_terms_past_the_range() {
        let int = Fix128::from_int;
        let n = 1i64 << 40;
        // (2n)² − 4·n·(n − 1) = 4n; the terms are 2⁸²
        let d = discriminant(int(n), int(2 * n), int(n - 1));
        assert_eq!(d.ok(), Some(int(4 * n)));
        // the other way round only the sign is given
        let d = discriminant(int(n), int(2 * n), int(n + 1));
        assert_eq!(d.ok(), Some(Fix128::NEG_ONE));
        // 2⁶³ and 2⁸² do not fit
        assert!(discriminant(int(1 << 39), int(1 << 32), int(1 << 22)).is_err());
        assert!(discriminant(Fix128::ONE, int(1 << 41), Fix128::ONE).is_err());
        // rounding of a term: the half goes to the even neighbour
        let word = |w0, w1| {
            let mut x = Wide::ZERO;
            (x.0[0], x.0[1]) = (w0, w1);
            x.rounded_to_fix128().0[0]
        };
        let tie = 1u64 << 63;
        assert_eq!(
            [
                word(tie, 6),
                word(tie, 7),
                word(tie + 1, 6),
                word(tie - 1, 7)
            ],
            [6, 8, 7, 7]
        );
    }

    #[test]
    fn wide_root_is_the_integer_square_root() {
        for x in [0u128, 1, 2, 3, 4, 99, 100, u128::from(u64::MAX), u128::MAX] {
            let n = Wide::from_u128(x);
            let root = n.sqrt();
            let next = root.plus(&Wide::from_u128(1));
            assert!(root.times(&root) <= n && next.times(&next) > n);
            // of a square, and of one less, past 128 bits
            assert!(n.times(&n).sqrt() == n);
            if x > 0 {
                let below = n.times(&n).minus(&Wide::from_u128(1)).sqrt();
                assert!(below == n.minus(&Wide::from_u128(1)));
            }
        }
    }

    #[test]
    fn test_sphere_plane_toi() {
        // Sphere falling toward ground plane at y=0
        let toi = sphere_plane_toi(
            Vec3Fix::from_int(0, 10, 0),
            Fix128::ONE,
            Vec3Fix::from_int(0, -20, 0),
            Vec3Fix::UNIT_Y,
            Fix128::ZERO,
        );

        let toi = toi.expect("Should find collision");
        // dist = 10, radius = 1, vel_toward = -20
        // t = (1 - 10) / (-20) = 0.45
        let expected = Fix128::from_ratio(45, 100);
        let error = (toi.t - expected).abs();
        assert!(error < Fix128::from_ratio(1, 10), "TOI should be ~0.45");
    }

    #[test]
    fn test_needs_ccd() {
        let config = CcdConfig::default();
        let fast = Vec3Fix::from_int(100, 0, 0);
        let slow = Vec3Fix::from_int(1, 0, 0);
        let dt = Fix128::from_ratio(1, 60);
        let radius = Fix128::ONE;

        assert!(needs_ccd(fast, radius, dt, &config), "Fast body needs CCD");
        assert!(
            !needs_ccd(slow, radius, dt, &config),
            "Slow body doesn't need CCD"
        );
    }

    #[test]
    fn test_swept_aabb() {
        let moving = AABB::new(Vec3Fix::from_int(-1, -1, -1), Vec3Fix::from_int(1, 1, 1));
        let target = AABB::new(Vec3Fix::from_int(5, -1, -1), Vec3Fix::from_int(7, 1, 1));
        let velocity = Vec3Fix::from_int(10, 0, 0);

        let t = swept_aabb(&moving, velocity, &target);
        assert!(t.is_some(), "Should detect swept collision");
        let t = t.unwrap();
        // Moving AABB right edge at x=1, target left edge at x=5
        // distance = 4, speed = 10, t = 0.4
        let expected = Fix128::from_ratio(4, 10);
        let error = (t - expected).abs();
        assert!(error < Fix128::from_ratio(1, 10), "TOI should be ~0.4");
    }

    #[test]
    fn test_conservative_advancement() {
        let config = CcdConfig::default();
        let start = Vec3Fix::from_int(-10, 0, 0);
        let displacement = Vec3Fix::from_int(20, 0, 0);
        let radius = Fix128::ONE;

        // Distance function: sphere at origin with radius 2
        let toi = conservative_advancement(
            start,
            displacement,
            radius,
            |pos| {
                let dist = pos.length() - Fix128::from_int(2);
                let normal = pos.normalize();
                (dist, normal)
            },
            &config,
        );

        assert!(
            toi.is_some(),
            "Should find collision via conservative advancement"
        );
    }

    #[test]
    fn test_speculative_contact_closing() {
        let dt = Fix128::from_ratio(1, 60);
        // gap=4, closing_speed=300, predicted_gap = 4 - 300/60 = -1 < 0
        let contact = speculative_contact(
            Vec3Fix::from_int(-3, 0, 0),
            Vec3Fix::from_int(300, 0, 0),
            Fix128::ONE,
            Vec3Fix::from_int(3, 0, 0),
            Vec3Fix::ZERO,
            Fix128::ONE,
            dt,
        );
        assert!(
            contact.is_some(),
            "Fast-closing spheres should generate speculative contact"
        );
    }

    #[test]
    fn test_speculative_contact_separating() {
        let dt = Fix128::from_ratio(1, 60);
        let contact = speculative_contact(
            Vec3Fix::from_int(-3, 0, 0),
            Vec3Fix::from_int(-10, 0, 0), // moving away
            Fix128::ONE,
            Vec3Fix::from_int(3, 0, 0),
            Vec3Fix::ZERO,
            Fix128::ONE,
            dt,
        );
        assert!(
            contact.is_none(),
            "Separating spheres should not generate contact"
        );
    }

    #[test]
    fn test_capsule_plane_toi() {
        let toi = capsule_plane_toi(
            Vec3Fix::from_int(0, 10, -1),
            Vec3Fix::from_int(0, 10, 1),
            Fix128::ONE,
            Vec3Fix::from_int(0, -20, 0),
            Vec3Fix::UNIT_Y,
            Fix128::ZERO,
        );
        let toi = toi.expect("Should find capsule-plane collision");
        assert!(toi.t > Fix128::ZERO && toi.t < Fix128::ONE);
    }

    #[test]
    fn test_sphere_capsule_toi() {
        let toi = sphere_capsule_toi(
            Vec3Fix::from_int(-10, 0, 0),
            Fix128::ONE,
            Vec3Fix::from_int(20, 0, 0),
            Vec3Fix::from_int(5, -2, 0),
            Vec3Fix::from_int(5, 2, 0),
            Fix128::ONE,
        );
        let toi = toi.expect("Should find sphere-capsule collision");
        assert!(toi.t > Fix128::ZERO && toi.t < Fix128::ONE);
    }

    #[test]
    fn test_aabb_plane_toi() {
        let aabb = AABB::new(Vec3Fix::from_int(-1, 8, -1), Vec3Fix::from_int(1, 10, 1));
        let toi = aabb_plane_toi(
            &aabb,
            Vec3Fix::from_int(0, -20, 0),
            Vec3Fix::UNIT_Y,
            Fix128::ZERO,
        );
        let toi = toi.expect("Should find AABB-plane collision");
        assert!(toi.t > Fix128::ZERO && toi.t < Fix128::ONE);
    }

    #[test]
    fn test_aabb_plane_miss() {
        let aabb = AABB::new(Vec3Fix::from_int(-1, 8, -1), Vec3Fix::from_int(1, 10, 1));
        let toi = aabb_plane_toi(
            &aabb,
            Vec3Fix::from_int(0, 20, 0), // Moving away
            Vec3Fix::UNIT_Y,
            Fix128::ZERO,
        );
        assert!(toi.is_none());
    }

    // ---- mutation-score tests (2026-09-15) ----------------------------

    fn fi(n: i64) -> Fix128 {
        Fix128::from_int(n)
    }

    fn r(n: i64, d: i64) -> Fix128 {
        Fix128::from_ratio(n, d)
    }

    fn v3i(x: i64, y: i64, z: i64) -> Vec3Fix {
        Vec3Fix::from_int(x, y, z)
    }

    #[test]
    fn needs_ccd_requires_both_displacement_and_speed_thresholds() {
        let cfg = CcdConfig::default(); // velocity_threshold 5
                                        // speed 8, dt 1/4 → 変位 2 > r/2 (r=2 → 1) かつ 8 > 5 → true
        assert!(needs_ccd(v3i(8, 0, 0), fi(2), r(1, 4), &cfg));
        // 変位不足: speed 8, dt 1/16 → 0.5 == r/2 → `>` false
        assert!(!needs_ccd(v3i(8, 0, 0), fi(2), r(1, 16), &cfg));
        // 速度不足: speed 4 (< 5) だが変位 4 > 1
        assert!(!needs_ccd(v3i(4, 0, 0), fi(2), fi(1), &cfg));
        // 速度ちょうど 5 は `>` false
        assert!(!needs_ccd(v3i(5, 0, 0), fi(2), fi(1), &cfg));
        assert!(needs_ccd(v3i(0, 0, 6), fi(2), fi(1), &cfg));
    }

    #[test]
    fn sphere_sphere_toi_closed_form() {
        // A at 0 r=1 速度 (8,0,0)、B at (10,0,0) r=1 静止 → 接触は距離 2 → t = (10-2)/8 = 1
        let toi = sphere_sphere_toi(
            Vec3Fix::ZERO,
            fi(1),
            v3i(8, 0, 0),
            v3i(10, 0, 0),
            fi(1),
            Vec3Fix::ZERO,
        )
        .expect("hit at t=1");
        assert_eq!(toi.t, Fix128::ONE);
        assert_eq!(toi.normal, v3i(1, 0, 0));
        assert_eq!(toi.point, v3i(9, 0, 0)); // pos_a(8) + n * r_a
                                             // 相対速度: B も逆向き (-8) → t = 8/16 = 1/2、point = 4 + 1
        let t2 = sphere_sphere_toi(
            Vec3Fix::ZERO,
            fi(1),
            v3i(8, 0, 0),
            v3i(10, 0, 0),
            fi(1),
            v3i(-8, 0, 0),
        )
        .expect("t=1/2");
        assert_eq!(t2.t, r(1, 2));
        assert_eq!(t2.point, v3i(5, 0, 0));
        // 半径が効く: r_b = 3 → 距離 4 で接触 → t = 6/8 = 3/4
        let t3 = sphere_sphere_toi(
            Vec3Fix::ZERO,
            fi(1),
            v3i(8, 0, 0),
            v3i(10, 0, 0),
            fi(3),
            Vec3Fix::ZERO,
        )
        .expect("t=3/4");
        assert_eq!(t3.t, r(3, 4));
        // 届かない (t > 1)、離れていく、横にずれて外れる、静止
        assert!(sphere_sphere_toi(
            Vec3Fix::ZERO,
            fi(1),
            v3i(4, 0, 0),
            v3i(10, 0, 0),
            fi(1),
            Vec3Fix::ZERO
        )
        .is_none());
        assert!(sphere_sphere_toi(
            Vec3Fix::ZERO,
            fi(1),
            v3i(-8, 0, 0),
            v3i(10, 0, 0),
            fi(1),
            Vec3Fix::ZERO
        )
        .is_none());
        assert!(sphere_sphere_toi(
            Vec3Fix::ZERO,
            fi(1),
            v3i(8, 0, 0),
            v3i(10, 5, 0),
            fi(1),
            Vec3Fix::ZERO
        )
        .is_none());
        assert!(sphere_sphere_toi(
            Vec3Fix::ZERO,
            fi(1),
            Vec3Fix::ZERO,
            v3i(10, 0, 0),
            fi(1),
            Vec3Fix::ZERO
        )
        .is_none());
        // 既に重なっている → t = 0、normal は a→b
        let ov = sphere_sphere_toi(
            Vec3Fix::ZERO,
            fi(1),
            Vec3Fix::ZERO,
            v3i(1, 0, 0),
            fi(1),
            Vec3Fix::ZERO,
        )
        .expect("overlap");
        assert_eq!(ov.t, Fix128::ZERO);
        assert_eq!(ov.normal, v3i(1, 0, 0));
        assert_eq!(ov.point, v3i(1, 0, 0));
        // 接線 (disc == 0): B at (10, 2, 0) r=1、A r=1 → 距離 2 の接線経路 → t = 10/8 > 1 → None、速度 16 → t = 10/16
        let tan = sphere_sphere_toi(
            Vec3Fix::ZERO,
            fi(1),
            v3i(16, 0, 0),
            v3i(10, 2, 0),
            fi(1),
            Vec3Fix::ZERO,
        )
        .expect("tangent");
        assert_eq!(tan.t, r(5, 8));
    }

    #[test]
    fn sphere_plane_toi_closed_form() {
        // 平面 y = 0 (normal +y、offset 0)、球 center (0,5,0) r=1 速度 (0,-8,0) → t = (1-5)/(-8) = 1/2
        let toi = sphere_plane_toi(
            v3i(0, 5, 0),
            fi(1),
            v3i(0, -8, 0),
            v3i(0, 1, 0),
            Fix128::ZERO,
        )
        .expect("hit");
        assert_eq!(toi.t, r(1, 2));
        assert_eq!(toi.point, v3i(0, 0, 0)); // center + v t - n r = (0,1,0) - (0,1,0)
        assert_eq!(toi.normal, v3i(0, 1, 0));
        // offset が効く: 平面 y = 2 → dist 3 → t = (1-3)/(-8) = 1/4、point = (0, 2, 0)
        let off =
            sphere_plane_toi(v3i(0, 5, 0), fi(1), v3i(0, -8, 0), v3i(0, 1, 0), fi(2)).expect("hit");
        assert_eq!(off.t, r(1, 4));
        assert_eq!(off.point, v3i(0, 2, 0));
        // 離れていく / 平行 / 届かない
        assert!(sphere_plane_toi(
            v3i(0, 5, 0),
            fi(1),
            v3i(0, 8, 0),
            v3i(0, 1, 0),
            Fix128::ZERO
        )
        .is_none());
        assert!(sphere_plane_toi(
            v3i(0, 5, 0),
            fi(1),
            v3i(8, 0, 0),
            v3i(0, 1, 0),
            Fix128::ZERO
        )
        .is_none());
        assert!(sphere_plane_toi(
            v3i(0, 5, 0),
            fi(1),
            v3i(0, -2, 0),
            v3i(0, 1, 0),
            Fix128::ZERO
        )
        .is_none());
        // 既に貫通 (|dist| <= r): dist 1 == r → t 0、point は投影点
        let pen = sphere_plane_toi(
            v3i(3, 1, 0),
            fi(1),
            v3i(0, 8, 0),
            v3i(0, 1, 0),
            Fix128::ZERO,
        )
        .expect("touching");
        assert_eq!(pen.t, Fix128::ZERO);
        assert_eq!(pen.point, v3i(3, 0, 0));
        // 裏側から: center (0,-5,0)、速度 (0,8,0) → dist -5、近い面 (y = -4) が
        // 平面に触れる t = (-1 + 5)/8 = 1/2 (1.2.0 以前は遠い面の 3/4 = 通過時刻を返していた)
        // normal は球側 (-y)、接触点は平面上
        let back = sphere_plane_toi(
            v3i(0, -5, 0),
            fi(1),
            v3i(0, 8, 0),
            v3i(0, 1, 0),
            Fix128::ZERO,
        )
        .expect("from behind");
        assert_eq!(back.t, r(1, 2));
        assert_eq!(back.normal, v3i(0, -1, 0));
        assert_eq!(back.point, Vec3Fix::ZERO);
        // 裏側で離れる向き → None
        assert!(sphere_plane_toi(
            v3i(0, -5, 0),
            fi(1),
            v3i(0, -8, 0),
            v3i(0, 1, 0),
            Fix128::ZERO
        )
        .is_none());
    }

    #[test]
    fn conservative_advancement_converges_on_a_plane() {
        let cfg = CcdConfig {
            max_iterations: 32,
            tolerance: r(1, 1000),
            velocity_threshold: fi(5),
        };
        // 距離関数: 平面 x = 10 (signed distance = 10 - x、normal -x 向き)
        let plane = |p: Vec3Fix| (fi(10) - p.x, v3i(-1, 0, 0));
        // start 0、変位 (16,0,0)、r=1 → 接触は x = 9 → t = 9/16 (gap は幾何級数で 0 に収束)
        let toi = conservative_advancement(Vec3Fix::ZERO, v3i(16, 0, 0), fi(1), plane, &cfg)
            .expect("hit");
        assert!((toi.t - r(9, 16)).abs() < r(1, 1000), "t {:?}", toi.t);
        assert_eq!(toi.normal, v3i(-1, 0, 0));
        // 届かない (変位 4 → x=4、gap 5)、速度 0
        assert!(
            conservative_advancement(Vec3Fix::ZERO, v3i(4, 0, 0), fi(1), plane, &cfg).is_none()
        );
        assert!(
            conservative_advancement(Vec3Fix::ZERO, Vec3Fix::ZERO, fi(1), plane, &cfg).is_none()
        );
        // 既に tolerance 内 (start x = 9) → t = 0
        let now = conservative_advancement(v3i(9, 0, 0), v3i(16, 0, 0), fi(1), plane, &cfg)
            .expect("immediate");
        assert_eq!(now.t, Fix128::ZERO);
        // max_iterations 1 では収束せず None
        let one = CcdConfig {
            max_iterations: 1,
            ..cfg
        };
        assert!(
            conservative_advancement(Vec3Fix::ZERO, v3i(16, 0, 0), fi(1), plane, &one).is_none()
        );
    }

    #[test]
    fn swept_aabb_entry_time_per_axis_and_overlap_cases() {
        let m = AABB::new(v3i(-1, -1, -1), v3i(1, 1, 1));
        let target = AABB::new(v3i(5, -1, -1), v3i(7, 1, 1));
        // x で 4 離れ、速度 8 → t = 1/2
        assert_eq!(swept_aabb(&m, v3i(8, 0, 0), &target), Some(r(1, 2)));
        // 速度 2 → t = 2 > 1 → None
        assert_eq!(swept_aabb(&m, v3i(2, 0, 0), &target), None);
        // 逆向き → None、y でずれて通過しない → None
        assert_eq!(swept_aabb(&m, v3i(-8, 0, 0), &target), None);
        assert_eq!(
            swept_aabb(&m, v3i(8, 0, 0), &AABB::new(v3i(5, 3, -1), v3i(7, 5, 1))),
            None
        );
        // 斜め: y でも 4 離れた target、速度 (8, 8, 0) → x,y とも t 1/2 で進入 → 1/2
        assert_eq!(
            swept_aabb(&m, v3i(8, 8, 0), &AABB::new(v3i(5, 5, -1), v3i(7, 7, 1))),
            Some(r(1, 2))
        );
        // 各軸の enter は max 側: x は 1/2、y は 1/4 で進入 → 1/2
        assert_eq!(
            swept_aabb(&m, v3i(8, 8, 0), &AABB::new(v3i(5, 3, -1), v3i(7, 5, 1))),
            Some(r(1, 2))
        );
        // y 軸と z 軸単独
        assert_eq!(
            swept_aabb(&m, v3i(0, 8, 0), &AABB::new(v3i(-1, 5, -1), v3i(1, 7, 1))),
            Some(r(1, 2))
        );
        assert_eq!(
            swept_aabb(
                &m,
                v3i(0, 0, -8),
                &AABB::new(v3i(-1, -1, -7), v3i(1, 1, -5))
            ),
            Some(r(1, 2))
        );
        // 既に重なっている → 0、静止で重ならない → None、静止で重なる → 0
        assert_eq!(
            swept_aabb(&m, v3i(8, 0, 0), &AABB::new(Vec3Fix::ZERO, v3i(2, 2, 2))),
            Some(Fix128::ZERO)
        );
        assert_eq!(swept_aabb(&m, Vec3Fix::ZERO, &target), None);
        assert_eq!(
            swept_aabb(&m, Vec3Fix::ZERO, &AABB::new(Vec3Fix::ZERO, v3i(2, 2, 2))),
            Some(Fix128::ZERO)
        );
        // 速度ちょうど 4 → t = 1 (`<=` 境界)
        assert_eq!(swept_aabb(&m, v3i(4, 0, 0), &target), Some(Fix128::ONE));
    }

    #[test]
    fn slab_test_orders_times_and_handles_static_axis() {
        // a [-1,1] → b [5,7]、vel 8: t0 = (5-1)/8 = 1/2、t1 = (7+1)/8 = 1
        assert_eq!(
            slab_test(fi(-1), fi(1), fi(5), fi(7), fi(8)),
            Some((r(1, 2), fi(1)))
        );
        // 負の速度では swap される: a [5,7] → b [-1,1]、vel -8: t0 = (-1-7)/-8 = 1、t1 = (1-5)/-8 = 1/2 → (1/2, 1)
        assert_eq!(
            slab_test(fi(5), fi(7), fi(-1), fi(1), fi(-8)),
            Some((r(1, 2), fi(1)))
        );
        // 静止: 重なりなし → None、重なり / 接触 → 無限区間
        assert_eq!(slab_test(fi(-1), fi(1), fi(5), fi(7), Fix128::ZERO), None);
        assert_eq!(
            slab_test(fi(-1), fi(1), fi(0), fi(7), Fix128::ZERO),
            Some((fi(-1000000), fi(1000000)))
        );
        assert_eq!(
            slab_test(fi(-1), fi(1), fi(1), fi(7), Fix128::ZERO),
            Some((fi(-1000000), fi(1000000)))
        );
        assert_eq!(
            slab_test(fi(-1), fi(1), fi(-7), fi(-1), Fix128::ZERO),
            Some((fi(-1000000), fi(1000000)))
        );
    }

    #[test]
    fn speculative_contact_predicts_gap_breach() {
        // A at 0 r=1、B at (10,0,0) r=1、gap 8、closing 8*dt: dt 1/2 → predicted 4 > 0 → None
        assert!(speculative_contact(
            Vec3Fix::ZERO,
            v3i(8, 0, 0),
            fi(1),
            v3i(10, 0, 0),
            Vec3Fix::ZERO,
            fi(1),
            r(1, 2)
        )
        .is_none());
        // dt 2 → predicted -8 → depth 8
        let c = speculative_contact(
            Vec3Fix::ZERO,
            v3i(8, 0, 0),
            fi(1),
            v3i(10, 0, 0),
            Vec3Fix::ZERO,
            fi(1),
            fi(2),
        )
        .expect("breach");
        assert_eq!(c.depth, fi(8));
        // normal points from B to A (crate-wide Contact convention)
        assert_eq!(c.normal, v3i(-1, 0, 0));
        assert_eq!(c.point_a, v3i(1, 0, 0));
        assert_eq!(c.point_b, v3i(9, 0, 0));
        // predicted == 0 ちょうど (dt 1) は `<` false → None
        assert!(speculative_contact(
            Vec3Fix::ZERO,
            v3i(8, 0, 0),
            fi(1),
            v3i(10, 0, 0),
            Vec3Fix::ZERO,
            fi(1),
            fi(1)
        )
        .is_none());
        // 離れる向き → None、既に重なり → depth = -gap
        assert!(speculative_contact(
            Vec3Fix::ZERO,
            v3i(-8, 0, 0),
            fi(1),
            v3i(10, 0, 0),
            Vec3Fix::ZERO,
            fi(1),
            fi(9)
        )
        .is_none());
        let ov = speculative_contact(
            Vec3Fix::ZERO,
            Vec3Fix::ZERO,
            fi(1),
            v3i(1, 0, 0),
            Vec3Fix::ZERO,
            fi(1),
            fi(1),
        )
        .expect("overlap");
        assert_eq!(ov.depth, fi(1));
        assert_eq!(ov.point_b, Vec3Fix::ZERO);
        // 同一点 → None、B の速度も効く (B が -8 → closing 16、dt 1 → predicted -8)
        assert!(speculative_contact(
            Vec3Fix::ZERO,
            v3i(8, 0, 0),
            fi(1),
            Vec3Fix::ZERO,
            Vec3Fix::ZERO,
            fi(1),
            fi(1)
        )
        .is_none());
        let both = speculative_contact(
            Vec3Fix::ZERO,
            v3i(8, 0, 0),
            fi(1),
            v3i(10, 0, 0),
            v3i(-8, 0, 0),
            fi(1),
            fi(1),
        )
        .expect("both");
        assert_eq!(both.depth, fi(8));
        // adaptive_toi_substeps: 衝突コースなら max、そうでなければ 1、max 0 は 1 に clamp
        assert_eq!(
            adaptive_toi_substeps(
                Vec3Fix::ZERO,
                v3i(8, 0, 0),
                fi(1),
                v3i(10, 0, 0),
                Vec3Fix::ZERO,
                fi(1),
                fi(2),
                6
            ),
            6
        );
        assert_eq!(
            adaptive_toi_substeps(
                Vec3Fix::ZERO,
                v3i(8, 0, 0),
                fi(1),
                v3i(10, 0, 0),
                Vec3Fix::ZERO,
                fi(1),
                r(1, 2),
                6
            ),
            1
        );
        assert_eq!(
            adaptive_toi_substeps(
                Vec3Fix::ZERO,
                v3i(8, 0, 0),
                fi(1),
                v3i(10, 0, 0),
                Vec3Fix::ZERO,
                fi(1),
                fi(2),
                0
            ),
            1
        );
    }

    #[test]
    fn capsule_and_aabb_plane_toi_use_closest_feature() {
        let n = v3i(0, 1, 0);
        // capsule 端点 a (0,5,0) / b (0,9,0) r=1、速度 (0,-8,0) → 近い方 a → t = (1-5)/-8 = 1/2
        let cap = capsule_plane_toi(
            v3i(0, 5, 0),
            v3i(0, 9, 0),
            fi(1),
            v3i(0, -8, 0),
            n,
            Fix128::ZERO,
        )
        .expect("hit");
        assert_eq!(cap.t, r(1, 2));
        // 端点を入れ替えても同じ (b が近い場合の分岐)
        let cap2 = capsule_plane_toi(
            v3i(0, 9, 0),
            v3i(0, 5, 0),
            fi(1),
            v3i(0, -8, 0),
            n,
            Fix128::ZERO,
        )
        .expect("hit");
        assert_eq!(cap2.t, r(1, 2));
        // sphere_capsule: 球 (0,0,0) r=1 速度 (8,0,0)、capsule 線分 (10,-5,0)-(10,5,0) r=1 → 最近点 (10,0,0) → t = 1
        let sc = sphere_capsule_toi(
            Vec3Fix::ZERO,
            fi(1),
            v3i(8, 0, 0),
            v3i(10, -5, 0),
            v3i(10, 5, 0),
            fi(1),
        )
        .expect("hit");
        assert_eq!(sc.t, Fix128::ONE);
        // clamp: 球が線分の延長上 (y = 9) → 最近点は端 (10,5,0) → 距離 √(100+16)... 横方向 4 のずれで外れる (速度 8 では届かない)
        assert!(sphere_capsule_toi(
            v3i(0, 9, 0),
            fi(1),
            v3i(8, 0, 0),
            v3i(10, -5, 0),
            v3i(10, 5, 0),
            fi(1)
        )
        .is_none());
        // 退化 capsule (a == b) は球扱い
        let deg = sphere_capsule_toi(
            Vec3Fix::ZERO,
            fi(1),
            v3i(8, 0, 0),
            v3i(10, 0, 0),
            v3i(10, 0, 0),
            fi(1),
        )
        .expect("sphere");
        assert_eq!(deg.t, Fix128::ONE);
        // aabb_plane: 箱 [1,3]³ 速度 (0,-8,0)、平面 y=0 → 最下点 y=1 → t = 1/8、point は support 頂点 + 移動
        let ab = aabb_plane_toi(
            &AABB::new(v3i(1, 1, 1), v3i(3, 3, 3)),
            v3i(0, -8, 0),
            n,
            Fix128::ZERO,
        )
        .expect("hit");
        assert_eq!(ab.t, r(1, 8));
        assert_eq!(ab.normal, n);
        // 法線が -y なら support は max 側 (y=3)、平面 y = 5 (offset -5 for normal -y): dist = -3 + 5 = 2、速度 (0,8,0) → vel_toward -8 → t = 2/8 = 1/4
        let ab2 = aabb_plane_toi(
            &AABB::new(v3i(1, 1, 1), v3i(3, 3, 3)),
            v3i(0, 8, 0),
            v3i(0, -1, 0),
            fi(-5),
        )
        .expect("hit");
        assert_eq!(ab2.t, r(1, 4));
        // 離れる / 既に貫通 (t 0) / 平行
        assert!(aabb_plane_toi(
            &AABB::new(v3i(1, 1, 1), v3i(3, 3, 3)),
            v3i(0, 8, 0),
            n,
            Fix128::ZERO
        )
        .is_none());
        let pen = aabb_plane_toi(
            &AABB::new(v3i(1, -1, 1), v3i(3, 3, 3)),
            v3i(0, 8, 0),
            n,
            Fix128::ZERO,
        )
        .expect("penetrating");
        assert_eq!(pen.t, Fix128::ZERO);
        assert_eq!(pen.point, v3i(1, -1, 1));
        assert!(aabb_plane_toi(
            &AABB::new(v3i(1, 1, 1), v3i(3, 3, 3)),
            v3i(8, 0, 0),
            n,
            Fix128::ZERO
        )
        .is_none());
    }

    // ---- mutation-score tests, round 2 (2026-09-15) ---------------------
    //
    // Each test below names the surviving cargo-mutants mutant it kills
    // (line numbers refer to the non-test code above). All inputs are chosen
    // so that the arithmetic is exact in I64F64 (powers of two, perfect
    // squares), so equality assertions are used unless noted otherwise.

    /// Kills L52 `>` -> `>=` (displacement test in `needs_ccd`).
    ///
    /// speed 8, dt 1/16 -> displacement 0.5; radius 1 -> half 0.5.
    /// The contract is strict (`displacement > radius/2`), so exactly on the
    /// boundary CCD is NOT needed even though speed 8 > threshold 5.
    #[test]
    fn needs_ccd_displacement_boundary_is_strict() {
        let cfg = CcdConfig::default();
        assert!(!needs_ccd(v3i(8, 0, 0), fi(1), r(1, 16), &cfg));
        // One step past the boundary (displacement 1.0 > 0.5) -> needed.
        assert!(needs_ccd(v3i(8, 0, 0), fi(1), r(1, 8), &cfg));
    }

    /// Kills L83 `*` -> `/` (contact point of the already-overlapping branch
    /// in `sphere_sphere_toi`).
    ///
    /// A at (3,0,0) r=2, B at (4,0,0) r=1: c = 1 - 9 < 0 -> overlap,
    /// normal = +x, point = center_a + normal * 2 = (5,0,0)
    /// (normal / 2 would give (3.5,0,0)).
    #[test]
    fn sphere_sphere_toi_overlap_point_scales_with_radius_a() {
        let toi = sphere_sphere_toi(
            v3i(3, 0, 0),
            fi(2),
            Vec3Fix::ZERO,
            v3i(4, 0, 0),
            fi(1),
            Vec3Fix::ZERO,
        )
        .expect("overlapping");
        assert_eq!(toi.t, Fix128::ZERO);
        assert_eq!(toi.normal, v3i(1, 0, 0));
        assert_eq!(toi.point, v3i(5, 0, 0));
    }

    /// Kills L104 `+` -> `-` (pos_b), L105 `-` -> `+` (normal direction) and
    /// L106 `*` -> `/` (point) in `sphere_sphere_toi`.
    ///
    /// Oblique, non-collinear impact so that every mutant changes the result:
    /// A: center (0,1,0), r 3/2, vel (8,0,0); B: center (8,7,0), r 1/2,
    /// vel (0,-8,0).
    /// rel_pos = (8,6,0), rel_vel = (-8,-8,0), combined_r = 2
    /// a = 128, b = 2*(-64-48) = -224, c = 100 - 4 = 96
    /// disc = 224^2 - 4*128*96 = 50176 - 49152 = 1024, sqrt = 32
    /// t = (224 - 32) / 256 = 3/4 (exact)
    /// pos_a = (6,1,0), pos_b = (8,1,0) -> normal = (1,0,0)
    /// point = pos_a + normal * 3/2 = (15/2, 1, 0)
    /// - L104 mutant: pos_b = (8,13,0) -> normal = normalize(2,12,0) != +x
    /// - L105 mutant: normal = normalize(14,2,0) != +x
    /// - L106 mutant: point = (6 + 2/3, 1, 0)
    #[test]
    fn sphere_sphere_toi_oblique_impact_closed_form() {
        let toi = sphere_sphere_toi(
            v3i(0, 1, 0),
            r(3, 2),
            v3i(8, 0, 0),
            v3i(8, 7, 0),
            r(1, 2),
            v3i(0, -8, 0),
        )
        .expect("hit at t=3/4");
        assert_eq!(toi.t, r(3, 4));
        assert_eq!(toi.normal, v3i(1, 0, 0));
        assert_eq!(toi.point, Vec3Fix::new(r(15, 2), fi(1), Fix128::ZERO));
    }

    /// Kills L134 `*` -> `/` (penetrating-branch point) and L150 `*` -> `/`
    /// (surface point, `plane_normal * radius`) in `sphere_plane_toi`.
    ///
    /// Penetrating: center (3, 5/2, 0), r 1, plane y = 2 -> dist 1/2 <= r,
    /// point = center - n * dist = (3, 2, 0)  (n / dist gives (3, 1/2, 0)).
    /// Surface: center (0,5,0), r 2, vel (0,-8,0), plane y = 0:
    /// t = (2 - 5) / (-8) = 3/8, point = (0,5,0) + (0,-3,0) - (0,2,0) = 0
    /// (n / r gives (0, 3/2, 0)).
    #[test]
    fn sphere_plane_toi_points_scale_with_dist_and_radius() {
        let n = v3i(0, 1, 0);
        let pen = sphere_plane_toi(
            Vec3Fix::new(fi(3), r(5, 2), Fix128::ZERO),
            fi(1),
            v3i(0, 8, 0),
            n,
            fi(2),
        )
        .expect("penetrating");
        assert_eq!(pen.t, Fix128::ZERO);
        assert_eq!(pen.point, v3i(3, 2, 0));

        let hit = sphere_plane_toi(v3i(0, 5, 0), fi(2), v3i(0, -8, 0), n, Fix128::ZERO)
            .expect("surface hit");
        assert_eq!(hit.t, r(3, 8));
        assert_eq!(hit.point, Vec3Fix::ZERO);
    }

    /// Kills L185 `-` -> `+`, L185 `*` -> `/` (contact point) and
    /// L198 `>` -> `>=` (t == 1 must still be checked) in
    /// `conservative_advancement`.
    ///
    /// Distance function: plane x = 10, signed distance 10 - x, normal -x.
    /// (1) start (8,0,0), r 2: dist 2, gap 0 -> immediate hit,
    ///     point = pos - normal * dist = (8,0,0) - (-2,0,0) = (10,0,0)
    ///     (`+` gives (6,0,0); normal / dist gives (8.5,0,0)).
    /// (2) start 0, displacement (9,0,0), r 1: iteration 0 has dist 10,
    ///     gap 9, speed 9 -> dt = 1 -> t = 1 exactly. `t > 1` is false so
    ///     iteration 1 evaluates pos (9,0,0): dist 1, gap 0 -> Some(t = 1).
    ///     With `>=` the function returns None at t == 1.
    #[test]
    fn conservative_advancement_contact_point_and_t_equal_one() {
        let cfg = CcdConfig::default();
        let plane = |p: Vec3Fix| (fi(10) - p.x, v3i(-1, 0, 0));

        let now = conservative_advancement(v3i(8, 0, 0), v3i(16, 0, 0), fi(2), plane, &cfg)
            .expect("immediate");
        assert_eq!(now.t, Fix128::ZERO);
        assert_eq!(now.point, v3i(10, 0, 0));

        let edge = conservative_advancement(Vec3Fix::ZERO, v3i(9, 0, 0), fi(1), plane, &cfg)
            .expect("touch exactly at t = 1");
        assert_eq!(edge.t, Fix128::ONE);
        assert_eq!(edge.point, v3i(10, 0, 0));
    }

    /// Kills the `t_enter > t_exit` mutants in `swept_aabb`:
    /// L224 `>` -> `==` / `>=` (x), L241 `>` -> `==` / `>=` (y),
    /// L258 `>` -> `==` / `>=` (z).
    ///
    /// Closed intervals: a corner-to-corner touch (`t_enter == t_exit`) is a
    /// hit, not a miss.
    /// - x axis: after the first slab `t_enter <= t_exit` always holds
    ///   (`slab_test` sorts), so equality needs zero-thickness boxes:
    ///   a = [0,0], b = [4,4], v 8 -> t0 = t1 = 1/2 -> Some(1/2).
    /// - y axis: m [-1,1]^3, v (8,8,0), target x [5,7] y [9,11]:
    ///   x (1/2, 1), y (1, 3/2) -> t_enter = t_exit = 1 -> Some(1).
    /// - z axis: same with v (8,0,8), target x [5,7] z [9,11] -> Some(1).
    #[test]
    fn swept_aabb_corner_touch_counts_as_hit() {
        let thin_m = AABB::new(v3i(0, -1, -1), v3i(0, 1, 1));
        let thin_t = AABB::new(v3i(4, -1, -1), v3i(4, 1, 1));
        assert_eq!(swept_aabb(&thin_m, v3i(8, 0, 0), &thin_t), Some(r(1, 2)));

        let m = AABB::new(v3i(-1, -1, -1), v3i(1, 1, 1));
        assert_eq!(
            swept_aabb(&m, v3i(8, 8, 0), &AABB::new(v3i(5, 9, -1), v3i(7, 11, 1))),
            Some(Fix128::ONE)
        );
        assert_eq!(
            swept_aabb(&m, v3i(8, 0, 8), &AABB::new(v3i(5, -1, 9), v3i(7, 1, 11))),
            Some(Fix128::ONE)
        );
    }

    /// Kills L240 `<` -> `==` (y exit) and L257 `<` -> `==` (z exit) in
    /// `swept_aabb`: the exit time must be lowered by a later axis.
    ///
    /// m [-1,1]^3, v (8,8,0), target x [5,7] y [1,2]:
    /// x (1/2, 1), y (0, 3/8) -> t_enter 1/2 > t_exit 3/8 -> None
    /// (the box leaves the y slab before entering the x slab).
    /// With the mutant t_exit stays 1 and the call returns Some(1/2).
    #[test]
    fn swept_aabb_exit_before_enter_on_later_axis_is_miss() {
        let m = AABB::new(v3i(-1, -1, -1), v3i(1, 1, 1));
        assert_eq!(
            swept_aabb(&m, v3i(8, 8, 0), &AABB::new(v3i(5, 1, -1), v3i(7, 2, 1))),
            None
        );
        assert_eq!(
            swept_aabb(&m, v3i(8, 0, 8), &AABB::new(v3i(5, -1, 1), v3i(7, 1, 2))),
            None
        );
    }

    /// Kills L383 `+` -> `-`, L383 `*` -> `/`, L384 `*` -> `/` (overlap
    /// branch) and L403 / L404 `*` -> `/` (speculative branch) in
    /// `speculative_contact`.
    ///
    /// Overlap: A (2,0,0) r 2, B (3,0,0) r 1/2: dist 1, gap -3/2,
    /// point_a = (2,0,0) + (1,0,0)*2 = (4,0,0), point_b = (3,0,0) - 1/2 = (5/2,0,0).
    /// Speculative: A 0 r 2 vel (8,0,0), B (10,0,0) r 1/2, dt 1:
    /// gap 15/2, closing 8 -> predicted -1/2 -> depth 1/2,
    /// point_a = (2,0,0), point_b = (19/2,0,0).
    #[test]
    fn speculative_contact_points_scale_with_radii() {
        let ov = speculative_contact(
            v3i(2, 0, 0),
            Vec3Fix::ZERO,
            fi(2),
            v3i(3, 0, 0),
            Vec3Fix::ZERO,
            r(1, 2),
            fi(1),
        )
        .expect("overlap");
        assert_eq!(ov.depth, r(3, 2));
        assert_eq!(ov.point_a, v3i(4, 0, 0));
        assert_eq!(
            ov.point_b,
            Vec3Fix::new(r(5, 2), Fix128::ZERO, Fix128::ZERO)
        );

        let sp = speculative_contact(
            Vec3Fix::ZERO,
            v3i(8, 0, 0),
            fi(2),
            v3i(10, 0, 0),
            Vec3Fix::ZERO,
            r(1, 2),
            fi(1),
        )
        .expect("speculative");
        assert_eq!(sp.depth, r(1, 2));
        assert_eq!(sp.point_a, v3i(2, 0, 0));
        assert_eq!(
            sp.point_b,
            Vec3Fix::new(r(19, 2), Fix128::ZERO, Fix128::ZERO)
        );
    }

    /// Kills L425 `-` -> `+` (dist_a), L426 `-` -> `+` (dist_b) and
    /// L428 `<` -> `<=` (tie-break) in `capsule_plane_toi`.
    ///
    /// Plane y = 2 (offset 2), r 1, vel (0,-8,0).
    /// - a y=5, b y=7: dist_a 3 < dist_b 5 -> endpoint a -> t = (1-3)/(-8) = 1/4.
    ///   L425 mutant: dist_a = 7 -> picks b -> t = 1/2.
    /// - a y=7, b y=5: dist_b 3 -> endpoint b -> t = 1/4.
    ///   L426 mutant: dist_b = 7 -> picks a -> t = 1/2.
    /// - Tie (capsule parallel to the plane): a (0,9,-1), b (0,9,1), r 1,
    ///   vel (0,-16,0), plane y = 0: `dist_a < dist_b` is false, so endpoint b
    ///   is used -> t = 1/2, point = (0,9,1) + (0,-8,0) - (0,1,0) = (0,0,1).
    ///   `<=` would pick a and report (0,0,-1).
    #[test]
    fn capsule_plane_toi_offset_and_tie_break() {
        let n = v3i(0, 1, 0);
        let a_near = capsule_plane_toi(v3i(0, 5, 0), v3i(0, 7, 0), fi(1), v3i(0, -8, 0), n, fi(2))
            .expect("hit");
        assert_eq!(a_near.t, r(1, 4));
        assert_eq!(a_near.point, v3i(0, 2, 0));

        let b_near = capsule_plane_toi(v3i(0, 7, 0), v3i(0, 5, 0), fi(1), v3i(0, -8, 0), n, fi(2))
            .expect("hit");
        assert_eq!(b_near.t, r(1, 4));
        assert_eq!(b_near.point, v3i(0, 2, 0));

        let tie = capsule_plane_toi(
            v3i(0, 9, -1),
            v3i(0, 9, 1),
            fi(1),
            v3i(0, -16, 0),
            n,
            Fix128::ZERO,
        )
        .expect("hit");
        assert_eq!(tie.t, r(1, 2));
        assert_eq!(tie.point, v3i(0, 0, 1));
    }

    /// Kills L455 `<` -> `==` (lower clamp of the segment parameter) in
    /// `sphere_capsule_toi`.
    ///
    /// Sphere (0,-9,0) r 1 vel (8,0,0); capsule (10,-5,0)-(10,5,0) r 1.
    /// t = ((-10,-4,0)·(0,10,0)) / 100 = -2/5 -> clamped to 0 -> closest
    /// point (10,-5,0); the sphere passes 4 below it (combined r 2) -> None.
    /// Without the clamp the closest point would be (10,-9,0) and the sphere
    /// would hit it at t = 1.
    #[test]
    fn sphere_capsule_toi_clamps_below_segment_start() {
        assert!(sphere_capsule_toi(
            v3i(0, -9, 0),
            fi(1),
            v3i(8, 0, 0),
            v3i(10, -5, 0),
            v3i(10, 5, 0),
            fi(1)
        )
        .is_none());
        // Control: level with the segment start it does hit at t = 1.
        let hit = sphere_capsule_toi(
            v3i(0, -5, 0),
            fi(1),
            v3i(8, 0, 0),
            v3i(10, -5, 0),
            v3i(10, 5, 0),
            fi(1),
        )
        .expect("hit");
        assert_eq!(hit.t, Fix128::ONE);
    }

    /// Kills L485 `<` -> `>` (support x), L490 `<` -> `<=` (support y) and
    /// L495 `<` -> `>` (support z) in `aabb_plane_toi`.
    ///
    /// AABB [1,3]^3.
    /// - Plane x = 10 with normal -x (offset -10), vel (8,0,0): support
    ///   (max.x, min.y, min.z) = (3,1,1), dist = -3 + 10 = 7, vel_toward -8,
    ///   t = 7/8, point = (3,1,1) + (7,0,0) = (10,1,1).
    ///   L485 mutant picks min.x -> dist 9 -> t 9/8 -> None.
    ///   L490 mutant picks max.y (normal.y == 0) -> point (10,3,1).
    /// - Plane x = -5 with normal +x (offset -5), vel (-8,0,0): support
    ///   min.x = 1, dist 6, t = 3/4 (mutant: max.x 3 -> dist 8 -> t 1).
    /// - Plane z = 10 with normal -z (offset -10), vel (0,0,8): support
    ///   max.z = 3, t = 7/8, point (1,1,10) (L495 mutant -> None).
    #[test]
    fn aabb_plane_toi_support_vertex_follows_normal_sign() {
        let bx = AABB::new(v3i(1, 1, 1), v3i(3, 3, 3));

        let neg_x = aabb_plane_toi(&bx, v3i(8, 0, 0), v3i(-1, 0, 0), fi(-10)).expect("hit");
        assert_eq!(neg_x.t, r(7, 8));
        assert_eq!(neg_x.point, v3i(10, 1, 1));

        let pos_x = aabb_plane_toi(&bx, v3i(-8, 0, 0), v3i(1, 0, 0), fi(-5)).expect("hit");
        assert_eq!(pos_x.t, r(3, 4));
        assert_eq!(pos_x.point, v3i(-5, 1, 1));

        let neg_z = aabb_plane_toi(&bx, v3i(0, 0, 8), v3i(0, 0, -1), fi(-10)).expect("hit");
        assert_eq!(neg_z.t, r(7, 8));
        assert_eq!(neg_z.point, v3i(1, 1, 10));
    }

    /// Kills L506 `>` -> `==` / `>=` (resting contact while separating),
    /// L526 `&&` -> `||` (t > 1 must be a miss) and L527 `+` -> `-`,
    /// `*` -> `/` (contact point) in `aabb_plane_toi`.
    ///
    /// - AABB resting on y = 0 (min.y = 0) moving away (0,8,0): dist == 0 is
    ///   not "moving away from the plane", it is the penetrating branch ->
    ///   Some(t = 0, point = support (1,0,1)).
    /// - AABB [1,3]^3, vel (0,-1/2,0): t = 1 / (1/2) = 2 > 1 -> None.
    /// - AABB [1,3]^3, vel (0,-8,0): t = 1/8,
    ///   point = (1,1,1) + (0,-8,0) * 1/8 = (1,0,1)
    ///   (`-` gives (1,2,1); velocity / t gives (1,-63,1)).
    #[test]
    fn aabb_plane_toi_resting_contact_and_contact_point() {
        let n = v3i(0, 1, 0);
        let resting = aabb_plane_toi(
            &AABB::new(v3i(1, 0, 1), v3i(3, 2, 3)),
            v3i(0, 8, 0),
            n,
            Fix128::ZERO,
        )
        .expect("resting contact");
        assert_eq!(resting.t, Fix128::ZERO);
        assert_eq!(resting.point, v3i(1, 0, 1));

        let bx = AABB::new(v3i(1, 1, 1), v3i(3, 3, 3));
        assert!(aabb_plane_toi(
            &bx,
            Vec3Fix::new(Fix128::ZERO, r(-1, 2), Fix128::ZERO),
            n,
            Fix128::ZERO
        )
        .is_none());

        let hit = aabb_plane_toi(&bx, v3i(0, -8, 0), n, Fix128::ZERO).expect("hit");
        assert_eq!(hit.t, r(1, 8));
        assert_eq!(hit.point, v3i(1, 0, 1));
    }

    // ---- coverage: closed-form boundaries (2026-10-07) -----------------

    /// `sphere_plane_toi` with the sphere wholly behind the plane
    /// (dist = -5 < -r = -1) and no velocity: it never reaches the plane,
    /// so there is no impact in this step.
    #[test]
    fn sphere_plane_toi_behind_the_plane_without_velocity_is_a_miss() {
        assert!(
            sphere_plane_toi(v3i(0, -5, 0), fi(1), Vec3Fix::ZERO, v3i(0, 1, 0), fi(0)).is_none()
        );
        // control: the same sphere moving up at 8 crosses y = -1 (near
        // surface at y = -4) after t = (-1 - (-5)) / 8 = 1/2
        let hit = sphere_plane_toi(v3i(0, -5, 0), fi(1), v3i(0, 8, 0), v3i(0, 1, 0), fi(0))
            .expect("rising sphere reaches the plane");
        assert_eq!(hit.t, r(1, 2));
    }

    /// `swept_aabb` slab exits.
    ///
    /// - x: moving [2e6, 2e6 + 1] with vx = 1 against target [0, 1]: the
    ///   x slab is t in [(0 - (2e6 + 1)) / 1, (1 - 2e6) / 1], which ends
    ///   before the initial window (-1e6) begins -> None.
    /// - z: vz = 0 and z ranges [0, 1] vs [5, 6] never overlap -> None,
    ///   although x and y alone would hit.
    /// - control: the same boxes with target z [0, 1] enter at
    ///   t = (2 - 1) / 4 = 1/4 for vx = 4.
    #[test]
    fn swept_aabb_x_window_and_static_z_separation_are_misses() {
        let far = AABB::new(v3i(2_000_000, 0, 0), v3i(2_000_001, 1, 1));
        let unit = AABB::new(v3i(0, 0, 0), v3i(1, 1, 1));
        assert!(swept_aabb(&far, v3i(1, 0, 0), &unit).is_none());

        let mover = AABB::new(v3i(0, 0, 0), v3i(1, 1, 1));
        let off_z = AABB::new(v3i(2, 0, 5), v3i(3, 1, 6));
        assert!(swept_aabb(&mover, v3i(4, 0, 0), &off_z).is_none());
        let in_z = AABB::new(v3i(2, 0, 0), v3i(3, 1, 1));
        assert_eq!(swept_aabb(&mover, v3i(4, 0, 0), &in_z), Some(r(1, 4)));
    }

    /// `adaptive_toi_substeps` on a collision course: the count is the
    /// smallest n with n * step >= v_max * dt, where v_max is the L-inf
    /// norm of the faster velocity and step = min(r_min / 2, 1/10).
    ///
    /// A (r = 1/8) at the origin moving (1, 2, 8), B (r = 1) at (0, 0, 2)
    /// at rest, dt = 1/8: v_max = 8 (the z component), travel = 1,
    /// step = (1/8) / 2 = 1/16, n = 16. Swapping the roles (B moving, the
    /// small radius second) gives the same 16.
    ///
    /// `solver_tgs::adaptive_substeps_for_ccd` (the formula this oracle
    /// pins) is itself `std`-gated; see [`adaptive_toi_substeps`]'s
    /// `# no_std` doc for the documented `max_substeps` fallback this test
    /// does not apply to.
    #[cfg(feature = "std")]
    #[test]
    fn adaptive_toi_substeps_uses_the_z_dominated_speed_and_the_smaller_radius() {
        let n = adaptive_toi_substeps(
            Vec3Fix::ZERO,
            v3i(1, 2, 8),
            r(1, 8),
            v3i(0, 0, 2),
            Vec3Fix::ZERO,
            fi(1),
            r(1, 8),
            100,
        );
        assert_eq!(n, 16);
        let swapped = adaptive_toi_substeps(
            v3i(0, 0, 2),
            Vec3Fix::ZERO,
            fi(1),
            Vec3Fix::ZERO,
            v3i(1, 2, 8),
            r(1, 8),
            r(1, 8),
            100,
        );
        assert_eq!(swapped, 16);
    }

    fn sweep_world() -> (crate::solver::PhysicsWorld, usize) {
        use crate::solver::{PhysicsConfig, PhysicsWorld, RigidBody};
        let mut w = PhysicsWorld::new(PhysicsConfig::default());
        let a = w.add_body_with_radius(RigidBody::new(Vec3Fix::ZERO, fi(1)), r(1, 2));
        (w, a)
    }

    /// `PhysicsWorld::time_of_impact` against a static sphere.
    ///
    /// Mover r = 1/2 at the origin, obstacle r = 1/4 at (3, 0, 0),
    /// velocity (3, 0, 0), dt = 3/2: travel 9/2, gap 3 - 1/2 - 1/4 = 9/4,
    /// t = (9/4) / (9/2) = 1/2, contact on the obstacle at x = 11/4.
    #[test]
    fn world_time_of_impact_is_gap_over_travel() {
        use crate::solver::RigidBody;
        let (mut w, a) = sweep_world();
        w.add_body_with_radius(RigidBody::new_static(v3i(3, 0, 0)), r(1, 4));
        let f = crate::shape_raycast::RayFilter::default();
        let hit = w
            .time_of_impact(a, v3i(3, 0, 0), r(3, 2), &f)
            .expect("no SDF collider in this world has walls")
            .expect("hit");
        let tol = r(1, 1_000_000);
        assert!((hit.t - r(1, 2)).abs() < tol, "t = {:?}", hit.t);
        assert!(
            (hit.point.x - r(11, 4)).abs() < tol,
            "x = {:?}",
            hit.point.x
        );
        assert!(hit.point.y.abs() < tol && hit.point.z.abs() < tol);

        // moving away: nothing ahead within the travel
        assert_eq!(
            w.time_of_impact(a, v3i(-3, 0, 0), r(3, 2), &f)
                .expect("no SDF collider in this world has walls"),
            None
        );
        // documented `None` inputs: dt = 0, dt < 0, zero displacement,
        // body index out of range
        assert_eq!(
            w.time_of_impact(a, v3i(3, 0, 0), fi(0), &f)
                .expect("no SDF collider in this world has walls"),
            None
        );
        assert_eq!(
            w.time_of_impact(a, v3i(3, 0, 0), fi(-1), &f)
                .expect("no SDF collider in this world has walls"),
            None
        );
        assert_eq!(
            w.time_of_impact(a, Vec3Fix::ZERO, fi(1), &f)
                .expect("no SDF collider in this world has walls"),
            None
        );
        assert_eq!(
            w.time_of_impact(99, v3i(3, 0, 0), fi(1), &f)
                .expect("no SDF collider in this world has walls"),
            None
        );
    }

    /// A body without a collision radius collides with nothing.
    #[test]
    fn world_time_of_impact_of_a_body_without_radius_is_none() {
        use crate::solver::{PhysicsConfig, PhysicsWorld, RigidBody};
        let mut w = PhysicsWorld::new(PhysicsConfig::default());
        let bare = w.add_body(RigidBody::new(Vec3Fix::ZERO, fi(1)));
        w.add_body_with_radius(RigidBody::new_static(v3i(2, 0, 0)), fi(1));
        let f = crate::shape_raycast::RayFilter::default();
        assert_eq!(
            w.time_of_impact(bare, v3i(4, 0, 0), fi(1), &f)
                .expect("no SDF collider in this world has walls"),
            None
        );
    }

    /// Contact exactly at the end of the step: gap 3 - 1/2 - 1/2 = 2 and
    /// travel |(2, 0, 0)| * 1 = 2, so t = 1 (never past 1).
    #[test]
    fn world_time_of_impact_touching_at_the_end_of_the_step_is_one() {
        use crate::solver::RigidBody;
        let (mut w, a) = sweep_world();
        w.add_body_with_radius(RigidBody::new_static(v3i(3, 0, 0)), r(1, 2));
        let f = crate::shape_raycast::RayFilter::default();
        let hit = w
            .time_of_impact(a, v3i(2, 0, 0), fi(1), &f)
            .expect("no SDF collider in this world has walls")
            .expect("hit");
        assert!(hit.t <= fi(1));
        assert!((fi(1) - hit.t) < r(1, 1_000_000), "t = {:?}", hit.t);
        // half the step is not enough: gap 2 > travel 1
        assert_eq!(
            w.time_of_impact(a, v3i(2, 0, 0), r(1, 2), &f)
                .expect("no SDF collider in this world has walls"),
            None
        );
    }

    /// Already overlapping (centres 1 apart < 1/2 + 3/4): t = 0 and the
    /// point is the mover's own centre (the documented overlap report), in
    /// either direction of motion.
    #[test]
    fn world_time_of_impact_when_already_overlapping_is_zero_at_the_centre() {
        use crate::solver::RigidBody;
        let (mut w, a) = sweep_world();
        w.add_body_with_radius(RigidBody::new_static(v3i(1, 0, 0)), r(3, 4));
        let f = crate::shape_raycast::RayFilter::default();
        for vel in [v3i(1, 0, 0), v3i(-1, 0, 0)] {
            let hit = w
                .time_of_impact(a, vel, fi(1), &f)
                .expect("no SDF collider in this world has walls")
                .expect("overlap");
            assert_eq!(hit.t, Fix128::ZERO);
            assert_eq!(hit.point, Vec3Fix::ZERO);
        }
    }
}
