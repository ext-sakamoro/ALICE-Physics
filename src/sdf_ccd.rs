//! SDF Sphere Tracing CCD (Continuous Collision Detection)
//!
//! Uses sphere tracing (ray marching) along the SDF to detect
//! time of impact for arbitrary SDF shapes. Works with concave,
//! CSG, and fractal geometry — anything expressible as an SDF.
//!
//! # Algorithm
//!
//! 1. Start at body position at t=0
//! 2. Evaluate SDF distance at current position
//! 3. Advance along trajectory by `distance - radius` (safe step)
//! 4. Repeat until contact or t > 1
//!
//! This is a generalization of conservative advancement that directly
//! uses the SDF's Lipschitz property for optimal step sizes.
//!
//! Author: Moroya Sakamoto

#[cfg(feature = "std")]
use crate::ccd::TOI;
use crate::math::Fix128;
#[cfg(feature = "std")]
use crate::math::Vec3Fix;
#[cfg(feature = "std")]
use crate::sdf_collider::{SdfCollider, SdfFrame, SdfPairRefusal, SdfQuery, WalledFieldRefusal};

// ============================================================================
// SDF CCD Configuration
// ============================================================================

/// Configuration for SDF sphere tracing CCD
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfCcdConfig {
    /// Maximum sphere tracing iterations
    ///
    /// For a field with walls ([`crate::sdf_collider::SdfField::step_limit`]),
    /// a step that ends just past a wall counts as one iteration, so the
    /// budget has to cover the distance steps plus one step per wall the ray
    /// can cross.
    pub max_iterations: usize,
    /// Contact tolerance: `sphere_trace_sdf` stops when `gap <= tolerance`,
    /// `ray_march_sdf` when `distance < tolerance`
    pub tolerance: f32,
    /// Minimum velocity magnitude to trigger CCD
    pub velocity_threshold: Fix128,
    /// Safety margin multiplier for step size (< 1.0 for conservative)
    pub step_safety: f32,
}

impl Default for SdfCcdConfig {
    fn default() -> Self {
        Self {
            max_iterations: 64,
            tolerance: 0.001,
            velocity_threshold: Fix128::from_int(5),
            step_safety: 0.9,
        }
    }
}

// ============================================================================
// SDF Sphere Tracing CCD
// ============================================================================

/// Sphere trace a moving sphere against an SDF collider.
///
/// Returns time of impact in [0, 1] where:
/// - 0 = start of timestep (already penetrating)
/// - 1 = end of timestep
///
/// The sphere moves from `start` to `start + displacement` over [0, 1].
/// This is [`sphere_trace_sdf_field`] with the collider's field and
/// [`SdfCollider::frame`]; the two return the same result bit for bit.
///
/// # Errors
///
/// As [`sphere_trace_sdf_field`].
#[cfg(feature = "std")]
pub fn sphere_trace_sdf(
    start: Vec3Fix,
    displacement: Vec3Fix,
    radius: Fix128,
    sdf: &SdfCollider,
    config: &SdfCcdConfig,
) -> Result<Option<TOI>, WalledFieldRefusal> {
    sphere_trace_sdf_field(
        start,
        displacement,
        radius,
        &*sdf.field,
        &sdf.frame(),
        config,
    )
}

/// Sphere trace a moving sphere against a borrowed distance field.
///
/// The same computation as [`sphere_trace_sdf`], for a field that is not
/// owned by an [`SdfCollider`]: `field` is any [`SdfQuery`] (every
/// [`SdfField`](crate::sdf_collider::SdfField), or borrowed closures through
/// [`ClosureSdfQuery`](crate::sdf_collider::ClosureSdfQuery)) and need not be
/// `'static`, `Send` or `Sync`. `frame` places the field in the world
/// ([`SdfFrame::IDENTITY`] when the field is already in world coordinates).
///
/// The sphere of `radius` moves from `start` to `start + displacement` over
/// `t` in [0, 1]. Each iteration evaluates the gap `distance * scale - radius`
/// at the current position: when `gap <= config.tolerance` the hit is
/// returned (with the world normal of the field there and the point `pos -
/// normal * distance`), otherwise `t` advances by `gap * step_safety /
/// |displacement|`. A hit's `t` is therefore at most the true time of impact
/// and short of it by about `tolerance / |displacement|`.
///
/// Degenerate input:
/// - zero `displacement`: `None` (also when the sphere starts inside)
/// - zero `radius`: the trace of the centre point
/// - `config.max_iterations == 0`: `None` (no evaluation is made)
/// - `t` passing 1, or the iteration budget running out: `None`
///
/// # Errors
///
/// [`WalledFieldRefusal::ReachOverClearance`] when the field declares walls
/// ([`SdfQuery::query_wall_clearance`] finite) and `radius` exceeds their
/// clearance times the frame's scale ([`WalledFieldRefusal::NoClearance`]
/// when that clearance is not positive): the
/// field at the centre bounds the distance to the centre's own piece only,
/// and a piece across a wall can be within reach without the trace seeing it.
/// The field is read no further.
///
/// [`WalledFieldRefusal::StepLimit`] when, at a step of the march, a field
/// with walls answers a [`crate::sdf_collider::SdfField::step_limit`] that is
/// not positive or not a number (`+∞`, no wall ahead, is marched by the
/// distance): the march stops there and returns no time of impact.
#[cfg(feature = "std")]
pub fn sphere_trace_sdf_field<F: SdfQuery + ?Sized>(
    start: Vec3Fix,
    displacement: Vec3Fix,
    radius: Fix128,
    field: &F,
    frame: &SdfFrame,
    config: &SdfCcdConfig,
) -> Result<Option<TOI>, WalledFieldRefusal> {
    let radius_f32 = radius.to_f32();
    if let Some(refusal) = crate::sdf_collider::reach_refusal(field, frame.scale_f32(), radius_f32)
    {
        return Err(refusal);
    }
    sphere_trace_core(start, displacement, radius_f32, field, frame, config)
}

#[cfg(feature = "std")]
fn sphere_trace_core<F: SdfQuery + ?Sized>(
    start: Vec3Fix,
    displacement: Vec3Fix,
    radius_f32: f32,
    field: &F,
    frame: &SdfFrame,
    config: &SdfCcdConfig,
) -> Result<Option<TOI>, WalledFieldRefusal> {
    let scale = frame.scale_f32();
    let disp_len = displacement.length();

    if disp_len.is_zero() {
        return Ok(None);
    }

    let inv_disp_len = Fix128::ONE / disp_len;
    let mut t = Fix128::ZERO;

    for _ in 0..config.max_iterations {
        // Current position along trajectory
        let pos = start + displacement * t;

        // SDF distance query in local space
        let (lx, ly, lz) = frame.world_to_local(pos);
        let _distance_read = crate::sdf_collider::checked_reach(field, scale, radius_f32)?;
        let dist = field.query_distance(lx, ly, lz) * scale;

        // Gap = distance to surface minus sphere radius
        let gap = dist - radius_f32;

        if gap <= config.tolerance {
            // Contact found
            let _normal_read = crate::sdf_collider::checked_reach(field, scale, radius_f32)?;
            let (nx, ny, nz) = field.query_normal(lx, ly, lz);
            let normal = frame.local_normal_to_world(nx, ny, nz);
            let point = pos - normal * Fix128::from_f32(dist);

            return Ok(Some(TOI { t, point, normal }));
        }

        // Safe advance: the SDF guarantees no surface within `gap` distance
        let mut step = gap * config.step_safety;
        // Fields without walls never read the limit, so their trace is unchanged
        // bit for bit; asked at every step, since a field may gain walls.
        if field.query_walled() {
            let _limit_read = crate::sdf_collider::checked_reach(field, scale, radius_f32)?;
            let ldir = frame.world_dir_to_local(displacement * inv_disp_len);
            // The field is Lipschitz only up to the next wall: stop just past
            // it. The answer is read here, at every step, so it is checked
            // here (a field answers through `&self`).
            let local = field.query_step_limit(lx, ly, lz, ldir.0, ldir.1, ldir.2);
            if let Some(refusal) = crate::sdf_collider::step_limit_refusal(local) {
                return Err(refusal);
            }
            step = crate::det_math::min(step, local * scale);
        }
        let safe_step = Fix128::from_f32(step);
        let dt = safe_step * inv_disp_len;
        t = t + dt;

        if t > Fix128::ONE {
            return Ok(None); // No collision this timestep
        }
    }

    Ok(None) // Max iterations reached without convergence
}

/// Sphere trace a moving point (zero radius) against an SDF.
///
/// Simpler variant for raycasting against SDF geometry. `direction` need not
/// be normalized; the returned `t` and `max_distance` are distances along it.
///
/// A field with walls ([`crate::sdf_collider::SdfField::walled`]) is stepped
/// by the distance but never past its [`crate::sdf_collider::SdfField::step_limit`],
/// so a piece behind a wall is not stepped over; a field without walls is
/// marched exactly as before.
///
/// # Errors
///
/// [`WalledFieldRefusal::NoClearance`] when the field has
/// walls but no positive clearance, such as a modifier wrapping a field with
/// walls. The field is checked here, where it is read: a field answers
/// through `&self` and may change its answers after the collider was built
/// (and [`SdfCollider::field`] is a public field), so a check at construction
/// does not cover it; this read is the gate. The field is read no further.
///
/// [`WalledFieldRefusal::StepLimit`] when, at a step of the march, a field
/// with walls answers a [`crate::sdf_collider::SdfField::step_limit`] that is
/// not positive or not a number (`+∞`, no wall ahead, is marched by the
/// distance): the march stops there and returns no time of impact.
#[cfg(feature = "std")]
pub fn ray_march_sdf(
    origin: Vec3Fix,
    direction: Vec3Fix,
    max_distance: Fix128,
    sdf: &SdfCollider,
    config: &SdfCcdConfig,
) -> Result<Option<TOI>, WalledFieldRefusal> {
    let token = crate::sdf_collider::checked_reach_of(sdf, 0.0)?;
    ray_march_checked(origin, direction, max_distance, sdf, config, &token)
}

/// [`ray_march_sdf`] with a [`crate::sdf_collider::CheckedReach`] made for
/// `sdf`: the walls and clearance are read again (reach 0) and refused as
/// [`crate::sdf_collider::reach_refusal`] refuses them before the march.
#[cfg(feature = "std")]
pub(crate) fn ray_march_checked(
    origin: Vec3Fix,
    direction: Vec3Fix,
    max_distance: Fix128,
    sdf: &SdfCollider,
    config: &SdfCcdConfig,
    token: &crate::sdf_collider::CheckedReach,
) -> Result<Option<TOI>, WalledFieldRefusal> {
    token.read_collider(sdf, 0.0)?;
    let len_sq = direction.length_squared();
    if len_sq.is_zero() {
        return Ok(None);
    }
    // `t` is a distance (it is advanced by the SDF value and compared with
    // `max_distance`), so the direction has to be a unit vector: stepping
    // `dist` along `origin + direction * t` with `|direction| > 1` jumps
    // `|direction| * dist` and tunnels through the surface. A unit direction
    // (the common case) is used as given, bit for bit.
    let direction = if len_sq == Fix128::ONE {
        direction
    } else {
        direction.normalize()
    };
    let scale = sdf.scale_f32;
    let mut t = Fix128::ZERO;

    for _ in 0..config.max_iterations {
        let pos = origin + direction * t;

        let (lx, ly, lz) = sdf.world_to_local(pos);
        token.read_collider(sdf, 0.0)?;
        let dist = sdf.field.distance(lx, ly, lz) * scale;

        if dist < config.tolerance {
            token.read_collider(sdf, 0.0)?;
            let (nx, ny, nz) = sdf.field.normal(lx, ly, lz);
            let normal = sdf.local_normal_to_world(nx, ny, nz);
            let point = pos;

            return Ok(Some(TOI { t, point, normal }));
        }

        let mut step = dist * config.step_safety;
        // Fields without walls never read the limit, so their march is unchanged
        // bit for bit; asked at every step, since a field may gain walls.
        if sdf.field.walled() {
            token.read_collider(sdf, 0.0)?;
            let ldir = sdf.frame().world_dir_to_local(direction);
            // The field is Lipschitz only up to the next wall: stop just past
            // it. The answer is read here, at every step, so it is checked
            // here (a field answers through `&self`).
            let local = sdf.field.step_limit(lx, ly, lz, ldir.0, ldir.1, ldir.2);
            if let Some(refusal) = crate::sdf_collider::step_limit_refusal(local) {
                return Err(refusal);
            }
            step = crate::det_math::min(step, local * scale);
        }
        t = t + Fix128::from_f32(step);

        if t > max_distance {
            return Ok(None);
        }
    }

    Ok(None)
}

/// Batch sphere trace: test multiple bodies against multiple SDF colliders.
///
/// Returns (`body_index`, `sdf_index`, TOI) tuples for all detected impacts.
///
/// # Errors
///
/// [`SdfPairRefusal`] for the first (body, collider) pair, in body then
/// collider order, whose sweep [`sphere_trace_sdf`] refuses; no hits are
/// returned then.
#[cfg(feature = "std")]
pub fn batch_sphere_trace_sdf(
    bodies: &[crate::solver::RigidBody],
    displacements: &[Vec3Fix],
    radius: Fix128,
    sdf_colliders: &[SdfCollider],
    config: &SdfCcdConfig,
) -> Result<Vec<(usize, usize, TOI)>, SdfPairRefusal> {
    let mut results = Vec::new();

    for (body_idx, (body, disp)) in bodies.iter().zip(displacements.iter()).enumerate() {
        if body.is_static() {
            continue;
        }

        // Check if body is moving fast enough for CCD
        let speed = body.velocity.length();
        if speed < config.velocity_threshold {
            continue;
        }

        for (sdf_idx, sdf) in sdf_colliders.iter().enumerate() {
            if sdf.body_index == body_idx {
                continue;
            }

            let hit =
                sphere_trace_sdf(body.position, *disp, radius, sdf, config).map_err(|refusal| {
                    SdfPairRefusal {
                        body: body_idx,
                        collider: sdf_idx,
                        refusal,
                    }
                })?;
            if let Some(toi) = hit {
                results.push((body_idx, sdf_idx, toi));
            }
        }
    }

    // Sort by earliest TOI for deterministic processing
    results.sort_by_key(|a| a.2.t);
    Ok(results)
}

#[cfg(feature = "std")]
impl crate::solver::PhysicsWorld {
    /// Sweep the world's moving bodies against its SDF colliders.
    ///
    /// A body is swept as a sphere of [`PhysicsWorld::sdf_collision_radius`](crate::solver::PhysicsWorld::sdf_collision_radius)
    /// (the radius [`PhysicsWorld::sdf_contacts`](crate::solver::PhysicsWorld::sdf_contacts) gives a body without a shape)
    /// along `velocity * dt`; this is the continuous counterpart of the
    /// discrete push-out in [`PhysicsWorld::step`](crate::solver::PhysicsWorld::step), to be asked before a step to
    /// learn which fast bodies would tunnel through a thin SDF. Static bodies,
    /// sensors and bodies slower than `config.velocity_threshold` are skipped,
    /// and an SDF attached to the body itself is never tested against it. Hits
    /// come back as in [`batch_sphere_trace_sdf`], earliest time of impact first.
    /// An SDF attached to a body is swept at the pose it was given when it was
    /// added or at the end of the last step (see
    /// [`PhysicsWorld::sdf_contacts`](crate::solver::PhysicsWorld::sdf_contacts)).
    ///
    /// `dt` is the frame step.
    ///
    /// # Errors
    ///
    /// As [`batch_sphere_trace_sdf`]: a walled collider whose clearance is
    /// below [`PhysicsWorld::sdf_collision_radius`](crate::solver::PhysicsWorld::sdf_collision_radius).
    pub fn sdf_ccd_hits(
        &self,
        dt: Fix128,
        config: &SdfCcdConfig,
    ) -> Result<Vec<(usize, usize, TOI)>, SdfPairRefusal> {
        let displacements: Vec<Vec3Fix> = self
            .bodies
            .iter()
            .map(|b| {
                if b.is_sensor {
                    Vec3Fix::ZERO
                } else {
                    b.velocity * dt
                }
            })
            .collect();
        batch_sphere_trace_sdf(
            &self.bodies,
            &displacements,
            self.sdf_collision_radius,
            &self.sdf_colliders,
            config,
        )
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use crate::math::QuatFix;
    use crate::sdf_collider::{ClosureSdf, SdfCollider};

    fn unit_sphere() -> ClosureSdf {
        ClosureSdf::new(
            |x, y, z| z.mul_add(z, x.mul_add(x, y * y)).sqrt() - 1.0,
            |x, y, z| {
                let len = z.mul_add(z, x.mul_add(x, y * y)).sqrt();
                if len < 1e-10 {
                    (0.0, 1.0, 0.0)
                } else {
                    (x / len, y / len, z / len)
                }
            },
        )
    }

    fn ground_plane() -> ClosureSdf {
        ClosureSdf::new(|_x, y, _z| y, |_x, _y, _z| (0.0, 1.0, 0.0))
    }

    #[test]
    fn test_sphere_trace_hit() {
        let sdf =
            SdfCollider::new_static(Box::new(unit_sphere()), Vec3Fix::ZERO, QuatFix::IDENTITY)
                .expect("a field without walls or with positive clearance");

        let start = Vec3Fix::from_f32(-5.0, 0.0, 0.0);
        let displacement = Vec3Fix::from_f32(10.0, 0.0, 0.0);
        let radius = Fix128::from_f32(0.5);
        let config = SdfCcdConfig::default();

        let result = sphere_trace_sdf(start, displacement, radius, &sdf, &config)
            .expect("the field has no walls");
        assert!(result.is_some(), "Should detect collision with sphere");

        let toi = result.unwrap();
        let t = toi.t.to_f32();
        // Start at -5, sphere at 0, radius 1 + body radius 0.5 = contact at x = -1.5
        // t = (5 - 1.5) / 10 = 0.35
        assert!(t > 0.2 && t < 0.5, "TOI should be ~0.35, got {t}");
    }

    #[test]
    fn test_sphere_trace_miss() {
        let sdf =
            SdfCollider::new_static(Box::new(unit_sphere()), Vec3Fix::ZERO, QuatFix::IDENTITY)
                .expect("a field without walls or with positive clearance");

        // Moving parallel to sphere, missing it
        let start = Vec3Fix::from_f32(-5.0, 5.0, 0.0);
        let displacement = Vec3Fix::from_f32(10.0, 0.0, 0.0);
        let radius = Fix128::from_f32(0.5);
        let config = SdfCcdConfig::default();

        let result = sphere_trace_sdf(start, displacement, radius, &sdf, &config)
            .expect("the field has no walls");
        assert!(result.is_none(), "Should miss the sphere");
    }

    #[test]
    fn test_sphere_trace_ground() {
        let sdf =
            SdfCollider::new_static(Box::new(ground_plane()), Vec3Fix::ZERO, QuatFix::IDENTITY)
                .expect("a field without walls or with positive clearance");

        // Falling sphere toward ground
        let start = Vec3Fix::from_f32(0.0, 5.0, 0.0);
        let displacement = Vec3Fix::from_f32(0.0, -10.0, 0.0);
        let radius = Fix128::from_f32(0.5);
        let config = SdfCcdConfig::default();

        let result = sphere_trace_sdf(start, displacement, radius, &sdf, &config)
            .expect("the field has no walls");
        assert!(result.is_some(), "Should detect ground collision");

        let toi = result.unwrap();
        let t = toi.t.to_f32();
        // Start at y=5, ground at y=0, radius=0.5, contact at y=0.5
        // t = (5 - 0.5) / 10 = 0.45
        assert!(t > 0.3 && t < 0.6, "TOI should be ~0.45, got {t}");
    }

    #[test]
    fn test_ray_march() {
        let sdf =
            SdfCollider::new_static(Box::new(unit_sphere()), Vec3Fix::ZERO, QuatFix::IDENTITY)
                .expect("a field without walls or with positive clearance");

        let origin = Vec3Fix::from_f32(-5.0, 0.0, 0.0);
        let direction = Vec3Fix::UNIT_X;
        let max_dist = Fix128::from_int(20);
        let config = SdfCcdConfig::default();

        let result = ray_march_sdf(origin, direction, max_dist, &sdf, &config)
            .expect("the field has no walls");
        assert!(result.is_some(), "Ray should hit sphere");
    }

    #[test]
    fn batch_sphere_trace_sdf_filters_bodies_and_sorts_by_closed_form_toi() {
        use crate::solver::RigidBody;
        let colliders = [
            // 0: 地面 y = 0
            SdfCollider::new_static(Box::new(ground_plane()), Vec3Fix::ZERO, QuatFix::IDENTITY)
                .expect("a field without walls or with positive clearance"),
            // 1: 単位球 (原点)
            SdfCollider::new_static(Box::new(unit_sphere()), Vec3Fix::ZERO, QuatFix::IDENTITY)
                .expect("a field without walls or with positive clearance"),
            // 2: 単位球を body 3 に attach (body 3 に対しては self-collision skip)
            SdfCollider::new_dynamic(Box::new(unit_sphere()), 3)
                .expect("a field without walls or with positive clearance"),
        ];
        let radius = Fix128::from_f32(0.5);
        let config = SdfCcdConfig::default(); // velocity_threshold 5、tolerance 0.001

        let fast_down = Vec3Fix::from_int(0, -10, 0);
        let fast_right = Vec3Fix::from_int(10, 0, 0);
        let mut bodies = vec![
            // 0: (0, 5, 0) → 下へ 10: 球 top 接触 y = 1.5 → t 0.35 (sdf 1 と 2)、地面 y = 0.5 → t 0.45
            RigidBody::new_dynamic(Vec3Fix::from_int(0, 5, 0), Fix128::ONE)
                .with_velocity(fast_down),
            // 1: (-5, 5, 0) → 右へ 10: 球も地面も miss
            RigidBody::new_dynamic(Vec3Fix::from_int(-5, 5, 0), Fix128::ONE)
                .with_velocity(fast_right),
            // 2: static は速くても skip
            RigidBody::new_static(Vec3Fix::from_int(0, 5, 0)).with_velocity(fast_down),
            // 3: (-7, 0, 0) → 右へ 10: 地面は既に貫入 (gap -0.5) → t 0、球 x = -1.5 → t 0.55、sdf 2 は self skip
            RigidBody::new_dynamic(Vec3Fix::from_int(-7, 0, 0), Fix128::ONE)
                .with_velocity(fast_right),
            // 4: body 0 と同じ軌道だが速度 1 < threshold 5 → skip
            RigidBody::new_dynamic(Vec3Fix::from_int(0, 5, 0), Fix128::ONE)
                .with_velocity(Vec3Fix::from_int(0, -1, 0)),
        ];
        let displacements = [fast_down, fast_right, fast_down, fast_right, fast_down];

        let hits = batch_sphere_trace_sdf(&bodies, &displacements, radius, &colliders, &config)
            .expect("the field has no walls");
        let keys: Vec<(usize, usize)> = hits.iter().map(|(b, s, _)| (*b, *s)).collect();
        // t 昇順、同値 (body 0 の sdf 1 / 2 は同じ field) は stable sort で挿入順
        assert_eq!(keys, vec![(3, 0), (0, 1), (0, 2), (0, 0), (3, 1)]);
        let expected_t = [0.0_f32, 0.35, 0.35, 0.45, 0.55];
        for (k, want) in expected_t.iter().enumerate() {
            let t = hits[k].2.t.to_f32();
            assert!((t - want).abs() < 1e-3, "hit {k} t {t}, want {want}");
        }
        // 法線: 地面 +Y、球 top +Y、球の -x 側 -X
        let n = |k: usize| hits[k].2.normal.to_f32();
        for k in [0usize, 1, 2, 3] {
            let (nx, ny, nz) = n(k);
            assert!(
                nx.abs() < 1e-4 && (ny - 1.0).abs() < 1e-4 && nz.abs() < 1e-4,
                "hit {k}"
            );
        }
        let (nx, ny, nz) = n(4);
        assert!((nx + 1.0).abs() < 1e-4 && ny.abs() < 1e-4 && nz.abs() < 1e-4);
        // 接触点は SDF 表面上: 地面 hit の y ≈ 0、球 hit は |p| ≈ 1
        let (_, py, _) = hits[3].2.point.to_f32();
        assert!(py.abs() < 2e-3, "ground contact point y {py}");
        for k in [1usize, 2, 4] {
            let (px, py, pz) = hits[k].2.point.to_f32();
            let r = (px * px + py * py + pz * pz).sqrt();
            assert!((r - 1.0).abs() < 2e-3, "hit {k} contact point radius {r}");
        }

        // velocity_threshold を 0 にすると body 4 も (body 0 と同じ 3 hit で) 拾われる
        let lenient = SdfCcdConfig {
            velocity_threshold: Fix128::ZERO,
            ..SdfCcdConfig::default()
        };
        let all = batch_sphere_trace_sdf(&bodies, &displacements, radius, &colliders, &lenient)
            .expect("the field has no walls");
        assert_eq!(all.len(), 8);
        assert_eq!(all.iter().filter(|(b, _, _)| *b == 4).count(), 3);
        // zip: displacement が足りない body は評価されない
        let short =
            batch_sphere_trace_sdf(&bodies, &displacements[..1], radius, &colliders, &config)
                .expect("the field has no walls");
        assert_eq!(short.len(), 3);
        assert!(short.iter().all(|(b, _, _)| *b == 0));
        // body 3 を static にすると (3, *) が消える
        bodies[3].inv_mass = Fix128::ZERO;
        let no3 = batch_sphere_trace_sdf(&bodies, &displacements, radius, &colliders, &config)
            .expect("the field has no walls");
        assert_eq!(no3.len(), 3);
        assert!(no3.iter().all(|(b, _, _)| *b == 0));
    }

    /// The plane `y = 0` declared with walls: a clearance and a step limit the
    /// test chooses (the same answer everywhere).
    struct WalledPlane {
        clearance: f32,
        limit: f32,
    }

    impl crate::sdf_collider::SdfField for WalledPlane {
        fn distance(&self, _x: f32, y: f32, _z: f32) -> f32 {
            y
        }
        fn normal(&self, _x: f32, _y: f32, _z: f32) -> (f32, f32, f32) {
            (0.0, 1.0, 0.0)
        }
        fn wall_clearance(&self) -> f32 {
            self.clearance
        }
        fn step_limit(&self, _x: f32, _y: f32, _z: f32, _dx: f32, _dy: f32, _dz: f32) -> f32 {
            self.limit
        }
    }

    fn walled(clearance: f32, limit: f32) -> SdfCollider {
        SdfCollider::new_static(
            Box::new(WalledPlane { clearance, limit }),
            Vec3Fix::ZERO,
            QuatFix::IDENTITY,
        )
        .expect("a positive clearance")
    }

    /// `sphere_trace_sdf_field`: a radius past the clearance is refused before
    /// any read (`ReachOverClearance` naming both); a step limit that is not
    /// positive or not a number is refused at the step that reads it
    /// (`StepLimit`); a sweep of no length, or one whose limited steps use up
    /// the iterations before the surface, has no time of impact. (contract:
    /// the function's # Errors and the core's early returns)
    #[test]
    fn a_sphere_trace_refuses_by_name_and_returns_none_without_a_hit() {
        let frame = SdfFrame::new(Vec3Fix::ZERO, QuatFix::IDENTITY, Fix128::ONE);
        let config = SdfCcdConfig::default();
        let start = Vec3Fix::from_f32(0.0, 5.0, 0.0);
        let down = Vec3Fix::from_f32(0.0, -10.0, 0.0);
        let half = Fix128::from_ratio(1, 2);
        let trace = |field: &WalledPlane, disp: Vec3Fix, config: &SdfCcdConfig| {
            sphere_trace_sdf_field(start, disp, half, field, &frame, config)
        };
        let narrow = WalledPlane {
            clearance: 0.25,
            limit: f32::INFINITY,
        };
        let over = Err(WalledFieldRefusal::ReachOverClearance {
            reach: 0.5,
            clearance: 0.25,
        });
        assert_eq!(trace(&narrow, down, &config), over);
        // the entry refuses whatever the sweep: one of no length, which the
        // march itself ends before any read, is refused too
        assert_eq!(trace(&narrow, Vec3Fix::ZERO, &config), over);
        for limit in [0.0, -1.0, f32::NEG_INFINITY] {
            let field = WalledPlane {
                clearance: 1.0,
                limit,
            };
            assert_eq!(
                trace(&field, down, &config),
                Err(WalledFieldRefusal::StepLimit { limit })
            );
        }
        let nan = trace(
            &WalledPlane {
                clearance: 1.0,
                limit: f32::NAN,
            },
            down,
            &config,
        );
        assert!(matches!(nan, Err(WalledFieldRefusal::StepLimit { limit }) if limit.is_nan()));
        let open = WalledPlane {
            clearance: 1.0,
            limit: f32::INFINITY,
        };
        assert_eq!(trace(&open, Vec3Fix::ZERO, &config), Ok(None));
        // steps of at most 0.01 cannot cover the 4.5 to the surface in 3 iterations
        let short = WalledPlane {
            clearance: 1.0,
            limit: 0.01,
        };
        let three = SdfCcdConfig {
            max_iterations: 3,
            ..config
        };
        assert_eq!(trace(&short, down, &three), Ok(None));
        // the same field with the default budget reaches the surface: the
        // `None` above is the budget's, not a miss
        let hit = trace(&open, down, &config)
            .expect("readable")
            .expect("a hit");
        assert!(hit.t > Fix128::ZERO && hit.t < Fix128::ONE);
    }

    /// `ray_march_sdf`: a step limit that is not positive is refused
    /// (`StepLimit`), a field with walls and no positive clearance read later
    /// is refused (`NoClearance`), and a ray of no direction, one that leaves
    /// the surface behind past `max_distance`, or one whose limited steps use
    /// up the iterations has no hit. (contract: the function's # Errors)
    #[test]
    fn a_ray_march_refuses_by_name_and_returns_none_without_a_hit() {
        let config = SdfCcdConfig::default();
        let origin = Vec3Fix::from_f32(0.0, 5.0, 0.0);
        let down = Vec3Fix::from_f32(0.0, -1.0, 0.0);
        let far = Fix128::from_int(100);
        assert_eq!(
            ray_march_sdf(origin, down, far, &walled(1.0, 0.0), &config),
            Err(WalledFieldRefusal::StepLimit { limit: 0.0 })
        );
        let mut lost = walled(1.0, f32::INFINITY);
        lost.field = Box::new(WalledPlane {
            clearance: 0.0,
            limit: f32::INFINITY,
        });
        assert_eq!(
            ray_march_sdf(origin, down, far, &lost, &config),
            Err(WalledFieldRefusal::NoClearance { clearance: 0.0 })
        );
        let open = walled(1.0, f32::INFINITY);
        assert_eq!(
            ray_march_sdf(origin, Vec3Fix::ZERO, far, &open, &config),
            Ok(None)
        );
        let up = Vec3Fix::from_f32(0.0, 1.0, 0.0);
        assert_eq!(
            ray_march_sdf(origin, up, Fix128::from_int(2), &open, &config),
            Ok(None)
        );
        let three = SdfCcdConfig {
            max_iterations: 3,
            ..config
        };
        assert_eq!(
            ray_march_sdf(origin, down, far, &walled(1.0, 0.01), &three),
            Ok(None)
        );
        let hit = ray_march_sdf(origin, down, far, &open, &config)
            .expect("readable")
            .expect("a hit");
        assert!((hit.t.to_f32() - 5.0).abs() < 0.01);
    }

    /// `batch_sphere_trace_sdf` and `PhysicsWorld::sdf_ccd_hits`: the first
    /// refused (body, collider) pair is returned with both indices and the
    /// field's refusal, and no hits; static bodies are not swept. (contract:
    /// both functions' # Errors)
    #[test]
    fn a_batch_sweep_names_the_refused_pair() {
        use crate::solver::{PhysicsWorld, RigidBody, SolverConfig};
        let config = SdfCcdConfig::default();
        let mut moving = RigidBody::new_dynamic(Vec3Fix::from_f32(0.0, 5.0, 0.0), Fix128::ONE);
        moving.velocity = Vec3Fix::from_f32(0.0, -600.0, 0.0);
        let still = RigidBody::new_static(Vec3Fix::from_f32(3.0, 5.0, 0.0));
        let bodies = [still, moving];
        let disp = [Vec3Fix::ZERO, Vec3Fix::from_f32(0.0, -10.0, 0.0)];
        let colliders = [walled(1.0, f32::INFINITY), walled(0.25, f32::INFINITY)];
        let half = Fix128::from_ratio(1, 2);
        assert_eq!(
            batch_sphere_trace_sdf(&bodies, &disp, half, &colliders, &config),
            Err(SdfPairRefusal {
                body: 1,
                collider: 1,
                refusal: WalledFieldRefusal::ReachOverClearance {
                    reach: 0.5,
                    clearance: 0.25
                },
            })
        );
        let hits = batch_sphere_trace_sdf(&bodies, &disp, half, &colliders[..1], &config)
            .expect("readable");
        assert_eq!(hits.len(), 1);
        assert_eq!((hits[0].0, hits[0].1), (1, 0));

        let mut world = PhysicsWorld::new(SolverConfig::default());
        world.sdf_collision_radius = Fix128::from_ratio(1, 10);
        world.add_body(moving);
        world
            .add_sdf_collider(walled(0.25, f32::INFINITY))
            .expect("0.1 is within 0.25");
        let dt = Fix128::from_ratio(1, 60);
        assert_eq!(world.sdf_ccd_hits(dt, &config).map(|h| h.len()), Ok(1));
        world.sdf_collision_radius = half;
        assert_eq!(
            world.sdf_ccd_hits(dt, &config),
            Err(SdfPairRefusal {
                body: 0,
                collider: 0,
                refusal: WalledFieldRefusal::ReachOverClearance {
                    reach: 0.5,
                    clearance: 0.25
                },
            })
        );
    }
}
