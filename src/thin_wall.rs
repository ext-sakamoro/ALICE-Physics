//! Thin-Wall Detection for 3D Print Safety
//!
//! Detects regions where
//! the local wall thickness falls below a manufacturability threshold (e.g.
//! `nozzle_diameter × 2 = 0.8mm` for a 0.4mm nozzle). Uses SDF-based sphere
//! marching along the inward surface normal to measure "opposite surface
//! distance" — the classic wall-thickness definition in 3D printing.
//!
//! # Algorithm
//!
//! For each surface sample point:
//!
//! 1. Read outward normal from the SDF gradient.
//! 2. Step slightly inward (past the surface) to enter the negative-SDF region.
//! 3. Sphere-march along the inward normal, taking steps of `|SDF|` (the exact
//!    distance to the nearest surface, Lipschitz-safe by definition of SDF).
//! 4. Stop when the SDF becomes non-negative — the ray has exited through the
//!    opposite surface. Total distance travelled = local wall thickness.
//!
//! # Determinism note
//!
//! [`SdfField`] returns `f32` (SDF evaluation is inherently floating-point);
//! measured thicknesses are therefore not bit-exact across platforms. The
//! iteration structure (max_iterations, epsilon cutoffs) IS deterministic —
//! results agree to `~epsilon` across x86 / ARM / WASM.

use crate::math::{Fix128, Vec3Fix};

#[cfg(feature = "std")]
use crate::sdf_collider::{SdfField, WalledFieldRefusal};

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

// ============================================================================
// Configuration
// ============================================================================

/// Configuration for thin-wall detection.
#[derive(Clone, Copy, Debug)]
pub struct ThinWallConfig {
    /// Report walls thinner than this as `regions` (mm).
    ///
    /// FDM rule of thumb: `nozzle_diameter × 2` for reliable extrusion.
    /// For a 0.4mm nozzle → 0.8mm minimum wall.
    pub min_thickness_mm: Fix128,
    /// Stop ray marching after this cumulative distance (mm). Prevents infinite
    /// loops for open geometry (unbounded march) or precision starvation.
    pub max_march_distance_mm: Fix128,
    /// Safety cap on the sphere-marching iteration count.
    pub max_iterations: u32,
    /// Small offset (mm) applied along the inward normal at start of march to
    /// escape numerical noise at the surface (SDF ≈ 0).
    pub start_offset_mm: f32,
    /// Minimum step size (mm) — protects against slow convergence for near-
    /// parallel ray/surface configurations.
    pub min_step_mm: f32,
}

impl Default for ThinWallConfig {
    fn default() -> Self {
        Self {
            // 0.8mm = nozzle 0.4 × 2 (FDM industry default)
            min_thickness_mm: Fix128::from_ratio(8, 10),
            // 50mm covers typical print bed features; adjust for larger parts.
            max_march_distance_mm: Fix128::from_int(50),
            max_iterations: 128,
            start_offset_mm: 0.01,
            min_step_mm: 0.001,
        }
    }
}

impl ThinWallConfig {
    /// Construct config for a given nozzle diameter (mm).
    ///
    /// Sets `min_thickness_mm = nozzle_mm × 2` per FDM manufacturability
    /// guidance from Bambu Lab / Prusa knowledge bases.
    ///
    /// # Panics
    ///
    /// If `nozzle_mm <= 0`. A non-positive nozzle diameter has no physical
    /// meaning, and `min_thickness_mm = nozzle_mm × 2` of zero silently
    /// disabled thin-wall detection entirely (`has_thin_walls()` would
    /// never return `true`, regardless of actual geometry) — fixed
    /// 2026-10-03, `for_nozzle` silent footgun. Failing fast here is a
    /// behaviour change for any caller that was (accidentally or not)
    /// passing zero; no in-repo caller does (`grep -rn
    /// 'for_nozzle(.*ZERO\|for_nozzle(0'` at the time of this fix, excluding
    /// the oracle this change updates).
    #[must_use]
    pub fn for_nozzle(nozzle_mm: Fix128) -> Self {
        assert!(
            nozzle_mm > Fix128::ZERO,
            "for_nozzle: nozzle_mm must be positive, got {}",
            nozzle_mm.to_f64()
        );
        Self {
            min_thickness_mm: nozzle_mm.double(),
            ..Self::default()
        }
    }
}

// ============================================================================
// Reports
// ============================================================================

/// A single sample point flagged as too thin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThinRegion {
    /// World-space surface point where thickness was measured.
    pub position: Vec3Fix,
    /// Outward surface normal at the sample point (from SDF gradient).
    pub outward_normal: (f32, f32, f32),
    /// Measured wall thickness at this point (mm).
    pub thickness_mm: Fix128,
}

/// Result of a thin-wall analysis pass.
#[derive(Clone, Debug, Default)]
pub struct ThinWallReport {
    /// Sample points whose thickness fell below `config.min_thickness_mm`.
    pub regions: Vec<ThinRegion>,
    /// Total number of surface samples processed.
    pub sampled_count: usize,
    /// Samples for which the opposite surface was not found within
    /// `max_march_distance_mm` (open geometry or too-large parts).
    pub unbounded_count: usize,
    /// Minimum thickness observed across all successful samples (mm).
    pub min_thickness_seen: Fix128,
    /// Maximum thickness observed across all successful samples (mm).
    pub max_thickness_seen: Fix128,
}

impl ThinWallReport {
    /// Whether any thin regions were detected (i.e. print is unsafe as-is).
    #[inline]
    #[must_use]
    pub fn has_thin_walls(&self) -> bool {
        !self.regions.is_empty()
    }

    /// Fraction of sampled points that failed thickness check.
    /// Returns 0 if `sampled_count == 0`.
    #[must_use]
    pub fn thin_fraction(&self) -> Fix128 {
        if self.sampled_count == 0 {
            return Fix128::ZERO;
        }
        Fix128::from_ratio(self.regions.len() as i64, self.sampled_count as i64)
    }
}

// ============================================================================
// Core measurement
// ============================================================================

/// Measure the wall thickness at a single surface point via sphere marching.
///
/// Returns `None` if the ray does not hit an opposite surface within
/// `config.max_march_distance_mm` or if `config.max_iterations` was exhausted.
///
/// A `surface_point` off the zero set on the outside by more than
/// `config.start_offset_mm` (a mesh vertex slightly off the field) is first
/// sphere-traced inward onto the surface, and the thickness is measured from
/// there; the gap outside is not wall. A point within the offset of the zero
/// set is taken as on the surface, so a wall thinner than the offset still
/// reports the offset.
///
/// # Errors
///
/// [`WalledFieldRefusal::Walled`] when the field has walls
/// ([`SdfField::walled`]): the march steps by the distance as if the field
/// were Lipschitz across them. The field is read no further.
#[cfg(feature = "std")]
pub fn measure_thickness_at(
    sdf: &dyn SdfField,
    surface_point: Vec3Fix,
    outward_normal: (f32, f32, f32),
    config: &ThinWallConfig,
) -> Result<Option<Fix128>, WalledFieldRefusal> {
    if let Some(refusal) = crate::sdf_collider::walled_refusal(sdf) {
        return Err(refusal);
    }
    measure_checked(sdf, surface_point, outward_normal, config)
}

/// [`measure_thickness_at`] after its entry check; each distance asks the
/// field for walls again right before it is read.
#[cfg(feature = "std")]
fn measure_checked(
    sdf: &dyn SdfField,
    surface_point: Vec3Fix,
    outward_normal: (f32, f32, f32),
    config: &ThinWallConfig,
) -> Result<Option<Fix128>, WalledFieldRefusal> {
    // Inward normal = -outward
    let inward = (-outward_normal.0, -outward_normal.1, -outward_normal.2);

    // Verify normal is unit-ish; degenerate inputs cannot be marched.
    let n_len_sq = inward.0 * inward.0 + inward.1 * inward.1 + inward.2 * inward.2;
    if n_len_sq < 0.5 || n_len_sq > 1.5 {
        return Ok(None);
    }

    // Convert to f32 for hot loop (SdfField is f32-native).
    let mut px = surface_point.x.to_f32();
    let mut py = surface_point.y.to_f32();
    let mut pz = surface_point.z.to_f32();

    let max_dist_f32 = config.max_march_distance_mm.to_f32();

    // Off the surface on the outside: trace inward onto it first. The SDF is
    // the distance to the nearest surface, so a step of `d` cannot overshoot
    // it; the approach and the measurement share the iteration and distance
    // budgets.
    let mut iterations = 0;
    let mut approach = 0.0_f32;
    loop {
        if let Some(refusal) = crate::sdf_collider::walled_refusal(sdf) {
            return Err(refusal);
        }
        let d = sdf.distance(px, py, pz);
        if d <= config.start_offset_mm {
            break;
        }
        iterations += 1;
        let step = crate::det_math::max(d, config.min_step_mm);
        approach += step;
        if iterations > config.max_iterations || approach > max_dist_f32 {
            return Ok(None);
        }
        let prev = (px, py, pz);
        px += inward.0 * step;
        py += inward.1 * step;
        pz += inward.2 * step;
        if (px, py, pz) == prev {
            return Ok(None);
        }
    }

    // Step just inside the surface to leave the SDF ≈ 0 noise band.
    let (prev_px, prev_py, prev_pz) = (px, py, pz);
    px += inward.0 * config.start_offset_mm;
    py += inward.1 * config.start_offset_mm;
    pz += inward.2 * config.start_offset_mm;
    let mut distance = config.start_offset_mm;

    // ⚠️ At extreme magnitudes (`surface_point` coordinates ≈ 1e9) the `f32`
    // ULP there (≈64) swallows a `start_offset_mm` of 0.01 entirely — `px`
    // above is then bit-identical to `prev_px`, so the *next* `sdf.distance`
    // call queries the surface itself again, not a point just inside it.
    // The old code did not notice and reported `Some(start_offset_mm)` on
    // the very first loop iteration — a thickness unrelated to any real
    // opposite-face distance (fixed 2026-10-03, `measure_thickness_at`
    // silent footgun). Detecting "did not actually move" and reporting
    // `None` (cannot reliably measure here) matches this function's
    // existing `None` contract ("ray did not hit an opposite surface") —
    // not a signature change, a correctness fix within it.
    if (px, py, pz) == (prev_px, prev_py, prev_pz) {
        return Ok(None);
    }

    for _ in iterations..config.max_iterations {
        if let Some(refusal) = crate::sdf_collider::walled_refusal(sdf) {
            return Err(refusal);
        }
        let d = sdf.distance(px, py, pz);
        if d >= 0.0 {
            // Exited through the opposite surface.
            return Ok(Some(Fix128::from_f32(distance)));
        }
        // Inside: |SDF| is exact distance to nearest surface, safe to advance.
        let step = crate::det_math::max(-d, config.min_step_mm);
        let (prev_px, prev_py, prev_pz) = (px, py, pz);
        px += inward.0 * step;
        py += inward.1 * step;
        pz += inward.2 * step;
        // Same ULP-stagnation guard as above, mid-march: the object itself
        // (not just the single start offset) can sit at a magnitude where
        // no achievable `step` moves the query point at all.
        if (px, py, pz) == (prev_px, prev_py, prev_pz) {
            return Ok(None);
        }
        distance += step;
        if approach + distance > max_dist_f32 {
            return Ok(None);
        }
    }
    Ok(None)
}

// ============================================================================
// Batch analysis
// ============================================================================

/// Analyse thickness for an explicit set of surface sample points.
///
/// Callers typically obtain surface points from a marching-cubes mesh, from
/// on-surface SDF root finding, or from a Poisson-disk surface sampling pass.
/// For a bounding-box grid sweep use [`analyze_thickness_grid`].
///
/// # Errors
///
/// [`WalledFieldRefusal::Walled`] when the field has walls
/// ([`SdfField::walled`]): the march steps by the distance as if the field
/// were Lipschitz across them. The field is read no further.
#[cfg(feature = "std")]
pub fn analyze_thickness(
    sdf: &dyn SdfField,
    surface_points: &[Vec3Fix],
    config: &ThinWallConfig,
) -> Result<ThinWallReport, WalledFieldRefusal> {
    if let Some(refusal) = crate::sdf_collider::walled_refusal(sdf) {
        return Err(refusal);
    }
    let mut report = ThinWallReport {
        sampled_count: surface_points.len(),
        min_thickness_seen: Fix128::from_int(i64::MAX >> 1),
        ..Default::default()
    };

    for &p in surface_points {
        if let Some(refusal) = crate::sdf_collider::walled_refusal(sdf) {
            return Err(refusal);
        }
        let normal = sdf.normal(p.x.to_f32(), p.y.to_f32(), p.z.to_f32());
        match measure_checked(sdf, p, normal, config)? {
            Some(thickness) => {
                if thickness < report.min_thickness_seen {
                    report.min_thickness_seen = thickness;
                }
                if thickness > report.max_thickness_seen {
                    report.max_thickness_seen = thickness;
                }
                if thickness < config.min_thickness_mm {
                    report.regions.push(ThinRegion {
                        position: p,
                        outward_normal: normal,
                        thickness_mm: thickness,
                    });
                }
            }
            None => report.unbounded_count += 1,
        }
    }

    // If nothing successful was sampled, reset min to zero for a clean report.
    if report.sampled_count == report.unbounded_count {
        report.min_thickness_seen = Fix128::ZERO;
    }

    Ok(report)
}

/// Sample the SDF on a regular grid inside `[aabb_min, aabb_max]`, extract
/// approximate surface points where the SDF sign changes between adjacent
/// grid cells, then analyse thickness at each.
///
/// This is a convenience wrapper for callers without a mesh; for meshed
/// geometry use [`analyze_thickness`] directly on the vertex positions.
///
/// `grid_step_mm` controls sampling density — smaller is more thorough but
/// scales O(n³). A reasonable default is `min_thickness_mm × 0.5`.
///
/// # Errors
///
/// [`WalledFieldRefusal::Walled`] when the field has walls
/// ([`SdfField::walled`]), before the grid is sampled.
#[cfg(feature = "std")]
pub fn analyze_thickness_grid(
    sdf: &dyn SdfField,
    aabb_min: Vec3Fix,
    aabb_max: Vec3Fix,
    grid_step_mm: Fix128,
    config: &ThinWallConfig,
) -> Result<ThinWallReport, WalledFieldRefusal> {
    if let Some(refusal) = crate::sdf_collider::walled_refusal(sdf) {
        return Err(refusal);
    }
    let surface_points = sample_surface_points(sdf, aabb_min, aabb_max, grid_step_mm)?;
    analyze_thickness(sdf, &surface_points, config)
}

/// Extract approximate surface points from a grid AABB by finding sign changes
/// between adjacent cells along each of the X, Y and Z axes (X lines first,
/// then Y, then Z), so a wall thin along any axis is crossed by the lines of
/// that axis. Linear interpolation refines the zero-crossing location. The
/// samples on each axis are `min + i * step` up to `max`, with `max` itself
/// as the last one when the extent is not a multiple of the step, so every
/// point lies inside `[aabb_min, aabb_max]` and the whole box is scanned.
/// Exposed for tests and advanced callers.
///
/// A sample reads the sign of the field at a point, so a field with walls and
/// a positive clearance ([`SdfField::walled`]) is accepted; where the sign
/// changes between two samples, both distances are used to place the surface
/// on the segment, so they are trusted over its length.
///
/// # Errors
///
/// [`WalledFieldRefusal`] when a sample's field has walls with no positive
/// clearance, or when a surface point is interpolated between two samples and
/// the clearance at either was less than the step. Each sample is checked
/// right before it is read, and its answer about the step is kept with its
/// distance (a field answers through `&self` and may change its walls at any
/// time, so a later answer says nothing about an earlier distance).
#[cfg(feature = "std")]
pub fn sample_surface_points(
    sdf: &dyn SdfField,
    aabb_min: Vec3Fix,
    aabb_max: Vec3Fix,
    grid_step_mm: Fix128,
) -> Result<Vec<Vec3Fix>, WalledFieldRefusal> {
    let step = grid_step_mm.to_f32();
    if step <= 0.0 {
        return Ok(Vec::new());
    }

    let xmin = aabb_min.x.to_f32();
    let ymin = aabb_min.y.to_f32();
    let zmin = aabb_min.z.to_f32();
    let xmax = aabb_max.x.to_f32();
    let ymax = aabb_max.y.to_f32();
    let zmax = aabb_max.z.to_f32();

    // ⚠️ `while coord <= max { coord += step }` (the previous shape here)
    // never terminates once `step` is smaller than the `f32` ULP at `coord`'s
    // magnitude (`coord += step` becomes a no-op) — hit empirically at
    // `coord ≈ 1e9`, `step = 1` (ULP ≈ 64 there), 2026-10-03. Fixed at
    // the root: the number of steps per axis is computed once as an integer
    // (`axis_steps`, `f64` headroom so the count itself doesn't fall prey to
    // the same `f32`-ULP rounding at extreme magnitudes) and the loops below
    // walk that integer down to `0` — termination no longer depends on
    // floating-point addition ever "landing" on `max`. Sample *positions*
    // can still lose resolution at extreme magnitudes (an `f32`-native
    // `SdfField` can't represent a 1mm step at 1e9mm regardless of how the
    // loop is driven) — that is a separate, inherent precision limit, not a
    // non-termination bug, and is out of scope here.
    fn axis_steps(min: f32, max: f32, step: f32) -> u32 {
        if max < min {
            return 0; // inverted AABB: empty on this axis, by design (existing contract)
        }
        let n = (f64::from(max) - f64::from(min)) / f64::from(step);
        // grid points `min + i * step` for `i < n`, then `max` itself as the
        // last point (`axis_coord` clamps), so the whole extent is scanned
        // and no point lies beyond `max`. The relative slack of 1e-6 (several
        // f32 rounding errors of `min`, `max` and `step`) keeps an extent that
        // is a multiple of the step from gaining a near-duplicate last point.
        u32::try_from((n * (1.0 - 1e-6)).ceil() as i64).unwrap_or(u32::MAX)
    }
    fn axis_coord(min: f32, max: f32, step: f32, i: u32) -> f32 {
        // `f64` intermediate: avoids compounding `f32` rounding across
        // iterations the way repeated `+= step` did; the last point is
        // clamped onto `max` (it would be up to one step beyond it)
        crate::det_math::min(
            (f64::from(min) + f64::from(i) * f64::from(step)) as f32,
            max,
        )
    }

    let lo = [xmin, ymin, zmin];
    let hi = [xmax, ymax, zmax];
    let steps = [
        axis_steps(xmin, xmax, step),
        axis_steps(ymin, ymax, step),
        axis_steps(zmin, zmax, step),
    ];
    let coord = |axis: usize, i: u32| axis_coord(lo[axis], hi[axis], step, i);
    // a sample's distance, and why it may not be used a step away (if so)
    let at = |p: [f32; 3]| {
        let uncovered = match crate::sdf_collider::reach_refusal(sdf, 1.0, step) {
            Some(far @ WalledFieldRefusal::ReachOverClearance { .. }) => Some(far),
            Some(refusal) => return Err(refusal),
            None => None,
        };
        Ok((sdf.distance(p[0], p[1], p[2]), uncovered))
    };

    let mut out = Vec::new();
    // lines along `axis`, the two other axes `u` (outer) and `v` (inner) in
    // ascending order: X lines over (y, z), Y lines over (x, z), Z lines over (x, y)
    for (axis, u, v) in [(0, 1, 2), (1, 0, 2), (2, 0, 1)] {
        for ui in 0..=steps[u] {
            for vi in 0..=steps[v] {
                let mut p = [0.0_f32; 3];
                p[u] = coord(u, ui);
                p[v] = coord(v, vi);
                p[axis] = coord(axis, 0);
                let (mut prev_d, mut prev_uncovered) = at(p)?;
                for ai in 1..=steps[axis] {
                    let mut q = p;
                    q[axis] = coord(axis, ai);
                    let (d, uncovered) = at(q)?;
                    if (prev_d < 0.0 && d >= 0.0) || (prev_d >= 0.0 && d < 0.0) {
                        // Sign change: linear interp on the segment [p, q].
                        let denom = d - prev_d;
                        if denom.abs() > f32::EPSILON {
                            if let Some(refusal) = prev_uncovered.or(uncovered) {
                                return Err(refusal);
                            }
                            let t = -prev_d / denom; // in [0, 1]
                            let mut c = p;
                            c[axis] = p[axis] + t * (q[axis] - p[axis]);
                            out.push(Vec3Fix::new(
                                Fix128::from_f32(c[0]),
                                Fix128::from_f32(c[1]),
                                Fix128::from_f32(c[2]),
                            ));
                        }
                    }
                    prev_d = d;
                    prev_uncovered = uncovered;
                    p = q;
                }
            }
        }
    }

    Ok(out)
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use crate::sdf_collider::ClosureSdf;

    /// Sphere centred at origin, radius R (in mm).
    fn sphere_sdf(radius: f32) -> ClosureSdf {
        ClosureSdf::new(
            move |x, y, z| (x * x + y * y + z * z).sqrt() - radius,
            |x, y, z| {
                let len = (x * x + y * y + z * z).sqrt().max(f32::EPSILON);
                (x / len, y / len, z / len)
            },
        )
    }

    /// Hollow sphere: shell between R_out and R_in (SDF = max(inner_neg, outer_pos)).
    /// Wall thickness anywhere on outer surface = R_out - R_in.
    fn hollow_sphere_sdf(r_out: f32, r_in: f32) -> ClosureSdf {
        ClosureSdf::new(
            move |x, y, z| {
                let r = (x * x + y * y + z * z).sqrt();
                let outer = r - r_out; // negative inside R_out
                let inner = r_in - r; // negative outside R_in (so positive inside cavity)
                outer.max(inner)
            },
            |x, y, z| {
                let len = (x * x + y * y + z * z).sqrt().max(f32::EPSILON);
                (x / len, y / len, z / len)
            },
        )
    }

    #[test]
    fn config_default_uses_industry_thresholds() {
        let cfg = ThinWallConfig::default();
        // 0.8mm = 0.4mm nozzle × 2
        assert_eq!(cfg.min_thickness_mm, Fix128::from_ratio(8, 10));
        assert!(cfg.max_iterations >= 32);
    }

    #[test]
    fn config_for_nozzle_scales() {
        let cfg = ThinWallConfig::for_nozzle(Fix128::from_ratio(6, 10));
        // 0.6mm nozzle → 1.2mm min wall. `.double()` and `from_ratio(12, 10)`
        // agree to within one ULP so compare with a small tolerance.
        let expected = Fix128::from_ratio(12, 10);
        let diff = if cfg.min_thickness_mm > expected {
            cfg.min_thickness_mm - expected
        } else {
            expected - cfg.min_thickness_mm
        };
        assert!(diff <= Fix128::from_ratio(1, 1_000_000));
    }

    #[test]
    fn thickness_solid_sphere_equals_diameter() {
        // Solid sphere R=10 → measuring inward from surface, opposite surface
        // is at ~20mm (diameter). Sphere marching should find it easily.
        let sdf = sphere_sdf(10.0);
        let cfg = ThinWallConfig::default();
        let p = Vec3Fix::new(
            Fix128::from_int(10), // on +X surface
            Fix128::ZERO,
            Fix128::ZERO,
        );
        let normal = (1.0, 0.0, 0.0);
        let t = measure_thickness_at(&sdf, p, normal, &cfg)
            .expect("the field has no walls")
            .expect("must hit opposite");
        // Expect ~20mm, allow generous tolerance from sphere-tracing convergence
        let diff = (t.to_f32() - 20.0).abs();
        assert!(diff < 0.5, "diameter ≈ 20mm, got {}", t.to_f32());
    }

    #[test]
    fn thickness_hollow_shell_matches_wall() {
        // Shell R_out=10, R_in=8 → wall = 2mm
        let sdf = hollow_sphere_sdf(10.0, 8.0);
        let cfg = ThinWallConfig::default();
        let p = Vec3Fix::new(Fix128::from_int(10), Fix128::ZERO, Fix128::ZERO);
        let normal = (1.0, 0.0, 0.0);
        let t = measure_thickness_at(&sdf, p, normal, &cfg)
            .expect("the field has no walls")
            .expect("must hit inner wall");
        let diff = (t.to_f32() - 2.0).abs();
        assert!(diff < 0.2, "wall ≈ 2mm, got {}", t.to_f32());
    }

    #[test]
    fn thickness_below_threshold_is_flagged() {
        // Shell wall = 0.5mm; default threshold 0.8mm → should flag
        let sdf = hollow_sphere_sdf(5.0, 4.5);
        let cfg = ThinWallConfig::default();
        let p = Vec3Fix::new(Fix128::from_int(5), Fix128::ZERO, Fix128::ZERO);
        let normal = (1.0, 0.0, 0.0);
        let t = measure_thickness_at(&sdf, p, normal, &cfg)
            .expect("the field has no walls")
            .unwrap();
        assert!(t < cfg.min_thickness_mm, "0.5mm < 0.8mm threshold");
    }

    #[test]
    fn measure_returns_none_on_degenerate_normal() {
        let sdf = sphere_sdf(10.0);
        let cfg = ThinWallConfig::default();
        let p = Vec3Fix::new(Fix128::from_int(10), Fix128::ZERO, Fix128::ZERO);
        // Zero-length normal
        let t =
            measure_thickness_at(&sdf, p, (0.0, 0.0, 0.0), &cfg).expect("the field has no walls");
        assert!(t.is_none());
    }

    #[test]
    fn measure_returns_none_when_open_geometry() {
        // Half-space plane at x=0, inside is x < 0 → marching from surface
        // point (0,0,0) inward (-X) never re-enters positive SDF.
        let sdf = ClosureSdf::new(|x, _y, _z| x, |_, _, _| (1.0, 0.0, 0.0));
        let cfg = ThinWallConfig {
            max_march_distance_mm: Fix128::from_int(5),
            ..ThinWallConfig::default()
        };
        let p = Vec3Fix::new(Fix128::ZERO, Fix128::ZERO, Fix128::ZERO);
        let normal = (1.0, 0.0, 0.0);
        let t = measure_thickness_at(&sdf, p, normal, &cfg).expect("the field has no walls");
        assert!(t.is_none(), "open half-space should be unbounded");
    }

    #[test]
    fn batch_analyze_partitions_regions() {
        // Solid sphere R=10 with 8 sample points on the ±X, ±Y, ±Z surface.
        // All thicknesses are ~20mm → nothing should be flagged as thin.
        let sdf = sphere_sdf(10.0);
        let cfg = ThinWallConfig::default();
        let pts: Vec<Vec3Fix> = [
            (10, 0, 0),
            (-10, 0, 0),
            (0, 10, 0),
            (0, -10, 0),
            (0, 0, 10),
            (0, 0, -10),
        ]
        .into_iter()
        .map(|(x, y, z)| {
            Vec3Fix::new(
                Fix128::from_int(x),
                Fix128::from_int(y),
                Fix128::from_int(z),
            )
        })
        .collect();
        let report = analyze_thickness(&sdf, &pts, &cfg).expect("the field has no walls");
        assert_eq!(report.sampled_count, 6);
        assert_eq!(report.regions.len(), 0);
        assert!(!report.has_thin_walls());
    }

    #[test]
    fn batch_analyze_flags_thin_shell() {
        // Thin shell wall = 0.3mm → all 6 sample points should be flagged.
        let sdf = hollow_sphere_sdf(5.0, 4.7);
        let cfg = ThinWallConfig::default();
        let pts: Vec<Vec3Fix> = [
            (5, 0, 0),
            (-5, 0, 0),
            (0, 5, 0),
            (0, -5, 0),
            (0, 0, 5),
            (0, 0, -5),
        ]
        .into_iter()
        .map(|(x, y, z)| {
            Vec3Fix::new(
                Fix128::from_int(x),
                Fix128::from_int(y),
                Fix128::from_int(z),
            )
        })
        .collect();
        let report = analyze_thickness(&sdf, &pts, &cfg).expect("the field has no walls");
        assert_eq!(report.sampled_count, 6);
        assert_eq!(report.regions.len(), 6, "all 6 shell samples should flag");
        assert!(report.has_thin_walls());
        assert_eq!(report.thin_fraction(), Fix128::ONE);
    }

    #[test]
    fn thin_fraction_is_zero_when_no_samples() {
        let report = ThinWallReport::default();
        assert_eq!(report.thin_fraction(), Fix128::ZERO);
    }

    #[test]
    fn thin_fraction_half() {
        let mut report = ThinWallReport {
            sampled_count: 4,
            ..Default::default()
        };
        report.regions.push(ThinRegion {
            position: Vec3Fix::default(),
            outward_normal: (1.0, 0.0, 0.0),
            thickness_mm: Fix128::from_ratio(3, 10),
        });
        report.regions.push(ThinRegion {
            position: Vec3Fix::default(),
            outward_normal: (0.0, 1.0, 0.0),
            thickness_mm: Fix128::from_ratio(4, 10),
        });
        // 2/4 = 0.5
        assert_eq!(report.thin_fraction(), Fix128::from_ratio(1, 2));
    }

    #[test]
    fn sample_surface_points_hits_sphere() {
        let sdf = sphere_sdf(5.0);
        let pts = sample_surface_points(
            &sdf,
            Vec3Fix::new(
                Fix128::from_int(-7),
                Fix128::from_int(-7),
                Fix128::from_int(-7),
            ),
            Vec3Fix::new(
                Fix128::from_int(7),
                Fix128::from_int(7),
                Fix128::from_int(7),
            ),
            Fix128::from_int(1),
        )
        .expect("the field has no walls");
        // Should find many surface crossings; each point should lie on |p|≈5
        assert!(!pts.is_empty());
        for p in &pts {
            let r = (crate::det_math::powi(p.x.to_f32(), 2)
                + crate::det_math::powi(p.y.to_f32(), 2)
                + crate::det_math::powi(p.z.to_f32(), 2))
            .sqrt();
            assert!(
                (r - 5.0).abs() < 1.5,
                "surface point radius {} deviates from 5",
                r
            );
        }
    }

    #[test]
    fn grid_analyze_solid_sphere_finds_no_thin_regions() {
        let sdf = sphere_sdf(10.0);
        let cfg = ThinWallConfig::default();
        let report = analyze_thickness_grid(
            &sdf,
            Vec3Fix::new(
                Fix128::from_int(-12),
                Fix128::from_int(-12),
                Fix128::from_int(-12),
            ),
            Vec3Fix::new(
                Fix128::from_int(12),
                Fix128::from_int(12),
                Fix128::from_int(12),
            ),
            Fix128::from_int(4),
            &cfg,
        )
        .expect("the field has no walls");
        assert!(report.sampled_count > 0);
        // Solid sphere → walls always thick → no flagged regions
        assert_eq!(report.regions.len(), 0);
    }

    fn at(x: f32, y: f32, z: f32) -> Vec3Fix {
        Vec3Fix::from_f32(x, y, z)
    }

    #[test]
    fn for_nozzle_rejects_zero_and_negative() {
        assert!(std::panic::catch_unwind(|| ThinWallConfig::for_nozzle(Fix128::ZERO)).is_err());
        assert!(
            std::panic::catch_unwind(|| ThinWallConfig::for_nozzle(Fix128::from_ratio(-4, 10)))
                .is_err()
        );
    }

    #[test]
    fn off_surface_point_is_traced_onto_the_surface_first() {
        // 1 mm outside a 10 mm solid sphere: the gap is not wall, the chord is 10 mm
        let cfg = ThinWallConfig::default();
        let s = sphere_sdf(5.0);
        let t = measure_thickness_at(&s, at(6.0, 0.0, 0.0), (1.0, 0.0, 0.0), &cfg)
            .expect("the field has no walls")
            .expect("1 mm off a 10 mm solid is measurable");
        assert!((t.to_f64() - 10.0).abs() < 2e-2, "{}", t.to_f64());
        // the approach shares the march budget: 5 + 10 > 12 is not measured
        let tight = ThinWallConfig {
            max_march_distance_mm: Fix128::from_int(12),
            ..ThinWallConfig::default()
        };
        assert_eq!(
            measure_thickness_at(&s, at(10.0, 0.0, 0.0), (1.0, 0.0, 0.0), &tight)
                .expect("the field has no walls"),
            None
        );
        // ... and the iteration budget: 3 approach steps cannot reach a surface 20 mm away
        let few = ThinWallConfig {
            max_iterations: 3,
            max_march_distance_mm: Fix128::from_int(100),
            ..ThinWallConfig::default()
        };
        let slow = ClosureSdf::new(|x, _y, _z| (x - 5.0).min(1.0), |_, _, _| (1.0, 0.0, 0.0));
        assert_eq!(
            measure_thickness_at(&slow, at(25.0, 0.0, 0.0), (1.0, 0.0, 0.0), &few)
                .expect("the field has no walls"),
            None
        );
    }

    #[test]
    fn iteration_budget_and_min_step_floor() {
        // slab |z| - 2 from its top face: a few iterations are not enough
        let slab = ClosureSdf::new(
            |_x, _y, z| z.abs() - 2.0,
            |_x, _y, z| (0.0, 0.0, if z >= 0.0 { 1.0 } else { -1.0 }),
        );
        let mut cfg = ThinWallConfig {
            max_iterations: 3,
            ..ThinWallConfig::default()
        };
        assert!(
            measure_thickness_at(&slab, at(0.0, 0.0, 2.0), (0.0, 0.0, 1.0), &cfg)
                .expect("the field has no walls")
                .is_none()
        );
        cfg.max_iterations = 64;
        let t = measure_thickness_at(&slab, at(0.0, 0.0, 2.0), (0.0, 0.0, 1.0), &cfg)
            .expect("the field has no walls")
            .unwrap();
        assert!((t.to_f64() - 4.0).abs() < 5e-3, "{}", t.to_f64());

        // |d| = 1e-4 until z = -0.5: the 1e-3 floor lands within one step of 0.5
        let shallow = ClosureSdf::new(
            |_x, _y, z| if z > -0.5 { -1e-4 } else { 1e-4 },
            |_x, _y, _z| (0.0, 0.0, 1.0),
        );
        let mut cfg = ThinWallConfig {
            max_iterations: 1000,
            ..ThinWallConfig::default()
        };
        let t = measure_thickness_at(&shallow, at(0.0, 0.0, 0.0), (0.0, 0.0, 1.0), &cfg)
            .expect("the field has no walls")
            .unwrap()
            .to_f64();
        assert!((0.5..=0.5 + 1.1e-3).contains(&t), "{t}");
        // without the floor 1000 iterations of 1e-4 are not enough
        cfg.min_step_mm = 1e-4;
        assert!(
            measure_thickness_at(&shallow, at(0.0, 0.0, 0.0), (0.0, 0.0, 1.0), &cfg)
                .expect("the field has no walls")
                .is_none()
        );
    }

    #[test]
    fn a_step_below_the_f32_spacing_is_not_measured() {
        // at 1e9 the f32 spacing is 64, so the 0.01 start offset does not move
        let plane = ClosureSdf::new(|x, _y, _z| x - 1.0e9, |_, _, _| (1.0, 0.0, 0.0));
        let cfg = ThinWallConfig::default();
        assert_eq!(
            measure_thickness_at(&plane, at(1.0e9, 0.0, 0.0), (1.0, 0.0, 0.0), &cfg)
                .expect("the field has no walls"),
            None
        );
        // at 1e5 the spacing is 2^-7: the 0.01 offset moves one spacing, the
        // 1e-3 steps after it do not
        let flat = ClosureSdf::new(
            |x, _y, _z| if x >= 1.0e5 { 0.0 } else { -1.0e-3 },
            |_, _, _| (1.0, 0.0, 0.0),
        );
        assert_eq!(
            measure_thickness_at(&flat, at(1.0e5, 0.0, 0.0), (1.0, 0.0, 0.0), &cfg)
                .expect("the field has no walls"),
            None
        );
    }

    #[test]
    fn unbounded_samples_count_and_zero_extrema_when_none_succeed() {
        // degenerate (zero) normals for x > 5 cannot be marched
        let s = ClosureSdf::new(
            |_x, _y, z| z.abs() - 0.3,
            |x, _y, _z| {
                if x > 5.0 {
                    (0.0, 0.0, 0.0)
                } else {
                    (0.0, 0.0, 1.0)
                }
            },
        );
        let cfg = ThinWallConfig::default();
        let r = analyze_thickness(&s, &[at(-1.0, 0.0, 0.3), at(6.0, 0.0, 0.3)], &cfg)
            .expect("the field has no walls");
        assert_eq!(r.sampled_count, 2);
        assert_eq!(r.unbounded_count, 1);
        assert_eq!(r.regions.len(), 1);
        assert_eq!(r.thin_fraction(), Fix128::from_ratio(1, 2));
        let none = analyze_thickness(&s, &[at(6.0, 0.0, 0.3), at(7.0, 0.0, 0.3)], &cfg)
            .expect("the field has no walls");
        assert_eq!(none.unbounded_count, 2);
        assert_eq!(none.min_thickness_seen, Fix128::ZERO);
        assert_eq!(none.max_thickness_seen, Fix128::ZERO);
        assert!(!none.has_thin_walls());
    }

    #[test]
    fn non_positive_step_and_inverted_box_sample_nothing() {
        let s = sphere_sdf(1.0);
        let lo = at(-2.0, -2.0, -2.0);
        let hi = at(2.0, 2.0, 2.0);
        assert!(sample_surface_points(&s, lo, hi, Fix128::ZERO)
            .expect("the field has no walls")
            .is_empty());
        assert!(sample_surface_points(&s, lo, hi, Fix128::from_int(-1))
            .expect("the field has no walls")
            .is_empty());
        assert!(sample_surface_points(&s, hi, lo, Fix128::from_ratio(1, 2))
            .expect("the field has no walls")
            .is_empty());
        assert!(!sample_surface_points(&s, lo, hi, Fix128::from_ratio(1, 2))
            .expect("the field has no walls")
            .is_empty());
    }
}
