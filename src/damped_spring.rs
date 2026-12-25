//! One exact step of a damped spring toward a rest place, in `Fix128`: [`DampedSpringStep`].
//!
//! # MODEL
//!
//! **Equations.** `ë = −ω² e − γ ė + a`: `e` is the distance from rest, `ω²` the stiffness per
//! unit mass, `γ` the damping per unit mass and `a` an acceleration that is constant over the
//! step. The step is the closed-form solution at time `h`, not an integration scheme, so but
//! for the rounding its size does not change the motion, and there is no limit on `ω h` for
//! stability. The damping ratio is `ζ = γ / (2ω)`: below 1 the spring swings past rest, at 1 it
//! returns fastest without passing it, above 1 it creeps back. All three are one function here;
//! [`KinematicDrive2D`](crate::physics2d::KinematicDrive2D) is the case `ζ = 1` alone, tied to a
//! kinematic 2D body.
//!
//! **Units.** SI: `e` m, `v` m/s, `a` m/s², `ω²` 1/s², `γ` 1/s, `h` s. An angle works the same
//! way with rad in place of m.
//!
//! **Conservation.** With `γ = 0` and `a = 0` the energy `v²/2 + ω² e²/2` is kept to the rounding.
//! With `γ > 0` it falls, and the area in the `(e, v)` plane shrinks by exactly `e^(−γh)` a step.
//! The spring is fixed to its rest place, so momentum is not kept.
//!
//! **Range.** One axis at a time; three axes are three calls with the same step. Negative
//! stiffness, damping or time, and arguments whose products leave `Fix128`, give a
//! [`DampedSpringError`]. `ω² = 0`, `γ = 0` and `h = 0` are allowed.
//!
//! **Approximations.** `a` is held over the step. For `h <= 1` the coefficients are good to a few
//! units of 2⁻⁶⁴, and an underdamped step of `θ = h √(ω² − γ²/4)` radians loses about `4θ²` units
//! more. For a longer step the rounding of `ω² h` is multiplied by `h` as well: about `h` units on
//! `ω² h²`, and with it on `A` and `B'`.
//!
//! **Validation.** `oscillator_step_matches_the_closed_forms` (both sides of every branch and
//! `det = e^(−γh)`), `oscillator_step_small_arguments`,
//! `the_public_step_follows_the_closed_form_in_all_three_cases`,
//! `the_largest_steps_keep_every_product_in_range`, `a_soft_spring_keeps_the_digits_of_c`,
//! `a_negative_or_too_large_argument_gives_no_step`, and `tests/analytic_cloth_rest_tether.rs`
//! through [`Cloth`](crate::cloth::Cloth), which calls this step.
//!
//! **Tiers.** L0 only.

use crate::math::Fix128;

/// One exact step of the damped spring `ë = −ω² e − γ ė + a` (constant `a`) over `h`:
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
/// fixed term counts, so the step is deterministic; `e^(−x)` is the crate's `exp_neg`,
/// kept so that the bits of the step stay what they were.
///
/// ```
/// use alice_physics_core::damped_spring::DampedSpringStep;
/// use alice_physics_core::Fix128;
///
/// // ω = 6 /s, ζ = 1/2, 60 steps a second
/// let step = DampedSpringStep::try_new(
///     Fix128::from_int(36),
///     Fix128::from_int(6),
///     Fix128::from_ratio(1, 60),
/// )?;
/// let (mut e, mut v) = (Fix128::ONE, Fix128::ZERO);
/// for _ in 0..60 {
///     (e, v) = step.advance(e, v, Fix128::ZERO);
/// }
/// // after 1 s: e^(−3) (cos 3√3 + sin 3√3 / √3)
/// assert!((e.to_f64() + 0.002_289).abs() < 1e-6);
/// # Ok::<(), alice_physics_core::damped_spring::DampedSpringError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DampedSpringStep {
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

/// Why [`DampedSpringStep::try_new`] gives no step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DampedSpringError {
    /// `ω² < 0`: the spring would push away from rest.
    NegativeStiffness,
    /// `γ < 0`: the damping would feed energy in.
    NegativeDamping,
    /// `h < 0`.
    NegativeTime,
    /// `h²`, `γ h`, `(γ h / 2)²`, `ω² h` or `ω² h²` does not fit `Fix128`, or the step is
    /// underdamped with `(ω² − γ²/4) h² >= 2³²` (more than 10,000 swings in one step), where
    /// the rounding would pass 2⁻³⁰.
    OutOfRange,
}

impl core::fmt::Display for DampedSpringError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::NegativeStiffness => "the spring's stiffness is negative",
            Self::NegativeDamping => "the spring's damping is negative",
            Self::NegativeTime => "the spring's step goes back in time",
            Self::OutOfRange => "the spring's step is outside the range of Fix128",
        })
    }
}

impl core::error::Error for DampedSpringError {}

impl DampedSpringStep {
    /// The step for `ω² = omega_sq`, `γ = gamma` over the time `h`. All three may be 0:
    /// `ω² = γ = 0` is free flight, `h = 0` changes nothing.
    ///
    /// # Errors
    ///
    /// [`DampedSpringError`]: a negative argument, or one so large that the step can not be
    /// worked out in `Fix128`.
    pub fn try_new(omega_sq: Fix128, gamma: Fix128, h: Fix128) -> Result<Self, DampedSpringError> {
        if omega_sq.is_negative() {
            return Err(DampedSpringError::NegativeStiffness);
        }
        if gamma.is_negative() {
            return Err(DampedSpringError::NegativeDamping);
        }
        if h.is_negative() {
            return Err(DampedSpringError::NegativeTime);
        }
        let turn = || {
            h.checked_mul(h)?;
            let p = gamma.checked_mul(h)?.half();
            omega_sq
                .checked_mul(h)?
                .checked_mul(h)?
                .checked_sub(p.checked_mul(p)?)
        };
        match turn() {
            Some(q) if q < Fix128::from_int(1 << 32) => Ok(Self::of(omega_sq, gamma, h)),
            _ => Err(DampedSpringError::OutOfRange),
        }
    }

    /// The distance from rest and the velocity one step after `e` and `v`, under the constant
    /// acceleration `a`. Sums and products wrap like every `Fix128` operation.
    #[must_use]
    pub fn advance(&self, e: Fix128, v: Fix128, a: Fix128) -> (Fix128, Fix128) {
        (
            e * self.pos_e + v * self.pos_v + a * self.pos_a,
            e * self.vel_e + v * self.vel_v + a * self.vel_a,
        )
    }

    /// The coefficients, without [`Self::try_new`]'s refusals: for a caller that has already
    /// clamped its own arguments.
    pub(crate) fn of(omega_sq: Fix128, gamma: Fix128, h: Fix128) -> Self {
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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// `(sin x, cos x)` for `|x| <= π` by Taylor series (reference only).
    pub(crate) fn sin_cos_ref(x: f64) -> (f64, f64) {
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
                let s = DampedSpringStep::of(w2, g, h);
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
        let s = DampedSpringStep::of(Fix128::ONE, Fix128::from_ratio(1, 5), h);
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
        let s = DampedSpringStep::of(Fix128::ZERO, g, h);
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
        let s = DampedSpringStep::of(Fix128::ZERO, Fix128::ZERO, h);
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

    /// Under, at and over critical damping through the public functions: 90 steps against the
    /// closed form at each time, with a constant acceleration. The step's own error adds up at
    /// most linearly in the number of steps, 90 × 2e-15 on `e` and ω times that on `v`.
    #[test]
    fn the_public_step_follows_the_closed_form_in_all_three_cases() {
        let (w, h) = (Fix128::from_int(6), Fix128::from_ratio(1, 60));
        let mut checked = 0;
        for zeta_milli in [630_i64, 1000, 2500] {
            let g = Fix128::from_ratio(2 * zeta_milli, 1000) * w;
            let step = DampedSpringStep::try_new(w * w, g, h).unwrap();
            let push = Fix128::from_int(3);
            let (mut e, mut v) = (Fix128::ONE, Fix128::from_int(-2));
            for n in 1..=90_u32 {
                (e, v) = step.advance(e, v, push);
                // rest moves to a/ω² under the push
                let to = 3.0 / 36.0;
                let (a, b, _, bd) = oscillator_ref(36.0, g.to_f64(), f64::from(n) / 60.0);
                let want_e = to + (1.0 - to) * a - 2.0 * b;
                let want_v = -36.0 * b * (1.0 - to) - 2.0 * bd;
                assert!(
                    (e.to_f64() - want_e).abs() < 1.8e-13,
                    "e ζ {zeta_milli} step {n}: {} vs {want_e}",
                    e.to_f64()
                );
                assert!(
                    (v.to_f64() - want_v).abs() < 1.1e-12,
                    "v ζ {zeta_milli} step {n}: {} vs {want_v}",
                    v.to_f64()
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 270);
    }

    #[test]
    fn a_negative_or_too_large_argument_gives_no_step() {
        let (one, zero, less) = (Fix128::ONE, Fix128::ZERO, Fix128::from_raw(-1, u64::MAX));
        let refused = |w2, g, h| DampedSpringStep::try_new(w2, g, h).unwrap_err();
        assert_eq!(
            refused(less, one, one),
            DampedSpringError::NegativeStiffness
        );
        assert_eq!(refused(one, less, one), DampedSpringError::NegativeDamping);
        assert_eq!(refused(one, one, less), DampedSpringError::NegativeTime);
        let big = Fix128::from_int(1 << 40);
        // each of the products alone
        for (w2, g, h) in [
            (zero, zero, big),
            (zero, big, Fix128::from_int(1 << 24)),
            (zero, big, one),
            (big, zero, Fix128::from_int(1 << 12)),
            // ω² h = 2⁶⁴ alone: wrapped it would be 0, a step without a spring
            (big, zero, Fix128::from_int(1 << 24)),
            (Fix128::from_int(1 << 32), zero, one),
        ] {
            assert_eq!(refused(w2, g, h), DampedSpringError::OutOfRange);
        }
        // just inside, and as stiff but damped: no swing, so no loss
        let inside = Fix128::from_int(1 << 32) - one;
        assert!(DampedSpringStep::try_new(inside, zero, one).is_ok());
        assert!(DampedSpringStep::try_new(big, Fix128::from_int(1 << 21), one).is_ok());
    }

    /// The largest arguments [`DampedSpringStep::try_new`] lets through: no product inside the step
    /// leaves the range of `Fix128`, which would show as a coefficient far from its closed form.
    #[test]
    fn the_largest_steps_keep_every_product_in_range() {
        let int = |n: i64| Fix128::from_int(n);
        let one = Fix128::ONE;
        // free flight for h = 2³¹: A = 1, B = h, C = h²/2 = 2⁶¹
        let h = int(1 << 31);
        let far = DampedSpringStep::try_new(Fix128::ZERO, Fix128::ZERO, h).unwrap();
        assert_eq!((far.pos_e, far.vel_v), (one, one));
        assert!((far.pos_v.to_f64() / h.to_f64() - 1.0).abs() < 1e-15);
        assert!((far.pos_a.to_f64() / 2_305_843_009_213_693_952.0 - 1.0).abs() < 1e-15);
        // (ω², γ, h): (γh/2)² = 2⁶² with a slow rate of 1; ω²h = 2⁶² and (γh/2)² = 1.44 · 2⁶²;
        // ω² = 2⁶² in a short step, without and with γ = 2⁶²; the greatest swing taken
        let thin = Fix128::from_ratio(1, 1 << 31);
        for (w2, g, h) in [
            (int(1 << 32), int(1 << 32), one),
            (int(1 << 62), int(5_153_960_755), one),
            (int(1 << 62), Fix128::ZERO, thin),
            (int(1 << 62), int(1 << 62), thin),
            (int(1 << 32) - one, Fix128::ZERO, one),
        ] {
            let s = DampedSpringStep::try_new(w2, g, h).unwrap();
            let (wf, gf, hf) = (w2.to_f64(), g.to_f64(), h.to_f64());
            let (p, q) = (
                gf * hf / 2.0,
                wf * hf * hf - (gf * hf / 2.0) * (gf * hf / 2.0),
            );
            // (A, B / h, B') with the slow rate as the quotient, so nothing cancels
            let (a, b, bd) = if q > 0.0 {
                let turn = 2.0 * core::f64::consts::PI;
                let r = q.sqrt().rem_euclid(turn);
                let (sin, cos) = sin_cos_ref(if r > turn / 2.0 { r - turn } else { r });
                let (e, s) = (crate::det_math::exp64(-p), sin / q.sqrt());
                (e * (cos + p * s), e * s, e * (cos - p * s))
            } else {
                let l2 = p + (-q).sqrt();
                let l1 = wf * hf * hf / l2;
                let (e1, e2) = (crate::det_math::exp64(-l1), crate::det_math::exp64(-l2));
                let d = l2 - l1;
                (
                    (l2 * e1 - l1 * e2) / d,
                    (e1 - e2) / d,
                    (l2 * e2 - l1 * e1) / d,
                )
            };
            // 4θ² units of 2⁻⁶⁴ at θ² < 2³², and one unit for the grid of `Fix128` itself: in a
            // short step C is only a few units long
            let tol = 1.0 / f64::from(1_u32 << 30);
            let unit = Fix128::from_raw(0, 1).to_f64();
            let near = |got: Fix128, want: f64, scale: f64, what: &str| {
                let off = (got.to_f64() - want).abs();
                assert!(
                    off < tol * scale + unit,
                    "{what} of {wf} {gf} {hf}: {} vs {want}",
                    got.to_f64()
                );
            };
            near(s.pos_e, a, 1.0, "A");
            near(s.pos_v, b * hf, hf, "B");
            near(s.vel_v, bd, 1.0, "B'");
            near(s.vel_e, -wf * hf * b, wf * hf, "−ω²B");
            near(s.pos_a, (1.0 - a) / wf, hf * hf, "C");
        }
    }

    /// `C` far below `ω² h² = 1/16`, where the quotient `(1 − A) / (ω² h²)` would multiply the
    /// rounding of `A` by 2²⁰: `h = 1`, `ω² = 2⁻²⁰`, `γ = 0` (near critical) and 3 (overdamped)
    /// against values worked out apart with 60 digits, `(1 − cos ω) / ω²` = 0.499999960263571412…
    /// and `(φ₁(λ₁) − φ₁(λ₂)) / (λ₂ − λ₁)` = 0.227754104563990413…
    #[test]
    fn a_soft_spring_keeps_the_digits_of_c() {
        let soft = Fix128::from_ratio(1, 1 << 20);
        for (gamma, want) in [(0, 0x7fff_ff55_5555_b05b_u64), (3, 0x3a4e_17ce_a1d1_8358)] {
            let s = DampedSpringStep::try_new(soft, Fix128::from_int(gamma), Fix128::ONE).unwrap();
            let off = (s.pos_a - Fix128::from_raw(0, want)).abs();
            assert!(off <= Fix128::from_raw(0, 16), "γ {gamma}: {off:?} off");
        }
    }

    #[test]
    fn no_time_changes_nothing_and_no_spring_is_free_flight() {
        let (e, v, a) = (
            Fix128::from_int(3),
            Fix128::from_int(-2),
            Fix128::from_int(4),
        );
        let still = DampedSpringStep::try_new(e, a, Fix128::ZERO).unwrap();
        assert_eq!(still.advance(e, v, a), (e, v));
        let free = DampedSpringStep::try_new(Fix128::ZERO, Fix128::ZERO, Fix128::ONE).unwrap();
        // e + v h + a h²/2 and v + a h
        assert_eq!(
            free.advance(e, v, a),
            (Fix128::from_int(3), Fix128::from_int(2))
        );
    }
}
