//! Deterministic Numerical Utilities (Fix128 Transcendentals & Solvers)
//!
//! Common numerical primitives shared across the Fix128 modules. Kept in one
//! place so that Fix128 range-reduction + Taylor-series conventions stay
//! bit-consistent between `creep_longterm`, `smoke_fire`, and any future
//! module that needs `exp` / `log` / `pow`.
//!
//! # Provided
//!
//! - [`exp_fix`]  — deterministic exp with range-reduction + squaring.
//! - [`pow_int`]  — integer power via repeated multiplication (positive/negative n).
//! - [`clamp_fix`] — [lo, hi] saturation.
//! - `past`, `held` and `share_held` — a limit two decimal numbers meet exactly, without refusing them for
//!   how they were rounded.
//!
//! All routines are cross-platform bit-exact.

use crate::math::Fix128;

/// Saturation sentinel used by `exp_fix` for overflow (≈ 2·10⁹).
pub const EXP_OVERFLOW_SENTINEL: Fix128 = Fix128 {
    hi: i64::MAX >> 32,
    lo: 0,
};

/// Exponential `exp(x)` for `x ∈ (-40, 20)`: [`Fix128::exp`] (nearest value,
/// relative error within `2⁻⁶⁴` above 1) inside the range, with this helper's
/// own saturation outside it.
///
/// Saturation:
/// - `x ≥ 20`  → returns [`EXP_OVERFLOW_SENTINEL`] (very large).
/// - `x ≤ -40` → returns `Fix128::ZERO` (effectively 0).
#[must_use]
pub fn exp_fix(x: Fix128) -> Fix128 {
    let sat_hi = Fix128::from_int(20);
    let sat_lo = Fix128::from_int(-40);
    if x >= sat_hi {
        return EXP_OVERFLOW_SENTINEL;
    }
    if x <= sat_lo {
        return Fix128::ZERO;
    }
    x.exp()
}

/// Integer power `x^n` via repeated multiplication.
///
/// Supports negative exponents through `1 / x^|n|`. Returns `Fix128::ZERO`
/// on divide-by-zero for negative exponents when `x == 0`.
#[must_use]
pub fn pow_int(x: Fix128, n: i32) -> Fix128 {
    if n == 0 {
        return Fix128::ONE;
    }
    let mut result = Fix128::ONE;
    let abs_n = n.unsigned_abs();
    for _ in 0..abs_n {
        result = result * x;
    }
    if n < 0 {
        if result.is_zero() {
            return Fix128::ZERO;
        }
        Fix128::ONE / result
    } else {
        result
    }
}

/// Cube root: the largest `r` with `r³ ≤ n` at the `2⁻⁶⁴` resolution (the floor
/// of the exact root, like [`Fix128::sqrt`]), by binary digit recurrence on the
/// 256-bit integer `raw(n)·2¹²⁸`. Returns 0 for non-positive inputs.
#[must_use]
pub fn cbrt_fix(n: Fix128) -> Fix128 {
    if n <= Fix128::ZERO {
        return Fix128::ZERO;
    }
    crate::fix128_kernels::cbrt_floor(n)
}

/// Clamp `x` to `[lo, hi]`. Assumes `lo ≤ hi`.
#[inline]
#[must_use]
pub fn clamp_fix(x: Fix128, lo: Fix128, hi: Fix128) -> Fix128 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// 2⁻⁴⁰, the part of a limit that [`past`] leaves to rounding.
const ROUNDED: Fix128 = Fix128::from_raw(0, 1 << 24);

/// Whether `value` passes `limit`, 0 or more, by more than decimal numbers are rounded by when
/// they are handed in: a 2⁻⁴⁰ part of it. An `f64` is off by a 2⁻⁵³ part, and a length of
/// 0.01 mm cut to a [`Fix128`] by a 2⁻⁴⁷ part.
pub(crate) fn past(value: Fix128, limit: Fix128) -> bool {
    value > limit + limit * ROUNDED
}

/// `value`, if it lies within `most` of 0 as [`past`] sees it, and then never beyond `most`: what
/// is over by the rounding alone counts as the limit itself.
pub(crate) fn held(value: Fix128, most: Fix128) -> Option<Fix128> {
    (!past(value.abs(), most)).then(|| value.clamp(-most, most))
}

/// `value` less the part that [`past`] leaves to rounding: for a sum that must not pass its limit
/// by a single bit, and does so by the rounding of `value`.
#[cfg(any(feature = "wasm", test))]
pub(crate) fn eased(value: Fix128) -> Fix128 {
    value - value * ROUNDED
}

/// What each of the numbers `of` can take of `share`, the same for all, so that none ends beyond
/// `least` (0 or less) or `most` (0 or more). It is `share` itself, or less by its rounding where
/// a number would end exactly at a limit; `None` if one would pass a limit as [`past`] sees it.
pub(crate) fn share_held(
    of: impl Iterator<Item = Fix128>,
    share: Fix128,
    [least, most]: [Fix128; 2],
) -> Option<Fix128> {
    let mut fits = share;
    for x in of {
        let sum = x.checked_add(share)?;
        if past(sum, most) || sum < least + least * ROUNDED {
            return None;
        }
        fits = if share.is_negative() {
            fits.max((least - x).min(Fix128::ZERO))
        } else {
            fits.min((most - x).max(Fix128::ZERO))
        };
    }
    Some(fits)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: Fix128, b: Fix128, tol: Fix128) -> bool {
        let d = if a > b { a - b } else { b - a };
        d <= tol
    }

    /// oracle: the definition, by hand. One unit past the limit is rounding, a 2⁻³⁰ part is not.
    #[test]
    fn a_number_rounded_past_its_limit_counts_as_the_limit() {
        let most = Fix128::from_int(1000);
        let unit = Fix128::from_raw(0, 1);
        let beyond = most + most * Fix128::from_raw(0, 1 << 34);
        for sign in [Fix128::ONE, Fix128::NEG_ONE] {
            assert_eq!(held(most * sign, most), Some(most * sign));
            assert_eq!(held((most + unit) * sign, most), Some(most * sign));
            assert_eq!(held((most - unit) * sign, most), Some((most - unit) * sign));
            assert_eq!(held(beyond * sign, most), None);
        }
        assert!(!past(most + unit, most) && past(beyond, most));
        // a limit of 0 leaves nothing to rounding
        assert!(past(unit, Fix128::ZERO) && !past(Fix128::ZERO, Fix128::ZERO));
    }

    /// oracle: the definition, by hand. What is at most as far over as rounding takes it comes
    /// below the limit, and hardly less of it is left.
    #[test]
    fn an_eased_number_lies_within_its_limit() {
        let part = Fix128::from_raw(0, 1 << 24);
        for limit in [Fix128::ONE, Fix128::from_int(480), Fix128::from_ratio(3, 7)] {
            let over = limit + limit * part.half();
            assert!(over > limit && !past(over, limit));
            assert!(eased(over) < limit && eased(limit) < limit);
            assert_eq!(limit - eased(limit), limit * part);
        }
        assert_eq!(eased(Fix128::ZERO), Fix128::ZERO);
    }

    /// oracle: the sums, by hand. All take the same share, and none ends past a limit.
    #[test]
    fn a_share_is_cut_to_what_the_fullest_can_take() {
        let most = Fix128::from_int(1000);
        let unit = Fix128::from_raw(0, 1);
        let ten = Fix128::from_int(10);
        let beyond = ten + most * Fix128::from_raw(0, 1 << 34);
        for sign in [Fix128::ONE, Fix128::NEG_ONE] {
            let share = |of: &[Fix128], share: Fix128| {
                let of = of.iter().map(|x| *x * sign);
                share_held(of, share * sign, [-most, most]).map(|s| s * sign)
            };
            let full = most - ten;
            assert_eq!(share(&[full, Fix128::ZERO], ten), Some(ten));
            assert_eq!(share(&[Fix128::ZERO, full], ten + unit), Some(ten));
            assert_eq!(share(&[Fix128::ZERO, full], beyond), None);
            // one is at the limit already
            assert_eq!(share(&[most, Fix128::ZERO], unit), Some(Fix128::ZERO));
            assert_eq!(share(&[most, Fix128::ZERO], ten), None);
            // away from the limit it is free
            assert_eq!(share(&[most], -ten), Some(-ten));
        }
    }

    #[test]
    fn exp_zero_is_one() {
        assert_eq!(exp_fix(Fix128::ZERO), Fix128::ONE);
    }

    #[test]
    fn exp_one_e() {
        // e ≈ 2.71828
        let e = exp_fix(Fix128::ONE);
        let expected = Fix128::from_ratio(271_828, 100_000);
        assert!(approx_eq(e, expected, Fix128::from_ratio(1, 1000)));
    }

    #[test]
    fn exp_neg_one_is_inv_e() {
        // e⁻¹ ≈ 0.3679
        let v = exp_fix(Fix128::NEG_ONE);
        let expected = Fix128::from_ratio(3679, 10_000);
        assert!(approx_eq(v, expected, Fix128::from_ratio(1, 1000)));
    }

    #[test]
    fn exp_saturates_high() {
        let v = exp_fix(Fix128::from_int(1000));
        assert_eq!(v, EXP_OVERFLOW_SENTINEL);
    }

    #[test]
    fn exp_saturates_low_to_zero() {
        let v = exp_fix(Fix128::from_int(-1000));
        assert_eq!(v, Fix128::ZERO);
    }

    #[test]
    fn pow_int_zero_exp_is_one() {
        assert_eq!(pow_int(Fix128::from_int(5), 0), Fix128::ONE);
    }

    #[test]
    fn pow_int_positive() {
        // 2^5 = 32
        assert_eq!(pow_int(Fix128::from_int(2), 5), Fix128::from_int(32));
    }

    #[test]
    fn pow_int_negative_reciprocal() {
        // 2^-3 = 0.125
        let v = pow_int(Fix128::from_int(2), -3);
        assert_eq!(v, Fix128::from_ratio(125, 1000));
    }

    #[test]
    fn pow_int_zero_negative_returns_zero() {
        let v = pow_int(Fix128::ZERO, -3);
        assert_eq!(v, Fix128::ZERO);
    }

    #[test]
    fn clamp_below_returns_lo() {
        let v = clamp_fix(Fix128::from_int(-5), Fix128::ZERO, Fix128::from_int(10));
        assert_eq!(v, Fix128::ZERO);
    }

    #[test]
    fn clamp_above_returns_hi() {
        let v = clamp_fix(Fix128::from_int(20), Fix128::ZERO, Fix128::from_int(10));
        assert_eq!(v, Fix128::from_int(10));
    }

    #[test]
    fn cbrt_zero_is_zero() {
        assert_eq!(cbrt_fix(Fix128::ZERO), Fix128::ZERO);
    }

    #[test]
    fn cbrt_negative_returns_zero() {
        assert_eq!(cbrt_fix(Fix128::from_int(-8)), Fix128::ZERO);
    }

    #[test]
    fn cbrt_eight_is_two() {
        let v = cbrt_fix(Fix128::from_int(8));
        assert!(approx_eq(
            v,
            Fix128::from_int(2),
            Fix128::from_ratio(1, 100)
        ));
    }

    #[test]
    fn cbrt_twenty_seven_is_three() {
        let v = cbrt_fix(Fix128::from_int(27));
        assert!(approx_eq(
            v,
            Fix128::from_int(3),
            Fix128::from_ratio(1, 100)
        ));
    }

    #[test]
    fn cbrt_one_is_one() {
        let v = cbrt_fix(Fix128::ONE);
        assert!(approx_eq(v, Fix128::ONE, Fix128::from_ratio(1, 100)));
    }

    #[test]
    fn cbrt_fractional() {
        // cbrt(0.125) = 0.5
        let v = cbrt_fix(Fix128::from_ratio(125, 1000));
        assert!(approx_eq(
            v,
            Fix128::from_ratio(5, 10),
            Fix128::from_ratio(1, 100)
        ));
    }

    #[test]
    fn clamp_inside_returns_value() {
        let v = clamp_fix(Fix128::from_int(5), Fix128::ZERO, Fix128::from_int(10));
        assert_eq!(v, Fix128::from_int(5));
    }
}
