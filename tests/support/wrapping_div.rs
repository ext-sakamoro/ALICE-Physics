//! `Fix128 / Fix128` as it was before 6.0.0: the low 128 bits of the quotient,
//! so an out-of-range quotient wraps (`1 / 2⁻⁶⁴ = 0`, `2⁶² / 0.5 = −2⁶³`)
//!
//! Test files that copy a pre-fix formula divide through this, not through
//! `/`, so the copy keeps reproducing the old result after `/` saturates.
//! Written as a bit-by-bit restoring division, independent of `src/math.rs`.

use alice_physics_core::math::Fix128;

fn to_u128(x: Fix128) -> u128 {
    ((x.hi as u64 as u128) << 64) | u128::from(x.lo)
}

/// The pre-6.0.0 `a / b`: `ZERO` for `b = 0`, otherwise the sign of
/// `a·b` applied to the low 128 bits of `floor(|a|·2⁶⁴ / |b|)` (the magnitudes
/// taken by wrapping negation, as the old code did).
pub fn old_div(a: Fix128, b: Fix128) -> Fix128 {
    if b.is_zero() {
        return Fix128::ZERO;
    }
    let neg = a.is_negative() != b.is_negative();
    let ma = to_u128(if a.is_negative() { -a } else { a });
    let mb = to_u128(if b.is_negative() { -b } else { b });
    // numerator ma·2⁶⁴ has 192 bits; long division one bit at a time
    let (mut r, mut q) = (0u128, 0u128);
    for i in (0..192u32).rev() {
        let bit = if i >= 64 { (ma >> (i - 64)) & 1 } else { 0 };
        let carry = r >> 127;
        r = (r << 1) | bit;
        if carry == 1 || r >= mb {
            r = r.wrapping_sub(mb);
            q = (q << 1) | 1;
        } else {
            q <<= 1;
        }
    }
    let result = Fix128::from_raw((q >> 64) as i64, q as u64);
    if neg {
        -result
    } else {
        result
    }
}
