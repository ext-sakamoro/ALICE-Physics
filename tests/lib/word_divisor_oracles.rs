//! Lib tests of `WordDivisor` (the divisor prepared once, Möller and Granlund's
//! reciprocal step) against the u128 division: both corrections of `div_2by1`
//! (the second one only on inputs found to reach it), and `div_shifted_wide`
//! against two u128 divisions and the long division.
//!
//! Included from `src/math.rs` as a `#[cfg(test)]` module, so they run with
//! `cargo test --lib`, the test set the mutation run uses.

use super::*;

/// Divisors at the ends of the prepared route (1, a power of two, 2⁶³ ± 1, 2⁶⁴ − 1) and a
/// deterministic spread between them
fn word_divisors() -> Vec<u64> {
    let mut out = vec![
        1,
        2,
        3,
        7,
        1 << 32,
        (1 << 63) - 1,
        1 << 63,
        (1 << 63) + 1,
        u64::MAX - 1,
        u64::MAX,
    ];
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..64 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        out.push(x >> (x % 64));
    }
    out.retain(|&d| d != 0);
    out
}

// oracle: the u128 division, on inputs whose remainder equals d exactly after the first
// correction, so the second correction (`r >= d`) is taken; random inputs reach it about once
// in 2²⁸ at 8-bit words (exhaustive count 297 of 2²³), so these are found by that count and
// carried to 64-bit words by scale: d = 2⁶³ + 2 with (u1, u0) = (2⁶³, 2⁶⁴ − 4) and
// (3 · 2⁶¹, 2⁶⁴ − 2) give r = d at every word size checked (6, 8, 16, 32, 64)
#[test]
fn word_divisor_second_correction_equals_the_u128_division() {
    let w = WordDivisor::new((1u64 << 63) + 2);
    assert_eq!(w.d, (1u64 << 63) + 2, "the divisor is already normalised");
    let d = u128::from(w.d);
    for (u1, u0) in [(1u64 << 63, u64::MAX - 3), (3u64 << 61, u64::MAX - 1)] {
        let n = (u128::from(u1) << 64) | u128::from(u0);
        let (q, r) = w.div_2by1(u1, u0);
        assert_eq!(
            (u128::from(q), u128::from(r)),
            (n / d, n % d),
            "u1 {u1:#x} u0 {u0:#x}"
        );
    }
}

// oracle: the 128-by-64 division of the u128 type, `(u1 · 2⁶⁴ + u0) / d` and `% d`, for every
// `u1 < d` of the set: the reciprocal step of Möller and Granlund returns the same quotient and
// remainder, including when its first remainder equals the low quotient word
#[test]
fn word_divisor_steps_equal_the_u128_division() {
    let mut compared = 0;
    let mut x = 0x2545_f491_4f6c_dd1du64;
    for b in word_divisors() {
        let w = WordDivisor::new(b);
        let d = u128::from(w.d);
        let mut u1s = vec![0, 1, w.d - 1, w.d >> 1];
        for _ in 0..16 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            u1s.push(x % w.d);
        }
        for &u1 in &u1s {
            for u0 in [
                0,
                1,
                u64::MAX,
                u64::MAX - 1,
                x,
                !x,
                w.d,
                w.d.wrapping_sub(1),
            ] {
                let n = (u128::from(u1) << 64) | u128::from(u0);
                let (q, r) = w.div_2by1(u1, u0);
                assert_eq!(
                    (u128::from(q), u128::from(r)),
                    (n / d, n % d),
                    "d {:#x} u1 {u1:#x} u0 {u0:#x}",
                    w.d
                );
                compared += 1;
            }
        }
    }
    assert!(compared > 10_000, "{compared}");
}

// oracle: `floor(a · 2⁶⁴ / b)` from two u128 divisions, `a / b` for the top part and
// `((a % b) · 2⁶⁴) / b` for the low word (`a % b < b < 2⁶⁴`, so the shift does not overflow);
// the quotient fits in 128 bits iff the top part is below `2⁶⁴`; otherwise both return `None`
#[test]
fn word_divisor_shifted_quotient_equals_two_u128_divisions() {
    let mut compared = 0;
    let (mut fit, mut beyond) = (0, 0);
    let mut x = 0x1234_5678_9abc_def1u64;
    for b in word_divisors() {
        let w = WordDivisor::new(b);
        let bb = u128::from(b);
        let mut nums = vec![
            0u128,
            1,
            u128::MAX,
            u128::MAX - 1,
            1 << 64,
            (1 << 64) - 1,
            bb,
            bb - 1,
            bb << 63,
        ];
        for _ in 0..32 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let y = x.rotate_left(29) ^ 0xa5a5_a5a5_5a5a_5a5a;
            nums.push((u128::from(x) << 64) | u128::from(y));
        }
        for &a in &nums {
            let top = a / bb;
            let want = if top >> 64 == 0 {
                fit += 1;
                Some((top << 64) + ((a % bb) << 64) / bb)
            } else {
                beyond += 1;
                None
            };
            assert_eq!(w.div_shifted_wide(a), want, "b {b:#x} a {a:#x}");
            assert_eq!(
                div_shifted_wide(a, bb),
                want,
                "long division, b {b:#x} a {a:#x}"
            );
            compared += 1;
        }
    }
    assert!(compared > 2_000, "{compared}");
    assert!(fit > 100 && beyond > 100, "fit {fit} beyond {beyond}");
}
