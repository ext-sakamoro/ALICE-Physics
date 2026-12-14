//! Lib tests of the private helpers of `src/fix128_kernels.rs`, each against an
//! exact integer: the sign rule of `mul_shift`, the word edges of the 256-bit
//! product, the two input ranges of `ln_q120` (above `2^61` and the reduced
//! mantissa above `√2`), and the range reduction of `exp_q120`.
//!
//! The 400-bit reference table (`tests/analytic_fix128_transcendentals.rs`)
//! checks the public functions at 64 fraction bits; these check what that table
//! cannot reach: helper calls no public function makes (a negative second
//! operand of `mul_shift`), inputs the table has no row for (`ln` from `2^61`),
//! and errors far below one `Fix128` ulp (`ln_q120` at 120 fraction bits).
//!
//! Included from `src/fix128_kernels.rs` as a `#[cfg(test)]` module, so they run
//! with `cargo test --lib`, the test set the mutation run uses.

use super::*;

const Q124: i128 = 1 << 124;

/// `ln 2 · 2^128`, nearest (computed with 150-digit decimal arithmetic:
/// `round(Decimal(2).ln() * 2**128)`).
const LN2_Q128: u128 = 0xB172_17F7_D1CF_79AB_C9E3_B398_03F2_F6AF;

/// `k · ln 2` at 120 fraction bits, nearest, from the 128-bit constant (its
/// error, below half a unit at Q128, stays below one unit at Q120 for `k < 128`).
/// `k · LN2_Q128` needs up to 135 bits: with `LN2_Q128 = h·2^64 + l`, the
/// `k·h·2^64` part is a multiple of `2^8`, so the shift splits exactly into
/// `k·h·2^56 + ⌊(k·l + 2^7) / 2^8⌋`, both terms in 128 bits for `k < 128`.
fn k_ln2_q120(k: u128) -> i128 {
    assert!(k < 128);
    let (h, l) = (LN2_Q128 >> 64, LN2_Q128 & u128::from(u64::MAX));
    (((k * h) << 56) + ((k * l + (1 << 7)) >> 8)) as i128
}

#[test]
fn mul_shift_takes_the_sign_of_each_operand() {
    // 3 · (±1) and (±3) · 1 at Q124: exact, the magnitude 3 and the product sign
    for (a, b, want) in [
        (3 * Q124, Q124, 3 * Q124),
        (3 * Q124, -Q124, -3 * Q124),
        (-3 * Q124, Q124, -3 * Q124),
        (-3 * Q124, -Q124, 3 * Q124),
    ] {
        assert_eq!(mul_shift(a, b, 124), want, "mul_shift({a}, {b})");
    }
}

#[test]
fn a_zero_operand_gives_zero_whatever_the_other_sign() {
    // i128 has one zero: the sign chosen for a zero magnitude cannot show
    for (a, b) in [
        (0, 5 * Q124),
        (0, -5 * Q124),
        (5 * Q124, 0),
        (-5 * Q124, 0),
        (0, 0),
    ] {
        assert_eq!(mul_shift(a, b, 124), 0, "mul_shift({a}, {b})");
    }
}

#[test]
fn the_256_bit_product_is_exact_at_the_word_edges() {
    // (2^128 − 1)^2 = 2^256 − 2^129 + 1: high word 2^128 − 2, low word 1
    assert_eq!(widening_mul_u128(u128::MAX, u128::MAX), (u128::MAX - 1, 1));
    // 2^64 · 2^64 = 2^128: the carry leaves the low word empty
    assert_eq!(widening_mul_u128(1 << 64, 1 << 64), (1, 0));
    // (2^64 − 1)^2 = 2^128 − 2^65 + 1 fits the low word
    let m = u128::from(u64::MAX);
    assert_eq!(widening_mul_u128(m, m), (0, m * m));
    // the low word's high half comes from the middle sum, its low half from p00
    // only: (2^64 + 1)(2^64 + 1) = 2^128 + 2^65 + 1
    assert_eq!(
        widening_mul_u128((1 << 64) + 1, (1 << 64) + 1),
        (1, (1 << 65) + 1)
    );
}

#[test]
fn mul_shift_joins_the_high_and_low_words_exactly() {
    // x = A·2^62, y = B·2^62: x·y / 2^124 = A·B exactly, with A·B ≥ 2^64 so both
    // words of the 256-bit product carry bits of the result
    let a: i128 = 0x8000_0000_0000_0001;
    let b: i128 = 0x8000_0000_0000_0003;
    let want = a * b; // 2^126 + 2^65 + 2^64 + 3 < 2^127
    assert_eq!(mul_shift(a << 62, b << 62, 124), want);
    assert_eq!(mul_shift(-(a << 62), b << 62, 124), -want);
}

#[test]
fn the_raw_value_round_trips_through_both_words() {
    for v in [
        0,
        1,
        -1,
        i128::MIN,
        i128::MAX,
        -(1 << 64),
        (1 << 64) - 1,
        1 << 64,
    ] {
        assert_eq!(raw(from_i128(v)), v, "raw(from_i128({v}))");
    }
}

#[test]
fn ln_from_two_to_the_61_is_k_ln2() {
    // a raw value of 2^125 or 2^126 (x = 2^61, 2^62) takes the right-shift branch
    // of the mantissa; ln x = k ln 2 exactly. The error is k times that of the
    // Q120 constant (0.33 unit, so 20 at k = 62) plus the series: bound 32
    for k in [61u32, 62] {
        let x = from_i128(1 << (64 + k));
        let got = ln_q120(x);
        let want = k_ln2_q120(u128::from(k));
        assert!(got.abs_diff(want) <= 32, "ln 2^{k}: got {got}, want {want}");
    }
}

#[test]
fn ln_with_a_reduced_mantissa_above_sqrt2_keeps_full_precision() {
    // m ∈ (√2, 2) is halved to [√2/2, 1) so |t| ≤ 0.172; references with
    // 150-digit decimal arithmetic: round(Decimal(x).ln() * 2**120)
    for (x_raw, want) in [
        // 1.875 = 15/8
        (
            15_i128 << 61,
            835_564_228_497_045_147_879_125_376_200_391_627_i128,
        ),
        // 1.96875 = 63/32
        (
            63_i128 << 59,
            900_417_480_629_996_263_900_716_620_729_603_080_i128,
        ),
    ] {
        let got = ln_q120(from_i128(x_raw));
        assert!(
            got.abs_diff(want) <= 4,
            "ln_q120({x_raw}): got {got}, want {want}"
        );
    }
}

#[test]
fn the_exp_range_reduction_leaves_at_most_half_ln2() {
    // a = (j + f)·ln2 for every k the kernel uses and fractions up to the
    // next multiple: the reduced r = a − k·ln2 lies in [−½ ln2, ½ ln2]
    let half = LN2_Q120 / 2;
    let mut checked = 0;
    for j in -93_i128..=64 {
        for f in [
            0,
            1,
            LN2_Q120 / 4,
            half - 1,
            half,
            half + 1,
            LN2_Q120 * 99 / 100,
            LN2_Q120 - 1,
        ] {
            let a = j * LN2_Q120 + f;
            let k = nearest_ln2_multiple(a);
            let r = a - k * LN2_Q120;
            assert!(
                -half <= r && r <= LN2_Q120 - half,
                "a = {a}: k = {k}, r = {r}"
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 158 * 8);
}

#[test]
fn exp_is_zero_for_every_k_from_minus_92_to_minus_66() {
    // the result's raw value is s·2^(k − 60) with s < 2^125: below half a unit
    // from k = −66 down; −92 is the smallest k an argument the callers pass can
    // have (|a| < 2^126 from pow_exp_ln, a ≥ −46·2^120 from exp)
    for k in -92_i128..=-66 {
        for f in [-(LN2_Q120 / 2), 0, LN2_Q120 / 2 - 1] {
            assert_eq!(exp_q120(k * LN2_Q120 + f), Fix128::ZERO, "k = {k}, f = {f}");
        }
    }
}

#[test]
fn exp_below_saturation_is_an_even_multiple_of_its_shift() {
    // k = 60..=63, r < 0 (below 2^63; r = 0 at k = 63 is 2^63 itself and
    // saturates): the raw result is s << (k − 60) with s < 2^124, so it is below
    // i128::MAX and its low k − 60 bits are zero (i128::MAX is odd, so the
    // saturation test `m > i128::MAX` never meets equality)
    for k in 60_i128..=63 {
        for f in [-(LN2_Q120 / 2), -(LN2_Q120 / 4), -(LN2_Q120 / 64)] {
            let v = raw(exp_q120(k * LN2_Q120 + f));
            assert!(v > 0 && v < i128::MAX, "k = {k}, f = {f}: {v}");
            assert_eq!(v & ((1 << (k - 60)) - 1), 0, "k = {k}, f = {f}: {v}");
        }
    }
}

/// xorshift64, for seeded inputs.
fn next(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// `a · b` for `a`, `b < 2^128` as eight 32-bit limbs, little-endian, by the schoolbook
/// method on 32-bit digits: written apart from `widening_mul_u128` (64-bit halves) so the
/// division oracle below shares no arithmetic with the code it checks.
fn mul_limbs32(a: u128, b: u128) -> [u64; 8] {
    let (mut out, da, db) = ([0u64; 8], digits32(a), digits32(b));
    for i in 0..4 {
        let mut carry = 0u64;
        for j in 0..4 {
            let t = out[i + j] + da[i] * db[j] + carry;
            out[i + j] = t & 0xFFFF_FFFF;
            carry = t >> 32;
        }
        let mut k = i + 4;
        while carry != 0 {
            let t = out[k] + carry;
            out[k] = t & 0xFFFF_FFFF;
            carry = t >> 32;
            k += 1;
        }
    }
    out
}

fn digits32(v: u128) -> [u64; 4] {
    [0, 1, 2, 3].map(|i| ((v >> (32 * i)) & 0xFFFF_FFFF) as u64)
}

/// `a · 2^124` as eight 32-bit limbs (`a < 2^126`).
fn shifted124(a: u128) -> [u64; 8] {
    let mut out = [0u64; 8];
    // 2^124 = limb 3 bit 28: a's bits go from bit 124 up
    let lo = a << 28; // the part of a·2^28 below 2^128 (a < 2^126, so a·2^28 < 2^154)
    let hi = a >> 100;
    for (i, d) in digits32(lo).iter().enumerate() {
        out[3 + i] = *d;
    }
    out[7] += hi as u64;
    out
}

/// `x ≤ y` for little-endian limb numbers.
fn le_limbs(x: &[u64; 8], y: &[u64; 8]) -> bool {
    for i in (0..8).rev() {
        if x[i] != y[i] {
            return x[i] < y[i];
        }
    }
    true
}

#[test]
fn the_limb_product_matches_known_values() {
    // values computed separately with arbitrary-precision integers, written here as literals
    let m = u128::MAX;
    // (2^128 − 1)^2 = 2^256 − 2^129 + 1: the carry runs through all eight limbs
    assert_eq!(
        mul_limbs32(m, m),
        [
            1,
            0,
            0,
            0,
            0xFFFF_FFFE,
            0xFFFF_FFFF,
            0xFFFF_FFFF,
            0xFFFF_FFFF
        ]
    );
    let a = (1u128 << 127) + (1u128 << 64) - 1;
    let b = (1u128 << 127) + (1u128 << 96) + 3;
    assert_eq!(
        mul_limbs32(a, b),
        [
            0xFFFF_FFFD,
            0xFFFF_FFFF,
            2,
            0xFFFF_FFFF,
            0,
            0x8000_0001,
            0x8000_0000,
            0x4000_0000
        ]
    );
    assert_eq!(mul_limbs32(m, 0), [0; 8]);
    assert_eq!(mul_limbs32(1, 1), [1, 0, 0, 0, 0, 0, 0, 0]);
}

/// `q` is `⌊a · 2^124 / b⌋` exactly when `q·b ≤ a·2^124 < (q+1)·b`: the definition, checked with
/// the 32-bit-limb product (no division and no 64-bit-half product involved).
fn is_floor_q124(q: i128, a: i128, b: i128) -> bool {
    let n = shifted124(a as u128);
    let lo = mul_limbs32(q as u128, b as u128);
    let hi = mul_limbs32(q as u128 + 1, b as u128);
    le_limbs(&lo, &n) && !le_limbs(&hi, &n)
}

#[test]
fn the_q124_division_is_the_floor_by_its_definition() {
    let top = (1i128 << 126) - 1;
    let mut pairs: Vec<(i128, i128)> = vec![
        (0, 1),
        (0, top),
        (top - 1, top),
        (1, 2),
        (1, top),
        (Q124 - 1, Q124),
        (SQRT2_Q124 - Q124, SQRT2_Q124 + Q124),
        (Q124 - (SQRT2_Q124 >> 1), Q124 + (SQRT2_Q124 >> 1)),
    ];
    let mut seed = 0x2545_F491_4F6C_DD1D_u64;
    for _ in 0..200_000 {
        let wide = (u128::from(next(&mut seed)) << 64) | u128::from(next(&mut seed));
        let b = (wide >> (2 + next(&mut seed) % 124)) as i128 + 1;
        let wide = (u128::from(next(&mut seed)) << 64) | u128::from(next(&mut seed));
        pairs.push(((wide % b as u128) as i128, b));
    }
    // the pairs ln_q120 makes: |m − 1| and m + 1 for m across [√2/2, √2]
    for i in 0..100_000u64 {
        let m = (SQRT2_Q124 >> 1) + ((SQRT2_Q124 >> 1) / 100_000) * i as i128;
        pairs.push(((m - Q124).abs(), m + Q124));
    }
    let mut checked = 0usize;
    for &(a, b) in &pairs {
        let q = div_q124_fast(a, b);
        assert!(
            is_floor_q124(q, a, b),
            "div_q124_fast({a}, {b}) = {q} is not the floor"
        );
        // the definition rejects the neighbours, so it is not passing everything
        assert!(
            !is_floor_q124(q + 1, a, b),
            "the oracle accepts q + 1 at ({a}, {b})"
        );
        assert!(
            q == 0 || !is_floor_q124(q - 1, a, b),
            "the oracle accepts q − 1 at ({a}, {b})"
        );
        assert_eq!(
            q,
            div_q124_unit(a, b),
            "the restoring division differs at ({a}, {b})"
        );
        checked += 1;
    }
    assert!(checked > 300_000, "{checked} pairs");
}

/// The series and division of `ln_q120` before the early exit and the estimate division:
/// all 26 terms, restoring division.
fn ln_q120_full(x: Fix128) -> i128 {
    let v = raw(x) as u128;
    let p = 127 - v.leading_zeros() as i32;
    let mut k = i128::from(p - 64);
    let mut m = if p <= 124 {
        (v << (124 - p) as u32) as i128
    } else {
        (v >> (p - 124) as u32) as i128
    };
    if m > SQRT2_Q124 {
        m >>= 1;
        k += 1;
    }
    let (num, den) = (m - ONE_Q124, m + ONE_Q124);
    let t = if num < 0 {
        -div_q124_unit(-num, den)
    } else {
        div_q124_unit(num, den)
    };
    let t2 = mul_shift(t, t, 124);
    let (mut term, mut sum) = (t, t);
    for n in 1..=26i128 {
        term = mul_shift(term, t2, 124);
        sum += term / (2 * n + 1);
    }
    k * LN2_Q120 + ((sum << 1) >> 4)
}

#[test]
fn ln_q120_is_the_full_series_bit_for_bit() {
    let mut xs: Vec<u128> = vec![
        1,
        2,
        3,
        u128::from(u64::MAX),
        1 << 64,
        (1 << 64) + 1,
        (1 << 64) - 1,
        i128::MAX as u128,
    ];
    let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
    // near 1 at every scale the series stops at (|t| from 2^-40 to 0.17), then any positive value
    for e in 0..60u32 {
        for _ in 0..4_000 {
            let d = (next(&mut seed) >> (4 + e)) as u128;
            xs.push((1 << 64) + d);
            xs.push((1 << 64) - d.min((1 << 63) - 1));
        }
    }
    for _ in 0..200_000 {
        xs.push(
            ((u128::from(next(&mut seed)) << 64 | u128::from(next(&mut seed)))
                >> (1 + next(&mut seed) % 127))
                .max(1),
        );
    }
    let mut checked = 0usize;
    for &v in &xs {
        let x = from_i128(v as i128);
        assert_eq!(
            ln_q120(x),
            ln_q120_full(x),
            "ln_q120 differs from the full series at raw {v}"
        );
        checked += 1;
    }
    assert!(checked > 600_000, "{checked} inputs");
}
