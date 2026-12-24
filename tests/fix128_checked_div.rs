//! `Fix128::checked_div` against a long division written here.
//!
//! oracle: the raw words are `v · 2^64`, so the quotient of two values is the integer
//! `|a| · 2^64 / |b|` of the raw magnitudes, truncated, with the sign of the product
//! applied; it is formed bit by bit (shift, compare, subtract) over the 192 bits of the
//! numerator. A quotient outside `[-2^127, 2^127)` raw has no value.
//!
//! mutants: covers math
use alice_physics_core::math::Fix128;

fn raw(v: i128) -> Fix128 {
    Fix128::from_raw((v >> 64) as i64, v as u64)
}
fn bits(v: Fix128) -> i128 {
    (i128::from(v.hi) << 64) + i128::from(v.lo)
}

/// The quotient by the definition; `None` outside the range or for a zero divisor
fn reference(a: i128, b: i128) -> Option<i128> {
    if b == 0 {
        return None;
    }
    let (n, d) = (a.unsigned_abs(), b.unsigned_abs());
    let (mut rest, mut q) = (0u128, 0u128);
    let mut wide = false;
    for k in (0..192).rev() {
        // `rest < d <= 2^127`, so the shifted rest fits
        let bit = if k >= 64 { (n >> (k - 64)) & 1 } else { 0 };
        rest = 2 * rest + bit;
        wide |= q >> 127 != 0;
        q = q.wrapping_mul(2);
        if rest >= d {
            rest -= d;
            q += 1;
        }
    }
    let negative = (a < 0) != (b < 0);
    if wide || q > 1 << 127 || (q == 1 << 127 && !negative) {
        return None;
    }
    Some(if negative {
        (q as i128).wrapping_neg()
    } else {
        q as i128
    })
}

#[test]
fn the_quotient_is_that_of_the_long_division() {
    let one = 1i128 << 64;
    let mut values = vec![
        1,
        one - 1,
        one,
        one + 1,
        (5 << 64) | (1 << 63),
        (3 << 64) | 0xFFFF_FFFF_FFFF_FFFF,
        (0x1234_5678 << 64) | 0x9ABC_DEF0_1234_5678,
        1 << 126,
        i128::MAX - 1,
        i128::MAX,
    ];
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for shift in 0..60 {
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let v = ((u128::from(next()) << 64) | u128::from(next())) as i128;
        values.push((v & i128::MAX) >> (2 * shift));
    }
    let signed: Vec<i128> = values
        .iter()
        .flat_map(|&v| [v, -v])
        .chain([0, i128::MIN])
        .collect();
    let (mut some, mut none) = (0, 0);
    for &a in &signed {
        for &b in &signed {
            let expected = reference(a, b);
            let got = raw(a).checked_div(raw(b)).map(bits);
            assert_eq!(got, expected, "{a:#x} / {b:#x}");
            if expected.is_some() {
                some += 1;
            } else {
                none += 1;
            }
        }
    }
    assert_eq!(some + none, signed.len() * signed.len());
    assert!(some > 5000 && none > 1000, "{some} in range, {none} not");
}
