//! The search for the walls' multipliers ([`hold_walls`]) and its elimination
//! ([`HeldRows`]) on small systems whose every step is worked out in exact rationals:
//! a row whose pivot is exactly its threshold, the step back when a multiplier would fall
//! below zero, the exchange of a row the held rows already hold, the solves counted, ties
//! between rows, and a diagonal entry one ulp below zero. Each system is cut short one or
//! more solves before it is found, and the multipliers at the cut are compared with the
//! exact fractions of the same steps (the systems are integer, so each is a ratio of small
//! integers); the multipliers found are compared with the exact solution of the
//! complementarity problem.

#![cfg(test)]
#![allow(
    clippy::float_arithmetic,
    clippy::cast_precision_loss,
    reason = "the expected multipliers are compared in f64"
)]

use super::{hold_walls, Fix128, HeldRows, WallsHeld};

fn rows(m: &[&[i64]]) -> Vec<Vec<Fix128>> {
    m.iter()
        .map(|r| r.iter().map(|&v| Fix128::from_int(v)).collect())
        .collect()
}

fn ints(v: &[i64]) -> Vec<Fix128> {
    v.iter().map(|&x| Fix128::from_int(x)).collect()
}

/// `(numerator, denominator)` per multiplier, compared to 1e-12
fn assert_weights(got: &[Fix128], want: &[(i64, i64)], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, &(n, d))) in got.iter().zip(want).enumerate() {
        let w = n as f64 / d as f64;
        assert!(
            (g.to_f64() - w).abs() < 1.0e-12,
            "{what}: multiplier {i} is {} not {n}/{d}; all {:?}",
            g.to_f64(),
            got.iter().map(|v| v.to_f64()).collect::<Vec<_>>()
        );
    }
}

fn no_slack(m: usize) -> Vec<Fix128> {
    vec![Fix128::ZERO; m]
}

/// A system of 4 rows of rank 3 (S Sᵀ with S = [[-2,-1,1],[2,3,2],[2,-1,-3],[0,2,1]]),
/// found after 4 solves with every row held
const A: [&[i64]; 4] = [
    &[6, -5, -6, -1],
    &[-5, 19, -5, 8],
    &[-6, -5, 15, -5],
    &[-1, 8, -5, 6],
];
const A_WANTED: [i64; 4] = [5, -2, 5, -2];

#[test]
fn a_pivot_exactly_at_its_threshold_is_passed_over() {
    // oracle: M = [[c, −c], [−c, 2²⁴]] with c = 2²⁴ − 1: row 1 eliminated is 2²⁴ − c = 1,
    // and its threshold is 2²⁴ / 2²⁴ = 1. Not above it, so row 1 is the held row's own,
    // its value disagrees (wanted 1 against the −2 of row 0's), and no held multiplier
    // falls along the direction that leaves row 0 as it is: NoPush with row 0 at 2/c.
    // A pivot counted at its threshold would solve row 1 as its own (3, and 3 + 2/c).
    let c = (1_i64 << 24) - 1;
    let m = rows(&[&[c, -c], &[-c, 1 << 24]]);
    let (got, how) = hold_walls(&m, &ints(&[2, 1]), &no_slack(2), 8);
    assert_eq!(how, WallsHeld::NoPush);
    assert_weights(&got, &[(2, c), (0, 1)], "threshold pivot");
    let mut held = HeldRows::new(&m);
    held.push(0);
    held.push(1);
    assert_eq!(held.used, [true, false]);
}

#[test]
fn the_step_back_moves_every_multiplier_part_of_the_way() {
    // oracle: rows 0 and 2 held, the solve would put row 0's multiplier below zero; the
    // step goes the part 4/27 ÷ (4/27 − solved) of the way, where row 0 reaches zero and is
    // let go: row 2 is then at 4/21 (cut there), and solved alone at 4/19 (Found).
    let m = rows(&[
        &[27, 9, 21, -3],
        &[9, 7, 6, 3],
        &[21, 6, 19, -5],
        &[-3, 3, -5, 11],
    ]);
    let w = ints(&[4, 1, 4, -2]);
    let (got, how) = hold_walls(&m, &w, &no_slack(4), 2);
    assert_eq!(how, WallsHeld::OutOfTurns);
    assert_weights(
        &got,
        &[(0, 1), (0, 1), (4, 21), (0, 1)],
        "cut in the step back",
    );
    let (got, how) = hold_walls(&m, &w, &no_slack(4), 3);
    assert_eq!(how, WallsHeld::Found);
    assert_weights(&got, &[(0, 1), (0, 1), (4, 19), (0, 1)], "found");
}

/// `hold_walls` on `m` and `wanted`: cut after `cut` solves at the exact `at_cut`, and
/// Found after `found` solves at the exact solution `exact`
fn cut_then_found(
    m: &[&[i64]],
    wanted: &[i64],
    cut: usize,
    at_cut: &[(i64, i64)],
    found: usize,
    exact: &[(i64, i64)],
) {
    let (mf, w, n) = (rows(m), ints(wanted), wanted.len());
    let (got, how) = hold_walls(&mf, &w, &no_slack(n), cut);
    assert_eq!(how, WallsHeld::OutOfTurns, "{cut} solves");
    assert_weights(&got, at_cut, &format!("{cut} solves"));
    let (got, how) = hold_walls(&mf, &w, &no_slack(n), found);
    assert_eq!(how, WallsHeld::Found, "{found} solves");
    assert_weights(&got, exact, &format!("{found} solves"));
    assert_solves(m, wanted, &got, exact);
}

#[test]
fn the_exchange_lowers_the_held_multipliers_and_counts_its_solve() {
    // oracle (exact rationals): cut after 5 solves, in the exchange, at (69/20, 1247/500,
    // 323/500, 0); found after 6 at (83/20, 297/100, 73/100, 0), w = (0, 0, 0, 7/5)
    cut_then_found(
        &[
            &[9, -10, -5, 6],
            &[-10, 14, 4, -5],
            &[-5, 4, 19, -5],
            &[6, -5, -5, 5],
        ],
        &[4, 3, 5, 5],
        5,
        &[(69, 20), (1247, 500), (323, 500), (0, 1)],
        6,
        &[(83, 20), (297, 100), (73, 100), (0, 1)],
    );
}

#[test]
fn of_equal_reaches_the_exchange_lets_go_the_first_held() {
    // oracle: cut after 5 solves at (0, 0, 1/4, 7/4), found after 7 at (0, 0, 4/5, 23/10),
    // w = (0, 11/5, 0, 0)
    cut_then_found(
        &[
            &[9, -1, -4, 4],
            &[-1, 6, 2, 2],
            &[-4, 2, 9, -4],
            &[4, 2, -4, 4],
        ],
        &[6, 4, -2, 6],
        5,
        &[(0, 1), (0, 1), (1, 4), (7, 4)],
        7,
        &[(0, 1), (0, 1), (4, 5), (23, 10)],
    );
}

#[test]
fn the_solve_after_the_exchange_is_counted() {
    // oracle: cut after 6 solves at (0, 5/3, 0, 5/2), found after 7 at (0, 5/3, 0, 3),
    // w = (1, 0, 3, 0)
    cut_then_found(
        &[&[6, 0, 6, 2], &[0, 3, 0, 0], &[6, 0, 9, 3], &[2, 0, 3, 1]],
        &[5, 5, 6, 3],
        6,
        &[(0, 1), (5, 3), (0, 1), (5, 2)],
        7,
        &[(0, 1), (5, 3), (0, 1), (3, 1)],
    );
}

#[test]
fn the_step_back_goes_the_part_of_the_way_where_a_multiplier_reaches_zero() {
    // oracle: cut after 2 solves at (0, 3/5, 0, 0), found after 3 at (0, 3/4, 0, 0),
    // w = (3/4, 0, 19/4, 5/4)
    cut_then_found(
        &[
            &[19, 5, 18, 11],
            &[5, 4, 5, 3],
            &[18, 5, 23, 9],
            &[11, 3, 9, 11],
        ],
        &[3, 3, -1, 1],
        2,
        &[(0, 1), (3, 5), (0, 1), (0, 1)],
        3,
        &[(0, 1), (3, 4), (0, 1), (0, 1)],
    );
    // oracle: cut after 3 solves at (22/53, 0, 0, 28/53), found after 4 at
    // (146/99, 0, 0, 10/9), w = (0, 48/11, 278/33, 0)
    cut_then_found(
        &[
            &[11, 12, 3, -11],
            &[12, 23, 2, -12],
            &[3, 2, 21, 9],
            &[-11, -12, 9, 20],
        ],
        &[4, 0, 6, 6],
        3,
        &[(22, 53), (0, 1), (0, 1), (28, 53)],
        4,
        &[(146, 99), (0, 1), (0, 1), (10, 9)],
    );
}

#[test]
fn of_held_rows_the_step_back_lets_go_the_one_reaching_zero_first() {
    // oracle: cut after 3 solves at (38/43, 32/43, 0), found after 4 at (1, 1, 0),
    // w = (0, 0, 1)
    cut_then_found(
        &[&[11, -5, -9], &[-5, 5, 8], &[-9, 8, 13]],
        &[6, 0, -2],
        3,
        &[(38, 43), (32, 43), (0, 1)],
        4,
        &[(1, 1), (1, 1), (0, 1)],
    );
    // oracle: cut after 4 solves at (4/11, 0, 3/22, 4/11), found after 6 at
    // (2/7, 0, 0, 3/5), w = (0, 2/5, 2/35, 0)
    cut_then_found(
        &[
            &[7, 7, -4, 0],
            &[7, 15, 0, 4],
            &[-4, 0, 14, 7],
            &[0, 4, 7, 5],
        ],
        &[2, 4, 3, 3],
        4,
        &[(4, 11), (0, 1), (3, 22), (4, 11)],
        6,
        &[(2, 7), (0, 1), (0, 1), (3, 5)],
    );
}

#[test]
fn of_held_rows_reaching_zero_together_the_first_is_let_go() {
    // oracle: cut after 5 solves at (0, 79/6, 0, 7/3, 9), found after 7 at
    // (0, 15, 0, 2, 10), w = (1, 0, 1, 0, 0)
    cut_then_found(
        &[
            &[10, 6, 9, 3, -9],
            &[6, 4, 6, 2, -6],
            &[9, 6, 10, 3, -9],
            &[3, 2, 3, 2, -3],
            &[-9, -6, -9, -3, 10],
        ],
        &[5, 4, 5, 4, 4],
        5,
        &[(0, 1), (79, 6), (0, 1), (7, 3), (9, 1)],
        7,
        &[(0, 1), (15, 1), (0, 1), (2, 1), (10, 1)],
    );
}

#[test]
fn a_diagonal_entry_below_zero_is_never_a_pivot() {
    // the elimination only takes away share · above, a product of two numbers of one sign
    // (the matrix is symmetric: for the first held row they are the same entry), so a row
    // whose diagonal entry is below zero stays below it, and its threshold (the entry
    // shifted down 24 bits, rounded down) is not below the entry: never above it, so the
    // row is passed over. One ulp below zero, alone and after a held row.
    let ulp_below = Fix128::from_raw(-1, u64::MAX);
    assert!(ulp_below < Fix128::ZERO);
    let alone = vec![vec![ulp_below]];
    let mut held = HeldRows::new(&alone);
    held.push(0);
    assert_eq!(held.used, [false]);
    for off in [
        Fix128::ZERO,
        Fix128::from_raw(0, 1),
        Fix128::from_raw(-1, u64::MAX),
        Fix128::ONE,
    ] {
        let m = vec![vec![Fix128::ONE, off], vec![off, ulp_below]];
        let mut held = HeldRows::new(&m);
        held.push(0);
        held.push(1);
        assert_eq!(held.used, [true, false], "off-diagonal {off:?}");
        let solved = held.solve(&[Fix128::ONE, Fix128::ONE]);
        assert_eq!(solved[1], Fix128::ZERO, "off-diagonal {off:?}");
    }
}

/// The conditions of the walls' multipliers: `μ ≥ 0`, `w = Mμ − wanted ≥ 0`, `μ·w = 0`,
/// and `Mμ` equal to that of the exact solution `exact` (`Mμ` is unique for a matrix
/// not negative even where `μ` is not)
fn assert_solves(m: &[&[i64]], wanted: &[i64], got: &[Fix128], exact: &[(i64, i64)]) {
    let n = wanted.len();
    let mu: Vec<f64> = got.iter().map(|v| v.to_f64()).collect();
    let star: Vec<f64> = exact.iter().map(|&(a, b)| a as f64 / b as f64).collect();
    for i in 0..n {
        let row = |x: &[f64]| (0..n).map(|j| m[i][j] as f64 * x[j]).sum::<f64>();
        let w = row(&mu) - wanted[i] as f64;
        assert!(mu[i] >= 0.0, "multiplier {i} below zero: {mu:?}");
        assert!(w >= -1.0e-9, "row {i} short by {w}: {mu:?}");
        assert!(
            (mu[i] * w).abs() < 1.0e-9,
            "row {i} not complementary: {mu:?}"
        );
        assert!(
            (row(&mu) - row(&star)).abs() < 1.0e-9,
            "row {i}: {mu:?} vs {star:?}"
        );
    }
}

#[test]
fn a_rank_deficient_system_of_four_rows_is_solved() {
    // oracle: the exact solution (active sets enumerated in rationals) holds every row,
    // w = 0, μ = (716/71, 1166/355, 2188/355, 747/355); found after 4 solves
    let (got, how) = hold_walls(&rows(&A), &ints(&A_WANTED), &no_slack(4), 4);
    assert_eq!(
        how,
        WallsHeld::Found,
        "{:?}",
        got.iter().map(|v| v.to_f64()).collect::<Vec<_>>()
    );
    assert_solves(
        &A,
        &A_WANTED,
        &got,
        &[(716, 71), (1166, 355), (2188, 355), (747, 355)],
    );
}

#[test]
fn a_rank_one_system_with_a_diagonal_is_solved() {
    // oracle: the exact solution holds rows 0, 1, 3: μ = (26/11, 23/11, 0, 18/11), w = (0,
    // 0, 2/11, 0); found after 3 solves
    const D: [&[i64]; 4] = [
        &[11, -3, 6, -9],
        &[-3, 2, -2, 3],
        &[6, -2, 4, -6],
        &[-9, 3, -6, 11],
    ];
    let wanted = [5, 2, 0, 3];
    let (got, how) = hold_walls(&rows(&D), &ints(&wanted), &no_slack(4), 3);
    assert_eq!(
        how,
        WallsHeld::Found,
        "{:?}",
        got.iter().map(|v| v.to_f64()).collect::<Vec<_>>()
    );
    assert_solves(&D, &wanted, &got, &[(26, 11), (23, 11), (0, 1), (18, 11)]);
}

#[test]
fn of_two_held_rows_that_reach_zero_together_the_first_held_is_let_go() {
    // oracle (by hand, every value a sum of halvings so each is exact in the fixed point):
    // M is of rank 2 (row 1 is half row 0, row 3 is row 0 plus a quarter of row 2). After 3
    // solves rows 0 and 2 are held at (1, 1/4); row 3 is short and their own, with shares
    // (1, 1/4) along the direction that leaves rows 0 and 2 as they are, so both reach zero
    // at the same reach 1/1 = (1/4)/(1/4) = 1. Of equals the first held, row 0, is let go:
    // rows 2 and 3 are solved at the 5th solve to (1/16, 5/4), which leaves rows 0 and 1
    // clear (by 1 and 15/2), Found. Letting go row 2 instead leaves (0, 0, 0, 1) and no end
    // by the 5th solve
    let m = rows(&[
        &[8, 4, -8, 6],
        &[4, 2, -4, 3],
        &[-8, -4, 16, -4],
        &[6, 3, -4, 5],
    ]);
    let w = ints(&[6, -4, -4, 6]);
    let (got, how) = hold_walls(&m, &w, &no_slack(4), 4);
    assert_eq!(how, WallsHeld::OutOfTurns);
    assert_eq!(got, ints(&[0, 0, 0, 1]), "after the exchange");
    let (got, how) = hold_walls(&m, &w, &no_slack(4), 5);
    assert_eq!(how, WallsHeld::Found);
    assert_eq!(
        got,
        [
            Fix128::ZERO,
            Fix128::ZERO,
            Fix128::from_ratio(1, 16),
            Fix128::from_ratio(5, 4)
        ],
        "found at the 5th solve"
    );
}

#[test]
fn of_two_held_rows_that_reach_zero_together_on_the_way_to_the_solution_the_first_held_is_let_go() {
    // oracle (exact rationals, then the fixed point run on the same rows): on the way from
    // the multipliers to the held rows' solution two held rows reach zero at the same part of
    // the way; the first held of equals is let go, and the search ends Found at the 4th solve
    // with (0, 0, 0, 91/72, 1/36). Letting go the later held instead (`<=` for `<`) leaves
    // (0, 0, 0, 1, 0) and no end by the 4th solve. The tie survives the fixed point's rounding
    // on these rows (the real code and the `<=` change give these two different ends)
    let m = rows(&[
        &[14, 10, 3, 6, -12],
        &[10, 19, -12, 6, -9],
        &[3, -12, 18, 0, 0],
        &[6, 6, 0, 4, -2],
        &[-12, -9, 0, -2, 19],
    ]);
    let w = ints(&[6, -2, -4, 5, -2]);
    let (got, how) = hold_walls(&m, &w, &no_slack(5), 4);
    assert_eq!(how, WallsHeld::Found, "the first held of equals is let go");
    assert_eq!(&got[..3], &[Fix128::ZERO; 3], "rows 0-2 are clear");
    let near = |x: Fix128, want: f64| (x.to_f64() - want).abs() < 1e-12;
    assert!(near(got[3], 91.0 / 72.0), "row 3: {}", got[3].to_f64());
    assert!(near(got[4], 1.0 / 36.0), "row 4: {}", got[4].to_f64());
}
