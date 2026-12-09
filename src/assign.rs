//! Pairing `n` points with `n` places so that the sum of squared distances is the least, exactly, in `Fix128`.
//!
//! [`assign_min_sq`] returns the permutation `π` (point `i` goes to place `π(i)`) that minimises
//! `Σ |x_i − t_π(i)|²`. Moving every point at once along the straight segment to its place at the same constant
//! speed, the minimiser of the squared sum keeps equal discs apart when the starts and the places are spaced
//! (Turpin, Michael and Kumar, "CAPT: Concurrent assignment and planning of trajectories for multiple robots",
//! IJRR 33(1), 2014): the paths of a minimising assignment do not cross in a way that brings two discs closer than
//! the spacing allows.
//!
//! # MODEL — the least sum of squared distances, and straight simultaneous paths
//!
//! **Equations.** The cost of pairing point `i` with place `j` is `c_ij = |x_i − t_j|²`, computed in `Fix128` as
//! `(dx·dx + dy·dy) + dz·dz` with the crate's product (`Fix128`'s `*`, rounded to nearest with ties to even). The
//! result is a permutation `π` with `Σ_i c_iπ(i)` least over all `n!` permutations, and among the permutations that
//! reach the least sum, the lexicographically smallest (`π(0)` least, then `π(1)`, ...). It is computed by the
//! Hungarian method with potentials (Kuhn 1955, Munkres 1957; the `O(n³)` shortest-augmenting-path form), which uses
//! only additions, subtractions and comparisons of the costs, so the least sum is exact for the costs as computed.
//! The optimal potentials `u_i + v_j ≤ c_ij` (equal on the matched pairs) make every least-sum permutation a perfect
//! matching of the tight pairs `c_ij = u_i + v_j`, and every such matching least: the lexicographic choice is made
//! among them row by row, moving the matching along alternating paths of tight pairs.
//!
//! **Units.** Positions in metres, costs in m², all `Fix128` (Q64.64): the result is the same on every machine.
//!
//! **Conservation.** None of its own: a pairing, not a dynamics. [`crate::holds::Holds::form_matched`] holds the
//! bodies at the places this pairing gives them, with the holds' own model.
//!
//! **Range.** `from.len() == to.len()`, else [`AssignError::LengthMismatch`]; no points, no pairs. A cost, a sum the
//! method forms or a potential that leaves the `Fix128` range is [`AssignError::Overflow`] (coordinates within
//! `±√(2⁶³/3)/2 ≈ ±8.7·10⁸` m keep each cost `3·(2x)²` in range; a sum or a potential can still leave it). Paths do
//! not meet as in the paper: discs of radius `R` whose starts and whose places are each at least `2√2 R` apart.
//!
//! **Approximations.** The cost is the `Fix128` value of the squared distance: inputs on a grid of `2⁻³²` m or
//! coarser give exact squares and sums, finer inputs carry the product's rounding into the cost, and the minimum is
//! the minimum of those costs. Paths are straight and simultaneous (the paper's), not the paths a held body takes.
//!
//! **Validation.** `tests/analytic_assign.rs::the_least_sum_and_its_permutation_match_every_permutation_up_to_eight`
//! `::ties_take_the_lexicographically_smallest_permutation`
//! `::relabelling_the_points_relabels_the_pairing`
//! `::straight_simultaneous_paths_of_spaced_discs_do_not_meet`
//! `::the_pairing_of_a_fixed_scene_has_its_digest`
//! `::what_cannot_be_paired_is_refused`
//!
//! **Tiers.** L0 only.

use crate::math::{Fix128, Vec3Fix};
#[cfg(not(feature = "std"))]
use alloc::{collections::VecDeque, vec, vec::Vec};
#[cfg(feature = "std")]
use std::collections::VecDeque;

/// Why a pairing was refused
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssignError {
    /// The numbers of points and places differ
    LengthMismatch {
        /// How many points
        from: usize,
        /// How many places
        to: usize,
    },
    /// A cost, a sum or a potential left the `Fix128` range
    Overflow,
}

fn sq(a: Fix128) -> Result<Fix128, AssignError> {
    a.checked_mul(a).ok_or(AssignError::Overflow)
}

/// `|a − b|²` as `(dx·dx + dy·dy) + dz·dz`
fn cost(a: Vec3Fix, b: Vec3Fix) -> Result<Fix128, AssignError> {
    let d = a.checked_sub(b).ok_or(AssignError::Overflow)?;
    sq(d.x)?
        .checked_add(sq(d.y)?)
        .and_then(|s| sq(d.z).ok().and_then(|z| s.checked_add(z)))
        .ok_or(AssignError::Overflow)
}

fn add(a: Fix128, b: Fix128) -> Result<Fix128, AssignError> {
    a.checked_add(b).ok_or(AssignError::Overflow)
}

fn sub(a: Fix128, b: Fix128) -> Result<Fix128, AssignError> {
    a.checked_sub(b).ok_or(AssignError::Overflow)
}

/// The place each point goes to, `π(i)`, with `Σ |from[i] − to[π(i)]|²` least and, among the least, `π`
/// lexicographically smallest (see the module's MODEL)
///
/// # Errors
/// [`AssignError::LengthMismatch`] when the counts differ, [`AssignError::Overflow`] when a cost or a sum leaves the
/// `Fix128` range.
pub fn assign_min_sq(from: &[Vec3Fix], to: &[Vec3Fix]) -> Result<Vec<usize>, AssignError> {
    let n = from.len();
    if to.len() != n {
        return Err(AssignError::LengthMismatch {
            from: n,
            to: to.len(),
        });
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut c = Vec::with_capacity(n);
    for &a in from {
        let mut row = Vec::with_capacity(n);
        for &b in to {
            row.push(cost(a, b)?);
        }
        c.push(row);
    }
    let (mut col_of, u, v) = hungarian(&c)?;
    // the tight pairs of the optimal potentials: every least-sum permutation is a perfect matching of them
    let mut tight = vec![Vec::new(); n];
    for (i, row) in c.iter().enumerate() {
        for (j, &cij) in row.iter().enumerate() {
            if sub(sub(cij, u[i])?, v[j])? == Fix128::ZERO {
                tight[i].push(j);
            }
        }
    }
    lexicographic(&tight, &mut col_of);
    Ok(col_of)
}

/// The column of each row, the row potentials and the column potentials of an optimal solve
type Solved = (Vec<usize>, Vec<Fix128>, Vec<Fix128>);

/// The Hungarian method with potentials, `O(n³)`: (column of each row, row potentials, column potentials)
#[allow(
    clippy::many_single_char_names,
    reason = "u, v, p and the indices are the method's own names in its usual statement"
)]
fn hungarian(c: &[Vec<Fix128>]) -> Result<Solved, AssignError> {
    let n = c.len();
    // 1-based rows and columns, index 0 is the virtual start
    let mut u = vec![Fix128::ZERO; n + 1];
    let mut v = vec![Fix128::ZERO; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];
    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv: Vec<Option<Fix128>> = vec![None; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta: Option<Fix128> = None;
            let mut j1 = 0usize;
            for j in 1..=n {
                if used[j] {
                    continue;
                }
                let cur = sub(sub(c[i0 - 1][j - 1], u[i0])?, v[j])?;
                if minv[j].is_none_or(|m| cur < m) {
                    minv[j] = Some(cur);
                    way[j] = j0;
                }
                let m = minv[j].unwrap_or(cur);
                if delta.is_none_or(|d| m < d) {
                    delta = Some(m);
                    j1 = j;
                }
            }
            // an unused column remains while row i is unmatched, so delta is set
            let delta = delta.ok_or(AssignError::Overflow)?;
            for j in 0..=n {
                if used[j] {
                    u[p[j]] = add(u[p[j]], delta)?;
                    v[j] = sub(v[j], delta)?;
                } else if let Some(m) = minv[j] {
                    minv[j] = Some(sub(m, delta)?);
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut col_of = vec![0usize; n];
    for j in 1..=n {
        col_of[p[j] - 1] = j - 1;
    }
    Ok((col_of, u[1..].to_vec(), v[1..].to_vec()))
}

/// Make the perfect matching `col_of` of the tight pairs the lexicographically smallest one: row by row, the least
/// column the row can take while the rows after it can still be matched, moving the matching along an alternating
/// path of tight pairs through the rows after it
fn lexicographic(tight: &[Vec<usize>], col_of: &mut [usize]) {
    let n = col_of.len();
    let mut row_of = vec![0usize; n];
    for (i, &j) in col_of.iter().enumerate() {
        row_of[j] = i;
    }
    for i in 0..n {
        for &j in &tight[i] {
            if j == col_of[i] {
                break;
            }
            let r = row_of[j];
            if r < i {
                continue; // a row before i keeps its column
            }
            // row r gives up j; find it another column through the rows after i, ending at the column i frees
            let freed = col_of[i];
            if let Some(path) = alternating_path(tight, col_of, &row_of, i, r, j, freed) {
                // path: (row, new column) pairs, r first
                for &(x, y) in &path {
                    col_of[x] = y;
                    row_of[y] = x;
                }
                col_of[i] = j;
                row_of[j] = i;
                break;
            }
        }
    }
}

/// A sequence of re-pairings `(row, column)` that moves row `start` off column `taken` to `freed`, using only tight
/// pairs of rows after `fixed` and leaving every row matched, or `None`
fn alternating_path(
    tight: &[Vec<usize>],
    col_of: &[usize],
    row_of: &[usize],
    fixed: usize,
    start: usize,
    taken: usize,
    freed: usize,
) -> Option<Vec<(usize, usize)>> {
    let n = col_of.len();
    // breadth first over rows; parent[row] = (previous row, column the previous row moves to = this row's column)
    let mut seen_col = vec![false; n];
    seen_col[taken] = true;
    let mut parent: Vec<Option<(usize, usize)>> = vec![None; n];
    let mut queue = VecDeque::new();
    queue.push_back(start);
    let mut seen_row = vec![false; n];
    seen_row[start] = true;
    while let Some(x) = queue.pop_front() {
        for &y in &tight[x] {
            if seen_col[y] {
                continue;
            }
            seen_col[y] = true;
            if y == freed {
                // unwind: x takes y, x's parent takes x's old column, ...
                let mut path = vec![(x, y)];
                let mut cur = x;
                while let Some((prev, col)) = parent[cur] {
                    path.push((prev, col));
                    cur = prev;
                }
                return Some(path);
            }
            let owner = row_of[y];
            if owner <= fixed || seen_row[owner] {
                continue;
            }
            seen_row[owner] = true;
            parent[owner] = Some((x, y));
            queue.push_back(owner);
        }
    }
    None
}

// The oracle (every permutation of up to eight points, ties, relabelling, the no-meeting
// property, the pinned digest, the refusals) also runs as part of the lib tests, so the
// coverage the lib tests measure includes this module.
#[cfg(test)]
#[path = "../tests/analytic_assign.rs"]
mod analytic_assign_oracle;
