//! What the parts of a direct step of a soft block cost: the factorisation of its band matrix,
//! one solve, the columns of its touching vertices, the sweeps over them, and the rotation and
//! stiffness of its elements.
//!
//! ```text
//! cargo run --release --example banded_solve_time
//! ```

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "timing harness: it reads the clock and nothing here is stepped by it"
)]

use std::hint::black_box;
use std::time::Instant;

use alice_physics_core::math::{Fix128, Mat3Fix, Vec3Fix};

/// Lower band matrix by rows: row `i` holds columns `i - b ..= i`
struct Band {
    n: usize,
    b: usize,
    a: Vec<Fix128>,
}

impl Band {
    fn at(&self, i: usize, j: usize) -> usize {
        i * (self.b + 1) + (j + self.b - i)
    }
    fn matrix(n: usize, b: usize) -> Self {
        let mut m = Self {
            n,
            b,
            a: vec![Fix128::ZERO; n * (b + 1)],
        };
        for i in 0..n {
            for j in i.saturating_sub(b)..=i {
                let at = m.at(i, j);
                m.a[at] = if i == j {
                    Fix128::from_int(4 + b as i64 / 8)
                } else {
                    Fix128::from_ratio(((i * 7 + j * 13) % 17) as i64 - 8, 97)
                };
            }
        }
        m
    }
    /// `L D L'` in place, the inverse pivots returned
    fn factor(&mut self) -> Vec<Fix128> {
        let (n, b) = (self.n, self.b);
        let mut inverse = vec![Fix128::ZERO; n];
        let mut scaled = vec![Fix128::ZERO; b + 1];
        for i in 0..n {
            let lo = i.saturating_sub(b);
            for j in lo..i {
                let from = lo.max(j.saturating_sub(b));
                let mut s = self.a[self.at(i, j)];
                let (ri, rj) = (self.at(i, from), self.at(j, from));
                for k in 0..j - from {
                    s = s - self.a[ri + k] * self.a[rj + k];
                }
                let at = self.at(i, j);
                self.a[at] = s; // L D for now
            }
            let mut d = self.a[self.at(i, i)];
            for j in lo..i {
                let at = self.at(i, j);
                scaled[j - lo] = self.a[at] * inverse[j];
                d = d - self.a[at] * scaled[j - lo];
            }
            for j in lo..i {
                let at = self.at(i, j);
                self.a[at] = scaled[j - lo];
            }
            // rows below multiply L D by L, so keep L in the band and D apart
            inverse[i] = Fix128::ONE / d;
        }
        inverse
    }
    fn forward(&self, x: &mut [Fix128], from: usize) {
        for i in from..self.n {
            let lo = i.saturating_sub(self.b).max(from);
            let mut s = x[i];
            let r = self.at(i, lo);
            for k in 0..i - lo {
                s = s - self.a[r + k] * x[lo + k];
            }
            x[i] = s;
        }
    }
    fn backward(&self, x: &mut [Fix128]) {
        for i in (0..self.n).rev() {
            let lo = i.saturating_sub(self.b);
            let r = self.at(i, lo);
            let xi = x[i];
            for k in 0..i - lo {
                x[lo + k] = x[lo + k] - self.a[r + k] * xi;
            }
        }
    }
}

fn median(rounds: usize, mut f: impl FnMut()) -> f64 {
    let mut t: Vec<f64> = (0..rounds)
        .map(|_| {
            let at = Instant::now();
            f();
            at.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    t.sort_by(f64::total_cmp);
    t[rounds / 2]
}

fn main() {
    for n in [
        [2usize, 2, 2],
        [3, 3, 3],
        [4, 4, 4],
        [2, 8, 2],
        [4, 1, 4],
        [6, 6, 6],
    ] {
        let mut side = n.map(|x| x + 1);
        side.sort_unstable();
        let vertices = side[0] * side[1] * side[2];
        // the longest axis outermost: a vertex reaches the next layer, row and place
        let reach = side[0] * side[1] + side[0] + 1;
        let (dof, b) = (3 * vertices, 3 * reach + 2);
        let base = Band::matrix(dof, b);
        let mut m = Band::matrix(dof, b);
        let mut inverse = Vec::new();
        let factor = median(9, || {
            m.a.copy_from_slice(&base.a);
            inverse = m.factor();
        });
        let mut x = vec![Fix128::ONE; dof];
        let solve = median(9, || {
            x.fill(Fix128::ONE);
            m.forward(&mut x, 0);
            for (x, d) in x.iter_mut().zip(&inverse) {
                *x = *x * *d;
            }
            m.backward(&mut x);
        });
        // is it a solution? the largest residual of A x = 1
        let mut worst = 0.0f64;
        for i in 0..dof {
            let mut s = Fix128::ZERO;
            for j in i.saturating_sub(b)..(i + b + 1).min(dof) {
                let at = if j <= i { base.at(i, j) } else { base.at(j, i) };
                s = s + base.a[at] * x[j];
            }
            worst = worst.max((s - Fix128::ONE).to_f64().abs());
        }
        // the touching vertices: the last face of the block (the cheapest place) and spread out
        let touching = side[1] * side[2];
        let mut line = String::new();
        for spread in [false, true] {
            let at: Vec<usize> = (0..3 * touching)
                .map(|c| {
                    if spread {
                        3 * ((c / 3) * vertices / touching) + c % 3
                    } else {
                        dof - 3 * touching + c
                    }
                })
                .collect();
            let nc = at.len();
            let mut w = vec![Fix128::ZERO; nc * nc];
            let columns = median(5, || {
                let y: Vec<Vec<Fix128>> = at
                    .iter()
                    .map(|&d| {
                        let mut e = vec![Fix128::ZERO; dof];
                        e[d] = Fix128::ONE;
                        m.forward(&mut e, d);
                        e
                    })
                    .collect();
                for p in 0..nc {
                    let scaled: Vec<Fix128> =
                        y[p].iter().zip(&inverse).map(|(a, d)| *a * *d).collect();
                    for q in 0..=p {
                        let from = at[p].max(at[q]);
                        let mut s = Fix128::ZERO;
                        for k in from..dof {
                            s = s + scaled[k] * y[q][k];
                        }
                        w[p * nc + q] = s;
                        w[q * nc + p] = s;
                    }
                }
            });
            let mut l = vec![Fix128::ZERO; nc];
            let sweeps = median(5, || {
                l.fill(Fix128::ZERO);
                for _ in 0..30 {
                    for i in 0..nc {
                        let mut s = Fix128::ONE;
                        for j in 0..nc {
                            s = s - w[i * nc + j] * l[j];
                        }
                        l[i] = l[i] + s * inverse[i];
                    }
                }
            });
            black_box(&l);
            line += &format!("|columns={columns:.3}|sweeps30={sweeps:.3}");
        }
        println!(
            "BAND|{n:?}|dof={dof}|band={b}|touching={touching}|factor={factor:.3}|solve={solve:.3}{line}|residual={worst:.1e} ms"
        );
    }
    let f = |i: i64| {
        Mat3Fix::from_cols(
            Vec3Fix::new(
                Fix128::from_ratio(9, 10),
                Fix128::from_ratio(i % 7, 20),
                Fix128::ZERO,
            ),
            Vec3Fix::new(
                -Fix128::from_ratio(i % 5, 15),
                Fix128::from_ratio(8, 10),
                Fix128::ZERO,
            ),
            Vec3Fix::new(
                Fix128::from_ratio(1, 9),
                Fix128::ZERO,
                Fix128::from_ratio(11, 10),
            ),
        )
    };
    let polar = median(9, || {
        for i in 0..1000 {
            black_box(
                f(i).polar_rotation(Fix128::from_raw(0, 1 << 44), 64)
                    .is_ok(),
            );
        }
    });
    println!("POLAR|{polar:.3} us each");
}
