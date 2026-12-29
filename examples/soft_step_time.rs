//! What a whole step of a soft block on the ground costs with a direct solve, part by part:
//! rotations, matrix, factorisation, free solve, touching vertices, sweeps, last solve.
//!
//! ```text
//! cargo run --release --example soft_step_time
//! ```

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "timing harness: it reads the clock and nothing here is stepped by it"
)]

use std::time::Instant;

use alice_physics_core::math::{Fix128, Mat3Fix, Vec3Fix};

type F = Fix128;
type V3 = [F; 3];
const O: F = Fix128::ZERO;
const SWEEPS: usize = 30;

fn f(x: f64) -> F {
    F::from_f64(x)
}
fn dot(a: &V3, b: &V3) -> F {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn turn(r: &[V3; 3], a: &V3) -> V3 {
    [dot(&r[0], a), dot(&r[1], a), dot(&r[2], a)]
}

/// The proper rotation nearest to `m`: the largest eigenvector of Horn's matrix, by Jacobi turns
fn nearest(m: &[V3; 3]) -> [V3; 3] {
    let s = |l: usize, r: usize| m[r][l];
    let mut n = [
        [
            s(0, 0) + s(1, 1) + s(2, 2),
            s(1, 2) - s(2, 1),
            s(2, 0) - s(0, 2),
            s(0, 1) - s(1, 0),
        ],
        [
            O,
            s(0, 0) - s(1, 1) - s(2, 2),
            s(0, 1) + s(1, 0),
            s(2, 0) + s(0, 2),
        ],
        [O, O, s(1, 1) - s(0, 0) - s(2, 2), s(1, 2) + s(2, 1)],
        [O, O, O, s(2, 2) - s(0, 0) - s(1, 1)],
    ];
    for i in 0..4 {
        for j in 0..i {
            n[i][j] = n[j][i];
        }
    }
    let mut v = [[O; 4]; 4];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = F::ONE;
    }
    for _ in 0..8 {
        for p in 0..3 {
            for q in p + 1..4 {
                if n[p][q].abs() <= F::from_raw(0, 16) {
                    continue;
                }
                let theta = (n[q][q] - n[p][p]) / (n[p][q] + n[p][q]);
                let sign = if theta < O { -F::ONE } else { F::ONE };
                let t = if theta.abs() > F::from_int(1 << 30) {
                    O
                } else {
                    sign / (theta.abs() + (theta * theta + F::ONE).sqrt())
                };
                let c = F::ONE / (t * t + F::ONE).sqrt();
                let s = t * c;
                for k in 0..4 {
                    let (a, b) = (n[k][p], n[k][q]);
                    n[k][p] = c * a - s * b;
                    n[k][q] = s * a + c * b;
                }
                for k in 0..4 {
                    let (a, b) = (n[p][k], n[q][k]);
                    n[p][k] = c * a - s * b;
                    n[q][k] = s * a + c * b;
                }
                for row in &mut v {
                    let (a, b) = (row[p], row[q]);
                    row[p] = c * a - s * b;
                    row[q] = s * a + c * b;
                }
            }
        }
    }
    let mut at = 0;
    for i in 1..4 {
        if n[i][i] > n[at][at] {
            at = i;
        }
    }
    let q = [v[0][at], v[1][at], v[2][at], v[3][at]];
    let two = F::from_int(2);
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    [
        [
            F::ONE - two * (y * y + z * z),
            two * (x * y - w * z),
            two * (x * z + w * y),
        ],
        [
            two * (x * y + w * z),
            F::ONE - two * (x * x + z * z),
            two * (y * z - w * x),
        ],
        [
            two * (x * z - w * y),
            two * (y * z + w * x),
            F::ONE - two * (x * x + y * y),
        ],
    ]
}

struct Tet {
    v: [usize; 4],
    g: [V3; 4],
    volume: F,
}

struct Block {
    rest: Vec<V3>,
    tets: Vec<Tet>,
    x: Vec<V3>,
    v: Vec<V3>,
    mass: Vec<F>,
    push: Vec<V3>,
    band: usize,
    cap: usize,
    lambda: F,
    mu: F,
    time: [f64; 7],
    touching: usize,
    turned: usize,
}

impl Block {
    fn new(n: [usize; 3], young: f64, nu: f64, speed: f64) -> Self {
        // the longest axis outermost
        let mut axis = [0usize, 1, 2];
        axis.sort_by_key(|&a| n[a]);
        let side = |a: usize| n[a] + 1;
        let (s0, s1) = (side(axis[0]), side(axis[1]));
        let at = |c: [usize; 3]| (c[axis[2]] * s1 + c[axis[1]]) * s0 + c[axis[0]];
        let count = side(0) * side(1) * side(2);
        let cell = 0.1 / *n.iter().max().expect("three sides") as f64;
        let mut rest = vec![[O; 3]; count];
        let mut x = vec![[O; 3]; count];
        let (ca, sa, cb, sb) = (0.4f64.cos(), 0.4f64.sin(), 0.5f64.cos(), 0.5f64.sin());
        for i in 0..=n[0] {
            for j in 0..=n[1] {
                for k in 0..=n[2] {
                    let p = [i as f64 * cell, j as f64 * cell, k as f64 * cell];
                    let c = p.map(|p| p - 0.05);
                    let (a, b) = (cb * c[0] - sb * c[1], sb * c[0] + cb * c[1]);
                    rest[at([i, j, k])] = p.map(f);
                    x[at([i, j, k])] = [f(a), f(ca * b - sa * c[2]), f(sa * b + ca * c[2])];
                }
            }
        }
        let low = x.iter().map(|p| p[1]).min().expect("vertices") - f(0.002);
        for p in &mut x {
            p[1] = p[1] - low;
        }
        let paths = [
            [[1, 0, 0], [1, 1, 0]],
            [[1, 0, 0], [1, 0, 1]],
            [[0, 1, 0], [1, 1, 0]],
            [[0, 1, 0], [0, 1, 1]],
            [[0, 0, 1], [1, 0, 1]],
            [[0, 0, 1], [0, 1, 1]],
        ];
        let mut tets = Vec::new();
        let mut mass = vec![O; count];
        let volume = f(cell * cell * cell / 6.0);
        for i in 0..n[0] {
            for j in 0..n[1] {
                for k in 0..n[2] {
                    for [a, b] in paths {
                        let v = [
                            at([i, j, k]),
                            at([i + a[0], j + a[1], k + a[2]]),
                            at([i + b[0], j + b[1], k + b[2]]),
                            at([i + 1, j + 1, k + 1]),
                        ];
                        let e = |m: usize| {
                            Vec3Fix::new(
                                rest[v[m]][0] - rest[v[0]][0],
                                rest[v[m]][1] - rest[v[0]][1],
                                rest[v[m]][2] - rest[v[0]][2],
                            )
                        };
                        let inv = Mat3Fix::from_cols(e(1), e(2), e(3))
                            .inverse()
                            .expect("a cube's element");
                        let row = |m: usize| {
                            let c = [inv.col0, inv.col1, inv.col2];
                            let pick = |c: Vec3Fix| [c.x, c.y, c.z][m];
                            [pick(c[0]), pick(c[1]), pick(c[2])]
                        };
                        let (a, b, c) = (row(0), row(1), row(2));
                        let g0 = [0, 1, 2].map(|m| -(a[m] + b[m] + c[m]));
                        for &p in &v {
                            mass[p] = mass[p] + volume * F::from_int(250);
                        }
                        tets.push(Tet {
                            v,
                            g: [g0, a, b, c],
                            volume,
                        });
                    }
                }
            }
        }
        Self {
            v: vec![[F::ONE, -f(speed), O]; count],
            push: vec![[O; 3]; count],
            band: 3 * (s0 * s1 + s0 + 1) + 2,
            // a bar takes all its vertices, any other block as many as its largest face has
            cap: if n[axis[1]] == 1 {
                count
            } else {
                s1 * side(axis[2])
            },
            lambda: f(young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))),
            mu: f(young / (2.0 * (1.0 + nu))),
            time: [0.0; 7],
            touching: 0,
            turned: 0,
            rest,
            tets,
            x,
            mass,
        }
    }

    fn step(&mut self, all: bool) {
        let mut last = Instant::now();
        let mut part = 0;
        let mut time = [0.0f64; 7];
        let mut lap = || {
            let now = Instant::now();
            time[part] = (now - last).as_secs_f64() * 1e3;
            part += 1;
            last = now;
        };
        let count = self.x.len();
        let (n, b) = (3 * count, self.band);
        let h = F::ONE / F::from_int(60);
        let (damp, inv_h2) = (f(0.005 * 60.0), F::from_int(3600));
        // rotations
        self.turned = 0;
        let mut rotations = Vec::with_capacity(self.tets.len());
        for t in &self.tets {
            let mut m = [[O; 3]; 3];
            for (g, &p) in t.g.iter().zip(&t.v) {
                for (row, x) in m.iter_mut().zip(&self.x[p]) {
                    for (e, g) in row.iter_mut().zip(g) {
                        *e = *e + *x * *g;
                    }
                }
            }
            let col = |c: usize| Vec3Fix::new(m[0][c], m[1][c], m[2][c]);
            let polar = Mat3Fix::from_cols(col(0), col(1), col(2))
                .polar_rotation(F::from_raw(0, 1 << 44), 64);
            rotations.push(match polar {
                Ok(r) => [
                    [r.col0.x, r.col1.x, r.col2.x],
                    [r.col0.y, r.col1.y, r.col2.y],
                    [r.col0.z, r.col1.z, r.col2.z],
                ],
                Err(_) => {
                    self.turned += 1;
                    nearest(&m)
                }
            });
        }
        lap();
        // matrix and right side: a rotated stiffness is the stiffness of the rotated gradients
        let at = |i: usize, j: usize| i * (b + 1) + (j + b - i);
        let mut a = vec![O; n * (b + 1)];
        let mut z = vec![O; n];
        let k_scale = F::ONE + damp;
        for (t, r) in self.tets.iter().zip(&rotations) {
            let g = [
                turn(r, &t.g[0]),
                turn(r, &t.g[1]),
                turn(r, &t.g[2]),
                turn(r, &t.g[3]),
            ];
            let (l, m) = (self.lambda * t.volume, self.mu * t.volume);
            let mut u = [[O; 3]; 3];
            for (g, &p) in g.iter().zip(&t.v) {
                let q = turn(r, &self.rest[p]);
                for c in 0..3 {
                    let w = damp * self.x[p][c] + q[c];
                    for d in 0..3 {
                        u[c][d] = u[c][d] + w * g[d];
                    }
                }
            }
            let trace = l * (u[0][0] + u[1][1] + u[2][2]);
            let mut s = [[O; 3]; 3];
            for c in 0..3 {
                for d in 0..3 {
                    s[c][d] = m * (u[c][d] + u[d][c]);
                }
                s[c][c] = s[c][c] + trace;
            }
            let (l, m) = (l * k_scale, m * k_scale);
            for (i, &p) in t.v.iter().enumerate() {
                let force = turn(&s, &g[i]);
                let (gl, gm) = (g[i].map(|x| x * l), g[i].map(|x| x * m));
                for c in 0..3 {
                    z[3 * p + c] = z[3 * p + c] + force[c];
                }
                for (j, &q) in t.v.iter().enumerate() {
                    if q > p {
                        continue;
                    }
                    let d = dot(&gm, &g[j]);
                    for c in 0..3 {
                        for e in 0..3 {
                            if q == p && e > c {
                                continue;
                            }
                            let mut k = gl[c] * g[j][e] + gm[e] * g[j][c];
                            if c == e {
                                k = k + d;
                            }
                            let slot = at(3 * p + c, 3 * q + e);
                            a[slot] = a[slot] + k;
                        }
                    }
                }
            }
        }
        let gravity = f(9.81);
        for p in 0..count {
            let m = self.mass[p] * inv_h2;
            for c in 0..3 {
                let d = 3 * p + c;
                let slot = at(d, d);
                a[slot] = a[slot] + m;
                z[d] = z[d] + m * (self.x[p][c] + h * self.v[p][c]);
            }
            z[3 * p + 1] = z[3 * p + 1] - gravity * self.mass[p];
        }
        lap();
        // L D L'
        let mut inverse = vec![O; n];
        let mut pivot = vec![O; n];
        for i in 0..n {
            let lo = i.saturating_sub(b);
            for j in lo..i {
                let from = lo.max(j.saturating_sub(b));
                let mut s = a[at(i, j)];
                let (ri, rj) = (at(i, from), at(j, from));
                for k in 0..j - from {
                    s = s - a[ri + k] * a[rj + k];
                }
                a[at(i, j)] = s;
            }
            let mut d = a[at(i, i)];
            for j in lo..i {
                let ld = a[at(i, j)];
                let l = ld / pivot[j];
                d = d - ld * l;
                a[at(i, j)] = l;
            }
            assert!(d > O, "a pivot of a positive matrix");
            pivot[i] = d;
            inverse[i] = F::ONE / d;
        }
        lap();
        let forward = |x: &mut [F], from: usize| {
            for i in from..n {
                let lo = i.saturating_sub(b).max(from);
                let mut s = x[i];
                let r = at(i, lo);
                for k in 0..i - lo {
                    s = s - a[r + k] * x[lo + k];
                }
                x[i] = s;
            }
        };
        let backward = |x: &mut [F]| {
            for (x, d) in x.iter_mut().zip(&inverse) {
                *x = *x * *d;
            }
            for i in (0..n).rev() {
                let lo = i.saturating_sub(b);
                let r = at(i, lo);
                let xi = x[i];
                for k in 0..i - lo {
                    x[lo + k] = x[lo + k] - a[r + k] * xi;
                }
            }
        };
        forward(&mut z, 0);
        let half = z.clone();
        backward(&mut z);
        lap();
        // the touching vertices
        // at most as many as the largest face has, the deepest first
        let mut c: Vec<usize> = (0..count)
            .filter(|&p| all || self.push[p][1] > O || z[3 * p + 1] < -F::from_raw(0, 1 << 41))
            .collect();
        c.sort_by_key(|&p| (z[3 * p + 1], p));
        c.truncate(self.cap);
        c.sort_unstable();
        self.touching = c.len();
        let nc = 3 * c.len();
        let place = |i: usize| 3 * c[i / 3] + i % 3;
        let y: Vec<Vec<F>> = (0..nc)
            .map(|i| {
                let mut e = vec![O; n];
                e[place(i)] = F::ONE;
                forward(&mut e, place(i));
                e
            })
            .collect();
        let mut w = vec![O; nc * nc];
        for p in 0..nc {
            let scaled: Vec<F> = y[p].iter().zip(&inverse).map(|(a, d)| *a * *d).collect();
            for q in 0..=p {
                let mut s = O;
                for k in place(p)..n {
                    s = s + scaled[k] * y[q][k];
                }
                w[p * nc + q] = s;
                w[q * nc + p] = s;
            }
        }
        lap();
        let mut l: Vec<F> = (0..nc).map(|i| self.push[c[i / 3]][i % 3]).collect();
        let gap: Vec<F> = (0..nc)
            .map(|i| {
                let free = z[place(i)];
                if i % 3 == 1 {
                    free
                } else {
                    free - self.x[c[i / 3]][i % 3]
                }
            })
            .collect();
        let friction = F::ONE.half();
        let inv: Vec<[F; 2]> = (0..c.len())
            .map(|i| {
                let d = |k: usize| w[(3 * i + k) * (nc + 1)];
                [F::ONE / d(1), F::ONE / d(0).max(d(2))]
            })
            .collect();
        let row = |l: &[F], j: usize| {
            let mut s = gap[j];
            for (w, l) in w[j * nc..(j + 1) * nc].iter().zip(l) {
                s = s + *w * *l;
            }
            s
        };
        for _ in 0..SWEEPS {
            for i in 0..c.len() {
                let j = 3 * i + 1;
                l[j] = (l[j] - row(&l, j) * inv[i][0]).max(O);
                let (p, q) = (
                    l[j - 1] - row(&l, j - 1) * inv[i][1],
                    l[j + 1] - row(&l, j + 1) * inv[i][1],
                );
                let limit = friction * l[j];
                let length = (p * p + q * q).sqrt();
                let share = if length <= limit {
                    F::ONE
                } else {
                    limit / length
                };
                l[j - 1] = p * share;
                l[j + 1] = q * share;
            }
        }
        lap();
        // the last solve goes on from the half solved right side
        let mut z = half;
        for (y, l) in y.iter().zip(&l) {
            for (z, y) in z.iter_mut().zip(y) {
                *z = *z + *y * *l;
            }
        }
        backward(&mut z);
        for p in &mut self.push {
            *p = [O; 3];
        }
        for (i, l) in l.iter().enumerate() {
            self.push[c[i / 3]][i % 3] = *l;
        }
        for p in 0..count {
            for c in 0..3 {
                self.v[p][c] = (z[3 * p + c] - self.x[p][c]) * F::from_int(60);
                self.x[p][c] = z[3 * p + c];
            }
        }
        lap();
        self.time = time;
    }
}

fn main() {
    for n in [
        [1usize, 1, 1],
        [2, 1, 1],
        [4, 1, 1],
        [5, 1, 1],
        [6, 1, 1],
        [7, 1, 1],
        [8, 1, 1],
        [2, 2, 1],
        [2, 2, 2],
        [3, 2, 2],
        [4, 2, 2],
    ] {
        for (young, nu, speed) in [(1e4, 0.3, 8.0), (1e5, 0.45, 3.0), (1e6, 0.45, 8.0)] {
            for all in [false, true] {
                let mut block = Block::new(n, young, nu, speed);
                let mut times: Vec<[f64; 7]> = Vec::new();
                let (mut most, mut turned, mut deepest) = (0, 0, 0.0f64);
                for _ in 0..90 {
                    block.step(all);
                    times.push(block.time);
                    most = most.max(block.touching);
                    turned += block.turned;
                    let low = block.x.iter().map(|p| p[1]).min().expect("vertices");
                    deepest = deepest.max(-low.to_f64());
                }
                let of = |g: &dyn Fn(&[f64; 7]) -> f64| {
                    let mut t: Vec<f64> = times.iter().map(g).collect();
                    t.sort_by(f64::total_cmp);
                    (t[45], t[85], t[89])
                };
                let whole = of(&|t| t.iter().sum());
                let parts: Vec<String> =
                    (0..7).map(|i| format!("{:.3}", of(&|t| t[i]).0)).collect();
                let middle: f64 =
                    block.x.iter().map(|p| p[0].to_f64()).sum::<f64>() / block.x.len() as f64;
                let top = block
                    .x
                    .iter()
                    .map(|p| p[1])
                    .max()
                    .expect("vertices")
                    .to_f64();
                println!(
                    "STEP|{n:?}|E={young}|v={speed}|full={all}|median={:.3}|p95={:.3}|max={:.3} ms|{}|touching={most}|turned={turned}|deepest={:.2e}|x={middle:.6}|top={top:.6}",
                    whole.0, whole.1, whole.2, parts.join(" "), deepest
                );
            }
        }
    }
}
