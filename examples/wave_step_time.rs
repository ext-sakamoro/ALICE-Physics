//! Time of one lattice step for flat waves (nz = 1), by size, glass and absorber.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::too_many_lines,
    reason = "a timing run"
)]

use std::hint::black_box;
use std::time::Instant;

use alice_physics_core::maxwell_fdtd::{
    loss_coefficients, Absorber, Component, Material, MaterialMap, YeeGrid,
};
use alice_physics_core::Fix128;

const DEPTH: usize = 10;

fn half() -> Fix128 {
    Fix128::from_ratio(1, 2)
}

/// The same law for `Ez`, `Hx`, `Hy` only, row by row.
struct Flat {
    nx: usize,
    ny: usize,
    ez: Vec<Fix128>,
    ezx: Vec<Fix128>,
    ezy: Vec<Fix128>,
    hx: Vec<Fix128>,
    hy: Vec<Fix128>,
    /// `(ca, cb, lossy)` along each axis at `E` and at `H` places
    ex: Vec<(Fix128, Fix128, bool)>,
    ey: Vec<(Fix128, Fix128, bool)>,
    mx: Vec<(Fix128, Fix128, bool)>,
    my: Vec<(Fix128, Fix128, bool)>,
    /// `C_b` of a node where it isn't `S`
    glass: Vec<Option<Fix128>>,
}

impl Flat {
    fn new(nx: usize, ny: usize, open: bool, sigma: Fix128, grid: &YeeGrid) -> Self {
        let s = half();
        let nodes = (nx + 1) * (ny + 1);
        let axis = |n: usize, twice_first: i64, count: usize| -> Vec<(Fix128, Fix128, bool)> {
            (0..count)
                .map(|c| {
                    let c2 = 2 * c as i64 + twice_first;
                    let d2 = 2 * DEPTH as i64;
                    let into = (d2 - c2).max(c2 - (2 * n as i64 - d2));
                    let g = if open && into > 0 {
                        let t = Fix128::from_ratio(into.min(d2), d2);
                        sigma * t * t * t
                    } else {
                        Fix128::ZERO
                    };
                    let (ca, cb) = loss_coefficients(g, s);
                    (ca, cb, !g.is_zero())
                })
                .collect()
        };
        let glass = (0..nodes)
            .map(|at| {
                let m = grid.effective_material(Component::Ez, at / (ny + 1), at % (ny + 1), 0);
                (m.eps_r != Fix128::ONE).then(|| s / m.eps_r)
            })
            .collect();
        Self {
            nx,
            ny,
            ez: vec![Fix128::ZERO; nodes],
            ezx: vec![Fix128::ZERO; nodes],
            ezy: vec![Fix128::ZERO; nodes],
            hx: vec![Fix128::ZERO; (nx + 1) * ny],
            hy: vec![Fix128::ZERO; nx * (ny + 1)],
            ex: axis(nx, 0, nx + 1),
            ey: axis(ny, 0, ny + 1),
            mx: axis(nx, 1, nx),
            my: axis(ny, 1, ny),
            glass,
        }
    }

    fn step(&mut self, source: usize, j: Fix128) {
        let s = half();
        let w = self.ny + 1;
        for (hx, ez) in self
            .hx
            .chunks_exact_mut(self.ny)
            .zip(self.ez.chunks_exact(w))
        {
            for ((h, e), &(ca, cb, lossy)) in hx.iter_mut().zip(ez.windows(2)).zip(&self.my) {
                let a = e[1] - e[0];
                *h = if lossy { ca * *h - cb * a } else { *h - s * a };
            }
        }
        for (i, (hy, two)) in self
            .hy
            .chunks_exact_mut(w)
            .zip(self.ez.windows(2 * w).step_by(w))
            .enumerate()
        {
            let (ca, cb, lossy) = self.mx[i];
            let (e0, e1) = two.split_at(w);
            for ((h, e0), e1) in hy.iter_mut().zip(e0).zip(e1) {
                let b = *e1 - *e0;
                *h = if lossy {
                    ca * *h + cb * b
                } else {
                    *h - s * (Fix128::ZERO - b)
                };
            }
        }
        for i in 1..self.nx {
            let (cxa, cxb, lossy_x) = self.ex[i];
            let (h0, h1) = (&self.hy[(i - 1) * w..i * w], &self.hy[i * w..(i + 1) * w]);
            let hx = &self.hx[i * self.ny..(i + 1) * self.ny];
            for j in 1..self.ny {
                let at = i * w + j;
                let a = h1[j] - h0[j];
                let b = hx[j] - hx[j - 1];
                let (cya, cyb, lossy_y) = self.ey[j];
                if lossy_x || lossy_y {
                    self.ezx[at] = cxa * self.ezx[at] + cxb * a;
                    self.ezy[at] = cya * self.ezy[at] - cyb * b;
                    self.ez[at] = self.ezx[at] + self.ezy[at];
                } else {
                    let c = self.glass[at].unwrap_or(s);
                    self.ez[at] = self.ez[at] + c * (a - b);
                }
            }
        }
        let c = self.glass[source].unwrap_or(s);
        self.ez[source] = self.ez[source] - c * j;
    }
}

fn median(mut v: Vec<f64>) -> (f64, f64) {
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2], v[v.len() * 95 / 100])
}

fn main() {
    let steps = 240;
    let sigma = Fix128::from_ratio(2303, 1000);
    for n in [64_usize, 128] {
        for (glass, open) in [(false, false), (false, true), (true, false), (true, true)] {
            let absorber = if open {
                Absorber::GradedPml {
                    depth: [DEPTH, DEPTH, 0],
                    sigma_max: sigma,
                }
            } else {
                Absorber::None
            };
            let mut g = YeeGrid::new_with_absorber(n, n, 1, half(), absorber);
            if glass {
                let mut map = MaterialMap::vacuum(n, n, 1);
                let m = Material {
                    eps_r: Fix128::from_ratio(9, 4),
                    ..Material::VACUUM
                };
                map.fill([n / 2, DEPTH + 1, 0], [n - DEPTH - 1, n - DEPTH - 1, 1], m);
                g = g.with_materials(&map).expect("glass outside the absorber");
            }
            let mut flat = Flat::new(n, n, open, sigma, &g);
            let (ci, cj) = (n / 4, n / 2);
            let at = ci * (n + 1) + cj;
            let (mut tg, mut tf) = (Vec::new(), Vec::new());
            for t in 0..steps {
                // the shape of the drive doesn't matter for the time, its bits do for the check
                let phase = i64::from(t % 20) - 10;
                let j = Fix128::from_ratio(phase * (10 - phase.abs()), 25);
                let t0 = Instant::now();
                g.set_current(Component::Ez, ci, cj, 0, j);
                g.step();
                tg.push(t0.elapsed().as_secs_f64() * 1e9 / (n * n) as f64);
                let t0 = Instant::now();
                flat.step(black_box(at), black_box(j));
                tf.push(t0.elapsed().as_secs_f64() * 1e9 / (n * n) as f64);
            }
            let mut sum = Fix128::ZERO;
            let mut lit = 0;
            for i in 0..=n {
                for k in 0..=n {
                    let v = g.get(Component::Ez, i, k, 0);
                    assert!(
                        v == flat.ez[i * (n + 1) + k],
                        "the flat loop left the law at {i} {k}"
                    );
                    sum = sum + v.abs();
                    lit += usize::from(!v.is_zero());
                }
            }
            assert!(lit > n * n / 2, "the wave reached {lit} nodes only");
            let ((a, b), (c, d)) = (median(tg), median(tf));
            println!(
                "COST|n={n}|glass={glass}|open={open}|grid_ns_per_cell median={a:.1} p95={b:.1}|flat_ns_per_cell median={c:.1} p95={d:.1}|bits hi={} lo={} lit={lit}",
                sum.hi, sum.lo
            );
        }
    }
}
