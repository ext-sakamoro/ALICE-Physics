//! Time of one lattice step for flat waves (nz = 1), by size, glass and absorber.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::too_many_lines,
    reason = "a timing run"
)]

use std::time::Instant;

use alice_physics_core::maxwell_fdtd::{Absorber, Component, Material, MaterialMap, YeeGrid};
use alice_physics_core::Fix128;

const DEPTH: usize = 10;

fn half() -> Fix128 {
    Fix128::from_ratio(1, 2)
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
                let metal = Material {
                    sigma: Fix128::from_int(1000),
                    ..Material::VACUUM
                };
                map.fill([n / 2 - 4, DEPTH + 1, 0], [n / 2 - 2, n / 2, 1], metal);
                g = g.with_materials(&map).expect("glass outside the absorber");
            }
            let (ci, cj) = (n / 4, n / 2);
            let mut tg = Vec::new();
            for t in 0..steps {
                // the shape of the drive doesn't matter for the time, its bits do for the check
                let phase = i64::from(t % 20) - 10;
                let j = Fix128::from_ratio(phase * (10 - phase.abs()), 25);
                let t0 = Instant::now();
                g.set_current(Component::Ez, ci, cj, 0, j);
                g.step();
                tg.push(t0.elapsed().as_secs_f64() * 1e9 / (n * n) as f64);
            }
            let mut sum = Fix128::ZERO;
            let mut lit = 0;
            for i in 0..=n {
                for k in 0..=n {
                    let v = g.get(Component::Ez, i, k, 0);
                    sum = sum + v.abs();
                    lit += usize::from(!v.is_zero());
                }
            }
            assert!(lit > n * n / 2, "the wave reached {lit} nodes only");
            let (a, b) = median(tg);
            println!(
                "COST|n={n}|glass={glass}|open={open}|grid_ns_per_cell median={a:.1} p95={b:.1}|bits hi={} lo={} lit={lit}",
                sum.hi, sum.lo
            );
        }
    }
}
