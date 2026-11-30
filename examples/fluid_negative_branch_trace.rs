//! The stretched block of tests/analytic_fluid_pbf_density.rs under a relaxation and
//! iteration count from the command line: at chosen frames, the surface weights
//! `w_i = max(0, 1 - g_i / g_cut)^2` (recomputed here from the positions, as the solver does
//! at the start of a substep) and, iteration by iteration, the constraint `C = rho / rho_0 - 1`
//! of the first substep (a copy of the state stepped with 1..=k+1 iterations, one substep of
//! dt / 2; the densities of a step are those of its last iteration).
use alice_physics_core::fluid::{Fluid, FluidConfig};
use alice_physics_core::math::{Fix128, Vec3Fix};

fn weights(p: &[Vec3Fix], c: &FluidConfig) -> Vec<f64> {
    let h = c.kernel_radius.to_f64();
    let vol = c.particle_mass.to_f64() / c.rest_density.to_f64();
    let cut = c.surface_gradient_cutoff.to_f64();
    let k = 45.0 / (std::f64::consts::PI * h.powi(6));
    let q: Vec<[f64; 3]> = p.iter().map(|v| [v.x.to_f64(), v.y.to_f64(), v.z.to_f64()]).collect();
    q.iter()
        .enumerate()
        .map(|(i, a)| {
            let mut g = [0.0; 3];
            for (j, b) in q.iter().enumerate() {
                let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                if j == i || r == 0.0 || r >= h {
                    continue;
                }
                let s = -k * (h - r) * (h - r) * vol / r;
                (0..3).for_each(|a| g[a] += d[a] * s);
            }
            let w = 1.0 - (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt() * h / cut;
            if w <= 0.0 { 0.0 } else { w * w }
        })
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let omega: f64 = a.get(1).map_or(0.75, |x| x.parse().unwrap());
    let iters: usize = a.get(2).map_or(10, |x| x.parse().unwrap());
    let config = FluidConfig {
        gravity: Vec3Fix::ZERO,
        relaxation: Fix128::from_f64(omega),
        iterations: iters,
        ..FluidConfig::default()
    };
    let s = config.rest_spacing * Fix128::from_ratio(115, 100);
    let e = Fix128::from_int(4) * s;
    let mut fluid = Fluid::new_block(Vec3Fix::ZERO, Vec3Fix::new(e, e, e), s, config);
    let dt = Fix128::from_ratio(1, 60);
    println!("omega {omega} iterations {iters}");
    for f in 0..=60 {
        if [0, 1, 2, 3, 5, 10, 20, 60].contains(&f) {
            let w = weights(&fluid.positions, &config);
            let zero = w.iter().filter(|x| **x == 0.0).count();
            let full = w.iter().filter(|x| **x > 0.5).count();
            let mean = w.iter().sum::<f64>() / w.len() as f64;
            let vmax = fluid.velocities.iter().map(|v| v.length().to_f64()).fold(0.0, f64::max);
            println!("frame {f} vmax {vmax:.3} w: zero {zero} >0.5 {full} mean {mean:.3} (n {})", w.len());
            let mut line = String::from("  C per iteration (mean C<0 | n C<0 | max |C|):");
            for j in 1..=iters + 1 {
                let mut c = FluidConfig { iterations: j, substeps: 1, ..config };
                c.substeps = 1;
                let mut g = Fluid::new(fluid.positions.clone(), c);
                g.velocities = fluid.velocities.clone();
                g.step(dt / Fix128::from_int(2));
                let cs: Vec<f64> = g.densities.iter().map(|d| d.to_f64() / c.rest_density.to_f64() - 1.0).collect();
                let neg: Vec<f64> = cs.iter().copied().filter(|x| *x < 0.0).collect();
                let m = neg.iter().sum::<f64>() / neg.len().max(1) as f64;
                let mx = cs.iter().map(|x| x.abs()).fold(0.0, f64::max);
                line += &format!(" [{j}] {m:.4}|{}|{mx:.3}", neg.len());
            }
            println!("{line}");
        }
        fluid.step(dt);
    }
}
