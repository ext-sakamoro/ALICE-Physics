//! The stretched block of tests/analytic_fluid_pbf_density.rs (5^3 particles, lattice 15 %
//! wider than the rest spacing, no gravity) under a relaxation, schedule and iteration count
//! from the command line. Prints, per frame for frames 0-30: the largest speed, the kinetic
//! energy, and the error of the densest quarter, against two numbers: the single-projection
//! speed bound `1/2 m sum |x_rest - x_0|^2 / dt_sub^2` (every particle moved onto the rest
//! lattice within one substep; an upper bound on what one projection can give, not an energy
//! budget) and the energy the cohesion potential releases from the frame-0 shape to the rest
//! shape (the only energy term in the model; the density constraint has none). For an
//! interior particle (the centre, and one next to it) it prints, at frames 0-2, the inputs of
//! the surface weight: neighbours within h, nearest distance / s, `g = h |sum (m/rho_0) grad W|`
//! and `w`; and the block extent. Densest-quarter C per iteration of the first substep is
//! printed at frames 0, 1, 2 (a copy stepped with 1..=k+1 iterations, one substep of dt/2).
use alice_physics_core::fluid::{Fluid, FluidConfig, RelaxationSchedule};
use alice_physics_core::math::{Fix128, Vec3Fix};

fn p3(v: &Vec3Fix) -> [f64; 3] {
    [v.x.to_f64(), v.y.to_f64(), v.z.to_f64()]
}

fn weight_inputs(q: &[[f64; 3]], i: usize, c: &FluidConfig) -> (usize, f64, f64, f64) {
    let h = c.kernel_radius.to_f64();
    let vol = c.particle_mass.to_f64() / c.rest_density.to_f64();
    let k = 45.0 / (std::f64::consts::PI * h.powi(6));
    let (mut n, mut near, mut g) = (0, f64::MAX, [0.0; 3]);
    for (j, b) in q.iter().enumerate() {
        let d = [q[i][0] - b[0], q[i][1] - b[1], q[i][2] - b[2]];
        let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if j == i || r == 0.0 || r >= h {
            continue;
        }
        n += 1;
        near = near.min(r);
        let s = -k * (h - r) * (h - r) * vol / r;
        (0..3).for_each(|a| g[a] += d[a] * s);
    }
    let gm = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt() * h;
    let w = (1.0 - gm / c.surface_gradient_cutoff.to_f64()).max(0.0);
    (n, near, gm, w * w)
}

/// The pairwise potential of the cohesion term (`apply_surface_tension`: per particle
/// `dv_i = kappa dt (m/rho_0) sum_j (x_j - x_i)/r W(r)`, so the force on i is `-dU/dx_i` with
/// `U(r) = -m kappa (m/rho_0) int_r^h W`), summed over pairs within h
fn cohesion_energy(q: &[[f64; 3]], c: &FluidConfig) -> f64 {
    let h = c.kernel_radius.to_f64();
    let m = c.particle_mass.to_f64();
    let vol = m / c.rest_density.to_f64();
    let kappa = c.surface_tension.to_f64();
    let k = 315.0 / (64.0 * std::f64::consts::PI * h.powi(9));
    let f = |s: f64| h.powi(6) * s - h.powi(4) * s.powi(3) + 0.6 * h * h * s.powi(5) - s.powi(7) / 7.0;
    let mut e = 0.0;
    for i in 0..q.len() {
        for j in i + 1..q.len() {
            let r = (0..3).map(|a| (q[i][a] - q[j][a]).powi(2)).sum::<f64>().sqrt();
            if r < h {
                e -= m * kappa * vol * k * (f(h) - f(r));
            }
        }
    }
    e
}

fn quarter_err(d: &[Fix128], rho0: f64) -> f64 {
    let mut d: Vec<f64> = d.iter().map(|x| x.to_f64()).collect();
    d.sort_by(f64::total_cmp);
    let i = &d[3 * d.len() / 4..];
    i.iter().map(|x| (x / rho0 - 1.0).abs()).sum::<f64>() / i.len() as f64
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let omega: f64 = a.get(1).map_or(0.75, |x| x.parse().unwrap());
    let sched = match a.get(2).map(String::as_str).unwrap_or("const") {
        "last" => RelaxationSchedule::FullLast,
        _ => RelaxationSchedule::Constant,
    };
    let iters: usize = a.get(3).map_or(10, |x| x.parse().unwrap());
    let config = FluidConfig {
        gravity: Vec3Fix::ZERO,
        relaxation: Fix128::from_f64(omega),
        relaxation_schedule: sched,
        iterations: iters,
        ..FluidConfig::default()
    };
    let s0 = config.rest_spacing.to_f64();
    let s = config.rest_spacing * Fix128::from_ratio(115, 100);
    let e = Fix128::from_int(4) * s;
    let mut fluid = Fluid::new_block(Vec3Fix::ZERO, Vec3Fix::new(e, e, e), s, config);
    let rho0 = config.rest_density.to_f64();
    let m = config.particle_mass.to_f64();
    let q0: Vec<[f64; 3]> = fluid.positions.iter().map(p3).collect();
    let c0 = 2.0 * s.to_f64();
    let dt = Fix128::from_ratio(1, 60);
    let dts = 1.0 / 60.0 / config.substeps as f64;
    let bound: f64 = q0
        .iter()
        .map(|p| {
            let d2: f64 = (0..3).map(|a| ((p[a] - c0) * (1.0 - 1.0 / 1.15)).powi(2)).sum();
            0.5 * m * d2 / (dts * dts)
        })
        .sum();
    let rest: Vec<[f64; 3]> = q0
        .iter()
        .map(|p| [c0 + (p[0] - c0) / 1.15, c0 + (p[1] - c0) / 1.15, c0 + (p[2] - c0) / 1.15])
        .collect();
    let e0 = cohesion_energy(&q0, &config);
    let released = e0 - cohesion_energy(&rest, &config);
    let centre = q0.iter().position(|p| (0..3).all(|a| (p[a] - c0).abs() < 1e-9)).unwrap();
    let side = q0
        .iter()
        .position(|p| (p[0] - c0 - s.to_f64()).abs() < 1e-9 && (p[1] - c0).abs() < 1e-9 && (p[2] - c0).abs() < 1e-9)
        .unwrap();
    println!("omega {omega} {sched:?} iterations {iters}; m {m:.4} kg, kappa {}", config.surface_tension.to_f64());
    println!("single-projection speed bound (rest lattice in one substep, as KE) {bound:.4} J; cohesion energy released frame-0 -> rest {released:.6} J");
    for f in 0..=30 {
        let q: Vec<[f64; 3]> = fluid.positions.iter().map(p3).collect();
        let ke: f64 = fluid.velocities.iter().map(|v| 0.5 * m * v.length_squared().to_f64()).sum();
        let vmax = fluid.velocities.iter().map(|v| v.length().to_f64()).fold(0.0, f64::max);
        let ec = cohesion_energy(&q, &config);
        println!("frame {f:2} vmax {vmax:.3} KE {ke:.6} J ({:.3} x projection bound, {:.1} x cohesion release) cohesion E - E0 {:.6} J quarter err {:.4}",
            ke / bound, ke / released, ec - e0, quarter_err(&fluid.densities, rho0));
        if f <= 2 {
            let lo: Vec<f64> = (0..3).map(|a| q.iter().map(|p| p[a]).fold(f64::MAX, f64::min)).collect();
            let hi: Vec<f64> = (0..3).map(|a| q.iter().map(|p| p[a]).fold(f64::MIN, f64::max)).collect();
            println!("  extent / s: {:.3} {:.3} {:.3}", (hi[0] - lo[0]) / s0, (hi[1] - lo[1]) / s0, (hi[2] - lo[2]) / s0);
            for (name, i) in [("centre", centre), ("side", side)] {
                let (n, near, g, w) = weight_inputs(&q, i, &config);
                println!("  {name}: neighbours {n}, nearest / s {:.3}, g {g:.4} (cut {}), w {w:.4}, rho/rho0 {:.4}",
                    near / s0, config.surface_gradient_cutoff.to_f64(), fluid.densities[i].to_f64() / rho0);
            }
            let mut line = String::from("  quarter C per iteration:");
            for j in 1..=iters + 1 {
                let c = FluidConfig { iterations: j, substeps: 1, ..config };
                let mut g = Fluid::new(fluid.positions.clone(), c);
                g.velocities = fluid.velocities.clone();
                g.step(dt / Fix128::from_int(config.substeps as i64));
                line += &format!(" [{j}] {:.4}", quarter_err(&g.densities, rho0));
            }
            println!("{line}");
        }
        fluid.step(dt);
    }
}
