//! Interior density error of the stretched block (tests/analytic_fluid_pbf_density.rs) every
//! 30 frames, for a relaxation, schedule and iteration count given on the command line.
use alice_physics_core::fluid::{Fluid, FluidConfig, RelaxationSchedule};
use alice_physics_core::math::{Fix128, Vec3Fix};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let omega: f64 = a.get(1).map_or(0.75, |x| x.parse().unwrap());
    let sched = match a.get(2).map(String::as_str).unwrap_or("const") {
        "const" => RelaxationSchedule::Constant,
        "first" => RelaxationSchedule::FullFirst,
        "last" => RelaxationSchedule::FullLast,
        c => {
            let p: Vec<&str> = c.split(':').collect();
            RelaxationSchedule::Chebyshev {
                spectral_radius: Fix128::from_f64(p[1].parse().unwrap()),
                delay: p[2].parse().unwrap(),
            }
        }
    };
    let iters: usize = a.get(3).map_or(10, |x| x.parse().unwrap());
    let config = FluidConfig {
        gravity: Vec3Fix::ZERO,
        relaxation: Fix128::from_f64(omega),
        relaxation_schedule: sched,
        iterations: iters,
        ..FluidConfig::default()
    };
    let s = config.rest_spacing * Fix128::from_ratio(115, 100);
    let e = Fix128::from_int(4) * s;
    let mut fluid = Fluid::new_block(Vec3Fix::ZERO, Vec3Fix::new(e, e, e), s, config);
    let rho0 = config.rest_density.to_f64();
    println!("omega {omega} schedule {sched:?} iterations {iters}");
    for f in 1..=300 {
        fluid.step(Fix128::from_ratio(1, 60));
        if f % 30 == 0 {
            let mut d: Vec<f64> = fluid.densities.iter().map(|d| d.to_f64()).collect();
            d.sort_by(f64::total_cmp);
            let i = &d[3 * d.len() / 4..];
            let err = i.iter().map(|x| (x / rho0 - 1.0).abs()).sum::<f64>() / i.len() as f64;
            let vmax = fluid.velocities.iter().map(|v| v.length().to_f64()).fold(0.0, f64::max);
            println!("frame {f:3} interior err {err:.4} vmax {vmax:.4}");
        }
    }
}
