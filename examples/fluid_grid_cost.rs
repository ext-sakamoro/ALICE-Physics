//! Steps one block of fluid and prints a digest: the cost of a step is read from outside.
//! `fluid_grid_cost <particles> <spacing in tenths of the rest spacing> <iterations> <periodic axes>
//! <cohesion 0 or 1> <vorticity 0 or 1> <steps>`

use alice_physics_core::fluid::{Fluid, FluidConfig, PeriodicAxis};
use alice_physics_core::math::{Fix128, Vec3Fix};

fn main() {
    let a: Vec<i64> = std::env::args()
        .skip(1)
        .map(|v| v.parse().expect("a whole number"))
        .collect();
    let [count, wide, iterations, axes, cohesion, vorticity, steps] = a[..] else {
        panic!("seven numbers")
    };
    let s = Fix128::from_ratio(53, 1000);
    let h = s + s;
    let rho = Fix128::from_int(1000);
    let mut config = FluidConfig {
        kernel_radius: h,
        rest_spacing: s,
        particle_mass: FluidConfig::lattice_mass(rho, h, s),
        substeps: 1,
        iterations: usize::try_from(iterations).expect("not negative"),
        viscosity: Fix128::ONE,
        vorticity_strength: Fix128::from_int(vorticity),
        surface_tension: Fix128::from_int(cohesion),
        gravity: Vec3Fix::ZERO,
        ..FluidConfig::default()
    };
    let mut side = 1;
    while side * side * side < count {
        side += 1;
    }
    let gap = s * Fix128::from_ratio(wide, 10);
    // the block fills the range of each periodic axis
    let half = gap * Fix128::from_ratio(side, 2);
    for slot in config
        .periodic
        .iter_mut()
        .take(usize::try_from(axes).expect("not negative"))
    {
        *slot = PeriodicAxis::new(-half, half);
    }
    let places: Vec<Vec3Fix> = (0..count)
        .map(|i| {
            let at = |k: i64| gap * Fix128::from_ratio(2 * k + 1 - side, 2);
            Vec3Fix::new(at(i % side), at(i / side % side), at(i / side / side))
        })
        .collect();
    let mut fluid = Fluid::new(places, config);
    // a turning block, so that the viscosity has something to do
    for (v, p) in fluid.velocities.iter_mut().zip(&fluid.positions) {
        *v = Vec3Fix::new(-p.z, Fix128::ZERO, p.x);
    }
    let dt = Fix128::from_ratio(1, 60);
    for _ in 0..steps {
        fluid.step(dt).expect("no solid here");
    }
    let digest = fluid
        .positions
        .iter()
        .chain(&fluid.velocities)
        .fold(0_u64, |d, p| {
            [p.x, p.y, p.z].iter().fold(d, |d, c| {
                (d ^ c.lo ^ (c.hi as u64).rotate_left(32)).wrapping_mul(0x0000_0100_0000_01B3)
            })
        });
    println!("DIGEST {digest:016x}");
}
