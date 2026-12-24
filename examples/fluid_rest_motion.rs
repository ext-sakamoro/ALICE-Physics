//! How far fluid particles move once a body has settled: per window of 0.5 s the largest
//! distance moved per step over `dt`, the largest distance from the start of the window and the
//! largest reported speed at the end. The last windows start with every velocity at 0.
//!
//! Author: Moroya Sakamoto

use alice_physics_core::fluid::{Fluid, FluidConfig};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[derive(Clone, Copy)]
struct Scene {
    name: &'static str,
    /// lattice cells, x y z
    cells: [i64; 3],
    /// spacing in units of 0.1 mm
    spacing: i64,
    walls: bool,
    /// cohesion in units of 0.01 m/s^2
    kappa: i64,
    /// viscosity in tenths
    viscosity: i64,
    /// acceleration to the centroid per metre (1/s^2); 55 % of it in the vertical
    pull: i64,
    /// steps per second
    rate: i64,
    substeps: usize,
    iterations: usize,
    /// windows left alone, and windows that start from rest after them
    windows: [usize; 2],
}

fn length(v: Vec3Fix) -> f64 {
    let (x, y, z) = (v.x.to_f64(), v.y.to_f64(), v.z.to_f64());
    (x * x + y * y + z * z).sqrt()
}

fn run(scene: Scene) {
    let s = Fix128::from_ratio(scene.spacing, 10_000);
    let n = |k: i64| Fix128::from_int(k) * s;
    let h = n(2);
    let rho = Fix128::from_int(1000);
    let config = FluidConfig {
        kernel_radius: h,
        rest_spacing: s,
        particle_mass: FluidConfig::lattice_mass(rho, h, s),
        substeps: scene.substeps,
        iterations: scene.iterations,
        viscosity: Fix128::from_ratio(scene.viscosity, 10),
        gravity: Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(-76, 10), Fix128::ZERO),
        surface_tension: Fix128::from_ratio(scene.kappa, 100),
        ..FluidConfig::default()
    };
    let half = s.half();
    let [a, b, c] = scene.cells;
    let block = Fluid::new_block(
        Vec3Fix::new(half, half, half),
        // a quarter of a spacing beyond the last row, so that no row is lost to rounding
        Vec3Fix::new(n(a) - half.half(), n(b) - half.half(), n(c) - half.half()),
        s,
        config,
    );
    let floor = SdfCollider::new_static(
        Box::new(ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0))),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a field without walls");
    let far = n(24);
    let mut fluid = block
        .with_sdf_body(
            floor,
            Vec3Fix::new(-far, -n(3), -far),
            Vec3Fix::new(far + n(a), n(4), far + n(c)),
        )
        .expect("the field has no walls");
    if scene.walls {
        fluid = fluid
            .with_tank(Vec3Fix::ZERO, Vec3Fix::new(n(a), n(4 * b), n(c)))
            .expect("the tank has a volume");
    }
    let dt = Fix128::from_ratio(1, scene.rate);
    let count = fluid.particle_count();
    assert_eq!(count as i64, a * b * c, "the whole lattice is laid");
    let clock = Instant::now();
    let [free, from_rest] = scene.windows;
    for window in 0..free + from_rest {
        if window >= free {
            fluid.velocities.fill(Vec3Fix::ZERO);
        }
        let start = fluid.positions.clone();
        let (mut fastest, mut furthest) = (0.0_f64, 0.0_f64);
        for _ in 0..scene.rate / 2 {
            if scene.pull != 0 {
                let mut sum = Vec3Fix::ZERO;
                for p in &fluid.positions {
                    sum = sum + *p;
                }
                let mean = sum * (Fix128::ONE / Fix128::from_int(count as i64));
                let gain = Fix128::from_int(scene.pull) * dt;
                let upright = gain * Fix128::from_ratio(55, 100);
                for (v, p) in fluid.velocities.iter_mut().zip(&fluid.positions) {
                    v.x = v.x + (mean.x - p.x) * gain;
                    v.y = v.y + (mean.y - p.y) * upright;
                    v.z = v.z + (mean.z - p.z) * gain;
                }
            }
            let before = fluid.positions.clone();
            fluid.step(dt).expect("the solid has no walls");
            for ((p, q), o) in fluid.positions.iter().zip(&before).zip(&start) {
                fastest = fastest.max(length(*p - *q) * scene.rate as f64);
                furthest = furthest.max(length(*p - *o));
            }
        }
        let largest =
            |f: &dyn Fn(&Vec3Fix) -> f64, v: &[Vec3Fix]| v.iter().map(f).fold(0.0, f64::max);
        println!(
            "ROW {} n {count} kappa {} visc {} rate {} sub {} it {} t {} {} u {fastest:.5} \
             drift_mm {:.4} vel {:.5} top {:.4} spent {:.0}",
            scene.name,
            scene.kappa as f64 / 100.0,
            scene.viscosity as f64 / 10.0,
            scene.rate,
            scene.substeps,
            scene.iterations,
            (window + 1) as f64 * 0.5,
            if window >= free { "rest" } else { "free" },
            furthest * 1000.0,
            largest(&|v| length(*v), &fluid.velocities),
            largest(&|p| p.y.to_f64(), &fluid.positions),
            clock.elapsed().as_secs_f64()
        );
    }
}

fn scenes() -> Vec<Scene> {
    let pulled = |cells, spacing, iterations, substeps| Scene {
        name: "pull",
        cells,
        spacing,
        walls: false,
        kappa: 0,
        viscosity: 3,
        pull: 58,
        rate: 60,
        substeps,
        iterations,
        windows: [34, 6],
    };
    let sizes = [([14, 7, 11], 325), ([10, 5, 10], 420), ([10, 5, 5], 530)];
    let mut out = Vec::new();
    for (cells, spacing) in sizes {
        for iterations in [2, 4] {
            for substeps in [1, 2] {
                out.push(pulled(cells, spacing, iterations, substeps));
            }
        }
        let base = pulled(cells, spacing, 2, 2);
        out.push(Scene { kappa: 1, ..base });
        out.push(Scene {
            viscosity: 6,
            ..base
        });
        out.push(pulled(cells, spacing, 10, 2));
    }
    let tank = |rate, iterations| Scene {
        name: "tank",
        cells: [4, 8, 4],
        walls: true,
        pull: 0,
        rate,
        ..pulled([4, 8, 4], 325, iterations, 1)
    };
    out.extend([tank(120, 10), tank(120, 40), tank(240, 10), tank(480, 10)]);
    let body = |kappa: i64, rate, iterations| Scene {
        name: "body",
        kappa: kappa * 100,
        pull: 0,
        rate,
        windows: [6, 2],
        ..pulled([6, 4, 6], 325, iterations, 1)
    };
    for kappa in [30, 100, 300, 1000] {
        for rate in [120, 240, 480] {
            out.push(body(kappa, rate, 10));
        }
        out.push(body(kappa, 120, 40));
    }
    out.extend([
        body(1000, 960, 10),
        body(3300, 480, 10),
        body(3300, 960, 10),
    ]);
    out
}

fn main() {
    let scenes = scenes();
    println!("scenes {}", scenes.len());
    let next = AtomicUsize::new(0);
    std::thread::scope(|t| {
        for _ in 0..4 {
            t.spawn(|| {
                while let Some(scene) = scenes.get(next.fetch_add(1, Ordering::Relaxed)) {
                    run(*scene);
                }
            });
        }
    });
}
