//! How far fluid particles move once a body has settled: per window of 0.5 s the largest
//! distance moved per substep over `dt`, the largest distance from the start of the window, and the
//! largest reported speed at the end. The windows from `FREE` on start with every velocity at 0.
//!
//! Author: Moroya Sakamoto

use alice_physics_core::fluid::{Fluid, FluidConfig};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use std::time::Instant;

/// Windows left alone, and windows that start from rest after them
const FREE: usize = 6;
const FROM_REST: usize = 2;

#[derive(Clone, Copy)]
struct Scene {
    name: &'static str,
    cells: [i64; 3],
    walls: bool,
    kappa: i64,
    /// horizontal acceleration to the centroid, per metre (1/s^2)
    pull: i64,
    /// substeps per second
    rate: i64,
    iterations: usize,
}

fn length(v: Vec3Fix) -> f64 {
    let (x, y, z) = (v.x.to_f64(), v.y.to_f64(), v.z.to_f64());
    (x * x + y * y + z * z).sqrt()
}

fn run(scene: Scene) {
    let s = Fix128::from_ratio(325, 10_000);
    let n = |k: i64| Fix128::from_int(k) * s;
    let h = n(2);
    let rho = Fix128::from_int(1000);
    let config = FluidConfig {
        kernel_radius: h,
        rest_spacing: s,
        particle_mass: FluidConfig::lattice_mass(rho, h, s),
        substeps: 1,
        iterations: scene.iterations,
        gravity: Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(-76, 10), Fix128::ZERO),
        surface_tension: Fix128::from_int(scene.kappa),
        ..FluidConfig::default()
    };
    let half = s.half();
    let [a, b, c] = scene.cells;
    let block = Fluid::new_block(
        Vec3Fix::new(half, half, half),
        Vec3Fix::new(n(a) - half, n(b) - half, n(c) - half),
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
    let clock = Instant::now();
    let steps = scene.rate / 2;
    for window in 0..FREE + FROM_REST {
        if window >= FREE {
            fluid.velocities.fill(Vec3Fix::ZERO);
        }
        let start = fluid.positions.clone();
        let (mut fastest, mut furthest) = (0.0_f64, 0.0_f64);
        for _ in 0..steps {
            if scene.pull != 0 {
                let mut sum = Vec3Fix::ZERO;
                for p in &fluid.positions {
                    sum = sum + *p;
                }
                let mean = sum * (Fix128::ONE / Fix128::from_int(count as i64));
                let gain = Fix128::from_int(scene.pull) * dt;
                for (v, p) in fluid.velocities.iter_mut().zip(&fluid.positions) {
                    v.x = v.x + (mean.x - p.x) * gain;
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
        let speed = fluid
            .velocities
            .iter()
            .map(|v| length(*v))
            .fold(0.0, f64::max);
        let top = fluid
            .positions
            .iter()
            .map(|p| p.y.to_f64())
            .fold(0.0, f64::max);
        println!(
            "{:<5} k {:>4} rate {:>4} it {:>2} {count:>4} {:>4.1} s {} moved/dt {fastest:.5} m/s  from start {:.4} mm  \
             velocity {speed:.5} m/s  top {top:.4} m  {:.0} s spent",
            scene.name,
            scene.kappa,
            scene.rate,
            scene.iterations,
            (window + 1) as f64 * 0.5,
            if window >= FREE { "rest" } else { "free" },
            furthest * 1000.0,
            clock.elapsed().as_secs_f64()
        );
    }
}

fn main() {
    let body = |kappa, rate, iterations| Scene {
        name: "body",
        cells: [6, 4, 6],
        walls: false,
        kappa,
        pull: 0,
        rate,
        iterations,
    };
    let tank = |rate, iterations| Scene {
        name: "tank",
        cells: [4, 8, 4],
        walls: true,
        kappa: 0,
        pull: 0,
        rate,
        iterations,
    };
    let mut scenes = vec![tank(120, 10), tank(120, 40), tank(240, 10), tank(480, 10)];
    for kappa in [0, 30, 100, 300, 1000] {
        for rate in [120, 240, 480] {
            scenes.push(body(kappa, rate, 10));
        }
    }
    // the same kappa / rate^2, and the same scene with more iterations
    for (kappa, rate, iterations) in [
        (30, 120, 40),
        (100, 120, 40),
        (300, 120, 40),
        (1000, 120, 40),
        (1000, 960, 10),
        (3300, 480, 10),
        (3300, 960, 10),
    ] {
        scenes.push(body(kappa, rate, iterations));
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|t| {
        for _ in 0..4 {
            t.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(scene) = scenes.get(i) else { break };
                run(*scene);
            });
        }
    });
}
