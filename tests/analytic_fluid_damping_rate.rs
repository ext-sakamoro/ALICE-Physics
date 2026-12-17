//! Frame damping of the fluid against its closed form `v(T) = v0 exp(-k T)`.
//!
//! Scene: two particles farther apart than the kernel radius, no gravity, no walls, so no
//! stage other than the damping changes a velocity. The loss over one second must not depend
//! on how many `step` calls or substeps that second is cut into.
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: f64 closed form exp(-k T) for the damped free block"
)]

use alice_physics_core::fluid::{Fluid, FluidConfig};
use alice_physics_core::math::{Fix128, Vec3Fix};

/// Initial speeds (m/s), exact in Fix128
const V0: [i64; 2] = [1, -3];

/// Speeds after one second cut into `hz` steps of `substeps` each
fn after_one_second(hz: i64, substeps: usize) -> [f64; 2] {
    let config = FluidConfig {
        substeps,
        gravity: Vec3Fix::ZERO,
        ..FluidConfig::default()
    };
    // 10 m apart: 50 kernel radii, and they move apart (1 and -3 m/s along +x / -x)
    let mut fluid = Fluid::new(vec![Vec3Fix::from_int(10, 0, 0), Vec3Fix::ZERO], config);
    for (v, v0) in fluid.velocities.iter_mut().zip(V0) {
        *v = Vec3Fix::from_int(v0, 0, 0);
    }
    for _ in 0..hz {
        fluid.step(Fix128::from_ratio(1, hz));
    }
    [0, 1].map(|i| fluid.velocities[i].x.to_f64())
}

/// oracle: the retention over one second is the same at 60 and 120 Hz and for 1 and 4 substeps
#[test]
fn the_loss_over_a_second_does_not_depend_on_the_step_rate() {
    let base = after_one_second(60, 1);
    let mut compared = 0;
    for (hz, substeps) in [(60, 4), (120, 1), (120, 4)] {
        let got = after_one_second(hz, substeps);
        for (i, v0) in V0.iter().enumerate() {
            let (a, b) = (base[i] / *v0 as f64, got[i] / *v0 as f64);
            println!("{hz} Hz, {substeps} substeps, particle {i}: retention {b:.9} (60 Hz: {a:.9})");
            assert!(
                (a - b).abs() < 1e-12,
                "retention over 1 s: {a} at 60 Hz, {b} at {hz} Hz with {substeps} substeps"
            );
            compared += 1;
        }
    }
    assert_eq!(compared, 6);
}
