//! Friction between the PBF fluid and a solid (`Fluid::set_body_friction`).
//!
//! First a single particle sliding on level ground, against the closed form
//! `v^2 / (2 mu g)`. Then a block of fluid several layers high on slopes of 0.6, 3 and 10
//! degrees with `mu` = 0.5, well above the tangent of each slope: friction holds the layer the
//! solid pushes on, and what lies above flows over it, because a liquid has no yield stress.
//! For each slope, two spacings and two step widths, it prints the mean downhill speed of the
//! particles within one spacing of the ground and of those above, both over the last second.
//!
//! ```bash
//! cargo run --release --example fluid_friction_slope --features std
//! ```
//!
//! Author: Moroya Sakamoto

use alice_physics_core::fluid::{Fluid, FluidConfig, FrictionCoefficient};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};

const G: f64 = 9.81;
const MU: f64 = 0.5;

fn fix(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

/// The solid below the plane through the origin, tilted by `angle` (rad) about z
fn slope(angle: f64) -> SdfCollider {
    let (nx, ny) = (-(angle.sin() as f32), angle.cos() as f32);
    SdfCollider::new_static(
        Box::new(ClosureSdf::new(
            move |x, y, _| nx * x + ny * y,
            move |_, _, _| (nx, ny, 0.0),
        )),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a field without walls")
}

fn on_slope(points: Vec<Vec3Fix>, config: FluidConfig, angle: f64) -> Fluid {
    let far = |x: f64| Vec3Fix::new(fix(x), fix(x), fix(x));
    let mut fluid = Fluid::new(points, config)
        .with_sdf_body(slope(angle), far(-1.5), far(1.5))
        .expect("the field has no walls");
    let mu = FrictionCoefficient::new(fix(MU)).expect("not negative");
    assert!(fluid.set_body_friction(0, mu));
    fluid
}

fn main() {
    let config = FluidConfig {
        gravity: Vec3Fix::new(Fix128::ZERO, fix(-G), Fix128::ZERO),
        ..FluidConfig::default()
    };

    let mut point = on_slope(vec![Vec3Fix::ZERO], config, 0.0);
    point.velocities[0] = Vec3Fix::new(Fix128::ONE, Fix128::ZERO, Fix128::ZERO);
    for _ in 0..60 {
        point
            .step(Fix128::from_ratio(1, 60))
            .expect("the field has no walls");
    }
    println!(
        "one particle at 1 m/s: stopped after {:.4} m, v^2 / (2 mu g) = {:.4} m",
        point.positions[0].x.to_f64(),
        1.0 / (2.0 * MU * G)
    );

    println!("degrees  spacing_m  step_s  bottom_m_per_s  above_m_per_s");
    for degrees in [0.6_f64, 3.0, 10.0] {
        let angle = degrees.to_radians();
        // unit vectors down the slope and away from it
        let down = [-angle.cos(), -angle.sin()];
        let out = [-angle.sin(), angle.cos()];
        for spacing in [0.05_f64, 0.04] {
            for rate in [60_i64, 120] {
                let sized = FluidConfig {
                    rest_spacing: fix(spacing),
                    kernel_radius: fix(2.0 * spacing),
                    particle_mass: FluidConfig::lattice_mass(
                        config.rest_density,
                        fix(2.0 * spacing),
                        fix(spacing),
                    ),
                    ..config
                };
                // 0.4 x 0.2 x 0.4 m, its lattice parallel to the slope
                let cells = |length: f64| (length / spacing).round() as i32;
                let at = |k: i32| (f64::from(k) + 0.5) * spacing;
                let mut points = Vec::new();
                for a in 0..cells(0.4) {
                    for b in 0..cells(0.2) {
                        for c in 0..cells(0.4) {
                            points.push(Vec3Fix::new(
                                fix(down[0] * at(a) + out[0] * at(b)),
                                fix(down[1] * at(a) + out[1] * at(b)),
                                fix(at(c)),
                            ));
                        }
                    }
                }
                let mut fluid = on_slope(points, sized, angle);
                let (mut sums, mut counts) = ([0.0_f64; 2], [0_usize; 2]);
                for step in 0..3 * rate {
                    let before = fluid.positions.clone();
                    fluid
                        .step(Fix128::from_ratio(1, rate))
                        .expect("the field has no walls");
                    if step < 2 * rate {
                        continue;
                    }
                    for (p, q) in fluid.positions.iter().zip(&before) {
                        let (x, y) = (p.x.to_f64(), p.y.to_f64());
                        let above = usize::from(out[0] * x + out[1] * y > spacing);
                        let moved = down[0] * (x - q.x.to_f64()) + down[1] * (y - q.y.to_f64());
                        sums[above] += moved * rate as f64;
                        counts[above] += 1;
                    }
                }
                let mean = |k: usize| sums[k] / counts[k].max(1) as f64;
                println!(
                    "{degrees:7.1}  {spacing:9.3}  {:.4}  {:14.4}  {:13.4}",
                    1.0 / rate as f64,
                    mean(0),
                    mean(1)
                );
            }
        }
    }
}
