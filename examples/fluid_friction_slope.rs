//! Friction between the PBF fluid and a solid (`Fluid::set_body_friction`).
//!
//! First a single particle sliding on level ground, against the closed form
//! `v^2 / (2 mu g)`, and the friction impulse the ground received, against the momentum `m v` the
//! particle lost. Then a block of fluid several layers high on slopes of 0.6, 3 and 10
//! degrees with `mu` = 0.5, well above the tangent of each slope: friction holds the layer the
//! solid pushes on, and what lies above flows over it, because a liquid has no yield stress.
//! For each slope it prints the mean downhill speed of the particles within one spacing of the
//! ground and of those above, both over the last second, and how many particles ended beyond
//! the density map (the row holds only with 0). With `all`, two spacings and two step widths
//! per slope instead of one, nine times the work.
//!
//! ```bash
//! cargo run --release --example fluid_friction_slope --features std
//! cargo run --release --example fluid_friction_slope --features std -- all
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

/// Fluid on the solid below `y = 0`. A slope of angle `a` is this floor under gravity turned by
/// `a`: `g (-sin a, -cos a)`, downhill along -x. The density map then needs a flat box only.
fn on_floor(points: Vec<Vec3Fix>, config: FluidConfig) -> Fluid {
    let floor = SdfCollider::new_static(
        Box::new(ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0))),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a field without walls");
    let mut fluid = Fluid::new(points, config)
        .with_sdf_body(
            floor,
            Vec3Fix::new(fix(-2.0), fix(-0.1), fix(-0.8)),
            Vec3Fix::new(fix(1.2), fix(0.2), fix(1.2)),
        )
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

    let mut point = on_floor(vec![Vec3Fix::ZERO], config);
    point.velocities[0] = Vec3Fix::new(Fix128::ONE, Fix128::ZERO, Fix128::ZERO);
    let (mut dragged, mut pushed) = (0.0, 0.0);
    for _ in 0..60 {
        point
            .step(Fix128::from_ratio(1, 60))
            .expect("the field has no walls");
        let ground = point.body_friction_impulses()[0];
        dragged += ground.impulse.x.to_f64();
        pushed += ground.push.to_f64();
    }
    let mu = point.body_friction(0).expect("one solid").value().to_f64();
    println!(
        "one particle at 1 m/s: stopped after {:.4} m, v^2 / (2 mu g) = {:.4} m",
        point.positions[0].x.to_f64(),
        1.0 / (2.0 * mu * G)
    );
    println!(
        "the ground received {dragged:.4} N s, m v = {:.4} N s (at most mu x push = {:.4} N s)",
        config.particle_mass.to_f64(),
        mu * pushed
    );

    let (spacings, rates): (&[f64], &[i64]) = if std::env::args().any(|a| a == "all") {
        (&[0.05, 0.04], &[60, 120])
    } else {
        (&[0.05], &[60])
    };
    println!("degrees  spacing_m  step_s  bottom_m_per_s  above_m_per_s  outside");
    for degrees in [0.6_f64, 3.0, 10.0] {
        let angle = fix(degrees.to_radians());
        let gravity = Vec3Fix::new(fix(-G) * angle.sin(), fix(-G) * angle.cos(), Fix128::ZERO);
        for &spacing in spacings {
            for &rate in rates {
                let sized = FluidConfig {
                    gravity,
                    rest_spacing: fix(spacing),
                    kernel_radius: fix(2.0 * spacing),
                    particle_mass: FluidConfig::lattice_mass(
                        config.rest_density,
                        fix(2.0 * spacing),
                        fix(spacing),
                    ),
                    ..config
                };
                // 0.4 x 0.2 x 0.4 m
                let cells = |length: f64| (length / spacing).round() as i32;
                let at = |k: i32| (f64::from(k) + 0.5) * spacing;
                let mut points = Vec::new();
                for a in 0..cells(0.4) {
                    for b in 0..cells(0.2) {
                        for c in 0..cells(0.4) {
                            points.push(Vec3Fix::new(fix(at(a)), fix(at(b)), fix(at(c))));
                        }
                    }
                }
                let mut fluid = on_floor(points, sized);
                let (mut sums, mut counts) = ([0.0_f64; 2], [0_usize; 2]);
                let mut outside = 0;
                for step in 0..3 * rate {
                    let before = fluid.positions.clone();
                    fluid
                        .step(Fix128::from_ratio(1, rate))
                        .expect("the field has no walls");
                    if step < 2 * rate {
                        continue;
                    }
                    for (p, q) in fluid.positions.iter().zip(&before) {
                        let above = usize::from(p.y.to_f64() > spacing);
                        let moved = q.x.to_f64() - p.x.to_f64();
                        sums[above] += moved * rate as f64;
                        counts[above] += 1;
                    }
                }
                // beyond the map the solid no longer adds to the density
                for p in &fluid.positions {
                    let (x, z) = (p.x.to_f64(), p.z.to_f64());
                    let inside = (-2.0..=1.2).contains(&x) && (-0.8..=1.2).contains(&z);
                    outside += usize::from(!inside);
                }
                let mean = |k: usize| sums[k] / counts[k].max(1) as f64;
                println!(
                    "{degrees:7.1}  {spacing:9.3}  {:.4}  {:14.4}  {:13.4}  {outside:7}",
                    1.0 / rate as f64,
                    mean(0),
                    mean(1)
                );
            }
        }
    }
}
