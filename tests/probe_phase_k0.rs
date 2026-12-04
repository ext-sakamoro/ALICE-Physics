//! PROBE (not for landing): the head-on pair of `analytic_restitution_phase.rs` against a
//! static body, first touch at exactly 3 substeps, stepped one substep at a time.

use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::solver::{PhysicsConfig, PhysicsWorld, RigidBody};

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}

#[test]
fn probe_the_static_pair_at_phase_zero() {
    let r = 0.5;
    for (k, static_b) in [(0usize, true)] {
        let base = PhysicsConfig::default();
        let h = (1.0 / 60.0) / base.substeps as f64;
        let mut w = PhysicsWorld::new(PhysicsConfig {
            substeps: 1,
            ..base
        });
        let v_a = 4.0;
        let v_b = if static_b { 0.0 } else { -2.0 };
        let gap = (3.0 + k as f64 / 16.0) * h * (v_a - v_b);
        let a = w.add_body_with_radius(
            RigidBody::new_dynamic(Vec3Fix::ZERO, Fix128::ONE).with_velocity(Vec3Fix::new(
                fx(v_a),
                Fix128::ZERO,
                Fix128::ZERO,
            )),
            fx(r),
        );
        let b_pos = Vec3Fix::new(fx(2.0 * r + gap), Fix128::ZERO, Fix128::ZERO);
        let b_body = if static_b {
            RigidBody::new_static(b_pos)
        } else {
            RigidBody::new_dynamic(b_pos, fx(3.0)).with_velocity(Vec3Fix::new(
                fx(v_b),
                Fix128::ZERO,
                Fix128::ZERO,
            ))
        };
        let b = w.add_body_with_radius(b_body, fx(r));
        let id = w
            .material_table
            .register(alice_physics_core::PhysicsMaterial::new(
                0,
                Fix128::ZERO,
                fx(1.0),
            ));
        w.set_body_material(a, id);
        w.set_body_material(b, id);
        let mut line = Vec::new();
        for n in 0..5 {
            eprintln!("[dbg] substep {n}");
            w.step(fx(h));
            let (pa, pb) = (&w.bodies[a], &w.bodies[b]);
            let sep = pb.position.x.to_f64() - pa.position.x.to_f64() - 2.0 * r;
            line.push(format!(
                "(gap {sep:+.3e}, va {:+.6}, vy {:+.4})",
                pa.velocity.x.to_f64(),
                pa.velocity.y.to_f64()
            ));
        }
        println!("[phase probe] k {k} static {static_b}: {}", line.join(" "));
    }
}
