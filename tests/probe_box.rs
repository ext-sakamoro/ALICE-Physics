//! probe (not for landing): a box falling flat at a coarse step, per step
use alice_physics_core::material::{PhysicsMaterial, DEFAULT_MATERIAL};
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::plane_collider::PlaneCollider;
use alice_physics_core::shape::Shape;
use alice_physics_core::solver::{PhysicsWorld, SolverConfig};
use alice_physics_core::static_collider::StaticCollider;

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}

#[test]
fn probe_box() {
    for drop in [0.8, 1.37, 2.05] {
        let mut w = PhysicsWorld::new(SolverConfig {
            gravity: Vec3Fix::new(Fix128::ZERO, fx(-10.0), Fix128::ZERO),
            substeps: 1,
            damping_rate: Fix128::ZERO,
            ..SolverConfig::default()
        });
        w.add_static_collider(StaticCollider::Plane(PlaneCollider::new(
            Vec3Fix::new(Fix128::ZERO, Fix128::ONE, Fix128::ZERO),
            Fix128::ZERO,
        )));
        let m = w
            .material_table
            .register(PhysicsMaterial::new(0, Fix128::ZERO, fx(0.5)));
        w.material_table
            .set_pair_override(m, DEFAULT_MATERIAL, Fix128::ZERO, fx(0.5));
        let b = w
            .add_shaped_body(
                &Shape::Box {
                    half_extents: Vec3Fix::new(fx(0.45), fx(0.06), fx(0.3)),
                },
                fx(500.0),
                Vec3Fix::new(Fix128::ZERO, fx(0.06 + drop), Fix128::ZERO),
            )
            .expect("box");
        w.set_body_material(b, m);
        for step in 0..14 {
            w.step(fx(0.1));
            let body = w.get_body(b).expect("box");
            println!(
                "BOX|drop {drop}|step {step}|y {:.6} vy {:.6} w {:.3e}",
                body.position.y.to_f64() - 0.06,
                body.velocity.y.to_f64(),
                body.angular_velocity.length().to_f64()
            );
        }
    }
}
