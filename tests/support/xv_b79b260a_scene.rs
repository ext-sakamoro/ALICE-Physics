//! The world of `tests/world_snapshot_xv_b79b260a.rs`, built by the same source in the build that
//! wrote the two stored states and in the test that reads them: only what both builds offer.

use alice_physics_core::fluid::{Fluid, FluidConfig};
use alice_physics_core::fluid_participant::FluidParticipant;
use alice_physics_core::force::{ForceField, ForceFieldInstance};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use alice_physics_core::solver::DistanceConstraint;
use alice_physics_core::{PhysicsConfig, PhysicsWorld, RigidBody};

/// Steps before the first stored state, and from it to the second
pub const BEFORE: usize = 6;
pub const AFTER: usize = 60;
/// Particles of the fluid: 4 x 3 x 4
pub const PARTICLES: usize = 48;

pub fn fx(n: i64, d: i64) -> Fix128 {
    Fix128::from_ratio(n, d)
}

pub fn dt() -> Fix128 {
    fx(1, 60)
}

/// A ball of radius 0.25 m around the origin of its body
fn ball() -> SdfCollider {
    let field = ClosureSdf::new(
        |x, y, z| (x * x + y * y + z * z).sqrt() - 0.25,
        |x, y, z| {
            let n = (x * x + y * y + z * z).sqrt();
            if n < 1e-6 {
                (0.0, 1.0, 0.0)
            } else {
                (x / n, y / n, z / n)
            }
        },
    );
    SdfCollider::new_static(Box::new(field), Vec3Fix::ZERO, QuatFix::IDENTITY)
        .expect("a field without walls")
}

/// The upper face of a slab, at the origin of its body
fn slab() -> SdfCollider {
    let field = ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0));
    SdfCollider::new_static(Box::new(field), Vec3Fix::ZERO, QuatFix::IDENTITY)
        .expect("a field without walls")
}

/// Spheres that fall, meet each other and meet a static one; a chain of two distance
/// constraints; every kind of force field older than magnets, some filtered, one disabled; and
/// a block of fluid that falls onto a ball coming up to it and onto a slab, both coupled.
pub fn scene() -> PhysicsWorld {
    let v = Vec3Fix::from_int;
    let mut w = PhysicsWorld::new(PhysicsConfig {
        gravity: v(0, -7, 0),
        damping_rate: fx(3, 10),
        ..PhysicsConfig::default()
    });
    // 0 a static sphere, 1 a sphere falling onto it
    w.add_body_with_radius(RigidBody::new_static(v(0, -4, 0)), Fix128::from_int(3));
    w.add_body_with_radius(RigidBody::new_dynamic(v(0, 1, 0), Fix128::ONE), Fix128::ONE);
    // 2 and 3 meet in the air
    let mut a = RigidBody::new_dynamic(v(3, 4, 0), Fix128::ONE);
    a.velocity = v(-1, 0, 0);
    w.add_body_with_radius(a, Fix128::ONE);
    let mut b = RigidBody::new_dynamic(v(1, 4, 0), Fix128::from_int(2));
    b.velocity = v(1, 2, 0);
    w.add_body_with_radius(b, Fix128::ONE);
    // 4, 5 and 6: a chain
    w.add_body(RigidBody::new_dynamic(v(-4, 6, 1), Fix128::ONE));
    let mut c = RigidBody::new_dynamic(v(-2, 6, 1), Fix128::ONE);
    c.velocity = v(0, 0, 2);
    w.add_body(c);
    w.add_body(RigidBody::new_dynamic(v(0, 6, 1), Fix128::from_int(3)));
    for (i, j) in [(4usize, 5usize), (5, 6)] {
        w.add_distance_constraint(DistanceConstraint {
            body_a: i,
            body_b: j,
            local_anchor_a: Vec3Fix::ZERO,
            local_anchor_b: Vec3Fix::ZERO,
            target_distance: Fix128::from_int(2),
            compliance: Fix128::ZERO,
            cached_lambda: Fix128::ZERO,
        });
    }
    // 7, 8 and 9: the bodies most fields act on
    for i in 0..3 {
        w.add_body(RigidBody::new_dynamic(v(i, 2, 20), fx(3, 2)));
    }
    // 10 the slab, its face at y = 0; 11 the ball
    let slab_body = w.add_body(RigidBody::new_static(v(40, 0, 0)));
    let mut up = RigidBody::new_dynamic(
        v(40, 0, 0) + Vec3Fix::new(Fix128::ZERO, fx(1, 2), Fix128::ZERO),
        Fix128::from_int(60),
    );
    up.velocity = v(0, 3, 0);
    let ball_body = w.add_body(up);
    add_fields(&mut w);

    let ids = [slab_body, ball_body].map(|k| w.body_stable_id(k).expect("the body has an id"));
    w.add_participant(Box::new(water(ids)))
        .expect("the fluid is registered");
    w
}

fn add_fields(w: &mut PhysicsWorld) {
    let v = Vec3Fix::from_int;
    let fields = [
        (
            ForceField::Directional {
                direction: v(1, 0, 0),
                strength: fx(5, 2),
            },
            None,
        ),
        (
            ForceField::Point {
                center: v(0, 1, 20),
                strength: fx(7, 3),
                repulsive: true,
                max_force: fx(40, 1),
            },
            Some(vec![7, 9]),
        ),
        (
            ForceField::Drag {
                coefficient: fx(1, 10),
            },
            None,
        ),
        (
            ForceField::Buoyancy {
                surface_y: fx(1, 2),
                density: fx(1000, 1),
                drag: fx(3, 10),
            },
            Some(vec![7, 8, 9]),
        ),
        (
            ForceField::Vortex {
                center: v(0, 0, 21),
                axis: v(0, 1, 0),
                strength: fx(9, 4),
                falloff_radius: fx(6, 1),
            },
            Some(vec![7, 8, 9]),
        ),
        (
            ForceField::Explosion {
                center: v(1, 1, 21),
                strength: fx(50, 1),
                radius: fx(4, 1),
                falloff_power: fx(2, 1),
            },
            None,
        ),
        (
            ForceField::Magnetic {
                position: v(0, 3, 20),
                moment: v(0, 1, 0),
                strength: fx(11, 5),
            },
            Some(vec![7, 8, 9]),
        ),
    ];
    for (k, (field, bodies)) in fields.into_iter().enumerate() {
        let mut instance = ForceFieldInstance::new(field);
        instance.affected_bodies = bodies;
        instance.enabled = k != 5;
        w.add_force_field(instance);
    }
}

/// The block of fluid, 1.5 m over the slab, coupled to the slab and the ball
fn water([slab_id, ball_id]: [u64; 2]) -> FluidParticipant {
    let s = fx(1, 10);
    let h = fx(1, 5);
    let rho = Fix128::from_int(1000);
    let config = FluidConfig {
        rest_spacing: s,
        kernel_radius: h,
        rest_density: rho,
        particle_mass: FluidConfig::lattice_mass(rho, h, s),
        gravity: Vec3Fix::from_int(0, -7, 0),
        ..FluidConfig::default()
    };
    let mut points = Vec::with_capacity(PARTICLES);
    for i in 0..4 {
        for j in 0..3 {
            for k in 0..4 {
                points.push(Vec3Fix::new(
                    Fix128::from_int(40) + fx(2 * i - 3, 20),
                    fx(3, 2) + fx(2 * j + 1, 20),
                    fx(2 * k - 3, 20),
                ));
            }
        }
    }
    let mut water = FluidParticipant::new(Fluid::new(points, config)).expect("no solid yet");
    let reach = fx(9, 20);
    let cube = Vec3Fix::new(reach, reach, reach);
    water
        .couple(ball_id, ball(), -cube, cube)
        .expect("the ball is coupled");
    let (wide, over) = (fx(4, 5), fx(3, 10));
    water
        .couple(
            slab_id,
            slab(),
            Vec3Fix::new(-wide, -over, -wide),
            Vec3Fix::new(wide, over, wide),
        )
        .expect("the slab is coupled");
    water
}
