//! Joint motors in the world — production entry point for
//! `PhysicsWorld::add_joint_motor` / `add_joint_motor_3d` and their setters.
//!
//! A hinge motor spins a wheel up to a target rate, is retargeted and then
//! switched off; a ball-joint rotation motor turns a second body to a target
//! orientation. `PhysicsWorld::step` applies both every substep. The closed
//! forms are pinned in `tests/analytic_joint_motor_world.rs`.
//!
//! ```bash
//! cargo run --example joint_motor_world
//! ```

use alice_physics_core::joint::{BallJoint, HingeJoint, Joint};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::motor::PdController;
use alice_physics_core::solver::{PhysicsConfig, PhysicsWorld, RigidBody};

fn main() {
    // The default world has no damping (rate 0); the coast-down below needs some,
    // so the world sets 0.6 per second (about what a 0.99 retention per 1/60 s step
    // was: -ln(0.99) * 60 = 0.603).
    let mut world = PhysicsWorld::new(PhysicsConfig {
        damping_rate: Fix128::from_ratio(3, 5),
        ..PhysicsConfig::default()
    });
    let dt = Fix128::from_ratio(1, 60);

    // wheel on a hinge (axis z), held by a static frame
    let frame = world.add_body(RigidBody::new_static(Vec3Fix::from_int(0, 10, 0)));
    let wheel = world.add_body(RigidBody::new_dynamic(Vec3Fix::ZERO, Fix128::ONE));
    let hinge = world.add_joint(Joint::Hinge(HingeJoint::new(
        frame,
        wheel,
        Vec3Fix::from_int(0, -10, 0),
        Vec3Fix::ZERO,
        Vec3Fix::from_int(0, 0, 1),
        Vec3Fix::from_int(0, 0, 1),
    )));
    let motor = world.add_joint_motor(
        hinge,
        PdController::new(Fix128::from_int(2), Fix128::ZERO, Fix128::from_int(5))
            .expect("a non-negative force limit"),
    );
    world.set_joint_motor_velocity_target(motor, Fix128::from_int(3));
    for _ in 0..240 {
        world.step(dt).expect("nothing in this scene is refused");
    }
    let spun = world.bodies[wheel].angular_velocity.z;
    println!(
        "wheel rate after 4 s at target 3 rad/s: {:.4}",
        spun.to_f64()
    );
    assert!(spun > Fix128::from_int(2));

    // stiffer gain and a higher limit (a negative limit is refused and leaves the old one),
    // then off: the wheel coasts down under the world damping
    if let Some(m) = world.joint_motor_mut(motor) {
        m.controller.kp = Fix128::from_int(4);
        assert!(m.controller.set_max_force(Fix128::from_int(-1)).is_err());
        m.controller
            .set_max_force(Fix128::from_int(8))
            .expect("a non-negative force limit");
        println!(
            "hinge motor limit now {}",
            m.controller.max_force().to_f64()
        );
    }
    world.disable_joint_motor(motor);
    for _ in 0..60 {
        world.step(dt).expect("nothing in this scene is refused");
    }
    let coasting = world.bodies[wheel].angular_velocity.z;
    println!("wheel rate 1 s after disable: {:.4}", coasting.to_f64());
    assert!(coasting < spun);

    // a ball-jointed body turned to 0.5 rad about y by a 3-axis motor
    let anchor = world.add_body(RigidBody::new_static(Vec3Fix::from_int(20, 10, 0)));
    let head = world.add_body(RigidBody::new_dynamic(
        Vec3Fix::from_int(20, 0, 0),
        Fix128::ONE,
    ));
    let ball = world.add_joint(Joint::Ball(BallJoint::new(
        anchor,
        head,
        Vec3Fix::from_int(0, -10, 0),
        Vec3Fix::ZERO,
    )));
    let gains = Vec3Fix::from_int(4, 4, 4);
    let turn = world
        .add_joint_motor_3d(ball, gains, gains, Fix128::from_int(100))
        .expect("a non-negative torque limit");
    if let Some(c) = world.joint_motor_3d_mut(turn) {
        c.kd = Vec3Fix::new(
            Fix128::from_ratio(8, 5),
            Fix128::from_ratio(8, 5),
            Fix128::from_ratio(8, 5),
        );
        c.set_max_torque(Fix128::from_int(100))
            .expect("a non-negative torque limit");
        println!("ball motor torque limit {}", c.max_torque().to_f64());
    }
    let target = QuatFix::from_axis_angle(Vec3Fix::from_int(0, 1, 0), Fix128::from_ratio(1, 2));
    world
        .set_joint_motor_3d_rotation_target(turn, target)
        .expect("a non-zero rotation target");
    // the target is stored as a unit quaternion; `from_axis_angle` is unit to rounding, so its
    // bits are kept
    if let Some(c) = world.joint_motor_3d_mut(turn) {
        assert_eq!(c.target_rotation(), target);
    }
    for _ in 0..300 {
        world.step(dt).expect("nothing in this scene is refused");
    }
    let q = world.bodies[head].rotation;
    let angle = Fix128::atan2(q.y, q.w).double().to_f64();
    println!("head angle about y after 5 s (target 0.5 rad): {angle:.4}");
    assert!((angle - 0.5).abs() < 0.01);
}
