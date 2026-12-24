//! A new overlap is pushed out against the pose the push itself turned the body to.
//!
//! MODEL. A body put into an immovable surface is pushed out by position before the
//! contact solve. When the deepest point is not under the centre the push also turns the
//! body, and on a curved body another point is then the deepest one: the point pushed
//! out stands on the surface while the body still reaches into it. So the contact is
//! measured again at the pushed pose and pushed again.
//!
//! oracle: the lowest point of an ellipsoid with semi-axes `r` at centre height `c`,
//! `c - sqrt(sum (r_i (R^T y)_i)^2)`, written here in `f64`. Without gravity and from
//! rest, one step leaves it on the surface `y = 0`: neither inside
//! nor above it by more than the arithmetic of the surface.
//!
//! One push alone leaves the ellipsoid inside by the second order of the angle it was
//! turned by. Each test asserts that angle is above `TURNED`, so that remainder (of the
//! order of its square, 1e-3 m) is far above the bound of the comparison.
//!
//! mutants: covers solver
#![cfg(feature = "std")]
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: the lowest point of a turned ellipsoid in f64"
)]
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::plane_collider::PlaneCollider;
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use alice_physics_core::shape::Shape;
use alice_physics_core::solver::{PhysicsWorld, SolverConfig};
use alice_physics_core::static_collider::StaticCollider;

const RADII: [f64; 3] = [1.0, 0.4, 0.7];
/// how deep the ellipsoid is put into the surface
const SUNK: f64 = 0.2;
/// the least angle (rad) the push has to turn it by
const TURNED: f64 = 0.05;

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}
fn v3(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(fx(x), fx(y), fx(z))
}

/// How far the ellipsoid reaches below its centre at the rotation `q`
fn reach(q: QuatFix) -> f64 {
    // the world's y axis in the body's frame
    let up = q.conjugate().rotate_vec(Vec3Fix::UNIT_Y);
    [up.x, up.y, up.z]
        .iter()
        .zip(RADII)
        .map(|(u, r)| (u.to_f64() * r).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn lowest(w: &PhysicsWorld) -> f64 {
    let b = &w.bodies[0];
    b.position.y.to_f64() - reach(b.rotation)
}

fn tilt() -> QuatFix {
    QuatFix::from_axis_angle(v3(0.0, 0.0, 1.0), fx(0.5))
}

/// The tilted ellipsoid sunk by `SUNK`, after one step; `surface` adds `y = 0`
fn pushed_out(surface: impl Fn(&mut PhysicsWorld)) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(SolverConfig {
        gravity: Vec3Fix::ZERO,
        substeps: 1,
        ..SolverConfig::default()
    });
    surface(&mut w);
    let [x, y, z] = RADII;
    w.add_shaped_body(
        &Shape::Ellipsoid { radii: v3(x, y, z) },
        fx(1000.0),
        v3(0.0, reach(tilt()) - SUNK, 0.0),
    )
    .expect("an ellipsoid");
    w.bodies[0].set_rotation(tilt());
    let start = lowest(&w);
    assert!((start + SUNK).abs() < 1e-12, "it starts {start} inside");
    w.step(fx(1.0 / 60.0))
        .expect("nothing in this scene is refused");
    let turn = w.bodies[0].rotation.mul(tilt().conjugate());
    let angle = 2.0 * turn.w.to_f64().abs().min(1.0).acos();
    println!("turned by {angle} rad");
    assert!(angle > TURNED, "the push turned it by {angle} rad only");
    w
}

fn plane(w: &mut PhysicsWorld) {
    w.add_static_collider(StaticCollider::Plane(PlaneCollider::new(
        v3(0.0, 1.0, 0.0),
        Fix128::ZERO,
    )));
}

fn field(w: &mut PhysicsWorld) {
    let half_space = ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0));
    let sdf = SdfCollider::new_static(Box::new(half_space), Vec3Fix::ZERO, QuatFix::IDENTITY)
        .expect("a field without walls");
    w.add_sdf_collider(sdf).expect("no body is refused");
}

#[test]
fn a_turned_ellipsoid_is_out_of_a_plane_after_the_push() {
    let w = pushed_out(plane);
    let y = lowest(&w);
    println!("plane: lowest point {y:e}");
    assert!(y.abs() <= 1e-9, "{y:e} m off the plane");
}

/// The field is evaluated in `f32` (a relative step of 6e-8 at 1 m).
#[test]
fn a_turned_ellipsoid_is_out_of_a_field_after_the_push() {
    let w = pushed_out(field);
    let y = lowest(&w);
    println!("field: lowest point {y:e}");
    assert!(y.abs() <= 1e-5, "{y:e} m off the field's surface");
}
