//! Edges and refusals of `Fluid` that the library's own tests did not reach:
//! a moving solid added in its body frame (and the collider pose it refuses),
//! the pose of a solid set by index, a solid removed out of range, the lattice
//! cell count at its refusals and at a tie, an empty box boundary, and a step
//! with no density iterations. Each expected value is derived in the test from
//! the documented rule, not read back from a run.
//!
//! Author: Moroya Sakamoto

use super::*;
use crate::fluid_boundary_map::BodyFrame;
use crate::math::QuatFix;
use crate::sdf_collider::{SdfCollider, SdfField};

/// A sphere of radius `r` at the field's origin, without walls
struct Sphere {
    r: f32,
}

impl SdfField for Sphere {
    fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
        (x * x + y * y + z * z).sqrt() - self.r
    }
    fn normal(&self, x: f32, y: f32, z: f32) -> (f32, f32, f32) {
        let l = (x * x + y * y + z * z).sqrt();
        if l > 0.0 {
            (x / l, y / l, z / l)
        } else {
            (0.0, 1.0, 0.0)
        }
    }
}

fn sphere_at(position: Vec3Fix) -> SdfCollider {
    SdfCollider::new_static(Box::new(Sphere { r: 0.1 }), position, QuatFix::IDENTITY)
        .expect("a sphere has no walls")
}

/// The sphere's bounds plus the kernel radius (0.2): `[-0.3, 0.3]` on each axis
fn body_box() -> (Vec3Fix, Vec3Fix) {
    let a = Fix128::from_ratio(3, 10);
    (Vec3Fix::new(-a, -a, -a), Vec3Fix::new(a, a, a))
}

#[cfg(feature = "std")]
#[test]
fn a_solid_added_in_its_body_frame_starts_at_the_origin_at_rest() {
    let (lo, hi) = body_box();
    let fluid = Fluid::new(Vec::new(), FluidConfig::default())
        .with_body_in_frame(sphere_at(Vec3Fix::ZERO), lo, hi)
        .expect("a collider without a pose of its own is accepted");
    assert_eq!(fluid.body_count(), 1);
    assert_eq!(fluid.bodies[0].frame(), Some(&BodyFrame::AT_ORIGIN));
}

#[cfg(feature = "std")]
#[test]
fn a_collider_with_a_pose_of_its_own_is_refused_and_nothing_is_added() {
    let (lo, hi) = body_box();
    // the body pose is the only transform of a moving solid
    let posed = || sphere_at(Vec3Fix::from_int(1, 0, 0));
    let refused =
        Fluid::new(Vec::new(), FluidConfig::default()).with_body_in_frame(posed(), lo, hi);
    assert!(matches!(refused, Err(MovingBodyRefusal::ColliderPose)));
    let mut fluid = Fluid::new(Vec::new(), FluidConfig::default());
    assert!(matches!(
        fluid.add_body_in_frame(posed(), lo, hi),
        Err(MovingBodyRefusal::ColliderPose)
    ));
    assert_eq!(fluid.body_count(), 0);
}

#[cfg(feature = "std")]
#[test]
fn a_frame_is_set_only_on_a_moving_solid_in_range() {
    let (lo, hi) = body_box();
    let mut fluid = Fluid::new(Vec::new(), FluidConfig::default())
        .with_sdf_body(sphere_at(Vec3Fix::ZERO), lo, hi)
        .expect("a static sphere")
        .with_body_in_frame(sphere_at(Vec3Fix::ZERO), lo, hi)
        .expect("a moving sphere");
    let frame = BodyFrame {
        position: Vec3Fix::from_int(0, 1, 0),
        rotation: QuatFix::IDENTITY,
        velocity: Vec3Fix::from_int(1, 0, 0),
        angular_velocity: Vec3Fix::ZERO,
    };
    // solid 0 is static: no frame to set, nothing changes
    assert!(!fluid.set_body_frame(0, frame));
    assert_eq!(fluid.bodies[0].frame(), None);
    // solid 2 does not exist
    assert!(!fluid.set_body_frame(2, frame));
    // solid 1 moves with a body: it holds exactly the frame given
    assert!(fluid.set_body_frame(1, frame));
    assert_eq!(fluid.bodies[1].frame(), Some(&frame));
}

#[cfg(feature = "std")]
#[test]
fn removing_a_solid_out_of_range_changes_nothing() {
    let (lo, hi) = body_box();
    let mut fluid = Fluid::new(Vec::new(), FluidConfig::default())
        .with_sdf_body(sphere_at(Vec3Fix::ZERO), lo, hi)
        .expect("a static sphere");
    assert!(!fluid.remove_body(1));
    assert_eq!(fluid.body_count(), 1);
    assert!(fluid.remove_body(0));
    assert_eq!(fluid.body_count(), 0);
}

#[test]
fn the_lattice_count_refuses_no_spacing_and_an_inverted_side() {
    let one = Fix128::ONE;
    assert_eq!(Fluid::lattice_cells(Fix128::ZERO, one, Fix128::ZERO), 0);
    assert_eq!(
        Fluid::lattice_cells(Fix128::ZERO, one, -Fix128::from_ratio(1, 4)),
        0
    );
    assert_eq!(
        Fluid::lattice_cells(one, Fix128::ZERO, Fix128::from_ratio(1, 4)),
        0
    );
}

/// The count is the number of whole spacings, plus one when the remainder is more
/// than half a spacing. The spacings here are binary fractions, so the remainder is
/// exact and the tie is a true tie.
#[test]
fn the_lattice_count_rounds_a_remainder_over_half_a_spacing_up_and_a_tie_down() {
    let q = |n: i64, d: i64| Fix128::from_ratio(n, d);
    // 1 / (1/4): 4 whole spacings, no remainder
    assert_eq!(Fluid::lattice_cells(Fix128::ZERO, Fix128::ONE, q(1, 4)), 4);
    // 1 / (3/8): 2 whole spacings (3/4), remainder 1/4 > 3/16: one more
    assert_eq!(Fluid::lattice_cells(Fix128::ZERO, Fix128::ONE, q(3, 8)), 3);
    // (5/4) / (1/2): 2 whole spacings (1), remainder 1/4 = exactly half a spacing: kept at 2
    assert_eq!(Fluid::lattice_cells(Fix128::ZERO, q(5, 4), q(1, 2)), 2);
}

#[test]
fn a_box_boundary_with_no_layers_or_no_spacing_or_inverted_is_empty() {
    let min = Vec3Fix::ZERO;
    let max = Vec3Fix::from_int(1, 1, 1);
    let s = Fix128::from_ratio(1, 4);
    assert!(Fluid::box_boundary(min, max, s, 0).is_empty());
    assert!(Fluid::box_boundary(min, max, Fix128::ZERO, 2).is_empty());
    assert!(Fluid::box_boundary(max, min, s, 2).is_empty());
    // the same box with one layer is not empty (the refusals above are the only empty cases)
    assert!(!Fluid::box_boundary(min, max, s, 1).is_empty());
}

/// A side that is not a whole number of spacings: with spacing 3/8 on `[0, 1]` the
/// lattice from `min` reaches 9/8, past `max`, so the shell beyond `max.x` is laid from
/// `max` and lies half a spacing outside it, at `1 + 3/16 = 19/16`
#[test]
fn a_box_side_not_a_whole_number_of_spacings_lays_its_far_shell_from_max() {
    let s = Fix128::from_ratio(3, 8);
    let points = Fluid::box_boundary(Vec3Fix::ZERO, Vec3Fix::from_int(1, 1, 1), s, 1);
    let far = points
        .iter()
        .map(|p| p.x)
        .max()
        .expect("one layer is not empty");
    assert_eq!(far, Fix128::from_ratio(19, 16));
    // the near shell is laid from `min`: half a spacing below it
    let near = points
        .iter()
        .map(|p| p.x)
        .min()
        .expect("one layer is not empty");
    assert_eq!(near, -Fix128::from_ratio(3, 16));
}

/// No density iterations, no cohesion and no vorticity: each substep is gravity and
/// the position update only. With `dt = 1/64` and 2 substeps (`h = 2^-7`) every
/// product and quotient is an exact binary fraction, so the run is exact:
/// `v_k = k g h`, `y_N = y_0 + g h^2 N (N + 1) / 2`.
fn free_config(iterations: usize) -> FluidConfig {
    FluidConfig {
        iterations,
        surface_tension: Fix128::ZERO,
        vorticity_strength: Fix128::ZERO,
        ..FluidConfig::default()
    }
}

#[test]
fn with_no_density_iterations_a_lone_particle_falls_exactly() {
    let config = free_config(0);
    assert_eq!(config.substeps, 2);
    let mut fluid = Fluid::new(vec![Vec3Fix::from_int(0, 5, 0)], config);
    fluid.step(Fix128::from_ratio(1, 64)).expect("dt > 0");
    let h = Fix128::from_ratio(1, 128);
    let g = Fix128::from_int(-10);
    // N = 2: v = 2 g h, y = 5 + g h^2 * 3
    assert_eq!(fluid.velocities[0].y, Fix128::from_int(2) * g * h);
    assert_eq!(
        fluid.positions[0].y,
        Fix128::from_int(5) + Fix128::from_int(3) * g * h * h
    );
    assert_eq!(fluid.positions[0].x, Fix128::ZERO);
    assert_eq!(fluid.positions[0].z, Fix128::ZERO);
}

/// With no density iterations the grid is still built for the steps after the
/// constraints: two particles half a rest spacing apart, moving past each other along
/// `z` at `+1` and `-1` m/s, are slowed toward each other by the viscosity. Without the
/// viscosity (no neighbours found) the velocity update `(x_{k+1} - x_k) / dt` gives
/// back exactly `-2`, so any finding of the pair shows as a relative velocity strictly
/// between `-2` and 0 (viscosity 0.3 does not reverse it).
#[test]
fn with_no_density_iterations_the_viscosity_still_finds_a_close_pair() {
    let gap = Fix128::from_ratio(1, 16);
    let five = Fix128::from_int(5);
    let mut fluid = Fluid::new(
        vec![
            Vec3Fix::new(Fix128::ZERO, five, Fix128::ZERO),
            Vec3Fix::new(gap, five, Fix128::ZERO),
        ],
        free_config(0),
    );
    fluid.velocities[0] = Vec3Fix::from_int(0, 0, 1);
    fluid.velocities[1] = Vec3Fix::from_int(0, 0, -1);
    fluid.step(Fix128::from_ratio(1, 64)).expect("dt > 0");
    let relative = fluid.velocities[1].z - fluid.velocities[0].z;
    assert!(
        relative > Fix128::from_int(-2) && relative < Fix128::ZERO,
        "relative z velocity {} should be slowed but not reversed",
        relative.to_f64()
    );
}
