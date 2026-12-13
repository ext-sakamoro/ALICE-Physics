//! SDF continuous collision detection: a fast sphere against a thin wall.
//!
//! A wall of half-thickness 0.05 (`f = |x| - 0.05`) and a sphere of radius
//! 0.5 fired at 300 m/s: one 1/60 s frame moves it 5 m, from x = -3 to x = 2,
//! so a discrete overlap test at the frame's end sees nothing. The sweep
//! (`PhysicsWorld::sdf_ccd_hits`, sphere tracing) finds the impact at
//! x = -0.05 - 0.5 = -0.55, i.e. t = (3 - 0.55) / 5 = 0.49, and `ray_march_sdf`
//! finds the wall surface at x = -0.05 along the same line.
//!
//! The same wall as a borrowed field: `sphere_trace_sdf_field` with a
//! `ClosureSdfQuery` whose closures borrow a local half-thickness (no `Box`,
//! no `'static`), placed by an `SdfFrame` 2 m along x, gives t = (5 - 0.55) / 5
//! = 0.89; `collide_point_sdf_field` / `collide_sphere_sdf_field` test a point
//! inside it and a sphere overlapping it; `collide_capsule_sdf` and
//! `collide_aabb_sdf` test a capsule and a box reaching into a floor.
//!
//! The same wall from its distance alone: `DistanceSdfQuery` takes only the
//! distance closure and derives the normal by central differences, so the
//! sweep gives the same t (the march reads only the distance) and a normal
//! within 1e-3 of (-1, 0, 0).
//!
//! ```bash
//! cargo run --release --example sdf_ccd_sweep --features std
//! ```

use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_ccd::{
    ray_march_sdf, sphere_trace_sdf, sphere_trace_sdf_field, SdfCcdConfig,
};
use alice_physics_core::sdf_collider::{
    collide_aabb_sdf, collide_capsule_sdf, collide_point_sdf_field, collide_sphere_sdf_field,
    ClosureSdf, ClosureSdfQuery, DistanceSdfQuery, SdfCollider, SdfFrame,
};
use alice_physics_core::solver::{PhysicsConfig, PhysicsWorld, RigidBody};

fn main() {
    let wall = ClosureSdf::new(
        |x, _y, _z| x.abs() - 0.05,
        |x, _y, _z| (if x < 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0),
    );
    let mut world = PhysicsWorld::new(PhysicsConfig::default());
    world.set_sdf_collision_radius(Fix128::from_f32(0.5));
    world
        .add_sdf_collider(
            SdfCollider::new_static(Box::new(wall), Vec3Fix::ZERO, QuatFix::IDENTITY)
                .expect("a field without walls or with positive clearance"),
        )
        .expect("no body reads a walled collider beyond its clearance");
    let bullet = world.add_body(
        RigidBody::new_dynamic(Vec3Fix::from_f32(-3.0, 0.0, 0.0), Fix128::ONE)
            .with_velocity(Vec3Fix::from_f32(300.0, 0.0, 0.0)),
    );
    let dt = Fix128::from_ratio(1, 60);
    let cfg = SdfCcdConfig::default();

    let end_x = world.bodies[bullet].position.x.to_f32() + 300.0 / 60.0;
    println!("[sdf_ccd] frame end x = {end_x} (past the wall: a discrete test misses it)");
    assert!(end_x > 0.55);

    let hits = world
        .sdf_ccd_hits(dt, &cfg)
        .expect("no SDF collider in this world has walls");
    assert_eq!(hits.len(), 1, "one sweep hit expected");
    let (body, sdf, toi) = hits[0];
    let t = toi.t.to_f32();
    println!("[sdf_ccd] body {body} vs sdf {sdf}: t = {t:.5} (closed form 0.49)");
    assert_eq!((body, sdf), (bullet, 0));
    assert!(t <= 0.49 + 1e-6 && 0.49 - t < 1e-3);
    let (nx, _, _) = toi.normal.to_f32();
    assert!((nx + 1.0).abs() < 1e-4);

    // A direction of length 2 gives the same wall distance (4 / 2 -> distance 2.95).
    let wall2 = SdfCollider::new_static(
        Box::new(ClosureSdf::new(
            |x, _y, _z| x.abs() - 0.05,
            |x, _y, _z| (if x < 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0),
        )),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a field without walls or with positive clearance");
    let ray = ray_march_sdf(
        Vec3Fix::from_f32(-3.0, 0.0, 0.0),
        Vec3Fix::from_f32(2.0, 0.0, 0.0),
        Fix128::from_int(10),
        &wall2,
        &cfg,
    )
    .expect("the field has no walls")
    .expect("ray hits the wall");
    let (px, _, _) = ray.point.to_f32();
    println!(
        "[sdf_ccd] ray distance {:.4} (closed form 2.95), point x = {px:.4}",
        ray.t.to_f32()
    );
    assert!((ray.t.to_f32() - 2.95).abs() < 2e-3);
    assert!((px + 0.05).abs() < 2e-3);

    // The wall as a borrowed field: the closures capture a local.
    let half = 0.05_f32;
    let borrowed = ClosureSdfQuery::new(
        |x: f32, _y: f32, _z: f32| x.abs() - half,
        |x: f32, _y: f32, _z: f32| (if x < 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0),
    );
    let start = Vec3Fix::from_f32(-3.0, 0.0, 0.0);
    let disp = Vec3Fix::from_f32(5.0, 0.0, 0.0);
    let r = Fix128::from_f32(0.5);
    let at_origin = sphere_trace_sdf_field(start, disp, r, &borrowed, &SdfFrame::IDENTITY, &cfg)
        .expect("the field has no walls")
        .expect("borrowed wall hit");
    // same answer, bit for bit, as the boxed collider at the origin
    assert_eq!(
        Some(at_origin),
        sphere_trace_sdf(start, disp, r, &wall2, &cfg).expect("the field has no walls")
    );
    let moved = SdfFrame::new(
        Vec3Fix::from_f32(2.0, 0.0, 0.0),
        QuatFix::IDENTITY,
        Fix128::ONE,
    );
    let toi = sphere_trace_sdf_field(start, disp, r, &borrowed, &moved, &cfg)
        .expect("the field has no walls")
        .expect("moved wall hit");
    let t = toi.t.to_f32();
    println!("[sdf_ccd] borrowed wall at x = 2: t = {t:.5} (closed form 0.89)");
    assert!(t <= 0.89 + 1e-6 && 0.89 - t < 1e-3);

    let inside = collide_point_sdf_field(Vec3Fix::from_f32(2.02, 0.0, 0.0), &borrowed, &moved)
        .expect("the field has no walls")
        .expect("point inside the wall");
    println!(
        "[sdf_ccd] point depth {:.4} (closed form 0.03)",
        inside.depth.to_f32()
    );
    assert!((inside.depth.to_f32() - 0.03).abs() < 1e-4);
    let overlap = collide_sphere_sdf_field(Vec3Fix::from_f32(1.6, 0.0, 0.0), r, &borrowed, &moved)
        .expect("the field has no walls")
        .expect("sphere overlaps the wall");
    println!(
        "[sdf_ccd] sphere depth {:.4} (closed form 0.15)",
        overlap.depth.to_f32()
    );
    assert!((overlap.depth.to_f32() - 0.15).abs() < 1e-4);

    // The wall from its distance alone: the normal comes from central
    // differences of the closure.
    let distance_only = DistanceSdfQuery::new(|x: f32, _y: f32, _z: f32| x.abs() - half);
    let fd = sphere_trace_sdf_field(start, disp, r, &distance_only, &moved, &cfg)
        .expect("the field has no walls")
        .expect("distance-only wall hit");
    assert_eq!(fd.t, toi.t);
    let (nx, ny, nz) = fd.normal.to_f32();
    println!(
        "[sdf_ccd] distance-only wall: t = {:.5}, normal = ({nx:.4}, {ny:.4}, {nz:.4})",
        fd.t.to_f32()
    );
    assert!((nx + 1.0).abs() < 1e-3 && ny.abs() < 1e-3 && nz.abs() < 1e-3);

    // A capsule against the floor y < 0: its axis from (0, 0.3, 0) to
    // (1, 0.1, 0), radius 1/4. The deepest of its samples (the two ends and
    // the middle) is the low end: depth 1/4 − 0.1 = 0.15, normal +y.
    let floor = SdfCollider::new_static(
        Box::new(ClosureSdf::new(|_x, y, _z| y, |_, _, _| (0.0, 1.0, 0.0))),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a field without walls or with positive clearance");
    let capsule = collide_capsule_sdf(
        Vec3Fix::from_f32(0.0, 0.3, 0.0),
        Vec3Fix::from_f32(1.0, 0.1, 0.0),
        Fix128::from_ratio(1, 4),
        &floor,
    )
    .expect("the field has no walls")
    .expect("the capsule's low end reaches the floor");
    println!(
        "[sdf_ccd] capsule depth {:.4} (closed form 0.15)",
        capsule.depth.to_f32()
    );
    assert!((capsule.depth.to_f32() - 0.15).abs() < 1e-4);
    assert!((capsule.normal.y.to_f32() - 1.0).abs() < 1e-6);

    // A box from (0, -0.2, 0) to (1, 0.3, 1) against the same floor: its
    // deepest samples are the bottom face's corners at y = -0.2, depth 0.2,
    // normal +y.
    let aabb = collide_aabb_sdf(
        Vec3Fix::from_f32(0.0, -0.2, 0.0),
        Vec3Fix::from_f32(1.0, 0.3, 1.0),
        &floor,
    )
    .expect("the field has no walls")
    .expect("the box's bottom is below the floor");
    println!(
        "[sdf_ccd] box depth {:.4} (closed form 0.2)",
        aabb.depth.to_f32()
    );
    assert!((aabb.depth.to_f32() - 0.2).abs() < 1e-4);
    assert!((aabb.normal.y.to_f32() - 1.0).abs() < 1e-6);
}
