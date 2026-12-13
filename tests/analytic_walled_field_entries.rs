//! Every entry that steps or bounds by an SDF's distance as if the field were
//! Lipschitz everywhere refuses a field with walls, and an entry that trusts
//! the field within a reach refuses a reach beyond the wall clearance.
//!
//! Oracle: the contract of `SdfField::step_limit` / `wall_clearance` /
//! `walled`. A field made of separate pieces is Lipschitz only inside a cell;
//! across a wall the distance read at a point says nothing about the
//! neighbour's piece, so a march, a bound or a reach that crosses the wall can
//! miss it silently. Each entry is checked twice:
//! - with a wrapper whose held field was swapped for a field with walls after
//!   the wrapper was built (the refusal reads the field when it is used, not a
//!   flag kept from construction);
//! - with the same wrapper holding the same field without walls, which keeps
//!   working as before.
//!
//! Each refusal is the entry's `Err` value, read before the entry writes or
//! returns anything: `WalledFieldRefusal::Walled { clearance }` for an entry
//! that steps or bounds by the distance, `ReachOverClearance { reach,
//! clearance }` for one that trusts the field within a reach. The swapped
//! wrapper declares a clearance of 0 (it changes the distance of a field with
//! walls), so every refusal of it carries clearance 0.
//!
//! Wiring: each refusal is one guard call; removing any one of them turns its
//! test here red (the run is reported as "N entries, N wiring mutants red").

use alice_physics_core::character::CharacterController;
use alice_physics_core::fluid_boundary_map::BoundaryMap;
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_ccd::{ray_march_sdf, sphere_trace_sdf_field, SdfCcdConfig};
use alice_physics_core::sdf_collider::{
    collide_point_sdf_field, collide_sphere_sdf_field, SdfCollider, SdfField, SdfFrame,
    WalledFieldRefusal,
};
use alice_physics_core::shape_raycast::RayFilter;
use alice_physics_core::sim_modifier::{PhysicsModifier, SingleModifiedSdf};
use alice_physics_core::solver::{PhysicsConfig, PhysicsWorld};
use alice_physics_core::thick_chain::{
    ThickChain, ThickChainConfig, ThickChainError, ThickChainFit, ThickChainStretch, P2,
};
use alice_physics_core::thin_wall::{analyze_thickness, measure_thickness_at, ThinWallConfig};
use alice_physics_core::vehicle_dynamics::surface::{RoadSurface, SdfRoad};
use alice_physics_core::world_shape_query::WalledQueryRefusal;
use alice_physics_core::AABB;

/// Radius of the piece in each unit cell.
const PIECE: f32 = 0.2;
/// The least distance from a wall to a piece: 0.5 − `PIECE`.
const CLEAR: f32 = 0.3;

/// A ball of radius `PIECE` at the centre of every unit cell; the walls are the
/// integer planes. With `walls` the field declares them.
struct Pieces {
    walls: bool,
}

fn centre(v: f32) -> f32 {
    v.floor() + 0.5
}

impl SdfField for Pieces {
    fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
        let (dx, dy, dz) = (x - centre(x), y - centre(y), z - centre(z));
        (dx * dx + dy * dy + dz * dz).sqrt() - PIECE
    }
    fn normal(&self, x: f32, y: f32, z: f32) -> (f32, f32, f32) {
        let (dx, dy, dz) = (x - centre(x), y - centre(y), z - centre(z));
        let l = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-12);
        (dx / l, dy / l, dz / l)
    }
    fn step_limit(&self, x: f32, y: f32, z: f32, dx: f32, dy: f32, dz: f32) -> f32 {
        if !self.walls {
            return f32::INFINITY;
        }
        let exit = |p: f32, d: f32| {
            if d > 0.0 {
                (p.floor() + 1.0 - p) / d + 1e-3 / d
            } else if d < 0.0 {
                (p.ceil() - 1.0 - p) / d + 1e-3 / -d
            } else {
                f32::INFINITY
            }
        };
        exit(x, dx).min(exit(y, dy)).min(exit(z, dz))
    }
    fn wall_clearance(&self) -> f32 {
        if self.walls {
            CLEAR
        } else {
            f32::INFINITY
        }
    }
}

/// A modifier that leaves the distance as it is (test-only).
struct Same;

impl PhysicsModifier for Same {
    fn modify_distance(&self, _x: f32, _y: f32, _z: f32, original_dist: f32) -> f32 {
        original_dist
    }
    fn update(&mut self, _dt: f32) {}
    fn name(&self) -> &str {
        "same"
    }
}

/// A wrapper built over a field without walls, whose held field is then
/// replaced by one with walls.
fn swapped() -> SingleModifiedSdf<Same> {
    let mut w = plain();
    w.original = Box::new(Pieces { walls: true });
    w
}

/// The same wrapper over the field without walls.
fn plain() -> SingleModifiedSdf<Same> {
    SingleModifiedSdf::new(Box::new(Pieces { walls: false }), Same)
        .expect("a field without walls is accepted")
}

/// The refusal of the swapped wrapper by an entry that trusts it within
/// `reach`: its declared clearance is 0.
fn over(reach: f32) -> WalledFieldRefusal {
    WalledFieldRefusal::ReachOverClearance {
        reach,
        clearance: 0.0,
    }
}

/// The refusal of the swapped wrapper by an entry that steps by the distance.
const WALLED: WalledFieldRefusal = WalledFieldRefusal::Walled { clearance: 0.0 };

fn v(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(
        Fix128::from_f64(x),
        Fix128::from_f64(y),
        Fix128::from_f64(z),
    )
}

/// A collider built over the plain wrapper (accepted), whose public `field` is
/// then replaced by `field`: the entries refuse at the read, not only at
/// construction, which refuses a zero clearance before the swap could happen.
fn collider(field: SingleModifiedSdf<Same>) -> SdfCollider {
    let mut c = SdfCollider::new_static(Box::new(plain()), Vec3Fix::ZERO, QuatFix::IDENTITY)
        .expect("a field without walls is accepted");
    c.field = Box::new(field);
    c
}

// ---- construction ---------------------------------------------------------

#[test]
fn the_constructors_refuse_walls_without_clearance() {
    // oracle: no entry could read a walled field with clearance 0, so both
    // constructors refuse it with reach 0 (the rule of the reading entries at
    // reach 0, scale 1)
    let got = SdfCollider::new_static(Box::new(swapped()), Vec3Fix::ZERO, QuatFix::IDENTITY);
    assert_eq!(got.err(), Some(over(0.0)));
    let got = SdfCollider::new_dynamic(Box::new(swapped()), 0);
    assert_eq!(got.err(), Some(over(0.0)));
}

#[test]
fn the_constructors_accept_walls_with_clearance_and_fields_without_walls() {
    // Pieces with walls declares clearance CLEAR = 0.3 > 0: accepted
    let walled = SdfCollider::new_static(
        Box::new(Pieces { walls: true }),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a positive clearance is accepted");
    assert_eq!(walled.field.wall_clearance(), CLEAR);
    assert!(SdfCollider::new_dynamic(Box::new(Pieces { walls: true }), 0).is_ok());
    assert!(SdfCollider::new_static(Box::new(plain()), Vec3Fix::ZERO, QuatFix::IDENTITY).is_ok());
    assert!(SdfCollider::new_dynamic(Box::new(plain()), 0).is_ok());
}

#[test]
fn the_swapped_wrapper_answers_for_the_field_it_holds_now() {
    assert!(swapped().walled());
    assert_eq!(swapped().wall_clearance(), 0.0);
    assert!(!plain().walled());
    assert!(plain().wall_clearance().is_infinite());
}

// ---- marches ------------------------------------------------------------

#[test]
fn ray_march_refuses_a_wrapper_over_walls() {
    // a ray reads the field with reach 0, refused at clearance 0
    let got = ray_march_sdf(
        v(0.5, 0.5, -3.0),
        v(0.0, 0.0, 1.0),
        Fix128::from_int(8),
        &collider(swapped()),
        &SdfCcdConfig::default(),
    );
    assert_eq!(got, Err(over(0.0)));
}

#[test]
fn ray_march_over_the_plain_wrapper_hits() {
    let hit = ray_march_sdf(
        v(0.5, 0.5, -3.0),
        v(0.0, 0.0, 1.0),
        Fix128::from_int(8),
        &collider(plain()),
        &SdfCcdConfig {
            max_iterations: 256,
            ..SdfCcdConfig::default()
        },
    )
    .expect("the plain wrapper has no walls")
    .expect("the ray along the cell centres meets a piece");
    // the first piece on the line x = y = 0.5 from z = −3 is the ball about z = −2.5
    assert!(
        (hit.t.to_f64() - (0.5 - f64::from(PIECE))).abs() < 0.01,
        "t {}",
        hit.t.to_f64()
    );
}

#[test]
fn sphere_trace_refuses_a_wrapper_over_walls() {
    // radius 0.05 in f64, read as the f32 nearest it
    let got = sphere_trace_sdf_field(
        v(0.5, 0.5, -3.0),
        v(0.0, 0.0, 8.0),
        Fix128::from_f64(0.05),
        &swapped(),
        &SdfFrame::IDENTITY,
        &SdfCcdConfig::default(),
    );
    assert_eq!(got.map(|_| ()), Err(over(0.05)));
}

#[test]
fn sphere_trace_over_the_plain_wrapper_hits() {
    let got = sphere_trace_sdf_field(
        v(0.5, 0.5, -3.0),
        v(0.0, 0.0, 8.0),
        Fix128::from_f64(0.05),
        &plain(),
        &SdfFrame::IDENTITY,
        &SdfCcdConfig {
            max_iterations: 256,
            ..SdfCcdConfig::default()
        },
    );
    assert!(matches!(got, Ok(Some(_))), "{got:?}");
}

// ---- contacts (a reach: radius plus margin) --------------------------------

#[test]
fn a_point_contact_refuses_a_wrapper_over_walls() {
    let got = collide_point_sdf_field(v(0.5, 0.5, 0.5), &swapped(), &SdfFrame::IDENTITY);
    assert_eq!(got, Err(over(0.0)));
}

#[test]
fn a_point_contact_with_the_plain_wrapper_is_found() {
    let c = collide_point_sdf_field(v(0.5, 0.5, 0.5), &plain(), &SdfFrame::IDENTITY);
    assert!(matches!(c, Ok(Some(_))), "{c:?}");
}

#[test]
fn a_sphere_contact_wider_than_the_clearance_is_refused() {
    // reach = the radius in f32 (no margin), against the declared CLEAR
    let r = Fix128::from_f64(f64::from(CLEAR) * 1.1);
    let got = collide_sphere_sdf_field(
        v(0.9, 0.5, 0.5),
        r,
        &Pieces { walls: true },
        &SdfFrame::IDENTITY,
    );
    assert_eq!(
        got,
        Err(WalledFieldRefusal::ReachOverClearance {
            reach: r.to_f32(),
            clearance: CLEAR,
        })
    );
}

#[test]
fn a_sphere_contact_within_the_clearance_is_exact() {
    // centre 0.6 from the piece of its own cell, radius just inside the clearance
    let r = f64::from(CLEAR) * 0.9;
    let near = collide_sphere_sdf_field(
        v(0.5 + f64::from(PIECE) + r * 0.5, 0.5, 0.5),
        Fix128::from_f64(r),
        &Pieces { walls: true },
        &SdfFrame::IDENTITY,
    );
    assert!(
        matches!(near, Ok(Some(_))),
        "the sphere overlaps the piece of its own cell: {near:?}"
    );
}

// ---- thin walls ------------------------------------------------------------

#[test]
fn thickness_at_a_point_refuses_a_wrapper_over_walls() {
    let got = measure_thickness_at(
        &swapped(),
        v(0.7, 0.5, 0.5),
        (1.0, 0.0, 0.0),
        &ThinWallConfig::default(),
    );
    assert_eq!(got, Err(WALLED));
}

#[test]
fn thickness_of_no_points_still_refuses_a_wrapper_over_walls() {
    // no point is measured, so only the entry's own guard can refuse
    let got = analyze_thickness(&swapped(), &[], &ThinWallConfig::default());
    assert_eq!(got.map(|_| ()), Err(WALLED));
}

#[test]
fn thickness_with_the_plain_wrapper_is_measured() {
    // through the piece of the cell along its diameter: 2·PIECE
    let t = measure_thickness_at(
        &plain(),
        v(0.5 + f64::from(PIECE), 0.5, 0.5),
        (1.0, 0.0, 0.0),
        &ThinWallConfig::default(),
    )
    .expect("the plain wrapper has no walls")
    .expect("the ray inward crosses the piece");
    assert!(
        (t.to_f64() - 2.0 * f64::from(PIECE)).abs() < 0.01,
        "thickness {}",
        t.to_f64()
    );
}

// ---- thick chain -----------------------------------------------------------

fn chain() -> ThickChain {
    let cfg = ThickChainConfig {
        substeps: 4,
        iterations: 4,
        gravity: [Fix128::ZERO, Fix128::ZERO],
        stretch: ThickChainStretch::NeoHookean {
            shear: Fix128::from_int(1000),
        },
        drag: Fix128::ZERO,
        friction: Fix128::ZERO,
        min_radius: Fix128::from_f64(0.002),
        splits: 0,
        relaxation: Fix128::from_f64(0.05),
        fit: ThickChainFit::Disc,
        reach: Fix128::ONE,
    };
    let points: Vec<P2> = (0..=3)
        .map(|i| {
            [
                Fix128::from_f64(0.4 + 0.01 * f64::from(i)),
                Fix128::from_f64(0.5),
            ]
        })
        .collect();
    ThickChain::new(cfg, &points, Fix128::from_f64(0.02), Fix128::from_int(1000))
        .expect("a valid chain")
}

#[test]
fn a_chain_step_refuses_a_wrapper_over_walls() {
    let mut c = chain();
    let accel = vec![[Fix128::ZERO, Fix128::ZERO]; c.particle_count()];
    let got = c.step_in(Fix128::from_f64(0.001), &swapped(), &accel);
    assert_eq!(got, Err(ThickChainError::WalledField));
}

#[test]
fn a_chain_free_stretch_refuses_a_wrapper_over_walls() {
    let got = chain().free_stretch(0, &swapped());
    assert_eq!(got, Err(ThickChainError::WalledField));
}

#[test]
fn a_chain_steps_with_the_plain_wrapper() {
    let mut c = chain();
    let accel = vec![[Fix128::ZERO, Fix128::ZERO]; c.particle_count()];
    assert_eq!(c.step_in(Fix128::from_f64(0.001), &plain(), &accel), Ok(()));
}

// ---- fluid boundary map ----------------------------------------------------

#[test]
fn a_boundary_map_refuses_a_wrapper_over_walls() {
    let got = BoundaryMap::from_sdf(
        &collider(swapped()),
        v(0.0, 0.0, 0.0),
        v(1.0, 1.0, 1.0),
        Fix128::from_f64(0.25),
        Fix128::from_int(1000),
        Fix128::from_f64(0.1),
    );
    assert_eq!(got.map(|m| m.node_count()), Err(WALLED));
}

#[test]
fn a_boundary_map_of_the_plain_wrapper_is_built() {
    let map = BoundaryMap::from_sdf(
        &collider(plain()),
        v(0.0, 0.0, 0.0),
        v(1.0, 1.0, 1.0),
        Fix128::from_f64(0.25),
        Fix128::from_int(1000),
        Fix128::from_f64(0.1),
    )
    .expect("the plain wrapper has no walls");
    assert!(map.node_count() > 0);
}

// ---- vehicle road ----------------------------------------------------------

#[test]
fn a_road_refuses_a_wrapper_over_walls() {
    // the road borrows the field, so it cannot change after the road is built
    let field = swapped();
    let got = SdfRoad::new(&field, Fix128::from_f64(1e-3), 64);
    assert_eq!(got.map(|_| ()), Err(WALLED));
}

#[test]
fn a_road_probe_of_the_plain_wrapper_hits() {
    let field = plain();
    let road =
        SdfRoad::new(&field, Fix128::from_f64(1e-3), 64).expect("the plain wrapper has no walls");
    assert!(road
        .probe(v(0.5, 2.5, 0.5), v(0.0, -1.0, 0.0), Fix128::from_int(4))
        .is_some());
}

// ---- world queries: a walled SDF far from the query still refuses -------------

/// A world holding one SDF collider, placed 100 away from every query here.
/// Built over the plain wrapper, which the constructor accepts, then given
/// `field`: the constructor refuses the swapped wrapper (walls, clearance 0),
/// and these tests are of the queries, which must refuse a field that came
/// in after construction. The world has no body, so adding it is refused for
/// none.
fn world(field: SingleModifiedSdf<Same>) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(PhysicsConfig::default());
    let mut c =
        SdfCollider::new_static(Box::new(plain()), v(100.0, 100.0, 100.0), QuatFix::IDENTITY)
            .expect("the plain wrapper has no walls");
    c.field = Box::new(field);
    w.add_sdf_collider(c)
        .expect("a world without bodies refuses no collider");
    w
}

const FAR_QUERY: (f64, f64, f64) = (0.0, 0.0, 0.0);

fn origin() -> Vec3Fix {
    v(FAR_QUERY.0, FAR_QUERY.1, FAR_QUERY.2)
}

/// The world queries' refusal of the swapped wrapper: SDF collider 0, a
/// shape query refuses it whatever its radius.
const REFUSED: WalledQueryRefusal = WalledQueryRefusal {
    collider: 0,
    refusal: WALLED,
};

#[test]
fn cast_sphere_refuses_a_world_with_a_walled_sdf() {
    let got = world(swapped()).cast_sphere(
        origin(),
        Fix128::from_f64(0.1),
        v(1.0, 0.0, 0.0),
        Fix128::ONE,
        &RayFilter::default(),
    );
    assert_eq!(got.map(|_| ()), Err(REFUSED));
}

#[test]
fn cast_capsule_refuses_a_world_with_a_walled_sdf() {
    let got = world(swapped()).cast_capsule(
        origin(),
        v(0.0, 1.0, 0.0),
        Fix128::from_f64(0.1),
        v(1.0, 0.0, 0.0),
        Fix128::ONE,
        &RayFilter::default(),
    );
    assert_eq!(got.map(|_| ()), Err(REFUSED));
}

#[test]
fn overlap_sphere_refuses_a_world_with_a_walled_sdf() {
    let got =
        world(swapped()).overlap_sphere(origin(), Fix128::from_f64(0.1), &RayFilter::default());
    assert_eq!(got, Err(REFUSED));
}

#[test]
fn overlap_aabb_refuses_a_world_with_a_walled_sdf() {
    let got = world(swapped()).overlap_aabb(
        &AABB::new(v(-0.1, -0.1, -0.1), v(0.1, 0.1, 0.1)),
        &RayFilter::default(),
    );
    assert_eq!(got, Err(REFUSED));
}

#[test]
fn move_character_refuses_a_world_with_a_walled_sdf() {
    let w = world(swapped());
    let mut ctrl = CharacterController::new_default(origin());
    let state = |c: &CharacterController| (c.position, c.velocity, c.grounded);
    let before = state(&ctrl);
    // no displacement: only the start-overlap pass reads the world
    let got = w.move_character(&mut ctrl, Vec3Fix::ZERO);
    assert_eq!(got.map(|_| ()), Err(REFUSED));
    assert_eq!(state(&ctrl), before, "the controller is not moved");
}

#[test]
fn world_queries_ignore_a_walled_sdf_the_filter_leaves_out() {
    let w = world(swapped());
    let filter = RayFilter::default().with_sdf(false);
    assert_eq!(
        w.overlap_sphere(origin(), Fix128::from_f64(0.1), &filter),
        Ok(vec![])
    );
}

#[test]
fn world_queries_with_the_plain_wrapper_answer() {
    let w = world(plain());
    let f = RayFilter::default();
    assert_eq!(
        w.cast_sphere(
            origin(),
            Fix128::from_f64(0.1),
            v(1.0, 0.0, 0.0),
            Fix128::ONE,
            &f
        ),
        Ok(None)
    );
    assert_eq!(
        w.overlap_sphere(origin(), Fix128::from_f64(0.1), &f),
        Ok(vec![])
    );
    let mut ctrl = CharacterController::new_default(origin());
    assert!(w.move_character(&mut ctrl, Vec3Fix::ZERO).is_ok());
}
