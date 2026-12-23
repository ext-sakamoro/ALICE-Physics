//! Every entry that steps or bounds by an SDF's distance as if the field were
//! Lipschitz everywhere refuses a field with walls, and an entry that trusts
//! the field within a reach refuses a reach beyond the wall clearance.
//!
//! Oracle: the contract of `SdfField::step_limit` / `wall_clearance` /
//! `walled`. A field made of separate pieces is Lipschitz only inside a cell;
//! across a wall the distance read at a point says nothing about the
//! neighbour's piece, so a march, a bound or a reach that crosses the wall can
//! miss it silently. Each entry is checked twice:
//! - with a wrapper over a field whose walls are switched on after the wrapper
//!   (and the collider holding it) was built: `SdfField` answers through
//!   `&self`, so a field may change its answers after any constructor checked
//!   them, and the refusal must read the field when it is used, not a flag
//!   kept from construction;
//! - with the same wrapper over the same field with its walls off, which keeps
//!   working as before.
//!
//! Everything goes through the public API: the field is switched by an
//! `AtomicBool` it shares with the test, no public field is written.
//!
//! Each refusal is the entry's `Err` value, read before the entry writes or
//! returns anything: `WalledFieldRefusal::Walled { clearance }` for an entry
//! that steps or bounds by the distance, `ReachOverClearance { reach,
//! clearance }` for one that trusts the field within a reach larger than a
//! positive clearance, and `NoClearance { clearance }` for one that reads a
//! field whose clearance is not positive. The switched wrapper declares a
//! clearance of 0 (it changes the distance of a field with walls), so every
//! refusal of it that reads at a reach is `NoClearance { clearance: 0 }`.
//!
//! Wiring: each refusal is one guard call; removing any one of them turns its
//! test here red (the run is reported as "N entries, N wiring mutants red").

use alice_physics_core::character::CharacterController;
use alice_physics_core::fluid_boundary_map::BoundaryMap;
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::particle::{
    LandingRefusal, LandingTarget, ParticleEmitter, ParticleSystem, RunOff,
};
use alice_physics_core::rng::DeterministicRng;
use alice_physics_core::sdf_ccd::{ray_march_sdf, sphere_trace_sdf_field, SdfCcdConfig};
use alice_physics_core::sdf_collider::{
    collide_aabb_sdf, collide_capsule_sdf, collide_point_sdf_field, collide_sphere_sdf_field,
    SdfCollider, SdfField, SdfFrame, SdfUnion, WalledFieldRefusal,
};
use alice_physics_core::sensors::Lidar;
use alice_physics_core::shape_raycast::RayFilter;
use alice_physics_core::sim_modifier::{PhysicsModifier, SingleModifiedSdf};
use alice_physics_core::solver::RigidBody;
use alice_physics_core::solver::{PhysicsConfig, PhysicsWorld};
use alice_physics_core::thick_chain::{
    ThickChain, ThickChainConfig, ThickChainError, ThickChainFit, ThickChainStretch, P2,
};
use alice_physics_core::thin_wall::{
    analyze_thickness, analyze_thickness_grid, measure_thickness_at, ThinWallConfig,
};
use alice_physics_core::vehicle_dynamics::scenario::Scenario;
use alice_physics_core::vehicle_dynamics::surface::{
    FlatGround, GroundHit, RoadCondition, RoadSurface, SdfRoad,
};
use alice_physics_core::vehicle_dynamics::{
    DriverInput, DynamicVehicle, DynamicVehicleConfig, Environment,
};
use alice_physics_core::world_participant::StepError;
use alice_physics_core::world_shape_query::WalledQueryRefusal;
use alice_physics_core::AABB;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

/// Radius of the piece in each unit cell.
const PIECE: f32 = 0.2;
/// The least distance from a wall to a piece: 0.5 − `PIECE`.
const CLEAR: f32 = 0.3;

/// A ball of radius `PIECE` at the centre of every unit cell; the walls are the
/// integer planes. While `walls` is on the field declares them; the test holds
/// the other end of the switch.
struct Pieces {
    walls: Arc<AtomicBool>,
}

impl Pieces {
    fn fixed(walls: bool) -> Self {
        Self {
            walls: Arc::new(AtomicBool::new(walls)),
        }
    }
    fn walls(&self) -> bool {
        self.walls.load(Ordering::SeqCst)
    }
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
        if !self.walls() {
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
        if self.walls() {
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

/// The wrapper over `Pieces` with its walls off (the wrapper's constructor
/// accepts it), and the switch of those walls.
fn switchable() -> (SingleModifiedSdf<Same>, Arc<AtomicBool>) {
    let walls = Arc::new(AtomicBool::new(false));
    let field = Pieces {
        walls: Arc::clone(&walls),
    };
    let w =
        SingleModifiedSdf::new(Box::new(field), Same).expect("a field without walls is accepted");
    (w, walls)
}

/// A wrapper built over the field with its walls off, the walls then switched on.
fn swapped() -> SingleModifiedSdf<Same> {
    let (w, walls) = switchable();
    walls.store(true, Ordering::SeqCst);
    w
}

/// The same wrapper, its walls left off.
fn plain() -> SingleModifiedSdf<Same> {
    switchable().0
}

/// The refusal of the swapped wrapper by an entry that trusts it within
/// `reach`: its declared clearance is 0.
/// The refusal of the switched wrapper: walls with a clearance of 0, which no
/// reach (a point read at reach 0 included) can use.
const NO_CLEARANCE: WalledFieldRefusal = WalledFieldRefusal::NoClearance { clearance: 0.0 };

/// The refusal of the swapped wrapper by an entry that steps by the distance.
const WALLED: WalledFieldRefusal = WalledFieldRefusal::Walled { clearance: 0.0 };

fn v(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(
        Fix128::from_f64(x),
        Fix128::from_f64(y),
        Fix128::from_f64(z),
    )
}

/// A collider built over the wrapper with its walls off (accepted), the walls
/// switched on afterwards when `walled`: the entries refuse at the read, not
/// only at construction, which refuses a zero clearance before the switch.
fn collider(walled: bool) -> SdfCollider {
    let (field, walls) = switchable();
    let c = SdfCollider::new_static(Box::new(field), Vec3Fix::ZERO, QuatFix::IDENTITY)
        .expect("a field without walls is accepted");
    walls.store(walled, Ordering::SeqCst);
    c
}

/// A collider over `Pieces` with its walls switchable, its field wrapped in
/// [`CountsReads`]: the switch and the count of distance reads.
fn counted_collider() -> (SdfCollider, Arc<AtomicBool>, Arc<AtomicU32>) {
    let walls = Arc::new(AtomicBool::new(false));
    let reads = Arc::new(AtomicU32::new(0));
    let field = Pieces {
        walls: Arc::clone(&walls),
    };
    let w = SingleModifiedSdf::new(Box::new(field), CountsReads(Arc::clone(&reads)))
        .expect("a field without walls is accepted");
    let c = SdfCollider::new_static(Box::new(w), Vec3Fix::ZERO, QuatFix::IDENTITY)
        .expect("a field without walls is accepted");
    (c, walls, reads)
}

// ---- construction ---------------------------------------------------------

#[test]
fn the_constructors_refuse_walls_without_clearance() {
    // oracle: no entry could read a walled field with clearance 0, so both
    // constructors refuse it with reach 0 (the rule of the reading entries at
    // reach 0, scale 1)
    let got = SdfCollider::new_static(Box::new(swapped()), Vec3Fix::ZERO, QuatFix::IDENTITY);
    assert_eq!(got.err(), Some(NO_CLEARANCE));
    let got = SdfCollider::new_dynamic(Box::new(swapped()), 0);
    assert_eq!(got.err(), Some(NO_CLEARANCE));
}

#[test]
fn the_constructors_accept_walls_with_clearance_and_fields_without_walls() {
    // Pieces with walls declares clearance CLEAR = 0.3 > 0: accepted
    let walled = SdfCollider::new_static(
        Box::new(Pieces::fixed(true)),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a positive clearance is accepted");
    assert_eq!(walled.field.wall_clearance(), CLEAR);
    assert!(SdfCollider::new_dynamic(Box::new(Pieces::fixed(true)), 0).is_ok());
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
        &collider(true),
        &SdfCcdConfig::default(),
    );
    assert_eq!(got, Err(NO_CLEARANCE));
}

#[test]
fn ray_march_over_the_plain_wrapper_hits() {
    let hit = ray_march_sdf(
        v(0.5, 0.5, -3.0),
        v(0.0, 0.0, 1.0),
        Fix128::from_int(8),
        &collider(false),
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
    assert_eq!(got.map(|_| ()), Err(NO_CLEARANCE));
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
    assert_eq!(got, Err(NO_CLEARANCE));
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
        &Pieces::fixed(true),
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

/// A capsule reads its three spheres within its radius: a radius over the
/// positive clearance is refused with that radius as the reach (oracle: the
/// reach rule, radius 1.1 × CLEAR against CLEAR).
#[test]
fn a_capsule_contact_wider_than_the_clearance_is_refused() {
    let r = Fix128::from_f64(f64::from(CLEAR) * 1.1);
    let c = SdfCollider::new_static(
        Box::new(Pieces::fixed(true)),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a positive clearance");
    let got = collide_capsule_sdf(v(0.9, 0.5, 0.5), v(0.9, 0.5, 0.6), r, &c);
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
        &Pieces::fixed(true),
        &SdfFrame::IDENTITY,
    );
    assert!(
        matches!(near, Ok(Some(_))),
        "the sphere overlaps the piece of its own cell: {near:?}"
    );
}

// ---- the boundaries of the reach rule ---------------------------------------
//
// oracle: the contract of `SdfField::wall_clearance`: a read at one point is
// trusted within the clearance, the clearance itself included, and a field
// with walls and no positive clearance is trusted at no reach (a point read,
// reach 0, included). The two refusals name which side failed.

/// [`Pieces`] declaring the clearance `clearance`, with the default
/// `walled`: walls for every clearance but `+∞`.
struct Cleared(f32);

impl SdfField for Cleared {
    fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
        Pieces::fixed(false).distance(x, y, z)
    }
    fn normal(&self, x: f32, y: f32, z: f32) -> (f32, f32, f32) {
        Pieces::fixed(false).normal(x, y, z)
    }
    fn wall_clearance(&self) -> f32 {
        self.0
    }
}

#[test]
fn a_clearance_of_zero_is_no_clearance_even_for_a_point() {
    let at = v(0.5, 0.5, 0.5);
    for clearance in [0.0_f32, -0.0, -1.0] {
        let got = collide_point_sdf_field(at, &Cleared(clearance), &SdfFrame::IDENTITY);
        assert_eq!(
            got.map(|_| ()).map_err(|e| format!("{e:?}")),
            Err(format!(
                "{:?}",
                WalledFieldRefusal::NoClearance { clearance }
            )),
            "clearance {clearance:?}"
        );
    }
    let nan = collide_point_sdf_field(at, &Cleared(f32::NAN), &SdfFrame::IDENTITY);
    assert!(
        matches!(nan, Err(WalledFieldRefusal::NoClearance { clearance }) if clearance.is_nan()),
        "{nan:?}"
    );
    // −∞ and NaN are walls without a clearance, not a field without walls
    let neg = collide_point_sdf_field(at, &Cleared(f32::NEG_INFINITY), &SdfFrame::IDENTITY);
    assert_eq!(
        neg.map(|_| ()),
        Err(WalledFieldRefusal::NoClearance {
            clearance: f32::NEG_INFINITY
        })
    );
    // a NaN part of a union is the union's clearance, not hidden behind the
    // other part's
    let union = SdfUnion::new(Cleared(f32::NAN), Cleared(0.5));
    let got = collide_point_sdf_field(at, &union, &SdfFrame::IDENTITY);
    assert!(
        matches!(got, Err(WalledFieldRefusal::NoClearance { clearance }) if clearance.is_nan()),
        "{got:?}"
    );
    // the least positive clearance takes a point read
    let least = f32::from_bits(1);
    let got = collide_point_sdf_field(at, &Cleared(least), &SdfFrame::IDENTITY);
    assert!(got.is_ok(), "clearance {least:e}: {got:?}");
}

/// `+∞` is the declaration of a field without walls: every read is taken,
/// at any reach, distinct from a NaN clearance (refused above).
#[test]
fn an_infinite_clearance_is_a_field_without_walls() {
    let field = Cleared(f32::INFINITY);
    assert!(!field.walled());
    let got = collide_sphere_sdf_field(
        v(0.9, 0.5, 0.5),
        Fix128::from_int(1000),
        &field,
        &SdfFrame::IDENTITY,
    );
    assert!(got.is_ok(), "{got:?}");
    assert!(Cleared(f32::NAN).walled(), "NaN is not +∞");
}

#[test]
fn a_reach_one_ulp_over_the_clearance_is_reach_over_clearance() {
    let over = f32::from_bits(CLEAR.to_bits() + 1);
    let r = Fix128::from_f32(over);
    assert_eq!(r.to_f32(), over, "the radius round-trips exactly");
    let got = collide_sphere_sdf_field(
        v(0.9, 0.5, 0.5),
        r,
        &Pieces::fixed(true),
        &SdfFrame::IDENTITY,
    );
    assert_eq!(
        got,
        Err(WalledFieldRefusal::ReachOverClearance {
            reach: over,
            clearance: CLEAR,
        })
    );
}

#[test]
fn a_reach_equal_to_the_clearance_is_accepted() {
    let r = Fix128::from_f32(CLEAR);
    assert_eq!(r.to_f32(), CLEAR, "the radius round-trips exactly");
    let got = collide_sphere_sdf_field(
        v(0.9, 0.5, 0.5),
        r,
        &Pieces::fixed(true),
        &SdfFrame::IDENTITY,
    );
    assert!(got.is_ok(), "{got:?}");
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
        &collider(true),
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
        &collider(false),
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
    // the early refusal at construction
    let field = swapped();
    let got = SdfRoad::new(&field, Fix128::from_f64(1e-3), 64);
    assert_eq!(got.map(|_| ()), Err(WALLED));
}

#[test]
fn a_road_probe_of_the_plain_wrapper_hits() {
    let field = plain();
    let road =
        SdfRoad::new(&field, Fix128::from_f64(1e-3), 64).expect("the plain wrapper has no walls");
    assert_eq!(road.refusal(), None);
    assert!(road
        .probe(v(0.5, 2.5, 0.5), v(0.0, -1.0, 0.0), Fix128::from_int(4))
        .expect("the plain wrapper is not refused")
        .is_some());
}

/// The probe reads the field every time: walls switched on after the road
/// was built are refused, switched off again the probe traces as before.
#[test]
fn a_road_probe_refuses_walls_declared_after_the_road_was_built() {
    let (field, walls) = switchable();
    let road =
        SdfRoad::new(&field, Fix128::from_f64(1e-3), 64).expect("the walls are off at build");
    let (o, d, reach) = (v(0.5, 2.5, 0.5), v(0.0, -1.0, 0.0), Fix128::from_int(4));
    let before = road.probe(o, d, reach).expect("walls off");
    assert!(before.is_some(), "the probe hits the piece below");
    walls.store(true, Ordering::SeqCst);
    assert_eq!(road.refusal(), Some(WALLED));
    assert_eq!(road.probe(o, d, reach), Err(WALLED));
    walls.store(false, Ordering::SeqCst);
    assert_eq!(road.probe(o, d, reach), Ok(before));
}

/// A passenger car whose rear-left wheel stands over a piece, and its chassis.
/// The wheels sit at (±0.8, −0.2, ±1.2) from the chassis; with the chassis at
/// (1.3, 1.2, 1.7) the rear-left attach point is (0.5, 1.0, 0.5), right above
/// the piece centred at (0.5, 0.5, 0.5), whose top (0.7) lies within the
/// probe's length (suspension rest 0.3 + radius 0.3) below it. Over the cell
/// centre `car()` puts every attach point 0.2 off a centre in x and in z,
/// 0.28 from the axis of a piece of radius 0.2, so no probe hits.
fn car_over_a_piece() -> (DynamicVehicle, RigidBody) {
    let vehicle = DynamicVehicle::new(DynamicVehicleConfig::passenger_car());
    let chassis = RigidBody::new_dynamic(v(1.3, 1.2, 1.7), Fix128::from_int(1000));
    (vehicle, chassis)
}

/// A passenger car resting above the plain wrapper's pieces, and its chassis.
fn car() -> (DynamicVehicle, RigidBody) {
    let vehicle = DynamicVehicle::new(DynamicVehicleConfig::passenger_car());
    let chassis = RigidBody::new_dynamic(v(0.5, 1.2, 0.5), Fix128::from_int(1000));
    (vehicle, chassis)
}

/// A vehicle update over a road whose field declares walls after the road was
/// built refuses before it writes: the chassis and the wheel states are as
/// they were.
#[test]
fn a_vehicle_update_refuses_walls_declared_after_the_road_was_built() {
    let (field, walls) = switchable();
    let road =
        SdfRoad::new(&field, Fix128::from_f64(1e-3), 64).expect("the walls are off at build");
    let condition = RoadCondition::dry_asphalt();
    let env = Environment {
        condition: &condition,
        wind: None,
        time: Fix128::ZERO,
    };
    let dt = Fix128::from_ratio(1, 60);
    let (mut vehicle, mut chassis) = car();
    vehicle.input.throttle = Fix128::ONE;
    assert_eq!(vehicle.update(&mut chassis, &road, &env, dt), Ok(()));
    let (wheels, velocity, rpm) = (vehicle.wheels.clone(), chassis.velocity, vehicle.engine_rpm);
    assert!(!wheels.is_empty(), "the update ran over the wheels");
    walls.store(true, Ordering::SeqCst);
    assert_eq!(vehicle.update(&mut chassis, &road, &env, dt), Err(WALLED));
    assert_eq!(vehicle.wheels, wheels, "no wheel state was written");
    assert_eq!(chassis.velocity, velocity, "the chassis was not written");
    assert_eq!(vehicle.engine_rpm, rpm, "the engine was not written");
}

/// A scenario frame over such a road refuses before any input, vehicle or
/// the world is written, as `StepError::WalledRoad`, which wrote nothing.
#[test]
fn a_scenario_frame_refuses_walls_declared_after_the_road_was_built() {
    let (field, walls) = switchable();
    let road =
        SdfRoad::new(&field, Fix128::from_f64(1e-3), 64).expect("the walls are off at build");
    let mut sc = Scenario::new(
        PhysicsWorld::new(PhysicsConfig::default()),
        road,
        RoadCondition::dry_asphalt(),
        Fix128::from_ratio(1, 60),
    );
    let (vehicle, chassis) = car();
    sc.add_vehicle(vehicle, chassis);
    let throttle = DriverInput {
        throttle: Fix128::ONE,
        ..DriverInput::default()
    };
    assert_eq!(sc.step(&[throttle]), Ok(()));
    assert_eq!(sc.frame, 1);
    walls.store(true, Ordering::SeqCst);
    let state = sc.world.state_digest();
    let input = sc.vehicles[0].vehicle.input;
    let got = sc.step(&[DriverInput::default()]);
    assert_eq!(got, Err(StepError::WalledRoad { refusal: WALLED }));
    assert!(!got.expect_err("refused").wrote_world());
    assert_eq!(sc.frame, 1, "the frame did not advance");
    assert_eq!(sc.world.state_digest(), state, "the world was not written");
    assert_eq!(sc.vehicles[0].vehicle.input, input, "the input was not set");
    let got = sc.step_with(3, |_, _, _, _| DriverInput::default());
    assert_eq!(got, Err(StepError::WalledRoad { refusal: WALLED }));
    let got = sc.run_tracks(&[&[DriverInput::default()]], 1);
    assert_eq!(got, Err(StepError::WalledRoad { refusal: WALLED }));
    assert_eq!(sc.frame, 1);
}

// ---- world queries: a walled SDF far from the query still refuses -------------

/// A world holding one SDF collider, placed 100 away from every query here.
/// Built over the wrapper with its walls off, which the constructor accepts,
/// and added; the walls are switched on afterwards when `walled`: the
/// constructor refuses the walled wrapper (clearance 0), and these tests are
/// of the queries, which must refuse a field whose answers changed after
/// construction. The world has no body, so adding it is refused for none.
fn world(walled: bool) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(PhysicsConfig::default());
    let (field, walls) = switchable();
    let c = SdfCollider::new_static(Box::new(field), v(100.0, 100.0, 100.0), QuatFix::IDENTITY)
        .expect("the wrapper with its walls off is accepted");
    w.add_sdf_collider(c)
        .expect("a world without bodies refuses no collider");
    walls.store(walled, Ordering::SeqCst);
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
    let got = world(true).cast_sphere(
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
    let got = world(true).cast_capsule(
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
    let got = world(true).overlap_sphere(origin(), Fix128::from_f64(0.1), &RayFilter::default());
    assert_eq!(got, Err(REFUSED));
}

#[test]
fn overlap_aabb_refuses_a_world_with_a_walled_sdf() {
    let got = world(true).overlap_aabb(
        &AABB::new(v(-0.1, -0.1, -0.1), v(0.1, 0.1, 0.1)),
        &RayFilter::default(),
    );
    assert_eq!(got, Err(REFUSED));
}

#[test]
fn move_character_refuses_a_world_with_a_walled_sdf() {
    let w = world(true);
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
    let w = world(true);
    let filter = RayFilter::default().with_sdf(false);
    assert_eq!(
        w.overlap_sphere(origin(), Fix128::from_f64(0.1), &filter),
        Ok(vec![])
    );
}

#[test]
fn world_queries_with_the_plain_wrapper_answer() {
    let w = world(false);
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

// ---- the remaining entries that read a collider or a field -----------------
//
// Each is built (or given its collider) with the walls off and called after
// they were switched on; the refusal is its exact `Err`, and with the walls
// off the same call answers.

#[test]
fn collide_capsule_sdf_refuses_walls_declared_after_the_collider_was_built() {
    // reach = the capsule radius (no margin), clearance 0
    let r = Fix128::from_f64(0.1);
    let (a, b) = (v(0.5, 0.5, 0.2), v(0.5, 0.5, 0.8));
    let got = collide_capsule_sdf(a, b, r, &collider(true));
    assert_eq!(got, Err(NO_CLEARANCE));
    assert!(collide_capsule_sdf(a, b, r, &collider(false)).is_ok());
}

#[test]
fn collide_aabb_sdf_refuses_walls_declared_after_the_collider_was_built() {
    // the box is read at points: reach 0, clearance 0
    let (lo, hi) = (v(0.4, 0.4, 0.4), v(0.6, 0.6, 0.6));
    assert_eq!(collide_aabb_sdf(lo, hi, &collider(true)), Err(NO_CLEARANCE));
    assert!(collide_aabb_sdf(lo, hi, &collider(false)).is_ok());
}

#[test]
fn analyze_thickness_grid_refuses_a_wrapper_over_walls() {
    let cfg = ThinWallConfig::default();
    let (lo, hi, step) = (v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), Fix128::from_int(250));
    let got = analyze_thickness_grid(&swapped(), lo, hi, step, &cfg);
    assert_eq!(got.map(|_| ()), Err(WALLED));
    assert!(analyze_thickness_grid(&plain(), lo, hi, step, &cfg).is_ok());
}

/// A modifier that leaves the distance as it is and counts the reads
/// (test-only).
struct CountsReads(Arc<AtomicU32>);

impl PhysicsModifier for CountsReads {
    fn modify_distance(&self, _x: f32, _y: f32, _z: f32, original_dist: f32) -> f32 {
        self.0.fetch_add(1, Ordering::SeqCst);
        original_dist
    }
    fn update(&mut self, _dt: f32) {}
    fn name(&self) -> &str {
        "counts reads"
    }
}

/// The grid entry refuses before the grid is sampled: the box and step of the
/// test above sample the field at 5 × 5 × 5 points when its walls are off
/// (`extent / step = 4` steps per axis), and none when they are on.
/// (`analyze_thickness` refuses the swapped wrapper again on the sampled
/// points, so only the read count tells the early refusal from the late one.)
#[test]
fn analyze_thickness_grid_refuses_a_wrapper_over_walls_before_it_samples() {
    let cfg = ThinWallConfig::default();
    let (lo, hi, step) = (v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), Fix128::from_ratio(1, 4));
    let mut compared = 0;
    for walls_on in [false, true] {
        let reads = Arc::new(AtomicU32::new(0));
        let walls = Arc::new(AtomicBool::new(false));
        let field = Pieces {
            walls: Arc::clone(&walls),
        };
        let w = SingleModifiedSdf::new(Box::new(field), CountsReads(Arc::clone(&reads)))
            .expect("a field without walls is accepted");
        walls.store(walls_on, Ordering::SeqCst);
        let got = analyze_thickness_grid(&w, lo, hi, step, &cfg);
        let n = reads.load(Ordering::SeqCst);
        if walls_on {
            assert_eq!(got.map(|_| ()), Err(WALLED));
            assert_eq!(n, 0, "refused before any read");
        } else {
            assert!(got.is_ok());
            // the sampler reads every grid point at least once
            assert!(n >= 125, "{n} reads with the walls off");
        }
        compared += 1;
    }
    assert_eq!(compared, 2);
}

/// The world ray caster reads every SDF collider at reach 0 when the ray is
/// cast (its three answers), and so does a lidar scan.
#[test]
fn ray_casts_and_a_lidar_scan_refuse_walls_declared_after_the_collider_was_added() {
    let refused = WalledQueryRefusal {
        collider: 0,
        refusal: NO_CLEARANCE,
    };
    let (o, d, t) = (origin(), v(1.0, 0.0, 0.0), Fix128::ONE);
    let w = world(true);
    let caster = w.ray_caster(RayFilter::default());
    assert_eq!(caster.closest(o, d, t), Err(refused));
    assert_eq!(caster.all(o, d, t), Err(refused));
    assert_eq!(caster.any(o, d, t), Err(refused));
    let mut lidar = Lidar::new(
        (Fix128::ZERO, Fix128::ONE, 2),
        (Fix128::ZERO, Fix128::ZERO, 1),
        Fix128::ONE,
    );
    assert_eq!(lidar.scan(&w).map(|_| ()), Err(refused));

    let w = world(false);
    let caster = w.ray_caster(RayFilter::default());
    assert_eq!(caster.closest(o, d, t), Ok(None));
    assert_eq!(caster.all(o, d, t), Ok(vec![]));
    assert_eq!(caster.any(o, d, t), Ok(false));
    assert!(lidar.scan(&w).is_ok());
}

/// A particle system emitting at a corner of the unit cells, outside every
/// piece (`√0.75 − PIECE` from the nearest centre), so a step with the walls off
/// starts free and reads the field. (At a centre a start lies `PIECE` deep, more
/// than the step's travel, and is refused as out of reach, before any wall.)
fn emitting() -> ParticleSystem {
    let mut ps = ParticleSystem::new(8, Vec3Fix::from_int(0, -10, 0));
    ps.add_emitter(ParticleEmitter::new(
        v(0.0, 0.0, 0.0),
        Vec3Fix::from_int(0, -1, 0),
        Fix128::from_ratio(1, 2),
        Fix128::from_int(60),
        Fix128::ONE,
        Fix128::from_int(10),
        Fix128::ONE,
    ));
    ps
}

fn particle_state(ps: &ParticleSystem) -> Vec<(Vec3Fix, Vec3Fix)> {
    ps.particles
        .iter()
        .map(|p| (p.position, p.velocity))
        .collect()
}

/// A `LandingTarget::Field` reads its field at the sample point (unit scale)
/// and projects by the distance there, the read a collider target makes at
/// reach 0 (`collide_point_sdf`). So the same field gives the same answer
/// through both: walls switched on after construction with clearance 0 are
/// refused before any particle moves, as `NoClearance { clearance: 0 }` at
/// the target's index.
// oracle: reach_refusal's rule at reach 0, scale 1, applied to the one field
// both targets hold (the collider's own `field`)
#[test]
fn a_field_target_and_a_collider_target_over_one_walled_field_are_both_refused() {
    let dt = Fix128::from_ratio(1, 60);
    let travel = Fix128::from_ratio(1, 10);
    let run_off = RunOff {
        drag: Fix128::ONE,
        drip_cos: Fix128::ZERO,
    };
    let (held, walls, reads) = counted_collider();
    let mut ps = emitting();
    let mut rng = DeterministicRng::new(1);
    // a target that is never occupied, first, so the refusal names index 1
    let free = |_: Vec3Fix| -> Option<Vec3Fix> { None };
    let as_field = [
        LandingTarget::Query(&free),
        LandingTarget::Field(&*held.field),
    ];
    let as_collider = [LandingTarget::Query(&free), LandingTarget::Collider(&held)];
    // the emitter's accumulator reaches its first particle within two steps (60/s times
    // dt = 1/60 in Fix128 is a hair under 1): step on the free target until one is alive,
    // so the field step below has a particle whose start it reads
    let mut warm = 0;
    while ps.alive_count() == 0 {
        assert!(warm < 4, "the emitter makes a particle within 4 steps");
        ps.step_with_landing(dt, &mut rng, &[LandingTarget::Query(&free)], travel, 0)
            .expect("a free target never refuses");
        warm += 1;
    }
    assert_eq!(
        reads.load(Ordering::SeqCst),
        0,
        "the free target reads no field"
    );
    ps.step_with_landing(dt, &mut rng, &as_field, travel, 0)
        .expect("walls off: the field target reads");
    let by_field = reads.load(Ordering::SeqCst);
    ps.step_with_landing(dt, &mut rng, &as_collider, travel, 0)
        .expect("walls off: the collider target reads");
    assert!(ps.alive_count() > 0, "the scene holds particles");
    // the walls-off steps read the field (not refused before reading it)
    assert!(by_field > 0, "walls off: the field target read the field");
    assert!(
        reads.load(Ordering::SeqCst) > by_field,
        "walls off: the collider target read the field"
    );

    walls.store(true, Ordering::SeqCst);
    let refused = LandingRefusal::Walled {
        target: 1,
        refusal: NO_CLEARANCE,
    };
    let before = particle_state(&ps);
    for targets in [&as_field, &as_collider] {
        let got = ps.step_with_landing(dt, &mut rng, targets, travel, 0);
        assert_eq!(got.map(|_| ()), Err(refused), "{targets:?}");
        assert_eq!(
            particle_state(&ps),
            before,
            "no particle moved: {targets:?}"
        );
        let got = ps.step_with_run_off(dt, &mut rng, targets, travel, run_off);
        assert_eq!(got.map(|_| ()), Err(refused), "{targets:?}");
        assert_eq!(
            particle_state(&ps),
            before,
            "no particle moved: {targets:?}"
        );
    }
}

/// A landing step reads its collider targets at reach 0 before any particle
/// moves; refused, nothing moved.
#[test]
fn particle_landing_and_run_off_refuse_walls_declared_after_the_collider_was_built() {
    let dt = Fix128::from_ratio(1, 60);
    let travel = Fix128::from_ratio(1, 10);
    let refused = LandingRefusal::Walled {
        target: 0,
        refusal: NO_CLEARANCE,
    };
    let walled = collider(true);
    let mut ps = emitting();
    let mut rng = DeterministicRng::new(1);
    // 60 per second over a step of 1/60 (rounded down in Fix128) adds 1 − a
    // few ulps to the emission accumulator, which keeps its fraction: the first
    // step emits none, the second (2 − a few ulps) emits 1
    let (off, _, reads) = counted_collider();
    for _ in 0..2 {
        ps.step_with_landing(dt, &mut rng, &[LandingTarget::Collider(&off)], travel, 0)
            .expect("walls off");
    }
    assert_eq!(ps.alive_count(), 1, "the second step emitted one particle");
    assert!(
        reads.load(Ordering::SeqCst) > 0,
        "walls off: the step read the field"
    );
    let before = particle_state(&ps);
    let got = ps.step_with_landing(dt, &mut rng, &[LandingTarget::Collider(&walled)], travel, 0);
    assert_eq!(
        got.map(|_| ()),
        Err(refused),
        "the walled collider target is refused"
    );
    assert_eq!(particle_state(&ps), before, "no particle moved");

    let run_off = RunOff {
        drag: Fix128::ONE,
        drip_cos: Fix128::ZERO,
    };
    let got = ps.step_with_run_off(
        dt,
        &mut rng,
        &[LandingTarget::Collider(&walled)],
        travel,
        run_off,
    );
    assert_eq!(got.map(|_| ()), Err(refused));
    assert_eq!(particle_state(&ps), before, "no particle moved");
    assert!(ps
        .step_with_run_off(
            dt,
            &mut rng,
            &[LandingTarget::Collider(&collider(false))],
            travel,
            run_off
        )
        .is_ok());
}

// ---- vehicle road: a refusal the probe makes, not the road's refusal() -----

/// A road whose `refusal()` is the trait's default (`None`) and whose probe is
/// an [`SdfRoad`]'s: with the walls on, only the probe refuses. The update's
/// early `refusal()` read sees nothing, so what keeps the vehicle unwritten is
/// that every wheel is probed before the first write.
struct ProbeRefuses<'a>(SdfRoad<'a>);

impl RoadSurface for ProbeRefuses<'_> {
    fn probe(
        &self,
        origin: Vec3Fix,
        dir: Vec3Fix,
        max_dist: Fix128,
    ) -> Result<Option<GroundHit>, WalledFieldRefusal> {
        self.0.probe(origin, dir, max_dist)
    }
}

/// A road that says it refuses (`refusal()` is `Some`) while its probe still
/// traces the field: the update reads `refusal()` and refuses before it probes.
struct SaysWalled<'a>(SdfRoad<'a>);

impl RoadSurface for SaysWalled<'_> {
    fn refusal(&self) -> Option<WalledFieldRefusal> {
        Some(WALLED)
    }
    fn probe(
        &self,
        origin: Vec3Fix,
        dir: Vec3Fix,
        max_dist: Fix128,
    ) -> Result<Option<GroundHit>, WalledFieldRefusal> {
        self.0.probe(origin, dir, max_dist)
    }
}

fn dry_env(condition: &RoadCondition) -> Environment<'_> {
    Environment {
        condition,
        wind: None,
        time: Fix128::ZERO,
    }
}

/// The chassis velocity, wheel states and engine speed of a vehicle.
fn written(vehicle: &DynamicVehicle, chassis: &RigidBody) -> impl PartialEq + core::fmt::Debug {
    (
        vehicle.wheels.clone(),
        vehicle.engine_rpm,
        chassis.velocity,
        chassis.angular_velocity,
    )
}

#[test]
fn a_vehicle_update_refused_by_the_probe_alone_writes_nothing() {
    let (field, walls) = switchable();
    let road = ProbeRefuses(
        SdfRoad::new(&field, Fix128::from_f64(1e-3), 64).expect("the walls are off at build"),
    );
    let condition = RoadCondition::dry_asphalt();
    let env = dry_env(&condition);
    let dt = Fix128::from_ratio(1, 60);
    let (mut vehicle, mut chassis) = car_over_a_piece();
    vehicle.input.throttle = Fix128::ONE;
    assert_eq!(vehicle.update(&mut chassis, &road, &env, dt), Ok(()));
    let grounded = vehicle.wheels.iter().filter(|w| w.grounded).count();
    println!("wheels grounded over the pieces: {grounded}");
    assert!(grounded > 0, "the probes hit the pieces");
    let before = written(&vehicle, &chassis);
    walls.store(true, Ordering::SeqCst);
    assert_eq!(road.refusal(), None, "only the probe refuses");
    assert_eq!(vehicle.update(&mut chassis, &road, &env, dt), Err(WALLED));
    assert_eq!(written(&vehicle, &chassis), before, "nothing was written");
}

#[test]
fn a_vehicle_update_over_a_road_that_says_it_refuses_writes_nothing() {
    let field = plain();
    let road = SaysWalled(
        SdfRoad::new(&field, Fix128::from_f64(1e-3), 64).expect("the plain wrapper has no walls"),
    );
    // the probe would trace: the refusal comes from refusal() alone
    assert!(road
        .probe(v(0.5, 2.5, 0.5), v(0.0, -1.0, 0.0), Fix128::from_int(4))
        .expect("the probe traces")
        .is_some());
    let condition = RoadCondition::dry_asphalt();
    let env = dry_env(&condition);
    let (mut vehicle, mut chassis) = car();
    vehicle.input.throttle = Fix128::ONE;
    let before = written(&vehicle, &chassis);
    let got = vehicle.update(&mut chassis, &road, &env, Fix128::from_ratio(1, 60));
    assert_eq!(got, Err(WALLED));
    assert_eq!(written(&vehicle, &chassis), before, "nothing was written");
}

/// A flat road whose probe refuses once `allowed` probes have been made: the
/// test sets how many probes of a frame succeed.
struct RefusesAfter {
    allowed: Arc<AtomicU32>,
}

impl RoadSurface for RefusesAfter {
    fn probe(
        &self,
        origin: Vec3Fix,
        dir: Vec3Fix,
        max_dist: Fix128,
    ) -> Result<Option<GroundHit>, WalledFieldRefusal> {
        let left = self.allowed.load(Ordering::SeqCst);
        if left == 0 {
            return Err(WALLED);
        }
        self.allowed.store(left - 1, Ordering::SeqCst);
        FlatGround {
            height: Fix128::ZERO,
        }
        .probe(origin, dir, max_dist)
    }
}

/// Two passenger cars (4 wheels each) at rest above y = 0, 10 m apart.
fn two_car_scenario() -> (Scenario<RefusesAfter>, Arc<AtomicU32>) {
    let allowed = Arc::new(AtomicU32::new(u32::MAX));
    let mut sc = Scenario::new(
        PhysicsWorld::new(PhysicsConfig::default()),
        RefusesAfter {
            allowed: Arc::clone(&allowed),
        },
        RoadCondition::dry_asphalt(),
        Fix128::from_ratio(1, 60),
    );
    for x in [0.0, 10.0] {
        let vehicle = DynamicVehicle::new(DynamicVehicleConfig::passenger_car());
        let chassis = RigidBody::new_dynamic(v(x, 0.6, 0.0), Fix128::from_int(1000));
        sc.add_vehicle(vehicle, chassis);
    }
    (sc, allowed)
}

/// A frame whose second vehicle's probe refuses writes nothing: the first
/// vehicle's 4 probes succeed and the second's first probe is refused, so a
/// scenario that updates the first vehicle before probing the second would
/// have written it. Every vehicle is probed before any is written (and
/// before the frame's inputs are set), so both vehicles, their inputs, the
/// world and the frame are as they were, and the refusal wrote nothing.
#[test]
fn a_scenario_frame_whose_second_vehicle_is_refused_writes_no_vehicle() {
    let (mut sc, allowed) = two_car_scenario();
    let throttle = DriverInput {
        throttle: Fix128::ONE,
        ..DriverInput::default()
    };
    assert_eq!(sc.step(&[throttle, throttle]), Ok(()));
    assert!(sc
        .vehicles
        .iter()
        .all(|v| v.vehicle.wheels.iter().any(|w| w.grounded)));
    let state = sc.world.state_digest();
    let vehicles = sc
        .vehicles
        .iter()
        .map(|v| {
            (
                v.vehicle.wheels.clone(),
                v.vehicle.engine_rpm,
                v.vehicle.input,
            )
        })
        .collect::<Vec<_>>();
    let brake = DriverInput {
        brake: Fix128::ONE,
        ..DriverInput::default()
    };
    allowed.store(4, Ordering::SeqCst);
    let got = sc.step(&[brake, brake]);
    assert_eq!(got, Err(StepError::WalledRoad { refusal: WALLED }));
    assert!(!got.expect_err("refused").wrote_world());
    assert_eq!(
        allowed.load(Ordering::SeqCst),
        0,
        "the first vehicle's 4 probes ran"
    );
    assert_eq!(sc.frame, 1, "the frame did not advance");
    assert_eq!(sc.world.state_digest(), state, "no chassis was written");
    let after = sc
        .vehicles
        .iter()
        .map(|v| {
            (
                v.vehicle.wheels.clone(),
                v.vehicle.engine_rpm,
                v.vehicle.input,
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(after, vehicles, "no vehicle and no input was written");
    // step_with: the control is not called for the refused frame
    allowed.store(4, Ordering::SeqCst);
    let mut called = 0;
    let got = sc.step_with(1, |_, _, _, _| {
        called += 1;
        brake
    });
    assert_eq!(got, Err(StepError::WalledRoad { refusal: WALLED }));
    assert_eq!(called, 0, "no control was asked for a refused frame");
    assert_eq!(sc.world.state_digest(), state);
    // the same frame with every probe allowed runs
    allowed.store(u32::MAX, Ordering::SeqCst);
    assert_eq!(sc.step(&[brake, brake]), Ok(()));
    assert_eq!(sc.frame, 2);
}

/// The frame's own road check: a scenario with no vehicle probes nothing, so
/// only the check made before the frame (the road's `refusal()`) can refuse
/// it. It does, and neither the world nor the frame moves.
#[test]
fn a_scenario_frame_with_no_vehicle_still_refuses_a_walled_road() {
    let (field, walls) = switchable();
    let road =
        SdfRoad::new(&field, Fix128::from_f64(1e-3), 64).expect("the walls are off at build");
    let mut sc = Scenario::new(
        PhysicsWorld::new(PhysicsConfig::default()),
        road,
        RoadCondition::dry_asphalt(),
        Fix128::from_ratio(1, 60),
    );
    sc.world
        .add_body(RigidBody::new_dynamic(v(0.5, 3.0, 0.5), Fix128::ONE));
    assert_eq!(sc.step(&[]), Ok(()));
    walls.store(true, Ordering::SeqCst);
    let state = sc.world.state_digest();
    let got = sc.step(&[]);
    assert_eq!(got, Err(StepError::WalledRoad { refusal: WALLED }));
    assert!(!got.expect_err("refused").wrote_world());
    assert_eq!(sc.frame, 1, "the frame did not advance");
    assert_eq!(sc.world.state_digest(), state, "the world was not stepped");
    assert_eq!(
        sc.run_tracks(&[], 2),
        Err(StepError::WalledRoad { refusal: WALLED })
    );
    assert_eq!(sc.frame, 1);
}

/// The floor `y = 0` with walls `1/2` from it, whose clearance drops to 0
/// once its distance has been read `after` times: a field that changes
/// while a landing step reads it.
struct Lowering {
    reads: AtomicU32,
    after: u32,
    clearance: AtomicU32,
}

impl Lowering {
    fn new(after: u32) -> Self {
        Self {
            reads: AtomicU32::new(0),
            after,
            clearance: AtomicU32::new(0.5_f32.to_bits()),
        }
    }
}

impl SdfField for Lowering {
    fn distance(&self, _x: f32, y: f32, _z: f32) -> f32 {
        if self.reads.fetch_add(1, Ordering::SeqCst) + 1 >= self.after {
            self.clearance.store(0.0_f32.to_bits(), Ordering::SeqCst);
        }
        y
    }
    fn normal(&self, _x: f32, _y: f32, _z: f32) -> (f32, f32, f32) {
        (0.0, 1.0, 0.0)
    }
    fn wall_clearance(&self) -> f32 {
        f32::from_bits(self.clearance.load(Ordering::SeqCst))
    }
}

/// A landing step whose field lowers its clearance to 0 between two of its
/// reads (the check at the start of the step passed): the read after the
/// change is refused (`NoClearance` at the target's index), and the system
/// and the rng are as they were before the call, bit for bit (every read
/// happened on the step's working copy; the copy is dropped). Both the
/// landing step and the run-off step. oracle: the contract "refused before
/// it moved anything" of `LandingRefusal`, read on `state_digest`, which
/// covers every particle, emitter, surface record and the rng.
#[test]
fn a_field_lowered_between_two_reads_of_a_landing_step_leaves_everything_as_it_was() {
    let dt = Fix128::from_ratio(1, 60);
    let travel = Fix128::from_ratio(1, 10);
    let refused = LandingRefusal::Walled {
        target: 0,
        refusal: WalledFieldRefusal::NoClearance { clearance: 0.0 },
    };
    let run_off = RunOff {
        drag: Fix128::ONE,
        drip_cos: Fix128::ZERO,
    };
    for landing in [true, false] {
        let mut ps = emitting();
        let mut rng = DeterministicRng::new(3);
        let still = Lowering::new(u32::MAX);
        for _ in 0..4 {
            let targets = [LandingTarget::Field(&still)];
            if landing {
                ps.step_with_landing(dt, &mut rng, &targets, travel, 0)
                    .expect("the clearance is 1/2");
            } else {
                ps.step_with_run_off(dt, &mut rng, &targets, travel, run_off)
                    .expect("the clearance is 1/2");
            }
        }
        assert!(ps.alive_count() >= 2, "particles in flight");
        // lowered at its first distance read; the next read is refused
        let lowering = Lowering::new(1);
        let targets = [LandingTarget::Field(&lowering)];
        let before = ps.state_digest(&rng);
        let got = if landing {
            ps.step_with_landing(dt, &mut rng, &targets, travel, 0)
                .map(|_| ())
        } else {
            ps.step_with_run_off(dt, &mut rng, &targets, travel, run_off)
                .map(|_| ())
        };
        assert_eq!(got, Err(refused), "landing {landing}");
        assert!(
            lowering.reads.load(Ordering::SeqCst) >= 1,
            "the field was read before the change"
        );
        assert_eq!(
            ps.state_digest(&rng),
            before,
            "landing {landing}: nothing moved, the rng did not advance"
        );
    }
}

/// A landing step of length zero moves nothing, but it still checks its
/// targets first: a field target whose walls were switched on after
/// construction (clearance 0) is refused, by both landing entries, before
/// the zero-length step returns. Without the start check the step would
/// return no events, since nothing is read when nothing moves.
// oracle: reach_refusal's rule at reach 0, scale 1 (NoClearance at clearance
// 0), at the index of the only target
#[test]
fn a_zero_length_landing_step_still_refuses_a_walled_field_target() {
    let (field, walls) = switchable();
    let travel = Fix128::from_ratio(1, 10);
    let run_off = RunOff {
        drag: Fix128::ONE,
        drip_cos: Fix128::ZERO,
    };
    let targets = [LandingTarget::Field(&field)];
    let mut ps = emitting();
    let mut rng = DeterministicRng::new(1);
    assert_eq!(
        ps.step_with_landing(Fix128::ZERO, &mut rng, &targets, travel, 0),
        Ok(vec![]),
        "walls off: a zero-length step reports no landing"
    );
    walls.store(true, Ordering::SeqCst);
    let refused = LandingRefusal::Walled {
        target: 0,
        refusal: NO_CLEARANCE,
    };
    let mut compared = 0;
    let got = ps.step_with_landing(Fix128::ZERO, &mut rng, &targets, travel, 0);
    assert_eq!(got.map(|_| ()), Err(refused), "landing");
    compared += 1;
    let got = ps.step_with_run_off(Fix128::ZERO, &mut rng, &targets, travel, run_off);
    assert_eq!(got.map(|_| ()), Err(refused), "run-off");
    compared += 1;
    assert_eq!(compared, 2);
}

/// The world ray caster checks every SDF collider before the cast, and the
/// cast can end before it reads one: `any` stops at a body it hits first,
/// and a ray with no direction reads nothing. Both still refuse a collider
/// whose walls were switched on after it was added (clearance 0).
// oracle: reach_refusal's rule at reach 0 for SDF collider 0; the body is a
// unit sphere at x = 2 on the ray from the origin along +x (hit at t = 1)
#[test]
fn a_ray_that_reads_no_sdf_collider_still_refuses_a_walled_one() {
    let refused = WalledQueryRefusal {
        collider: 0,
        refusal: NO_CLEARANCE,
    };
    let (o, d, t) = (origin(), v(1.0, 0.0, 0.0), Fix128::from_int(10));
    let none = Vec3Fix::ZERO;
    let mut w = world(false);
    w.add_body_with_radius(RigidBody::new_static(v(2.0, 0.0, 0.0)), Fix128::ONE);
    let caster = w.ray_caster(RayFilter::default());
    // walls off: the body is hit first, and an empty ray hits nothing
    assert_eq!(caster.any(o, d, t), Ok(true));
    assert_eq!(caster.closest(o, none, t), Ok(None));
    assert_eq!(caster.all(o, none, t), Ok(vec![]));
    assert_eq!(caster.any(o, none, t), Ok(false));

    let mut w = world(true);
    w.add_body_with_radius(RigidBody::new_static(v(2.0, 0.0, 0.0)), Fix128::ONE);
    let caster = w.ray_caster(RayFilter::default());
    assert_eq!(caster.any(o, d, t), Err(refused), "a body hit first");
    assert_eq!(caster.closest(o, none, t), Err(refused), "no direction");
    assert_eq!(caster.all(o, none, t), Err(refused), "no direction");
    assert_eq!(caster.any(o, none, t), Err(refused), "no direction");
}

/// A query target that answers "occupied" once and "free" ever after: the
/// landing step finds the crossing at the first sample, then asks about the
/// same point again and is told it is free. That target gives no surface to
/// land on, so the step is refused (`ProbeChanged`, naming the target) with
/// nothing moved, by both landing entries.
// oracle: the refusal names target 0; the particles' state (position and
// velocity) is bit-equal before and after the refused step
#[test]
fn a_target_that_changes_its_answer_about_a_point_is_refused() {
    let dt = Fix128::from_ratio(1, 60);
    let travel = Fix128::from_ratio(1, 10);
    let run_off = RunOff {
        drag: Fix128::ONE,
        drip_cos: Fix128::ZERO,
    };
    let mut ps = emitting();
    let mut rng = DeterministicRng::new(1);
    let free = |_: Vec3Fix| -> Option<Vec3Fix> { None };
    // 60 a second times 1/60 rounded down is just under one particle a step
    for _ in 0..2 {
        ps.step_with_landing(dt, &mut rng, &[LandingTarget::Query(&free)], travel, 0)
            .expect("a free query refuses nothing");
    }
    assert!(ps.alive_count() > 0, "the scene holds particles");
    let before = particle_state(&ps);
    let mut compared = 0;
    for run_off_step in [false, true] {
        let answered = AtomicBool::new(false);
        let once = |p: Vec3Fix| -> Option<Vec3Fix> {
            (!answered.swap(true, Ordering::SeqCst)).then_some(p)
        };
        let targets = [LandingTarget::Query(&once)];
        let got = if run_off_step {
            ps.step_with_run_off(dt, &mut rng, &targets, travel, run_off)
                .map(|_| ())
        } else {
            ps.step_with_landing(dt, &mut rng, &targets, travel, 0)
                .map(|_| ())
        };
        assert!(
            matches!(got, Err(LandingRefusal::ProbeChanged { target: 0, .. })),
            "run-off {run_off_step}: {got:?}"
        );
        assert_eq!(
            particle_state(&ps),
            before,
            "run-off {run_off_step}: nothing moved"
        );
        compared += 1;
    }
    assert_eq!(compared, 2);
}
