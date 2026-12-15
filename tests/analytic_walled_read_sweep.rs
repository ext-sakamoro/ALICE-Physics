//! Every read of every entry is checked by itself: the field numbers its
//! reads, and for each read `k` of an entry the walls are turned on just
//! before that read, so only the check right before it can refuse.
//!
//! The field, `Numbered`, is the floor `y = 0`. An entry is run once with the
//! walls never on, which counts its reads `n` and has to succeed; then `n`
//! more times, the walls on from just after read `k - 1` until read `k` is
//! made. A read whose check is missing is made, the walls go off again, and
//! that run ends in `Ok`. A refused run has to have made exactly `k` reads:
//! nothing is read after a refusal.
//!
//! With walls of clearance 0 any read is refused. With a small positive
//! clearance a point read (reach 0) is trusted and a read used further out is
//! refused with its reach, so the same sweep holds the reach of every entry
//! that uses the distance away from the point: a reach passed as 0, or left
//! out, ends in `Ok`.
//!
//! The read counts and reaches are written from each entry's documentation in
//! a comment at the case.
//!
//! Author: Moroya Sakamoto

use alice_physics_core::character::CharacterController;
use alice_physics_core::cloth::Cloth;
use alice_physics_core::deformable::DeformableBody;
use alice_physics_core::erosion::{ErosionConfig, ErosionModifier};
use alice_physics_core::fluid::{Fluid, FluidConfig, FluidSdfStepRefusal, FluidStepRefusal};
use alice_physics_core::fluid_boundary_map::BoundaryMap;
use alice_physics_core::gpu_sdf::{
    execute_batch_cpu, CollisionRadiusRefusal, GpuDispatchConfig, GpuSdfBatch,
};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
#[cfg(feature = "mpm2d")]
use alice_physics_core::mpm2d::{Mpm2d, Mpm2dConfig, Mpm2dError, Mpm2dMaterial, Mpm2dModel};
use alice_physics_core::particle::{
    LandingRefusal, LandingTarget, Particle, ParticleEmitter, ParticleSystem, RunOff,
};
use alice_physics_core::rng::DeterministicRng;
use alice_physics_core::sdf_adaptive::{AdaptiveConfig, AdaptiveSdfEvaluator};
use alice_physics_core::sdf_ccd::{ray_march_sdf, sphere_trace_sdf, SdfCcdConfig};
use alice_physics_core::sdf_character::SdfCharacter;
use alice_physics_core::sdf_collider::{
    collide_aabb_sdf, collide_capsule_sdf, collide_sphere_sdf, SdfCollider, SdfField,
    WalledFieldRefusal,
};
use alice_physics_core::sdf_destruction::DestructibleSdf;
use alice_physics_core::sdf_fem_mesh::generate_marching_tets;
use alice_physics_core::sdf_force::{compute_sdf_force, SdfForceType};
use alice_physics_core::sdf_manifold::{generate_sdf_manifold, ManifoldConfig};
use alice_physics_core::sdf_sph::{SphConfig, SphParticle, SphSolver};
use alice_physics_core::sdf_wind_field::SdfWindField;
use alice_physics_core::shape::Shape;
use alice_physics_core::shape_raycast::RayFilter;
use alice_physics_core::solver::{PhysicsConfig, PhysicsWorld, RigidBody};
use alice_physics_core::thick_chain::{
    ThickChain, ThickChainConfig, ThickChainError, ThickChainFit, ThickChainStretch,
};
use alice_physics_core::thin_wall::{
    analyze_thickness, analyze_thickness_grid, measure_thickness_at, sample_surface_points,
    ThinWallConfig,
};
use alice_physics_core::vehicle_dynamics::surface::{RoadSurface, SdfRoad};
use alice_physics_core::world_shape_query::WalledQueryRefusal;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

/// No walls
const OPEN: f32 = f32::INFINITY;
/// `usize::MAX` reads are never made: the walls stay off
const NEVER: usize = usize::MAX;

/// The floor `y = 0`, its reads numbered. Its clearance is `shut` after
/// `shut_at` reads and until the next one, `open` the rest of the time.
struct Numbered {
    state: Arc<State>,
    open: f32,
    shut: f32,
    shut_at: usize,
}

#[derive(Default)]
struct State {
    armed: AtomicBool,
    reads: AtomicUsize,
}

impl State {
    /// Count from here (what built the scene is not part of the entry)
    fn start(&self) {
        self.reads.store(0, Ordering::SeqCst);
        self.armed.store(true, Ordering::SeqCst);
    }
    fn reads(&self) -> usize {
        self.reads.load(Ordering::SeqCst)
    }
    fn read(&self) {
        self.reads.fetch_add(1, Ordering::SeqCst);
    }
}

impl SdfField for Numbered {
    fn distance(&self, _x: f32, y: f32, _z: f32) -> f32 {
        self.state.read();
        y
    }
    fn normal(&self, _x: f32, _y: f32, _z: f32) -> (f32, f32, f32) {
        self.state.read();
        (0.0, 1.0, 0.0)
    }
    /// One call, one read
    fn distance_and_normal(&self, _x: f32, y: f32, _z: f32) -> (f32, (f32, f32, f32)) {
        self.state.read();
        (y, (0.0, 1.0, 0.0))
    }
    /// A wall every unit along any direction
    fn step_limit(&self, _x: f32, _y: f32, _z: f32, _dx: f32, _dy: f32, _dz: f32) -> f32 {
        self.state.read();
        1.0
    }
    fn wall_clearance(&self) -> f32 {
        if self.state.armed.load(Ordering::SeqCst) && self.state.reads() == self.shut_at {
            self.shut
        } else {
            self.open
        }
    }
}

type Refused = Result<(), WalledFieldRefusal>;

/// Run `entry` unarmed (it has to succeed), then once for each of its reads
/// with the clearance at `shut` just before that read: the answer per read.
/// Entries with more than 600 reads are swept over the first and last 300.
fn sweep_open(
    open: f32,
    shut: f32,
    entry: &dyn Fn(Numbered, &State) -> Refused,
) -> (usize, Vec<Refused>) {
    sweep_with(open, shut, true, entry)
}

/// [`sweep`] for an entry that may refuse after the read it refuses for (an
/// answer kept with a distance and used later)
fn sweep_made(shut: f32, entry: &dyn Fn(Numbered, &State) -> Refused) -> (usize, Vec<Refused>) {
    sweep_with(OPEN, shut, false, entry)
}

fn sweep_with(
    open: f32,
    shut: f32,
    at_once: bool,
    entry: &dyn Fn(Numbered, &State) -> Refused,
) -> (usize, Vec<Refused>) {
    let run = |shut_at: usize| {
        let state = Arc::new(State::default());
        let field = Numbered {
            state: Arc::clone(&state),
            open,
            shut,
            shut_at,
        };
        let got = entry(field, &state);
        (got, state.reads())
    };
    let (got, reads) = run(NEVER);
    assert_eq!(got, Ok(()), "the entry runs when its field stays open");
    assert!(reads > 0, "the entry reads the field");
    let mut answers = Vec::new();
    for k in (0..reads).filter(|k| reads <= 600 || *k < 300 || *k >= reads - 300) {
        let (got, made) = run(k);
        if at_once && got.is_err() {
            assert_eq!(made, k, "read {k} was refused: nothing is read after it");
        }
        answers.push(got);
    }
    (reads, answers)
}

fn sweep(shut: f32, entry: &dyn Fn(Numbered, &State) -> Refused) -> (usize, Vec<Refused>) {
    sweep_open(OPEN, shut, entry)
}

/// Every read of `entry` is refused when the clearance is 0 at it, with the
/// refusal `want`; returns the number of reads
fn every_read_refused(
    want: WalledFieldRefusal,
    entry: &dyn Fn(Numbered, &State) -> Refused,
) -> usize {
    let (reads, answers) = sweep(0.0, entry);
    for (k, got) in answers.iter().enumerate() {
        assert_eq!(*got, Err(want), "answer {k} of {reads} reads");
    }
    reads
}

/// Every read of `entry` is used out to its reach: with a clearance of
/// `1/1024` it is refused with the reach given for it. `reach(k)` is the
/// reach of read `k`, 0 for a point read (which is made).
fn every_read_reaches(reach: &dyn Fn(usize) -> f32, entry: &dyn Fn(Numbered, &State) -> Refused) {
    every_read_reaches_past(1.0 / 1024.0, reach, entry);
}

/// [`every_read_reaches`] with the clearance given, for a reach under `1/1024`
fn every_read_reaches_past(
    clearance: f32,
    reach: &dyn Fn(usize) -> f32,
    entry: &dyn Fn(Numbered, &State) -> Refused,
) {
    let (_, answers) = sweep(clearance, entry);
    for (k, got) in answers.iter().enumerate() {
        let r = reach(k);
        let want = if r > clearance {
            Err(WalledFieldRefusal::ReachOverClearance {
                reach: r,
                clearance,
            })
        } else {
            Ok(())
        };
        assert_eq!(*got, want, "read {k}");
    }
}

const NO_CLEARANCE: WalledFieldRefusal = WalledFieldRefusal::NoClearance { clearance: 0.0 };
/// The refusal of an entry that takes no field with walls at all
const WALLED: WalledFieldRefusal = WalledFieldRefusal::Walled { clearance: 0.0 };

fn v3(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(
        Fix128::from_f64(x),
        Fix128::from_f64(y),
        Fix128::from_f64(z),
    )
}

fn half() -> Fix128 {
    Fix128::from_ratio(1, 2)
}

fn down() -> Vec3Fix {
    Vec3Fix::from_int(0, -1, 0)
}

fn dt() -> Fix128 {
    Fix128::from_ratio(1, 60)
}

fn collider(f: Numbered) -> SdfCollider {
    SdfCollider::new_static(Box::new(f), Vec3Fix::ZERO, QuatFix::IDENTITY).expect("open")
}

/// The refusal inside the refusal of collider 0
fn of_collider(e: WalledQueryRefusal) -> WalledFieldRefusal {
    assert_eq!(e.collider, 0);
    e.refusal
}

// ---------------------------------------------------------------------------
// Solvers that step against colliders: a particle under the floor reads the
// distance, then the normal. No gravity and one substep, so `p` particles
// make `2 p` reads.
// ---------------------------------------------------------------------------

/// 3 x 3 particles, all under the floor, at thickness `thickness`
fn cloth(thickness: Fix128) -> impl Fn(Numbered, &State) -> Refused {
    move |f, state| {
        let floors = [collider(f)];
        let mut c = Cloth::new_grid(
            Vec3Fix::from_int(0, -5, 0),
            Fix128::ONE,
            Fix128::ONE,
            3,
            3,
            Fix128::from_ratio(1, 100),
        );
        c.config.gravity = Vec3Fix::ZERO;
        c.config.substeps = 1;
        c.config.thickness = thickness;
        state.start();
        c.step_with_sdf(dt(), &floors).map_err(of_collider)
    }
}

#[test]
fn every_read_of_a_cloth_step_is_checked() {
    assert_eq!(every_read_refused(NO_CLEARANCE, &cloth(half())), 18);
    // a contact is a distance under the thickness
    every_read_reaches(&|_| 0.5, &cloth(half()));
}

/// The 8 corners of a cube under the floor; the reads are point reads
#[test]
fn every_read_of_a_deformable_step_is_checked() {
    let entry = |f: Numbered, state: &State| {
        let floors = [collider(f)];
        let mut d = DeformableBody::new_cube(Vec3Fix::from_int(0, -5, 0), half(), Fix128::ONE);
        d.config.gravity = Vec3Fix::ZERO;
        d.config.substeps = 1;
        state.start();
        d.step_with_sdf(dt(), &floors).map_err(of_collider)
    };
    assert_eq!(every_read_refused(NO_CLEARANCE, &entry), 16);
    every_read_reaches(&|_| 0.0, &entry);
}

/// Two particles outside a container (over the floor, whose inside is below
/// it), too far apart to interact
#[test]
fn every_read_of_a_fluid_container_is_checked() {
    let entry = |f: Numbered, state: &State| {
        let floors = [collider(f)];
        let config = FluidConfig {
            substeps: 1,
            gravity: Vec3Fix::ZERO,
            ..FluidConfig::default()
        };
        let mut fluid = Fluid::new(vec![v3(0.0, 1.0, 0.0), v3(50.0, 1.0, 0.0)], config);
        state.start();
        fluid.step_with_sdf(dt(), &floors).map_err(|e| match e {
            FluidSdfStepRefusal::Collider(c) => of_collider(c),
            FluidSdfStepRefusal::Body(b) => panic!("no solid was added: {b:?}"),
            FluidSdfStepRefusal::NonPositiveDt(t) => panic!("dt {t:?} is positive"),
        })
    };
    assert_eq!(every_read_refused(NO_CLEARANCE, &entry), 4);
    every_read_reaches(&|_| 0.0, &entry);
}

/// Water falling onto a solid: each contact reads the solid's distance and
/// normal. A static solid and one in a body frame are two code paths.
#[test]
fn every_read_of_a_fluid_solid_is_checked() {
    for moving in [false, true] {
        let entry = |f: Numbered, state: &State| {
            let (lo, hi) = (v3(-0.3, -0.3, -0.3), v3(0.3, 0.3, 0.3));
            let config = FluidConfig {
                substeps: 1,
                ..FluidConfig::default()
            };
            let mut fluid = Fluid::new(vec![v3(0.0, 0.005, 0.0), v3(0.1, 0.005, 0.0)], config);
            for vel in &mut fluid.velocities {
                *vel = v3(0.0, -2.0, 0.0);
            }
            let solid = collider(f);
            let mut fluid = if moving {
                fluid.with_body_in_frame(solid, lo, hi).expect("open")
            } else {
                fluid.with_sdf_body(solid, lo, hi).expect("open")
            };
            state.start();
            fluid.step(dt()).map_err(|e| match e {
                FluidStepRefusal::Body(b) => {
                    assert_eq!(b.body, 0);
                    b.refusal
                }
                FluidStepRefusal::NonPositiveDt(t) => panic!("dt {t:?} is positive"),
            })
        };
        let reads = every_read_refused(NO_CLEARANCE, &entry);
        assert!(reads >= 4, "moving {moving}: both particles cross: {reads}");
    }
}

/// A container and a solid refused at a read of the same step: the container's
/// refusal is returned, and the solid's is not left for the next step, which
/// runs once both fields are open again
#[test]
fn a_fluid_step_returns_the_containers_refusal_and_keeps_none() {
    let states = [Arc::new(State::default()), Arc::new(State::default())];
    let field = |k: usize, shut_at: usize| Numbered {
        state: Arc::clone(&states[k]),
        open: OPEN,
        shut: 0.0,
        shut_at,
    };
    let water = |solid: Numbered| {
        let config = FluidConfig {
            substeps: 1,
            ..FluidConfig::default()
        };
        let mut fluid = Fluid::new(vec![v3(0.0, 0.005, 0.0)], config);
        fluid.velocities[0] = v3(0.0, -2.0, 0.0);
        let (lo, hi) = (v3(-0.3, -0.3, -0.3), v3(0.3, 0.3, 0.3));
        fluid.with_sdf_body(collider(solid), lo, hi).expect("open")
    };
    // the solid alone, refused at its second read
    let mut fluid = water(field(1, 1));
    states[1].start();
    assert!(matches!(
        fluid.step_with_sdf(dt(), &[]),
        Err(FluidSdfStepRefusal::Body(b)) if b.refusal == NO_CLEARANCE
    ));
    // with a container too, whose inside is below `y = -1`: the drop is out of
    // it, so it reads a normal after the distance, refused as well
    states[1].armed.store(false, Ordering::SeqCst);
    let mut fluid = water(field(1, 1));
    let container =
        SdfCollider::new_static(Box::new(field(0, 1)), v3(0.0, -1.0, 0.0), QuatFix::IDENTITY);
    let floors = [container.expect("open")];
    states.iter().for_each(|s| s.start());
    let got = fluid.step_with_sdf(dt(), &floors);
    assert_eq!(
        (states[0].reads(), states[1].reads()),
        (1, 1),
        "both were refused during the step"
    );
    assert_eq!(
        got,
        Err(FluidSdfStepRefusal::Collider(WalledQueryRefusal {
            collider: 0,
            refusal: NO_CLEARANCE
        }))
    );
    // both open again
    states.iter().for_each(|s| s.read());
    assert_eq!(fluid.step_with_sdf(dt(), &floors), Ok(()));
}

// ---------------------------------------------------------------------------
// Contacts and manifolds
// ---------------------------------------------------------------------------

/// A sphere of radius 1/2 centred 1/4 above the floor touches it: a distance
/// and a normal at the centre, then at each of the 5 x 5 samples, all at the
/// centre's height
#[test]
fn every_read_of_a_manifold_is_checked() {
    let entry = |f: Numbered, state: &State| {
        let floor = collider(f);
        let config = ManifoldConfig {
            samples_per_axis: 5,
            ..ManifoldConfig::default()
        };
        state.start();
        generate_sdf_manifold(v3(0.0, 0.25, 0.0), half(), &floor, &config).map(|_| ())
    };
    assert_eq!(every_read_refused(NO_CLEARANCE, &entry), 2 + 2 * 25);
    every_read_reaches(&|_| 0.5, &entry);
}

/// A negative `min_depth` keeps samples up to that far outside the sphere, so
/// their distances are used up to `1/2 + 1/4`; the centre's only up to 1/2
#[test]
fn a_manifold_that_keeps_samples_outside_reads_that_much_further() {
    let entry = |f: Numbered, state: &State| {
        let floor = collider(f);
        let config = ManifoldConfig {
            min_depth: -0.25,
            ..ManifoldConfig::default()
        };
        state.start();
        generate_sdf_manifold(v3(0.0, 0.25, 0.0), half(), &floor, &config).map(|_| ())
    };
    every_read_reaches(&|k| if k < 2 { 0.5 } else { 0.75 }, &entry);
}

/// A sphere of radius 1/2 centred 1/4 above the floor
#[test]
fn every_read_of_a_sphere_contact_is_checked() {
    let entry = |f: Numbered, state: &State| {
        let floor = collider(f);
        state.start();
        collide_sphere_sdf(v3(0.0, 0.25, 0.0), half(), &floor).map(|_| ())
    };
    assert_eq!(every_read_refused(NO_CLEARANCE, &entry), 2);
    every_read_reaches(&|_| 0.5, &entry);
}

/// A capsule lying 1/4 above the floor, radius 1/2: every sample sphere of it
/// touches, a distance and a normal each
#[test]
fn every_read_of_a_capsule_contact_is_checked() {
    let entry = |f: Numbered, state: &State| {
        let floor = collider(f);
        state.start();
        collide_capsule_sdf(v3(-1.0, 0.25, 0.0), v3(1.0, 0.25, 0.0), half(), &floor).map(|_| ())
    };
    let reads = every_read_refused(NO_CLEARANCE, &entry);
    assert!(reads >= 4 && reads % 2 == 0, "{reads}");
    every_read_reaches(&|_| 0.5, &entry);
}

/// A box under the floor: each of its sample points is inside, a distance and
/// a normal each, read at points
#[test]
fn every_read_of_a_box_contact_is_checked() {
    let entry = |f: Numbered, state: &State| {
        let floor = collider(f);
        state.start();
        collide_aabb_sdf(v3(-1.0, -3.0, -1.0), v3(1.0, -1.0, 1.0), &floor).map(|_| ())
    };
    assert_eq!(every_read_refused(NO_CLEARANCE, &entry), 2 * 27);
    every_read_reaches(&|_| 0.0, &entry);
}

/// One world step of a body of `shape` sunk into the floor, falling at 1: the
/// reads it made and those, with the clearance at `shut` before them, that
/// were not refused. The step returns the refusal or keeps it as the world's
/// fault.
fn unrefused_in_a_world_step(shape: &Shape, shut: f32) -> (usize, Vec<usize>) {
    let run = |shut_at: usize| {
        let state = Arc::new(State::default());
        let mut w = PhysicsWorld::new(PhysicsConfig::default());
        w.add_sdf_collider(collider(Numbered {
            state: Arc::clone(&state),
            open: OPEN,
            shut,
            shut_at,
        }))
        .expect("open");
        let body = w
            .add_shaped_body(shape, Fix128::ONE, v3(0.0, 0.25, 0.0))
            .expect("the shape has a mass");
        w.bodies[body].velocity = down();
        state.start();
        let got = w.step(dt());
        (got.is_err() || w.fault().is_some(), state.reads())
    };
    let (refused, reads) = run(NEVER);
    assert!(!refused, "an open floor refuses nothing");
    (reads, (0..reads).filter(|k| !run(*k).0).collect())
}

/// A cylinder's contact reads the normal at the centre and at each support
/// point, and the distance and normal there; a box's reads its points
#[test]
fn every_read_of_a_shaped_body_in_a_world_step_is_checked() {
    let shapes = [
        Shape::Cylinder {
            radius: half(),
            half_height: half(),
        },
        Shape::Box {
            half_extents: Vec3Fix::new(half(), half(), half()),
        },
    ];
    for shape in shapes {
        let (reads, missed) = unrefused_in_a_world_step(&shape, 0.0);
        assert!(reads >= 3, "{shape:?}: {reads}");
        assert_eq!(missed, Vec::<usize>::new(), "{shape:?}: of {reads} reads");
        // the points are read within the speculative margin, at least
        // `|g| dt h` (3.5e-4 at the default 8 substeps) whatever the speed,
        // so a clearance of 1e-5 refuses every one of them too
        let (reads, missed) = unrefused_in_a_world_step(&shape, 1.0e-5);
        assert_eq!(missed, Vec::<usize>::new(), "{shape:?}: of {reads} reads");
    }
}

// ---------------------------------------------------------------------------
// Marches from 2 above the floor, straight down, full steps
// ---------------------------------------------------------------------------

fn full_steps() -> SdfCcdConfig {
    SdfCcdConfig {
        step_safety: 1.0,
        ..SdfCcdConfig::default()
    }
}

fn ray(f: Numbered, state: &State) -> Refused {
    let floor = collider(f);
    state.start();
    ray_march_sdf(
        v3(0.0, 2.0, 0.0),
        down(),
        Fix128::from_int(10),
        &floor,
        &full_steps(),
    )
    .map(|hit| assert!(hit.is_some(), "the floor is hit"))
}

/// A sphere of radius 1/2, 1.5 from touching
fn sphere(f: Numbered, state: &State) -> Refused {
    let floor = collider(f);
    state.start();
    sphere_trace_sdf(
        v3(0.0, 2.0, 0.0),
        Vec3Fix::from_int(0, -3, 0),
        half(),
        &floor,
        &full_steps(),
    )
    .map(|hit| assert!(hit.is_some(), "the floor is hit"))
}

/// Without walls: the distance at 2, the distance at the floor, the normal.
/// With walls of clearance 1 a step is at most the limit 1: distance and
/// limit twice, then the distance and the normal at the floor.
#[test]
fn every_read_of_a_march_is_checked() {
    assert_eq!(every_read_refused(NO_CLEARANCE, &ray), 3);
    assert_eq!(every_read_refused(NO_CLEARANCE, &sphere), 3);
    for entry in [&ray as &dyn Fn(Numbered, &State) -> Refused, &sphere] {
        let (reads, answers) = sweep_open(1.0, 0.0, entry);
        assert_eq!(reads, 6);
        assert_eq!(answers, vec![Err(NO_CLEARANCE); 6]);
    }
    // the sphere's surface is 1/2 from the point it reads; a ray reads points
    every_read_reaches(&|_| 0.5, &sphere);
    // on a field with walls from the start each read is refused by its own
    // check (without them the limit's question comes first after a distance)
    let small = 1.0 / 1024.0;
    let (_, answers) = sweep_open(1.0, small, &sphere);
    let over = WalledFieldRefusal::ReachOverClearance {
        reach: 0.5,
        clearance: small,
    };
    assert_eq!(answers, vec![Err(over); 6]);
    let (_, answers) = sweep_open(1.0, small, &ray);
    assert_eq!(answers, vec![Ok(()); 6], "a ray's reads are point reads");
}

/// The road's trace: the distance at the origin, again at the first step, and
/// at the floor, each with its normal in one call
#[test]
fn every_read_of_a_road_probe_is_checked() {
    let entry = |f: Numbered, state: &State| {
        let road = SdfRoad::new(&f, Fix128::from_ratio(1, 1000), 64).expect("open");
        state.start();
        road.probe(v3(0.0, 2.0, 0.0), down(), Fix128::from_int(10))
            .map(|hit| assert!(hit.is_some(), "the floor is hit"))
    };
    assert_eq!(every_read_refused(WALLED, &entry), 3);
}

// ---------------------------------------------------------------------------
// Thin walls, over a solid that goes down for ever. The measure doubles its
// distance from the start offset 0.01 until it passes the 3 it may go.
// ---------------------------------------------------------------------------

fn three_deep() -> ThinWallConfig {
    ThinWallConfig {
        max_march_distance_mm: Fix128::from_int(3),
        start_offset_mm: 0.01,
        ..ThinWallConfig::default()
    }
}

/// From 1 above the floor: the approach reads 1 and then 0; 2 are left, and
/// `0.01 · 2⁷ < 2 < 0.01 · 2⁸`, so the march reads 8 times
#[test]
fn every_read_of_a_thickness_measure_is_checked() {
    let from = v3(0.0, 1.0, 0.0);
    let measure = |f: Numbered, state: &State| {
        state.start();
        measure_thickness_at(&f, from, (0.0, 1.0, 0.0), &three_deep()).map(|_| ())
    };
    assert_eq!(every_read_refused(WALLED, &measure), 10);
    // for each of two points the normal, then the same
    let analyse = |f: Numbered, state: &State| {
        state.start();
        analyze_thickness(&f, &[from, from], &three_deep()).map(|_| ())
    };
    assert_eq!(every_read_refused(WALLED, &analyse), 2 * 11);
}

/// The line of points `y = -1, 0, 1`: 3 lines of one point along X, one line
/// of 3 along Y, 3 lines of one along Z. The one crossing is found at `y = 0`:
/// its normal, the approach's one read, and `0.01 · 2⁸ < 3 < 0.01 · 2⁹` makes
/// the march 9.
#[test]
fn every_read_of_a_surface_sampling_is_checked() {
    let (lo, hi) = (v3(0.0, -1.0, 0.0), v3(0.0, 1.0, 0.0));
    let sample = |f: Numbered, state: &State| {
        state.start();
        sample_surface_points(&f, lo, hi, Fix128::ONE).map(|p| assert_eq!(p.len(), 1))
    };
    assert_eq!(every_read_refused(NO_CLEARANCE, &sample), 9);
    let grid = |f: Numbered, state: &State| {
        state.start();
        analyze_thickness_grid(&f, lo, hi, Fix128::ONE, &three_deep()).map(|_| ())
    };
    let (reads, answers) = sweep(0.0, &grid);
    assert_eq!(reads, 9 + 1 + 1 + 9);
    for (k, got) in answers.iter().enumerate() {
        // the sampling reads points; the measure takes no walls; the first
        // read is after the entry's own question
        let want = if (1..9).contains(&k) {
            NO_CLEARANCE
        } else {
            WALLED
        };
        assert_eq!(*got, Err(want), "read {k}");
    }
}

/// The clearance is 1/2, under the step 1, at one sample only. The samples on
/// either side of the crossing (`y = -1` and `y = 0` on the Y line) make the
/// point, so each of them refuses by its own answer, read with its distance;
/// at any other sample it changes nothing. With the box from `y = -1` the
/// crossing starts at the line's first sample, from `y = -2` at its second.
#[test]
fn a_crossing_is_refused_by_what_either_of_its_samples_answered() {
    for bottom in [1_usize, 2] {
        let (lo, hi) = (v3(0.0, -(bottom as f64), 0.0), v3(0.0, 1.0, 0.0));
        let (reads, answers) = sweep_made(0.5, &|f, state| {
            state.start();
            sample_surface_points(&f, lo, hi, Fix128::ONE).map(|_| ())
        });
        // the box has `bottom + 2` points: one X line through each, one Y
        // line over them, one Z line through each
        let points = bottom + 2;
        assert_eq!(reads, 3 * points);
        let before = points + bottom - 1;
        for (k, got) in answers.iter().enumerate() {
            let want = if k == before || k == before + 1 {
                Err(WalledFieldRefusal::ReachOverClearance {
                    reach: 1.0,
                    clearance: 0.5,
                })
            } else {
                Ok(())
            };
            assert_eq!(*got, want, "from {bottom} below: sample {k}");
        }
    }
}

/// A surface point is interpolated on a segment of length 1 from both its
/// ends, so a clearance of 1 is enough and 1/2 is not
#[test]
fn a_surface_point_is_interpolated_only_within_the_clearance() {
    let (lo, hi) = (v3(0.0, -1.0, 0.0), v3(0.0, 1.0, 0.0));
    let at = |clearance: f32| {
        let f = Numbered {
            state: Arc::default(),
            open: clearance,
            shut: clearance,
            shut_at: NEVER,
        };
        sample_surface_points(&f, lo, hi, Fix128::ONE).map(|p| p.len())
    };
    assert_eq!(at(1.0), Ok(1));
    assert_eq!(
        at(0.5),
        Err(WalledFieldRefusal::ReachOverClearance {
            reach: 1.0,
            clearance: 0.5
        })
    );
}

/// The entries that take a field with walls only at a clearance, or not at
/// all, ask at their start: they refuse it also when the rest of the call
/// would read nothing (no displacement, no direction, no iteration, an empty
/// grid, no point), and read nothing
#[test]
fn an_entry_refuses_its_field_before_it_finds_nothing_to_read() {
    type Entry = fn(Numbered, &State) -> Refused;
    let cases: [(&str, WalledFieldRefusal, Entry); 10] = [
        ("density map", WALLED, |f, state| {
            let (o, i) = (Vec3Fix::ZERO, Fix128::ONE);
            let solid = collider(f);
            state.start();
            BoundaryMap::from_sdf(&solid, o, o, Fix128::ZERO, i, i).map(|_| ())
        }),
        ("thickness along no direction", WALLED, |f, state| {
            state.start();
            measure_thickness_at(&f, Vec3Fix::ZERO, (0.0, 0.0, 0.0), &three_deep()).map(|_| ())
        }),
        ("thickness of no point", WALLED, |f, state| {
            state.start();
            analyze_thickness(&f, &[], &three_deep()).map(|_| ())
        }),
        ("thickness on no grid", WALLED, |f, state| {
            let o = Vec3Fix::ZERO;
            state.start();
            analyze_thickness_grid(&f, o, o, Fix128::ZERO, &three_deep()).map(|_| ())
        }),
        ("ray along no direction", NO_CLEARANCE, |f, state| {
            let (o, far) = (Vec3Fix::ZERO, Fix128::ONE);
            let floor = collider(f);
            state.start();
            ray_march_sdf(o, o, far, &floor, &full_steps()).map(|_| ())
        }),
        ("sphere that stays", NO_CLEARANCE, |f, state| {
            let o = Vec3Fix::ZERO;
            let floor = collider(f);
            state.start();
            sphere_trace_sdf(o, o, half(), &floor, &full_steps()).map(|_| ())
        }),
        ("road probe of no length", WALLED, |f, state| {
            let road = SdfRoad::new(&f, Fix128::ONE, 64).expect("open");
            state.start();
            road.probe(Vec3Fix::ZERO, down(), -Fix128::ONE).map(|_| ())
        }),
        ("sphere cast of no length", WALLED, |f, state| {
            let w = world_of([collider(f)]);
            let (o, none) = (Vec3Fix::ZERO, Fix128::ZERO);
            state.start();
            w.cast_sphere(o, half(), down(), none, &RayFilter::default())
                .map(|_| ())
                .map_err(of_collider)
        }),
        ("stretch of a link of no length", WALLED, |f, state| {
            let mut chain = chain_at_rest(ThickChainFit::Conforming);
            let x = chain.positions()[1];
            chain.set_position(0, x);
            state.start();
            match chain.free_stretch(0, &f) {
                Err(ThickChainError::WalledField) => Err(WALLED),
                other => panic!("{other:?}"),
            }
        }),
        ("chain in no time", WALLED, |f, state| {
            let mut chain = chain_at_rest(ThickChainFit::Disc);
            state.start();
            match chain.step_in(Fix128::ZERO, &f, &[]) {
                Err(ThickChainError::WalledField) => Err(WALLED),
                other => panic!("{other:?}"),
            }
        }),
    ];
    for (name, want, entry) in cases {
        let state = Arc::new(State::default());
        let lowered = Numbered {
            state: Arc::clone(&state),
            open: OPEN,
            shut: 0.0,
            shut_at: 0,
        };
        assert_eq!(entry(lowered, &state), Err(want), "{name}");
        assert_eq!(state.reads(), 0, "{name}");
    }
}

// ---------------------------------------------------------------------------
// The thick chain, the 2D world's walls, the fluid's density map
// ---------------------------------------------------------------------------

fn chain_at_rest(fit: ThickChainFit) -> ThickChain {
    let fx = Fix128::from_f64;
    let config = ThickChainConfig {
        substeps: 2,
        iterations: 2,
        gravity: [Fix128::ZERO; 2],
        stretch: ThickChainStretch::NeoHookean { shear: fx(1.0e4) },
        drag: Fix128::ZERO,
        friction: fx(0.5),
        min_radius: fx(0.005),
        splits: 8,
        relaxation: Fix128::ZERO,
        fit,
        reach: fx(8.0),
    };
    let points = [0.0, 0.05, 0.1].map(|x| [fx(x), fx(0.019)]);
    ThickChain::new(config, &points, fx(0.02), fx(1000.0)).expect("chain")
}

/// A chain of radius 0.02 lying 0.019 over the floor, both fits: every distance
/// read of the step, and the chain is left as it was
#[test]
fn every_read_of_a_chain_step_is_checked() {
    for fit in [ThickChainFit::Disc, ThickChainFit::Conforming] {
        let entry = |f: Numbered, state: &State| {
            let mut chain = chain_at_rest(fit);
            let before = chain.clone();
            state.start();
            let got = chain.step_in(dt(), &f, &[]);
            match got {
                Ok(()) => Ok(()),
                Err(ThickChainError::WalledField) => {
                    assert_eq!(chain, before, "a refused step writes nothing");
                    Err(WALLED)
                }
                Err(e) => panic!("{fit:?}: {e:?}"),
            }
        };
        let reads = every_read_refused(WALLED, &entry);
        assert!(reads > 10, "{fit:?}: {reads}");
    }
    // a link's stretch reads the distance at each of its samples
    let chain = chain_at_rest(ThickChainFit::Conforming);
    let samples = chain.spans(0).expect("a link") + 1;
    let stretch = |f: Numbered, state: &State| {
        state.start();
        match chain.free_stretch(0, &f) {
            Ok(_) => Ok(()),
            Err(ThickChainError::WalledField) => Err(WALLED),
            Err(e) => panic!("{e:?}"),
        }
    };
    assert_eq!(every_read_refused(WALLED, &stretch) as i64, samples);
}

/// Two reads (the normal, the distance) at each of the world's nodes; the
/// walls set before stay
#[cfg(feature = "mpm2d")]
#[test]
fn every_read_of_a_2d_worlds_walls_is_checked() {
    const NODES: usize = 16;
    let fx = Fix128::from_f64;
    let config = Mpm2dConfig {
        origin: [Fix128::ZERO; 2],
        cell: fx(0.01),
        nodes: [NODES, NODES],
        gravity: [Fix128::ZERO; 2],
        dt: fx(1.0e-4),
        ground: None,
    };
    let material = Mpm2dMaterial::new(fx(1.0e5), fx(0.3), fx(1000.0), Mpm2dModel::FixedCorotated);
    let world = Mpm2d::new(config, material).expect("valid world");
    let entry = |f: Numbered, state: &State| {
        let mut w = world.clone();
        state.start();
        w.set_walls_from_sdf(&f, half()).map_err(|e| {
            assert_eq!(w, world, "the walls are as they were");
            match e {
                Mpm2dError::WalledField(r) => r,
                e => panic!("{e:?}"),
            }
        })
    };
    assert_eq!(every_read_refused(NO_CLEARANCE, &entry), 2 * NODES * NODES);
    every_read_reaches(&|_| 0.0, &entry);
}

/// Grid step and kernel radius 1 over `[-1, 1]³`: 3 nodes an axis and one
/// more on each side, a distance each
#[test]
fn every_read_of_a_density_map_is_checked() {
    let entry = |f: Numbered, state: &State| {
        let solid = collider(f);
        state.start();
        BoundaryMap::from_sdf(
            &solid,
            Vec3Fix::from_int(-1, -1, -1),
            Vec3Fix::from_int(1, 1, 1),
            Fix128::ONE,
            Fix128::from_int(1000),
            Fix128::ONE,
        )
        .map(|_| ())
    };
    assert_eq!(every_read_refused(WALLED, &entry), 5 * 5 * 5);
}

// ---------------------------------------------------------------------------
// Particles landing on and running along the floor
// ---------------------------------------------------------------------------

/// A drop that falls onto the floor and is followed for 4 steps, as a target
/// given as a field and as a collider
#[test]
fn every_read_of_a_landing_and_a_run_off_is_checked() {
    for as_collider in [false, true] {
        for run_off in [false, true] {
            // how many reads the landing made, all probes (every read, without
            // a run-off)
            let landed_after = Cell::new(usize::MAX);
            let entry = |f: Numbered, state: &State| {
                let (field, solid) = if as_collider {
                    (None, Some(collider(f)))
                } else {
                    (Some(f), None)
                };
                let target = match (&field, &solid) {
                    (Some(f), _) => LandingTarget::Field(f),
                    (_, Some(c)) => LandingTarget::Collider(c),
                    _ => unreachable!("one of the two is set"),
                };
                let targets = [target];
                let mut s = ParticleSystem::new(4, v3(0.0, -10.0, 0.0));
                // the landing step re-emits there; nothing else is emitted
                s.add_emitter(ParticleEmitter::new(
                    v3(0.0, 5.0, 0.0),
                    down(),
                    Fix128::ZERO,
                    Fix128::ZERO,
                    Fix128::ONE,
                    Fix128::from_int(10),
                    Fix128::ONE,
                ));
                s.particles.push(Particle::new(
                    v3(0.0, 0.05, 0.0),
                    v3(0.5, -4.0, 0.0),
                    Fix128::from_int(1000),
                    Fix128::ONE,
                ));
                let mut rng = DeterministicRng::new(1);
                let travel = Fix128::from_ratio(1, 4);
                state.start();
                let mut probes = None;
                for _ in 0..4 {
                    let got = if run_off {
                        let law = RunOff {
                            drag: Fix128::ONE,
                            drip_cos: Fix128::from_ratio(9, 10),
                        };
                        s.step_with_run_off(dt(), &mut rng, &targets, travel, law)
                            .map(|events| {
                                if !events.landed.is_empty() {
                                    probes = Some(state.reads());
                                }
                            })
                    } else if s.particles.is_empty() {
                        Ok(())
                    } else {
                        s.step_with_landing(dt(), &mut rng, &targets, travel, 0)
                            .map(|_| ())
                    };
                    match got {
                        Ok(()) => {}
                        Err(LandingRefusal::Walled { target: 0, refusal }) => return Err(refusal),
                        Err(e) => panic!("{e:?}"),
                    }
                }
                if let Some(n) = probes {
                    landed_after.set(n);
                }
                Ok(())
            };
            let reads = every_read_refused(NO_CLEARANCE, &entry);
            assert!(reads >= 4, "{as_collider} {run_off}: {reads}");
            // a probe asks whether a point is occupied; on the surface the
            // distance is used up to the travel a step may project over
            let probes = landed_after.get();
            assert_eq!(run_off, probes < reads, "reads on the surface");
            every_read_reaches(&|k| if k < probes { 0.0 } else { 0.25 }, &entry);
        }
    }
}

// ---------------------------------------------------------------------------
// World queries: casts, overlaps and the character's sweep take no walls
// ---------------------------------------------------------------------------

#[test]
fn every_read_of_a_world_query_is_checked() {
    type Query = fn(&PhysicsWorld) -> Result<(), WalledQueryRefusal>;
    let queries: [(&str, Query); 6] = [
        ("cast_sphere", |w| {
            w.cast_sphere(
                v3(0.0, 2.0, 0.0),
                half(),
                down(),
                Fix128::from_int(10),
                &RayFilter::default(),
            )
            .map(|hit| assert!(hit.is_some()))
        }),
        ("cast_capsule", |w| {
            w.cast_capsule(
                v3(-1.0, 2.0, 0.0),
                v3(1.0, 2.0, 0.0),
                half(),
                down(),
                Fix128::from_int(10),
                &RayFilter::default(),
            )
            .map(|hit| assert!(hit.is_some()))
        }),
        ("overlap_sphere", |w| {
            w.overlap_sphere(v3(0.0, 0.25, 0.0), half(), &RayFilter::default())
                .map(|found| assert_eq!(found.len(), 1))
        }),
        ("overlap_sphere clear", |w| {
            w.overlap_sphere(v3(0.0, 2.0, 0.0), half(), &RayFilter::default())
                .map(|found| assert_eq!(found.len(), 0))
        }),
        ("overlap_aabb", |w| {
            w.overlap_aabb(
                &alice_physics_core::collider::AABB::new(v3(-1.0, 0.25, -1.0), v3(1.0, 2.25, 1.0)),
                &RayFilter::default(),
            )
            .map(|found| assert_eq!(found.len(), 0))
        }),
        ("move_character", |w| {
            let mut c = CharacterController::new_default(v3(0.0, 0.85, 0.0));
            w.move_character(&mut c, v3(0.5, 0.0, 0.0)).map(|_| ())
        }),
    ];
    for (name, query) in queries {
        let entry = |f: Numbered, state: &State| {
            let mut w = PhysicsWorld::new(PhysicsConfig::default());
            w.add_sdf_collider(collider(f)).expect("open");
            state.start();
            query(&w).map_err(of_collider)
        };
        let (reads, answers) = sweep(0.0, &entry);
        assert!(reads > 0, "{name}");
        for (k, got) in answers.iter().enumerate() {
            assert!(
                matches!(got, Err(WalledFieldRefusal::Walled { .. })),
                "{name}: read {k} of {reads}: {got:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// The reach of the entries whose single reads are swept in
// analytic_walled_read_sites.rs
// ---------------------------------------------------------------------------

/// The walking controller (radius 0.3, probe 0.1, skin 0.01): the push-out
/// and the stair check use the distance up to the radius, the ground probe up
/// to probe + skin + radius
#[test]
fn the_character_reads_reach_its_radius_and_its_probe() {
    let radius = Fix128::from_ratio(3, 10).to_f32();
    let walk = |y: f64, along: f64, ahead: bool| {
        move |f: Numbered, state: &State| {
            let floors = [collider(f)];
            let body = [RigidBody::new(v3(0.7, 0.95, 0.0), Fix128::ZERO)];
            let mut c = CharacterController::new_default(v3(0.0, y, 0.0));
            assert_eq!(c.config.radius.to_f32(), radius, "the default radius");
            c.grounded = ahead;
            state.start();
            c.move_and_slide(
                v3(along, 0.0, 0.0),
                if ahead { &body } else { &[] },
                &floors,
            )
            .map(|_| ())
            .map_err(of_collider)
        }
    };
    let probe = {
        let c = CharacterController::new_default(Vec3Fix::ZERO).config;
        assert_eq!(c.ground_probe_distance, Fix128::from_ratio(1, 10));
        assert_eq!(c.skin_width, Fix128::from_ratio(1, 100));
        (Fix128::from_ratio(1, 10) + Fix128::from_ratio(1, 100)).to_f32() + radius
    };
    // walking into a body: three push-out samples, the stair check, the probe
    let stair = walk(0.95, 1.0, true);
    every_read_reaches(&|k| if k < 4 { radius } else { probe }, &stair);
    // standing 0.35 over the floor (bottom sample): three push-out samples,
    // then the probe's distance and normal
    let standing = walk(0.95, 0.0, false);
    assert_eq!(every_read_refused(NO_CLEARANCE, &standing), 5);
    every_read_reaches(&|k| if k < 3 { radius } else { probe }, &standing);
    // 0.2 over it: the bottom sample's normal is read too and pushes it up
    let sunk = walk(0.8, 0.0, false);
    assert_eq!(every_read_refused(NO_CLEARANCE, &sunk), 6);
    every_read_reaches(&|k| if k < 4 { radius } else { probe }, &sunk);
}

/// The sphere-resolved character (radius 0.35, skin 1e-4, probe 0.05):
/// the resolution reads within radius + skin, the ground probe within 0.05
#[test]
fn the_sdf_character_reads_reach_its_band_and_its_probe() {
    let at = |y: f32| SdfCharacter::new([0.0, y, 0.0], 0.35, 1.8);
    let band = 0.35_f32 + at(0.0).skin_width;
    every_read_reaches(&|_| band, &|f, state| {
        state.start();
        at(0.2).move_and_slide(&f, [0.0; 3]).map(|_| ())
    });
    // out of iterations after one push: a distance, a normal, a last distance
    let last = |f: Numbered, state: &State| {
        let mut ch = at(0.0);
        ch.max_iterations = 1;
        state.start();
        ch.move_and_slide(&f, [0.0; 3]).map(|_| ())
    };
    assert_eq!(every_read_refused(NO_CLEARANCE, &last), 3);
    every_read_reaches(&|_| band, &last);
    every_read_reaches(&|_| band, &|f, state| {
        let mut ch = at(0.350_05);
        ch.velocity = [1.0, 0.0, 0.0];
        state.start();
        ch.step_on_sphere(&f, [0.0, -1000.0, 0.0], 0.5, [0.0; 3])
            .map(|_| ())
    });
    let epsilon = at(0.0).ground_probe_epsilon;
    assert!(epsilon > 0.01, "a probe past the swept clearance");
    every_read_reaches(&|_| epsilon, &|f, state| {
        state.start();
        at(0.4).ground_contact(&f).map(|_| ())
    });
}

/// The refined normal reads 0.0005 to each side of the point (6 distances),
/// after the point itself
#[test]
fn the_adaptive_normal_reads_within_its_offset() {
    every_read_reaches_past(
        1.0 / 8192.0,
        &|k| if k == 0 { 0.0 } else { 0.0005 },
        &|f, state| {
            let floor = collider(f);
            let at = v3(0.0, 1.0, 0.0);
            let mut ev = AdaptiveSdfEvaluator::new(1, AdaptiveConfig::default());
            ev.evaluate(0, at, &floor)
                .expect("open: the first is coarse");
            state.start();
            ev.evaluate(0, at, &floor).map(|_| ())
        },
    );
}

/// Wind shelter over 5 m; a boundary repelling within 0.02; an exposure
/// threshold of 2
#[test]
fn the_wind_the_water_and_the_erosion_read_within_their_ranges() {
    every_read_reaches(&|_| 5.0, &|f, state| {
        let wind = SdfWindField::new(&f, [1.0, 0.0, 0.0], 10.0);
        assert_eq!(wind.decay_scale_m, 5.0, "the default scale");
        state.start();
        wind.sample([0.0, 2.0, 0.0]).map(|_| ())
    });
    for hashed in [false, true] {
        let range = SphConfig::water_like().repel_range;
        assert!(range > 0.01, "the particle 0.01 up is in it");
        every_read_reaches(&|_| range, &|f, state| {
            let mut s = SphSolver::new(
                vec![SphParticle::at_rest([0.0, 0.01, 0.0])],
                SphConfig::water_like(),
                &f,
            );
            state.start();
            if hashed {
                s.step_hashed(1.0e-3)
            } else {
                s.step(1.0e-3)
            }
        });
    }
    every_read_reaches(&|_| 2.0, &|f, state| {
        let config = ErosionConfig {
            flow_direction: (0.0, -1.0, 0.0),
            ..ErosionConfig::default()
        };
        let mut m = ErosionModifier::new(config, 2, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0));
        state.start();
        m.compute_exposure_from_normals(&f, 2.0)
    });
}

/// The lattice crossings are interpolated along edges up to a cube's
/// diagonal, `√3` cells: a clearance of 1.73 cells is refused, 1.7321 is not,
/// for the cell sizes 1/2 and 1
#[test]
fn the_conforming_mesh_reads_within_a_cells_diagonal() {
    for cell in [0.5_f32, 1.0] {
        let at = |cells: f32| {
            let f = Numbered {
                state: Arc::default(),
                open: cells * cell,
                shut: cells * cell,
                shut_at: NEVER,
            };
            generate_marching_tets(&f, [-1.0; 3], [1.0; 3], cell).map(|_| ())
        };
        assert!(
            matches!(at(1.73), Err(WalledFieldRefusal::ReachOverClearance { reach, .. })
                if reach >= 3.0_f32.sqrt() * cell),
            "{cell}: {:?}",
            at(1.73)
        );
        assert_eq!(at(1.7321), Ok(()), "{cell}");
    }
}

// ---------------------------------------------------------------------------
// Forces: the reach is how far from the surface the force acts
// ---------------------------------------------------------------------------

fn force(kind: SdfForceType) -> impl Fn(Numbered, &State) -> Refused {
    move |f, state| {
        let floor = collider(f);
        let body = RigidBody::new(v3(0.0, 1.0, 0.0), Fix128::ONE);
        state.start();
        compute_sdf_force(&body, &floor, &kind).map(|_| ())
    }
}

/// `Repel` acts within its range, the flow and the vortex within their
/// influence distance (2 here)
#[test]
fn a_bounded_force_reads_within_the_distance_it_acts_over() {
    let two = Fix128::from_int(2);
    let one = Fix128::ONE;
    let bounded = [
        SdfForceType::Repel {
            strength: one,
            range: two,
        },
        SdfForceType::SurfaceFlow {
            flow_direction: Vec3Fix::UNIT_X,
            strength: one,
            influence_distance: two,
        },
        SdfForceType::SdfVortex {
            axis: Vec3Fix::UNIT_Z,
            strength: one,
            influence_distance: two,
        },
    ];
    for kind in bounded {
        assert_eq!(every_read_refused(NO_CLEARANCE, &force(kind)), 2);
        every_read_reaches(&|_| 2.0, &force(kind));
    }
}

/// `Attract` and `Contain` use the distance wherever the body is, so a field
/// with walls is refused whatever its clearance
fn refused_at_any_clearance(kind: SdfForceType) {
    assert_eq!(every_read_refused(WALLED, &force(kind)), 2);
    let far = Numbered {
        state: Arc::default(),
        open: 1.0e6,
        shut: 1.0e6,
        shut_at: NEVER,
    };
    let got = force(kind)(far, &State::default());
    assert_eq!(got, Err(WalledFieldRefusal::Walled { clearance: 1.0e6 }));
}

#[test]
fn an_attracting_force_refuses_every_field_with_walls() {
    refused_at_any_clearance(SdfForceType::Attract {
        strength: Fix128::ONE,
        max_force: Fix128::from_int(10),
    });
}

#[test]
fn a_containing_force_refuses_every_field_with_walls() {
    refused_at_any_clearance(SdfForceType::Contain {
        strength: Fix128::ONE,
        damping: Fix128::ZERO,
    });
}

// ---------------------------------------------------------------------------
// The query batch: a contact is a distance under the collision radius plus
// the query's own
// ---------------------------------------------------------------------------

fn batch() -> GpuSdfBatch {
    let mut b = GpuSdfBatch::new(GpuDispatchConfig::default());
    b.add_query(0, v3(0.0, 0.25, 0.0), half());
    b.add_query(1, v3(1.0, 0.625, 0.0), Fix128::from_ratio(1, 4));
    b
}

/// Collision radius 1/4 with query radii 1/2 and 1/4
#[test]
fn a_batch_reads_within_both_its_radii() {
    let entry = |f: Numbered, state: &State| {
        state.start();
        execute_batch_cpu(&mut batch(), &f, 0.25)
    };
    assert_eq!(every_read_refused(NO_CLEARANCE, &entry), 4);
    every_read_reaches(&|k| if k < 2 { 0.75 } else { 0.5 }, &entry);
}

/// The results hold for the radius they were read for and for smaller ones;
/// a larger one is refused, and a cleared batch forgets its radius
#[test]
fn a_batch_gives_no_contacts_past_the_radius_it_was_read_for() {
    let f = Numbered {
        state: Arc::default(),
        open: OPEN,
        shut: OPEN,
        shut_at: NEVER,
    };
    let mut b = batch();
    execute_batch_cpu(&mut b, &f, 0.25).expect("open");
    // depths 1/4 + 1/2 - 1/4 = 1/2, and 1/4 + 1/4 - 5/8 < 0
    let contacts = b.extract_contacts(0.25).expect("the radius read for");
    assert_eq!(contacts.len(), 1);
    assert_eq!(contacts[0].penetration, 0.5);
    assert_eq!(b.extract_contacts(0.0).expect("smaller").len(), 1);
    assert_eq!(
        b.extract_contacts(0.375).map(|c| c.len()),
        Err(CollisionRadiusRefusal {
            asked: 0.375,
            checked: 0.25
        })
    );
    // a NaN is not at most anything, whichever side it is on
    assert!(b.extract_contacts(f32::NAN).is_err(), "asked for a NaN");
    execute_batch_cpu(&mut b, &f, f32::NAN).expect("open");
    assert!(b.extract_contacts(0.0).is_err(), "read for a NaN");
    // results a device writes carry no radius
    execute_batch_cpu(&mut b, &f, 0.25).expect("open");
    b.prepare_output();
    assert!(b.extract_contacts(1.0).is_ok(), "space for a device");
    execute_batch_cpu(&mut b, &f, 0.25).expect("open");
    assert_eq!(b.result_bytes_mut().len(), 2 * 16);
    assert!(b.extract_contacts(1.0).is_ok(), "bytes for a device");
    b.clear();
    assert_eq!(b.extract_contacts(1.0).expect("no results").len(), 0);
}

// ---------------------------------------------------------------------------
// Fields made of other fields report the walls of what they hold
// ---------------------------------------------------------------------------

/// A destructible field takes no field with walls, and one whose original
/// gains walls later has walls and no clearance itself
#[test]
fn a_destructible_field_does_not_hide_the_walls_of_its_original() {
    let walled = Numbered {
        state: Arc::default(),
        open: 1.0e6,
        shut: 1.0e6,
        shut_at: NEVER,
    };
    assert_eq!(
        DestructibleSdf::new(Box::new(walled)).map(|_| ()),
        Err(WalledFieldRefusal::Walled { clearance: 1.0e6 })
    );
    let state = Arc::new(State::default());
    let late = DestructibleSdf::new(Box::new(Numbered {
        state: Arc::clone(&state),
        open: OPEN,
        shut: 1.0e6,
        shut_at: 0,
    }))
    .expect("open when it is taken");
    assert!(!late.walled());
    assert_eq!(late.wall_clearance(), f32::INFINITY);
    state.start();
    assert!(late.walled());
    assert_eq!(late.wall_clearance(), 0.0, "the carving is not bounded");
}

/// A field with a fixed clearance and a step limit in its own units
struct Fixed {
    clearance: f32,
    limit: f32,
}

impl SdfField for Fixed {
    fn distance(&self, _x: f32, y: f32, _z: f32) -> f32 {
        y
    }
    fn normal(&self, _x: f32, _y: f32, _z: f32) -> (f32, f32, f32) {
        (0.0, 1.0, 0.0)
    }
    fn wall_clearance(&self) -> f32 {
        self.clearance
    }
    fn step_limit(&self, _x: f32, _y: f32, _z: f32, _dx: f32, _dy: f32, _dz: f32) -> f32 {
        self.limit
    }
}

fn scaled(clearance: f32, limit: f32, scale: i64) -> SdfCollider {
    SdfCollider::new_static(
        Box::new(Fixed { clearance, limit }),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a positive clearance")
    .with_scale(Fix128::from_int(scale))
}

fn world_of(colliders: impl IntoIterator<Item = SdfCollider>) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(PhysicsConfig::default());
    for c in colliders {
        w.add_sdf_collider(c).expect("no body reads it");
    }
    w
}

/// The colliders of a world as one field: lengths in world units, so a
/// clearance and a step limit are multiplied by the collider's scale, and the
/// least of them is the field's
#[test]
fn the_world_field_reports_clearances_and_limits_in_world_units() {
    let w = world_of([scaled(0.5, 0.75, 4), scaled(1.5, 0.25, 2)]);
    let world = w.sdf_field();
    assert!(world.walled());
    // min(0.5 · 4, 1.5 · 2) and min(0.75 · 4, 0.25 · 2)
    assert_eq!(world.wall_clearance(), 2.0);
    assert_eq!(world.step_limit(0.0, 9.0, 0.0, 0.0, -1.0, 0.0), 0.5);
    let w = world_of([scaled(f32::INFINITY, f32::INFINITY, 4)]);
    let world = w.sdf_field();
    assert!(!world.walled());
    assert_eq!(world.wall_clearance(), f32::INFINITY);
}

/// A field whose clearance turns into a NaN after it was taken
struct Broken(Arc<AtomicBool>);

impl SdfField for Broken {
    fn distance(&self, _x: f32, y: f32, _z: f32) -> f32 {
        y
    }
    fn normal(&self, _x: f32, _y: f32, _z: f32) -> (f32, f32, f32) {
        (0.0, 1.0, 0.0)
    }
    fn wall_clearance(&self) -> f32 {
        if self.0.load(Ordering::SeqCst) {
            f32::NAN
        } else {
            1.0
        }
    }
}

/// A clearance that is not a number is not lost in the least of the others,
/// whatever the order of the colliders, and a read through the world is
/// refused
#[test]
fn the_world_field_keeps_a_clearance_that_is_not_a_number() {
    for first in [true, false] {
        let broken = Arc::new(AtomicBool::new(false));
        let bad = SdfCollider::new_static(
            Box::new(Broken(Arc::clone(&broken))),
            Vec3Fix::ZERO,
            QuatFix::IDENTITY,
        )
        .expect("clearance 1");
        let good = scaled(1.0, 1.0, 1);
        let w = world_of(if first { [bad, good] } else { [good, bad] });
        broken.store(true, Ordering::SeqCst);
        let world = w.sdf_field();
        assert!(world.walled());
        let ch = SdfCharacter::new([0.0, 1.0, 0.0], 0.35, 1.8);
        let got = ch.move_and_slide(&world, [0.0; 3]).map(|_| ());
        assert!(
            matches!(got, Err(WalledFieldRefusal::NoClearance { .. })),
            "first {first}: {got:?}"
        );
    }
}
