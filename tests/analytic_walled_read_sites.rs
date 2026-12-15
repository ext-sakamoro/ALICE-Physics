//! Every read of an SDF field is checked when it is made: a field answers
//! through `&self`, so its walls and clearance may change between any two
//! reads, and the check right before a read is the one that covers it.
//!
//! The field here, `ReadGate`, is the floor `y = 0` whose walls (clearance 0,
//! so no read is trusted) are on during exactly one gap between reads: after
//! `distances` distance reads and `normals` normal reads, until the next read.
//! Moving the gap moves the refusal to the check of the read after it, so each
//! read site of an entry has a case whose refusal only its own check gives:
//! without that check the read is made, the walls go off again, and the entry
//! finishes with `Ok`. A case first runs the entry unarmed and counts the
//! reads, so the gap it picks is one the entry reaches.
//!
//! Author: Moroya Sakamoto

use alice_physics_core::character::CharacterController;
use alice_physics_core::convex_decompose::{decompose_sdf, DecomposeConfig};
use alice_physics_core::erosion::{ErosionConfig, ErosionModifier};
use alice_physics_core::fluid_boundary_map::{BoundaryMap, FluidBody};
use alice_physics_core::gpu_sdf::{execute_batch_cpu, GpuDispatchConfig, GpuSdfBatch};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::rope::Rope;
use alice_physics_core::sdf_adaptive::{AdaptiveConfig, AdaptiveSdfEvaluator};
use alice_physics_core::sdf_character::SdfCharacter;
use alice_physics_core::sdf_collider::{SdfCollider, SdfField, WalledFieldRefusal};
use alice_physics_core::sdf_fem_mesh::{generate, generate_marching_tets};
use alice_physics_core::sdf_force::{
    apply_sdf_force_fields, compute_sdf_force, SdfForceField, SdfForceType,
};
use alice_physics_core::sdf_sph::{SphConfig, SphParticle, SphSolver};
use alice_physics_core::sdf_wind_field::SdfWindField;
use alice_physics_core::solver::RigidBody;
use alice_physics_core::solver::{PhysicsConfig, PhysicsWorld};
use alice_physics_core::water_film::{FilmBed, FilmBuildError};
use alice_physics_core::world_shape_query::WalledQueryRefusal;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

/// The refusal of a field with walls and clearance 0, at any reach
const NO_CLEARANCE: WalledFieldRefusal = WalledFieldRefusal::NoClearance { clearance: 0.0 };

/// The counters and the gap of a [`ReadGate`], shared with the test
#[derive(Default)]
struct Gate {
    armed: AtomicBool,
    distances: AtomicUsize,
    normals: AtomicUsize,
    /// `(distances, normals)` read when the walls are on
    on_at: (AtomicUsize, AtomicUsize),
}

impl Gate {
    /// Count from zero, with the walls on after `distances` distance reads
    /// and `normals` normal reads (`usize::MAX`: never)
    fn arm(&self, distances: usize, normals: usize) {
        self.distances.store(0, Ordering::SeqCst);
        self.normals.store(0, Ordering::SeqCst);
        self.on_at.0.store(distances, Ordering::SeqCst);
        self.on_at.1.store(normals, Ordering::SeqCst);
        self.armed.store(true, Ordering::SeqCst);
    }

    fn reads(&self) -> (usize, usize) {
        (
            self.distances.load(Ordering::SeqCst),
            self.normals.load(Ordering::SeqCst),
        )
    }
}

/// The floor `y = 0`, its walls on in the gap the [`Gate`] names
struct ReadGate(Arc<Gate>);

impl SdfField for ReadGate {
    fn distance(&self, _x: f32, y: f32, _z: f32) -> f32 {
        self.0.distances.fetch_add(1, Ordering::SeqCst);
        y
    }
    fn normal(&self, _x: f32, _y: f32, _z: f32) -> (f32, f32, f32) {
        self.0.normals.fetch_add(1, Ordering::SeqCst);
        (0.0, 1.0, 0.0)
    }
    fn wall_clearance(&self) -> f32 {
        let g = &self.0;
        if g.armed.load(Ordering::SeqCst)
            && g.reads()
                == (
                    g.on_at.0.load(Ordering::SeqCst),
                    g.on_at.1.load(Ordering::SeqCst),
                )
        {
            0.0
        } else {
            f32::INFINITY
        }
    }
}

fn gated_floor() -> (SdfCollider, Arc<Gate>) {
    let gate = Arc::new(Gate::default());
    let c = SdfCollider::new_static(
        Box::new(ReadGate(Arc::clone(&gate))),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("unarmed: no walls");
    (c, gate)
}

fn v3(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(
        Fix128::from_f64(x),
        Fix128::from_f64(y),
        Fix128::from_f64(z),
    )
}

/// The refusal of collider 0 of a world query
const REFUSED: WalledQueryRefusal = WalledQueryRefusal {
    collider: 0,
    refusal: NO_CLEARANCE,
};

// ---------------------------------------------------------------------------
// CharacterController::move_and_slide (default config: radius 0.3, height
// 1.8, probe 0.1 + skin 0.01). The push-out samples the bottom, centre and
// top of the capsule (y - 0.6, y, y + 0.6), the ground probe reads at the
// bottom sample's point.
// ---------------------------------------------------------------------------

/// A controller at `y` with nothing moved, its reads counted unarmed, then
/// moved again with the walls on in the gap `(distances, normals)`: the
/// result and the controller before and after.
fn character_case(
    y: f64,
    grounded: bool,
    displacement: Vec3Fix,
    bodies: &[RigidBody],
    gap: (usize, usize),
) -> ((usize, usize), Result<(), WalledQueryRefusal>, bool) {
    let (floor, gate) = gated_floor();
    let floors = [floor];
    let fresh = || {
        let mut c = CharacterController::new_default(v3(0.0, y, 0.0));
        c.grounded = grounded;
        c
    };
    gate.arm(usize::MAX, usize::MAX);
    fresh()
        .move_and_slide(displacement, bodies, &floors)
        .expect("never on");
    let reads = gate.reads();
    let mut c = fresh();
    let before = (c.position, c.grounded);
    gate.arm(gap.0, gap.1);
    let got = c.move_and_slide(displacement, bodies, &floors).map(|_| ());
    (reads, got, (c.position, c.grounded) == before)
}

/// The push-out's distance read (the bottom sample, the first read): its
/// check refuses before the read
#[test]
fn a_character_push_out_read_is_checked_when_it_is_made() {
    let (reads, got, unchanged) = character_case(0.95, false, Vec3Fix::ZERO, &[], (0, 0));
    assert_eq!(
        reads,
        (4, 1),
        "3 push-out reads, then the ground probe and its normal"
    );
    assert_eq!(got, Err(REFUSED));
    assert!(unchanged, "the controller is left as it was");
}

/// The push-out's normal read: the bottom sample 0.2 above the floor is
/// nearer than the radius, so the normal there is read after the distance
#[test]
fn a_character_push_out_normal_read_is_checked_when_it_is_made() {
    let (reads, got, unchanged) = character_case(0.8, false, Vec3Fix::ZERO, &[], (1, 0));
    assert!(reads.1 >= 1, "the push-out reads a normal: {reads:?}");
    assert_eq!(got, Err(REFUSED));
    assert!(unchanged, "the controller is left as it was");
}

/// The ground probe's distance read (after the 3 push-out reads)
#[test]
fn a_character_ground_probe_read_is_checked_when_it_is_made() {
    let (reads, got, unchanged) = character_case(0.95, false, Vec3Fix::ZERO, &[], (3, 0));
    assert_eq!(reads, (4, 1));
    assert_eq!(got, Err(REFUSED));
    assert!(unchanged, "the controller is left as it was");
}

/// The ground probe's normal read (the bottom sample 0.35 is within the
/// probe's reach 0.41, so the normal is read for the slope)
#[test]
fn a_character_ground_probe_normal_read_is_checked_when_it_is_made() {
    let (reads, got, unchanged) = character_case(0.95, false, Vec3Fix::ZERO, &[], (4, 0));
    assert_eq!(reads, (4, 1));
    assert_eq!(got, Err(REFUSED));
    assert!(unchanged, "the controller is left as it was");
}

/// The stair check's read: a grounded controller walking into a static body
/// just ahead moves less than a quarter of the way, so it tries the step up
/// and reads the field at the stepped position (the 4th distance read,
/// between the push-out and the ground probe)
#[test]
fn a_character_stair_check_read_is_checked_when_it_is_made() {
    let ahead = [RigidBody::new(v3(0.7, 0.95, 0.0), Fix128::ZERO)];
    let (reads, got, unchanged) = character_case(0.95, true, v3(1.0, 0.0, 0.0), &ahead, (3, 0));
    assert_eq!(
        reads.0, 5,
        "3 push-out reads, the stair check, the ground probe: {reads:?}"
    );
    assert_eq!(got, Err(REFUSED));
    assert!(unchanged, "the controller is left as it was");
}

// ---------------------------------------------------------------------------
// Rope::step_with_sdf: 5 particles at y = -0.5, under the floor, one substep.
// The colliders are checked at the start; then each particle reads the
// distance and, penetrating, the normal: reads (1, 0), (1, 1), (2, 1), ...
// ---------------------------------------------------------------------------

fn sunk_rope(gravity: bool) -> Rope {
    let mut rope = Rope::new(
        Vec3Fix::from_f32(-2.0, -0.5, 0.0),
        Vec3Fix::from_f32(2.0, -0.5, 0.0),
        4,
        Fix128::ONE,
    );
    if !gravity {
        rope.config.gravity = Vec3Fix::ZERO;
    }
    rope.config.substeps = 1;
    rope
}

/// The rope step with the walls on in `gap`, after an unarmed step that
/// counts the reads: the reads, the result and whether the particles moved.
fn rope_case(
    gravity: bool,
    gap: (usize, usize),
) -> ((usize, usize), Result<(), WalledQueryRefusal>, bool) {
    let (floor, gate) = gated_floor();
    let floors = [floor];
    let dt = Fix128::from_ratio(1, 60);
    gate.arm(usize::MAX, usize::MAX);
    sunk_rope(gravity)
        .step_with_sdf(dt, &floors)
        .expect("never on");
    let reads = gate.reads();
    let mut rope = sunk_rope(gravity);
    let before = rope.positions.clone();
    gate.arm(gap.0, gap.1);
    let got = rope.step_with_sdf(dt, &floors);
    (reads, got, rope.positions == before)
}

/// The step's start check: walls from the start are refused before the
/// substep moves anything (gravity on, so a step that got past the start
/// would move the particles)
#[test]
fn a_rope_step_checks_its_colliders_before_it_moves() {
    let (reads, got, unchanged) = rope_case(true, (0, 0));
    assert_eq!(
        reads,
        (5, 5),
        "every particle reads a distance and a normal"
    );
    assert_eq!(got, Err(REFUSED));
    assert!(unchanged, "nothing moved");
}

/// The second particle's distance read: refused there, the step finishes
#[test]
fn a_rope_distance_read_is_checked_when_it_is_made() {
    let (reads, got, _) = rope_case(false, (1, 1));
    assert_eq!(reads, (5, 5));
    assert_eq!(got, Err(REFUSED));
}

/// The second particle's normal read (it is under the floor)
#[test]
fn a_rope_normal_read_is_checked_when_it_is_made() {
    let (reads, got, _) = rope_case(false, (2, 1));
    assert_eq!(reads, (5, 5));
    assert_eq!(got, Err(REFUSED));
}

// ---------------------------------------------------------------------------
// sdf_force: compute_sdf_force reads the distance, then the normal, at the
// body's centre, each within the force's range; apply_sdf_force_fields computes every force
// before it writes any velocity.
// ---------------------------------------------------------------------------

/// Acts within 4 of the floor; the bodies are 1 and 2 above it
fn repel() -> SdfForceType {
    SdfForceType::Repel {
        strength: Fix128::ONE,
        range: Fix128::from_int(4),
    }
}

/// compute_sdf_force with the walls on in `gap`, after an unarmed count
fn force_case(gap: (usize, usize)) -> ((usize, usize), Result<(), WalledFieldRefusal>) {
    let (floor, gate) = gated_floor();
    let body = RigidBody::new(v3(0.0, 1.0, 0.0), Fix128::ONE);
    gate.arm(usize::MAX, usize::MAX);
    compute_sdf_force(&body, &floor, &repel()).expect("never on");
    let reads = gate.reads();
    gate.arm(gap.0, gap.1);
    (
        reads,
        compute_sdf_force(&body, &floor, &repel()).map(|_| ()),
    )
}

/// The force's distance read
#[test]
fn an_sdf_force_distance_read_is_checked_when_it_is_made() {
    let (reads, got) = force_case((0, 0));
    assert_eq!(reads, (1, 1), "one distance and one normal");
    assert_eq!(got, Err(NO_CLEARANCE));
}

/// The force's normal read
#[test]
fn an_sdf_force_normal_read_is_checked_when_it_is_made() {
    let (reads, got) = force_case((1, 0));
    assert_eq!(reads, (1, 1));
    assert_eq!(got, Err(NO_CLEARANCE));
}

/// Two bodies in one field: the second body's read is refused, and the
/// first body, whose force was already computed, is not written either
#[test]
fn an_sdf_force_step_refused_at_a_later_body_writes_no_body() {
    let (floor, gate) = gated_floor();
    let floors = [floor];
    let field = SdfForceField::new(0, repel());
    let fresh = || {
        vec![
            RigidBody::new(v3(0.0, 1.0, 0.0), Fix128::ONE),
            RigidBody::new(v3(1.0, 2.0, 0.0), Fix128::ONE),
        ]
    };
    let dt = Fix128::from_ratio(1, 60);
    gate.arm(usize::MAX, usize::MAX);
    let mut moved = fresh();
    apply_sdf_force_fields(std::slice::from_ref(&field), &floors, &mut moved, dt)
        .expect("never on");
    assert_eq!(gate.reads(), (2, 2), "one distance and one normal per body");
    assert!(
        moved[0].velocity != Vec3Fix::ZERO,
        "the first body is pushed"
    );
    let mut bodies = fresh();
    gate.arm(1, 1);
    assert_eq!(
        apply_sdf_force_fields(std::slice::from_ref(&field), &floors, &mut bodies, dt),
        Err(REFUSED)
    );
    let velocities: Vec<_> = bodies.iter().map(|b| b.velocity).collect();
    assert_eq!(velocities, vec![Vec3Fix::ZERO; 2], "no body was written");
}

// ---------------------------------------------------------------------------
// AdaptiveSdfEvaluator::evaluate: a first evaluation reads the distance and
// normal at the point; a second one of a body still within the high-res
// threshold (2.0) of the surface also reads 6 distances 0.0005 to each side.
// ---------------------------------------------------------------------------

/// A body 1 above the floor evaluated once unarmed, then evaluated again
/// (the high-res path) with the walls on in `gap`: the reads of the second
/// evaluation, its result, and whether the call count moved.
fn adaptive_case(gap: (usize, usize)) -> ((usize, usize), Result<(), WalledFieldRefusal>, bool) {
    let (floor, gate) = gated_floor();
    let at = v3(0.0, 1.0, 0.0);
    let fresh = || {
        let mut ev = AdaptiveSdfEvaluator::new(1, AdaptiveConfig::default());
        gate.arm(usize::MAX, usize::MAX);
        ev.evaluate(0, at, &floor).expect("never on");
        ev
    };
    let mut ev = fresh();
    gate.arm(usize::MAX, usize::MAX);
    ev.evaluate(0, at, &floor).expect("never on");
    let reads = gate.reads();
    let mut ev = fresh();
    let calls = ev.stats_total;
    gate.arm(gap.0, gap.1);
    let got = ev.evaluate(0, at, &floor).map(|_| ());
    (reads, got, ev.stats_total == calls)
}

/// The point read (distance and normal) of an evaluation
#[test]
fn an_adaptive_point_read_is_checked_when_it_is_made() {
    let (reads, got, uncounted) = adaptive_case((0, 0));
    assert_eq!(reads, (7, 1), "the point, then 6 offset distances");
    assert_eq!(got, Err(NO_CLEARANCE));
    assert!(uncounted, "a refused evaluation counts nothing");
}

/// The first offset read of the high-res normal
#[test]
fn an_adaptive_offset_read_is_checked_when_it_is_made() {
    let (reads, got, uncounted) = adaptive_case((1, 1));
    assert_eq!(reads, (7, 1));
    assert!(
        matches!(got, Err(WalledFieldRefusal::NoClearance { .. })),
        "{got:?}"
    );
    assert!(uncounted, "a refused evaluation counts nothing");
}

// ---------------------------------------------------------------------------
// SdfCharacter (radius 0.35, skin 1e-4, probe epsilon 0.05) on the floor
// `y = 0` given as a field: the resolution reads the distance each iteration
// (reach radius + skin), the normal of a push, and a last distance when it
// runs out of iterations; the sphere-world snap reads the distance and normal
// within the skin band; the ground probe reads them within its epsilon.
// ---------------------------------------------------------------------------

/// `run` twice on a fresh [`ReadGate`] field: unarmed (the reads counted),
/// then with the walls on in `gap`
fn field_case<T>(
    gap: (usize, usize),
    run: impl Fn(&ReadGate) -> Result<T, WalledFieldRefusal>,
) -> ((usize, usize), Result<(), WalledFieldRefusal>) {
    let gate = Arc::new(Gate::default());
    let field = ReadGate(Arc::clone(&gate));
    gate.arm(usize::MAX, usize::MAX);
    run(&field).map(|_| ()).expect("never on");
    let reads = gate.reads();
    gate.arm(gap.0, gap.1);
    (reads, run(&field).map(|_| ()))
}

fn character_at(y: f32) -> SdfCharacter {
    SdfCharacter::new([0.0, y, 0.0], 0.35, 1.8)
}

/// The resolution's distance read: clear of the floor, one read converges
#[test]
fn an_sdf_character_distance_read_is_checked_when_it_is_made() {
    let (reads, got) = field_case((0, 0), |f| character_at(1.0).move_and_slide(f, [0.0; 3]));
    assert_eq!(reads, (1, 0));
    assert_eq!(got, Err(NO_CLEARANCE));
}

/// The resolution's normal read: 0.2 above the floor is inside the radius
#[test]
fn an_sdf_character_normal_read_is_checked_when_it_is_made() {
    let (reads, got) = field_case((1, 0), |f| character_at(0.2).move_and_slide(f, [0.0; 3]));
    assert!(reads.1 >= 1, "{reads:?}");
    assert_eq!(got, Err(NO_CLEARANCE));
}

/// The last distance read of a resolution that ran out of iterations
#[test]
fn an_sdf_character_last_read_is_checked_when_it_is_made() {
    let one = |f: &ReadGate| {
        let mut ch = character_at(0.0);
        ch.max_iterations = 1;
        ch.move_and_slide(f, [0.0; 3])
    };
    let (reads, got) = field_case((1, 1), one);
    assert_eq!(reads, (2, 1), "a read, a push, the last read");
    assert_eq!(got, Err(NO_CLEARANCE));
}

/// A sphere-world frame standing inside the skin band: the resolution
/// converges at its one read, then the snap reads the distance and normal
fn sphere_frame(f: &ReadGate) -> Result<(), WalledFieldRefusal> {
    let mut ch = character_at(0.350_05);
    ch.step_on_sphere(f, [0.0, -1000.0, 0.0], 0.0, [0.0; 3])
        .map(|_| ())
}

/// The snap's distance read
#[test]
fn an_sdf_character_snap_read_is_checked_when_it_is_made() {
    let (reads, got) = field_case((1, 0), sphere_frame);
    assert_eq!(reads, (2, 1), "the resolution's read, the snap's two");
    assert_eq!(got, Err(NO_CLEARANCE));
}

/// The snap's normal read
#[test]
fn an_sdf_character_snap_normal_read_is_checked_when_it_is_made() {
    let (reads, got) = field_case((2, 0), sphere_frame);
    assert_eq!(reads, (2, 1));
    assert_eq!(got, Err(NO_CLEARANCE));
}

/// A refused sphere-world frame leaves the character as it was (it runs on
/// a copy: the arc move and the resolution write before the snap reads)
#[test]
fn a_refused_sphere_world_frame_leaves_the_character_as_it_was() {
    let gate = Arc::new(Gate::default());
    let field = ReadGate(Arc::clone(&gate));
    let mut ch = character_at(0.350_05);
    ch.velocity = [1.0, 0.0, 0.0];
    let before = ch;
    gate.arm(1, 0);
    let got = ch.step_on_sphere(&field, [0.0, -1000.0, 0.0], 0.5, [2.0, 0.0, 0.0]);
    assert_eq!(got.map(|_| ()), Err(NO_CLEARANCE));
    assert_eq!(ch, before);
}

/// The ground probe's distance read (0.4 above the floor: the probe point is
/// on it)
#[test]
fn an_sdf_character_ground_read_is_checked_when_it_is_made() {
    let (reads, got) = field_case((0, 0), |f| character_at(0.4).ground_contact(f));
    assert_eq!(reads, (1, 1));
    assert_eq!(got, Err(NO_CLEARANCE));
}

/// The ground probe's normal read
#[test]
fn an_sdf_character_ground_normal_read_is_checked_when_it_is_made() {
    let (reads, got) = field_case((1, 0), |f| character_at(0.4).ground_contact(f));
    assert_eq!(reads, (1, 1));
    assert_eq!(got, Err(NO_CLEARANCE));
}

/// The world's SDF colliders as one field report their walls and their
/// smallest clearance: a walled collider inside it is not read as wall-free
#[test]
fn the_world_sdf_field_reports_the_walls_of_its_colliders() {
    let (floor, gate) = gated_floor();
    let mut w = PhysicsWorld::new(PhysicsConfig::default());
    w.add_sdf_collider(floor).expect("no bodies, no walls");
    gate.arm(usize::MAX, usize::MAX);
    assert!(!w.sdf_field().walled());
    assert_eq!(w.sdf_field().wall_clearance(), f32::INFINITY);
    let ch = character_at(0.4);
    assert!(ch
        .ground_contact(&w.sdf_field())
        .expect("no walls")
        .is_some());
    gate.arm(0, 0);
    assert!(w.sdf_field().walled());
    assert_eq!(w.sdf_field().wall_clearance(), 0.0);
    assert_eq!(ch.ground_contact(&w.sdf_field()), Err(NO_CLEARANCE));
}

// ---------------------------------------------------------------------------
// FilmBed::from_sdf: one column, the floor's sign read at the two heights,
// then 48 bisections (50 point reads)
// ---------------------------------------------------------------------------

fn film_bed(f: &ReadGate) -> Result<FilmBed, WalledFieldRefusal> {
    FilmBed::from_sdf(
        1,
        1,
        Fix128::from_ratio(1, 10),
        (Fix128::ZERO, Fix128::ZERO),
        1,
        f,
        (-1.0, 1.0),
    )
    .map_err(|e| match e {
        FilmBuildError::Walled(r) => r,
        other => panic!("not a wall refusal: {other:?}"),
    })
}

/// A bisection read of the film bed (the 11th)
#[test]
fn a_film_bed_read_is_checked_when_it_is_made() {
    let (reads, got) = field_case((10, 0), film_bed);
    assert_eq!(reads, (50, 0), "two ends and 48 bisections");
    assert_eq!(got, Err(NO_CLEARANCE));
}

// ---------------------------------------------------------------------------
// decompose_sdf: the field's distance at each cell centre of the voxel grid
// (resolution 2: 8 point reads)
// ---------------------------------------------------------------------------

/// A cell read of the decomposition's grid (the 4th)
#[test]
fn a_decomposition_cell_read_is_checked_when_it_is_made() {
    let config = DecomposeConfig {
        resolution: 2,
        ..DecomposeConfig::default()
    };
    let (reads, got) = field_case((3, 0), |f| {
        decompose_sdf(f, v3(-1.0, -1.0, -1.0), v3(1.0, 1.0, 1.0), &config)
    });
    assert_eq!(reads.0, 8, "one read per cell: {reads:?}");
    assert_eq!(got, Err(NO_CLEARANCE));
}

// ---------------------------------------------------------------------------
// execute_batch_cpu: two queries of radius 0.5, each a distance then a normal
// read; the results are written only when every query was read
// ---------------------------------------------------------------------------

fn batch() -> GpuSdfBatch {
    let mut b = GpuSdfBatch::new(GpuDispatchConfig::default());
    b.add_query(0, v3(0.0, 0.25, 0.0), Fix128::from_ratio(1, 2));
    b.add_query(1, v3(1.0, 2.0, 0.0), Fix128::from_ratio(1, 2));
    b
}

/// The second query's distance read, and a refused batch writes no result
#[test]
fn a_batch_distance_read_is_checked_when_it_is_made() {
    let (reads, got) = field_case((1, 1), |f| execute_batch_cpu(&mut batch(), f, 0.0));
    assert_eq!(reads, (2, 2));
    assert_eq!(got, Err(NO_CLEARANCE));
    let gate = Arc::new(Gate::default());
    let field = ReadGate(Arc::clone(&gate));
    let mut b = batch();
    gate.arm(1, 1);
    assert_eq!(execute_batch_cpu(&mut b, &field, 0.0), Err(NO_CLEARANCE));
    assert!(b.results.is_empty(), "no result was written");
}

/// The first query's normal read
#[test]
fn a_batch_normal_read_is_checked_when_it_is_made() {
    let (reads, got) = field_case((1, 0), |f| execute_batch_cpu(&mut batch(), f, 0.0));
    assert_eq!(reads, (2, 2));
    assert_eq!(got, Err(NO_CLEARANCE));
}

// ---------------------------------------------------------------------------
// ErosionModifier::compute_exposure_from_normals: a 2x2x2 grid over the floor,
// every point within the threshold 2 (a distance, then a normal read each);
// the exposure is written only when every point was read
// ---------------------------------------------------------------------------

/// Flow straight down onto the floor, so every point's exposure is 1
fn eroded() -> ErosionModifier {
    let config = ErosionConfig {
        flow_direction: (0.0, -1.0, 0.0),
        ..ErosionConfig::default()
    };
    ErosionModifier::new(config, 2, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
}

/// The second point's distance read, and a refused pass writes no exposure
#[test]
fn an_exposure_distance_read_is_checked_when_it_is_made() {
    let (reads, got) = field_case((1, 1), |f| eroded().compute_exposure_from_normals(f, 2.0));
    assert_eq!(reads, (8, 8));
    assert_eq!(got, Err(NO_CLEARANCE));
    let gate = Arc::new(Gate::default());
    let field = ReadGate(Arc::clone(&gate));
    let mut m = eroded();
    let before = m.exposure.data.clone();
    let mut unarmed = eroded();
    gate.arm(usize::MAX, usize::MAX);
    unarmed
        .compute_exposure_from_normals(&field, 2.0)
        .expect("never on");
    assert!(
        unarmed.exposure.data != before,
        "a whole pass writes exposure"
    );
    gate.arm(4, 4);
    assert_eq!(
        m.compute_exposure_from_normals(&field, 2.0),
        Err(NO_CLEARANCE)
    );
    assert_eq!(m.exposure.data, before, "no exposure was written");
}

/// The first point's normal read
#[test]
fn an_exposure_normal_read_is_checked_when_it_is_made() {
    let (reads, got) = field_case((1, 0), |f| eroded().compute_exposure_from_normals(f, 2.0));
    assert_eq!(reads, (8, 8));
    assert_eq!(got, Err(NO_CLEARANCE));
}

// ---------------------------------------------------------------------------
// sdf_fem_mesh: `generate` reads the corners of each cube (point reads, until
// one is outside); `generate_marching_tets` reads every lattice corner within
// the cell size (cell 1 over [-1, 1]^3: 27 corners)
// ---------------------------------------------------------------------------

/// A corner read of the staircase mesh (the 6th, inside the first cube)
#[test]
fn a_staircase_mesh_corner_read_is_checked_when_it_is_made() {
    let (reads, got) = field_case((5, 0), |f| generate(f, [-1.0; 3], [1.0; 3], 1.0));
    assert!(reads.0 > 5, "{reads:?}");
    assert_eq!(got, Err(NO_CLEARANCE));
}

/// A lattice corner read of the conforming mesh (the 11th)
#[test]
fn a_conforming_mesh_lattice_read_is_checked_when_it_is_made() {
    let (reads, got) = field_case((10, 0), |f| {
        generate_marching_tets(f, [-1.0; 3], [1.0; 3], 1.0)
    });
    assert_eq!(reads, (27, 0));
    assert_eq!(got, Err(NO_CLEARANCE));
}

// ---------------------------------------------------------------------------
// SdfWindField::sample: one distance read within the decay scale (5 m)
// ---------------------------------------------------------------------------

/// The wind sample's distance read
#[test]
fn a_wind_sample_read_is_checked_when_it_is_made() {
    let (reads, got) = field_case((0, 0), |f| {
        SdfWindField::new(f, [1.0, 0.0, 0.0], 10.0).sample([0.0, 2.0, 0.0])
    });
    assert_eq!(reads, (1, 0));
    assert_eq!(got, Err(NO_CLEARANCE));
}

// ---------------------------------------------------------------------------
// SphSolver: one particle 0.01 above the floor, within the repel range 0.02:
// each step reads the boundary's distance, then its normal; a refused step
// leaves the particles as they were (density and pressure included)
// ---------------------------------------------------------------------------

/// One step (`hashed`: the spatial-hash step) with the walls on in `gap`:
/// the reads of an unarmed step, the result, and whether the particles kept
/// their state
fn sph_case(
    hashed: bool,
    gap: (usize, usize),
) -> ((usize, usize), Result<(), WalledFieldRefusal>, bool) {
    let gate = Arc::new(Gate::default());
    let field = ReadGate(Arc::clone(&gate));
    let fresh = || {
        SphSolver::new(
            vec![SphParticle::at_rest([0.0, 0.01, 0.0])],
            SphConfig::water_like(),
            &field,
        )
    };
    let step = |s: &mut SphSolver<'_, ReadGate>| {
        if hashed {
            s.step_hashed(1.0e-3)
        } else {
            s.step(1.0e-3)
        }
    };
    gate.arm(usize::MAX, usize::MAX);
    let mut s = fresh();
    step(&mut s).expect("never on");
    let reads = gate.reads();
    let mut s = fresh();
    let before = s.particles.clone();
    gate.arm(gap.0, gap.1);
    let got = step(&mut s);
    (reads, got, s.particles == before)
}

/// The step's boundary distance read
#[test]
fn an_sph_boundary_read_is_checked_when_it_is_made() {
    let (reads, got, kept) = sph_case(false, (0, 0));
    assert_eq!(reads, (1, 1));
    assert_eq!(got, Err(NO_CLEARANCE));
    assert!(kept, "the particles are as they were");
}

/// The step's boundary normal read
#[test]
fn an_sph_boundary_normal_read_is_checked_when_it_is_made() {
    let (reads, got, kept) = sph_case(false, (1, 0));
    assert_eq!(reads, (1, 1));
    assert_eq!(got, Err(NO_CLEARANCE));
    assert!(kept, "the particles are as they were");
}

/// The hashed step's boundary distance read
#[test]
fn an_sph_hashed_boundary_read_is_checked_when_it_is_made() {
    let (reads, got, kept) = sph_case(true, (0, 0));
    assert_eq!(reads, (1, 1));
    assert_eq!(got, Err(NO_CLEARANCE));
    assert!(kept, "the particles are as they were");
}

/// The hashed step's boundary normal read
#[test]
fn an_sph_hashed_boundary_normal_read_is_checked_when_it_is_made() {
    let (reads, got, kept) = sph_case(true, (1, 0));
    assert_eq!(reads, (1, 1));
    assert_eq!(got, Err(NO_CLEARANCE));
    assert!(kept, "the particles are as they were");
}

// ---------------------------------------------------------------------------
// FluidBody::normal_world: the solid's normal at a point (a point read)
// ---------------------------------------------------------------------------

/// The public normal read of a fluid solid
#[test]
fn a_fluid_solid_normal_read_is_checked_when_it_is_made() {
    let (floor, gate) = gated_floor();
    let map = BoundaryMap::from_sdf(
        &floor,
        v3(-0.2, -0.2, -0.2),
        v3(0.2, 0.2, 0.2),
        Fix128::from_ratio(1, 10),
        Fix128::from_int(1000),
        Fix128::from_ratio(1, 5),
    )
    .expect("unarmed: no walls");
    let body = FluidBody::new(floor, map);
    gate.arm(usize::MAX, usize::MAX);
    body.normal_world(v3(0.0, 0.1, 0.0)).expect("never on");
    assert_eq!(gate.reads(), (0, 1));
    gate.arm(0, 0);
    assert_eq!(body.normal_world(v3(0.0, 0.1, 0.0)), Err(NO_CLEARANCE));
}
