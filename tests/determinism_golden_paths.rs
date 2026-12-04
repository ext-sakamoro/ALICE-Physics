//! Cross-platform determinism goldens for the stepping paths and scene
//! features the other goldens do not run.
//!
//! `tests/determinism_golden_coverage.rs` lists every combination of solver
//! backend × stepping entry point and every scene feature a world step has,
//! and checks which of them a golden pins. The goldens here pin the ones the
//! older files left out: the TGS backend on `step`, `step_n` and `try_step`,
//! the entry points other than `step` on XPBD, ball joints, sleeping,
//! continuous collision, the non-default broadphases and a registered
//! participant.
//!
//! Not pinned here: TGS on the parallel and GPU-bridge entry points. Those
//! currently give the XPBD result bit for bit (the backend setting is not
//! read on those paths), and whether that is the intended behaviour is not
//! decided, so a golden would fix one answer in advance. They stay listed as
//! gaps in `tests/determinism_golden_coverage.rs`.
//!
//! Each test first checks a closed-form or physical invariant of the result
//! (so a changed digest comes with a statement of what the physics did) and
//! then pins the SHA-256 of position, velocity, rotation and angular velocity
//! of every body, in the same byte layout as `tests/determinism_golden_contacts.rs`.
//!
//! Each entry point has its own small helper and the backend is passed in as
//! a value, so the code a test reaches names only the entry point and the
//! backend it pins (the coverage check reads that code).
//!
//! # Path scene
//!
//! `PhysicsConfig::default()` with the given backend, frame damping 1 and
//! sleeping disabled. A static ground sphere of radius `10^6` whose top is
//! `y = 0`, two balls of radius 1/2 and mass 1 stacked on it (contacts), and
//! a pendulum: a static pivot and a bob of mass 1 held at distance 1 by a
//! ball joint (constraint solving). `dt = 1/60 s`, 90 frames.

#![cfg(feature = "std")]

use alice_physics_core::coupling_medium::{DragMedium, MEDIUM_OBS_MOMENTUM};
use alice_physics_core::joint::{BallJoint, Joint};
use alice_physics_core::math::{Fix128, Vec3Fix};
#[cfg(feature = "parallel")]
use alice_physics_core::solver::DistanceConstraint;
use alice_physics_core::solver::{Broadphase, PhysicsConfig, PhysicsWorld, RigidBody};
use alice_physics_core::{SleepConfig, SolverBackend, WorldCcdConfig};
use sha2::{Digest, Sha256};

const FRAMES: usize = 90;
const GROUND_R: i64 = 1_000_000;

fn dt() -> Fix128 {
    Fix128::from_ratio(1, 60)
}

fn v3(x: Fix128, y: Fix128, z: Fix128) -> Vec3Fix {
    Vec3Fix::new(x, y, z)
}

fn write_fix(out: &mut Vec<u8>, f: Fix128) {
    out.extend_from_slice(&f.hi.to_le_bytes());
    out.extend_from_slice(&f.lo.to_le_bytes());
}

/// SHA-256 of position, velocity, rotation and angular velocity of every
/// body, as hex (the layout of `tests/determinism_golden_contacts.rs`).
fn hash_world(w: &PhysicsWorld) -> String {
    let mut bytes = Vec::with_capacity(w.bodies.len() * 13 * 16);
    for b in &w.bodies {
        for f in [
            b.position.x,
            b.position.y,
            b.position.z,
            b.velocity.x,
            b.velocity.y,
            b.velocity.z,
            b.rotation.x,
            b.rotation.y,
            b.rotation.z,
            b.rotation.w,
            b.angular_velocity.x,
            b.angular_velocity.y,
            b.angular_velocity.z,
        ] {
            write_fix(&mut bytes, f);
        }
    }
    let digest: [u8; 32] = Sha256::digest(&bytes).into();
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn assert_golden(scenario: &str, actual: &str, expected: &str) {
    assert_eq!(
        actual, expected,
        "\npath golden '{scenario}'\n  expected: {expected}\n  actual:   {actual}\n\
         Update the constant only for a deliberate simulation change whose invariant \
         still holds; a mismatch on one platform only is a determinism bug."
    );
}

/// Bodies of the path scene: 0 ground, 1 lower ball, 2 upper ball, 3 pivot, 4 bob.
const LOWER: usize = 1;
const UPPER: usize = 2;
const PIVOT: usize = 3;
const BOB: usize = 4;

fn path_scene(backend: SolverBackend) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(PhysicsConfig {
        solver_backend: backend,
        damping_rate: Fix128::ZERO,
        ..PhysicsConfig::default()
    });
    w.set_sleep_config(SleepConfig {
        time_to_sleep: Fix128 {
            hi: i64::MAX,
            lo: u64::MAX,
        },
        ..SleepConfig::default()
    });
    let r = Fix128::from_int(GROUND_R);
    w.add_body_with_radius(RigidBody::new_static(v3(Fix128::ZERO, -r, Fix128::ZERO)), r);
    let half = Fix128::from_ratio(1, 2);
    w.add_body_with_radius(
        RigidBody::new_dynamic(v3(Fix128::ZERO, half, Fix128::ZERO), Fix128::ONE),
        half,
    );
    w.add_body_with_radius(
        RigidBody::new_dynamic(
            v3(Fix128::ZERO, Fix128::from_ratio(8, 5), Fix128::ZERO),
            Fix128::ONE,
        ),
        half,
    );
    let pivot = w.add_body(RigidBody::new_static(Vec3Fix::from_int(5, 4, 0)));
    let bob = w.add_body(RigidBody::new_dynamic(
        Vec3Fix::from_int(6, 4, 0),
        Fix128::ONE,
    ));
    w.add_joint(Joint::Ball(BallJoint::new(
        pivot,
        bob,
        Vec3Fix::ZERO,
        Vec3Fix::from_int(-1, 0, 0),
    )));
    w
}

/// The path scene after [`FRAMES`] frames still has its balls resting on the
/// ground and on each other and its pendulum at length 1 (a solver that lost
/// a contact or the joint fails here before the digest is compared).
fn check_path_scene(w: &PhysicsWorld, what: &str) {
    let y = |i: usize| w.bodies[i].position.y.to_f64();
    for b in &w.bodies {
        assert!(
            b.position.x.to_f64().is_finite() && b.position.y.to_f64().is_finite(),
            "{what}: non-finite state"
        );
    }
    assert!(
        (y(LOWER) - 0.5).abs() < 0.05,
        "{what}: lower ball at y = {}",
        y(LOWER)
    );
    assert!(
        (y(UPPER) - y(LOWER) - 1.0).abs() < 0.05,
        "{what}: upper ball {} above lower {}",
        y(UPPER),
        y(LOWER)
    );
    let d = w.bodies[BOB].position - w.bodies[PIVOT].position;
    let len = d.length().to_f64();
    assert!((len - 1.0).abs() < 0.05, "{what}: pendulum length {len}");
    assert!(
        w.bodies[BOB].position.y.to_f64() < 4.0,
        "{what}: the bob did not swing down"
    );
}

fn run_step(mut w: PhysicsWorld) -> PhysicsWorld {
    for _ in 0..FRAMES {
        w.step(dt());
    }
    w
}

fn run_step_n(mut w: PhysicsWorld) -> PhysicsWorld {
    w.step_n(FRAMES, dt());
    w
}

fn run_try_step(mut w: PhysicsWorld) -> PhysicsWorld {
    for _ in 0..FRAMES {
        w.try_step(dt()).expect("no participant can fail");
    }
    w
}

#[cfg(feature = "parallel")]
fn run_step_parallel(mut w: PhysicsWorld) -> PhysicsWorld {
    for _ in 0..FRAMES {
        w.step_parallel(dt());
    }
    w
}

#[cfg(feature = "parallel")]
fn run_try_step_parallel(mut w: PhysicsWorld) -> PhysicsWorld {
    for _ in 0..FRAMES {
        w.try_step_parallel(dt()).expect("no participant can fail");
    }
    w
}

/// A bridge that hands everything back as it was sent: islands, contact
/// constraints and body positions come back unchanged and its solve
/// iterations do nothing. `step_with_bridge` / `substep_with_bridge` then run
/// their CPU stages around a contact and joint solve that changes nothing; the
/// goldens pin that path, not a GPU solver.
#[cfg(feature = "gpu-solver-bridge")]
#[derive(Default)]
struct IdentityBridge {
    positions: Vec<[Fix128; 3]>,
    velocities: Vec<[Fix128; 3]>,
    constraints: Vec<alice_physics_core::solver::ContactConstraint>,
    body_positions: Vec<[Fix128; 3]>,
}

#[cfg(feature = "gpu-solver-bridge")]
impl alice_physics_core::gpu_bridge::GpuSolverBridge for IdentityBridge {
    fn semantics_id(&self) -> [u8; 32] {
        alice_physics_core::PHYSICS_SEMANTICS_ID
    }

    fn send_island(&mut self, p: &[[Fix128; 3]], v: &[[Fix128; 3]]) {
        self.positions = p.to_vec();
        self.velocities = v.to_vec();
    }
    fn dispatch_iterations(&mut self, _iters: u32, _dt: Fix128) {}
    fn recv_island(&self, p: &mut [[Fix128; 3]], v: &mut [[Fix128; 3]]) {
        p.copy_from_slice(&self.positions);
        v.copy_from_slice(&self.velocities);
    }
    fn assert_bit_exact_vs_cpu(
        &self,
        _fixture: &alice_physics_core::gpu_bridge::DiffFixture,
    ) -> Result<(), alice_physics_core::gpu_bridge::GpuDivergence> {
        Ok(())
    }
    fn send_contact_constraints(&mut self, c: &[alice_physics_core::solver::ContactConstraint]) {
        self.constraints = c.to_vec();
    }
    fn send_body_state(&mut self, positions: &[[Fix128; 3]], _inv_masses: &[Fix128]) {
        self.body_positions = positions.to_vec();
    }
    fn dispatch_contact_solve_iteration(&mut self, _warm_start_factor: Fix128) {}
    fn recv_contact_constraints(&self, c: &mut [alice_physics_core::solver::ContactConstraint]) {
        c.clone_from_slice(&self.constraints);
    }
    fn recv_body_positions(&self, positions: &mut [[Fix128; 3]]) {
        positions.copy_from_slice(&self.body_positions);
    }
    fn send_joints(&mut self, _joints: &[Joint]) {}
    fn send_body_rotations(&mut self, _rotations: &[[Fix128; 4]]) {}
    fn dispatch_joint_solve_iteration(&mut self, _dt: Fix128) {}
}

#[cfg(feature = "gpu-solver-bridge")]
fn run_step_with_bridge(mut w: PhysicsWorld) -> PhysicsWorld {
    let mut bridge = IdentityBridge::default();
    for _ in 0..FRAMES {
        w.step_with_bridge(&mut bridge, dt())
            .expect("the bridge computes under this build's semantics");
    }
    w
}

/// One substep per call, at the substep width of the default config.
#[cfg(feature = "gpu-solver-bridge")]
fn run_substep_with_bridge(mut w: PhysicsWorld) -> PhysicsWorld {
    let mut bridge = IdentityBridge::default();
    let substeps = w.config.substeps;
    let h = dt() / Fix128::from_int(substeps as i64);
    for _ in 0..FRAMES * substeps {
        w.substep_with_bridge(&mut bridge, h)
            .expect("the bridge computes under this build's semantics");
    }
    w
}

// ── XPBD ────────────────────────────────────────────────────────────────────

const GOLDEN_XPBD_STEP: &str = "591fe674799234fb89e49762b49ecdda25da20cc66066b67ba74bb8bb833aa2f";

#[test]
fn golden_path_xpbd_step() {
    let w = run_step(path_scene(SolverBackend::Xpbd));
    check_path_scene(&w, "xpbd step");
    assert_golden("xpbd step", &hash_world(&w), GOLDEN_XPBD_STEP);
}

/// `step_n(n, dt)` is `n` calls of `step(dt)`: same digest.
#[test]
fn golden_path_xpbd_step_n() {
    let w = run_step_n(path_scene(SolverBackend::Xpbd));
    check_path_scene(&w, "xpbd step_n");
    assert_golden("xpbd step_n", &hash_world(&w), GOLDEN_XPBD_STEP);
}

/// Without participants `try_step` is `step`: same digest.
#[test]
fn golden_path_xpbd_try_step() {
    let w = run_try_step(path_scene(SolverBackend::Xpbd));
    check_path_scene(&w, "xpbd try_step");
    assert_golden("xpbd try_step", &hash_world(&w), GOLDEN_XPBD_STEP);
}

/// The batched solve orders constraints by graph colour, not by index, so it
/// is its own golden (see `PhysicsWorld::step_parallel`).
#[cfg(feature = "parallel")]
const GOLDEN_XPBD_STEP_PARALLEL: &str =
    "591fe674799234fb89e49762b49ecdda25da20cc66066b67ba74bb8bb833aa2f";

#[cfg(feature = "parallel")]
#[test]
fn golden_path_xpbd_step_parallel() {
    let w = run_step_parallel(path_scene(SolverBackend::Xpbd));
    check_path_scene(&w, "xpbd step_parallel");
    assert_golden(
        "xpbd step_parallel",
        &hash_world(&w),
        GOLDEN_XPBD_STEP_PARALLEL,
    );
}

#[cfg(feature = "parallel")]
#[test]
fn golden_path_xpbd_try_step_parallel() {
    let w = run_try_step_parallel(path_scene(SolverBackend::Xpbd));
    check_path_scene(&w, "xpbd try_step_parallel");
    assert_golden(
        "xpbd try_step_parallel",
        &hash_world(&w),
        GOLDEN_XPBD_STEP_PARALLEL,
    );
}

#[cfg(feature = "gpu-solver-bridge")]
const GOLDEN_XPBD_STEP_WITH_BRIDGE: &str =
    "ba1f98c44be71f65865464cb24907e12d8fc9e53322e3a298a8ab2cf652e63bc";

#[cfg(feature = "gpu-solver-bridge")]
#[test]
fn golden_path_xpbd_step_with_bridge() {
    let w = run_step_with_bridge(path_scene(SolverBackend::Xpbd));
    assert!(w.bodies.iter().all(|b| b.position.y.to_f64().is_finite()));
    assert_golden(
        "xpbd step_with_bridge",
        &hash_world(&w),
        GOLDEN_XPBD_STEP_WITH_BRIDGE,
    );
}

/// `step_with_bridge` is a loop of `substep_with_bridge` over the substeps
/// of each frame: same digest.
#[cfg(feature = "gpu-solver-bridge")]
#[test]
fn golden_path_xpbd_substep_with_bridge() {
    let w = run_substep_with_bridge(path_scene(SolverBackend::Xpbd));
    assert!(w.bodies.iter().all(|b| b.position.y.to_f64().is_finite()));
    assert_golden(
        "xpbd substep_with_bridge",
        &hash_world(&w),
        GOLDEN_XPBD_STEP_WITH_BRIDGE,
    );
}

// ── TGS on the paths that do not consult the backend ────────────────────────
//
// `step_parallel`, `try_step_parallel`, `step_with_bridge` and
// `substep_with_bridge` run the XPBD substep loop whatever
// `config.solver_backend` says (see their documentation). These goldens pin
// that relation: a TGS world stepped through one of them gives the XPBD
// digest of the same path.

/// Asserts that the stepped world `w` is configured with `backend` and has
/// the digest `expected`. Both are read from the one world passed in, so a
/// second world (or one whose backend was changed before stepping) cannot
/// stand in for it.
#[cfg(any(feature = "parallel", feature = "gpu-solver-bridge"))]
fn assert_stepped_with(scenario: &str, w: &PhysicsWorld, backend: SolverBackend, expected: &str) {
    assert_eq!(
        w.config.solver_backend, backend,
        "{scenario}: the world was not stepped with {backend:?}"
    );
    assert_golden(scenario, &hash_world(w), expected);
}

#[cfg(feature = "parallel")]
#[test]
fn golden_path_tgs_step_parallel_gives_the_xpbd_bits() {
    let w = run_step_parallel(path_scene(SolverBackend::Tgs));
    check_path_scene(&w, "tgs step_parallel");
    assert_stepped_with(
        "tgs step_parallel",
        &w,
        SolverBackend::Tgs,
        GOLDEN_XPBD_STEP_PARALLEL,
    );
}

#[cfg(feature = "parallel")]
#[test]
fn golden_path_tgs_try_step_parallel_gives_the_xpbd_bits() {
    let w = run_try_step_parallel(path_scene(SolverBackend::Tgs));
    check_path_scene(&w, "tgs try_step_parallel");
    assert_stepped_with(
        "tgs try_step_parallel",
        &w,
        SolverBackend::Tgs,
        GOLDEN_XPBD_STEP_PARALLEL,
    );
}

#[cfg(feature = "gpu-solver-bridge")]
#[test]
fn golden_path_tgs_step_with_bridge_gives_the_xpbd_bits() {
    let w = run_step_with_bridge(path_scene(SolverBackend::Tgs));
    assert!(w.bodies.iter().all(|b| b.position.y.to_f64().is_finite()));
    assert_stepped_with(
        "tgs step_with_bridge",
        &w,
        SolverBackend::Tgs,
        GOLDEN_XPBD_STEP_WITH_BRIDGE,
    );
}

#[cfg(feature = "gpu-solver-bridge")]
#[test]
fn golden_path_tgs_substep_with_bridge_gives_the_xpbd_bits() {
    let w = run_substep_with_bridge(path_scene(SolverBackend::Tgs));
    assert!(w.bodies.iter().all(|b| b.position.y.to_f64().is_finite()));
    assert_stepped_with(
        "tgs substep_with_bridge",
        &w,
        SolverBackend::Tgs,
        GOLDEN_XPBD_STEP_WITH_BRIDGE,
    );
}

// ── TGS ─────────────────────────────────────────────────────────────────────

// re-recorded (from 1b0629a4…) when the TGS contact prepare began to read every contact's
// approach and bounce before applying any warm start (a ball resting on another no longer
// takes the load the lower contact carries as approach; tests/analytic_restitution_stack_and_cradle.rs)
const GOLDEN_TGS_STEP: &str = "852bbcfa66f1919f88cef05666273d6111999d9e78bb59e6b84615ba2a1f9369";

#[test]
fn golden_path_tgs_step() {
    let w = run_step(path_scene(SolverBackend::Tgs));
    check_path_scene(&w, "tgs step");
    assert_golden("tgs step", &hash_world(&w), GOLDEN_TGS_STEP);
}

#[test]
fn golden_path_tgs_step_n() {
    let w = run_step_n(path_scene(SolverBackend::Tgs));
    check_path_scene(&w, "tgs step_n");
    assert_golden("tgs step_n", &hash_world(&w), GOLDEN_TGS_STEP);
}

#[test]
fn golden_path_tgs_try_step() {
    let w = run_try_step(path_scene(SolverBackend::Tgs));
    check_path_scene(&w, "tgs try_step");
    assert_golden("tgs try_step", &hash_world(&w), GOLDEN_TGS_STEP);
}

// ── Scene features ──────────────────────────────────────────────────────────

/// Balls dropped onto the ground with sleeping on: after they settle every
/// dynamic body is asleep, and the digest pins the state the sleep decision left.
/// Re-recorded when damping became a rate per second: the scene's retention 0.9
/// per step of 1/60 s is now the rate `-ln(0.9)·60`, applied in closed form.
const GOLDEN_SLEEPING: &str = "b30dc433eba41db85b48f3b717da4bc70dbb6bb03737f4ca623812737ff7cc7e";

#[test]
fn golden_sleeping() {
    let mut w = PhysicsWorld::new(PhysicsConfig {
        // the loss per step of the former retention 0.9 at dt = 1/60
        damping_rate: -Fix128::from_ratio(9, 10).ln() * Fix128::from_int(60),
        ..PhysicsConfig::default()
    });
    w.set_sleep_config(SleepConfig {
        time_to_sleep: Fix128::from_ratio(30, 60),
        ..SleepConfig::default()
    });
    let r = Fix128::from_int(GROUND_R);
    w.add_body_with_radius(RigidBody::new_static(v3(Fix128::ZERO, -r, Fix128::ZERO)), r);
    let half = Fix128::from_ratio(1, 2);
    for x in [-3_i64, 0, 3] {
        w.add_body_with_radius(
            RigidBody::new_dynamic(
                v3(Fix128::from_int(x), Fix128::ONE, Fix128::ZERO),
                Fix128::ONE,
            ),
            half,
        );
    }
    for _ in 0..600 {
        w.step(dt());
    }
    for i in 1..w.bodies.len() {
        assert!(w.is_sleeping(i), "body {i} is still awake after 600 frames");
        assert!((w.bodies[i].position.y.to_f64() - 0.5).abs() < 0.05);
    }
    assert_golden("sleeping", &hash_world(&w), GOLDEN_SLEEPING);
}

/// A sphere of radius 1/4 at 640 m/s toward a still plate 1/32 thick, one
/// substep of 1/64 s: with continuous collision on it stops on the near face,
/// `x = 5 − 1/64 − 1/4`, and leaves with half the speed (restitution 1/2).
const GOLDEN_CONTINUOUS_COLLISION: &str =
    "afb100a521cc3d308a842b963c1e97112ac2cd824040bb2a65fdb81c846b4d7a";

#[test]
fn golden_continuous_collision() {
    use alice_physics_core::material::PhysicsMaterial;
    use alice_physics_core::shape::Shape;
    let mut w = PhysicsWorld::new(PhysicsConfig {
        substeps: 1,
        gravity: Vec3Fix::ZERO,
        damping_rate: Fix128::ZERO,
        ..PhysicsConfig::default()
    });
    w.set_continuous_collision(WorldCcdConfig::on());
    let plate = w.add_body(RigidBody::new_static(Vec3Fix::from_int(5, 0, 0)));
    w.set_body_shape(
        plate,
        &Shape::Box {
            half_extents: v3(
                Fix128::from_ratio(1, 64),
                Fix128::from_int(2),
                Fix128::from_int(2),
            ),
        },
    );
    let mut ball = RigidBody::new_dynamic(Vec3Fix::ZERO, Fix128::ONE);
    ball.velocity = Vec3Fix::from_int(640, 0, 0);
    let s = w.add_body_with_radius(ball, Fix128::from_ratio(1, 4));
    let id = w.material_table.register(PhysicsMaterial::new(
        1,
        Fix128::ZERO,
        Fix128::from_ratio(1, 2),
    ));
    for i in 0..w.bodies.len() {
        w.set_body_material(i, id);
    }
    let h = Fix128::from_ratio(1, 64);
    w.step(h);
    let x = w.bodies[s].position.x.to_f64();
    let vx = w.bodies[s].velocity.x.to_f64();
    assert!(
        (x - (5.0 - 1.0 / 64.0 - 0.25)).abs() < 1e-6,
        "stopped at x = {x}"
    );
    assert!((vx + 320.0).abs() < 1e-6, "left at vx = {vx}");
    for _ in 0..4 {
        w.step(h);
    }
    assert!(
        w.bodies[s].position.x.to_f64() < 5.0,
        "the sphere tunnelled through the plate"
    );
    assert_golden(
        "continuous collision",
        &hash_world(&w),
        GOLDEN_CONTINUOUS_COLLISION,
    );
}

/// Every broadphase finds the same pairs, so the path scene steps to the
/// same bits under each (`Broadphase` documents this); the non-default kinds
/// are pinned to the default's digest.
#[test]
fn golden_broadphase_dynamic_tree() {
    let mut w = path_scene(SolverBackend::Xpbd);
    w.set_broadphase(Broadphase::DynamicTree);
    let w = run_step(w);
    check_path_scene(&w, "dynamic tree");
    assert_golden("broadphase dynamic tree", &hash_world(&w), GOLDEN_XPBD_STEP);
}

#[test]
fn golden_broadphase_hybrid() {
    let mut w = path_scene(SolverBackend::Xpbd);
    w.set_broadphase(Broadphase::Hybrid);
    let w = run_step(w);
    check_path_scene(&w, "hybrid");
    assert_golden("broadphase hybrid", &hash_world(&w), GOLDEN_XPBD_STEP);
}

/// Two bodies of masses 2 and 4 coupled to a drag medium of mass 8, no
/// gravity, no damping, no contact: the total momentum of bodies and medium
/// is conserved exactly (power-of-two masses), and the digest pins the
/// exchange.
const GOLDEN_PARTICIPANT: &str = "9c7570924c57b15bd5a3d71cde6a0d9b67ef0b2b8f9ef4da09b827f9e2b8c30f";

#[test]
fn golden_participant() {
    let mut w = PhysicsWorld::new(PhysicsConfig {
        gravity: Vec3Fix::ZERO,
        damping_rate: Fix128::ZERO,
        ..PhysicsConfig::default()
    });
    let mut a = RigidBody::new_dynamic(Vec3Fix::from_int(-2, 0, 0), Fix128::from_int(2));
    a.velocity = Vec3Fix::from_int(3, -1, 0);
    let mut b = RigidBody::new_dynamic(Vec3Fix::from_int(2, 0, 0), Fix128::from_int(4));
    b.velocity = Vec3Fix::from_int(-1, 2, 1);
    let ia = w.add_body(a);
    let ib = w.add_body(b);
    let mut medium = DragMedium::new(Fix128::from_int(8), Vec3Fix::ZERO).expect("medium");
    medium
        .couple(ia, Fix128::from_ratio(1, 2))
        .expect("couple a");
    medium
        .couple(ib, Fix128::from_ratio(1, 4))
        .expect("couple b");
    let index = w.add_participant(Box::new(medium)).expect("register");
    let momentum = |w: &PhysicsWorld| {
        w.bodies[ia].velocity * Fix128::from_int(2) + w.bodies[ib].velocity * Fix128::from_int(4)
    };
    let before = momentum(&w);
    for _ in 0..FRAMES {
        w.try_step(dt()).expect("step");
    }
    let Some(alice_physics_core::world_participant::Observed::Exact(sink)) =
        w.observe_participant(index)
    else {
        panic!("medium observation missing");
    };
    let get = |ch: u32| {
        sink.values()
            .iter()
            .find(|(c, _)| *c == ch)
            .map(|(_, v)| *v)
            .expect("momentum channel")
    };
    let medium_momentum = Vec3Fix::new(
        get(MEDIUM_OBS_MOMENTUM),
        get(MEDIUM_OBS_MOMENTUM + 1),
        get(MEDIUM_OBS_MOMENTUM + 2),
    );
    let total = momentum(&w) + medium_momentum;
    assert_eq!(total, before, "body + medium momentum is not conserved");
    assert_golden("participant", &hash_world(&w), GOLDEN_PARTICIPANT);
}

// ── Paths the backend × entry rows do not reach ─────────────────────────────

/// The path scene with a chain of three distance constraints hanging from
/// the pivot: each inner link is shared by two constraints, so a colouring
/// that ignored the serial order would visit them in another order than
/// `step` (index order).
#[cfg(feature = "parallel")]
fn shared_body_scene() -> PhysicsWorld {
    let mut w = path_scene(SolverBackend::Xpbd);
    let link = |w: &mut PhysicsWorld, x: i64| {
        w.add_body(RigidBody::new_dynamic(
            Vec3Fix::from_int(x, 6, 0),
            Fix128::ONE,
        ))
    };
    let (l1, l2, l3) = (link(&mut w, 6), link(&mut w, 7), link(&mut w, 8));
    let rod = |a: usize, b: usize| {
        DistanceConstraint::new(a, b, Vec3Fix::ZERO, Vec3Fix::ZERO, Fix128::ONE)
    };
    w.add_distance_constraint(rod(PIVOT, l1));
    w.add_distance_constraint(rod(l1, l2));
    w.add_distance_constraint(rod(l2, l3));
    w
}

#[cfg(feature = "parallel")]
const GOLDEN_STEP_PARALLEL_SHARED_BODY: &str =
    "9fde7bda6853494332e8c600aa9ed41841558419df0201968e4c84d9b3d3f1a2";

/// `step_parallel` where constraints share a body gives the bits of `step`:
/// the colouring keeps every body's constraints in the serial order, and
/// constraints on disjoint bodies commute. Re-recorded (from `412bed13…`,
/// which pinned the first-free colouring's order, different from `step`)
/// when the colouring took the serial order.
#[cfg(feature = "parallel")]
#[test]
fn golden_step_parallel_shared_bodies_equal_step() {
    let w = run_step_parallel(shared_body_scene());
    assert!(w.bodies.iter().all(|b| b.position.y.to_f64().is_finite()));
    let sequential = run_step(shared_body_scene());
    assert_eq!(
        hash_world(&w),
        hash_world(&sequential),
        "step_parallel and step differ where constraints share a body"
    );
    assert_golden(
        "step_parallel shared bodies",
        &hash_world(&w),
        GOLDEN_STEP_PARALLEL_SHARED_BODY,
    );
}

/// `step` with a bridge installed by `set_gpu_solver_bridge`: the contact
/// solve goes through the bridge, the same route as `step_with_bridge`, and
/// gives its digest.
#[cfg(feature = "gpu-solver-bridge")]
#[test]
fn golden_installed_bridge() {
    let mut w = path_scene(SolverBackend::Xpbd);
    w.set_gpu_solver_bridge(Some(Box::new(IdentityBridge::default())))
        .expect("the bridge computes under this build's semantics");
    let w = run_step(w);
    assert!(w.bodies.iter().all(|b| b.position.y.to_f64().is_finite()));
    assert_golden(
        "installed bridge",
        &hash_world(&w),
        GOLDEN_XPBD_STEP_WITH_BRIDGE,
    );
}

const GOLDEN_AXIS_LOCK_XPBD: &str =
    "a734dc9811ff7f0b693d1f9e36ede1cfdba0cef1e7881f39374281b7f28f6d19";
const GOLDEN_AXIS_LOCK_TGS: &str =
    "6e459342b978d86bfd5215b42afea89c10c5a600e9a9675738f11294a5954205";

/// The axis-lock scene stepped 60 frames on `backend`: a ball dropped onto a dynamic shelf
/// with every axis locked, and a thrown body locked to the x-y plane. The locked coordinates are
/// checked exactly before the world is returned.
fn axis_lock_world(backend: SolverBackend) -> PhysicsWorld {
    use alice_physics_core::AxisLock;
    let mut w = PhysicsWorld::new(PhysicsConfig {
        solver_backend: backend,
        ..PhysicsConfig::default()
    });
    let shelf = w.add_body_with_radius(
        RigidBody::new_dynamic(Vec3Fix::from_int(0, 2, 0), Fix128::from_int(4)),
        Fix128::ONE,
    );
    w.set_body_axis_lock(shelf, AxisLock::ALL);
    let ball = w.add_body_with_radius(
        RigidBody::new_dynamic(Vec3Fix::from_int(0, 5, 0), Fix128::ONE),
        Fix128::ONE,
    );
    let mut thrown = RigidBody::new_dynamic(Vec3Fix::from_int(6, 8, 1), Fix128::ONE);
    thrown.velocity = Vec3Fix::from_int(1, 2, 3);
    thrown.angular_velocity = Vec3Fix::from_int(1, 1, 2);
    let planar = w.add_body(thrown);
    w.set_body_axis_lock(
        planar,
        AxisLock::LINEAR_Z | AxisLock::ANGULAR_X | AxisLock::ANGULAR_Y,
    );
    for _ in 0..60 {
        w.step(Fix128::from_ratio(1, 60));
    }
    assert_eq!(
        w.bodies[shelf].position,
        Vec3Fix::from_int(0, 2, 0),
        "{backend:?}"
    );
    assert_eq!(w.bodies[planar].position.z, Fix128::ONE, "{backend:?}");
    assert_eq!(w.bodies[planar].rotation.x, Fix128::ZERO, "{backend:?}");
    assert!(
        w.bodies[ball].position.y < Fix128::from_int(5),
        "{backend:?}"
    );
    w
}

/// Axis locks on both backends, pinned after 60 frames. Not yet a row of the stepping
/// coverage (`determinism_golden_coverage.rs`): a row there is an entry of
/// `PHYSICS_SEMANTICS_PINS`, so adding it moves `PHYSICS_SEMANTICS_ID`, which waits for the
/// next identifier move.
#[test]
fn golden_axis_lock() {
    assert_golden(
        "axis lock xpbd",
        &hash_world(&axis_lock_world(SolverBackend::Xpbd)),
        GOLDEN_AXIS_LOCK_XPBD,
    );
    assert_golden(
        "axis lock tgs",
        &hash_world(&axis_lock_world(SolverBackend::Tgs)),
        GOLDEN_AXIS_LOCK_TGS,
    );
}
