//! Cross-platform determinism golden tests (v1.0 Item E, Phase 1).
//!
//! Each test runs a fixed physics scenario for a fixed number of steps,
//! serialises the final body state to bytes, computes a SHA-256 hash,
//! and compares it against a hard-coded golden hash. The golden hash is
//! recorded on Mac aarch64 and expected to match bit-for-bit on every
//! supported platform (Item E goal: macOS ARM + macOS x86 + Linux ARM +
//! Linux x86 + Windows + WASM).
//!
//! # How to regenerate a golden hash
//!
//! When a test fails because the simulation intentionally changed:
//!
//! 1. Run the failing test with `--nocapture` to see the actual hash.
//! 2. Copy the "actual" hex string into the corresponding `GOLDEN_*`
//!    constant.
//! 3. Commit the fixture update in the same PR as the simulation change
//!    so reviewers can attribute the drift.
//!
//! Intentional drift (algorithm improvement, bugfix) is a semver-minor
//! event at pre-1.0; post-1.0 it requires a v2.0 major bump unless the
//! drift is a documented bugfix.
//!
//! # Cross-platform failure diagnosis
//!
//! If the fixture matches on Mac aarch64 but fails on Linux x86 /
//! Windows / WASM, the divergence is a **platform drift** — a real
//! determinism bug that must be fixed at the source (typically an
//! errant `f32` / `f64` operation slipping into a nominally Fix128
//! code path, or a SIMD gate that produces different bit patterns).

#![cfg(feature = "std")]

use alice_physics_core::cfd_solver::CfdSolver;
use alice_physics_core::cloth::Cloth;
use alice_physics_core::collider::Capsule;
use alice_physics_core::eulerian_grid::MacGrid;
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use alice_physics_core::secondary_chain::{
    ChainConfig, ChainInput, ChainLimit, ChainParams, ChainParticle, SecondaryChain,
};
use alice_physics_core::solver::{DistanceConstraint, PhysicsConfig, PhysicsWorld, RigidBody};
use alice_physics_core::trimesh::TriMesh;
use sha2::{Digest, Sha256};

/// Serialise a single body's kinematic state to a stable byte layout.
///
/// The layout is `(position.hi, position.lo, position.hi, position.lo,
/// position.hi, position.lo, velocity.hi, ...)` for a total of
/// 6 × 16 bytes = 96 bytes per body: 3 position components × 2 limbs
/// each, then 3 velocity components × 2 limbs each. Fix128 is stored
/// as `(i64 hi, u64 lo)`, so we write each limb as little-endian bytes.
///
/// The rotation quaternion + angular velocity are omitted for Phase 1
/// scenarios that don't rely on them; more elaborate scenarios can
/// extend this helper with a second variant.
fn serialise_body(out: &mut Vec<u8>, body: &RigidBody) {
    let write_fix = |out: &mut Vec<u8>, f: Fix128| {
        out.extend_from_slice(&f.hi.to_le_bytes());
        out.extend_from_slice(&f.lo.to_le_bytes());
    };
    write_fix(out, body.position.x);
    write_fix(out, body.position.y);
    write_fix(out, body.position.z);
    write_fix(out, body.velocity.x);
    write_fix(out, body.velocity.y);
    write_fix(out, body.velocity.z);
}

/// Hash a physics world's body state at the current step.
fn hash_world(world: &PhysicsWorld) -> [u8; 32] {
    let mut bytes: Vec<u8> = Vec::with_capacity(world.body_count() * 96);
    for body in &world.bodies {
        serialise_body(&mut bytes, body);
    }
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    hasher.finalize().into()
}

fn hash_hex(hash: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in hash {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn assert_golden(scenario: &str, actual: [u8; 32], expected_hex: &str) {
    let actual_hex = hash_hex(&actual);
    assert_eq!(
        actual_hex,
        expected_hex,
        "\n\
         determinism golden test failed for scenario '{scenario}'\n\
           expected: {expected_hex}\n\
           actual:   {actual_hex}\n\
         \n\
         If this is a deliberate simulation change:\n\
         - Update the GOLDEN_{scenario_upper} constant in \
           tests/determinism_golden.rs to '{actual_hex}'\n\
         - Commit the fixture update in the same PR as the simulation change\n\
         \n\
         If this is a platform drift (fixture matches on Mac aarch64 but fails\n\
         on another platform), it's a determinism bug — investigate the source\n\
         of platform-dependent bit patterns.",
        scenario = scenario,
        scenario_upper = scenario.to_uppercase(),
        expected_hex = expected_hex,
        actual_hex = actual_hex,
    );
}

// ============================================================================
// Golden fixtures
// ============================================================================

/// **Scenario 1**: five dynamic bodies and a static body under gravity of
/// (0, -10, 0) for 200 steps at dt = 1/60 s.
///
/// Exercises: gravity integration and frame / linear damping. Every body is
/// added with `add_body` (no collision radius), so no contact is generated:
/// the bodies fall past the static body and the restitution set on them is
/// never used. Contacts are pinned by `tests/determinism_golden_contacts.rs`.
/// No SIMD-only paths involved (SIMD is opt-in via `simd` feature; this test
/// runs with default features).
///
/// Re-recorded when XPBD began keeping the predicted velocity of bodies the
/// solve did not move (`v = v_pred + Δx_corr / h`), and again when damping
/// became a rate per second: the scene's retentions 0.99 (world) and 0.98
/// (per body) per step of 1/60 s are now the rates `-ln(r)·60`, applied in
/// closed form, which rounds differently from the per-step product.
/// `tests/world_participant_conformance.rs` holds a copy.
const GOLDEN_CASCADE: &str = "9f07e32e8aa063af90e157bc2ecf1e1c6846545a7d5afeca1c5390e68a700118";

#[test]
fn determinism_cascade() {
    let config = PhysicsConfig {
        substeps: 4,
        iterations: 8,
        gravity: Vec3Fix::new(Fix128::ZERO, Fix128::from_int(-10), Fix128::ZERO),
        // the loss per step of the former retention 0.99 at dt = 1/60
        damping_rate: -Fix128::from_ratio(99, 100).ln() * Fix128::from_int(60),
        ..Default::default()
    };
    let mut world = PhysicsWorld::new(config);

    // Static floor at y = 0
    let floor = RigidBody::new_static(Vec3Fix::new(
        Fix128::ZERO,
        Fix128::from_int(-1),
        Fix128::ZERO,
    ));
    world.add_body(floor);

    // 5 dynamic spheres at increasing heights and x-offsets
    for i in 0..5 {
        let ball = RigidBody::new_dynamic(
            Vec3Fix::new(
                Fix128::from_int(i as i64),
                Fix128::from_int(5 + i as i64 * 2),
                Fix128::ZERO,
            ),
            Fix128::ONE,
        )
        .with_restitution(Fix128::from_ratio(6, 10))
        // the loss per step of the former retention 0.98 at dt = 1/60
        .with_linear_damping_rate(-Fix128::from_ratio(98, 100).ln() * Fix128::from_int(60));
        world.add_body(ball);
    }

    let dt = Fix128::from_ratio(1, 60);
    for _ in 0..200 {
        world.step(dt).expect("nothing in this scene is refused");
    }

    let hash = hash_world(&world);
    assert_golden("cascade", hash, GOLDEN_CASCADE);
}

/// **Scenario 2**: two dynamic spheres with only gravity, no interaction,
/// for 60 steps. Simplest possible fixture — divergence here indicates
/// a fundamental Fix128 / gravity integration bug.
///
/// Re-recorded when XPBD began keeping the predicted velocity of bodies the
/// solve did not move (`v = v_pred + Δx_corr / h`).
const GOLDEN_FREEFALL: &str = "a96d8e7e2c25bef0fe6775a6189346c3fee5d54f4b235d1858b9d70efe0a6a44";

#[test]
fn determinism_freefall() {
    let config = PhysicsConfig {
        substeps: 1,
        iterations: 1,
        gravity: Vec3Fix::new(Fix128::ZERO, Fix128::from_int(-10), Fix128::ZERO),
        damping_rate: Fix128::ZERO, // no damping
        ..Default::default()
    };
    let mut world = PhysicsWorld::new(config);

    // Two balls at (0, 100, 0) and (5, 100, 0), 1 kg each, no restitution.
    // No floor — they just fall forever.
    for i in 0..2 {
        let ball = RigidBody::new_dynamic(
            Vec3Fix::new(
                Fix128::from_int(i as i64 * 5),
                Fix128::from_int(100),
                Fix128::ZERO,
            ),
            Fix128::ONE,
        );
        world.add_body(ball);
    }

    let dt = Fix128::from_ratio(1, 60);
    for _ in 0..60 {
        world.step(dt).expect("nothing in this scene is refused");
    }

    let hash = hash_world(&world);
    assert_golden("freefall", hash, GOLDEN_FREEFALL);
}

/// **Scenario 3**: single dynamic body with an initial velocity vector,
/// no gravity, 120 steps. Exercises pure kinematic integration without
/// any constraint / contact / gravity coupling.
///
/// Re-recorded when XPBD began keeping the predicted velocity of bodies the
/// solve did not move (`v = v_pred + Δx_corr / h`).
const GOLDEN_KINEMATIC_DRIFT: &str =
    "7d12c7c0d5d74a33655b3eaa10bfdb9ffc5a82fa2cfc670746adddded772fe9e";

#[test]
fn determinism_kinematic_drift() {
    let config = PhysicsConfig {
        substeps: 1,
        iterations: 1,
        gravity: Vec3Fix::ZERO,
        damping_rate: Fix128::ZERO,
        ..Default::default()
    };
    let mut world = PhysicsWorld::new(config);

    let ball = RigidBody::new_dynamic(Vec3Fix::ZERO, Fix128::ONE).with_velocity(Vec3Fix::new(
        Fix128::from_int(1),
        Fix128::from_int(2),
        Fix128::from_int(3),
    ));
    world.add_body(ball);

    let dt = Fix128::from_ratio(1, 60);
    for _ in 0..120 {
        world.step(dt).expect("nothing in this scene is refused");
    }

    let hash = hash_world(&world);
    assert_golden("kinematic_drift", hash, GOLDEN_KINEMATIC_DRIFT);
}

// ============================================================================
// Extended fixtures (Phase 2)
// ============================================================================

fn write_fix128(out: &mut Vec<u8>, f: Fix128) {
    out.extend_from_slice(&f.hi.to_le_bytes());
    out.extend_from_slice(&f.lo.to_le_bytes());
}

fn write_vec3(out: &mut Vec<u8>, v: Vec3Fix) {
    write_fix128(out, v.x);
    write_fix128(out, v.y);
    write_fix128(out, v.z);
}

fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize().into()
}

/// **Scenario 4**: distance-constraint pendulum. Two dynamic bodies
/// linked by a fixed-length `DistanceConstraint`; one heavy pivot,
/// one lighter swinging mass. Exercises constraint iteration under
/// gravity for 240 steps.
///
/// Re-recorded when XPBD began keeping the predicted velocity of bodies the
/// solve did not move (`v = v_pred + Δx_corr / h`), and again when damping
/// became a rate per second: the scene's retentions 0.999 (world) and 0.01
/// (pivot) per step of 1/60 s are now the rates `-ln(r)·60`. Re-recorded (from `8fe963f2…`)
/// when a sleeping body that a step moves (a constraint pulled it) began to wake its island
/// and keep the move, where it had stayed asleep holding the moved pose.
const GOLDEN_JOINT_PENDULUM: &str =
    "d40529f2439e9c76c8195c78d240855cc2125bfebc6a3270b81ea5a7b851442c";

#[test]
fn determinism_joint_pendulum() {
    let config = PhysicsConfig {
        substeps: 2,
        iterations: 8,
        gravity: Vec3Fix::new(Fix128::ZERO, Fix128::from_int(-10), Fix128::ZERO),
        // the loss per step of the former retention 0.999 at dt = 1/60
        damping_rate: -Fix128::from_ratio(999, 1000).ln() * Fix128::from_int(60),
        ..Default::default()
    };
    let mut world = PhysicsWorld::new(config);

    // Pivot: heavy body near origin, high linear damping (near-fixed).
    let pivot = RigidBody::new_dynamic(
        Vec3Fix::new(Fix128::ZERO, Fix128::from_int(10), Fix128::ZERO),
        Fix128::from_int(1_000),
    )
    // the loss per step of the former retention 0.01 at dt = 1/60
    .with_linear_damping_rate(-Fix128::from_ratio(1, 100).ln() * Fix128::from_int(60));
    let pivot_idx = world.add_body(pivot);

    // Bob: lighter body offset in x, will swing under gravity.
    let bob = RigidBody::new_dynamic(
        Vec3Fix::new(Fix128::from_int(3), Fix128::from_int(10), Fix128::ZERO),
        Fix128::from_int(1),
    );
    let bob_idx = world.add_body(bob);

    world.add_distance_constraint(DistanceConstraint::new(
        pivot_idx,
        bob_idx,
        Vec3Fix::ZERO, // anchor on pivot body-local
        Vec3Fix::ZERO, // anchor on bob body-local
        Fix128::from_int(3),
    ));

    let dt = Fix128::from_ratio(1, 60);
    for _ in 0..240 {
        world.step(dt).expect("nothing in this scene is refused");
    }

    let hash = hash_world(&world);
    assert_golden("joint_pendulum", hash, GOLDEN_JOINT_PENDULUM);
}

/// **Joint break**: joints that break carry no correction in the substep they break in. A body
/// on a slider's axis moving across it at 6 m/s (2880 N to hold in the first substep, break
/// force 1000 N) breaks it in the first substep, and a chain
/// anchor → A → B of ball joints whose lower joint (5 N) breaks on the load passed down by the
/// upper one (1000 N, holds). 120 steps of 1/60 s, default config. Recorded 2026-11-12 when a
/// breaking joint stopped applying its correction before being removed (before, the slider's
/// body left at 2919.7 m/s); the first golden on a breaking path. Re-recorded 2026-11-14 when a
/// joint created off its axis stopped being a load (the world closes that error by position),
/// with the slider now broken by its body's velocity.
const GOLDEN_JOINT_BREAK: &str = "0c4bc8ab05d7b646dec0a0c30b151872353081b650191d075554e67dec3cb015";

#[test]
fn determinism_joint_break() {
    use alice_physics_core::joint::{BallJoint, Joint, SliderJoint};
    let mut world = PhysicsWorld::new(PhysicsConfig::default());
    let v = |x: i64, y: i64, z: i64| Vec3Fix::from_int(x, y, z);
    let anchor = world.add_body(RigidBody::new_static(v(3, 6, 0)));
    let slid = world.add_body(RigidBody::new_dynamic(v(6, 6, 0), Fix128::ONE));
    world.bodies[slid].velocity = v(0, 0, 6);
    let mut slider = SliderJoint::new(anchor, slid, v(1, 0, 0), Vec3Fix::ZERO, Vec3Fix::ZERO);
    slider.limit_min = Some(Fix128::from_int(-1));
    slider.break_force = Some(Fix128::from_int(1000));
    world.add_joint(Joint::Slider(slider));
    let top = world.add_body(RigidBody::new_static(v(-3, 6, 0)));
    let a = world.add_body(RigidBody::new_dynamic(v(-3, 5, 0), Fix128::ONE));
    let b = world.add_body(RigidBody::new_dynamic(v(-3, 4, 0), Fix128::ONE));
    world.add_joint(Joint::Ball(
        BallJoint::new(top, a, Vec3Fix::ZERO, v(0, 1, 0)).with_break_force(Fix128::from_int(1000)),
    ));
    world.add_joint(Joint::Ball(
        BallJoint::new(a, b, Vec3Fix::ZERO, v(0, 1, 0)).with_break_force(Fix128::from_int(5)),
    ));

    let dt = Fix128::from_ratio(1, 60);
    for _ in 0..120 {
        world.step(dt).expect("nothing in this scene is refused");
    }
    // the slider and the lower joint broke, the upper one holds
    assert_eq!(world.joints.len(), 1);

    let hash = hash_world(&world);
    assert_golden("joint_break", hash, GOLDEN_JOINT_BREAK);
}

/// Hash all cloth particles (position + velocity).
fn hash_cloth(cloth: &Cloth) -> [u8; 32] {
    let mut bytes = Vec::with_capacity(cloth.particle_count() * 48);
    for i in 0..cloth.particle_count() {
        write_vec3(&mut bytes, cloth.positions[i]);
        write_vec3(&mut bytes, cloth.velocities[i]);
    }
    sha256_bytes(&bytes)
}

/// **Scenario 5**: 5x5 cloth grid drape under gravity for 120 steps,
/// top row pinned. Exercises XPBD constraint iteration on a soft body.
///
/// Intentional drift 1.1.1: `Fix128::atan` / `atan2` (CORDIC shift carry bug)
/// and the cloth bending constraint (standard PBD dihedral instead of the
/// sign-blind `cos - cos` push) were fixed together. The previous value
/// `0df965ee…` pinned a state where the bottom row had been pumped *above*
/// the pinned top row (y = 6.92 with the top at 5); the cloth now hangs at
/// y ≈ 3.02.
const GOLDEN_CLOTH_DRAPE: &str = "26c00c5f3a17e6c9fd4d8af51a31c0940513491693621f2b660d89bc6e931a1d";

#[test]
fn determinism_cloth_drape() {
    let mut cloth = Cloth::new_grid(
        Vec3Fix::new(Fix128::ZERO, Fix128::from_int(5), Fix128::ZERO),
        Fix128::from_int(2), // width
        Fix128::from_int(2), // height
        5,                   // res_x
        5,                   // res_y
        Fix128::ONE,         // mass per particle
    );
    cloth.pin_top_row(5);

    let dt = Fix128::from_ratio(1, 60);
    for _ in 0..120 {
        cloth.step(dt);
    }

    let hash = hash_cloth(&cloth);
    assert_golden("cloth_drape", hash, GOLDEN_CLOTH_DRAPE);
}

/// **Cloth fold**: an E-shaped letter lying flat (no gravity, a tether to its rest) whose corner is
/// grabbed, dragged across the sheet for 30 frames and released, then stepped to 300 frames. The
/// drag folds triangles over in the plane, which the bend term's fold branch unfolds (a drape
/// never folds, so `determinism_cloth_drape` does not reach that branch). The particle positions
/// and velocities after 300 steps; the cloth's own bits, no world header.
const GOLDEN_CLOTH_FOLD: &str = "72fe7b855bebb192137f695141b4e8e836bf6058cf6d7a761433968e7e900ed0";

#[test]
fn determinism_cloth_fold() {
    use alice_physics_core::cloth::{ClothConfig, GrabId, OutlineDesc};
    let r = |n: i64, d: i64| Fix128::from_ratio(n, d);
    let p = |x: i64, y: i64| [r(x, 10), r(y, 10)];
    let at = |x: f32, z: f32| Vec3Fix::from_f32(x, 0.0, z);
    let omega = Fix128::from_f32(core::f32::consts::TAU / 0.5);
    let mut cloth = Cloth::from_outline(&OutlineDesc {
        origin: Vec3Fix::ZERO,
        u: Vec3Fix::new(Fix128::ONE, Fix128::ZERO, Fix128::ZERO),
        v: Vec3Fix::new(Fix128::ZERO, Fix128::ZERO, Fix128::ONE),
        contours: vec![vec![
            p(0, 0),
            p(10, 0),
            p(10, 2),
            p(2, 2),
            p(2, 4),
            p(10, 4),
            p(10, 6),
            p(2, 6),
            p(2, 8),
            p(10, 8),
            p(10, 10),
            p(0, 10),
        ]],
        spacing: r(1, 10),
        mass_per_particle: Fix128::ONE,
        config: ClothConfig {
            iterations: 4,
            substeps: 1,
            gravity: Vec3Fix::ZERO,
            damping: r(985, 1000),
            stretch_compliance: r(1, 100),
            bend_compliance: r(1, 4),
            ..ClothConfig::default()
        },
        tether: Some((omega * omega, omega * Fix128::from_f32(2.0 * 0.42))),
    })
    .expect("the E keeps triangles");
    let id = GrabId(7);
    cloth
        .grab(id, at(0.0, 0.0), r(34, 100))
        .expect("corner in reach");
    let dt = r(1, 60);
    for f in 0..300 {
        if f < 30 {
            cloth.move_grab(id, at(-0.9 + 0.01 * f as f32, -0.5));
        } else if f == 30 {
            cloth.release_grab(id);
        }
        cloth.step(dt);
    }
    assert_golden("cloth_fold", hash_cloth(&cloth), GOLDEN_CLOTH_FOLD);
}

/// **Cloth damping rate**: the drape of `determinism_cloth_drape` stepped at 120 Hz for 2 s.
/// The damping is a retention per 1/60 s raised to `dt · 60`, so a 1/120 s step takes its square
/// root (`damping_over`); a 60 Hz step keeps the value as it was, which is why the 60 Hz goldens
/// did not move. The particle positions and velocities; the cloth's own bits, no world header.
const GOLDEN_CLOTH_DAMPING_RATE: &str =
    "3796a69f92c4593d253ec2067b07cdac365069b45c28b256ced75cc84dea5b21";

#[test]
fn determinism_cloth_damping_rate() {
    use alice_physics_core::cloth::damping_over;
    let mut cloth = Cloth::new_grid(
        Vec3Fix::new(Fix128::ZERO, Fix128::from_int(5), Fix128::ZERO),
        Fix128::from_int(2),
        Fix128::from_int(2),
        5,
        5,
        Fix128::ONE,
    );
    cloth.pin_top_row(5);
    let dt = Fix128::from_ratio(1, 120);
    assert_eq!(
        damping_over(cloth.config.damping, Fix128::from_ratio(1, 60)),
        cloth.config.damping
    );
    for _ in 0..240 {
        cloth.step(dt);
    }
    assert_golden(
        "cloth_damping_rate",
        hash_cloth(&cloth),
        GOLDEN_CLOTH_DAMPING_RATE,
    );
}

/// **Cloth self contact**: a 9 x 9 sheet (8 x 8 m) whose pinned boundary is drawn toward the
/// centre over 60 frames (to 1/8 of its size by the last), buckling and folding onto itself, with
/// the centre lifted 1/8 m to break the symmetry; self-contact on at a contact distance of 0.05
/// (the substep solve, the frame-end separation with its clipped corrections and cluster stage,
/// the rest-shape filter and the halving-budget skip). The SHA-256 of the positions and
/// velocities after the 60 frames.
const GOLDEN_CLOTH_SELF_CONTACT: &str =
    "368ee3a4fced97de90a7105dd0e9015d6154fb014c6078cff4ff6450a8811e2a";

#[test]
fn determinism_cloth_self_contact() {
    const RES: usize = 9;
    const FRAMES: i64 = 60;
    let mut cloth = Cloth::new_grid(
        Vec3Fix::ZERO,
        Fix128::from_int(8),
        Fix128::from_int(8),
        RES,
        RES,
        Fix128::from_ratio(1, 100),
    );
    cloth.config.self_collision = true;
    cloth.config.self_collision_distance = Fix128::from_ratio(5, 100);
    let bump = Fix128::from_ratio(1, 8);
    cloth.positions[4 * RES + 4].y = bump;
    cloth.prev_positions[4 * RES + 4].y = bump;
    let is_boundary = |i: usize| {
        let (r, c) = (i / RES, i % RES);
        r == 0 || c == 0 || r == RES - 1 || c == RES - 1
    };
    let rest = cloth.positions.clone();
    for i in 0..RES * RES {
        if is_boundary(i) {
            cloth.inv_masses[i] = Fix128::ZERO;
        }
    }
    let centre = Fix128::from_int(4);
    for s in 0..FRAMES {
        let shrink =
            Fix128::ONE - Fix128::from_ratio(7, 8) * Fix128::from_int(s) / Fix128::from_int(FRAMES);
        for (i, r) in rest.iter().enumerate() {
            if is_boundary(i) {
                cloth.positions[i].x = centre + (r.x - centre) * shrink;
                cloth.positions[i].z = centre + (r.z - centre) * shrink;
            }
        }
        cloth.step(Fix128::from_ratio(1, 60));
    }
    assert_golden(
        "cloth_self_contact",
        hash_cloth(&cloth),
        GOLDEN_CLOTH_SELF_CONTACT,
    );
}

/// **Cloth resident**: the drape as a world resident (`ClothParticipant`), two cloth steps per
/// frame placed on the world's 8 substeps by `StepRule::PerFrame`, 120 frames. The SHA-256 of the
/// participant's own payload (its motion state), not the world digest (which holds the semantics
/// identifier this golden is part of).
const GOLDEN_CLOTH_RESIDENT: &str =
    "c52a6059c737e3878a9838f91c5fb97db889fe52ae01574d178ffd56db349b02";

#[test]
fn determinism_cloth_resident() {
    use alice_physics_core::cloth_participant::ClothParticipant;
    let mut cloth = Cloth::new_grid(
        Vec3Fix::new(Fix128::ZERO, Fix128::from_int(5), Fix128::ZERO),
        Fix128::from_int(2),
        Fix128::from_int(2),
        5,
        5,
        Fix128::ONE,
    );
    cloth.pin_top_row(5);
    cloth.config.substeps = 2;
    let mut world = PhysicsWorld::new(PhysicsConfig {
        substeps: 8,
        ..PhysicsConfig::default()
    });
    world
        .add_participant(Box::new(ClothParticipant::new(cloth)))
        .expect("register");
    for _ in 0..120 {
        world
            .step(Fix128::from_ratio(1, 60))
            .expect("nothing in this scene is refused");
    }
    let payload = world.participant_state(0).expect("payload");
    assert_golden(
        "cloth_resident",
        sha256_bytes(&payload),
        GOLDEN_CLOTH_RESIDENT,
    );
}

/// **Cloth body contact**: a ball (0.1 kg, radius 8 cm) dropped on a resident sheet pinned at its
/// edges, the sheet stepping twice a frame on the world's 4 substeps (the front-pulse reaction over
/// a two-substep span, the free-body prediction, friction and the shared-edge ownership), 120
/// frames. The SHA-256 of the participant's payload followed by the ball's serialised state.
const GOLDEN_CLOTH_BODY_CONTACT: &str =
    "7166928d2b54ee33f11e52946eb29d8176f03f80b2f0e7b11b633133be9a4522";

#[test]
fn determinism_cloth_body_contact() {
    use alice_physics_core::cloth_participant::ClothParticipant;
    let half = Fix128::from_ratio(1, 2);
    let mut cloth = Cloth::new_grid(
        Vec3Fix::new(-half, Fix128::ZERO, -half),
        Fix128::ONE,
        Fix128::ONE,
        6,
        6,
        Fix128::from_ratio(1, 100),
    );
    for i in 0..6 {
        cloth.pin(i);
        cloth.pin(30 + i);
        cloth.pin(6 * i);
        cloth.pin(6 * i + 5);
    }
    cloth.config.substeps = 2;
    cloth.config.thickness = Fix128::from_ratio(1, 100);
    let mut world = PhysicsWorld::new(PhysicsConfig {
        substeps: 4,
        ..PhysicsConfig::default()
    });
    let ball = world.add_body(RigidBody::new_dynamic(
        Vec3Fix::new(
            Fix128::from_ratio(1, 20),
            Fix128::from_ratio(3, 10),
            Fix128::from_ratio(1, 30),
        ),
        Fix128::from_ratio(1, 10),
    ));
    world.set_body_collision_radius(ball, Fix128::from_ratio(8, 100));
    world
        .add_participant(Box::new(ClothParticipant::new(cloth)))
        .expect("register");
    for _ in 0..120 {
        world
            .step(Fix128::from_ratio(1, 60))
            .expect("nothing in this scene is refused");
    }
    let mut bytes = world.participant_state(0).expect("payload");
    serialise_body(&mut bytes, &world.bodies[ball]);
    assert_golden(
        "cloth_body_contact",
        sha256_bytes(&bytes),
        GOLDEN_CLOTH_BODY_CONTACT,
    );
}

/// **Secondary chain**: four particles hanging from a moving anchor, one per limit kind (angle,
/// hinge, polar, none; tight enough that each one acts), with gravity and its falloff, stiffness, an immobile share, a radius
/// and a capsule the anchor sweeps the chain through, fitted to its rest first. The animated
/// frames turn with the anchor, so the limit axes move. 180 steps at 1/60 s, two passes.
const GOLDEN_SECONDARY_CHAIN: &str =
    "f6ed382cab0f82aefd33d99fc3c2b6f8550a8d8b201fc14e0f04aace80feebc1";

fn r(n: i64, d: i64) -> Fix128 {
    Fix128::from_ratio(n, d)
}

fn rv(x: (i64, i64), y: (i64, i64), z: (i64, i64)) -> Vec3Fix {
    Vec3Fix::new(r(x.0, x.1), r(y.0, y.1), r(z.0, z.1))
}

/// The anchor at step `k`: a triangle wave along x (period 60) and z (period 90), y fixed
fn chain_anchor(k: i64) -> Vec3Fix {
    let tri = |k: i64, period: i64, amp: i64| {
        let m = k % period;
        let half = period / 2;
        let u = if m < half { m } else { period - m };
        r(amp * (2 * u - half), 100 * half)
    };
    Vec3Fix::new(tri(k, 60, 30), Fix128::ONE, tri(k, 90, 20))
}

#[test]
fn determinism_secondary_chain() {
    let base = ChainParams {
        pull: r(1, 5),
        momentum: r(3, 5),
        stiffness: r(1, 4),
        gravity: r(7, 10),
        gravity_falloff: r(1, 2),
        immobile: r(1, 10),
        limit: ChainLimit::None,
        radius: r(1, 50),
        attached_inside: 0,
    };
    let limits = [
        ChainLimit::Angle { max: r(1, 20) },
        ChainLimit::Hinge {
            axis: rv((1, 1), (0, 1), (0, 1)),
            max: r(1, 20),
        },
        ChainLimit::Polar {
            x_axis: rv((1, 1), (0, 1), (0, 1)),
            max_x: r(1, 20),
            max_z: r(1, 40),
        },
        ChainLimit::None,
    ];
    let anchor0 = chain_anchor(0);
    // the rest pose: down and a little forward from the anchor, 0.1 apart
    let pose: Vec<Vec3Fix> = (1..=4)
        .map(|i| anchor0 + rv((0, 1), (-i, 10), (i, 50)))
        .collect();
    let parts: Vec<ChainParticle> = (0..4)
        .map(|i| ChainParticle {
            parent: if i == 0 { None } else { Some(i - 1) },
            rest_length: (pose[i] - if i == 0 { anchor0 } else { pose[i - 1] }).length(),
            params: ChainParams {
                limit: limits[i],
                ..base
            },
            p: pose[i],
            q: pose[i],
        })
        .collect();
    let cfg = ChainConfig {
        gravity: rv((0, 1), (-981, 100), (0, 1)),
        iterations: 2,
    };
    let mut chain = SecondaryChain::new(parts, cfg).unwrap();
    // a capsule beside the chain's rest, and one the rest starts inside (masked by the fit)
    let colliders = [
        Capsule {
            a: rv((8, 100), (6, 10), (-2, 10)),
            b: rv((8, 100), (6, 10), (2, 10)),
            radius: r(4, 100),
        },
        Capsule {
            a: anchor0 + rv((0, 1), (1, 100), (0, 1)),
            b: anchor0 + rv((0, 1), (-15, 100), (0, 1)),
            radius: r(3, 100),
        },
    ];
    chain.fit_to_rest(anchor0, &colliders).unwrap();
    let dt = r(1, 60);
    let mut prev = anchor0;
    for k in 0..180 {
        let a = chain_anchor(k);
        let anim: Vec<Vec3Fix> = pose.iter().map(|&p| p - anchor0 + a).collect();
        // the bone frames turn toward the anchor's offset from its start
        let turn = QuatFix::from_to(
            rv((0, 1), (-1, 1), (0, 1)),
            (a - anchor0) + rv((0, 1), (-1, 1), (0, 1)),
        );
        let frames = vec![turn; anim.len()];
        chain
            .step(
                dt,
                &ChainInput {
                    anchor: a,
                    anim_anchor: a,
                    anim: &anim,
                    anim_frames: &frames,
                    anchor_delta: a - prev,
                    colliders: &colliders,
                },
            )
            .unwrap();
        prev = a;
    }
    let mut bytes = Vec::new();
    for p in chain.particles() {
        for v in [p.p, p.q] {
            for f in [v.x, v.y, v.z] {
                write_fix128(&mut bytes, f);
            }
        }
    }
    assert_golden(
        "secondary_chain",
        sha256_bytes(&bytes),
        GOLDEN_SECONDARY_CHAIN,
    );
}

/// Hash a `MacGrid`'s velocity + pressure fields.
fn hash_mac_grid(grid: &MacGrid) -> [u8; 32] {
    let capacity = 16 * (grid.u.len() + grid.v.len() + grid.w.len() + grid.pressure.len());
    let mut bytes = Vec::with_capacity(capacity);
    for &f in &grid.u {
        write_fix128(&mut bytes, f);
    }
    for &f in &grid.v {
        write_fix128(&mut bytes, f);
    }
    for &f in &grid.w {
        write_fix128(&mut bytes, f);
    }
    for &f in &grid.pressure {
        write_fix128(&mut bytes, f);
    }
    sha256_bytes(&bytes)
}

/// **Scenario 6**: small (6x6x6) CFD grid stepped for 30 frames after
/// a small initial u-velocity injection. Exercises the full CFD step
/// pipeline (advection + diffusion + pressure projection).
/// Re-pinned 1.2.0: boundary faces are diffused with mirror neighbours
/// (before, the outer face layer was skipped by the viscous step).
/// Re-pinned again with the projection face mask: the velocity correction
/// now sweeps the boundary face layer too, so the rim cells are projected
/// like every other cell. This grid has no walls marked, so the change here
/// is the rim sweep alone — see `tests/analytic_cfd_wall_bc.rs`.
const GOLDEN_FLUID_STEP: &str = "278748933dc7f85a84b43c482fe7c844c6863d371b9737c98f9cfd42238ab06f";

#[test]
fn determinism_fluid_step() {
    let mut solver = CfdSolver::new(6, 6, 6, Fix128::from_ratio(1, 10));

    // Inject a small u-velocity at (2,2,2) to have something to advect.
    let idx = solver.grid.u.len() / 2;
    solver.grid.u[idx] = Fix128::from_ratio(1, 10);

    let dt = Fix128::from_ratio(1, 100);
    for _ in 0..30 {
        solver.step(dt);
    }

    let hash = hash_mac_grid(&solver.grid);
    assert_golden("fluid_step", hash, GOLDEN_FLUID_STEP);
}

/// **PBF fluid**: the particle fluid's own bits, no world header. Two scenes in one hash:
/// a 4 x 8 x 4 column in an open box of boundary particles under gravity for 60 frames
/// (boundary particles in the density, XSPH) and a free 5 x 5 x 5 block laid out 15 %
/// wider than the rest spacing, without gravity, for 60 frames (`C >= 0` clamped, cohesion
/// pulling it in). Positions, velocities and the floor reaction.
/// Re-pinned (fc4a30b4… -> 79b95b04…) when the damping became a rate per second with none by
/// default: the build before it gives 79b95b04… for the same scenes at `damping: Fix128::ONE`.
const GOLDEN_FLUID_PBF: &str = "79b95b04ef0310aba333b42305fd16932cdf805283b2ed14e3c6f219367ce61c";

#[test]
fn determinism_fluid_pbf() {
    use alice_physics_core::fluid::{Fluid, FluidConfig};
    let config = FluidConfig::default();
    let s = config.rest_spacing;
    let half = s / Fix128::from_int(2);
    let n = |k: i64| Fix128::from_int(k) * s;
    let mut column = Fluid::new_block(
        Vec3Fix::new(half, half, half),
        Vec3Fix::new(n(4) - half, n(8) - half, n(4) - half),
        s,
        config,
    )
    .with_boundary(Fluid::box_boundary(
        Vec3Fix::ZERO,
        Vec3Fix::new(n(4), n(16), n(4)),
        s,
        2,
    ));
    let free = FluidConfig {
        gravity: Vec3Fix::ZERO,
        ..config
    };
    let wide = s * Fix128::from_ratio(115, 100);
    let w = |k: i64| Fix128::from_int(k) * wide;
    let mut block = Fluid::new_block(Vec3Fix::ZERO, Vec3Fix::new(w(4), w(4), w(4)), wide, free);
    let dt = Fix128::from_ratio(1, 60);
    for _ in 0..60 {
        column.step(dt).expect("no solid of this fluid has walls");
        block.step(dt).expect("no solid of this fluid has walls");
    }
    let mut bytes = Vec::new();
    for fluid in [&column, &block] {
        for (p, v) in fluid.positions.iter().zip(&fluid.velocities) {
            write_vec3(&mut bytes, *p);
            write_vec3(&mut bytes, *v);
        }
        write_vec3(&mut bytes, fluid.boundary_force());
    }
    // SDF solids as density maps: a 4 x 3 x 4 block on an SDF floor beside an SDF cube lying
    // on that floor, so the fluid at the cube's foot has both solids in its kernel (the
    // normal split), 30 frames; positions, velocities and the force on each solid
    let floor = SdfCollider::new_static(
        Box::new(ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0))),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a field without walls or with positive clearance");
    let (c0, c1) = (n(4) + half, n(6) + half);
    let (lo, hi) = (c0.to_f32(), c1.to_f32());
    let height = n(2).to_f32();
    let cube_sdf = move |x: f32, y: f32, z: f32| {
        let q = [
            (lo - x).max(x - hi),
            (0.0 - y).max(y - height),
            (lo - z).max(z - hi),
        ];
        let outside = q
            .iter()
            .map(|v| v.max(0.0) * v.max(0.0))
            .sum::<f32>()
            .sqrt();
        outside + q[0].max(q[1]).max(q[2]).min(0.0)
    };
    let cube = SdfCollider::new_static(
        Box::new(ClosureSdf::new(cube_sdf, move |x, y, z| {
            let e = 1e-3_f32;
            let g = [
                cube_sdf(x + e, y, z) - cube_sdf(x - e, y, z),
                cube_sdf(x, y + e, z) - cube_sdf(x, y - e, z),
                cube_sdf(x, y, z + e) - cube_sdf(x, y, z - e),
            ];
            let l = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt().max(1e-12);
            (g[0] / l, g[1] / l, g[2] / l)
        })),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a field without walls or with positive clearance");
    let h = config.kernel_radius;
    let pad = h + s;
    let mut on_floor = Fluid::new_block(
        Vec3Fix::new(half, half, half),
        Vec3Fix::new(n(4) - half, n(3) - half, n(4) - half),
        s,
        config,
    )
    .with_sdf_body(
        floor,
        Vec3Fix::new(-n(6) - pad, -pad, -n(6) - pad),
        Vec3Fix::new(n(13) + pad, n(4) + pad, n(13) + pad),
    )
    .expect("the field has no walls")
    .with_sdf_body(
        cube,
        Vec3Fix::new(c0 - pad, -pad, c0 - pad),
        Vec3Fix::new(c1 + pad, n(2) + pad, c1 + pad),
    )
    .expect("the field has no walls");
    for _ in 0..30 {
        on_floor.step(dt).expect("no solid of this fluid has walls");
    }
    for (p, v) in on_floor.positions.iter().zip(&on_floor.velocities) {
        write_vec3(&mut bytes, *p);
        write_vec3(&mut bytes, *v);
    }
    for f in on_floor.body_forces() {
        write_vec3(&mut bytes, *f);
    }
    assert_golden("fluid_pbf", sha256_bytes(&bytes), GOLDEN_FLUID_PBF);
}

/// **PBF fluid with friction at a solid**: a 4 x 3 x 4 block thrown along a 3-4-5 slope with
/// `mu` = 1/2, 30 frames; positions, velocities, and the friction and total impulse on the
/// solid of every frame.
const GOLDEN_FLUID_FRICTION: &str =
    "e8248d7f1ffd0362c6f50b020eeb61a389bb3793df3c7f6b40dd3ce53828f61f";

#[test]
fn determinism_fluid_friction() {
    use alice_physics_core::fluid::{Fluid, FluidConfig, FrictionCoefficient};
    let config = FluidConfig::default();
    let s = config.rest_spacing;
    let n = |k: i64| Fix128::from_int(k) * s;
    let slope = SdfCollider::new_static(
        Box::new(ClosureSdf::new(
            |x, y, _| -0.6 * x + 0.8 * y,
            |_, _, _| (-0.6, 0.8, 0.0),
        )),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a field without walls or with positive clearance");
    // the lowest corner stands on the slope
    let mut fluid = Fluid::new_block(
        Vec3Fix::new(-n(3), Fix128::ZERO, Fix128::ZERO),
        Vec3Fix::new(Fix128::ZERO, n(2), n(3)),
        s,
        config,
    )
    .with_sdf_body(
        slope,
        Vec3Fix::new(-n(14), -n(11), -n(3)),
        Vec3Fix::new(n(3), n(6), n(10)),
    )
    .expect("the field has no walls");
    let mu = FrictionCoefficient::new(Fix128::from_ratio(1, 2)).expect("not negative");
    assert!(fluid.set_body_friction(0, mu));
    fluid
        .velocities
        .fill(Vec3Fix::new(-Fix128::ONE, Fix128::ZERO, Fix128::ONE));
    let mut bytes = Vec::new();
    let mut rubbed = false;
    for _ in 0..30 {
        fluid
            .step(Fix128::from_ratio(1, 60))
            .expect("no solid of this fluid has walls");
        let friction = fluid.body_friction_impulses()[0];
        rubbed |= friction.impulse != Vec3Fix::ZERO;
        write_vec3(&mut bytes, friction.impulse);
        write_vec3(
            &mut bytes,
            Vec3Fix::new(friction.push, Fix128::ZERO, Fix128::ZERO),
        );
        write_vec3(&mut bytes, fluid.body_impulses()[0]);
    }
    assert!(rubbed, "the slope never rubbed");
    for (p, v) in fluid.positions.iter().zip(&fluid.velocities) {
        write_vec3(&mut bytes, *p);
        write_vec3(&mut bytes, *v);
    }
    assert_golden(
        "fluid_friction",
        sha256_bytes(&bytes),
        GOLDEN_FLUID_FRICTION,
    );
}

/// **PBF fluid with a ground resistance**: a 4 x 3 x 4 block thrown along a 3-4-5 slope that
/// resists with 10 a second, two particles beside it and one above; 30 frames; the places, the
/// velocities, and every frame's drag, pieces and impulses on the solid.
const GOLDEN_FLUID_GROUND_RESISTANCE: &str =
    "7b76120f3b1436426f878d37e494c437b8e169ccf6ea0ee1bdf855d78d37ec8f";

#[test]
fn determinism_fluid_ground_resistance() {
    use alice_physics_core::fluid::{Fluid, FluidConfig, GroundResistance};
    let config = FluidConfig::default();
    let s = config.rest_spacing;
    let n = |k: i64| Fix128::from_int(k) * s;
    let slope = SdfCollider::new_static(
        Box::new(ClosureSdf::new(
            |x, y, _| -0.6 * x + 0.8 * y,
            |_, _, _| (-0.6, 0.8, 0.0),
        )),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a field without walls or with positive clearance");
    // the lowest corner stands on the slope
    let mut points = Vec::new();
    for x in -3..=0 {
        for y in 0..3 {
            for z in 0..4 {
                points.push(Vec3Fix::new(n(x), n(y), n(z)));
            }
        }
    }
    points.push(Vec3Fix::new(-n(4), -n(3), n(8)));
    points.push(Vec3Fix::new(-n(5), -n(3), n(8)));
    points.push(Vec3Fix::new(Fix128::ZERO, n(9), Fix128::ZERO));
    let mut fluid = Fluid::new(points, config)
        .with_sdf_body(
            slope,
            Vec3Fix::new(-n(14), -n(11), -n(3)),
            Vec3Fix::new(n(3), n(6), n(12)),
        )
        .expect("the field has no walls");
    let ten = GroundResistance::new(Fix128::from_int(10)).expect("not negative");
    assert!(fluid.set_ground_resistance(0, ten));
    fluid
        .velocities
        .fill(Vec3Fix::new(-Fix128::ONE, Fix128::ZERO, Fix128::ONE));
    let mut bytes = Vec::new();
    let (mut slowed, mut most) = (false, 0);
    for _ in 0..30 {
        fluid
            .step(Fix128::from_ratio(1, 60))
            .expect("no solid of this fluid has walls");
        let drag = fluid.ground_resistance_impulses()[0];
        slowed |= drag.impulse != Vec3Fix::ZERO;
        most = most.max(fluid.pieces().unwrap_or(0));
        write_vec3(&mut bytes, drag.impulse);
        write_vec3(
            &mut bytes,
            Vec3Fix::new(
                drag.loaded_time,
                Fix128::from_int(fluid.pieces().map_or(-1, |p| p as i64)),
                Fix128::from_int(fluid.count_pieces() as i64),
            ),
        );
        write_vec3(&mut bytes, fluid.body_impulses()[0]);
        write_vec3(&mut bytes, fluid.body_angular_impulses()[0]);
    }
    assert!(slowed && most >= 3, "slowed: {slowed}, {most} pieces");
    for (p, v) in fluid.positions.iter().zip(&fluid.velocities) {
        write_vec3(&mut bytes, *p);
        write_vec3(&mut bytes, *v);
    }
    assert_golden(
        "fluid_ground_resistance",
        sha256_bytes(&bytes),
        GOLDEN_FLUID_GROUND_RESISTANCE,
    );
}

/// **Scenario 7**: dynamic body glancing past a static SDF sphere with
/// speculative CCD enabled, 90 steps. Exercises the SDF collision path
/// with continuous collision detection.
///
/// Re-recorded when XPBD began keeping the predicted velocity of bodies the
/// solve did not move (`v = v_pred + Δx_corr / h`).
const GOLDEN_SDF_CCD_GLANCE: &str =
    "df2929b16c76a1ceeddfc9740674062a8ab9386b0af95a34ded0170dbba78f0f";

/// Unit sphere SDF centred at origin (f32-native per `SdfField` trait).
///
/// NOTE: The SDF path in alice-physics is f32-based, unlike the rest of
/// the physics kernel which uses Fix128. IEEE 754 f32 basic ops (+, -, *,
/// /, sqrt) are bit-exact across platforms per the Rust spec, so this
/// fixture should remain deterministic — but any platform drift found
/// here would indicate an f32 non-determinism issue worth investigating.
fn unit_sphere_sdf() -> ClosureSdf {
    ClosureSdf::new(
        |x, y, z| (x * x + y * y + z * z).sqrt() - 1.0,
        |x, y, z| {
            let len = (x * x + y * y + z * z).sqrt();
            if len > 0.0 {
                (x / len, y / len, z / len)
            } else {
                (1.0, 0.0, 0.0)
            }
        },
    )
}

#[test]
fn determinism_sdf_ccd_glance() {
    let config = PhysicsConfig {
        substeps: 4,
        iterations: 8,
        gravity: Vec3Fix::ZERO,
        damping_rate: Fix128::ZERO,
        ..Default::default()
    };
    let mut world = PhysicsWorld::new(config);

    // Register static SDF sphere at (5, 0, 0).
    let sdf_collider = SdfCollider::new_static(
        Box::new(unit_sphere_sdf()),
        Vec3Fix::new(Fix128::from_int(5), Fix128::ZERO, Fix128::ZERO),
        QuatFix::IDENTITY,
    )
    .expect("a field without walls or with positive clearance");
    world
        .add_sdf_collider(sdf_collider)
        .expect("no body reads a walled collider beyond its clearance");

    // Moving body approaches with slight y-offset (glancing pass).
    let moving = RigidBody::new_dynamic(
        Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(3, 10), Fix128::ZERO),
        Fix128::ONE,
    )
    .with_velocity(Vec3Fix::new(
        Fix128::from_int(2),
        Fix128::ZERO,
        Fix128::ZERO,
    ))
    .with_restitution(Fix128::from_ratio(5, 10));
    world.add_body(moving);

    let dt = Fix128::from_ratio(1, 60);
    for _ in 0..90 {
        world.step(dt).expect("nothing in this scene is refused");
    }

    let hash = hash_world(&world);
    assert_golden("sdf_ccd_glance", hash, GOLDEN_SDF_CCD_GLANCE);
}

/// Hash a series of `TriMesh::collide_sphere` results at a lattice of
/// sample positions. Deterministic collision detection sanity check.
const GOLDEN_TRIMESH_PROBE: &str =
    "53d0c26db6bbf13be0e015129ffa2e87d8e72640b93495232d94101953580136";

#[test]
fn determinism_trimesh_probe() {
    // Simple hollow-tetra-like mesh: 4 triangles forming a pyramid.
    let vertices = vec![
        Vec3Fix::ZERO,
        Vec3Fix::new(Fix128::from_int(1), Fix128::ZERO, Fix128::ZERO),
        Vec3Fix::new(Fix128::ZERO, Fix128::from_int(1), Fix128::ZERO),
        Vec3Fix::new(Fix128::ZERO, Fix128::ZERO, Fix128::from_int(1)),
    ];
    let indices = vec![0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2];
    let mesh = TriMesh::from_indexed(&vertices, &indices);

    let mut bytes: Vec<u8> = Vec::with_capacity(1024);
    let radius = Fix128::from_ratio(3, 10);

    // Probe a 5x5x5 lattice around the mesh centroid.
    for ix in 0..5 {
        for iy in 0..5 {
            for iz in 0..5 {
                let p = Vec3Fix::new(
                    Fix128::from_ratio(ix as i64 * 3, 10) - Fix128::ONE,
                    Fix128::from_ratio(iy as i64 * 3, 10) - Fix128::ONE,
                    Fix128::from_ratio(iz as i64 * 3, 10) - Fix128::ONE,
                );
                if let Some(contact) = mesh.collide_sphere(p, radius) {
                    bytes.push(1); // "hit" marker
                    write_vec3(&mut bytes, contact.normal);
                    write_fix128(&mut bytes, contact.depth);
                } else {
                    bytes.push(0); // "miss" marker
                }
            }
        }
    }

    let hash = sha256_bytes(&bytes);
    assert_golden("trimesh_probe", hash, GOLDEN_TRIMESH_PROBE);
}

// ============================================================================
// Meta test: verify the hashing function itself is deterministic on this
// platform (guards against accidental non-determinism in the test harness).
// ============================================================================

#[test]
fn hashing_helper_is_deterministic() {
    let config = PhysicsConfig::default();
    let mut world_a = PhysicsWorld::new(config);
    let mut world_b = PhysicsWorld::new(config);

    for i in 0..3 {
        let body = RigidBody::new_dynamic(
            Vec3Fix::new(
                Fix128::from_int(i as i64),
                Fix128::from_int(10),
                Fix128::ZERO,
            ),
            Fix128::ONE,
        );
        world_a.add_body(body);
        world_b.add_body(body);
    }

    let hash_a = hash_world(&world_a);
    let hash_b = hash_world(&world_b);
    assert_eq!(
        hash_hex(&hash_a),
        hash_hex(&hash_b),
        "hash_world must return identical bytes for identical inputs on the same platform"
    );
}

/// The 2D material point method with walls: a soft block thrown at 1 m/s into the inside
/// corner of an L-shaped wall (the floor and a side wall meeting at a right angle, an exact
/// field), 300 steps. The walls' rule acts at the nodes in and near the wall, including nodes
/// just outside it whose bound `−d/dt` the throw reaches, so the bits pin it. Particle positions and velocities, hashed in order (the snapshot's own layout is left
/// out: only the stepping is pinned here).
#[cfg(feature = "mpm2d")]
const GOLDEN_MPM2D_WALLS: &str = "f881b995b424b32eeaaea1fa936d3ff5e0ee8e015a380c0d47188625355e8542";

#[cfg(feature = "mpm2d")]
#[test]
fn determinism_mpm2d_walls() {
    use alice_physics_core::mpm2d::{Mpm2d, Mpm2dConfig, Mpm2dMaterial, Mpm2dModel, V2};
    let cell = Fix128::from_ratio(1, 50);
    // `lift`: the nodes outside the wall read as beyond the shell (the rule before it was
    // continuous: a node outside the wall had no rule), the twin the witness compares with
    let run = |lift: bool| {
        let mut w = Mpm2d::new(
            Mpm2dConfig {
                origin: [Fix128::ZERO; 2],
                cell,
                nodes: [24, 24],
                gravity: [Fix128::ZERO, Fix128::from_ratio(-981, 100)],
                dt: Fix128::from_ratio(1, 1000),
                ground: None,
            },
            Mpm2dMaterial::new(
                Fix128::from_int(20_000),
                Fix128::from_ratio(3, 10),
                Fix128::from_int(1000),
                Mpm2dModel::NeoHookean,
            ),
        )
        .expect("valid world");
        // the free space is x > 0.0995 and y > 0.0995 (a 40th of a cell below the node line at 0.1,
        // so the nodes there are just outside the wall, where the rule's bound −d/dt is reached by
        // a body at 1 m/s); the distance is exact on both sides
        let c = Fix128::from_ratio(199, 2000);
        let field = |x: V2| {
            let (dx, dy) = (x[0] - c, x[1] - c);
            if dx >= Fix128::ZERO && dy >= Fix128::ZERO {
                if dx < dy {
                    (dx, [Fix128::ONE, Fix128::ZERO])
                } else {
                    (dy, [Fix128::ZERO, Fix128::ONE])
                }
            } else if dx < Fix128::ZERO && dy < Fix128::ZERO {
                let r = (dx * dx + dy * dy).sqrt();
                if r == Fix128::ZERO {
                    // a node a rounding off the corner point: the diagonal out of the corner
                    (Fix128::ZERO, [Fix128::ONE, Fix128::ONE])
                } else {
                    (-r, [-dx / r, -dy / r])
                }
            } else if dx < Fix128::ZERO {
                (dx, [Fix128::ONE, Fix128::ZERO])
            } else {
                (dy, [Fix128::ZERO, Fix128::ONE])
            }
        };
        w.set_walls(
            |x: V2| {
                let (d, n) = field(x);
                if lift && d > Fix128::ZERO {
                    (d.max(cell * Fix128::from_int(2)), n)
                } else {
                    (d, n)
                }
            },
            Fix128::from_ratio(1, 10),
        )
        .expect("valid walls");
        let h = cell / Fix128::from_int(2);
        for i in 0..12 {
            for j in 0..8 {
                w.add_particle(
                    [
                        Fix128::from_ratio(16, 100)
                            + h * Fix128::from_int(i)
                            + h / Fix128::from_int(2),
                        Fix128::from_ratio(16, 100)
                            + h * Fix128::from_int(j)
                            + h / Fix128::from_int(2),
                    ],
                    [-Fix128::ONE, -Fix128::ONE],
                    h * h,
                );
            }
        }
        for _ in 0..300 {
            w.step().expect("the step succeeds");
        }
        w
    };
    let w = run(false);
    let mut bytes = Vec::new();
    for p in w.particles() {
        for x in [p.x[0], p.x[1], p.v[0], p.v[1]] {
            write_fix128(&mut bytes, x);
        }
    }
    let got = hash_hex(&sha256_bytes(&bytes));
    println!("mpm2d walls: {got}");
    // the scene reaches a node just outside the wall faster than its bound −d/dt: the run
    // with that rule lifted (the rule before ROOT 6) ends elsewhere
    assert_ne!(
        w.particles(),
        run(true).particles(),
        "the scene never clips a node outside the wall: it pins nothing of the rule there"
    );
    assert_eq!(got, GOLDEN_MPM2D_WALLS, "the mpm2d walls run's bits moved");
}
