//! Rollback of a [`DeterministicSimulation`] must give back the world it saved,
//! all of it: a rollback to frame `k` and a re-simulation of the same inputs
//! must reach, frame by frame, the same state as the run that never rolled
//! back.
//!
//! oracle: the run itself. The reference is the same simulation stepped
//! straight through, with no rollback; the compared quantity is
//! [`PhysicsWorld::state_digest`] (SHA-256 over [`PhysicsWorld::snapshot_world`],
//! which holds the bodies, the participants' state, the exchange fields, the
//! cloths and the recorded fault). A rollback that restores only part of the
//! world (the rigid bodies, say) leaves the rest at the later frame, and the
//! re-simulated frames then differ from the reference from the first frame
//! after `k` on.
//!
//! The worlds are the ones where the rigid state blob
//! ([`PhysicsWorld::serialize_state`]) is not the whole world: a world with a
//! participant (here the Euler finite-volume participant, a periodic wave whose
//! cells change every frame) and a world with a cloth. A plain rigid world is
//! the control: there the blob is the whole state and rollback is exact today.
//!
//! The compared frames run 70 past the rollback point (more than the 60 the
//! review asked for), so a cache rebuilt late or not at all shows as a
//! difference in some frame, not only the first.

use alice_physics_core::cloth::Cloth;
use alice_physics_core::euler_fv::{
    Boundary, EulerConfig, EulerFv1d, EulerFv1dParticipant, Primitive,
};
use alice_physics_core::netcode::{DeterministicSimulation, FrameInput, NetcodeConfig};
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, RigidBody, Vec3Fix};

const SAVE_AT: u64 = 30;
const LAST: u64 = 100;

fn q(num: i64, den: i64) -> Fix128 {
    Fix128::from_ratio(num, den)
}

/// A smooth periodic density / pressure wave moving to the right: every cell
/// changes every frame, so a participant left at a later frame is seen at once.
fn wave(n: usize) -> EulerFv1d {
    let gamma = q(7, 5);
    let mut config = EulerConfig::godunov(gamma);
    config.left = Boundary::Periodic;
    config.right = Boundary::Periodic;
    let init: Vec<Primitive> = (0..n)
        .map(|i| {
            let bump = if i < n / 4 { q(1, 2) } else { Fix128::ZERO };
            Primitive {
                rho: Fix128::ONE + bump,
                u: q(1, 3),
                p: Fix128::ONE + bump,
            }
        })
        .collect();
    EulerFv1d::new(config, q(1, n as i64), &init).expect("valid")
}

fn sim() -> DeterministicSimulation {
    let mut s = DeterministicSimulation::new(NetcodeConfig {
        physics: PhysicsConfig::default(),
        max_snapshots: 4,
        player_count: 1,
        ..NetcodeConfig::default()
    });
    let body = s.add_body(RigidBody::new_dynamic(
        Vec3Fix::from_int(0, 5, 0),
        Fix128::ONE,
    ));
    s.assign_player_body(0, body);
    s
}

fn input(frame: u64) -> Vec<FrameInput> {
    let x = if frame % 20 < 10 { 1 } else { -1 };
    vec![FrameInput::new(0).with_movement(Vec3Fix::from_int(x, 0, 0))]
}

/// The digests of frames `SAVE_AT + 1 ..= LAST` when the simulation runs
/// straight through, and when it runs to `LAST`, rolls back to `SAVE_AT` and
/// runs the same inputs again.
fn straight_and_rolled_back(
    mut build: impl FnMut() -> DeterministicSimulation,
) -> (Vec<[u8; 32]>, Vec<[u8; 32]>) {
    let mut straight = build();
    let mut reference = Vec::new();
    for frame in 1..=LAST {
        straight
            .advance_frame(&input(frame))
            .expect("nothing in this scene is refused");
        if frame > SAVE_AT {
            reference.push(straight.world.state_digest());
        }
    }

    let mut rolled = build();
    for frame in 1..=LAST {
        rolled
            .advance_frame(&input(frame))
            .expect("nothing in this scene is refused");
        if frame == SAVE_AT {
            rolled.save_snapshot();
        }
    }
    assert!(
        rolled.load_snapshot(SAVE_AT),
        "the frame-30 snapshot is held"
    );
    assert_eq!(rolled.frame(), SAVE_AT);
    let mut again = Vec::new();
    for frame in SAVE_AT + 1..=LAST {
        rolled
            .advance_frame(&input(frame))
            .expect("nothing in this scene is refused");
        again.push(rolled.world.state_digest());
    }
    assert_eq!(reference.len(), (LAST - SAVE_AT) as usize);
    (reference, again)
}

/// The first frame whose digest differs, or `None` when all agree.
fn first_difference(reference: &[[u8; 32]], again: &[[u8; 32]]) -> Option<u64> {
    assert_eq!(reference.len(), again.len());
    reference
        .iter()
        .zip(again)
        .position(|(a, b)| a != b)
        .map(|i| SAVE_AT + 1 + i as u64)
}

#[test]
fn a_rigid_world_rolls_back_exactly() {
    let (reference, again) = straight_and_rolled_back(sim);
    assert_eq!(first_difference(&reference, &again), None);
    // the frames moved: a still world would pass for any rollback
    assert_ne!(reference.first(), reference.last());
}

#[test]
#[ignore = "src gap: netcode-rollback-participant-state"]
fn a_world_with_a_participant_rolls_back_exactly() {
    let (reference, again) = straight_and_rolled_back(|| {
        let mut s = sim();
        s.world
            .add_participant(Box::new(EulerFv1dParticipant::new(wave(32))))
            .expect("register");
        s
    });
    assert_eq!(first_difference(&reference, &again), None);
    assert_ne!(reference.first(), reference.last());
}

fn sheet() -> Cloth {
    Cloth::new_grid(
        Vec3Fix::from_int(0, 2, 0),
        Fix128::ONE,
        Fix128::ONE,
        4,
        4,
        q(1, 16),
    )
}

#[test]
#[ignore = "src gap: netcode-rollback-participant-state"]
fn a_world_with_a_cloth_rolls_back_exactly() {
    let (reference, again) = straight_and_rolled_back(|| {
        let mut s = sim();
        s.world.add_cloth(sheet());
        s
    });
    assert_eq!(first_difference(&reference, &again), None);
    assert_ne!(reference.first(), reference.last());
}

/// A named way to build one of the measured worlds.
type WorldBuilder = (&'static str, Box<dyn Fn() -> PhysicsWorld>);

/// The mean wall time of `reps` calls of `f`
fn mean_time<T>(reps: u32, mut f: impl FnMut() -> T) -> std::time::Duration {
    #[allow(
        clippy::disallowed_methods,
        reason = "timing harness: the mean time is printed for the record, never asserted"
    )]
    let start = std::time::Instant::now();
    for _ in 0..reps {
        std::hint::black_box(f());
    }
    #[allow(
        clippy::disallowed_methods,
        reason = "timing harness: the mean time is printed for the record, never asserted"
    )]
    let spent = start.elapsed();
    spent / reps
}

/// The size and the time of the two snapshot forms on the participant world
/// and the cloth world, printed for the design note. Asserts only that the
/// full form restores the world it saved.
#[test]
#[ignore = "measurement: full world snapshot size and time for rollback"]
fn full_snapshot_size_and_time() {
    let worlds: [WorldBuilder; 3] = [
        ("rigid", Box::new(|| sim().world)),
        (
            "participant",
            Box::new(|| {
                let mut s = sim();
                s.world
                    .add_participant(Box::new(EulerFv1dParticipant::new(wave(32))))
                    .expect("register");
                s.world
            }),
        ),
        (
            "cloth",
            Box::new(|| {
                let mut s = sim();
                s.world.add_cloth(sheet());
                s.world
            }),
        ),
    ];
    const REPS: u32 = 200;
    for (name, build) in &worlds {
        let mut w = build();
        for _ in 0..SAVE_AT {
            w.step(q(1, 60)).expect("nothing in this scene is refused");
        }
        let blob = w.serialize_state();
        let full = w.snapshot_world();
        let save = mean_time(REPS, || w.snapshot_world());
        let digest = w.state_digest();
        let mut target = build();
        let restore = mean_time(REPS, || target.restore_world(&full).expect("restore"));
        assert_eq!(target.state_digest(), digest, "{name}: full restore");
        let blob_save = mean_time(REPS, || w.serialize_state());
        println!(
            "MEASURE|{name}|blob_bytes={}|full_bytes={}|full_save={save:?}|full_restore={restore:?}|blob_save={blob_save:?}",
            blob.len(),
            full.len()
        );
    }
}
