//! Stored worlds of `b79b260a…` and `bdb72ddc…`, the stepping semantics identifiers of 8.0.0 and
//! 8.1.0, restored and stepped by this build, give the bits those builds stepped to: a
//! cross-version oracle, so both are in `PREVIOUS_PHYSICS_SEMANTICS_IDS`.
//!
//! # The writers
//!
//! The two files of 8.0.0 were written by the build of commit
//! `a4bceea77887e0bee9899f8f49f3f1292f306d63`, the two of 8.1.0 by the build of commit
//! `e6911dc65af0f72d1cf390cc3a5fe4d1ebb13bd1`, and by nothing else: in a clean checkout of it, `tests/support/xv_b79b260a_scene.rs`
//! (the same file this test builds its world from) was put next to this `main` as the example
//! `xv_write`,
//!
//! ```text
//! let mut w = scene::scene();
//! println!("semantics {}", hex(&PHYSICS_SEMANTICS_ID));
//! println!("law {}", hex(&w.law_id(&PHYSICS_SEMANTICS_ID)));
//! for k in 0..BEFORE + AFTER {
//!     if k == BEFORE {
//!         std::fs::write("a.bin", w.snapshot_world()).expect("a.bin");
//!     }
//!     assert_eq!(w.step(scene::dt()), Ok(()));
//! }
//! std::fs::write("b.bin", w.snapshot_world()).expect("b.bin");
//! ```
//!
//! and run on x86_64 Linux with `cargo run --locked --release --no-default-features --features std
//! --example xv_write`. `a.bin` is `tests/fixtures/world_snapshot_xv_b79b260a_a.bin` (8.1.0:
//! `…_bdb72ddc_a.bin`), `b.bin` is `…_b.bin`. The identifiers it printed, the sizes and the sha256
//! of the files are the constants below. If a version is another commit than the one named here,
//! its files are written again.
//!
//! # What the world holds
//!
//! Falling spheres that meet each other and a static one, a chain of three bodies held by two
//! distance constraints, seven force fields (every kind older than magnets, four of them filtered
//! to some bodies, one disabled), a damping rate, and a block of fluid that is falling in `a`,
//! touches nothing yet, and meets a ball and a slab in the steps after the restore.
//!
//! Not in the world, so not shown by this file: joints, cloths, magnets, static colliders and SDF
//! colliders of the world itself, shaped bodies, participants other than the fluid, a parallel or
//! temporal Gauss-Seidel solver. For those the claim rests on the pins alone: every pin of
//! `b79b260a…` is unchanged here, which
//! `tests/physics_semantics_id.rs::the_pins_without_the_fluid_friction_fold_to_the_identifier_of_8_0_0`
//! shows by folding them to that identifier, and
//! `the_pins_without_the_held_drops_fold_to_the_identifier_of_8_1_0` the same for `bdb72ddc…`. The
//! friction of 8.1.0 cannot be in a world: a fluid in a world has no body with a coefficient.
//!
//! oracle: `b`, the bytes the writing build wrote after its own steps, compared byte for byte with
//! what this build writes after the same number of steps from `a`. The header fields that name the
//! writing build (its identifier, its law identifier, the checksum over both) are compared apart.

use alice_physics_core::fluid_participant::FluidParticipant;
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::{
    LawCheck, LegacyPolicy, PhysicsConfig, PhysicsWorld, PHYSICS_SEMANTICS_ID,
    PREVIOUS_PHYSICS_SEMANTICS_IDS,
};
use sha2::{Digest, Sha256};

#[path = "support/xv_b79b260a_scene.rs"]
mod scene;
use scene::{dt, scene, AFTER, BEFORE, PARTICLES};

/// The two files of one build and what it printed about them
struct Writer {
    a: &'static [u8],
    b: &'static [u8],
    semantics: &'static str,
    law: &'static str,
    len: [usize; 2],
    sha256: [&'static str; 2],
}

const W_8_0_0: Writer = Writer {
    a: include_bytes!("fixtures/world_snapshot_xv_b79b260a_a.bin"),
    b: include_bytes!("fixtures/world_snapshot_xv_b79b260a_b.bin"),
    semantics: "b79b260a0c9a76918559f1c127659ac09c7d2f3d9624823b90ebfd45226dadb1",
    law: "bbbbc9cedecc2bd7ab2627a22d367f3a40051bd808e3e3e29405e6a2e92b5f08",
    len: [13_167, 14_324],
    sha256: [
        "31f109bfc7a2c14193f82a11e0c922bd9c47e6a2adbfed129cad195203251127",
        "0e66e570539d2e2bcaf725ae47012381fbe09d4818abdece2b82d880830fc882",
    ],
};

const W_8_1_0: Writer = Writer {
    a: include_bytes!("fixtures/world_snapshot_xv_bdb72ddc_a.bin"),
    b: include_bytes!("fixtures/world_snapshot_xv_bdb72ddc_b.bin"),
    semantics: "bdb72ddc774273be6501aed90203551c878972b8f558e7db7caf2a88ff948089",
    law: "bd4ee1f3d1d67143eb7df2f88e1db33d649c54b1f9d9e4d82afa817c216ef8bd",
    len: [13_167, 14_324],
    sha256: [
        "81310bff86d9b1c2e7720f05df1443753b26d6b4e0a0ba32cf9bf5fd162b4381",
        "5b76c818db8e458f29cd5f85621ba9ea37edc3123c8851bf9f91736405b242c1",
    ],
};

const WRITERS: [&Writer; 2] = [&W_8_0_0, &W_8_1_0];

/// The header of a stored world: identifier, law identifier, then the payload; a checksum last
const SEMANTICS_AT: usize = 16;
const LAW_AT: usize = 48;
const PAYLOAD_AT: usize = 80;
const CHECKSUM: usize = 8;

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn id_at(blob: &[u8], at: usize) -> [u8; 32] {
    blob[at..at + 32].try_into().expect("32 bytes")
}

/// The checksum of a stored world, written out here: the FNV-1a loop with the format's own
/// multiplier 2^32 + 0x1b3 (not the 64-bit FNV prime 2^40 + 0x1b3)
fn checksum(bytes: &[u8]) -> [u8; CHECKSUM] {
    bytes
        .iter()
        .fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
            (h ^ u64::from(*b)).wrapping_mul(0x0000_0001_0000_01b3)
        })
        .to_le_bytes()
}

/// The part of a stored world that does not name the build that wrote it
fn state(blob: &[u8]) -> (&[u8], &[u8]) {
    (
        &blob[..SEMANTICS_AT],
        &blob[PAYLOAD_AT..blob.len() - CHECKSUM],
    )
}

/// The impulse the fluid gave the coupled bodies in the last substep: the fourth vector of the
/// ledger after the 20 bytes of version, digest and step count
fn to_bodies(fluid: &[u8]) -> Vec3Fix {
    let c = |k: usize| {
        let at = 20 + 48 * 3 + 16 * k;
        Fix128::from_raw(
            i64::from_le_bytes(fluid[at..at + 8].try_into().expect("8 bytes")),
            u64::from_le_bytes(fluid[at + 8..at + 16].try_into().expect("8 bytes")),
        )
    };
    Vec3Fix::new(c(0), c(1), c(2))
}

fn fluid_of(w: &PhysicsWorld) -> Vec<u8> {
    w.participant_state(0).expect("the fluid is participant 0")
}

/// `blob` restored into a world of the same rules, checked against the rule this build would give it
fn restored(blob: &[u8]) -> PhysicsWorld {
    let mut w = scene();
    let own = w.law_id(&PHYSICS_SEMANTICS_ID);
    assert_eq!(
        w.restore_world_checked(blob, Some(&own), LegacyPolicy::RequirePinned),
        Ok(LawCheck::VerifiedUnderPrevious)
    );
    w
}

/// Steps the world on as the writer did; the number of steps in which the fluid pushed a body
fn step_on(w: &mut PhysicsWorld) -> usize {
    (0..AFTER)
        .filter(|k| {
            assert_eq!(w.step(dt()), Ok(()), "step {k}");
            to_bodies(&fluid_of(w)) != Vec3Fix::ZERO
        })
        .count()
}

#[test]
fn the_files_are_what_the_writers_wrote() {
    for w in WRITERS {
        for (k, blob) in [w.a, w.b].into_iter().enumerate() {
            assert_eq!(blob.len(), w.len[k]);
            assert_eq!(hex(&Sha256::digest(blob)), w.sha256[k]);
            assert_eq!(hex(&id_at(blob, SEMANTICS_AT)), w.semantics);
            assert_eq!(hex(&id_at(blob, LAW_AT)), w.law);
            let end = blob.len() - CHECKSUM;
            assert_eq!(blob[end..], checksum(&blob[..end]));
        }
        let writer = id_at(w.a, SEMANTICS_AT);
        assert_ne!(writer, PHYSICS_SEMANTICS_ID);
        assert!(PREVIOUS_PHYSICS_SEMANTICS_IDS.contains(&writer));
        // the rule of the scene under the writer's identifier is the one the writer stored
        assert_eq!(hex(&scene().law_id(&writer)), w.law);
    }
    assert_ne!(W_8_0_0.semantics, W_8_1_0.semantics);
}

/// In `a` every particle moves and none has touched a body: what the fluid does to a solid happens
/// after the restore
#[test]
fn the_fluid_in_the_first_state_moves_and_touches_nothing() {
    for w in WRITERS {
        let fluid = fluid_of(&restored(w.a));
        let particles = FluidParticipant::particles(&fluid).expect("a state of the fluid");
        assert_eq!(particles.len(), PARTICLES);
        // the fluid took one step per substep of the world
        let taken = u64::from_le_bytes(fluid[12..20].try_into().expect("8 bytes"));
        assert_eq!(taken, (BEFORE * PhysicsConfig::default().substeps) as u64);
        assert!(particles.iter().all(|(_, v)| v.y < Fix128::ZERO));
        assert_eq!(to_bodies(&fluid), Vec3Fix::ZERO);
    }
}

#[test]
fn a_state_of_8_0_0_steps_here_to_the_bits_8_0_0_stepped_to() {
    steps_to_the_bits_of(&W_8_0_0);
}

#[test]
fn a_state_of_8_1_0_steps_here_to_the_bits_8_1_0_stepped_to() {
    steps_to_the_bits_of(&W_8_1_0);
}

fn steps_to_the_bits_of(from: &Writer) {
    // without an expected rule the restore says the same: an earlier build, not this one
    assert_eq!(
        scene().restore_world_checked(from.a, None, LegacyPolicy::RequirePinned),
        Ok(LawCheck::SemanticsPrevious)
    );
    let mut w = restored(from.a);
    let pushed = step_on(&mut w);
    assert!(pushed > 0, "the fluid never pushed a body");
    let here = w.snapshot_world();

    let ((head, payload), (their_head, their_payload)) = (state(&here), state(from.b));
    assert_eq!(head, their_head);
    assert_eq!(payload.len(), from.len[1] - PAYLOAD_AT - CHECKSUM);
    let differing = payload
        .iter()
        .zip(their_payload)
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!((payload.len(), differing), (their_payload.len(), 0));
    // the steps moved the world, so the comparison is not of a state with itself
    assert_ne!(state(from.a).1, their_payload);

    // the header fields that differ, each against its own value
    assert_eq!(id_at(&here, SEMANTICS_AT), PHYSICS_SEMANTICS_ID);
    assert_eq!(
        id_at(&here, LAW_AT),
        scene().law_id(&PHYSICS_SEMANTICS_ID),
        "the rule of the scene under this build's identifier"
    );
    let end = here.len() - CHECKSUM;
    assert_eq!(here[end..], checksum(&here[..end]));
}

/// One bit of one particle's position (2^-40 m) changed in `a` and the checksum made good: the
/// state is accepted and does not step to `b`, so the comparison above sees a single bit
#[test]
fn one_bit_of_the_state_changed_does_not_step_to_the_same_bits() {
    for writer in WRITERS {
        let fluid = fluid_of(&restored(writer.a));
        let found: Vec<usize> = writer
            .a
            .windows(fluid.len())
            .enumerate()
            .filter(|(_, w)| *w == fluid.as_slice())
            .map(|(at, _)| at)
            .collect();
        assert_eq!(found.len(), 1, "the fluid's state is in the file once");
        let mut blob = writer.a.to_vec();
        // the first particle's x, a high word of 8 bytes and a low word; bit 24 of the low word
        blob[found[0] + 20 + 8 * 48 + 8 + 3] ^= 1;
        let end = blob.len() - CHECKSUM;
        let sum = checksum(&blob[..end]);
        blob[end..].copy_from_slice(&sum);
        let mut w = restored(&blob);
        step_on(&mut w);
        assert_ne!(state(&w.snapshot_world()).1, state(writer.b).1);
    }
}
