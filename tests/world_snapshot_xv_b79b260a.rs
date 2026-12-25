//! Stored worlds of `b79b260a…` and `bdb72ddc…`, the stepping semantics identifiers of 8.0.0 and
//! 8.1.0, and a header with `40110118…`, the one of 8.2.0, are refused by this build.
//!
//! # Why
//!
//! The particle fluid of those builds could miss a pair of particles from one side: the
//! viscosity, the cohesion and the vorticity read a neighbour grid built before the last thing
//! that moved a particle, and a particle outside a periodic range looked for its neighbours from
//! there (`tests/analytic_fluid_pair_balance.rs`). A world whose fluid meets such a step does not
//! step here to the bits of those builds, so none of the three is in
//! `PREVIOUS_PHYSICS_SEMANTICS_IDS`. The world of this file meets no such step: built and stepped
//! here from its start it still gives the bits of both files, which is checked, so what is refused
//! is the claim for every world and not this one.
//!
//! # History
//!
//! Up to `40110118…` this file was the cross-version oracle of the first two identifiers: the
//! friction of 8.1.0 and the hanging drops of 8.2.0 had moved no other pin, and `a` restored and
//! stepped there gave `b` byte for byte.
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
//! touches nothing yet, and meets a ball and a slab in the steps from `a` to `b`.
//!
//! oracle: the bytes the writing builds wrote and the identifiers they printed, not anything this
//! build derives from the files. The header fields that name the writing build (its identifier,
//! its law identifier, the checksum over both) are compared apart from the state.

use alice_physics_core::fluid_participant::FluidParticipant;
use alice_physics_core::{
    LegacyPolicy, PhysicsConfig, WorldSnapshotError, PHYSICS_SEMANTICS_ID,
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

/// The identifier of 8.2.0, of which no stored world is kept
const SEMANTICS_8_2_0: &str = "40110118b5361f4f7a49fb9c8b1b46df78282ee1a0bbd0b2ad059db0d1123cf5";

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
        // the rule of the scene under the writer's identifier is the one the writer stored
        assert_eq!(hex(&scene().law_id(&writer)), w.law);
    }
    assert_ne!(W_8_0_0.semantics, W_8_1_0.semantics);
}

/// The world of the files, built and stepped here from its start, still gives the state of both
/// files of both builds: it meets no step in which a pair was missed
#[test]
fn the_world_of_the_files_steps_here_to_the_bits_of_both() {
    let mut w = scene();
    let mut compared = 0;
    for (steps, k) in [(BEFORE, 0), (AFTER, 1)] {
        for step in 0..steps {
            assert_eq!(w.step(dt()), Ok(()), "step {step}");
        }
        let here = w.snapshot_world();
        for writer in WRITERS {
            let theirs = [writer.a, writer.b][k];
            assert_eq!(here.len(), theirs.len());
            assert!(state(&here) == state(theirs), "file {k} of {}", writer.law);
            compared += 1;
        }
    }
    assert_eq!(compared, 4);
    // the fluid is in it and has taken a step a substep of the world
    let fluid = w.participant_state(0).expect("the fluid is participant 0");
    let particles = FluidParticipant::particles(&fluid).expect("a state of the fluid");
    assert_eq!(particles.len(), PARTICLES);
    let taken = u64::from_le_bytes(fluid[12..20].try_into().expect("8 bytes"));
    let substeps = PhysicsConfig::default().substeps;
    assert_eq!(taken, ((BEFORE + AFTER) * substeps) as u64);
    // the two files are different states
    for writer in WRITERS {
        assert_ne!(state(writer.a), state(writer.b));
    }
}

/// `blob` with the identifier `id` in its header and the checksum made good
fn under(blob: &[u8], id: &[u8; 32]) -> Vec<u8> {
    let mut out = blob.to_vec();
    out[SEMANTICS_AT..SEMANTICS_AT + 32].copy_from_slice(id);
    let end = out.len() - CHECKSUM;
    let sum = checksum(&out[..end]);
    out[end..].copy_from_slice(&sum);
    out
}

fn unhex(s: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex");
    }
    out
}

/// Every way of restoring `blob` refuses it, names the identifier it carries and this build's, and
/// leaves the world as it was; the number of ways tried
fn refused_every_way(blob: &[u8]) -> usize {
    let want = || WorldSnapshotError::SemanticsMismatch {
        stored: id_at(blob, SEMANTICS_AT),
        expected: PHYSICS_SEMANTICS_ID,
    };
    let mut target = scene();
    let before = target.snapshot_world();
    assert_eq!(target.restore_world(blob), Err(want()));
    assert_eq!(target.restore_world_legacy_damping(blob, dt()), Err(want()));
    let mut ways = 2;
    let own = target.law_id(&PHYSICS_SEMANTICS_ID);
    let header = id_at(blob, LAW_AT);
    for expected in [None, Some(own), Some(header)] {
        for policy in [LegacyPolicy::AcceptUnpinned, LegacyPolicy::RequirePinned] {
            assert_eq!(
                target.restore_world_checked(blob, expected.as_ref(), policy),
                Err(want()),
                "expected {expected:?}, policy {policy:?}"
            );
            ways += 1;
        }
    }
    assert_eq!(target.snapshot_world(), before);
    ways
}

fn a_state_is_refused(writer: &Writer) {
    assert!(!PREVIOUS_PHYSICS_SEMANTICS_IDS.contains(&unhex(writer.semantics)));
    for blob in [writer.a, writer.b] {
        assert_eq!(refused_every_way(blob), 8);
    }
}

#[test]
fn a_state_of_8_0_0_is_refused() {
    a_state_is_refused(&W_8_0_0);
}

#[test]
fn a_state_of_8_1_0_is_refused() {
    a_state_is_refused(&W_8_1_0);
}

/// The identifier alone decides: the same bytes under this build's identifier restore
#[test]
fn a_state_under_the_identifier_of_8_2_0_is_refused() {
    let id = unhex(SEMANTICS_8_2_0);
    assert!(!PREVIOUS_PHYSICS_SEMANTICS_IDS.contains(&id));
    assert_eq!(refused_every_way(&under(W_8_1_0.a, &id)), 8);
    let ours = under(W_8_1_0.a, &PHYSICS_SEMANTICS_ID);
    let mut w = scene();
    assert_eq!(w.restore_world(&ours), Ok(()));
    assert!(state(&w.snapshot_world()) == state(W_8_1_0.a));
}
