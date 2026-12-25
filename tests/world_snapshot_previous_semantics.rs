//! A version 4 world snapshot written under an earlier stepping semantics
//! identifier restores only if this build lists it in
//! `PREVIOUS_PHYSICS_SEMANTICS_IDS`; every other identifier is refused.
//!
//! No 3.x identifier is listed since `alice-det-math` 0.5.2 at 39507d1b: its
//! clamp moved Law output bits, so this build is not shown to reproduce data
//! stamped with an identifier of an earlier generation, and the two 3.x
//! fixtures below are refused naming both identifiers, the target unchanged.
//! (The list holds the one of 9.0.0, `tests/world_snapshot_xv_2529705a.rs`. Those it held before,
//! `88cf6f85…` and the ones of 8.0.0 and 8.1.0, left it when the stepping changed; see `tests/world_snapshot_xv_88cf6f85.rs` and
//! `tests/world_snapshot_xv_b79b260a.rs`.)
//! An earlier identifier comes back only with a cross-version oracle (a
//! snapshot written by that release, restored and stepped here, bit-equal to
//! that release's own steps).
//!
//! `tests/fixtures/world_snapshot_v4_semantics_cd9aa3b8.bin` is `scene()`
//! stepped 30 times by `dt()` and written by `snapshot_world`, once with the
//! published `alice-physics` 3.0.1 and once with this crate at the commit
//! before the `alice-det-math` 0.5.1 change (`alice-det-math` 0.5.0 in the
//! lock): the two writers gave the same 2136 bytes. Its header carries
//! semantics identifier `cd9aa3b8…` and `law_id` `d7096844…`, both printed
//! by the writing build.
//!
//! `tests/fixtures/world_snapshot_v4_semantics_79ca5297.bin` is the same scene
//! and steps written by the published `alice-physics` 3.1.0 (a crate that
//! depends on `alice-physics = "=3.1.0"` from crates.io and calls
//! `snapshot_world`): 2136 bytes, sha256 `43eeb4be…`, semantics identifier
//! `79ca5297…` (the 3.1.0 release value, once the first entry of
//! `PREVIOUS_PHYSICS_SEMANTICS_IDS`) and `law_id` `bb5c15c7…`, both printed by
//! that build.
//!
//! oracle: the identifiers are compared with the values the writing build
//! printed, not with anything this build derives from the blob, and a
//! refused restore leaves the target's snapshot bytes unchanged.

use alice_physics_core::{
    Fix128, LegacyPolicy, PhysicsConfig, PhysicsWorld, RigidBody, Vec3Fix, WorldSnapshotError,
    PHYSICS_SEMANTICS_ID, PREVIOUS_PHYSICS_SEMANTICS_IDS,
};

#[path = "support/law_rows.rs"]
mod law_rows;
use law_rows::{spec, Laws};

/// The rules of `writer_scene()` folded as the writing builds encoded them: gravity (0, −7, 0),
/// the damping field holding the retention 0.99, the sleep rule as the step count 60.
///
/// The writing build had no contact rows (the speculative switch and the materials' contact
/// compliance arrived in 4.0), so they are left out of the fold.
fn writer_laws() -> Laws {
    let mut laws = Laws::defaults();
    laws.config.gravity = Vec3Fix::from_int(0, -7, 0);
    laws.config.damping_rate = Fix128::from_ratio(99, 100);
    laws.legacy_sleep_steps = Some(60);
    laws.legacy_without_contact_rows = true;
    laws
}

const BLOB: &[u8] = include_bytes!("fixtures/world_snapshot_v4_semantics_cd9aa3b8.bin");
const SEMANTICS_AT: usize = 16;
const LAW_AT: usize = 48;
const CHECKSUM: usize = 8;

/// The semantics identifier of `alice-physics` 3.0.x, as the writer printed it.
const BLOB_3_1_0: &[u8] = include_bytes!("fixtures/world_snapshot_v4_semantics_79ca5297.bin");
/// The semantics identifier and `scene().law_id(..)` the published 3.1.0 printed.
const WRITER_3_1_0_SEMANTICS: &str =
    "79ca52976f404dfb453908970ebe45f584970ff9344a56a06aae3fc9c3c38108";
const WRITER_3_1_0_LAW_ID: &str =
    "bb5c15c7521b9d6ad268a5b261090a43032e11e7f75740eb5e504a90da2a7976";
const WRITER_SEMANTICS: &str = "cd9aa3b89257fc8b3e5d6714362ce4e52d4ff142baf30de2f80324e44bdd3469";
/// `scene().law_id(&WRITER_SEMANTICS)`, as the writer printed it.
const WRITER_LAW_ID: &str = "d7096844b0294b098af7f0ad5c1efa5793ceeb808cb86e2ab3aafb85b20008e8";

fn dt() -> Fix128 {
    Fix128::from_ratio(1, 60)
}

fn scene() -> PhysicsWorld {
    let mut w = PhysicsWorld::new(PhysicsConfig {
        gravity: Vec3Fix::from_int(0, -7, 0),
        ..PhysicsConfig::default()
    });
    w.add_body(RigidBody::new_dynamic(
        Vec3Fix::from_int(0, 20, 0),
        Fix128::ONE,
    ));
    w.add_body(RigidBody::new_dynamic(
        Vec3Fix::from_int(2, 12, -1),
        Fix128::from_int(3),
    ));
    let mut b = RigidBody::new_dynamic(Vec3Fix::from_int(-3, 6, 2), Fix128::ONE);
    b.velocity = Vec3Fix::from_int(1, 4, -2);
    w.add_body(b);
    w
}

/// `scene()` as the writing builds held it: their world damping field was a
/// velocity retention per step, 0.99 by default, where this build's field is
/// a rate per second (0 by default). `law_id` encodes the field's value
/// (row 5), so the writers' `law_id` is reproduced only from the value they
/// held; the field is set to that raw value to recompute it, not used as a
/// rate.
///
/// # History
///
/// Up to the identifier `e90000da…` this build recomputed the writer's `law_id` directly
/// (`writer_scene().law_id(&writer_id)`), the damping field set to the writer's value. Sleep by
/// elapsed time (identifier `aa8c72e9…`) changed row 11's encoding from a `u32` idle-step count
/// to a `Fix128` time, so no world of this build folds to the writer's value any more; the
/// fixture's header is instead checked against the documented rows folded with the writer's
/// encoding (`tests/support/law_rows.rs`, row 11 as the step count 60), and this build's own
/// `law_id` for the same scene is shown to differ.
fn writer_scene() -> PhysicsWorld {
    let mut w = scene();
    w.config.damping_rate = Fix128::from_ratio(99, 100);
    w
}

fn stepped() -> PhysicsWorld {
    let mut w = scene();
    for _ in 0..30 {
        w.step(dt()).expect("nothing in this scene is refused");
    }
    w
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(s: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex");
    }
    out
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0001_0000_01b3);
    }
    h
}

/// `BLOB` with 32 header bytes at `at` replaced and the checksum recomputed,
/// so the identifier check is the one that decides.
fn with_id(at: usize, id: &[u8; 32]) -> Vec<u8> {
    let mut b = BLOB.to_vec();
    b[at..at + 32].copy_from_slice(id);
    let n = b.len() - CHECKSUM;
    let h = fnv1a(&b[..n]);
    b[n..].copy_from_slice(&h.to_le_bytes());
    b
}

#[test]
fn the_fixture_header_is_what_the_writer_printed() {
    assert_eq!(&BLOB[4..6], &4u16.to_le_bytes(), "a version 4 blob");
    assert_eq!(
        hex(&BLOB[SEMANTICS_AT..SEMANTICS_AT + 32]),
        WRITER_SEMANTICS
    );
    assert_eq!(hex(&BLOB[LAW_AT..LAW_AT + 32]), WRITER_LAW_ID);
    // this build's identifier is another one, so the blob is from an
    // earlier semantics, not this one
    assert_ne!(hex(&PHYSICS_SEMANTICS_ID), WRITER_SEMANTICS);
    // and the header law_id is the scene's rule under the writer's semantics, folded as
    // the writer encoded it (damping as the retention 0.99 per step, the sleep rule as 60
    // idle steps); this build's own `law_id` folds the sleep rule as a time (row 11 changed
    // at aa8c72e9…), so even with the writer's damping value it gives another id
    assert_eq!(
        hex(&spec(&writer_laws(), &unhex(WRITER_SEMANTICS))),
        WRITER_LAW_ID
    );
    assert_ne!(
        hex(&writer_scene().law_id(&unhex(WRITER_SEMANTICS))),
        WRITER_LAW_ID
    );
    assert_ne!(
        hex(&scene().law_id(&unhex(WRITER_SEMANTICS))),
        WRITER_LAW_ID
    );
    assert_eq!(&BLOB[80 + 64..80 + 80], &retention_bytes()[..]);
}

/// The bytes of the retention 0.99 per step as the writers stored it in the
/// world damping slot (payload offset 64: `substeps`, `iterations` and
/// `gravity` come first; `hi` then `lo`, little-endian).
fn retention_bytes() -> Vec<u8> {
    let r = Fix128::from_ratio(99, 100);
    let mut b = r.hi.to_le_bytes().to_vec();
    b.extend_from_slice(&r.lo.to_le_bytes());
    b
}

#[test]
fn the_released_3_1_0_fixture_header_is_what_the_writer_printed() {
    assert_eq!(BLOB_3_1_0.len(), 2136);
    assert_eq!(&BLOB_3_1_0[4..6], &4u16.to_le_bytes(), "a version 4 blob");
    assert_eq!(
        hex(&BLOB_3_1_0[SEMANTICS_AT..SEMANTICS_AT + 32]),
        WRITER_3_1_0_SEMANTICS
    );
    assert_eq!(hex(&BLOB_3_1_0[LAW_AT..LAW_AT + 32]), WRITER_3_1_0_LAW_ID);
    assert_ne!(hex(&PHYSICS_SEMANTICS_ID), WRITER_3_1_0_SEMANTICS);
    // the header law_id is the scene's rule under 3.1.0's semantics, folded as 3.1.0
    // encoded it (damping as the retention 0.99, the sleep rule as 60 idle steps); the
    // frozen blob is not re-derived from this build's writer, whose row 11 is a time
    assert_eq!(
        hex(&spec(&writer_laws(), &unhex(WRITER_3_1_0_SEMANTICS))),
        WRITER_3_1_0_LAW_ID
    );
    assert_ne!(
        hex(&writer_scene().law_id(&unhex(WRITER_3_1_0_SEMANTICS))),
        WRITER_3_1_0_LAW_ID
    );
    assert_ne!(
        hex(&scene().law_id(&unhex(WRITER_3_1_0_SEMANTICS))),
        WRITER_3_1_0_LAW_ID
    );
    assert_eq!(&BLOB_3_1_0[80 + 64..80 + 80], &retention_bytes()[..]);
}

/// Every way of restoring `blob` (the plain restore, and the checked one with no expected id,
/// the target's own `law_id` and the header's own, under both legacy policies, and the legacy
/// damping reader with the writer's step) refuses it as a semantics mismatch naming `stored` and this build's identifier, and leaves the target unchanged
fn refused_every_way(blob: &[u8], stored: &str) -> usize {
    let want = || WorldSnapshotError::SemanticsMismatch {
        stored: unhex(stored),
        expected: PHYSICS_SEMANTICS_ID,
    };
    let mut compared = 0;
    let mut target = scene();
    let before = target.snapshot_world();
    assert_eq!(target.restore_world(blob), Err(want()));
    assert_eq!(target.snapshot_world(), before);
    compared += 1;
    let own = scene().law_id(&PHYSICS_SEMANTICS_ID);
    let header: [u8; 32] = blob[LAW_AT..LAW_AT + 32].try_into().expect("32 bytes");
    for expected in [None, Some(own), Some(header)] {
        for policy in [LegacyPolicy::AcceptUnpinned, LegacyPolicy::RequirePinned] {
            let mut target = scene();
            let before = target.snapshot_world();
            assert_eq!(
                target.restore_world_checked(blob, expected.as_ref(), policy),
                Err(want()),
                "expected {expected:?}, policy {policy:?}"
            );
            assert_eq!(target.snapshot_world(), before);
            compared += 1;
        }
    }
    // the blob holds damping as the retention 0.99 per step: the reader that
    // converts it with the writer's step (`dt()`) refuses it for its
    // semantics too, before reading the payload
    let mut target = scene();
    let before = target.snapshot_world();
    assert_eq!(target.restore_world_legacy_damping(blob, dt()), Err(want()));
    assert_eq!(target.snapshot_world(), before);
    compared += 1;
    compared
}

/// The blob of the 3.0.x semantics (`cd9aa3b8…`) is refused: its generation's clamp differs from
/// this build's and no cross-version oracle covers it
#[test]
fn a_blob_of_the_3_0_semantics_is_refused() {
    assert_eq!(refused_every_way(BLOB, WRITER_SEMANTICS), 8);
}

/// The blob the published 3.1.0 wrote (`79ca5297…`) is refused for the same reason
#[test]
fn a_blob_of_the_released_3_1_0_semantics_is_refused() {
    assert_eq!(refused_every_way(BLOB_3_1_0, WRITER_3_1_0_SEMANTICS), 8);
}

/// A blob stamped with the identifier of the build before the contact rework (`0d49c4c1…`, the
/// joint-break build) is refused: the contact goldens moved with it, and no cross-version oracle
/// covers that pair, so it is not an earlier identifier this build reads
#[test]
fn a_blob_of_the_semantics_before_the_contact_rework_is_refused() {
    let before = "0d49c4c18990acc2a441d8798c61a367e95dae8b0159ed60eea937ffff5c6f8d";
    assert!(!PREVIOUS_PHYSICS_SEMANTICS_IDS.contains(&unhex(before)));
    let blob = with_id(SEMANTICS_AT, &unhex(before));
    assert_eq!(refused_every_way(&blob, before), 8);
}

/// An identifier that is neither this build's nor a listed earlier one is
/// refused, and the target is unchanged.
#[test]
fn a_semantics_id_outside_the_list_is_refused() {
    let foreign = [0x5a; 32];
    let blob = with_id(SEMANTICS_AT, &foreign);
    let mut target = scene();
    let before = target.snapshot_world();
    assert_eq!(
        target.restore_world(&blob),
        Err(WorldSnapshotError::SemanticsMismatch {
            stored: foreign,
            expected: PHYSICS_SEMANTICS_ID,
        })
    );
    assert_eq!(target.snapshot_world(), before);
}

/// The list holds neither 3.x identifier nor this build's own.
#[test]
fn the_list_holds_no_3_x_identifier_and_not_the_current_one() {
    for id in [WRITER_SEMANTICS, WRITER_3_1_0_SEMANTICS] {
        assert!(!PREVIOUS_PHYSICS_SEMANTICS_IDS.contains(&unhex(id)), "{id}");
    }
    assert!(!PREVIOUS_PHYSICS_SEMANTICS_IDS.contains(&PHYSICS_SEMANTICS_ID));
}

/// `world_snapshot_ids` reads the header without judging it: the 3.0.x blob,
/// a blob of this build, and a blob of a foreign semantics (which a restore
/// refuses) all give their identifiers; a blob older than version 4 gives `None`; a blob
/// that fails a structural check gives that check's error.
#[test]
fn the_header_identifiers_are_read_without_judging_them() {
    let current = stepped();
    let own = current.snapshot_world();
    assert_eq!(
        PhysicsWorld::world_snapshot_ids(&own),
        Ok(Some((
            PHYSICS_SEMANTICS_ID,
            current.law_id(&PHYSICS_SEMANTICS_ID)
        )))
    );
    let foreign = with_id(SEMANTICS_AT, &[0x5a; 32]);
    assert_eq!(
        PhysicsWorld::world_snapshot_ids(&foreign),
        Ok(Some(([0x5a; 32], unhex(WRITER_LAW_ID))))
    );
    let older: &[u8] = include_bytes!("fixtures/world_snapshot_v2_stacked.bin");
    assert_eq!(PhysicsWorld::world_snapshot_ids(older), Ok(None));
    let mut corrupt = BLOB.to_vec();
    corrupt[100] ^= 1;
    assert!(matches!(
        PhysicsWorld::world_snapshot_ids(&corrupt),
        Err(WorldSnapshotError::ChecksumMismatch { .. })
    ));
    assert_eq!(
        PhysicsWorld::world_snapshot_ids(&BLOB[..10]),
        Err(WorldSnapshotError::Truncated)
    );
}
