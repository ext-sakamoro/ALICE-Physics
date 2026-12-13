//! A cloth's constraint rest values survive a world snapshot as they are held.
//!
//! Derivation (written before running). A cloth's edge rest lengths, bend rest
//! angles and self-contact rest shape are measured once, when its constraints
//! are built, on the positions it was created with. Its rest positions (the
//! tether's target) are another thing: empty until `set_rest_positions` or
//! `set_rest_tether`, and set on whatever shape the cloth has at that moment.
//! A reader that measures the constraints again on the stored rest positions
//! therefore builds other constraints whenever the rest positions were set
//! after the cloth moved, and cannot build any when there are none. Since
//! version 12 the blob holds the rest values themselves and the reader puts
//! them back verbatim, so for every scene below the world restored from a
//! snapshot taken at frame `K` steps frame by frame to the same state digest
//! as the world that was never snapshotted (exact equality of the 32-byte
//! digest: both run the same deterministic fixed-point step on the same
//! state). The scene where the rest positions were set after the cloth moved
//! differs from a re-measuring reader: its edges are stretched by gravity at
//! frame `K / 2`, so lengths measured there are longer than the creation
//! lengths, and the stretch constraint pulls toward the longer length.
//!
//! A version 9 to 11 blob holding a cloth is refused by name (those versions
//! store no rest value); one without a cloth reads (the keyframes a
//! trajectory store keeps of a cloth-free world).
//!
//! Author: Moroya Sakamoto

use alice_physics_core::cloth::Cloth;
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, Vec3Fix, WorldSnapshotError};

const K: usize = 20;
const M: usize = 30;

fn q(num: i64, den: i64) -> Fix128 {
    Fix128::from_ratio(num, den)
}

fn dt() -> Fix128 {
    q(1, 60)
}

/// A 5 x 5 sheet, its two top corners pinned, under the default gravity.
fn sheet() -> Cloth {
    let mut c = Cloth::new_grid(
        Vec3Fix::from_int(0, 2, 0),
        Fix128::ONE,
        Fix128::ONE,
        5,
        5,
        q(1, 25),
    );
    c.pin(0);
    c.pin(4);
    c
}

#[derive(Clone, Copy, Debug)]
enum Rest {
    /// never given rest positions (the snapshot holds none)
    None,
    /// rest positions set at creation, before any step
    AtCreation,
    /// rest positions set at frame K / 2, after the sheet sagged
    AfterMoving,
    /// the tether enabled at frame K / 2 (it takes the sagged shape as rest)
    TetherAfterMoving,
}

fn world(rest: Rest) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(PhysicsConfig::default());
    let mut c = sheet();
    if let Rest::AtCreation = rest {
        let shape = c.positions.clone();
        c.set_rest_positions(&shape).expect("one per particle");
    }
    w.add_cloth(c);
    w
}

fn step(w: &mut PhysicsWorld, frame: usize, rest: Rest) {
    if frame == K / 2 {
        let c = &mut w.cloths[0];
        match rest {
            Rest::AfterMoving => {
                let shape = c.positions.clone();
                c.set_rest_positions(&shape).expect("one per particle");
            }
            Rest::TetherAfterMoving => c.set_rest_tether(q(1, 2), q(1, 10)),
            Rest::None | Rest::AtCreation => {}
        }
    }
    w.step(dt()).expect("nothing in this scene is refused");
}

/// Digests of frames K+1 ..= K+M: straight, and from a world restored at K.
fn straight_and_restored(rest: Rest) -> (Vec<[u8; 32]>, Vec<[u8; 32]>) {
    let mut a = world(rest);
    for f in 0..K {
        step(&mut a, f, rest);
    }
    let blob = a.snapshot_world();
    let mut b = PhysicsWorld::from_world_snapshot(&blob).expect("a version 12 blob reads");
    assert_eq!(
        b.state_digest(),
        a.state_digest(),
        "{rest:?}: the restored state"
    );
    let (mut da, mut db) = (Vec::new(), Vec::new());
    for f in K..K + M {
        step(&mut a, f, rest);
        step(&mut b, f, rest);
        da.push(a.state_digest());
        db.push(b.state_digest());
    }
    // the sheet moved over the compared frames: a still world would pass any restore
    assert_ne!(da.first(), da.last(), "{rest:?}: the frames moved");
    (da, db)
}

fn first_difference(a: &[[u8; 32]], b: &[[u8; 32]]) -> Option<usize> {
    assert_eq!(a.len(), M, "compared frames");
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| K + 1 + i)
}

#[test]
fn a_cloth_without_rest_positions_round_trips() {
    let (a, b) = straight_and_restored(Rest::None);
    assert_eq!(first_difference(&a, &b), None);
}

#[test]
fn a_cloth_with_rest_positions_from_creation_round_trips() {
    let (a, b) = straight_and_restored(Rest::AtCreation);
    assert_eq!(first_difference(&a, &b), None);
}

/// Red before version 12: the reader measured the constraints again on the
/// rest positions set at frame K / 2, not on the creation shape.
#[test]
fn a_cloth_whose_rest_positions_were_set_after_it_moved_round_trips() {
    let (a, b) = straight_and_restored(Rest::AfterMoving);
    assert_eq!(first_difference(&a, &b), None);
}

/// As above, with the tether taking the sagged shape as its rest.
#[test]
fn a_cloth_whose_tether_was_enabled_after_it_moved_round_trips() {
    let (a, b) = straight_and_restored(Rest::TetherAfterMoving);
    assert_eq!(first_difference(&a, &b), None);
}

/// Recompute the trailing FNV-1a 64 so only the targeted check can fire.
fn reseal(mut b: Vec<u8>) -> Vec<u8> {
    let n = b.len() - 8;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in &b[..n] {
        h ^= u64::from(x);
        h = h.wrapping_mul(0x0000_0001_0000_01b3);
    }
    b[n..].copy_from_slice(&h.to_le_bytes());
    b
}

fn with_version(mut b: Vec<u8>, version: u16) -> Vec<u8> {
    assert_eq!(&b[0..4], PhysicsWorld::WORLD_SNAPSHOT_MAGIC.as_slice());
    assert_eq!(
        u16::from_le_bytes([b[4], b[5]]),
        PhysicsWorld::WORLD_SNAPSHOT_VERSION
    );
    b[4..6].copy_from_slice(&version.to_le_bytes());
    reseal(b)
}

#[test]
fn the_version_is_12() {
    assert_eq!(PhysicsWorld::WORLD_SNAPSHOT_VERSION, 12);
}

/// A version 9 to 11 blob holding a cloth stores no constraint rest value.
#[test]
fn a_version_9_to_11_blob_holding_a_cloth_is_refused_by_name() {
    let blob = world(Rest::None).snapshot_world();
    for version in 9..=11 {
        assert_eq!(
            PhysicsWorld::from_world_snapshot(&with_version(blob.clone(), version)).map(|_| ()),
            Err(WorldSnapshotError::ClothConstraintRestNotStored { version }),
            "version {version}"
        );
    }
    let e = WorldSnapshotError::ClothConstraintRestNotStored { version: 11 };
    assert!(
        e.to_string()
            .contains("constraint rest values not in this snapshot version"),
        "{e}"
    );
}

/// A cloth-free world (a trajectory keyframe) written at version 12 has the
/// bytes version 11 had, and reads at version 11.
#[test]
fn a_version_11_blob_without_a_cloth_still_reads() {
    let mut w = PhysicsWorld::new(PhysicsConfig::default());
    w.add_body(alice_physics_core::RigidBody::new(
        Vec3Fix::from_int(0, 3, 0),
        Fix128::ONE,
    ));
    w.step(dt()).expect("nothing in this scene is refused");
    assert!(w.cloths.is_empty());
    let r = PhysicsWorld::from_world_snapshot(&with_version(w.snapshot_world(), 11))
        .expect("a cloth-free version 11 blob reads");
    assert_eq!(r.state_digest(), w.state_digest());
}

/// The cloth's section of the blob, located by its own bytes.
fn cloth_section(blob: &[u8], cloth: &Cloth) -> usize {
    let s = cloth.state_bytes();
    let at: Vec<usize> = (0..=blob.len() - s.len())
        .filter(|&i| blob[i..i + s.len()] == s[..])
        .collect();
    assert_eq!(at.len(), 1, "the cloth section occurs once");
    at[0]
}

fn read_u64(b: &[u8], at: usize) -> usize {
    usize::try_from(u64::from_le_bytes(
        b[at..at + 8].try_into().expect("8 bytes"),
    ))
    .expect("fits")
}

/// Start of the edge list (its count) inside the state bytes of a cloth with no
/// tether, no area constraint, no rest positions and no grab, read forward by the
/// layout `Cloth::write_state` documents (`Vec3Fix` 48 bytes, `Fix128` 16).
fn edges_at(state: &[u8]) -> usize {
    let n = read_u64(state, 0);
    let mut at = 8 + n * (48 * 3 + 16);
    at += 8 + 24 * read_u64(state, at); // triangles
    at += 8 + 8 * read_u64(state, at); // pinned
    at += 8 + 24 * read_u64(state, at); // pin_released
    at += 48; // wind
              // config: iterations, substeps, gravity, 5 Fix128 (damping, stretch, bend,
              // sdf friction, thickness), self_collision u8, self_collision_distance
    at += 8 + 8 + 48 + 16 * 5 + 1 + 16;
    assert_eq!(state[at], 0, "no tether, no area constraint");
    at += 1;
    assert_eq!(read_u64(state, at), 0, "no rest positions");
    at += 8;
    assert_eq!(read_u64(state, at), 0, "no grab");
    at += 8 + 16; // grabs, last_dt
    at
}

/// A stored edge list that names another pair than the triangles build is refused.
#[test]
fn a_stored_edge_naming_another_pair_is_refused_by_name() {
    let w = world(Rest::None);
    let c = &w.cloths[0];
    let n = c.positions.len();
    let blob = w.snapshot_world();
    let at = cloth_section(&blob, c);
    let edges = at + edges_at(&c.state_bytes());
    assert!(read_u64(&blob, edges) > 0, "the sheet has edges");
    let mut bad = blob.clone();
    // the first edge's i1 becomes another particle
    let i1 = edges + 8 + 8;
    let other = (read_u64(&bad, i1) + 1) % n;
    bad[i1..i1 + 8].copy_from_slice(&(other as u64).to_le_bytes());
    assert_eq!(
        PhysicsWorld::from_world_snapshot(&reseal(bad)).map(|_| ()),
        Err(WorldSnapshotError::InvalidValue {
            section: "cloth constraints"
        })
    );
    // the unmodified blob reads: the refusal is the edited pair, not the walk
    assert!(PhysicsWorld::from_world_snapshot(&blob).is_ok());
}
