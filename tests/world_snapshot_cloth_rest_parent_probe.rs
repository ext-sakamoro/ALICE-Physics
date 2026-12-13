//! Probe at the parent of the format 12 change: the round-trip tests of
//! tests/world_snapshot_cloth_rest.rs, unchanged, before the fix.
//!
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
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, Vec3Fix};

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
    let mut c = Cloth::new_grid(Vec3Fix::from_int(0, 2, 0), Fix128::ONE, Fix128::ONE, 5, 5, q(1, 25));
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
    assert_eq!(b.state_digest(), a.state_digest(), "{rest:?}: the restored state");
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

