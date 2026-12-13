//! Self-contact of a crumpling cloth, measured with
//! `Cloth::remaining_self_contact_crossings`.
//!
//! A 9x9 sheet is pinned on its boundary, which is driven toward the centre until the
//! interior must buckle (a deterministic 1/8 bump breaks the symmetry). After every
//! frame the invariant "the cloth did not pass through itself this frame" is counted:
//! vertex chords piercing a triangle plus edge pairs that swapped sides. With
//! `self_collision` on the frame repair keeps that count at zero; with it off the same
//! scene tunnels, so a zero is not a vacuous result of the instrument.
//!
//! Each frame also prints where the two halves of the count disagree
//! (`SelfCrossingCounts::halves_disagree`: events that left no new intersection,
//! intersections no event explains) and counts the frames whose last self-contact stage
//! stopped with crossings left (`Cloth::last_self_contact_error`).
//!
//! ```bash
//! cargo run --release --example cloth_self_contact_crumple --features std
//! ```

use alice_physics_core::cloth::Cloth;
use alice_physics_core::math::Fix128;

const RES: usize = 9;
const STEPS: usize = 120;

/// Crossings over the run, the summed `halves_disagree`, the frames that ended with a
/// self-contact error, and the counter's mean wall time per frame in microseconds.
fn crossings(self_collision: bool) -> (usize, (usize, usize), usize, u128) {
    let mut cloth = Cloth::new_grid(
        alice_physics_core::math::Vec3Fix::ZERO,
        Fix128::from_int(8),
        Fix128::from_int(8),
        RES,
        RES,
        Fix128::from_ratio(1, 100),
    );
    cloth.config.self_collision = self_collision;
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
    let dt = Fix128::from_ratio(1, 60);
    let centre = Fix128::from_int(4);
    let total = Fix128::from_int(STEPS as i64);
    let mut count = 0usize;
    let mut disagree = (0usize, 0usize);
    let mut errors = 0usize;
    let mut spent = 0u128;
    for s in 0..STEPS {
        let shrink = Fix128::ONE - Fix128::from_ratio(7, 8) * Fix128::from_int(s as i64) / total;
        for (i, r) in rest.iter().enumerate() {
            if is_boundary(i) {
                cloth.positions[i].x = centre + (r.x - centre) * shrink;
                cloth.positions[i].z = centre + (r.z - centre) * shrink;
            }
        }
        let before = cloth.positions.clone();
        cloth.step(dt);
        let t0 = std::time::Instant::now();
        let counts = cloth.self_contact_crossing_counts(&before);
        spent += t0.elapsed().as_micros();
        assert_eq!(
            counts.total(),
            cloth.remaining_self_contact_crossings(&before)
        );
        count += counts.total();
        let (e, f) = counts.halves_disagree();
        disagree = (disagree.0 + e, disagree.1 + f);
        errors += usize::from(cloth.last_self_contact_error().is_some());
    }
    (count, disagree, errors, spent / STEPS as u128)
}

fn main() {
    let (on, on_disagree, on_errors, on_us) = crossings(true);
    let (off, off_disagree, _, off_us) = crossings(false);
    println!("self-contact crossings over {STEPS} frames: ON = {on}, OFF = {off}");
    println!(
        "halves disagree (events without flip, flips without event): ON = {on_disagree:?}, OFF = {off_disagree:?}"
    );
    println!("frames ending with a self-contact error (ON): {on_errors}");
    println!("counter cost per frame (wall, this machine): ON = {on_us} us, OFF = {off_us} us");
    assert_eq!(
        on, 0,
        "the frame repair must keep the cloth from passing through itself"
    );
    assert!(
        off > 0,
        "without self-contact the same scene tunnels, and the invariant sees it"
    );
}
