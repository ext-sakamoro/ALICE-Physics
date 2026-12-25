//! Bit-level pin of `Cloth::step` / `Cloth::step_with_sdf` without a rest tether.
//!
//! `EXPECTED_*` were recorded before the rest tether existed (main at `87b98703`). A cloth
//! that never enables the tether must keep producing the same states.
//!
//! `EXPECTED_TETHER` pins the cloth with the tether on, in the three damping regimes.

use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::Cloth;

fn mix(h: &mut u64, f: Fix128) {
    for word in [f.hi as u64, f.lo] {
        for byte in word.to_le_bytes() {
            *h ^= u64::from(byte);
            *h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
}

fn digest(c: &Cloth) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for v in c
        .positions
        .iter()
        .chain(&c.velocities)
        .chain(&c.prev_positions)
    {
        for f in [v.x, v.y, v.z] {
            mix(&mut h, f);
        }
    }
    h
}

fn curtain(self_collision: bool) -> Cloth {
    let mut c = Cloth::new_grid(
        Vec3Fix::from_int(0, 2, 0),
        Fix128::ONE,
        Fix128::ONE,
        6,
        5,
        Fix128::from_ratio(1, 10),
    );
    c.pin_top_row(6);
    c.wind = Vec3Fix::new(
        Fix128::from_ratio(1, 5),
        Fix128::ZERO,
        Fix128::from_ratio(1, 10),
    );
    c.config.stretch_compliance = Fix128::from_ratio(1, 10_000);
    c.config.self_collision = self_collision;
    // fold the bottom two rows back over the sheet, 1 cm below it, so the
    // self-contact passes have work to do
    for j in 3..5 {
        for i in 0..6 {
            let src = c.positions[(5 - j) * 6 + i];
            c.positions[j * 6 + i] = Vec3Fix::new(src.x, src.y - Fix128::from_ratio(1, 100), src.z);
            c.prev_positions[j * 6 + i] = c.positions[j * 6 + i];
        }
    }
    c
}

/// Recorded from `Cloth::step` before the rest tether was introduced.
const EXPECTED_PLAIN: u64 = 0xff74_9845_55ff_bbea;
/// Same with self-collision enabled.
const EXPECTED_SELF: u64 = 0x20e3_5e31_9616_31ca;

#[test]
fn cloth_step_digest_is_unchanged() {
    let mut digests = Vec::new();
    for (self_collision, expected) in [(false, EXPECTED_PLAIN), (true, EXPECTED_SELF)] {
        let mut c = curtain(self_collision);
        for _ in 0..60 {
            c.step(Fix128::from_ratio(1, 60));
        }
        let d = digest(&c);
        println!("self_collision {self_collision}: digest {d:#018x}");
        digests.push(d);
        assert_eq!(
            d, expected,
            "Cloth::step moved (self_collision {self_collision}): {d:#018x}"
        );
    }
}

/// Every bit of every position and velocity, and nothing else: no identifier of the
/// semantics is in it, so another law's new number does not move the pin.
fn place_digest(c: &Cloth) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for v in c.positions.iter().chain(&c.velocities) {
        for f in [v.x, v.y, v.z] {
            mix(&mut h, f);
        }
    }
    h
}

/// `(stiffness, damping, digest)`. A particle weighs 1/10 and a substep is 1/240 s, so
/// `q = (ω² − γ²/4) h²` is 0.69 (underdamped), 0.0013 (near critical) and −0.69 (overdamped):
/// one row for each way the step is worked out.
///
/// Recorded where the step was still a private function of the cloth.
const EXPECTED_TETHER: [(i64, i64, u64); 3] = [
    (4000, 4, 0x5e2b_bf50_cc4b_1000),
    (10, 1, 0xd441_9a7c_6bdf_b90a),
    (10, 40, 0xc0cf_8170_e6f2_db2d),
];

/// oracle: the same cloth, pulled to its rest shape, keeps the states it had
/// when the step was a private function of the cloth.
#[test]
fn a_tethered_cloth_keeps_its_states() {
    let mut seen = Vec::new();
    for (stiffness, damping, _) in EXPECTED_TETHER {
        let mut c = curtain(false);
        assert_eq!(
            c.config.substeps, 4,
            "the substep the regimes are named for"
        );
        c.set_rest_tether(Fix128::from_int(stiffness), Fix128::from_int(damping));
        let start = c.positions.clone();
        for _ in 0..60 {
            c.step(Fix128::from_ratio(1, 60));
        }
        assert_ne!(c.positions, start, "nothing moved");
        seen.push((stiffness, damping, place_digest(&c)));
        println!("tether {stiffness} {damping}: {:#018x}", place_digest(&c));
    }
    assert_eq!(seen, EXPECTED_TETHER);
}
