//! Oracles of a chain with the bending law whose head link stands at one wall while its
//! middle lies on another (an inside corner of two flat walls).
//!
//! The state is recorded bytes (`fixtures/thick_chain_head_at_a_wall_corner.bin`, a
//! [`ThickChain::snapshot`] taken at the start of a substep of a chain driven along a
//! channel and round its corner, read back with [`ThickChain::from_snapshot`]) together
//! with the substep `1/960 s` and the drive of each particle below. 21 particles, 20 links
//! of rest length 10 mm; the tail is fixed at (140, 150) mm, links 11 to 15 lie on the floor
//! `y = 0.11`, and the last link stands at (470.6, 172.9)-(470.6, 188.4) mm with a radius
//! of about 19 mm against the wall `x = 0.49`.
//!
//! 1. The bytes are the recorded ones (their SHA-256 is pinned, so a changed fixture fails
//!    here and not as a changed physics), and the scene is the one described: the head
//!    link's disc and the middle links' are each within a third of a millimetre of
//!    their wall.
//! 2. One substep between the floor and the wall is taken, and after it no sample of any
//!    link is short of a wall by more than the field's rounding.
//! 3. The same with the wall alone.
//!
//! 2 and 3 are known defects today (the substep is refused: the step is solved without the
//! rows of samples that rest a hair off a wall, moves them into it, and no part of the step
//! lowers the merit): kept, not run.
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: the scene's numbers are read in f64, never by the code under test"
)]

use alice_physics_core::math::Fix128;
use alice_physics_core::sdf_collider::DistanceSdfQuery;
use alice_physics_core::thick_chain::{ThickChain, P2};

/// the recorded state
const STATE: &[u8] = include_bytes!("fixtures/thick_chain_head_at_a_wall_corner.bin");
/// the SHA-256 of [`STATE`] (`shasum -a 256` of the file when it was recorded)
const STATE_SHA256: &str = "889c7213873de7826a3a6bb9d0f864d863837081b917d7cb4cc56330c9967d98";
const FLOOR: f32 = 0.11;
const WALL: f32 = 0.49;

/// the drive of each particle in the recorded substep, m/s² as raw `Q64.64` (`hi`, `lo`):
/// 20 m/s² along the channel for the particles in its level run, turning up round the
/// corner
const DRIVE: [[(i64, u64); 2]; 21] = [
    [(20, 0), (0, 0)],
    [(20, 0), (0, 0)],
    [(20, 0), (0, 0)],
    [(20, 0), (0, 0)],
    [(20, 0), (0, 0)],
    [(20, 0), (0, 0)],
    [(20, 0), (0, 0)],
    [(20, 0), (0, 0)],
    [(20, 0), (0, 0)],
    [(20, 0), (0, 0)],
    [(20, 0), (0, 0)],
    [(20, 0), (0, 0)],
    [(20, 0), (0, 0)],
    [(20, 0), (0, 0)],
    [(20, 0), (0, 0)],
    [(20, 0), (0, 0)],
    [(19, 7304777022943789056), (4, 16197280722233327616)],
    [(8, 1535580138375217152), (18, 5418670378610327552)],
    [(0, 0), (20, 0)],
    [(0, 0), (20, 0)],
    [(0, 0), (20, 0)],
];

fn substep() -> Fix128 {
    Fix128::from_ratio(1, 960)
}

fn drive() -> Vec<P2> {
    DRIVE
        .iter()
        .map(|a| {
            [
                Fix128 {
                    hi: a[0].0,
                    lo: a[0].1,
                },
                Fix128 {
                    hi: a[1].0,
                    lo: a[1].1,
                },
            ]
        })
        .collect()
}

fn recorded() -> ThickChain {
    ThickChain::from_snapshot(STATE).expect("the recorded state")
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// the least distance, over 9 points along every link, of the link's disc to `field`
/// (negative: short of the wall), m, and the link it is on
fn least_gap(chain: &ThickChain, field: impl Fn(f64, f64) -> f64) -> (f64, usize) {
    let p = chain.positions();
    let mut least = (f64::INFINITY, 0);
    for k in 0..chain.link_count() {
        let r = chain.radius(k).to_f64();
        for j in 0..=8 {
            let t = f64::from(j) / 8.0;
            let x = p[k][0].to_f64() * (1.0 - t) + p[k + 1][0].to_f64() * t;
            let y = p[k][1].to_f64() * (1.0 - t) + p[k + 1][1].to_f64() * t;
            let gap = field(x, y) - r;
            if gap < least.0 {
                least = (gap, k);
            }
        }
    }
    least
}

#[test]
fn the_recorded_state_is_the_one_described() {
    assert_eq!(STATE.len(), 2536);
    let chain = recorded();
    // the state's digest is the SHA-256 of its snapshot, and the snapshot is the bytes
    assert_eq!(chain.snapshot(), STATE);
    assert_eq!(hex(&chain.state_digest()), STATE_SHA256);
    assert_eq!(chain.particle_count(), 21);
    assert_eq!(drive().len(), 21);
    // h is 1/960 s, the substep the drive was recorded for
    assert_eq!(
        substep(),
        Fix128 {
            hi: 0,
            lo: 19_215_358_410_114_116
        }
    );
    // the head link stands at the wall, links 11 to 15 lie on the floor: within reach of
    // each (half the least radius, 5 mm) and neither deeper than a third of a millimetre
    let (at_wall, link) = least_gap(&chain, |x, _y| f64::from(WALL) - x);
    assert!(
        (17..=19).contains(&link),
        "the wall's nearest link is {link}"
    );
    assert!(
        at_wall.abs() < 3.0e-4,
        "the head is {at_wall:e} m off the wall"
    );
    let (on_floor, link) = least_gap(&chain, |_x, y| y - f64::from(FLOOR));
    assert!(
        (11..=15).contains(&link),
        "the floor's nearest link is {link}"
    );
    assert!(
        on_floor.abs() < 3.0e-4,
        "the middle is {on_floor:e} m off the floor"
    );
}

/// what the field's rounding may leave a sample short by: an `f32` of these coordinates
/// (below 1 m) resolves 6e-8 m, and a sample's value takes three of them
const ROUNDING: f64 = 1.0e-6;

#[test]
#[ignore = "known defect: thick-chain-wall-rows-let-go: a substep of a chain with the bending law is refused (TooStiff, link 7) when samples rest a hair off one wall while others are pressed on another. The step is solved with the rows of the samples that are short or carry a multiplier only; the head link's six samples, 0.5 um off the wall with no multiplier, are moved 0.03 mm into it at a sixteenth of the step, and no part of the step lowers the merit. Measured on this state: the merit rises by 3.4e-3 at 1/16 against a promised slope of -0.11"]
fn a_substep_between_a_floor_and_a_wall_is_taken_with_the_head_at_the_wall() {
    let mut chain = recorded();
    let walls = DistanceSdfQuery::new(|x: f32, y: f32, _z: f32| (y - FLOOR).min(WALL - x));
    chain
        .step_in(substep(), &walls, &drive())
        .expect("a substep between the floor and the wall");
    let (gap, link) = least_gap(&chain, |x, y| {
        (y - f64::from(FLOOR)).min(f64::from(WALL) - x)
    });
    assert!(gap >= -ROUNDING, "link {link} is {gap:e} m into a wall");
    assert_eq!(chain.walls_unsettled(), 0);
}

#[test]
#[ignore = "known defect: thick-chain-wall-rows-let-go: the same state with the wall alone is refused (TooStiff, link 17): the reduction of the floor-and-wall scene to one wall"]
fn a_substep_at_a_wall_alone_is_taken_with_the_head_at_the_wall() {
    let mut chain = recorded();
    let walls = DistanceSdfQuery::new(|x: f32, _y: f32, _z: f32| WALL - x);
    chain
        .step_in(substep(), &walls, &drive())
        .expect("a substep at the wall");
    let (gap, link) = least_gap(&chain, |x, _y| f64::from(WALL) - x);
    assert!(gap >= -ROUNDING, "link {link} is {gap:e} m into the wall");
    assert_eq!(chain.walls_unsettled(), 0);
}
