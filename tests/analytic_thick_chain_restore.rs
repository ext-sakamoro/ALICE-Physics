//! Oracles of [`ThickChain::from_snapshot`]: a chain is the chain its snapshot was taken of.
//!
//! 1. The bytes go round: `from_snapshot(snapshot(c)).snapshot()` is `snapshot(c)` byte for
//!    byte, for chains of each stretch law, each fit, with and without the bending law, with
//!    a fixed particle and a retardation time, as made and after steps (so with velocities).
//! 2. The restored chain steps as the chain it was taken of: a frame in the open and a
//!    substep between walls under a drive end in the same bytes for both. The counts a chain
//!    reads out of its steps start at zero in the restored one and are not read by a step.
//! 3. Bytes that are not a snapshot are refused, each for its own reason: every shorter
//!    length and one byte more, another tag, another version, a number where a law's or a
//!    fit's tag belongs, a particle count the length does not give, a count below two, a
//!    count whose length overflows, a negative inverse mass, a rest length or an area not
//!    above zero, and settings `ThickChain::new` refuses.
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: values are set in f64, never by the code under test"
)]

use alice_physics_core::math::Fix128;
use alice_physics_core::sdf_collider::DistanceSdfQuery;
use alice_physics_core::thick_chain::{
    ThickChain, ThickChainBend, ThickChainConfig, ThickChainError, ThickChainFit,
    ThickChainStretch, P2,
};

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}

const ZERO2: P2 = [Fix128::ZERO, Fix128::ZERO];
/// the bytes before the numbers: tag, version, substeps, iterations, particle count
const HEAD: usize = 24;
/// a number's bytes (`Q64.64`)
const NUMBER: usize = 16;
/// the numbers of the settings, before the bending law's tag
const SETTINGS: usize = 11;

fn frame() -> Fix128 {
    Fix128::from_ratio(1, 60)
}

fn config(stretch: ThickChainStretch, fit: ThickChainFit) -> ThickChainConfig {
    ThickChainConfig {
        substeps: 4,
        iterations: 3,
        gravity: [Fix128::ZERO, fx(-9.81)],
        stretch,
        drag: fx(0.5),
        friction: fx(0.1),
        min_radius: fx(0.002),
        splits: 4,
        relaxation: fx(0.004),
        fit,
        reach: fx(2.0),
    }
}

fn neo() -> ThickChainStretch {
    ThickChainStretch::NeoHookean { shear: fx(1000.0) }
}

fn row(links: usize) -> Vec<P2> {
    (0..=links)
        .map(|i| [Fix128::from_ratio(i as i64, 100), fx(0.05)])
        .collect()
}

fn made(cfg: ThickChainConfig, links: usize) -> ThickChain {
    ThickChain::new(cfg, &row(links), fx(0.02), fx(1000.0)).expect("a chain")
}

/// the chains of the round trip, each named: every stretch law and fit, the bending law,
/// a fixed particle, as made and after frames in the open
fn chains() -> Vec<(&'static str, ThickChain)> {
    let linear = ThickChainStretch::Linear {
        compliance: fx(1.0e-4),
    };
    let mut out = vec![
        (
            "linear as made",
            made(config(linear, ThickChainFit::Disc), 4),
        ),
        (
            "neo-Hookean as made",
            made(config(neo(), ThickChainFit::Disc), 6),
        ),
        (
            "conforming as made",
            made(config(neo(), ThickChainFit::Conforming), 5),
        ),
        (
            "with the bending law as made",
            made(config(neo(), ThickChainFit::Disc), 6)
                .bending(ThickChainBend::Section)
                .expect("the law"),
        ),
    ];
    let mut swung = made(config(linear, ThickChainFit::Disc), 4);
    swung.pin(0);
    let mut bent = made(config(neo(), ThickChainFit::Disc), 6)
        .bending(ThickChainBend::Section)
        .expect("the law");
    bent.pin(0);
    bent.pin(1);
    let mut conforming = made(config(neo(), ThickChainFit::Conforming), 5);
    conforming.pin(5);
    for _ in 0..3 {
        swung.step(frame()).expect("a frame");
        bent.step(frame()).expect("a frame");
        conforming.step(frame()).expect("a frame");
    }
    out.push(("linear, a fixed end, after frames", swung));
    out.push(("the bending law, a clamp, after frames", bent));
    out.push(("conforming, a fixed end, after frames", conforming));
    out
}

#[test]
fn a_snapshot_restores_to_the_same_bytes() {
    let chains = chains();
    assert_eq!(chains.len(), 7, "every chain of the round trip is compared");
    let mut moving = 0;
    for (name, chain) in &chains {
        let bytes = chain.snapshot();
        let back = ThickChain::from_snapshot(&bytes).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert_eq!(back.snapshot(), bytes, "{name}");
        assert_eq!(back.bend(), chain.bend(), "{name}");
        assert_eq!(back.config(), chain.config(), "{name}");
        assert_eq!(back.positions(), chain.positions(), "{name}");
        assert_eq!(back.velocities(), chain.velocities(), "{name}");
        assert_eq!(back.state_digest(), chain.state_digest(), "{name}");
        if chain.velocities().iter().any(|v| *v != ZERO2) {
            moving += 1;
        }
    }
    // the round trip is not only of chains at rest
    assert_eq!(moving, 3, "three of the chains carry velocities");
}

/// a floor at `y = 0.02`, the free side above it
fn floor() -> DistanceSdfQuery<impl Fn(f32, f32, f32) -> f32> {
    DistanceSdfQuery::new(|_x: f32, y: f32, _z: f32| y - 0.02)
}

#[test]
fn a_restored_chain_steps_as_the_chain_it_was_taken_of() {
    let mut compared = 0;
    // a frame in the open
    for (name, chain) in chains() {
        let mut back = ThickChain::from_snapshot(&chain.snapshot()).expect("a snapshot");
        let mut on = chain.clone();
        let (a, b) = (on.step(frame()), back.step(frame()));
        assert_eq!(a, b, "{name}");
        assert_eq!(on.snapshot(), back.snapshot(), "{name}");
        assert_ne!(
            on.snapshot(),
            chain.snapshot(),
            "{name}: the frame moved the chain"
        );
        compared += 1;
    }
    // substeps between walls under a drive: a chain let down onto a floor, with and
    // without the bending law, restored halfway and run on beside the one never stored
    for bend in [ThickChainBend::None, ThickChainBend::Section] {
        let mut on = made(config(neo(), ThickChainFit::Disc), 6)
            .bending(bend)
            .expect("the law");
        on.pin(0);
        let walls = floor();
        let h = Fix128::from_ratio(1, 960);
        let drive: Vec<P2> = (0..7).map(|i| [fx(2.0), fx(-0.5 * f64::from(i))]).collect();
        for _ in 0..48 {
            on.step_in(h, &walls, &drive).expect("a substep");
        }
        let mut back = ThickChain::from_snapshot(&on.snapshot()).expect("a snapshot");
        // the chain never stored has counted its steps; the restored one starts at zero
        assert_eq!(back.substep_retries(), 0);
        assert_eq!(back.walls_unsettled(), 0);
        let before = on.snapshot();
        let mut pressed = false;
        for _ in 0..48 {
            let (a, b) = (
                on.step_in(h, &walls, &drive),
                back.step_in(h, &walls, &drive),
            );
            assert_eq!(a, b, "{bend:?}");
            assert_eq!(on.snapshot(), back.snapshot(), "{bend:?}");
            pressed |= (0..on.link_count()).any(|k| on.wall_force(k) > Fix128::ZERO);
        }
        assert_ne!(
            on.snapshot(),
            before,
            "{bend:?}: the substeps moved the chain"
        );
        assert!(
            pressed,
            "{bend:?}: the floor carried the chain in the compared substeps"
        );
        compared += 1;
    }
    assert_eq!(compared, 9, "every run is compared");
}

fn refused(bytes: &[u8]) -> ThickChainError {
    ThickChain::from_snapshot(bytes).expect_err("not a snapshot")
}

/// `bytes` with the number at `index` (counted from the first setting) put to `value`
fn with_number(bytes: &[u8], index: usize, value: Fix128) -> Vec<u8> {
    let mut out = bytes.to_vec();
    let at = HEAD + index * NUMBER;
    out[at..at + 8].copy_from_slice(&value.hi.to_le_bytes());
    out[at + 8..at + 16].copy_from_slice(&value.lo.to_le_bytes());
    out
}

#[test]
fn bytes_that_are_not_a_snapshot_are_refused() {
    let bad = ThickChainError::Invalid("snapshot");
    let plain = made(config(neo(), ThickChainFit::Disc), 3);
    let bent = plain
        .clone()
        .bending(ThickChainBend::Section)
        .expect("the law");
    let (bytes, law) = (plain.snapshot(), bent.snapshot());
    assert_eq!(bytes.len(), HEAD + (SETTINGS + 4 * 5 + 3 * 2) * NUMBER);
    assert_eq!(law.len(), bytes.len() + NUMBER);
    let mut cases = 0;
    // every shorter length, and one byte more
    for bytes in [&bytes, &law] {
        for cut in 0..bytes.len() {
            assert_eq!(refused(&bytes[..cut]), bad, "cut at {cut}");
            cases += 1;
        }
        let mut longer = bytes.clone();
        longer.push(0);
        assert_eq!(refused(&longer), bad);
        cases += 1;
    }
    assert_eq!(cases, bytes.len() + law.len() + 2);
    // another tag, another version
    let mut other = bytes.clone();
    other[0] ^= 1;
    assert_eq!(refused(&other), bad);
    for version in [0u32, 3, u32::MAX] {
        let mut other = bytes.clone();
        other[4..8].copy_from_slice(&version.to_le_bytes());
        assert_eq!(refused(&other), bad, "version {version}");
    }
    // the version of a chain with the law on bytes without its tag, and the other way
    let mut other = bytes.clone();
    other[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(refused(&other), bad);
    let mut other = law.clone();
    other[4..8].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(refused(&other), bad);
    // a particle count the length does not give, below two, and one whose length overflows
    for count in [0u64, 1, 3, 5, u64::MAX, u64::MAX / 16] {
        let mut other = bytes.clone();
        other[16..24].copy_from_slice(&count.to_le_bytes());
        assert_eq!(refused(&other), bad, "count {count}");
    }
    let one = HEAD + (SETTINGS + 5) * NUMBER;
    let mut single = bytes[..one].to_vec();
    single[16..24].copy_from_slice(&1u64.to_le_bytes());
    assert_eq!(refused(&single), bad, "one particle, its own length");
    // a number where a tag belongs: the stretch law (2), the splits (7), the fit (9), and
    // the bending law's tag (11)
    let two = Fix128::from_int(2);
    let half = Fix128::ONE.half();
    for (index, value) in [
        (2, two),
        (2, half),
        (7, half),
        (7, -Fix128::ONE),
        (9, two),
        (9, half),
    ] {
        assert_eq!(
            refused(&with_number(&bytes, index, value)),
            bad,
            "number {index}"
        );
    }
    for value in [Fix128::ZERO, two, half] {
        assert_eq!(refused(&with_number(&law, SETTINGS, value)), bad);
    }
    // settings a chain cannot be made with are refused as `new` refuses them
    for (index, value, what) in [
        (3, Fix128::ZERO, "shear"),
        (4, -Fix128::ONE, "drag"),
        (5, -Fix128::ONE, "friction"),
        (6, Fix128::ZERO, "min_radius"),
        (7, Fix128::from_int(17), "splits"),
        (8, -Fix128::ONE, "relaxation"),
    ] {
        assert_eq!(
            refused(&with_number(&bytes, index, value)),
            ThickChainError::Invalid(what),
            "{what}"
        );
    }
    let mut none = bytes.clone();
    none[8..12].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(refused(&none), ThickChainError::Invalid("substeps"));
    let mut none = bytes.clone();
    none[12..16].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(refused(&none), ThickChainError::Invalid("iterations"));
    // the conforming fit on linear links, and with the bending law
    let linear = with_number(&with_number(&bytes, 2, Fix128::ZERO), 9, Fix128::ONE);
    assert_eq!(refused(&linear), ThickChainError::Invalid("fit"));
    assert_eq!(
        refused(&with_number(&law, 9, Fix128::ONE)),
        ThickChainError::Invalid("bend with the conforming fit")
    );
    // a negative inverse mass (the fifth number of a particle), a rest length and an area
    // not above zero (the two numbers of a link)
    let particle = SETTINGS;
    assert_eq!(
        refused(&with_number(&bytes, particle + 4, -Fix128::ONE)),
        bad
    );
    let link = SETTINGS + 4 * 5;
    for value in [Fix128::ZERO, -Fix128::ONE] {
        assert_eq!(refused(&with_number(&bytes, link, value)), bad);
        assert_eq!(refused(&with_number(&bytes, link + 1, value)), bad);
    }
    // a fixed particle (inverse mass 0) is a snapshot
    let fixed = with_number(&bytes, particle + 4, Fix128::ZERO);
    assert_eq!(
        ThickChain::from_snapshot(&fixed)
            .expect("a fixed particle")
            .snapshot(),
        fixed
    );
    // with the law, two particles in one place are refused as the law refuses them
    let p0 = SETTINGS + 1;
    let mut folded = law.clone();
    let (a, b) = (HEAD + p0 * NUMBER, HEAD + (p0 + 5) * NUMBER);
    let first: Vec<u8> = folded[a..a + 2 * NUMBER].to_vec();
    folded[b..b + 2 * NUMBER].copy_from_slice(&first);
    assert_eq!(refused(&folded), ThickChainError::Degenerate { link: 0 });
}
