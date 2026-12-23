//! Limits on a layered touch playback: a shake faster than the rate is found (its reversals counted against the
//! closed-form count of a triangle wave) and weakened until it passes; a pull beyond the distance is weakened; a safe
//! log passes unchanged; weakening changes only the top layer (a lower layer beyond the limits cannot be fixed, and
//! a lower layer on the same body within one second stays at full strength in what passes); a jitter under the
//! swing is not a reversal; limits out of range are refused.
//!
//! Author: Moroya Sakamoto

#![allow(
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    reason = "step counts and body indices here are small (under 400), so the casts are exact"
)]

use std::fmt::Write as _;

use alice_physics_core::cloth::Cloth;
use alice_physics_core::input_log::InputLog;
use alice_physics_core::touch::{Hand, Touch};
use alice_physics_core::touch_layers::{
    history_digest, replay, replay_with, LayerError, LayeredPlayback, PlaybackConfig, TouchBodies,
};
use alice_physics_core::touch_limits::{
    check, within_limits, LimitCounter, TouchLimits, Violation,
};
use alice_physics_core::{Fix128, Vec3Fix};

const STEPS: u64 = 300;
const RATE: u64 = 60;

fn rest_centre(i: usize) -> Vec3Fix {
    Vec3Fix::new(
        Fix128::from_ratio(6 * i as i64, 5) + Fix128::from_ratio(1, 2),
        Fix128::ZERO,
        Fix128::from_ratio(1, 2),
    )
}

/// `n` soft sheets as in `tests/analytic_touch_layers.rs`: 5 × 5 particles of 10 g, tether period 0.5 s, ζ 0.42
fn sheets(n: usize) -> Vec<Cloth> {
    let mass = Fix128::from_ratio(1, 100);
    let omega = Fix128::from_ratio(12_566, 1000);
    let stiffness = mass * omega * omega;
    let damping = Fix128::from_ratio(84, 100) * mass * omega;
    let half = Fix128::from_ratio(1, 2);
    (0..n)
        .map(|i| {
            let origin = rest_centre(i) - Vec3Fix::new(half, Fix128::ZERO, half);
            let mut c = Cloth::new_grid(origin, Fix128::ONE, Fix128::ONE, 5, 5, mass);
            c.config.gravity = Vec3Fix::ZERO;
            c.config.damping = Fix128::ONE;
            c.config.iterations = 4;
            c.config.substeps = 1;
            c.set_rest_tether(stiffness, damping);
            c
        })
        .collect()
}

fn hand() -> Hand {
    Hand::new(Fix128::from_ratio(4, 10))
}

fn config() -> PlaybackConfig {
    PlaybackConfig::new(
        STEPS,
        Fix128::from_ratio(1, 60),
        5,
        Fix128::from_ratio(1, 65_536),
    )
    .expect("config")
}

/// At most 6 reversals a second (3 Hz), 0.6 m from rest, swings under 1/32 m not counted
fn limits() -> TouchLimits {
    TouchLimits::new(
        6,
        Fix128::from_ratio(6, 10),
        Fix128::from_ratio(1, 32),
        RATE,
    )
    .expect("limits")
}

fn at(g: usize, dx: i64, dz: i64) -> Vec3Fix {
    rest_centre(g)
        + Vec3Fix::new(
            Fix128::from_ratio(dx, 100),
            Fix128::ZERO,
            Fix128::from_ratio(dz, 100),
        )
}

/// A grab of body `g` at `at(g, dx, dz)` whose nearest particle on the sheet at rest is nearer than any other by at
/// least [`GRAB_MARGIN`] in squared distance: at a tie or a near tie the last ulp of the distances picks the particle
/// (the arithmetic decides, not the scene; a change of rounding moved one scene's grab to the opposite corner), so
/// every scene grabs through here and such a point fails when the scene is built
/// The smallest lead in squared distance (m²) the nearest particle must have over the next for a scene grab
/// (2⁻¹⁶ m², far above any rounding of the distances and far below the grid's own spacing of 1/16 m²)
const GRAB_MARGIN: Fix128 = Fix128::from_raw(0, 1 << 48);

fn grab_at(g: usize, dx: i64, dz: i64) -> Touch {
    let touch = Touch::grab(u32::try_from(g).expect("body index"), at(g, dx, dz));
    let Touch::Grab { at: point, .. } = touch else {
        unreachable!("Touch::grab builds a grab")
    };
    let sheet = &sheets(g + 1)[g];
    let d2: Vec<Fix128> = sheet
        .positions
        .iter()
        .map(|p| {
            let d = *p - point;
            d.dot(d)
        })
        .collect();
    let mut sorted = d2.clone();
    sorted.sort();
    let gap = sorted[1] - sorted[0];
    assert!(
        gap >= GRAB_MARGIN,
        "grab of body {g} at ({dx}, {dz}) cm has no clear nearest particle (the two nearest differ by {gap:?})"
    );
    touch
}

/// A triangle-wave shake of body `g` along x from `from` to `to` (released there unless `to` is the last step, so
/// that no spring back after a release adds a turn): `period` steps a cycle (even, the same number of steps each way),
/// between `−amp/2` and `+amp/2` hundredths of a metre around the grab point
fn shake(g: u32, from: u64, to: u64, period: u64, amp: i64) -> InputLog<Touch> {
    let mut l = InputLog::new();
    let gi = g as usize;
    l.record(from, grab_at(gi, 0, 0)).expect("in order");
    let p = period as i64;
    for s in from + 1..to {
        let ph = ((s - from) % period) as i64;
        let tri = if ph < p / 2 { ph } else { p - ph };
        l.record(s, Touch::drag(at(gi, amp * 2 * tri / p - amp / 2, 0)))
            .expect("in order");
    }
    if to < STEPS {
        l.record(to, Touch::Release).expect("in order");
    }
    l
}

/// `l` with every drag brought toward its span's grab point by `scale` (written here from the rule, not taken from
/// the module)
fn scaled(l: &InputLog<Touch>, scale: Fix128) -> InputLog<Touch> {
    let mut out = InputLog::new();
    let mut a = Vec3Fix::ZERO;
    for (s, t) in l.entries() {
        let t = match *t {
            Touch::Grab { at, .. } => {
                a = at;
                *t
            }
            Touch::Drag { to } => Touch::drag(a + (to - a) * scale),
            Touch::Release => *t,
        };
        out.record(*s, t).expect("in order");
    }
    out
}

const LADDER: [(i64, i64); 7] = [(3, 4), (1, 2), (3, 8), (1, 4), (1, 8), (1, 16), (1, 32)];

/// The rung of `scale` on the ladder, and the scale of the rung before it (1 for the first)
fn rung(scale: Fix128) -> (usize, Fix128) {
    let k = LADDER
        .iter()
        .position(|&(a, b)| Fix128::from_ratio(a, b) == scale)
        .expect("a rung of the ladder");
    let before = if k == 0 {
        Fix128::ONE
    } else {
        Fix128::from_ratio(LADDER[k - 1].0, LADDER[k - 1].1)
    };
    (k, before)
}

/// Body `g` grabbed `ax` hundredths from its centre at `from`, pulled to `bx` with a smoothstep by `hold`, let go at
/// `release`
fn pull(g: u32, from: u64, hold: u64, release: u64, ax: i64, bx: i64) -> InputLog<Touch> {
    let mut out = InputLog::new();
    let gi = g as usize;
    out.record(from, grab_at(gi, ax, 0)).expect("in order");
    let n = (hold - from) as i64;
    for s in from + 1..=hold {
        let k = (s - from) as i64;
        let eased = k * k * (3 * n - 2 * k) * 100 / (n * n * n);
        out.record(s, Touch::drag(at(gi, ax + (bx - ax) * eased / 100, 0)))
            .expect("in order");
    }
    out.record(release, Touch::Release).expect("in order");
    out
}

/// A shake of 3.75 Hz over the whole playback (16 steps a cycle: a turn every 8 steps, so 8 turns lie within any 60
/// steps and 9 never do) is reported with 8 reversals, weakened at the first rung of the ladder that passes (the rung
/// before it does not), and what is sent replays the same twice
#[test]
fn a_shake_faster_than_the_limit_is_found_and_weakened_until_it_passes() {
    let cs = sheets(6);
    let top = shake(1, 0, STEPS, 16, 36);
    let found = check(
        &cs,
        &hand(),
        std::slice::from_ref(&top),
        config(),
        &limits(),
    )
    .expect("check");
    assert_eq!(
        found,
        vec![Violation::TooFast {
            body: 1,
            reversals: 8
        }]
    );
    let (sent, scale) = within_limits(
        &cs,
        &hand(),
        std::slice::from_ref(&top),
        config(),
        &limits(),
    )
    .expect("check")
    .expect("weakened");
    assert_eq!(
        sent,
        scaled(&top, scale),
        "the drags were not scaled toward their grab point"
    );
    assert!(check(
        &cs,
        &hand(),
        std::slice::from_ref(&sent),
        config(),
        &limits()
    )
    .expect("check")
    .is_empty());
    let (_, before) = rung(scale);
    assert!(scale < Fix128::ONE);
    assert!(
        !check(&cs, &hand(), &[scaled(&top, before)], config(), &limits())
            .expect("check")
            .is_empty(),
        "the rung before {scale:?} passes too"
    );
    let a = replay(&cs, &hand(), std::slice::from_ref(&sent), config()).expect("replay");
    let b = replay(&cs, &hand(), std::slice::from_ref(&sent), config()).expect("replay");
    assert_eq!(a.history, b.history);
}

/// A pull to 1.2 m (twice the bound) is reported and weakened until it passes
#[test]
fn a_pull_beyond_the_distance_is_weakened_until_it_passes() {
    let cs = sheets(6);
    let top = pull(3, 0, 60, 60, 0, 120);
    let found = check(
        &cs,
        &hand(),
        std::slice::from_ref(&top),
        config(),
        &limits(),
    )
    .expect("check");
    assert_eq!(found, vec![Violation::TooFar { body: 3 }]);
    let (sent, scale) = within_limits(
        &cs,
        &hand(),
        std::slice::from_ref(&top),
        config(),
        &limits(),
    )
    .expect("check")
    .expect("weakened");
    assert!(scale < Fix128::ONE);
    assert_eq!(sent, scaled(&top, scale));
    assert!(check(&cs, &hand(), &[sent], config(), &limits())
        .expect("check")
        .is_empty());
    let (_, before) = rung(scale);
    assert!(
        !check(&cs, &hand(), &[scaled(&top, before)], config(), &limits())
            .expect("check")
            .is_empty()
    );
}

/// A gentle pull (0.25 m once) passes as it is, at scale 1
#[test]
fn a_safe_log_passes_unchanged_at_scale_one() {
    let cs = sheets(6);
    let top = pull(2, 0, 60, 60, 0, 25);
    assert!(check(
        &cs,
        &hand(),
        std::slice::from_ref(&top),
        config(),
        &limits()
    )
    .expect("check")
    .is_empty());
    assert_eq!(
        within_limits(
            &cs,
            &hand(),
            std::slice::from_ref(&top),
            config(),
            &limits()
        ),
        Ok(Some((top, Fix128::ONE)))
    );
}

/// A lower layer beyond the limits on its own (a 4 Hz shake): weakening the top layer cannot fix it
#[test]
fn a_lower_layer_beyond_the_limits_cannot_be_fixed_by_weakening_the_top() {
    let cs = sheets(3);
    let lower = shake(0, 0, 120, 15, 36);
    let top = pull(1, 150, 151, 151, 0, 1);
    assert!(!check(
        &cs,
        &hand(),
        &[lower.clone(), top.clone()],
        config(),
        &limits()
    )
    .expect("check")
    .is_empty());
    assert_eq!(
        within_limits(&cs, &hand(), &[lower, top], config(), &limits()),
        Ok(None)
    );
}

/// A lower layer pulls body 0 to 0.55 m (within the bound alone) and lets go at step 60; the top layer takes the
/// body at step 62 while it is still out and pulls it farther. Only the top layer is weakened: the scale returned
/// passes with the lower layer at full strength (1/2 here), and the larger scale at which weakening both layers
/// would pass (3/4) does not pass with the lower layer at full strength
#[test]
fn weakening_leaves_a_lower_layer_on_the_same_body_at_full_strength() {
    let cs = sheets(1);
    let lower = pull(0, 0, 30, 60, 0, 55);
    let top = pull(0, 62, 82, 102, 50, 80);
    assert!(check(
        &cs,
        &hand(),
        &[lower.clone(), InputLog::new()],
        config(),
        &limits()
    )
    .expect("check")
    .is_empty());
    assert!(!check(
        &cs,
        &hand(),
        &[lower.clone(), top.clone()],
        config(),
        &limits()
    )
    .expect("check")
    .is_empty());
    let (sent, scale) = within_limits(
        &cs,
        &hand(),
        &[lower.clone(), top.clone()],
        config(),
        &limits(),
    )
    .expect("check")
    .expect("weakened");
    assert_eq!(scale, Fix128::from_ratio(1, 2));
    assert!(
        check(&cs, &hand(), &[lower.clone(), sent], config(), &limits())
            .expect("check")
            .is_empty()
    );
    // what weakening both would accept: 3/4 on both passes, 3/4 on the top alone does not
    let three_quarters = Fix128::from_ratio(3, 4);
    let weak = |l: &InputLog<Touch>| scaled(l, three_quarters);
    assert!(check(
        &cs,
        &hand(),
        &[weak(&lower), weak(&top)],
        config(),
        &limits()
    )
    .expect("check")
    .is_empty());
    assert!(
        !check(&cs, &hand(), &[lower, weak(&top)], config(), &limits())
            .expect("check")
            .is_empty()
    );
}

/// A shake of 8 Hz whose centre swings stay under the swing threshold is no reversal at all; the same shake counted
/// with no threshold is far over the rate
#[test]
fn a_jitter_under_the_swing_is_not_a_reversal() {
    let cs = sheets(2);
    let jitter = shake(1, 0, STEPS, 8, 2);
    assert!(check(
        &cs,
        &hand(),
        std::slice::from_ref(&jitter),
        config(),
        &limits()
    )
    .expect("check")
    .is_empty());
    let no_threshold =
        TouchLimits::new(6, Fix128::from_ratio(6, 10), Fix128::ZERO, RATE).expect("limits");
    let found = check(&cs, &hand(), &[jitter], config(), &no_threshold).expect("check");
    assert!(
        matches!(found.as_slice(), [Violation::TooFast { body: 1, reversals }] if *reversals > 6),
        "{found:?}"
    );
}

/// A shake of 26 steps a cycle over the whole playback: a turn of the drag every 13 steps, so 5 turns lie within
/// any 60 steps (a span of 52) and 6 never do (65), with 8 steps of room either way for the body's turns to lag the
/// drag's. At a limit of 5 it passes; at 4 it is reported with 5; counted in windows of 120 steps it has 10 (a span
/// of 117) and never 11 (130)
#[test]
fn reversals_are_counted_in_any_one_second_window() {
    let cs = sheets(2);
    let top = shake(1, 0, STEPS, 26, 36);
    let at_most = |n: usize, window: u64| {
        TouchLimits::new(
            n,
            Fix128::from_ratio(6, 10),
            Fix128::from_ratio(1, 32),
            window,
        )
        .expect("limits")
    };
    let run = |l: &TouchLimits| {
        check(&cs, &hand(), std::slice::from_ref(&top), config(), l).expect("check")
    };
    assert!(run(&at_most(5, RATE)).is_empty());
    assert_eq!(
        run(&at_most(4, RATE)),
        vec![Violation::TooFast {
            body: 1,
            reversals: 5
        }]
    );
    assert_eq!(
        run(&at_most(9, 2 * RATE)),
        vec![Violation::TooFast {
            body: 1,
            reversals: 10
        }]
    );
}

/// Limits out of range are refused; a playback with no bodies or no touches has nothing to report
#[test]
fn limits_out_of_range_are_refused() {
    let d = Fix128::from_ratio(6, 10);
    let s = Fix128::from_ratio(1, 32);
    assert_eq!(TouchLimits::new(6, d, s, 0), Err(LayerError::BadLimits));
    assert_eq!(TouchLimits::new(6, -d, s, RATE), Err(LayerError::BadLimits));
    assert_eq!(TouchLimits::new(6, d, -s, RATE), Err(LayerError::BadLimits));
    assert!(TouchLimits::new(0, Fix128::ZERO, Fix128::ZERO, 1).is_ok());
    assert_eq!(
        check(&[], &hand(), &[], config(), &limits()),
        Ok(Vec::new())
    );
    assert_eq!(
        within_limits(&sheets(2), &hand(), &[], config(), &limits()),
        Ok(Some((InputLog::new(), Fix128::ONE)))
    );
}

/// The limits read off a whole playback at once: the centres of the active bodies at every step are kept, and the
/// reversals of each axis are listed before any window is looked at. Written before the step-by-step counter existed
/// (it was `check`); kept here as the reference the counter is held against
mod reference {
    use super::*;

    /// The bodies that moved in a step, with their centres
    pub type Frame = Vec<(usize, Vec3Fix)>;

    pub fn frames(cs: &[Cloth], layers: &[InputLog<Touch>]) -> Vec<Frame> {
        let mut out = Vec::new();
        replay_with(cs, &hand(), layers, config(), |_, bodies| {
            out.push(
                bodies
                    .active()
                    .iter()
                    .map(|&b| (b, bodies.centre(b).expect("a body")))
                    .collect(),
            );
        })
        .expect("replay");
        out
    }

    fn mean(points: &[Vec3Fix]) -> Vec3Fix {
        let sum = points.iter().fold(Vec3Fix::ZERO, |a, p| a + *p);
        let n = Fix128::from_int(points.len() as i64);
        Vec3Fix::new(sum.x / n, sum.y / n, sum.z / n)
    }

    fn turns(rest: Fix128, path: &[(u64, Fix128)], min_swing: Fix128) -> Vec<u64> {
        let (mut extreme, mut rising, mut out) = (rest, None, Vec::new());
        for &(step, x) in path {
            match rising {
                None => {
                    if (x - extreme).abs() >= min_swing && x != extreme {
                        rising = Some(x > extreme);
                        extreme = x;
                    }
                }
                Some(true) if x > extreme => extreme = x,
                Some(false) if x < extreme => extreme = x,
                Some(up) => {
                    if (extreme - x).abs() >= min_swing && x != extreme {
                        out.push(step);
                        rising = Some(!up);
                        extreme = x;
                    }
                }
            }
        }
        out
    }

    /// What the first `steps` frames did beyond `most` reversals in `window` steps, `reach` m and swings of `swing` m
    pub fn violations(
        cs: &[Cloth],
        frames: &[Frame],
        (most, reach, swing, window): (usize, Fix128, Fix128, u64),
    ) -> Vec<Violation> {
        let mut out = Vec::new();
        for (body, c) in cs.iter().enumerate() {
            let rest = mean(c.rest_positions());
            let path: Vec<(u64, Vec3Fix)> = frames
                .iter()
                .enumerate()
                .filter_map(|(s, f)| Some((s as u64, f.iter().find(|(b, _)| *b == body)?.1)))
                .collect();
            let axis = |of: fn(Vec3Fix) -> Fix128| {
                let on: Vec<_> = path.iter().map(|&(s, p)| (s, of(p))).collect();
                let turns = turns(of(rest), &on, swing);
                turns
                    .iter()
                    .map(|&a| turns.iter().filter(|&&s| s >= a && s < a + window).count())
                    .max()
                    .unwrap_or(0)
            };
            let reversals = axis(|p| p.x).max(axis(|p| p.y)).max(axis(|p| p.z));
            if reversals > most {
                out.push(Violation::TooFast { body, reversals });
            }
            if path
                .iter()
                .any(|&(_, p)| (p - rest).dot(p - rest) > reach * reach)
            {
                out.push(Violation::TooFar { body });
            }
        }
        out
    }
}

/// The largest distance from rest a body's centre reaches in `frames`, squared
fn farthest(cs: &[Cloth], frames: &[reference::Frame]) -> Fix128 {
    let rest = |b: usize| -> Vec3Fix {
        let r = cs[b].rest_positions();
        let sum = r.iter().fold(Vec3Fix::ZERO, |a, p| a + *p);
        let n = Fix128::from_int(r.len() as i64);
        Vec3Fix::new(sum.x / n, sum.y / n, sum.z / n)
    };
    frames
        .iter()
        .flatten()
        .map(|&(b, c)| (c - rest(b)).dot(c - rest(b)))
        .max()
        .expect("a body moved")
}

/// The playbacks the counter and the digests are compared on: nothing touched, shakes and pulls on either side of
/// the limits, two layers on two bodies and on one
fn scenes() -> Vec<(&'static str, Vec<InputLog<Touch>>)> {
    vec![
        ("no touch", vec![InputLog::new()]),
        ("a shake", vec![shake(1, 0, STEPS, 16, 36)]),
        ("a slower shake", vec![shake(1, 0, STEPS, 26, 36)]),
        ("a jitter", vec![shake(1, 0, STEPS, 8, 2)]),
        ("a shake let go", vec![shake(2, 10, 150, 12, 60)]),
        ("a far pull", vec![pull(1, 0, 60, 90, 0, 120)]),
        ("a short pull", vec![pull(0, 5, 20, 40, 10, 40)]),
        (
            "two layers",
            vec![shake(3, 0, 200, 14, 40), pull(1, 20, 60, 120, 0, 90)],
        ),
        (
            "two layers on one body",
            vec![shake(1, 0, 100, 20, 40), shake(1, 120, 260, 14, 30)],
        ),
    ]
}

/// What the playback of each scene is identified by, recorded from the build before the step without a digest was
/// split off: that split moves no bit of it. Every digest handed out step by step is the state's own, and the frames
/// and the history are made of exactly these
#[test]
fn the_digests_of_every_scene_are_the_recorded_ones() {
    let cs = sheets(6);
    let recorded: &[(&str, &str)] = &[
        (
            "no touch",
            "93ae7a8c55be7f20afc1df6f373c512c768c77c99be84238ad3453b5bb67d906",
        ),
        (
            "a shake",
            "d7f1b3eea728c001dce55eb2cf9c03f8b8cb23ed84edd5ce26dbcf4101a87fe9",
        ),
        (
            "a slower shake",
            "36c380973c0d905ef1fbe28980cdda6d8706df96261531523d15e37d7202b450",
        ),
        (
            "a jitter",
            "473b7913c6dd05a91532db7df85ca72444354af6863a0106ae2f836585126015",
        ),
        (
            "a shake let go",
            "8e6e1fcbdecc6cca0a45852a9b425608afddae1145cf641470905fdf5def0417",
        ),
        (
            "a far pull",
            "ec56d8a5ebb51d64b73161608afc0fb7411cff27b14e090e0ee40c4a2c3886e8",
        ),
        (
            "a short pull",
            "6a0b747e62d4907499128d8ee3a3d0f011cf7edc78cd5f7bb22a7f1191cebddb",
        ),
        (
            "two layers",
            "6b83868ad44ed8c6c00e174b0be877c67f40d9459daf3751344c15e53cbe78e1",
        ),
        (
            "two layers on one body",
            "7eba89980fd23b8d69fb72e19dab43f7ad47d356b910088438c86dacb5679487",
        ),
    ];
    let scenes = scenes();
    let mut found = Vec::new();
    let mut steps = 0;
    for (name, layers) in &scenes {
        let (top, lower) = layers.split_last().expect("a layer");
        let mut p =
            LayeredPlayback::new(cs.clone(), &hand(), lower.to_vec(), config()).expect("playback");
        let mut touches = top.entries().iter().peekable();
        let mut frames = Vec::new();
        while p.step_now() < STEPS {
            while let Some((_, t)) = touches.next_if(|(s, _)| *s == p.step_now()) {
                p.touch(t).expect("a touch in time");
            }
            let d = p.advance().expect("a step in time");
            assert_eq!(d, p.bodies().digest(), "{name} step {}", p.step_now());
            frames.push(d);
            steps += 1;
        }
        assert_eq!(p.advance(), Err(LayerError::TooLong));
        let (rec, _) = p.finish();
        assert_eq!(rec.frames, frames, "{name}");
        assert_eq!(rec.history, history_digest(&frames), "{name}");
        let again = replay(&cs, &hand(), layers, config()).expect("replay");
        assert_eq!((again.frames, again.history), (rec.frames, rec.history));
        let hex = rec.history.iter().fold(String::new(), |mut h, b| {
            let _ = write!(h, "{b:02x}");
            h
        });
        println!("scene digest {name}: {hex}");
        found.push((*name, hex));
    }
    assert_eq!(steps, scenes.len() as u64 * STEPS);
    let found: Vec<(&str, &str)> = found.iter().map(|(n, h)| (*n, h.as_str())).collect();
    assert_eq!(found, recorded);
}

/// A playback that cannot be run is refused by `check` as it is by `replay`: a grab of a body that does not exist, a
/// touch at or after the last step, a body without a rest shape, a hand that already holds
#[test]
fn check_refuses_what_replay_refuses() {
    let cs = sheets(2);
    let with = |step: u64, touch: Touch| {
        let mut l = InputLog::new();
        l.record(step, touch).expect("in order");
        l
    };
    let mut shapeless = sheets(2);
    shapeless[1].positions.pop();
    let mut holding = hand();
    assert!(holding.apply(&mut sheets(2), &grab_at(0, 0, 0)));
    let none = InputLog::new;
    let cases: Vec<(&[Cloth], Hand, InputLog<Touch>, LayerError)> = vec![
        (
            &cs,
            hand(),
            with(0, Touch::grab(2, Vec3Fix::ZERO)),
            LayerError::NoSuchBody,
        ),
        (
            &cs,
            hand(),
            with(STEPS, Touch::Release),
            LayerError::TooLong,
        ),
        (&shapeless, hand(), none(), LayerError::NoRestShape(1)),
        (&cs, holding, none(), LayerError::HandHolds),
    ];
    for (bodies, hand, top, why) in cases {
        let layers = [top];
        assert_eq!(
            replay(bodies, &hand, &layers, config()).map(|_| ()),
            Err(why)
        );
        assert_eq!(check(bodies, &hand, &layers, config(), &limits()), Err(why));
    }
}

/// On every scene and every set of limits, the counter's answer after each step, and `check`'s at the end, are the
/// reference's bit for bit. The limits of each scene include the reversals it really makes and one fewer, and a reach
/// just above and just below the farthest a centre goes, so both sides of each limit are compared; the test fails if
/// either side is missing or nothing was compared
#[test]
fn the_counter_agrees_with_the_whole_playback_reference_at_every_step() {
    let cs = sheets(6);
    let scenes = scenes();
    let ulp = Fix128::from_raw(0, 1);
    let (mut compared, mut within, mut fast, mut far) = (0, 0, 0, 0);
    for (name, layers) in &scenes {
        let frames = reference::frames(&cs, layers);
        assert_eq!(frames.len() as u64, STEPS, "{name}");
        let most_turns = |swing: Fix128, window: u64| {
            let at_none = (0, Fix128::from_int(100), swing, window);
            reference::violations(&cs, &frames, at_none)
                .iter()
                .map(|v| match v {
                    Violation::TooFast { reversals, .. } => *reversals,
                    Violation::TooFar { .. } => 0,
                })
                .max()
                .unwrap_or(0)
        };
        let reach = if frames.iter().all(Vec::is_empty) {
            Fix128::ONE
        } else {
            farthest(&cs, &frames).sqrt()
        };
        // the root is rounded, so the two reaches stand 2^-30 m apart from it
        let step = Fix128::from_raw(0, 1 << 34);
        let mut sets = vec![(
            6,
            Fix128::from_ratio(6, 10),
            Fix128::from_ratio(1, 32),
            RATE,
        )];
        for swing in [Fix128::ZERO, ulp, Fix128::from_ratio(1, 32)] {
            for window in [1, 7, RATE, 2 * RATE] {
                let n = most_turns(swing, window);
                sets.push((n, reach + step, swing, window));
                sets.push((n.saturating_sub(1), reach - step, swing, window));
            }
        }
        for set in sets {
            let (most, reach, swing, window) = set;
            let limits = TouchLimits::new(most, reach, swing, window).expect("limits");
            let whole = reference::violations(&cs, &frames, set);
            assert_eq!(
                check(&cs, &hand(), layers, config(), &limits),
                Ok(whole.clone()),
                "{name} {set:?}"
            );
            let mut counter = LimitCounter::new(&cs, limits);
            assert!(counter.is_within() && counter.violations().is_empty());
            let mut seen = 0;
            replay_with(&cs, &hand(), layers, config(), |_, bodies| {
                seen += 1;
                let still = counter.observe(bodies).expect("the same bodies");
                let so_far = reference::violations(&cs, &frames[..seen], set);
                assert_eq!(counter.violations(), so_far, "{name} {set:?} step {seen}");
                assert_eq!(still, so_far.is_empty(), "{name} {set:?} step {seen}");
                assert_eq!(still, counter.is_within());
                compared += 1;
            })
            .expect("replay");
            assert_eq!(counter.violations(), whole);
            within += usize::from(whole.is_empty());
            for v in whole {
                match v {
                    Violation::TooFast { .. } => fast += 1,
                    Violation::TooFar { .. } => far += 1,
                }
            }
        }
    }
    println!("{compared} steps compared; {within} runs within, {fast} too fast, {far} too far");
    assert!(compared > 0 && within > 0 && fast > 0 && far > 0);
}

/// Bodies that are not the ones the counter was made for are refused, and nothing of them is counted
#[test]
fn a_counter_refuses_another_number_of_bodies() {
    let three = TouchBodies::new(sheets(3), &hand(), 1, config()).expect("bodies");
    let mut counter = LimitCounter::new(&sheets(2), limits());
    assert_eq!(counter.observe(&three), Err(LayerError::NoSuchBody));
    assert!(counter.is_within() && counter.violations().is_empty());
    let mut none = LimitCounter::new(&[], limits());
    let empty = TouchBodies::new(Vec::new(), &hand(), 1, config()).expect("bodies");
    assert_eq!(none.observe(&empty), Ok(true));
}

/// Every grab in this file's scenes goes through [`grab_at`] (so its point is checked for a unique nearest
/// particle): the only other grabs are of a body that does not exist. Fails when no `grab_at` call is found
#[test]
fn every_scene_grab_goes_through_the_unique_nearest_check() {
    let src = include_str!("analytic_touch_limits.rs");
    let needle = concat!("Touch", "::grab(");
    let calls = src.matches("grab_at(").count() - 1; // the definition
    let raw: Vec<&str> = src
        .lines()
        .filter(|l| {
            l.contains(needle) && !l.contains("fn grab_at") && !l.trim_start().starts_with("//")
        })
        .collect();
    let unchecked: Vec<&&str> = raw
        .iter()
        .filter(|l| !l.contains("Vec3Fix::ZERO") && !l.contains("let touch = Touch::grab"))
        .collect();
    assert!(calls > 0, "no scene grab was checked");
    assert!(
        unchecked.is_empty(),
        "grabs that skip the check: {unchecked:?}"
    );
}
