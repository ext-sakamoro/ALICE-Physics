//! Oracles for the step of `split_block`: a ball that falls into the block, substep by substep.
//!
//! | what | expected from |
//! |---|---|
//! | places, speeds, tip and everything booked, in 75 scenes | a separate program of the same step in double precision, `tests/data/split_fall.tsv`, written before this step was compiled |
//! | balls that slide along the width, in 60 scenes | the same program, `tests/data/split_fall_shut.tsv` |
//! | in which substep friction closes and opens again on the way, in 307 drops | a scan of 241 places a part in a separate program, `tests/data/split_fall_closed.tsv` |
//! | the books | motion, height, what the arms hold and all that was booked, added up here |
//! | a ball that turns in the air at `-g h / 2` | the way of a free ball, `h (v + g h)` |
//! | the longest substep | 1/240 s, compared exactly |
#![cfg(feature = "std")]
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: f64 figures of a separate program and a free ball's way"
)]

use alice_physics_core::math::Fix128;
use alice_physics_core::split_block::{
    SplitArms, SplitBall, SplitBlock, SplitBlockConfig, SplitBlockError, SplitFall, SplitPlace,
};

/// The reference. A line that starts with `@` is a scene: name, substeps a frame, friction, `R`,
/// `w0`, `H`, `B`, `d`, cut, height, `E`, toughness, mass, how it starts, then depth, speed down,
/// across, speed across, speed along, and the pushes as `substep:speed`, and the place along the width. The lines below it are
/// rows: substeps done, where the ball is, and the twelve figures of [`figures`].
const REFERENCE: &str = include_str!("data/split_fall.tsv");

/// The most a figure may be off (m, m/s, J). The separate program's figures move by at most 7.5e-12
/// when its inputs move by a 1e-13 part, which is more than the last place of either number format.
const NEAR: f64 = 1.0e-10;

fn fix(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

/// A block and a ball of `friction, R, w0, H, B, d, cut, height, E, toughness, mass`.
fn arms(of: &[f64]) -> Result<SplitArms, SplitBlockError> {
    let [friction, radius, notch, arm, width, notch_depth, cut, height, stiffness, toughness, mass] =
        *of
    else {
        panic!("a block has eleven numbers, not {}", of.len());
    };
    SplitBlock::new(&SplitBlockConfig {
        arm: fix(arm),
        width: fix(width),
        height: fix(height),
        notch: fix(notch),
        notch_depth: fix(notch_depth),
        cut: fix(cut),
        stiffness: fix(stiffness),
        toughness: fix(toughness),
        density: fix(1190.0),
        // the step doesn't read it
        strength: fix(1.0e12),
        friction: fix(friction),
    })?
    .with_ball(fix(mass), fix(radius))
}

/// The page's block.
fn usual() -> SplitArms {
    let of = [
        0.24, 0.0185, 0.008_325, 0.01, 0.005, 0.015, 0.19, 0.3, 1.82e9, 380.0, 0.2082,
    ];
    arms(&of).unwrap()
}

fn substep(a_frame: i64) -> Fix128 {
    Fix128::from_ratio(1, 60) / Fix128::from_int(a_frame)
}

fn place(word: &str) -> SplitPlace {
    match word {
        "free" => SplitPlace::Free,
        "in" => SplitPlace::In,
        "held" => SplitPlace::Held,
        "jam" => SplitPlace::Jammed,
        "aside" => SplitPlace::JammedAside,
        "off" => SplitPlace::Off,
        "miss" => SplitPlace::Missed,
        "through" => SplitPlace::Through,
        _ => panic!("no such place: {word}"),
    }
}

const NAMES: [&str; 12] = [
    "depth",
    "tip",
    "speed down",
    "across",
    "along",
    "speed across",
    "speed along",
    "store",
    "split",
    "rubbed",
    "lost",
    "others",
];

fn figures(b: &SplitBall) -> [Fix128; 12] {
    [
        b.down,
        b.tip,
        b.speed_down,
        b.across,
        b.along,
        b.speed_across,
        b.speed_along,
        b.store,
        b.split,
        b.rubbed,
        b.lost,
        b.others,
    ]
}

/// A scene on its way.
struct Scene {
    name: String,
    fall: SplitFall,
    ball: SplitBall,
    /// Its sum at the start
    total: Fix128,
    pushes: Vec<(u32, f64)>,
    done: u32,
}

impl Scene {
    fn new(line: &str) -> Self {
        let words: Vec<&str> = line.split('\t').collect();
        let number = |k: usize| words[k].parse::<f64>().unwrap();
        let block: Vec<f64> = (3..14).map(number).collect();
        let name = format!("{} at {}", words[1], words[2]);
        let h = substep(words[2].parse().unwrap());
        let arms = arms(&block).unwrap_or_else(|why| panic!("{name}: {why}"));
        let fall = SplitFall::new(&arms, fix(9.81), h).unwrap();
        let (down, speed) = (fix(number(15)), fix(number(16)));
        let mut ball = if words[14] == "free" {
            fall.start(down, speed)
        } else {
            fall.put(down).unwrap()
        };
        if words[14] == "hand_empty" {
            ball.others = ball.others - ball.store;
            ball.store = Fix128::ZERO;
        }
        ball.across = fix(number(17));
        ball.speed_across = fix(number(18));
        ball.speed_along = fix(number(19));
        ball.along = fix(number(21));
        let pushes = words[20]
            .split(',')
            .filter_map(|p| p.split_once(':'))
            .map(|(n, v)| (n.parse().unwrap(), v.parse().unwrap()))
            .collect();
        Self {
            total: fall.total(&ball),
            name,
            fall,
            ball,
            pushes,
            done: 0,
        }
    }

    fn step(&mut self) {
        let push = self.pushes.iter().find(|p| p.0 == self.done);
        let push = push.map_or(Fix128::ZERO, |p| fix(p.1));
        let push = [push, Fix128::ZERO, Fix128::ZERO];
        let way = self.fall.step(&mut self.ball, push).shut;
        assert!(!way, "{}, substep {}: shut in", self.name, self.done);
        self.done += 1;
    }
}

#[test]
fn the_step_gives_the_figures_of_a_separate_program() {
    let (mut scenes, mut rows, mut compared, mut books) = (0, 0, 0, 0.0_f64);
    let mut worst = [0.0_f64; 12];
    let mut red: Vec<String> = Vec::new();
    let mut scene: Option<Scene> = None;
    for line in REFERENCE.lines() {
        if line.starts_with('@') {
            scene = Some(Scene::new(line));
            scenes += 1;
            continue;
        }
        let scene = scene.as_mut().expect("a scene before its rows");
        let words: Vec<&str> = line.split('\t').collect();
        let at: u32 = words[0].parse().unwrap();
        while scene.done < at {
            scene.step();
            let off = (scene.fall.total(&scene.ball) - scene.total).to_f64().abs();
            books = books.max(off);
        }
        rows += 1;
        if scene.ball.at != place(words[1]) {
            let (name, now) = (&scene.name, scene.ball.at);
            red.push(format!("{name}, substep {at}: {now:?} for {}", words[1]));
        }
        let got = figures(&scene.ball);
        assert_eq!(words.len(), 2 + got.len());
        for (k, (got, want)) in got.iter().zip(&words[2..]).enumerate() {
            let off = (got.to_f64() - want.parse::<f64>().unwrap()).abs();
            worst[k] = worst[k].max(off);
            compared += 1;
            if off > NEAR {
                let (name, what) = (&scene.name, NAMES[k]);
                red.push(format!(
                    "{name}, substep {at}: {what} {} for {want}",
                    got.to_f64()
                ));
            }
        }
    }
    println!(
        "scenes {scenes}, rows {rows}, compared {compared}, red {}",
        red.len()
    );
    for (name, off) in NAMES.iter().zip(worst) {
        println!("  {name}: off by {off:.1e} at most");
    }
    println!("  books: off by {books:.1e} J at most");
    assert!(red.is_empty(), "{:#?}", &red[..red.len().min(40)]);
    assert!(books < 1.0e-12, "books off by {books:.1e} J");
    assert_eq!((scenes, rows, compared), (75, 2751, 33_012));
}

/// `g² / 4 + 2 c / h²` is 0 at a speed of exactly `-g h / 2`, and rounding puts it below 0 at most
/// counts of substeps. The ball then falls its free way all the same.
#[test]
fn a_ball_that_turns_in_the_air_falls_its_free_way() {
    let mut compared = 0;
    for g in [9.81, 10.0, 1.62] {
        for a_frame in 4..=256 {
            let h = substep(a_frame);
            let fall = SplitFall::new(&usual(), fix(g), h).unwrap();
            for last in [-1, 0, 1] {
                let speed = (fix(g) * h).half();
                let speed = Fix128::from_raw(0, 1) * Fix128::from_int(last) - speed;
                let mut ball = fall.start(fix(-0.1), speed);
                assert!(!fall.step(&mut ball, [Fix128::ZERO; 3]).shut);
                // a free ball goes h (v + g h), here g h² / 2
                let h = h.to_f64();
                let want = g * h * h / 2.0;
                let way = (ball.down - fix(-0.1)).to_f64();
                assert!(
                    (way - want).abs() < h * 1.0e-7,
                    "{g} m/s², {a_frame} substeps, {last}: {way} for {want}"
                );
                compared += 1;
            }
        }
    }
    println!("compared {compared}");
    assert_eq!(compared, 2277);
}

/// Above the block nothing but gravity acts, however fast the ball is: a way of `h (v + g h)`.
#[test]
fn a_very_fast_ball_above_the_block_isnt_slowed() {
    let arms = usual();
    let mut compared = 0;
    for h in [Fix128::from_ratio(1, 240), Fix128::from_ratio(1, 100_000)] {
        let fall = SplitFall::new(&arms, fix(9.81), h).expect("within the limits");
        for speed in [1.0e3, 1.0e6, 2.0e7, 1.0e8, -1.0e3, -2.0e7, -1.0e8] {
            let from = Fix128::from_int(-10_000_000);
            let mut ball = fall.start(from, fix(speed));
            assert!(!fall.step(&mut ball, [Fix128::ZERO; 3]).shut);
            let (way, pace) = (ball.down - from, ball.speed_down);
            let after = fix(speed) + fix(9.81) * h;
            // the root of v² is right to its last place, which h then makes smaller
            assert!(
                (way - h * after).abs() < fix(1.0e-15),
                "{speed} m/s: {way:?}"
            );
            // way / h: the last place of the way, 1 / h times
            assert!((pace - after).abs() < fix(1.0e-12), "{speed} m/s: {pace:?}");
            assert_eq!(ball.at, SplitPlace::Free);
            compared += 1;
        }
    }
    assert_eq!(compared, 14);
}

#[test]
fn a_substep_is_at_most_a_240th_of_a_second() {
    let last = Fix128::from_raw(0, 1);
    let takes = |h| SplitFall::new(&usual(), fix(9.81), h).map(|_| ());
    let no = Err(SplitBlockError::Substep);
    let longest = Fix128::from_ratio(1, 240);
    let part = |frame: Fix128, by| frame / Fix128::from_int(by);
    // a frame as a fraction, and as the number a page hands over
    assert_eq!(takes(part(Fix128::from_ratio(1, 60), 4)), Ok(()));
    assert_eq!(takes(part(fix(1.0 / 60.0), 4)), Ok(()));
    assert_eq!(takes(part(fix(1.0 / 120.0), 2)), Ok(()));
    assert_eq!(takes(part(fix(1.0 / 30.0), 8)), Ok(()));
    assert_eq!(takes(longest), Ok(()));
    assert_eq!(takes(longest + last), no);
    assert_eq!(takes(part(fix(1.0 / 30.0), 7)), no);
    assert_eq!(takes(part(fix(1.0 / 60.0), 3)), no);
    assert_eq!(takes(Fix128::ZERO), no);
    assert_eq!(takes(-longest), no);
    assert_eq!(takes(Fix128::from_ratio(1, 100_000)), Ok(()));
    assert_eq!(takes(Fix128::from_ratio(1, 100_000) - last), no);
}

#[test]
fn gravity_points_down() {
    let takes = |g| SplitFall::new(&usual(), g, substep(8)).map(|_| ());
    let no = Err(SplitBlockError::Gravity);
    assert_eq!(takes(Fix128::ZERO), no);
    assert_eq!(takes(fix(-9.81)), no);
    assert_eq!(takes(fix(1000.1)), no);
    assert_eq!(takes(fix(1000.0)), Ok(()));
    assert_eq!(takes(fix(1000.0) + Fix128::from_raw(0, 1)), no);
    assert_eq!(takes(fix(1.62)), Ok(()));
}

/// A hand can't let the ball go where the block would fall apart at once: 97.8 mm in this block.
#[test]
fn a_hand_lets_go_only_above_the_line() {
    let fall = SplitFall::new(&usual(), fix(9.81), substep(8)).unwrap();
    assert!(fall.put(fix(0.0978)).is_some());
    for deep in [0.0979, 0.28, 0.285, 0.29] {
        assert!(fall.put(fix(deep)).is_none(), "{deep} m");
    }
}

/// Thrown straight, the ball's place and speed across and along stay 0 to the last bit.
#[test]
fn a_straight_ball_stays_straight() {
    let mut touched = 0;
    for a_frame in [4, 5, 6, 8] {
        let fall = SplitFall::new(&usual(), fix(9.81), substep(a_frame)).unwrap();
        let mut ball = fall.start(fix(-0.02), fix(1.7));
        for _ in 0..30 * a_frame {
            assert!(!fall.step(&mut ball, [Fix128::ZERO; 3]).shut);
            let sideways = [ball.across, ball.along, ball.speed_across, ball.speed_along];
            assert_eq!(sideways, [Fix128::ZERO; 4]);
        }
        assert_eq!(ball.at, SplitPlace::Held, "{a_frame} substeps");
        touched += 1;
    }
    assert_eq!(touched, 4);
}

/// Drops that slide along the width too, written by the same separate program. Without a part that
/// is seen to close and to open again, a scene's rows are those of the step as it was compared. With
/// one they follow the rule that the first closed place bars the way, and a line with `!` has what
/// the step without that rule gives in the first substep that differs. The last word of a scene line
/// are the substeps with such a part. The shares of friction at the first touch take the lean at the
/// touch itself. Read a picometre further down, 412 of the figures are off by more than the bound.
/// Without the rule it is chance which halving meets the closed part, so which scenes have such a line
/// changes with the last figures; where there is one, the rule moves a figure by 0.18 or more.
const SHUT: &str = include_str!("data/split_fall_shut.tsv");

/// Drops on whose way friction closes for a stretch and opens again, one a line: a scene as in
/// [`REFERENCE`], the substep that has to say so and the substeps to run.
const CLOSED: &str = include_str!("data/split_fall_closed.tsv");

/// oracle: a scan of 241 places in each part of a way, in a separate program. Every drop says it
/// with each of its inputs moved by a 1e-9 part too.
///
/// This tests the step, not what a page can meet: the block as a resident of a world refuses all of
/// these blocks as too coarse for their substep, and 120,000 thrown drops into blocks that it takes
/// had no such stretch. Two more drops of the same draw are left out: with their ball the arm in
/// balance is shorter than six thicknesses, and `with_ball` refuses them.
#[test]
fn a_stretch_that_closes_and_opens_is_said_in_its_substep_and_in_no_other() {
    let (mut drops, mut substeps) = (0, 0);
    let mut red: Vec<String> = Vec::new();
    for line in CLOSED.lines() {
        let words: Vec<&str> = line.split('\t').collect();
        assert_eq!(words.len(), 24, "{line}");
        let (at, run): (u32, u32) = (words[22].parse().unwrap(), words[23].parse().unwrap());
        assert!((1..=run).contains(&at), "{line}");
        let mut scene = Scene::new(line);
        assert!(scene.pushes.is_empty(), "{line}");
        let said: Vec<u32> = (1..=run)
            .filter(|_| scene.fall.step(&mut scene.ball, [Fix128::ZERO; 3]).shut)
            .collect();
        if said != [at] {
            red.push(format!("{}: said in {said:?}, closed in {at}", scene.name));
        }
        drops += 1;
        substeps += run;
    }
    println!(
        "closed on the way: drops {drops}, substeps {substeps}, red {}",
        red.len()
    );
    assert!(red.is_empty(), "{:#?}", &red[..red.len().min(40)]);
    assert_eq!(drops, 307);
}

/// oracle: both directions. Where the step says nothing it gives the compared figures, and where it
/// leaves them it says so; it says so nowhere else.
#[test]
fn a_ball_shut_in_on_the_way_stops_there_and_it_is_said() {
    let mut compared = 0;
    // scenes, with such a part, and those in which the step without the rule goes elsewhere
    let (mut scenes, mut shut, mut elsewhere) = (0, 0, 0);
    let mut red: Vec<String> = Vec::new();
    let (mut worst, mut books) = (0.0_f64, 0.0_f64);
    let mut scene: Option<Scene> = None;
    let mut marks: Vec<u32> = Vec::new();
    let mut other: Option<(u32, Vec<f64>)> = None;
    for line in SHUT.lines() {
        let words: Vec<&str> = line.split('\t').collect();
        let numbers = || words[2..].iter().map(|w| w.parse::<f64>().unwrap());
        match words[0] {
            "@" => {
                scene = Some(Scene::new(line));
                marks = words[22]
                    .split(',')
                    .filter_map(|n| n.parse().ok())
                    .collect();
                other = None;
                scenes += 1;
                shut += u32::from(!marks.is_empty());
                continue;
            }
            "!" => {
                let at = words[1].parse().unwrap();
                assert!(marks.first().is_some_and(|m| *m <= at), "{line}");
                other = Some((at, numbers().collect()));
                continue;
            }
            _ => {}
        }
        let scene = scene.as_mut().expect("a scene before its rows");
        let at: u32 = words[0].parse().unwrap();
        let (name, before) = (&scene.name, scene.ball.rubbed);
        let said = scene.fall.step(&mut scene.ball, [Fix128::ZERO; 3]).shut;
        if said != marks.contains(&at) {
            red.push(format!("{name}, substep {at}: shut in {said}"));
        }
        if scene.ball.at != place(words[1]) {
            red.push(format!("{name}, substep {at}: {:?}", scene.ball.at));
        }
        assert!(
            scene.ball.rubbed >= before,
            "{name}, substep {at}: heat fell"
        );
        let off = (scene.fall.total(&scene.ball) - scene.total).to_f64().abs();
        books = books.max(off);
        let got = figures(&scene.ball).map(Fix128::to_f64);
        for (k, (got, want)) in got.iter().zip(numbers()).enumerate() {
            let off = (got - want).abs();
            worst = worst.max(off);
            compared += 1;
            if off > NEAR {
                red.push(format!(
                    "{name}, substep {at}: {} {got} for {want}",
                    NAMES[k]
                ));
            }
        }
        if let Some((_, without)) = other.take_if(|o| o.0 == at) {
            let far = got.iter().zip(&without).any(|(a, b)| (a - b).abs() > NEAR);
            assert!(far, "{name}, substep {at}: the rule changed nothing");
            elsewhere += 1;
        }
    }
    println!(
        "scenes {scenes}, shut in {shut}, elsewhere without the rule {elsewhere}, compared \
         {compared}, off by {worst:.1e} at most, books by {books:.1e} J, red {}",
        red.len()
    );
    assert!(red.is_empty(), "{:#?}", &red[..red.len().min(40)]);
    assert!(books < 1.0e-12, "books off by {books:.1e} J");
    assert_eq!((scenes, shut, elsewhere, compared), (60, 13, 9, 10_656));
}
