//! Oracles for how `split_block` looks for a place: the closing-in against halving alone, and how
//! many looks it takes over the drops of the usual block.
//!
//! | what | expected from |
//! |---|---|
//! | the place of contact | a walk down the block's own edge to where it leans as the ball does, and 64 halvings |
//! | friction that closes inside a way | the scene of a separate program, past the line that refuses it |
//! | the end of a way that friction closes | made-up ways: before every closed place that was met |
//! | a whole drop | the same step with every search halving alone |
//! | `close_in` by itself | roots written down here, a flat stretch of zeros, a far too steep end |
//! | the looks it takes | never more than halving alone would: 64, 60 and 50 |

#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: f64 walk down the block's edge, which shares nothing with the search"
)]

use super::fall::{end_of_way, Way};
use super::{
    close_in, spread, SplitArms, SplitBall, SplitBlock, SplitBlockConfig, SplitBlockError,
    SplitFall, SplitPlace,
};
use crate::math::Fix128;
use core::cell::{Cell, RefCell};

/// What the searches of this thread took, by their most rounds.
pub(super) mod tally {
    use std::cell::{Cell, RefCell};

    #[derive(Clone, Copy, Debug, Default)]
    pub struct Took {
        pub asked: u32,
        pub looks: u32,
        pub most_looks: u32,
        pub halvings: u32,
        pub most_halvings: u32,
        pub fell_back: u32,
    }

    #[derive(Clone, Copy, Debug, Default)]
    pub struct Tally {
        pub contact: Took,
        pub way: Took,
        pub crack: Took,
        pub asked_back: u32,
        /// Ends of a way found by halving alone: friction closes there.
        pub halved_alone: u32,
        pub steps_back: u32,
        pub most_back: u32,
        this_back: u32,
        /// Times no way up was left that is paid for.
        pub no_way: u32,
    }

    std::thread_local! {
        static TALLY: RefCell<Tally> = RefCell::new(Tally::default());
        static HALVES_ONLY: Cell<bool> = const { Cell::new(false) };
    }

    /// Whether every search is to halve alone, as the reference.
    pub fn halves_only() -> bool {
        HALVES_ONLY.get()
    }

    pub fn halve_only(only: bool) {
        HALVES_ONLY.set(only);
    }

    pub fn note(rounds: u32, looks: u32, halvings: u32, fell_back: bool) {
        TALLY.with_borrow_mut(|t| {
            let took = match rounds {
                64 => &mut t.contact,
                60 => &mut t.way,
                50 => &mut t.crack,
                _ => return,
            };
            took.asked += 1;
            took.looks += looks;
            took.most_looks = took.most_looks.max(looks);
            took.halvings += halvings;
            took.most_halvings = took.most_halvings.max(halvings);
            took.fell_back += u32::from(fell_back);
        });
    }

    pub fn asked_back() {
        TALLY.with_borrow_mut(|t| {
            t.asked_back += 1;
            t.this_back = 0;
        });
    }

    pub fn halved_alone() {
        TALLY.with_borrow_mut(|t| t.halved_alone += 1);
    }

    pub fn no_way_left() {
        TALLY.with_borrow_mut(|t| t.no_way += 1);
    }

    pub fn stepped_back() {
        TALLY.with_borrow_mut(|t| {
            t.steps_back += 1;
            t.this_back += 1;
            t.most_back = t.most_back.max(t.this_back);
        });
    }

    /// What was counted since the last time, and begins again.
    pub fn take() -> Tally {
        TALLY.with_borrow_mut(core::mem::take)
    }
}

fn ratio(a: i64, b: i64) -> Fix128 {
    Fix128::from_ratio(a, b)
}

/// The usual block: arms of 10 mm, a notch of 8.325 by 15 mm, a cut of 190 mm.
fn usual(friction: Fix128) -> SplitBlockConfig {
    SplitBlockConfig {
        arm: ratio(1, 100),
        width: ratio(5, 1000),
        height: ratio(3, 10),
        notch: ratio(8325, 1_000_000),
        notch_depth: ratio(15, 1000),
        cut: ratio(19, 100),
        stiffness: Fix128::from_int(1_820_000_000),
        toughness: Fix128::from_int(380),
        density: Fix128::from_int(1190),
        strength: Fix128::from_int(1_000_000_000_000),
        friction,
    }
}

fn with_ball(config: &SplitBlockConfig, radius: Fix128) -> Option<SplitArms> {
    SplitBlock::new(config)
        .and_then(|block| block.with_ball(ratio(2082, 10_000), radius))
        .ok()
}

struct Dice(u64);

impl Dice {
    /// A whole number from `least` to `most`.
    fn roll(&mut self, least: i64, most: i64) -> i64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let span = u64::try_from(most - least + 1).expect("a span above 0");
        least + i64::try_from((self.0 >> 33) % span).expect("a small number")
    }
}

/// oracle: halving alone. Both are off by the last places of the value they look at over its slope,
/// the arm's length. A separate program in whole numbers of 2⁻⁶⁴ found them 5.6e-15 apart at most
/// over 6000 places; the bound is 2⁻⁴⁴, ten times that.
#[test]
fn closing_in_finds_the_contact_that_halving_finds() {
    let near = Fix128::from_raw(0, 1 << 20);
    let mut dice = Dice(20_270_102);
    let mut worst = [Fix128::ZERO; 3];
    let (mut compared, mut blocks, mut edges) = (0_u32, 0_u32, [0_u32; 3]);
    let _ = tally::take();
    while blocks < 120 {
        let config = if blocks % 4 == 0 {
            usual(Fix128::ZERO)
        } else {
            let notch_depth = dice.roll(4000, 40_000);
            let arm = dice.roll(4000, 20_000);
            SplitBlockConfig {
                arm: ratio(arm, 1_000_000),
                notch: ratio(dice.roll(1000, arm - 1), 1_000_000),
                notch_depth: ratio(notch_depth, 1_000_000),
                cut: ratio(notch_depth + arm * dice.roll(6, 15), 1_000_000),
                height: Fix128::ONE,
                stiffness: Fix128::from_int(dice.roll(1, 70) * 1_000_000_000),
                toughness: Fix128::from_int(dice.roll(50, 3000)),
                ..usual(Fix128::ZERO)
            }
        };
        let radius = if blocks % 4 == 0 {
            ratio(185, 10_000)
        } else {
            ratio(dice.roll(4000, 40_000), 1_000_000)
        };
        let Some(arms) = with_ball(&config, radius) else {
            continue;
        };
        blocks += 1;
        for i in 0..40 {
            // from a hair below the first touch to 100 mm deeper
            let deep = if i % 5 == 0 {
                ratio(dice.roll(1, 1000), 1_000_000_000)
            } else {
                ratio(dice.roll(1, 100_000), 1_000_000)
            };
            let down = arms.first + deep;
            let aside = if i % 3 == 0 {
                config.notch * ratio(dice.roll(1, 900), 1000)
            } else {
                Fix128::ZERO
            };
            let limit = arms.limit(aside);
            for tip in [None, Some(config.cut)] {
                let (depth, open, lean) = arms.search(down, tip, limit, aside);
                let halved = arms.halved(down, tip, limit, aside);
                let (right, opening) = arms.place(down, halved);
                let off = [
                    (lean - halved).abs(),
                    (depth - right.max(Fix128::ZERO)).abs(),
                    (open - opening.max(-aside)).abs(),
                ];
                for (w, o) in worst.iter_mut().zip(off) {
                    *w = (*w).max(o);
                }
                assert!(
                    off.iter().all(|o| *o <= near),
                    "block {blocks}, {down:?} deep, {aside:?} aside, tip {tip:?}: {lean:?}, not {halved:?}"
                );
                compared += 1;
                let piece = if depth.is_zero() {
                    0
                } else {
                    1 + usize::from(depth >= config.notch_depth)
                };
                edges[piece] += 1;
            }
        }
    }
    let took = tally::take().contact;
    println!("contact compared {compared}, off by {worst:?} at most, corner, face, slit {edges:?}, {took:?}");
    assert_eq!(compared, 9600);
    assert!(edges.iter().all(|n| *n > 100), "{edges:?}");
    assert_eq!(took.fell_back, 0);
    assert!(took.most_looks < 64, "{took:?}");
}

/// A block's edge in plain numbers, and the walk down it.
struct Edge {
    radius: f64,
    notch: f64,
    depth: f64,
    arm: f64,
    cut: f64,
    stiffness: f64,
    toughness: f64,
}

impl Edge {
    /// What stands for `W` in the bent arm's lean `3 W / (2 C)` when the ball is `aside` of the
    /// middle.
    fn lever(open: f64, aside: f64) -> f64 {
        if open >= aside && open > 0.0 {
            (open * open + aside * aside) / open
        } else {
            open + aside
        }
    }

    fn spread(open: f64, aside: f64) -> f64 {
        if open >= aside {
            open.hypot(aside)
        } else {
            (open + aside).max(0.0) / 2.0_f64.sqrt()
        }
    }

    /// Length of arms the crack is in balance with.
    fn balance(&self, open: f64, aside: f64) -> f64 {
        let reach = (0.75 * self.stiffness * self.arm.powi(3) / self.toughness).sqrt();
        (reach * Self::spread(open, aside)).sqrt()
    }

    /// Depth and opening where the ball touches: down the edge (corner, notch's face, its lower
    /// edge, slit) to the first place at which the edge, bent by the opening there, leans no less
    /// than the ball. `None` if the straight edge doesn't reach the ball.
    fn walk(&self, down: f64, tip: Option<f64>, aside: f64) -> Option<(f64, f64)> {
        let face = self.notch / self.depth;
        let open = |y: f64| {
            let under = y - down;
            let half = (self.radius * self.radius - under * under).max(0.0).sqrt();
            half - self.notch * (1.0 - y / self.depth).max(0.0)
        };
        // above 0: further down
        let on = |y: f64, face: f64| {
            let (w, under) = (open(y), y - down);
            let bent = if w <= -aside {
                0.0
            } else {
                let arm =
                    tip.map_or_else(|| self.balance(w, aside), |tip| tip - y + 0.677 * self.arm);
                if arm > 0.0 {
                    1.5 * Self::lever(w, aside) / arm
                } else {
                    f64::INFINITY
                }
            };
            let half = (self.radius * self.radius - under * under).max(0.0).sqrt();
            let ball = if half > 0.0 {
                under / half
            } else {
                f64::INFINITY.copysign(under)
            };
            face + bent - ball
        };
        let root = |mut low: f64, mut high: f64, face: f64| {
            for _ in 0..80 {
                let y = f64::midpoint(low, high);
                if on(y, face) > 0.0 {
                    low = y;
                } else {
                    high = y;
                }
            }
            f64::midpoint(low, high)
        };
        // where the ball leans as the straight face does it is nearest to it
        let nearest = (down + self.radius * face / face.hypot(1.0)).max(0.0);
        let places = [0.0, nearest.min(self.depth), down.max(self.depth)];
        if places.iter().all(|y| open(*y) <= -aside) {
            return None;
        }
        let y = if on(0.0, face) <= 0.0 {
            0.0
        } else if on(self.depth, face) <= 0.0 {
            root(nearest.min(self.depth), self.depth, face)
        } else if on(self.depth, 0.0) <= 0.0 {
            self.depth
        } else {
            let deepest = down + self.radius * (1.0 - 1e-12);
            root(down.max(self.depth), deepest, 0.0)
        };
        Some((y, open(y)))
    }
}

/// Halving as it was first written: where the ball touches nothing it takes the lean for too steep,
/// though on a flat notch the contact is at a steeper one.
fn halving_without_the_face(
    arms: &SplitArms,
    down: Fix128,
    tip: Option<Fix128>,
    limit: Fix128,
    aside: Fix128,
) -> Fix128 {
    let (mut low, mut high) = (Fix128::ZERO, limit);
    for _ in 0..64 {
        let lean = (low + high).half();
        let depth = arms.place(down, lean).0;
        let slit = depth >= arms.block.config.notch_depth;
        if depth.is_negative() || arms.steeper(down, tip, aside, lean, slit) > Fix128::ZERO {
            low = lean;
        } else {
            high = lean;
        }
    }
    (low + high).half()
}

/// oracle: a walk down the block's own edge in `f64`, which shares nothing with the search. Half of
/// the blocks are touched on the corner first, half on the notch's face. Where the crack would be in
/// balance further down than the tip is kept, only that is compared: the arms then hold at another
/// place. The halving of old is asked too, and the walk has to find it wrong.
#[test]
fn the_contact_is_where_a_walk_down_the_edge_finds_it() {
    let mut dice = Dice(20_270_102);
    let part = |n: i64| n as f64 / 1000.0;
    // [corner, face] first, [middle, aside], [in balance, tip kept]
    let mut compared = [[[0_u32; 2]; 2]; 2];
    let (mut balanced, mut of_old, mut blocks) = (0_u32, [0_u32; 2], 0);
    while blocks < 200 {
        let arm = dice.roll(4000, 20_000) as f64 * 1e-6;
        let flat = blocks % 2 == 0;
        // [notch of arm, depth of notch, radius of notch] in thousandths
        let most = if flat {
            [(600, 950), (250, 600), (1050, 1300)]
        } else {
            [(100, 950), (800, 3000), (1100, 3000)]
        };
        let [by_arm, by_notch, ball] = most.map(|(least, most)| part(dice.roll(least, most)));
        let notch = arm * by_arm;
        let (depth, radius) = (notch * by_notch, notch * ball);
        let edge = Edge {
            radius,
            notch,
            depth,
            arm,
            cut: depth + arm * dice.roll(6, 15) as f64,
            stiffness: dice.roll(1, 70) as f64 * 1e9,
            toughness: dice.roll(50, 3000) as f64,
        };
        let fix = Fix128::from_f64;
        let config = SplitBlockConfig {
            arm: fix(arm),
            notch: fix(notch),
            notch_depth: fix(depth),
            cut: fix(edge.cut),
            height: Fix128::ONE,
            stiffness: fix(edge.stiffness),
            toughness: fix(edge.toughness),
            ..usual(Fix128::ZERO)
        };
        let Some(arms) = with_ball(&config, fix(radius)) else {
            continue;
        };
        blocks += 1;
        let (rise, face) = ((radius * radius - notch * notch).sqrt(), notch / depth);
        let face_first = rise / notch <= face;
        let first = if face_first {
            depth - radius * face.hypot(1.0) / face
        } else {
            -rise
        };
        for i in 0..40 {
            let deep = dice.roll(1, if i % 4 == 0 { 1000 } else { 1_500_000 });
            let down = first + (depth + radius) * (deep as f64 * 1e-6);
            let aside = if i % 2 == 1 {
                notch * part(dice.roll(1, 900))
            } else {
                0.0
            };
            for tip in [None, Some(edge.cut)] {
                let (y, w) = edge.walk(down, tip, aside).expect("below the first touch");
                let (at, off) = (fix(down), fix(aside));
                let (limit, kept) = (arms.limit(off), tip.map(fix));
                let (found, open, _) = arms.search(at, kept, limit, off);
                let wrong =
                    |found: f64, open: f64| (found - y).abs() > 1e-7 || (open - w).abs() > 1e-9;
                let what = format!("block {blocks}, {down} down, {aside} aside, tip {tip:?}");
                let short = |y: f64, w: f64| {
                    tip.is_some_and(|tip| tip - y + 0.677 * arm < edge.balance(w, aside))
                };
                if short(y, w) {
                    let root = spread(open, off);
                    let arm = config.cut - found + arms.block.root;
                    assert!(arm < arms.block.balance(root), "{what}");
                    balanced += 1;
                    continue;
                }
                let [found, open] = [found, open].map(Fix128::to_f64);
                assert!(!wrong(found, open), "{what}: {found} {open}, not {y} {w}");
                compared[usize::from(face_first)][i % 2][usize::from(tip.is_some())] += 1;
                let old = halving_without_the_face(&arms, at, kept, limit, off);
                let (found, open) = arms.place(at, old);
                let [found, open] = [found.max(Fix128::ZERO), open.max(-off)].map(Fix128::to_f64);
                of_old[usize::from(face_first)] += u32::from(wrong(found, open));
            }
        }
    }
    println!(
        "compared {compared:?}, in balance further down {balanced}, the old halving wrong {of_old:?}"
    );
    let all = compared.iter().flatten().flatten();
    assert!(all.clone().all(|n| *n >= 100), "{compared:?}");
    assert_eq!(all.sum::<u32>() + balanced, 16_000);
    assert_eq!(of_old[0], 0);
    assert!(of_old[1] >= 500, "{of_old:?}");
}

#[test]
fn closing_in_by_itself() {
    let (zero, one) = (Fix128::ZERO, Fix128::ONE);
    let near = Fix128::from_raw(0, 1 << 32);
    let third = ratio(1, 3);
    // an even slope
    let found = close_in(|x| third - x, [(zero, third), (one, third - one)], near, 20);
    assert!((found.expect("closes in") - third).abs() <= near);
    // a flat stretch of exact zeros from a third on, as where nothing is touched: its first place
    let f = |x: Fix128| (third - x).max(zero);
    let found = close_in(f, [(zero, third), (one, zero)], near, 64);
    assert!((found.expect("closes in") - third).abs() <= near);
    // an end as steep as a way that no force can go
    let wall = -Fix128::from_int(1_000_000_000_000);
    let f = |x: Fix128| if x > ratio(2, 3) { wall } else { third - x };
    let found = close_in(f, [(zero, third), (one, wall)], near, 64);
    assert!((found.expect("closes in") - third).abs() <= near);
    // both ends near each other from the start
    let ends = [(zero, near), (near, -near)];
    assert_eq!(
        close_in(|x| near.half() - x, ends, near, 1),
        Some(near.half())
    );
    // too few looks: no place, not a wrong one
    let cube = |x: Fix128| third - x * x * x;
    let ends = [(zero, third), (one, third - one)];
    assert_eq!(close_in(cube, ends, near, 3), None);
    assert!(close_in(cube, ends, near, 20).is_some());
}

/// The most looks over the drops of the usual block, as figures. None may need the way back to
/// halving alone.
#[test]
fn the_looks_of_a_drop_stay_under_those_of_halving() {
    for substeps in [4, 5, 6, 8] {
        let _ = tally::take();
        for friction in 0..5 {
            let arms = with_ball(&usual(ratio(200 + 15 * friction, 1000)), ratio(185, 10_000))
                .expect("the usual block");
            let g = ratio(981, 100);
            let fall = SplitFall::new(&arms, g, ratio(1, 60) / Fix128::from_int(substeps))
                .expect("a short substep");
            for throw in 0..8 {
                let speed = ratio(1400 + 80 * throw, 1000);
                let height = speed * speed / (g + g);
                let mut ball = fall.start(arms.first_touch() - height, Fix128::ZERO);
                for _ in 0..90 * substeps {
                    assert!(!fall.step(&mut ball, [Fix128::ZERO; 3]));
                }
            }
        }
        let t = tally::take();
        println!("{substeps} substeps: {t:?}");
        for (took, most) in [(t.contact, 64), (t.way, 60), (t.crack, 50)] {
            assert!(took.asked > 0, "{t:?}");
            assert_eq!(took.fell_back, 0, "{t:?}");
            assert!(took.most_looks < most, "{t:?}");
        }
        assert!(t.asked_back > 0 && t.most_back < 30, "{t:?}");
    }
}

/// A block and a throw in micrometres, kPa, J/m² / 1000, millionths and mm/s.
struct Throw {
    radius: i64,
    notch: i64,
    arm: i64,
    notch_depth: i64,
    cut: i64,
    stiffness: i64,
    toughness: i64,
    friction: i64,
    grams: i64,
}

impl Throw {
    fn arms(&self) -> SplitArms {
        let friction = ratio(self.friction, 1_000_000);
        let config = SplitBlockConfig {
            arm: ratio(self.arm, 1_000_000),
            height: ratio(1, 2),
            notch: ratio(self.notch, 1_000_000),
            notch_depth: ratio(self.notch_depth, 1_000_000),
            cut: ratio(self.cut, 1_000_000),
            stiffness: Fix128::from_int(self.stiffness * 1000),
            toughness: ratio(self.toughness, 1000),
            ..usual(Fix128::ZERO)
        };
        let arms = SplitBlock::new(&config)
            .and_then(|block| {
                block.with_ball(ratio(self.grams, 1000), ratio(self.radius, 1_000_000))
            })
            .expect("a block within its limits");
        with_friction(arms, friction)
    }
}

/// Friction put in past [`SplitBlock::with_ball`], which refuses it where it closes later.
fn with_friction(mut arms: SplitArms, friction: Fix128) -> SplitArms {
    arms.block.config.friction = friction;
    arms
}

fn numbers(b: &SplitBall) -> [Fix128; 12] {
    [
        b.down,
        b.across,
        b.along,
        b.speed_down,
        b.speed_across,
        b.speed_along,
        b.tip,
        b.store,
        b.split,
        b.rubbed,
        b.lost,
        b.others,
    ]
}

/// The same drop from the same state twice a substep: with the closing-in, and with every search
/// halving alone. The figures and how far they are apart.
fn twice(arms: &SplitArms, substeps: i64, above: Fix128, speed: Fix128, apart: &mut Fix128) -> u32 {
    let g = ratio(981, 100);
    let fall = SplitFall::new(arms, g, ratio(1, 60) / Fix128::from_int(substeps))
        .expect("a short substep");
    let mut ball = fall.start(arms.first_touch() - above, speed);
    let mut compared = 0;
    for n in 0..60 * substeps {
        let mut halved = ball;
        tally::halve_only(true);
        let way = fall.step(&mut halved, [Fix128::ZERO; 3]);
        assert!(!way, "substep {n}");
        tally::halve_only(false);
        let way = fall.step(&mut ball, [Fix128::ZERO; 3]);
        assert!(!way, "substep {n}");
        assert_eq!(ball.at, halved.at, "substep {n}");
        for (a, b) in numbers(&ball).into_iter().zip(numbers(&halved)) {
            *apart = (*apart).max((a - b).abs());
            compared += 1;
        }
    }
    compared
}

/// oracle: the same step with every search halving alone.
#[test]
fn a_drop_goes_as_with_halving_alone() {
    let mut apart = Fix128::ZERO;
    let mut compared = 0;
    for substeps in [4, 8] {
        for (friction, throw) in [(200, 1400), (240, 1700), (260, 2000), (50, 1700)] {
            let arms = with_ball(&usual(ratio(friction, 1000)), ratio(185, 10_000))
                .expect("the usual block");
            compared += twice(
                &arms,
                substeps,
                ratio(1, 50),
                ratio(throw, 1000),
                &mut apart,
            );
        }
    }
    println!(
        "whole drops: compared {compared}, {:e} apart at most",
        apart.to_f64()
    );
    assert_eq!(compared, 4 * (240 + 480) * 12);
    assert!(apart < ratio(1, 10_000_000_000), "{apart:?}");
}

/// Where friction closes, a way ends at a jump, and what rubs there grows without bound: closing in
/// to 2⁻³⁴ m isn't enough, so these ends are halved alone. The four throws are from 4000 random ones,
/// the ones in which a separate program of the same step meets such an end.
#[test]
fn a_way_that_ends_where_friction_closes_is_halved() {
    let all = [
        [
            11_082, 7880, 11_234, 4586, 120_993, 3_505_979, 486_994, 576_997, 7325, 1967,
        ],
        [
            12_917, 12_414, 18_093, 13_995, 206_419, 9_503_770, 286_639, 1_116_698, 27_128, 3833,
        ],
        [
            17_405, 13_558, 15_349, 14_661, 193_923, 3_185_657, 840_260, 1_079_472, 10_066, 2513,
        ],
        [
            15_471, 13_092, 17_758, 16_138, 247_835, 1_471_765, 2_144_986, 1_228_409, 3289, 742,
        ],
    ];
    let mut apart = Fix128::ZERO;
    let mut compared = 0;
    let mut ends = 0;
    for [radius, notch, arm, notch_depth, cut, stiffness, toughness, friction, grams, speed] in all
    {
        let throw = Throw {
            radius,
            notch,
            arm,
            notch_depth,
            cut,
            stiffness,
            toughness,
            friction,
            grams,
        };
        // every end counts one in the halved step, the closed ones one more
        let arms = throw.arms();
        let _ = tally::take();
        let g = ratio(981, 100);
        let fall = SplitFall::new(&arms, g, ratio(1, 240)).expect("a short substep");
        let mut ball = fall.start(arms.first_touch() - ratio(4, 1000), ratio(speed, 1000));
        for _ in 0..40 {
            assert!(!fall.step(&mut ball, [Fix128::ZERO; 3]));
        }
        ends += tally::take().halved_alone;
        compared += twice(&arms, 4, ratio(4, 1000), ratio(speed, 1000), &mut apart);
    }
    println!(
        "closed ends {ends}, compared {compared}, {:e} apart at most",
        apart.to_f64()
    );
    assert!(ends > 0, "no way ended where friction closes");
    assert_eq!(compared, 4 * 240 * 12);
    assert!(apart < ratio(1, 10_000_000_000), "{apart:?}");
}

/// The same end in a block that is taken: the ball slides along the width, friction down is a share
/// of the whole and grows while it slows. The way's end is then closed and not only its inside, so
/// nothing is said and the end is halved.
#[test]
fn a_taken_block_comes_to_a_closed_end_by_sliding_along_the_width() {
    let config = SplitBlockConfig {
        arm: ratio(82, 10_000),
        width: ratio(148, 10_000),
        height: ratio(44, 100),
        notch: ratio(49, 10_000),
        notch_depth: ratio(91, 10_000),
        cut: ratio(14, 100),
        stiffness: Fix128::from_int(9_000_000_000),
        toughness: Fix128::from_int(1735),
        ..usual(ratio(78, 100))
    };
    let arms = SplitBlock::new(&config)
        .and_then(|block| block.with_ball(ratio(56, 10_000), ratio(96, 10_000)))
        .expect("a block that is taken");
    let fall = SplitFall::new(&arms, ratio(981, 100), ratio(1, 240)).expect("a short substep");
    for along in [2, 3, 4] {
        let _ = tally::take();
        let mut ball = fall.start(arms.first_touch() - ratio(2, 1000), Fix128::ONE);
        ball.speed_along = Fix128::from_int(along);
        for _ in 0..40 {
            assert!(!fall.step(&mut ball, [Fix128::ZERO; 3]));
        }
        let took = tally::take();
        assert!(took.halved_alone > 0, "{along} m/s: {took:?}");
    }
}

/// A block whose friction closes only deeper down than the first touch is refused. With that
/// friction put in all the same, the way is shut inside a part of it: the ball stops there, its heat
/// doesn't fall and the step says so. In a separate program of the same step that is the fourth
/// substep, and the ball stays at 29.69 mm; without the rule it ran through to 33.36 mm and on.
#[test]
fn friction_that_closes_inside_a_way_stops_the_ball() {
    let of = |friction| SplitBlockConfig {
        arm: ratio(101_277_068, 10_000_000_000),
        width: ratio(47_034_050, 10_000_000_000),
        height: ratio(9, 10),
        notch: ratio(195_463_615, 10_000_000_000),
        notch_depth: ratio(400_906_688, 10_000_000_000),
        cut: ratio(3_884_183_828, 10_000_000_000),
        stiffness: Fix128::from_int(929_318_069),
        toughness: ratio(5_319_369, 10_000),
        ..usual(friction)
    };
    let ball_of = |friction| {
        SplitBlock::new(&of(friction)).and_then(|block| {
            block.with_ball(
                ratio(23_005_762, 10_000_000),
                ratio(209_206_738, 10_000_000_000),
            )
        })
    };
    let friction = ratio(17_723_442, 10_000_000);
    assert_eq!(ball_of(friction).err(), Some(SplitBlockError::Closing));
    let arms = with_friction(ball_of(Fix128::ZERO).expect("without friction"), friction);
    let fall = SplitFall::new(&arms, ratio(981, 100), ratio(1, 240)).expect("a short substep");
    let mut ball = fall.start(arms.first_touch() - ratio(1, 100), Fix128::from_int(3));
    let total = fall.total(&ball);
    for n in 1..=12 {
        let before = ball.rubbed;
        assert_eq!(
            fall.step(&mut ball, [Fix128::ZERO; 3]),
            n == 4,
            "substep {n}"
        );
        assert!(ball.rubbed >= before, "substep {n}");
    }
    assert!(
        (ball.down - ratio(2969, 100_000)).abs() < ratio(1, 100_000),
        "{ball:?}"
    );
    assert!((fall.total(&ball) - total).abs() < ratio(1, 1_000_000_000_000));
}

/// Friction of 1.5 on the usual block, put in past the line that refuses it, closes at the corner,
/// is open on the notch's face, and closes again near the face's lower edge. A ball set down where it
/// is closed stays there however fast it is, and one set down between stops before the second.
#[test]
fn a_ball_never_passes_a_second_place_where_friction_closes() {
    let arms = with_ball(&usual(Fix128::ZERO), ratio(185, 10_000)).expect("the usual block");
    let arms = with_friction(arms, ratio(3, 2));
    let cut = arms.block.config.cut;
    let closed = |down| {
        let touch = arms.touch(down, cut).expect("below the first touch");
        touch.lean * ratio(3, 2) >= Fix128::ONE
    };
    let (mut open, mut second) = (ratio(-3, 1000), ratio(45, 10_000));
    assert!(!closed(open) && closed(second));
    for _ in 0..60 {
        let middle = (open + second).half();
        if closed(middle) {
            second = middle;
        } else {
            open = middle;
        }
    }
    let (mut stayed, mut stopped, mut moved) = (0, 0, 0);
    for substeps in [4, 8] {
        let fall = SplitFall::new(&arms, ratio(981, 100), ratio(1, 60 * substeps))
            .expect("a short substep");
        for from in [-1120, -1080, -1040, -900, -600] {
            let from = ratio(from, 100_000);
            for speed in [1, 3, 6, 10, 20, 40] {
                let mut ball = fall.start(from, Fix128::from_int(speed));
                ball.at = SplitPlace::In;
                let mut deepest = from;
                for _ in 0..12 {
                    let _ = fall.step(&mut ball, [Fix128::ZERO; 3]);
                    deepest = deepest.max(ball.down);
                }
                if closed(from) {
                    assert_eq!(deepest, from, "{speed} m/s");
                    stayed += 1;
                } else {
                    assert!(deepest <= second, "{from:?}, {speed} m/s: {deepest:?}");
                    stopped += 1;
                    moved += u32::from(deepest > from);
                }
            }
        }
    }
    println!("closed from the start {stayed}, between the two {stopped}, {moved} of them moved");
    assert_eq!((stayed, stopped), (36, 24));
    assert!(moved >= 12);
}

/// Ways made up of 20 mm: paid for up to a place, and closed on a stretch, half of them also from a
/// later place on. Whatever closed place the search meets, it ends before it. A halving that begins
/// at the far end again, as the search once did, has to be found wrong by the same rows.
#[test]
fn a_way_ends_before_every_closed_place_that_was_met() {
    let zero = Fix128::ZERO;
    let mut dice = Dice(20_270_103);
    let long = ratio(1, 50);
    let reach = ratio(3, 5).sqrt();
    let part = |n: i64| long * ratio(n, 1_000_000);
    let (mut rows, mut met_while_closing_in, mut of_old) = (0_u32, 0_u32, 0_u32);
    for n in 0..20_000 {
        let from = if n % 4 == 0 { 0 } else { dice.roll(0, 999_999) };
        let share = dice.roll(0, 1000);
        let to = from + (1_000_000 - from) * share * share / 1_000_000;
        let again = if n % 2 == 1 {
            dice.roll(to, 1_000_000)
        } else {
            2_000_000
        };
        let [from, to, again] = [from, to, again].map(part);
        let paid = part(dice.roll(20_000, 999_999));
        let squares = dice.roll(1, 3);
        let scale = Fix128::from_int(dice.roll(1, 1000));
        let bent = |place: Fix128| (0..squares).fold(place * Fix128::from_int(50), |v, _| v * v);
        let closed = |place: Fix128| (from <= place && place <= to) || place >= again;
        let way = |down: Fix128, barred| Way {
            down,
            tip: zero,
            energy: zero,
            rubbed: zero,
            barred,
        };
        // the nearest closed place met so far
        let met: Cell<Option<Fix128>> = Cell::new(None);
        let looked = RefCell::new(Vec::new());
        let look = |place: Fix128| {
            let middle = place.half();
            let asked = [
                middle - reach * middle,
                middle,
                middle + reach * middle,
                place,
            ];
            let first = asked.into_iter().find(|p| closed(*p));
            if let Some(p) = first {
                met.set(Some(met.get().map_or(p, |q| q.min(p))));
            }
            looked.borrow_mut().push(first);
            let owes = if first.is_some() {
                Fix128::from_int(1_000_000_000_000)
            } else {
                scale * (bent(place) - bent(paid))
            };
            (way(place, first), owes)
        };
        let (next, owes) = look(long);
        if owes <= zero {
            continue;
        }
        rows += 1;
        let start = way(zero, None);
        let end = end_of_way([&start, &next], [-scale * bent(paid), owes], look).down;
        let before = |end: Fix128| met.get().is_none_or(|p| end < p || end.is_zero());
        assert!(before(end), "row {n}: {end:?} past {:?}", met.get());
        // and it doesn't stop short of what is paid for without a reason
        if met.get().is_none() {
            assert!(
                (end - paid).abs() < ratio(1, 1_000_000_000),
                "row {n}: {end:?}"
            );
        }
        if next.barred.is_none() && looked.borrow().iter().any(Option::is_some) {
            met_while_closing_in += 1;
            let (mut low, mut high) = (zero, long);
            for _ in 0..60 {
                let middle = (low + high).half();
                let (way, owes) = look(middle);
                if owes <= zero {
                    low = middle;
                } else {
                    high = way.barred.unwrap_or(middle);
                    if high <= low {
                        low = zero;
                    }
                }
            }
            of_old += u32::from(!before(low));
        }
    }
    println!(
        "rows {rows}, a closed place met only on the way {met_while_closing_in}, \
         of these a halving from the far end passes it in {of_old}"
    );
    assert!(
        rows > 15_000 && met_while_closing_in > 1000,
        "{rows} {met_while_closing_in}"
    );
    assert!(of_old > 100, "{of_old}");
}

/// A ball at rest with an empty store, where the arms push it up with a thousandth more than its
/// weight, gets a push up of half a substep's fall: standing still then costs a unit it doesn't
/// have, and no way up pays for it. It stands still and the others pay. With a full store it goes
/// up. The place is from a separate program of the same step.
#[test]
fn a_weak_push_that_leaves_no_way_up_ends_in_standing_still() {
    let g = ratio(981, 100);
    let config = SplitBlockConfig {
        height: ratio(1, 2),
        ..usual(ratio(2, 100))
    };
    let arms = SplitBlock::new(&config)
        .and_then(|block| block.with_ball(ratio(13, 100), ratio(185, 10_000)))
        .expect("within limits");
    let h = ratio(1, 480);
    for full in [false, true] {
        let fall = SplitFall::new(&arms, g, h).expect("a short substep");
        let mut ball = fall.put(ratio(1, 10)).expect("above the line");
        ball.down = Fix128::from_f64(0.088_544_767_724_112_52);
        if !full {
            ball.store = Fix128::ZERO;
        }
        let (before, total) = (ball, fall.total(&ball));
        let _ = tally::take();
        let push = -(g * h).half();
        assert!(!fall.step(&mut ball, [push, Fix128::ZERO, Fix128::ZERO]));
        assert!((fall.total(&ball) - total).abs() < ratio(1, 1_000_000_000_000));
        if full {
            assert_eq!(tally::take().no_way, 0);
            assert!(ball.down < before.down, "{ball:?}");
        } else {
            assert_eq!(tally::take().no_way, 1);
            assert_eq!((ball.down, ball.tip), (before.down, before.tip));
            assert_eq!((ball.at, ball.speed_down), (SplitPlace::In, Fix128::ZERO));
            assert_eq!((ball.store, ball.rubbed), (Fix128::ZERO, before.rubbed));
            assert!((ball.others - before.others).abs() < ratio(1, 1_000_000_000_000));
        }
    }
}
