//! Oracles for how `split_block` looks for a place: the closing-in against halving alone, and how
//! many looks it takes over the drops of the usual block.
//!
//! | what | expected from |
//! |---|---|
//! | the place of contact | 64 halvings of the same question, which need nothing of its shape |
//! | a whole drop | the same step with every search halving alone |
//! | `close_in` by itself | roots written down here, a flat stretch of zeros, a far too steep end |
//! | the looks it takes | never more than halving alone would: 64, 60 and 50 |

use super::{close_in, SplitArms, SplitBall, SplitBlock, SplitBlockConfig, SplitFall};
use crate::math::Fix128;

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
                    fall.step(&mut ball, [Fix128::ZERO; 3]);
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
    speed: i64,
}

impl Throw {
    fn arms(&self) -> SplitArms {
        let config = SplitBlockConfig {
            arm: ratio(self.arm, 1_000_000),
            height: ratio(1, 2),
            notch: ratio(self.notch, 1_000_000),
            notch_depth: ratio(self.notch_depth, 1_000_000),
            cut: ratio(self.cut, 1_000_000),
            stiffness: Fix128::from_int(self.stiffness * 1000),
            toughness: ratio(self.toughness, 1000),
            ..usual(ratio(self.friction, 1_000_000))
        };
        SplitBlock::new(&config)
            .and_then(|block| {
                block.with_ball(ratio(self.grams, 1000), ratio(self.radius, 1_000_000))
            })
            .expect("a block within its limits")
    }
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
        fall.step(&mut halved, [Fix128::ZERO; 3]);
        tally::halve_only(false);
        fall.step(&mut ball, [Fix128::ZERO; 3]);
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
            speed,
        };
        // every end counts one in the halved step, the closed ones one more
        let arms = throw.arms();
        let _ = tally::take();
        let g = ratio(981, 100);
        let fall = SplitFall::new(&arms, g, ratio(1, 240)).expect("a short substep");
        let mut ball = fall.start(arms.first_touch() - ratio(4, 1000), ratio(speed, 1000));
        for _ in 0..40 {
            fall.step(&mut ball, [Fix128::ZERO; 3]);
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
