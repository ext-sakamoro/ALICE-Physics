//! Oracles for how `split_block` looks for a place: the closing-in against halving alone, and how
//! many looks it takes over the drops of the usual block.
//!
//! | what | expected from |
//! |---|---|
//! | the place of contact | a walk down the block's own edge to where it leans as the ball does, and 64 halvings |
//! | friction that closes inside a way | the scene of a separate program, past the line that refuses it |
//! | the end of a way that friction closes | made-up ways: before every closed place that was met |
//! | whether friction closes and opens again | where the made-up way was closed and where the looks were |
//! | a whole drop, a ball thrown up | the same step with every search halving alone and every place of the scan asked in full |
//! | `close_in` by itself | roots written down here, a flat stretch of zeros, a far too steep end |
//! | a contact read off in the slit | both searches for the same contact, asked one by one |
//! | the looks it takes | never more than halving alone would: 64, 60 and 50 |

#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: f64 walk down the block's edge, which shares nothing with the search"
)]

use super::fall::{end_of_way, Way};
use super::{
    close_in, looks_paid, reads_paid, spread, SplitArms, SplitBall, SplitBlock, SplitBlockConfig,
    SplitBlockError, SplitBlockParticipant, SplitFall, SplitPlace,
};
use crate::math::{Fix128, Vec3Fix};
use crate::solver::{PhysicsConfig, PhysicsWorld, RigidBody};
use core::cell::{Cell, RefCell};

#[path = "split_block_timed_scenes.rs"]
mod scenes;

use scenes::{every_frame, Frame, Watch};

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
        pub side: Took,
        pub asked_back: u32,
        /// Ends of a way found by halving alone: friction closes there.
        pub halved_alone: u32,
        pub steps_back: u32,
        pub most_back: u32,
        this_back: u32,
        /// Times no way up was left that is paid for.
        pub no_way: u32,
        /// Ways up with a full store, and those whose place came from the scan.
        pub ways_up: u32,
        pub scans: u32,
        /// Ways up whose end the full search had to find.
        pub in_full: u32,
        /// Places of contact looked for, by either way of looking.
        pub searches: u32,
        /// Those of them that asked for a crack in balance: a second look, where it goes on.
        pub in_balance: u32,
        /// Contacts read off the one in the slit, without a search.
        pub read_off: u32,
        /// Parts of a way whose rubbing was summed, downwards or up, coarsely or in full.
        pub parts: u32,
    }

    std::thread_local! {
        static TALLY: RefCell<Tally> = RefCell::new(Tally::default());
        static HALVES_ONLY: Cell<bool> = const { Cell::new(false) };
        static UNCORRECTED: Cell<bool> = const { Cell::new(false) };
    }

    /// Whether every search is to halve alone, as the reference.
    pub fn halves_only() -> bool {
        HALVES_ONLY.get()
    }

    pub fn halve_only(only: bool) {
        HALVES_ONLY.set(only);
    }

    /// Whether the end of a way up is never set right, so that the full search has to find it.
    pub fn uncorrected() -> bool {
        UNCORRECTED.get()
    }

    pub fn leave_uncorrected(leave: bool) {
        UNCORRECTED.set(leave);
    }

    /// The full search for the end of a way up, which the normal step isn't seen to need.
    pub fn searched_in_full() {
        TALLY.with_borrow_mut(|t| t.in_full += 1);
    }

    pub fn note(rounds: u32, looks: u32, halvings: u32, fell_back: bool) {
        TALLY.with_borrow_mut(|t| {
            let took = match rounds {
                64 => &mut t.contact,
                60 => &mut t.way,
                50 => &mut t.crack,
                70 => &mut t.side,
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

    pub fn searched(tip_kept: bool) {
        TALLY.with_borrow_mut(|t| {
            t.searches += 1;
            t.in_balance += u32::from(!tip_kept);
        });
    }

    pub fn read_off() {
        TALLY.with_borrow_mut(|t| t.read_off += 1);
    }

    pub fn part_of_a_way() {
        TALLY.with_borrow_mut(|t| t.parts += 1);
    }

    pub fn way_up() {
        TALLY.with_borrow_mut(|t| t.ways_up += 1);
    }

    pub fn scanned() {
        TALLY.with_borrow_mut(|t| t.scans += 1);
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

fn now() -> std::time::Instant {
    #[expect(
        clippy::disallowed_methods,
        reason = "timing harness: this prints how long the fallback takes; nothing it steps reads the clock"
    )]
    let t = std::time::Instant::now();
    t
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
                let (depth, open, lean) = arms.search(down, tip, limit, aside, &Cell::new(0));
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
                let (found, open, _) = arms.search(at, kept, limit, off, &Cell::new(0));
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
                    assert!(!fall.step(&mut ball, [Fix128::ZERO; 3]).shut);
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
        let way = fall.step(&mut halved, [Fix128::ZERO; 3]).shut;
        assert!(!way, "substep {n}");
        tally::halve_only(false);
        let way = fall.step(&mut ball, [Fix128::ZERO; 3]).shut;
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

/// oracle: the same step with every search halving alone and every place of the scan asked in full.
/// Blocks that throw the ball up: little friction, and the one whose notch is met on its face first.
/// Every third ball is pushed up on its way, and every third sideways. Each step is taken a third
/// time with the end of a way up never set right, which is the one way into the full search.
#[test]
fn a_way_up_ends_where_halving_and_the_whole_scan_find_it() {
    let g = ratio(981, 100);
    let mut dice = Dice(20_270_103);
    let (mut compared, mut blocks, mut apart) = (0_u32, 0_u32, Fix128::ZERO);
    let (mut ways_up, mut scans, mut most, mut most_halved) = (0_u32, 0_u32, 0_u32, 0_u32);
    let (mut sides, mut in_full) = (0, 0);
    let mut slowest = (0.0_f64, 0.0_f64);
    while blocks < 60 {
        let substeps = [4, 5, 6, 8][blocks as usize % 4];
        let arm = dice.roll(4000, 20_000);
        let notch = dice.roll(1000, arm * 19 / 20);
        let notch_depth = notch * dice.roll(30, 250) / 100;
        let config = SplitBlockConfig {
            arm: ratio(arm, 1_000_000),
            notch: ratio(notch, 1_000_000),
            notch_depth: ratio(notch_depth, 1_000_000),
            cut: ratio(notch_depth + arm * dice.roll(6, 15), 1_000_000),
            height: Fix128::ONE,
            stiffness: Fix128::from_int(dice.roll(1, 70) * 1_000_000_000),
            toughness: Fix128::from_int(dice.roll(50, 2000)),
            ..usual(ratio(dice.roll(0, 150), 1000))
        };
        let radius = ratio(notch * dice.roll(105, 300) / 100, 1_000_000);
        let (grams, throw) = (dice.roll(5, 500), dice.roll(0, 2500));
        let (config, grams, throw, radius) = if blocks < 4 {
            let face_first = SplitBlockConfig {
                arm: ratio(14, 1000),
                height: ratio(36, 100),
                notch: ratio(132, 10_000),
                notch_depth: ratio(6, 1000),
                cut: ratio(11, 100),
                ..usual(ratio(1, 10))
            };
            (face_first, 208, 1700, ratio(185, 10_000))
        } else {
            (config, grams, throw, radius)
        };
        let Ok(arms) =
            SplitBlock::new(&config).and_then(|b| b.with_ball(ratio(grams, 1000), radius))
        else {
            continue;
        };
        blocks += 1;
        let fall = SplitFall::new(&arms, g, ratio(1, 60) / Fix128::from_int(substeps))
            .expect("a short substep");
        let mut ball = fall.start(arms.first_touch() - ratio(1, 200), ratio(throw, 1000));
        for frame in 0..30 {
            let (mut asked, mut asked_halved) = (0, 0);
            let (mut slow, mut usual_time) = (0.0_f64, 0.0_f64);
            for n in 0..substeps {
                let push = match blocks % 3 {
                    0 if n == 0 && frame % 10 == 3 => [-ratio(3, 2), Fix128::ZERO, Fix128::ZERO],
                    1 if n == 0 && frame == 3 => [Fix128::ZERO, ratio(1, 20), Fix128::ZERO],
                    _ => [Fix128::ZERO; 3],
                };
                let mut halved = ball;
                let _ = tally::take();
                tally::halve_only(true);
                let shut = fall.step(&mut halved, push).shut;
                tally::halve_only(false);
                asked_halved += tally::take().searches;
                let mut full = ball;
                tally::leave_uncorrected(true);
                let started = now();
                let said = fall.step(&mut full, push);
                slow += (now() - started).as_secs_f64();
                assert_eq!(said.shut, shut);
                tally::leave_uncorrected(false);
                let searched = tally::take();
                in_full += searched.in_full;
                assert_eq!(said.in_full, searched.in_full);
                let started = now();
                let said = fall.step(&mut ball, push);
                usual_time += (now() - started).as_secs_f64();
                assert_eq!((said.shut, said.in_full), (shut, 0));
                let took = tally::take();
                assert_eq!(took.in_full, 0, "{took:?}");
                // an end at the start of the way is searched for too and is no way up
                assert!(searched.in_full >= took.ways_up, "{searched:?}");
                let fell_back = [took.contact, took.way, took.side].map(|t| t.fell_back);
                assert_eq!(fell_back, [0; 3], "{took:?}");
                sides += took.side.asked;
                asked += took.searches;
                ways_up += took.ways_up;
                scans += took.scans;
                for (way, other) in [("halved", &halved), ("in full", &full)] {
                    let what = format!("block {blocks}, frame {frame}, {way}");
                    assert_eq!(ball.at, other.at, "{what}");
                    for (a, b) in numbers(&ball).into_iter().zip(numbers(other)) {
                        let off = (a - b).abs();
                        assert!(off < ratio(1, 10_000_000_000), "{what}: {a:?}, not {b:?}");
                        apart = apart.max(off);
                        compared += 1;
                    }
                }
            }
            most = most.max(asked);
            slowest = (slowest.0.max(slow), slowest.1.max(usual_time));
            most_halved = most_halved.max(asked_halved);
        }
    }
    println!(
        "ways up {ways_up}, in full {in_full}, scans {scans}, places sideways {sides}, compared \
         {compared}, {:e} apart at most, looks in a frame {most} at most, with halving {most_halved}",
        apart.to_f64()
    );
    println!(
        "slowest frame with every end searched in full {:.3} ms, as usual {:.3} ms",
        slowest.0 * 1000.0,
        slowest.1 * 1000.0
    );
    assert_eq!(compared, 2 * 15 * (4 + 5 + 6 + 8) * 30 * 12);
    assert!(ways_up > 100 && scans > 20 && sides > 1000);
    assert!(in_full >= ways_up, "{in_full}, {ways_up}");
    assert!(most * 4 < most_halved, "{most}, {most_halved}");
}

/// A block in a world tells how often the long search had to find an end, and a load doesn't make it
/// forget. Never in the usual run of the same throw.
#[test]
fn a_resident_tells_how_often_it_searched_in_full() {
    let config = SplitBlockConfig {
        arm: ratio(15, 1000),
        height: ratio(1, 2),
        notch: ratio(52, 10_000),
        notch_depth: ratio(25, 1000),
        ..usual(ratio(1, 10))
    };
    let arms = with_ball(&config, ratio(185, 10_000)).expect("within limits");
    assert!(arms.coarse_miss(ratio(1, 480)) < SplitArms::MAX_MISS);
    let place = Vec3Fix::new(
        Fix128::ZERO,
        ratio(1, 200) - arms.first_touch(),
        Fix128::ZERO,
    );
    for forced in [false, true] {
        let mut world = PhysicsWorld::new(PhysicsConfig {
            substeps: 8,
            gravity: Vec3Fix::new(Fix128::ZERO, -ratio(981, 100), Fix128::ZERO),
            ..PhysicsConfig::default()
        });
        let mut body = RigidBody::new_dynamic(place, arms.mass());
        body.velocity = Vec3Fix::new(Fix128::ZERO, -ratio(17, 10), Fix128::ZERO);
        let index = world.add_body_with_radius(body, arms.radius());
        let id = world.body_stable_id(index).expect("an id");
        let mut resident = SplitBlockParticipant::new(&config, Vec3Fix::ZERO).expect("in limits");
        resident
            .add_ball(id, arms.mass(), arms.radius(), place)
            .expect("within limits");
        world.add_participant_typed(resident).expect("register");
        let _ = tally::take();
        tally::leave_uncorrected(forced);
        for _ in 0..30 {
            world.step(ratio(1, 60)).expect("a step that is taken");
        }
        tally::leave_uncorrected(false);
        let took = tally::take();
        let told = |world: &mut PhysicsWorld| {
            world
                .with_participant_mut::<SplitBlockParticipant, _>(0, |b| {
                    assert_eq!(b.searched_by_halving(), 0);
                    b.searched_in_full()
                })
                .expect("the block")
        };
        println!(
            "forced {forced}: {} ways up, {} in full",
            took.ways_up, took.in_full
        );
        assert!(took.ways_up > 0);
        if forced {
            assert!(took.in_full >= took.ways_up);
        } else {
            assert_eq!(took.in_full, 0);
        }
        assert_eq!(told(&mut world), u64::from(took.in_full));
        let saved = world.snapshot_world();
        world.restore_world(&saved).expect("its own state");
        assert_eq!(told(&mut world), u64::from(took.in_full));
    }
}

/// A search for a contact that closing in leaves open halves, and the step and the block in its world
/// both say how often. Here closing in is switched off, so that every search ends that way.
#[test]
fn a_contact_found_by_halving_is_counted() {
    let arms = with_ball(&usual(ratio(24, 100)), ratio(185, 10_000)).expect("the usual block");
    let fall = SplitFall::new(&arms, ratio(981, 100), ratio(1, 480)).expect("a short substep");
    for only in [false, true] {
        let mut ball = fall.start(arms.first_touch() - ratio(1, 1000), ratio(17, 10));
        ball.across = ratio(1, 1000);
        let _ = tally::take();
        tally::halve_only(only);
        let mut said = 0;
        for _ in 0..60 {
            said += fall.step(&mut ball, [Fix128::ZERO; 3]).halved;
        }
        tally::halve_only(false);
        let took = tally::take();
        println!(
            "closing in off {only}: {said} by halving of {}",
            took.searches
        );
        assert!(took.searches > 1000 && took.read_off > 100, "{took:?}");
        // a contact at the end of a piece is no search that closes in
        assert!(if only {
            said > 1000 && said <= took.searches
        } else {
            said == 0
        });
    }

    let config = usual(ratio(24, 100));
    let place = Vec3Fix::new(
        Fix128::ZERO,
        ratio(1, 200) - arms.first_touch(),
        Fix128::ZERO,
    );
    let mut world = PhysicsWorld::new(PhysicsConfig {
        substeps: 8,
        gravity: Vec3Fix::new(Fix128::ZERO, -ratio(981, 100), Fix128::ZERO),
        ..PhysicsConfig::default()
    });
    let mut body = RigidBody::new_dynamic(place, arms.mass());
    body.velocity = Vec3Fix::new(Fix128::ZERO, -ratio(17, 10), Fix128::ZERO);
    let index = world.add_body_with_radius(body, arms.radius());
    let id = world.body_stable_id(index).expect("an id");
    let mut resident = SplitBlockParticipant::new(&config, Vec3Fix::ZERO).expect("in limits");
    resident
        .add_ball(id, arms.mass(), arms.radius(), place)
        .expect("within limits");
    world.add_participant_typed(resident).expect("register");
    tally::halve_only(true);
    for _ in 0..6 {
        world.step(ratio(1, 60)).expect("a step that is taken");
    }
    tally::halve_only(false);
    let told = world
        .with_participant_mut::<SplitBlockParticipant, _>(0, |b| b.searched_by_halving())
        .expect("the block");
    println!("the block in a world: {told} by halving");
    let asked = crate::binding_api::split_block_searches(&world, 0);
    assert_eq!(asked, Some([0.0, told as f64]), "as a page reads it");
    assert!(told > 100);
}

/// oracle: the two searches the step did for every contact before, one with the tip kept and one in
/// balance. The same contact comes out where it is read off. From the slit's start down both start
/// from the same ends, so it is the same to the last bit. Above it a search stops within 2⁻³² of the
/// lean, `near`. The opening is then off by `near · R`, contact and tip by `near · (R + C)`, and what
/// the arms hold and press with, a power of the opening of at most 2, by `4 near` of itself.
#[test]
fn a_contact_read_off_is_the_one_both_searches_find() {
    let near = Fix128::from_raw(0, 1 << 32);
    let zero = Fix128::ZERO;
    let mut dice = Dice(20_270_105);
    let kinds = [
        "going, in the slit",
        "going, centre above it",
        "at rest, slit",
        "going, face",
        "at rest, face",
        "going, where the slit begins",
        "going, centre above the top",
    ];
    let (mut of_kind, mut aside_of) = ([0_u32; 7], [0_u32; 7]);
    let (mut blocks, mut read, mut worst) = (0_u32, 0_u32, [zero; 4]);
    while of_kind.iter().any(|n| *n < 300) {
        assert!(blocks < 20_000, "{of_kind:?}");
        let arm = dice.roll(4000, 20_000);
        let notch = dice.roll(1000, arm * 19 / 20);
        let notch_depth = notch * dice.roll(30, 400) / 100;
        let config = SplitBlockConfig {
            arm: ratio(arm, 1_000_000),
            notch: ratio(notch, 1_000_000),
            notch_depth: ratio(notch_depth, 1_000_000),
            cut: ratio(notch_depth + arm * dice.roll(6, 15), 1_000_000),
            height: Fix128::from_int(4),
            stiffness: Fix128::from_int(dice.roll(1, 70) * 1_000_000_000),
            toughness: Fix128::from_int(dice.roll(50, 2000)),
            ..usual(zero)
        };
        let radius = ratio(notch * dice.roll(102, 600) / 100, 1_000_000);
        let Some(arms) = with_ball(&config, radius) else {
            continue;
        };
        blocks += 1;
        let aside = if blocks % 4 == 0 {
            zero
        } else {
            config.notch * ratio(dice.roll(1, 999), 1000)
        };
        let count = Cell::new(0);
        let Some(slit) = arms.in_the_slit(aside, &count) else {
            continue;
        };
        if aside.is_zero() {
            assert_eq!(arms.slit, Some(slit));
        }
        for i in 0..20 {
            // half of them about the notch's end, where the contact changes its piece
            let down = if i % 2 == 0 {
                config.notch_depth - radius * ratio(dice.roll(-100, 1000), 1000)
            } else {
                config.notch_depth
                    + (config.cut - config.notch_depth) * ratio(dice.roll(0, 999), 1000)
            };
            let first = -radius;
            if down <= first {
                continue;
            }
            let place = [aside, first];
            let searched = arms.grip(down, config.cut, place, None, &count);
            let _ = tally::take();
            let found = arms.grip(down, config.cut, place, Some(&slit), &count);
            let took = tally::take();
            read += took.read_off;
            let balanced = arms.balanced_tip(down, aside, None, &count);
            let told = arms.balanced_tip(down, aside, Some(&slit), &count);
            let goes = searched.tip > config.cut;
            let (depth, ..) = arms.search(
                down,
                if goes { None } else { Some(config.cut) },
                arms.limit(aside),
                aside,
                &count,
            );
            // where the slit begins the lean jumps, and a contact stays there for a stretch of the way
            let corner = (depth - config.notch_depth).abs() < ratio(1, 1_000_000_000_000);
            let kind = match (goes, depth >= config.notch_depth) {
                (true, below) if down.is_negative() && (corner || below) => 6,
                (true, _) if corner => 5,
                (true, true) => usize::from(down < config.notch_depth),
                (false, true) => 2,
                (true, false) => 3,
                (false, false) => 4,
            };
            of_kind[kind] += 1;
            aside_of[kind] += u32::from(!aside.is_zero());
            let what = format!(
                "block {blocks}, {}, {down:?} down, {aside:?} aside",
                kinds[kind]
            );
            // a tip within a hair of balance is searched for as before
            let hair = (balanced - config.cut).abs() < ratio(2, 1_000_000_000);
            assert!(
                hair || took.read_off == u32::from(matches!(kind, 0 | 1 | 5)),
                "{what}: {took:?}"
            );
            assert!(
                hair || took.searches == [0, 0, 1, 2, 1, 0, 2][kind],
                "{what}: {took:?}"
            );
            assert_eq!(goes, found.tip > config.cut, "{what}");
            if kind != 1 {
                assert_eq!(found, searched, "{what}");
            }
            let long = near * (radius + slit.arm);
            assert!(
                (told - balanced).abs() <= long,
                "{what}: {told:?}, not {balanced:?}"
            );
            for (i, (a, b, most)) in [
                (found.lean, searched.lean, near),
                (found.tip, searched.tip, long),
                (
                    found.energy,
                    searched.energy,
                    near.double().double() * searched.energy,
                ),
                (
                    found.press,
                    searched.press,
                    near.double().double() * searched.press,
                ),
            ]
            .into_iter()
            .enumerate()
            {
                assert!(
                    (a - b).abs() <= most,
                    "{what}, figure {i}: {a:?}, not {b:?}"
                );
                worst[i] = worst[i].max((a - b).abs());
            }
        }
        assert_eq!(count.get(), 0, "block {blocks}: halved");
    }
    println!(
        "{blocks} blocks, contacts {kinds:?} {of_kind:?}, of them aside {aside_of:?}, read off {read}, \
         lean, tip, energy, press off by {worst:?} at most"
    );
    assert!(aside_of.iter().all(|n| *n > 100), "{aside_of:?}");
    assert!(read >= 600);
}

/// oracle: with `λ` the lean and `C` the arm in balance, `3 W / 2 = λ C`, `W = R / √(1 + λ²)` and
/// `C² = reach · W` in the slit in the middle. At 10 MPa that is a lean of 1.9011 and an arm of
/// 0.3673 R, too short to be read off, at 20 MPa 1.6768 and 0.4582 R. So every contact of the softer
/// block is searched for, as before, in the middle and aside.
#[test]
fn a_short_arm_in_balance_is_never_read_off() {
    for (mega, lean, arm, reads) in [(10, 19_011, 3673, false), (20, 16_768, 4582, true)] {
        let config = SplitBlockConfig {
            arm: ratio(1, 1000),
            height: Fix128::ONE,
            notch: ratio(9, 10_000),
            notch_depth: ratio(2, 1000),
            cut: ratio(2, 10),
            stiffness: Fix128::from_int(mega * 1_000_000),
            toughness: Fix128::from_int(620),
            ..usual(Fix128::ZERO)
        };
        let arms = with_ball(&config, ratio(12, 1000)).expect("within limits");
        let limit = arms.limit(Fix128::ZERO);
        let halved = Cell::new(0);
        let (_, open, found) = arms.search(config.notch_depth, None, limit, Fix128::ZERO, &halved);
        let near = ratio(1, 10_000);
        assert!(
            (found - ratio(lean, 10_000)).abs() < near,
            "{mega}: {found:?}"
        );
        let share = arms.block.balance(open) / arms.radius;
        assert!(
            (share - ratio(arm, 10_000)).abs() < near,
            "{mega}: {share:?}"
        );
        for aside in [Fix128::ZERO, ratio(1, 100_000)] {
            assert_eq!(arms.in_the_slit(aside, &halved).is_some(), reads, "{mega}");
        }
        for across in [Fix128::ZERO, ratio(1, 100_000)] {
            let fall = SplitFall::new(&arms, ratio(981, 100), ratio(1, 480)).expect("short");
            // past where the fresh crack starts to go
            let mut ball = fall.start(config.cut, Fix128::ONE);
            ball.at = SplitPlace::In;
            ball.across = across;
            let _ = tally::take();
            for _ in 0..8 {
                let _ = fall.step(&mut ball, [Fix128::ZERO; 3]);
            }
            let took = tally::take();
            println!(
                "{mega} MPa, {across:?} aside: {} looks, {} read off",
                took.searches, took.read_off
            );
            assert!(took.in_balance + took.read_off > 0, "{mega}: {took:?}");
            assert_eq!(took.read_off > 0, reads, "{mega}: {took:?}");
        }
    }
}

/// What a frame is charged for covers every frame of a list: the usual block and random ones, a ball
/// that is thrown, pushed, set down by hand, both, off the middle, and sliding along. The list shows
/// the largest it found and no bound: a rarer frame may take more.
#[test]
fn no_frame_of_the_list_takes_more_looks_than_are_paid() {
    let (g, zero) = (ratio(981, 100), Fix128::ZERO);
    let mut dice = Dice(20_270_104);
    let mut red = Vec::new();
    for substeps in [4, 5, 6, 8] {
        let count = usize::try_from(substeps).expect("a few");
        let (paid, reads) = (looks_paid(count), reads_paid(count));
        let (mut blocks, mut frames, mut most, mut in_full, mut read) = (0, 0, 0, 0, 0);
        let mut of_kind = [0_u32; 6];
        while blocks < 60 {
            let page = blocks % 2 == 0;
            let kind = blocks / 2 % 6;
            let arm = dice.roll(4000, 20_000);
            let notch = dice.roll(1000, arm * 19 / 20);
            let notch_depth = notch * dice.roll(30, 250) / 100;
            let (config, radius, grams) = if page {
                let config = usual(ratio(dice.roll(200, 260), 1000));
                (config, ratio(185, 10_000), 208)
            } else {
                let config = SplitBlockConfig {
                    arm: ratio(arm, 1_000_000),
                    notch: ratio(notch, 1_000_000),
                    notch_depth: ratio(notch_depth, 1_000_000),
                    cut: ratio(notch_depth + arm * dice.roll(6, 15), 1_000_000),
                    height: Fix128::ONE,
                    stiffness: Fix128::from_int(dice.roll(1, 70) * 1_000_000_000),
                    toughness: Fix128::from_int(dice.roll(50, 2000)),
                    ..usual(ratio(dice.roll(0, 300), 1000))
                };
                let radius = ratio(notch * dice.roll(105, 300) / 100, 1_000_000);
                (config, radius, dice.roll(5, 500))
            };
            let (throw, deep) = (ratio(dice.roll(0, 3000), 1000), dice.roll(5, 60));
            let Ok(arms) =
                SplitBlock::new(&config).and_then(|b| b.with_ball(ratio(grams, 1000), radius))
            else {
                continue;
            };
            let h = ratio(1, 60) / Fix128::from_int(substeps);
            let fall = SplitFall::new(&arms, g, h).expect("a short substep");
            let mut ball = fall.start(arms.first_touch() - ratio(1, 50), throw);
            if kind == 2 || kind == 3 {
                let Some(put) = fall.put(arms.first_touch() + ratio(deep, 1000)) else {
                    continue;
                };
                ball = put;
            } else if kind == 4 {
                ball.across = config.notch * ratio(dice.roll(-50, 50), 100);
            } else if kind == 5 {
                ball.speed_along = ratio(dice.roll(1, 10), 100);
            }
            blocks += 1;
            for frame in 0..40 {
                let _ = tally::take();
                for n in 0..substeps {
                    let pushed = (kind == 1 || kind == 3) && n == 0 && frame % 10 == 4;
                    let push = if pushed {
                        -ratio(dice.roll(1, 30), 10)
                    } else {
                        zero
                    };
                    let _ = fall.step(&mut ball, [push, zero, zero]);
                }
                let took = tally::take();
                of_kind[kind] = of_kind[kind].max(took.searches);
                most = most.max(took.searches);
                read = read.max(took.read_off);
                in_full += took.in_full;
                frames += 1;
            }
        }
        println!(
            "{substeps} substeps: {most} looks and {read} read off, the largest found over {frames} \
             frames, {paid} and {reads} paid, {in_full} \
             ends searched in full, thrown, pushed, by hand, both, off the middle, along {of_kind:?}"
        );
        assert_eq!(frames, 2400);
        // all four are printed before any of them is judged
        if of_kind.iter().any(|n| *n <= 50) {
            red.push(format!(
                "{substeps} substeps, a kind without looks: {of_kind:?}"
            ));
        }
        if usize::try_from(most).expect("a count") > paid {
            red.push(format!("{substeps} substeps: {most} looks, {paid} paid"));
        }
        if read == 0 || usize::try_from(read).expect("a count") > reads {
            red.push(format!(
                "{substeps} substeps: {read} read off, {reads} paid"
            ));
        }
    }
    assert!(red.is_empty(), "{red:#?}");
}

/// Every frame of the timing example, here with its looks: none takes more than are paid for. With
/// `SPLIT_BLOCK_LOOKS` set each frame is printed, for its time to be put beside them.
#[test]
fn the_frames_that_are_timed_take_no_more_looks_than_are_paid() {
    struct Group {
        name: &'static str,
        substeps: i64,
        frames: usize,
        /// Most looks, and the frame that took them
        most: u32,
        at: Option<Frame>,
        /// Most contacts read off
        read: u32,
    }
    struct Count {
        print: bool,
        groups: Vec<Group>,
    }
    impl Watch for Count {
        fn step(&mut self, work: &mut dyn FnMut()) {
            let _ = tally::take();
            work();
        }
        fn after(&mut self, frame: Frame, state: u64) {
            let took = tally::take();
            if self.print {
                let (friction, other) = frame.drop;
                println!(
                    "looks\t{}\t{}\t{friction}\t{other}\t{}\t{}\t{state:016x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    frame.group,
                    frame.substeps,
                    frame.frame,
                    u8::from(frame.held),
                    took.searches,
                    took.in_full,
                    took.in_balance,
                    took.contact.looks,
                    took.ways_up,
                    took.parts,
                    took.read_off
                );
            }
            let now = Some((frame.group, frame.substeps));
            if self.groups.last().map(|g| (g.name, g.substeps)) != now {
                self.groups.push(Group {
                    name: frame.group,
                    substeps: frame.substeps,
                    frames: 0,
                    most: 0,
                    at: None,
                    read: 0,
                });
            }
            let group = self.groups.last_mut().expect("just there");
            group.frames += 1;
            group.read = group.read.max(took.read_off);
            if took.searches > group.most {
                (group.most, group.at) = (took.searches, Some(frame));
            }
        }
    }
    let mut count = Count {
        print: std::env::var_os("SPLIT_BLOCK_LOOKS").is_some(),
        groups: Vec::new(),
    };
    if count.print {
        // the test's name stands in this line already, and a row begins with its first word
        println!();
    }
    every_frame(&mut count);
    assert_eq!(
        count.groups.len(),
        36,
        "nine groups at four counts of substeps"
    );
    for group in count.groups {
        let Group {
            name,
            substeps,
            frames,
            most,
            at,
            read,
        } = group;
        let count = usize::try_from(substeps).expect("a few");
        let (paid, reads) = (looks_paid(count), reads_paid(count));
        println!(
            "paid\t{substeps}\t{paid}\t{reads}\t{name}: {most} looks and {read} read off, the largest \
             found over {frames} frames, {at:?}"
        );
        assert!(
            frames >= 60 && most > 100,
            "{name}: {frames} frames, {most}"
        );
        assert!(
            usize::try_from(most).expect("a count") <= paid,
            "{name}: {most}"
        );
        assert!(
            usize::try_from(read).expect("a count") <= reads,
            "{name}: {read} read off"
        );
    }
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
            assert!(!fall.step(&mut ball, [Fix128::ZERO; 3]).shut);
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
            assert!(!fall.step(&mut ball, [Fix128::ZERO; 3]).shut);
        }
        let took = tally::take();
        assert!(took.halved_alone > 0, "{along} m/s: {took:?}");
    }
}

/// A block inside every other limit whose friction closes only deeper down than the first touch is
/// refused. With that friction put in all the same, the way is shut inside a part of it: the ball
/// stops there, its heat doesn't fall and the step says so. In a separate program of the same step
/// that is the second substep, and the ball stays at 1.50 mm; without the rule it is at 163 mm after
/// twelve.
#[test]
fn friction_that_closes_inside_a_way_stops_the_ball() {
    let of = |friction| SplitBlockConfig {
        arm: ratio(1062, 100_000),
        width: ratio(9669, 1_000_000),
        height: ratio(3277, 10_000),
        notch: ratio(6723, 1_000_000),
        notch_depth: ratio(7546, 1_000_000),
        cut: ratio(1655, 10_000),
        stiffness: Fix128::from_int(549_800_000),
        toughness: ratio(2579, 10),
        ..usual(friction)
    };
    let ball_of = |friction| {
        SplitBlock::new(&of(friction))
            .and_then(|block| block.with_ball(ratio(4146, 1000), ratio(8635, 1_000_000)))
    };
    let friction = ratio(1056, 1000);
    assert_eq!(ball_of(friction).err(), Some(SplitBlockError::Closing));
    let arms = with_friction(ball_of(Fix128::ZERO).expect("without friction"), friction);
    let fall = SplitFall::new(&arms, ratio(981, 100), ratio(1, 240)).expect("a short substep");
    let mut ball = fall.start(arms.first_touch() - ratio(1, 100), ratio(384, 100));
    let total = fall.total(&ball);
    for n in 1..=12 {
        let before = ball.rubbed;
        assert_eq!(
            fall.step(&mut ball, [Fix128::ZERO; 3]).shut,
            n == 2,
            "substep {n}"
        );
        assert!(ball.rubbed >= before, "substep {n}");
    }
    assert!(
        (ball.down - ratio(1_500_133, 1_000_000_000)).abs() < ratio(1, 100_000_000),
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
///
/// oracle for the mark: the row itself says where it is closed, and the places asked are judged by
/// it one by one. The mark is there just when one of them lies in the closed stretch and one behind
/// it where it is open, never on a way that doesn't open again. A stretch that no look meets is
/// counted, as no search by looks can name it.
#[test]
fn a_way_ends_before_every_closed_place_that_was_met() {
    let zero = Fix128::ZERO;
    let mut dice = Dice(20_270_103);
    let long = ratio(1, 50);
    let reach = ratio(3, 5).sqrt();
    let part = |n: i64| long * ratio(n, 1_000_000);
    let (mut rows, mut met_while_closing_in, mut of_old) = (0_u32, 0_u32, 0_u32);
    // ways that open again, those marked, those of which no look met both parts, and those where no
    // single look saw both
    let (mut open_again, mut marked, mut unseen, mut by_many) = (0_u32, 0_u32, 0_u32, 0_u32);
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
        let way = |down: Fix128, barred, open| Way {
            down,
            tip: zero,
            energy: zero,
            rubbed: zero,
            barred,
            open,
        };
        // the nearest closed place met so far
        let met: Cell<Option<Fix128>> = Cell::new(None);
        let looked = RefCell::new(Vec::new());
        let places: RefCell<Vec<[Fix128; 4]>> = RefCell::new(Vec::new());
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
            places.borrow_mut().push(asked);
            let open = asked.into_iter().rev().find(|p| !closed(*p));
            let owes = if first.is_some() {
                Fix128::from_int(1_000_000_000_000)
            } else {
                scale * (bent(place) - bent(paid))
            };
            (way(place, first, open), owes)
        };
        let (next, owes) = look(long);
        if owes <= zero {
            continue;
        }
        rows += 1;
        let start = way(zero, None, None);
        let (end, mark) = end_of_way([&start, &next], [-scale * bent(paid), owes], look);
        let end = end.down;
        let inside = |p: &Fix128| from <= *p && *p <= to;
        let behind = |p: &Fix128| to < *p && *p < again;
        let both = {
            let asked = places.borrow();
            let whole: Vec<Fix128> = asked.iter().flatten().copied().collect();
            let single = asked
                .iter()
                .any(|four| four.iter().any(inside) && four.iter().any(behind));
            let both = whole.iter().any(inside) && whole.iter().any(behind);
            by_many += u32::from(both && !single);
            both
        };
        let opens = to < again.min(long);
        assert_eq!(mark, both, "row {n}");
        assert!(opens || !mark, "row {n}: it never opens again");
        open_again += u32::from(opens);
        marked += u32::from(mark);
        unseen += u32::from(opens && !mark);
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
    println!(
        "ways that open again {open_again}, marked {marked}, {by_many} of them by more than one \
         look, met by no look or only in part {unseen}"
    );
    assert!(marked > 5000 && by_many > 1000, "{marked} {by_many}");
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
        assert!(
            !fall
                .step(&mut ball, [push, Fix128::ZERO, Fix128::ZERO])
                .shut
        );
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
