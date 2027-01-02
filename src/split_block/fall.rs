//! The step of a ball in a [`SplitBlock`](super::SplitBlock).
//!
//! # MODEL: a way that is paid for
//!
//! - **方程式 (equations)**: for the whole substep `h` the count `v²/2 − g s + g h v/2`, plus what
//!   the arms hold, what was split, rubbed away and lost, and a store, all over the mass, stays
//!   the same. `v` is the shown speed, way over `h`, and `s` the depth of the centre. The ball goes
//!   its free way `h (v + g h)` or to the first place on it that isn't paid for. What is left of
//!   the count there is lost.
//!   The store holds at most two units, `m (g h)² / 8` each: the most that standing still can
//!   ask for. One is for standing still after a way up, one for starting down again. It is filled
//!   from the ball's own motion alone, never by a debt.
//!   The ball is held when friction can hold the ball and it would stop within this substep.
//!   Off the middle the sideways way is the mean of the two speeds and the push is the slope of
//!   the energy between the two places. The swing about the middle goes on, no damping is added.
//!   What the arms hold, how they press and when the crack goes on is in the MODEL section of
//!   [`split_block`](super).
//! - **単位 (units)**: metres, kilograms, seconds, joules, newtons.
//! - **保存則 (conservation)**: [`SplitFall::total`] is the same after every step.
//! - **適用範囲 (range)**: a ball that nobody pushes from the first touch on, `h` at most 1/240 s and
//!   unchanged while it touches.
//! - **近似 (approximations)**: on a way up whose push changes, 32 places are looked at, and
//!   a narrower stretch that is paid for can be missed. A coarse sum picks the place and the end,
//!   and the full sum sets the end right to 2⁻⁴⁸ m, or to `h` · 2⁻³⁹ m/s if that is less. Off the
//!   middle the last figures grow along the way: a start moved by 1e-13 m can part by more than
//!   1e-10 m before the drop ends, so the far end of such a drop isn't predicted to its last
//!   figures. The place of a stop depends on where in its substep it falls, so a finer `h` can miss
//!   more in a single drop.
//!   Friction that closes on the way (`μ T ≥ 1`) ends the way before that place. Each part of a
//!   way is looked at in four places, and again while its end is looked for. A closed stretch that
//!   lies between all the places asked isn't seen: the ball passes it and the heat of rubbing can
//!   come out too small, never negative. In the usual block with a friction of 0.20 to 0.26
//!   nothing closes.
//! - **検証 (validation)**: `tests/analytic_split_fall.rs`, where
//!   `the_step_gives_the_figures_of_a_separate_program` holds the step against a program of its own
//!   and `a_ball_shut_in_on_the_way_stops_there_and_it_is_said` the closing. The ends of the
//!   searches: `a_way_up_ends_where_halving_and_the_whole_scan_find_it`,
//!   `a_drop_goes_as_with_halving_alone`,
//!   `a_way_ends_before_every_closed_place_that_was_met`.
//! - **段 (tiers)**: L0 only.

use super::{close_in, Grip, Slit, SplitArms, SplitBend, SplitBlockError, LAST, STEEPEST_ASIDE};
use crate::math::Fix128;
use core::cell::Cell;

/// Parts of a piece of the way in which a place that isn't paid for is looked for.
const PARTS: usize = 8;
const _: () = assert!(PARTS == 8, "a part of a piece is written as 1/8 below");
/// Pieces a way can have: four ends of pieces of the edge, the start of the crack and its own end.
const PIECES: usize = 6;
/// Rounds of the search for the end of a way.
const ROUNDS: u32 = 60;
/// Rounds of the search for the start of the crack.
const CRACK_ROUNDS: u32 = 50;
/// The ends of a search for a place close in until they are this near each other (m), 2⁻³⁴.
const NEAR: Fix128 = Fix128::from_raw(0, 1 << 30);
/// Places looked at on a way up that starts unpaid.
const SCAN: i64 = 32;
/// How near the end of a way up is to the last place that is paid for, and a place sideways to where
/// the forces balance, at most: 2⁻⁴⁸ m. See [`SplitFall::fine`].
const FINE: Fix128 = Fix128::from_raw(0, 1 << 16);
/// The same over the length of a substep: 2⁻³⁹ m/s.
const FINE_SPEED: Fix128 = Fix128::from_raw(0, 1 << 25);
/// Times the end of a way up is set right by the full sum, before it is looked for by that sum alone.
const CORRECTIONS: u32 = 12;
/// Times a way or a bracket may grow.
const GROWTH: u32 = 64;
/// The force (N) that stands for a jammed ball, which no force moves.
const FIRM: i64 = 9_000_000_000;
/// The rubbing (J) that stands for a way no force can go.
const BARRED: i64 = 1_000_000_000_000;

/// Where a ball is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitPlace {
    /// Above the block, not in it before.
    Free,
    /// In the block. Thrown out upwards it stays so.
    In,
    /// At rest, held by friction.
    Held,
    /// Jammed at the first touch.
    Jammed,
    /// Jammed at the first touch, off the middle.
    JammedAside,
    /// Left the block sideways, along its width.
    Off,
    /// Came down beside it.
    Missed,
    /// The block fell apart and let it go.
    Through,
}

/// What a substep has to say beside where the ball is now.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[must_use]
pub struct SplitSaid {
    /// Friction closed at a place asked on a part of the way, and was open at one further on.
    pub shut: bool,
    /// Ends of a way up that the corrected coarse sum didn't settle on, so that every place was
    /// asked by the full sum. That finds the same end and takes several times as long.
    pub in_full: u32,
    /// Places of contact that closing in didn't find in its 64 rounds, so that halving found them.
    pub halved: u32,
}

/// A ball in the block, or above it, and everything that was booked for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitBall {
    /// Where it is.
    pub at: SplitPlace,
    /// Depth of the centre under the block's top (m).
    pub down: Fix128,
    /// Place of the centre across the slit, 0 in the middle (m).
    pub across: Fix128,
    /// Place of the centre along the width, 0 in the middle (m).
    pub along: Fix128,
    /// Shown speed down (m/s).
    pub speed_down: Fix128,
    /// Speed across the slit at the end of the substep (m/s). The way over `h` is its mean over the
    /// substep.
    pub speed_across: Fix128,
    /// Shown speed along the width (m/s).
    pub speed_along: Fix128,
    /// Depth of the crack's tip (m).
    pub tip: Fix128,
    /// What is set aside of the ball's motion (J).
    pub store: Fix128,
    /// What splitting took (J).
    pub split: Fix128,
    /// What rubbed away (J).
    pub rubbed: Fix128,
    /// What was lost otherwise (J).
    pub lost: Fix128,
    /// What others gave: pushes, a hand (J).
    pub others: Fix128,
}

/// A block, its ball, gravity and the length of a substep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitFall {
    arms: SplitArms,
    gravity: Fix128,
    substep: Fix128,
}

/// The edge as a ball at one place across the slit meets it.
#[derive(Clone, Copy)]
struct Edge {
    /// Depth of the centre at the first touch
    first: Fix128,
    /// Lean there
    lean: Fix128,
    /// Depths of the centre where the contact can change its piece
    joints: [Fix128; 4],
    /// The contact in the slit while the crack goes, once it was looked for
    slit: Option<Slit>,
}

/// A way to a place: the tip, the arms' energy and the rubbing when the ball gets there.
#[derive(Clone, Copy)]
pub(super) struct Way {
    pub(super) down: Fix128,
    pub(super) tip: Fix128,
    pub(super) energy: Fix128,
    pub(super) rubbed: Fix128,
    /// The first place asked at which friction closes: the way ends before it
    pub(super) barred: Option<Fix128>,
    /// The farthest place asked at which it is open
    pub(super) open: Option<Fix128>,
}

/// A place on a way up: how far up it is, what rubs on the way there by a coarse sum, and what that
/// way is short of.
#[derive(Clone, Copy)]
struct Rise {
    by: Fix128,
    rubbed: Fix128,
    owes: Fix128,
}

/// The places on a way, in order.
struct Places {
    list: [Fix128; PARTS * PIECES],
    count: usize,
}

impl Places {
    fn iter(&self) -> impl Iterator<Item = Fix128> + '_ {
        self.list.iter().take(self.count).copied()
    }
}

/// One substep of one ball.
struct Substep<'a> {
    fall: &'a SplitFall,
    ball: &'a mut SplitBall,
    edge: Edge,
    /// Friction up and down: less than the block's while the ball slides along the width
    friction: Fix128,
    /// What the arms held at the start
    held: Fix128,
    /// Whether the others changed the speed down
    struck: bool,
    /// Whether friction closed on a part of a way down and opened again further on
    shut: Cell<bool>,
    /// Ends of a way up that were looked for by the full sum alone
    in_full: Cell<u32>,
    /// Searches for a contact that had to halve
    halved: &'a Cell<u32>,
}

fn square(x: Fix128) -> Fix128 {
    x * x
}

/// `magnitude`, below 0 if `sign` is.
fn signed(magnitude: Fix128, sign: Fix128) -> Fix128 {
    if sign.is_negative() {
        -magnitude
    } else {
        magnitude
    }
}

/// `√(a² + b²)` for two numbers of 0 or more, without squares that are too small to write.
fn both(a: Fix128, b: Fix128) -> Fix128 {
    let most = a.max(b);
    most * (Fix128::ONE + square(a.min(b) / most)).sqrt()
}

/// The last place that is paid for between two, of which the first is and the second isn't. `owed` is
/// what each is short of, and `look` goes from the first to a place and says the same of it. Also
/// whether friction closes on the way and opens again: whether the nearest closed place of all looks
/// comes before the farthest open one.
///
/// Friction that closes ends a way at a jump, which only halving finds to the last place. The
/// nearest closed place that any look has met is the far end from then on: a closed stretch can slip
/// between the places that another look asks.
pub(super) fn end_of_way(
    [at, next]: [&Way; 2],
    owed: [Fix128; 2],
    look: impl Fn(Fix128) -> (Way, Fix128),
) -> (Way, bool) {
    let zero = Fix128::ZERO;
    let closed = Cell::new(next.barred);
    let open = Cell::new(next.open);
    let meet = |way: &Way| {
        open.set(open.get().max(way.open));
        if let Some(place) = way.barred {
            closed.set(Some(
                closed.get().map_or(place, |nearest| nearest.min(place)),
            ));
        }
    };
    let opens_again = || closed.get().is_some_and(|near| Some(near) < open.get());
    let long = next.down - at.down;
    if owed[0] <= zero && long > zero && closed.get().is_none() {
        // counted back from `next`, so that the value falls
        let unpaid = |back| {
            let (way, owes) = look(next.down - back);
            meet(&way);
            owes
        };
        let back = close_in(unpaid, [(zero, owed[1]), (long, owed[0])], NEAR, ROUNDS);
        if let Some(mut back) = back.filter(|_| closed.get().is_none()) {
            // never a place that isn't paid for
            let mut more = Fix128::from_raw(0, 1 << 8);
            #[cfg(all(test, feature = "std"))]
            super::tally::asked_back();
            loop {
                if long <= back {
                    return (*at, opens_again());
                }
                let (way, owes) = look(next.down - back);
                meet(&way);
                if owes <= zero {
                    return (way, opens_again());
                }
                if closed.get().is_some() {
                    break;
                }
                #[cfg(all(test, feature = "std"))]
                super::tally::stepped_back();
                back = back + more;
                more = more.double().double();
            }
        }
    }
    #[cfg(all(test, feature = "std"))]
    super::tally::halved_alone();
    let (mut low, mut high) = (at.down, closed.get().unwrap_or(next.down));
    for _ in 0..ROUNDS {
        let middle = (low + high).half();
        let (way, owes) = look(middle);
        meet(&way);
        if owes <= zero {
            low = middle;
        } else {
            high = way.barred.unwrap_or(middle);
            if high <= low {
                low = at.down;
            }
        }
    }
    let end = if low == at.down { *at } else { look(low).0 };
    (end, opens_again())
}

/// The last way up that is paid for between two, of which the first is and the second isn't, each
/// with what it is short of. `look` goes a way and says the same of it. `None` if that is no way.
fn last_way_up(
    low: (Fix128, Fix128),
    high: (Fix128, Fix128),
    look: impl Fn(Fix128) -> (Way, Fix128),
) -> Option<Way> {
    let zero = Fix128::ZERO;
    // counted back from `high`, so that the value falls
    let ends = [(zero, high.1), (high.0 - low.0, low.1)];
    let mut by = if let Some(back) = close_in(|back| look(high.0 - back).1, ends, NEAR, ROUNDS) {
        high.0 - back
    } else {
        let (mut paid, mut owed) = (low.0, high.0);
        for _ in 0..ROUNDS {
            let middle = (paid + owed).half();
            if look(middle).1 <= zero {
                paid = middle;
            } else {
                owed = middle;
            }
        }
        paid
    };
    // never a way that isn't paid for
    let mut more = Fix128::from_raw(0, 1 << 8);
    while by > low.0 {
        let (way, owes) = look(by);
        if owes <= zero {
            return Some(way);
        }
        by = by - more;
        more = more.double().double();
    }
    (low.0 > zero).then(|| look(low.0).0)
}

impl SplitBall {
    /// At rest over the block, nothing booked.
    pub(super) const fn resting(down: Fix128) -> Self {
        let zero = Fix128::ZERO;
        Self {
            at: SplitPlace::Free,
            down,
            across: zero,
            along: zero,
            speed_down: zero,
            speed_across: zero,
            speed_along: zero,
            tip: zero,
            store: zero,
            split: zero,
            rubbed: zero,
            lost: zero,
            others: zero,
        }
    }
}

/// What a ball above the block brings into the next substep.
pub(super) struct Approach {
    /// The speed a free fall from rest over the same height would touch with (m/s)
    pub(super) speed: Fix128,
    /// The farthest that substep can carry it (m)
    pub(super) way: Fix128,
}

impl SplitPlace {
    /// A word for it.
    #[must_use]
    pub const fn word(self) -> &'static str {
        match self {
            Self::Free => "free",
            Self::In => "in",
            Self::Held => "held",
            Self::Jammed => "jammed",
            Self::JammedAside => "aside",
            Self::Off => "off",
            Self::Missed => "missed",
            Self::Through => "through",
        }
    }
}

impl SplitArms {
    /// Depth of the centre at the first touch, `across` off the middle (m).
    pub(super) fn first_at(&self, across: Fix128) -> Fix128 {
        self.edge(across).first
    }

    /// What the arms hold with the ball where it is (J).
    pub(super) fn energy_with(&self, ball: &SplitBall) -> Fix128 {
        self.grip_of(ball, &Cell::new(0)).energy
    }

    /// How the arms are bent with the ball where it is, `None` if they hold nothing.
    pub(super) fn bend_with(&self, ball: &SplitBall) -> Option<SplitBend> {
        let grip = self.grip_of(ball, &Cell::new(0));
        let zero = Fix128::ZERO;
        (grip.arm > zero).then(|| SplitBend {
            depth: grip.depth,
            left: (grip.open - ball.across).max(zero),
            right: (grip.open + ball.across).max(zero),
            length: grip.arm,
        })
    }

    /// Depth of the tip in balance with the ball where it is, or the tip there is if it is deeper.
    pub(super) fn tip_with(&self, ball: &SplitBall) -> Fix128 {
        self.grip_of(ball, &Cell::new(0)).tip
    }

    fn edge(&self, across: Fix128) -> Edge {
        let (a, zero) = (self, Fix128::ZERO);
        let c = &a.block.config;
        let radius = a.radius;
        let face = c.notch / c.notch_depth;
        let slant = (Fix128::ONE + square(face)).sqrt();
        // the ball lies square on the face this far below its centre
        let square_on = radius * face / slant;
        let (first, lean) = if across.is_zero() {
            (a.first, a.steepest - Fix128::ONE)
        } else {
            let room = c.notch - across.abs();
            let on_face = c.notch_depth * (room / c.notch) - radius * slant / face;
            let steepest = Fix128::from_int(STEEPEST_ASIDE);
            if room <= zero {
                (-radius, steepest)
            } else if on_face + square_on > zero {
                (on_face, face)
            } else {
                let rise = (square(radius) - square(room)).max(zero).sqrt();
                (-rise, (rise / room).min(steepest))
            }
        };
        let mut joints = [first, -square_on, c.notch_depth - square_on, c.notch_depth];
        joints.sort_unstable();
        Edge {
            first,
            lean,
            joints,
            slit: if across.is_zero() { self.slit } else { None },
        }
    }

    /// The arms' hold on the ball at `down` with the tip at `tip` before; nothing once it has left.
    fn grip_at(
        &self,
        ball: &SplitBall,
        edge: &Edge,
        [down, tip]: [Fix128; 2],
        halved: &Cell<u32>,
    ) -> Grip {
        let gone = matches!(
            ball.at,
            SplitPlace::Off | SplitPlace::Missed | SplitPlace::Through
        );
        let down = if gone { edge.first } else { down };
        let place = [ball.across.abs(), edge.first];
        self.grip(down, tip, place, edge.slit.as_ref(), halved)
    }

    fn grip_of(&self, ball: &SplitBall, halved: &Cell<u32>) -> Grip {
        let edge = self.edge(ball.across);
        self.grip_at(ball, &edge, [ball.down, ball.tip], halved)
    }
}

impl SplitFall {
    /// What `ball` brings into the next substep with a push of `push` down, its store given back.
    pub(super) fn approach(&self, ball: &SplitBall, push: Fix128) -> Approach {
        let (g, h) = (self.gravity, self.substep);
        let speed = ball.speed_down + push;
        let count = self.count(speed) + ball.store / self.arms.mass;
        let half = (g * h).half();
        let root = (square(half) + count.double()).sqrt();
        let height = self.arms.first_at(ball.across) - ball.down;
        Approach {
            speed: (count + g * height).double().sqrt(),
            way: h * (half + signed(root, speed + half)),
        }
    }

    /// A ball falls under `gravity` (m/s², downwards) onto the block, in substeps of `substep` (s).
    ///
    /// # Errors
    ///
    /// [`SplitBlockError::Gravity`] and [`SplitBlockError::Substep`]. A substep is compared with
    /// 1/240 s exactly: a frame of 1/60 s in 4 parts is that or a last place less.
    pub fn new(
        arms: &SplitArms,
        gravity: Fix128,
        substep: Fix128,
    ) -> Result<Self, SplitBlockError> {
        if gravity <= Fix128::ZERO || gravity > Fix128::from_int(1000) {
            return Err(SplitBlockError::Gravity);
        }
        if substep < Fix128::from_ratio(1, 100_000) || substep > Fix128::from_ratio(1, 240) {
            return Err(SplitBlockError::Substep);
        }
        Ok(Self {
            arms: *arms,
            gravity,
            substep,
        })
    }

    /// Two units (J): the most the store holds.
    #[must_use]
    pub fn store(&self) -> Fix128 {
        self.arms.mass * square(self.gravity * self.substep) / Fix128::from_int(4)
    }

    /// A ball above the fresh block, with its centre at `down` and a speed of `speed` downwards.
    #[must_use]
    pub const fn start(&self, down: Fix128, speed: Fix128) -> SplitBall {
        SplitBall {
            speed_down: speed,
            tip: self.arms.block.config.cut,
            ..SplitBall::resting(down)
        }
    }

    /// The ball let go by a hand with its centre at `down` in the middle of the fresh block. The
    /// hand opens the arms, splits the block up to balance and fills the store, and pays for it.
    /// `None` where [`SplitArms::may_let_go`] says no. Without a world this is the way to begin with
    /// such a ball: [`Self::start`] makes one that comes from above.
    #[must_use]
    pub fn put(&self, down: Fix128) -> Option<SplitBall> {
        self.put_at(down, Fix128::ZERO, self.arms.block.config.cut)
    }

    /// [`Self::put`] at `along` the width of a block whose crack is at `tip`.
    pub(super) fn put_at(&self, down: Fix128, along: Fix128, tip: Fix128) -> Option<SplitBall> {
        let mut ball = SplitBall {
            along,
            tip,
            ..SplitBall::resting(down)
        };
        if !self.arms.may_let_go(down, ball.tip) {
            return None;
        }
        let grip = self.grip(&ball, &Cell::new(0));
        ball.split = self.splitting(grip.tip - ball.tip);
        ball.tip = grip.tip;
        ball.at = SplitPlace::In;
        ball.store = self.store();
        ball.others = grip.energy + ball.split + ball.store;
        Some(ball)
    }

    /// What doesn't change from step to step (J): motion and height, what the arms hold, and all
    /// that was booked, less what the others gave.
    #[must_use]
    pub fn total(&self, ball: &SplitBall) -> Fix128 {
        let across = square(ball.speed_across) + square(ball.speed_along);
        let motion = self.count(ball.speed_down) - self.gravity * ball.down + across.half();
        self.arms.mass * motion
            + self.grip(ball, &Cell::new(0)).energy
            + ball.split
            + ball.rubbed
            + ball.lost
            + ball.store
            - ball.others
    }

    /// One substep. `push` is what the others changed of the speed since the last one: down,
    /// across and along (m/s).
    ///
    /// Where friction closes, `μ T ≥ 1`, no force brings the ball on, and its way ends before that
    /// place. [`SplitSaid::shut`] says if a part of the way was seen to close and to open again.
    /// [`with_ball`](super::SplitBlock::with_ball) rules that out for a ball that doesn't slide
    /// along the width. One that does takes its friction back while it slows down. The law wasn't
    /// compared there.
    ///
    /// Each part is looked at in four places, and again while its end is looked for. A closed
    /// stretch between all the places asked isn't seen: the ball passes it, and rubs off less there
    /// than it would.
    pub fn step(&self, ball: &mut SplitBall, push: [Fix128; 3]) -> SplitSaid {
        let [down, across, along] = push;
        self.struck_by(
            ball,
            square(ball.speed_along + along) - square(ball.speed_along),
        );
        ball.speed_along = ball.speed_along + along;
        match ball.at {
            SplitPlace::Off | SplitPlace::Through | SplitPlace::Missed => {
                self.fly(ball, down, across);
                return SplitSaid::default();
            }
            SplitPlace::Jammed | SplitPlace::JammedAside => {
                let motion = square(ball.speed_across) + square(ball.speed_along);
                ball.lost = ball.lost + self.arms.mass * motion.half();
                ball.speed_across = Fix128::ZERO;
                ball.speed_along = Fix128::ZERO;
                return SplitSaid::default();
            }
            SplitPlace::Free | SplitPlace::In | SplitPlace::Held => {}
        }
        let halved = Cell::new(0);
        let said = |halved: &Cell<u32>| SplitSaid {
            halved: halved.get(),
            ..SplitSaid::default()
        };
        let above = ball.down <= self.edge(ball.across).first;
        self.sideways(ball, across, &halved);
        let mut edge = self.edge(ball.across);
        if ball.at == SplitPlace::Held {
            if self.holds(ball, down, &halved) {
                let motion = square(ball.speed_along).half();
                ball.rubbed = ball.rubbed + self.arms.mass * motion;
                ball.speed_along = Fix128::ZERO;
                ball.speed_down = Fix128::ZERO;
                return said(&halved);
            }
            ball.at = SplitPlace::In;
        }
        let c = &self.arms.block.config;
        let free = self.substep * (ball.speed_down + down + self.gravity * self.substep);
        let outside = ball.down <= edge.first;
        if outside
            && ball.at != SplitPlace::In
            && (ball.along.abs() > c.width.half() || ball.across.abs() > c.arm)
            && ball.down + free > edge.first
        {
            ball.at = SplitPlace::Missed;
            self.fly(ball, down, Fix128::ZERO);
            return said(&halved);
        }
        if above && !outside {
            // it got to the touch sideways: what its motion is short of standing still goes into
            // the store, and the others pay for it
            let count = self.count(ball.speed_down) + ball.store / self.arms.mass;
            ball.at = SplitPlace::In;
            if count.is_negative() {
                let short = self.arms.mass * count;
                ball.others = ball.others - short;
                ball.store = ball.store - short;
            }
        }
        if edge.slit.is_none() && (!outside || ball.down + free > edge.first) {
            // the place aside stays for the whole way down, and with it this contact
            edge.slit = self.arms.in_the_slit(ball.across.abs(), &halved);
        }
        // friction goes against the slip: down along the arm, which gives way outwards, and along
        // the width
        let (share_down, share_along) = self.shares(ball, &edge, &halved);
        let mut keep = Fix128::ZERO;
        let aside = !(ball.across.is_zero() && ball.speed_across.is_zero());
        if outside && aside && ball.down + free <= edge.first {
            // off the middle it can come back to the touch sideways, so the store stays with it
            core::mem::swap(&mut keep, &mut ball.store);
        }
        let from = ball.down;
        let mut way = Substep {
            fall: self,
            held: self
                .arms
                .grip_at(ball, &edge, [ball.down, ball.tip], &halved)
                .energy,
            ball: &mut *ball,
            edge,
            friction: c.friction * share_down,
            struck: !down.is_zero(),
            shut: Cell::new(false),
            in_full: Cell::new(0),
            halved: &halved,
        };
        way.run(down);
        let (shut, in_full) = (way.shut.get(), way.in_full.get());
        ball.store = ball.store + keep;
        if ball.at == SplitPlace::Jammed && !ball.across.is_zero() {
            ball.at = SplitPlace::JammedAside;
        }
        if ball.at == SplitPlace::Held && !self.holds(ball, Fix128::ZERO, &halved) {
            ball.at = SplitPlace::In;
        }
        let inside = matches!(
            ball.at,
            SplitPlace::In | SplitPlace::Held | SplitPlace::Free
        );
        if inside && !ball.speed_along.is_zero() {
            self.slide(ball, from, [share_down, share_along], &halved);
        }
        SplitSaid {
            shut,
            in_full,
            ..said(&halved)
        }
    }

    /// How near a search comes to the end of a way up and to the balance sideways (m). A way is
    /// divided by the substep for the speed, so a short substep asks for more.
    fn fine(&self) -> Fix128 {
        FINE.min(self.substep * FINE_SPEED)
    }

    /// `v²/2 + g h v/2`, motion for each kilogram as the step counts it.
    fn count(&self, speed: Fix128) -> Fix128 {
        (square(speed) + self.gravity * self.substep * speed).half()
    }

    /// What splitting a length takes (J).
    fn splitting(&self, length: Fix128) -> Fix128 {
        let c = &self.arms.block.config;
        c.toughness * c.width * length
    }

    /// Books twice the change of motion for each kilogram under the others.
    fn struck_by(&self, ball: &mut SplitBall, twice: Fix128) {
        ball.others = ball.others + self.arms.mass * twice.half();
    }

    fn edge(&self, across: Fix128) -> Edge {
        self.arms.edge(across)
    }

    fn grip(&self, ball: &SplitBall, halved: &Cell<u32>) -> Grip {
        self.arms.grip_of(ball, halved)
    }

    /// A ball that has left the block falls freely.
    fn fly(&self, ball: &mut SplitBall, down: Fix128, across: Fix128) {
        let h = self.substep;
        self.struck_by(
            ball,
            square(ball.speed_across + across) - square(ball.speed_across),
        );
        ball.speed_across = ball.speed_across + across;
        ball.across = ball.across + h * ball.speed_across;
        ball.along = ball.along + h * ball.speed_along;
        self.change_down(ball, down);
        ball.speed_down = ball.speed_down + self.gravity * h;
        ball.down = ball.down + h * ball.speed_down;
    }

    /// The others change the speed down.
    fn change_down(&self, ball: &mut SplitBall, by: Fix128) {
        let speed = ball.speed_down + by;
        let more = self.count(speed) - self.count(ball.speed_down);
        ball.others = ball.others + self.arms.mass * more;
        ball.speed_down = speed;
    }

    /// Across the slit at a fixed depth, the tip kept; then the tip goes to balance.
    fn sideways(&self, ball: &mut SplitBall, push: Fix128, halved: &Cell<u32>) {
        let (a, h) = (&self.arms, self.substep);
        let zero = Fix128::ZERO;
        self.struck_by(
            ball,
            square(ball.speed_across + push) - square(ball.speed_across),
        );
        let speed = ball.speed_across + push;
        ball.speed_across = speed;
        let from = ball.across;
        if from.is_zero() && speed.is_zero() {
            return;
        }
        let before = self.grip(ball, halved).energy;
        // the way over h is the mean of the two speeds, and the push the slope of the energy
        let near = Fix128::from_ratio(1, 1_000_000_000);
        let over = |to: Fix128| {
            let way = to - from;
            let push = if way.abs() > near {
                (a.swing(ball.down, ball.tip, to, halved).0 - before) / way
            } else {
                a.swing(ball.down, ball.tip, (to + from).half(), halved).1
            };
            (a.mass * (way / h - speed)).double() / h + push
        };
        let free = from + h * speed;
        let micro = Fix128::from_ratio(1, 1_000_000);
        let (mut low, mut high) = (free - micro, free + micro);
        let (mut at_low, mut at_high) = (over(low), over(high));
        for _ in 0..GROWTH / 2 {
            if at_low <= zero {
                break;
            }
            let more = (high - low).double();
            (high, at_high) = (low, at_low);
            low = low - more;
            at_low = over(low);
        }
        for _ in 0..GROWTH / 2 {
            if at_high > zero {
                break;
            }
            let more = (high - low).double();
            (low, at_low) = (high, at_high);
            high = high + more;
            at_high = over(high);
        }
        // counted back from `high`, so that the value falls
        let ends = [(zero, at_high), (high - low, at_low)];
        let found = close_in(|back| over(high - back), ends, self.fine(), ROUNDS + 10);
        let to = if let Some(back) = found {
            high - back
        } else {
            for _ in 0..ROUNDS + 10 {
                let to = (low + high).half();
                if over(to) > zero {
                    high = to;
                } else {
                    low = to;
                }
            }
            (low + high).half()
        };
        let after = ((to - from) / h).double() - speed;
        let held = a.swing(ball.down, ball.tip, to, halved).0;
        ball.lost = ball.lost + a.mass * (square(speed) - square(after)).half() + before - held;
        ball.across = to;
        ball.speed_across = after;
        let grip = self.grip(ball, halved);
        let split = self.splitting(grip.tip - ball.tip);
        ball.lost = ball.lost + held - grip.energy - split;
        ball.split = ball.split + split;
        ball.tip = grip.tip;
    }

    /// Whether friction holds the ball against its weight, a push `down` and its slide along the
    /// width.
    fn holds(&self, ball: &SplitBall, down: Fix128, halved: &Cell<u32>) -> bool {
        let (one, zero) = (Fix128::ONE, Fix128::ZERO);
        let (mass, h) = (self.arms.mass, self.substep);
        let grip = self.grip(ball, halved);
        if grip.press <= zero {
            return false;
        }
        let across = grip.press.double();
        let load = mass * (self.gravity + down / h) / across;
        let rest = one + load * grip.lean;
        if rest <= zero {
            return false;
        }
        let needed = (load - grip.lean) / rest;
        let square_on = one - needed * grip.lean;
        if square_on <= zero {
            return false;
        }
        let slant = (one + square(grip.lean)).sqrt();
        let slide = mass * ball.speed_along.abs() / h * square_on / (across * slant);
        both(needed.abs(), slide) <= self.arms.block.config.friction
    }

    /// The parts of friction that go against the way down and along the width.
    fn shares(&self, ball: &SplitBall, edge: &Edge, halved: &Cell<u32>) -> (Fix128, Fix128) {
        let along = ball.speed_along.abs();
        if along.is_zero() {
            return (Fix128::ONE, Fix128::ZERO);
        }
        let lean = if ball.down <= edge.first {
            edge.lean
        } else {
            self.arms
                .grip_at(ball, edge, [ball.down, ball.tip], halved)
                .lean
        };
        let slip = (ball.speed_down + self.gravity * self.substep).abs()
            * (Fix128::ONE + square(lean)).sqrt();
        let whole = both(slip, along);
        (slip / whole, along / whole)
    }

    /// The way along the width, after the way down from `from`.
    fn slide(
        &self,
        ball: &mut SplitBall,
        from: Fix128,
        [down, along]: [Fix128; 2],
        halved: &Cell<u32>,
    ) {
        let (one, zero, h) = (Fix128::ONE, Fix128::ZERO, self.substep);
        let c = &self.arms.block.config;
        let mass = self.arms.mass;
        let grip = self.grip(ball, halved);
        if grip.press > zero {
            let load = mass * self.gravity / grip.press.double();
            let used = if ball.down == from {
                ((load - grip.lean) / (one + load * grip.lean)).clamp(-c.friction, c.friction)
            } else {
                signed(c.friction * down, ball.down - from)
            };
            let square_on = (one - used * grip.lean).max(Fix128::from_ratio(1, 1_000_000_000));
            let normal = grip.press.double() * (one + square(grip.lean)).sqrt() / square_on;
            let speed = ball.speed_along.abs();
            let left = (speed - h * c.friction * along * normal / mass).max(zero);
            ball.rubbed = ball.rubbed + mass * (square(speed) - square(left)).half();
            ball.speed_along = signed(left, ball.speed_along);
        }
        ball.along = ball.along + h * ball.speed_along;
        if grip.press > zero && ball.along.abs() > c.width.half() {
            ball.lost = ball.lost + grip.energy + ball.store;
            ball.store = zero;
            ball.at = SplitPlace::Off;
        }
    }
}

impl Substep<'_> {
    fn run(&mut self, push: Fix128) {
        self.fall.change_down(self.ball, push);
        let count = self.fall.count(self.ball.speed_down);
        if self.ball.down <= self.edge.first {
            self.outside(count);
        } else {
            let (down, up) = self.pushes(self.ball.down);
            self.inside(count, down, up);
        }
    }

    /// Above the block: the free way, or the touch.
    fn outside(&mut self, count: Fix128) {
        let zero = Fix128::ZERO;
        let (mass, g, h) = (self.fall.arms.mass, self.fall.gravity, self.fall.substep);
        let first = self.edge.first;
        // what was set aside goes back to the motion
        let count = count + self.ball.store / mass;
        self.ball.store = zero;
        let speed = self.ball.speed_down;
        // the root is 0 for a speed of -g h / 2, and rounding may put its square below
        let half = (g * h).half();
        let root = (square(half) + count.double()).sqrt();
        let way = h * (half + signed(root, speed + half));
        if way <= zero || self.ball.down + way <= first {
            self.ball.down = self.ball.down + way;
            self.ball.speed_down = way / h;
            return;
        }
        let height = first - self.ball.down;
        if self.friction * self.edge.lean >= Fix128::ONE {
            // what the motion is short of up to the touch, one unit at most, is the others'
            let motion = mass * (count + g * height);
            if motion.is_negative() {
                self.ball.others = self.ball.others - motion;
            }
            self.ball.lost = self.ball.lost + motion.max(zero);
            self.ball.down = first;
            self.ball.speed_down = zero;
            self.ball.at = SplitPlace::Jammed;
            return;
        }
        let touch = Way {
            down: first,
            tip: self.ball.tip,
            energy: zero,
            rubbed: zero,
            barred: None,
            open: None,
        };
        let left = -self.unpaid(&touch, count) * mass;
        if left.is_negative() {
            // it turned at the top in this substep: to the touch, with the speed its motion pays for
            let motion = count + g * height;
            if motion.is_negative() {
                self.ball.others = self.ball.others - mass * motion;
            }
            let fall = g * h;
            self.ball.down = first;
            self.ball.speed_down = (square(fall) / Fix128::from_int(4) + motion.max(zero).double())
                .sqrt()
                - fall.half();
            return;
        }
        let aside = self.set_aside(left / mass, zero);
        self.ball.store = aside;
        let count = count - aside / mass;
        let way = self.far(way, count, true);
        self.take(&way, count);
        self.ball.at = SplitPlace::In;
    }

    /// In the block.
    fn inside(&mut self, count: Fix128, down: Fix128, up: Fix128) {
        let zero = Fix128::ZERO;
        let (mass, g, h) = (self.fall.arms.mass, self.fall.gravity, self.fall.substep);
        let weight = mass * g;
        let speed = self.ball.speed_down;
        let friction_holds = up <= weight;
        // what slows the ball down, for each kilogram
        let brake = down / mass - g;
        if speed >= zero {
            if friction_holds && brake >= zero && speed <= h * brake {
                self.stand(count);
                self.ball.at = SplitPlace::Held;
                return;
            }
            // it turns when the motion left is no more than one unit, and the way it still pays
            // for no more than the fall of one substep
            let least = (g / Fix128::from_int(8)).min(brake.half());
            if speed > zero && !friction_holds && brake >= zero && count <= g * h * h * least {
                self.stand(count);
                return;
            }
            if brake < zero || speed > zero {
                self.go_down(count, brake);
                return;
            }
        }
        if !(self.go_up(count, up) || self.go_plain(count, up)) {
            self.stand(count);
            if friction_holds && down >= weight {
                self.ball.at = SplitPlace::Held;
            }
        }
    }

    fn go_down(&mut self, count: Fix128, brake: Fix128) {
        let zero = Fix128::ZERO;
        let (mass, g, h) = (self.fall.arms.mass, self.fall.gravity, self.fall.substep);
        let store = self.ball.store;
        let mut aside = self.set_aside(count, store);
        let mut left = count + (store - aside) / mass;
        let mut way = if left > zero {
            self.far(h * (self.ball.speed_down + g * h), left, false)
        } else {
            self.nowhere()
        };
        if way.down == self.ball.down && brake < zero {
            // from rest against a resistance: the right first way, lent from the store
            let all = count + store / mass;
            way = self.far(-(h * h * brake), all, false);
            aside = (-self.unpaid(&way, all) * mass).min(aside).max(zero);
            left = count + (store - aside) / mass;
        }
        self.ball.store = aside;
        self.take(&way, left);
        self.end();
    }

    /// A way up after which the store is full. False if there is none.
    fn go_up(&mut self, count: Fix128, up: Fix128) -> bool {
        let zero = Fix128::ZERO;
        let (mass, g, h) = (self.fall.arms.mass, self.fall.gravity, self.fall.substep);
        let full = self.fall.store();
        let left = count + (self.ball.store - full) / mass;
        let rise = h * (up / mass - g.half());
        let under = square(rise) + left.double();
        if left <= zero && (rise <= zero || under.is_negative()) {
            return false;
        }
        let low = if left > zero { zero } else { h * rise };
        let least = Fix128::from_ratio(1, 1_000_000_000_000);
        let high =
            (h * (rise + under.max(zero).sqrt())).max(least) * Fix128::from_ratio(10_001, 10_000);
        let Some(way) = self.way_up(low, high, left) else {
            return false;
        };
        #[cfg(all(test, feature = "std"))]
        super::tally::way_up();
        self.ball.store = full;
        self.take(&way, left);
        self.end();
        true
    }

    /// The arms push the ball up and the store isn't full: the plain way, or only to where they
    /// carry its weight. What is left over goes into the store. False if no such way leaves enough
    /// for standing still one substep later.
    fn go_plain(&mut self, count: Fix128, up: Fix128) -> bool {
        let zero = Fix128::ZERO;
        let (mass, g, h) = (self.fall.arms.mass, self.fall.gravity, self.fall.substep);
        let lift = up / mass - g;
        let speed = h * lift - self.ball.speed_down;
        if lift < zero || speed <= zero {
            return false;
        }
        let full = self.fall.store();
        let left = count + self.ball.store / mass;
        if self.take_plain(h * speed, left, full) {
            return true;
        }
        let weight = mass * g;
        let lifts = |way: Fix128| self.pushes(self.ball.down - way).1 > weight;
        let (mut near, mut far) = (zero, zero);
        for place in self.places(-(h * speed), false).iter() {
            far = self.ball.down - place;
            if !lifts(far) {
                break;
            }
            near = far;
        }
        if near < far {
            let over = |way: Fix128| self.pushes(self.ball.down - way).1 - weight;
            let ends = [(near, over(near)), (far, over(far))];
            if let Some(mut way) = close_in(over, ends, NEAR, ROUNDS) {
                // never a place where they still push more
                let mut more = Fix128::from_raw(0, 1 << 8);
                while way < far && lifts(way) {
                    way = way + more;
                    more = more.double().double();
                }
                far = way.min(far);
            } else {
                for _ in 0..ROUNDS {
                    let way = (near + far).half();
                    if lifts(way) {
                        near = way;
                    } else {
                        far = way;
                    }
                }
            }
        }
        for _ in 0..40 {
            if self.take_plain(far, left, full) {
                return true;
            }
            far = far.half();
        }
        // seen only after a push, on a ball with hardly a store where the arms just carry its weight: it
        // stands still, and the others pay what that is short of
        #[cfg(all(test, feature = "std"))]
        super::tally::no_way_left();
        false
    }

    /// Takes the way up by `way` if it is paid for and standing still is one substep later.
    fn take_plain(&mut self, by: Fix128, left: Fix128, full: Fix128) -> bool {
        let mass = self.fall.arms.mass;
        let way = self.up_by(by);
        let aside = full.min(-self.unpaid(&way, left) * mass);
        let after = self.fall.count(-by / self.fall.substep);
        if aside.is_negative() || (mass * after + aside).is_negative() {
            return false;
        }
        self.ball.store = aside;
        self.take(&way, left - aside / mass);
        self.end();
        true
    }

    /// The least force that moves the ball down at `down`, and the one the arms push it up with.
    fn pushes(&self, down: Fix128) -> (Fix128, Fix128) {
        let (one, mu) = (Fix128::ONE, self.friction);
        let grip = self.grip(down, self.ball.tip);
        let press = grip.press.double();
        let left = one - mu * grip.lean;
        (
            if left > Fix128::ZERO {
                press * (grip.lean + mu) / left
            } else {
                Fix128::from_int(FIRM)
            },
            press * (grip.lean - mu) / (one + mu * grip.lean),
        )
    }

    fn grip(&self, down: Fix128, tip: Fix128) -> Grip {
        self.fall
            .arms
            .grip_at(self.ball, &self.edge, [down, tip], self.halved)
    }

    /// The places between the ball and `way` further: cut where the contact changes its piece and,
    /// with `crack`, where the tip starts to go, and each piece in parts.
    fn places(&self, way: Fix128, crack: bool) -> Places {
        let from = self.ball.down;
        let to = from + way;
        let (low, high) = (from.min(to), from.max(to));
        let mut ends = [to; PIECES];
        let mut count = 0;
        let mut add = |place| {
            if let Some(end) = ends.get_mut(count) {
                *end = place;
                count += 1;
            }
        };
        let joints = self.edge.joints;
        let inside = |q: &Fix128| *q >= self.edge.first && low < *q && *q < high;
        if way.is_negative() {
            joints
                .iter()
                .rev()
                .copied()
                .filter(inside)
                .for_each(&mut add);
            add(to);
        } else {
            let mut start = if crack { Some(from) } else { None };
            for end in joints.iter().copied().filter(inside).chain([to]) {
                if let Some(piece) = start {
                    if self.runs(end) {
                        start = None;
                        if let Some(place) = self.start_of_crack(piece, end) {
                            add(place);
                        }
                    } else {
                        start = Some(end);
                    }
                }
                add(end);
            }
        }
        let mut places = Places {
            list: [to; PARTS * PIECES],
            count: count * PARTS,
        };
        // the last of a piece is its end, to the last bit
        let part = Fix128::from_ratio(1, 8);
        let mut start = from;
        for (chunk, end) in places.list.chunks_exact_mut(PARTS).zip(ends).take(count) {
            for (place, i) in chunk.iter_mut().zip(1..) {
                *place = start + (end - start) * Fix128::from_int(i) * part;
            }
            start = end;
        }
        places
    }

    /// Whether the crack is longer with the ball at `down`.
    fn runs(&self, down: Fix128) -> bool {
        self.grip(down, self.ball.tip).tip > self.ball.tip
    }

    /// Where between `low` and `high` the tip starts to go, `None` if at one of them. It doesn't go
    /// at `low` or before, and it goes at `high`.
    fn start_of_crack(&self, low: Fix128, high: Fix128) -> Option<Fix128> {
        let zero = Fix128::ZERO;
        let (arms, aside) = (&self.fall.arms, self.ball.across.abs());
        // how much longer the crack in balance is than the one there is
        let slit = self.edge.slit.as_ref();
        let longer = |down| arms.balanced_tip(down, aside, slit, self.halved) - self.ball.tip;
        let (at_low, at_high) = (longer(low), longer(high));
        // a crack that was in balance goes on from the first bit of the way
        if at_low >= zero || at_high <= zero || high - low <= NEAR || longer(low + NEAR) > zero {
            return None;
        }
        // counted back from `high`, so that the value falls
        let ends = [(zero, at_high), (high - low, at_low)];
        close_in(|back| longer(high - back), ends, NEAR, CRACK_ROUNDS).map_or_else(
            || self.crack_by_halving(low, high),
            |back| Some(high - back),
        )
    }

    /// [`Self::start_of_crack`] by halving alone, should closing in need too many looks.
    fn crack_by_halving(&self, low: Fix128, high: Fix128) -> Option<Fix128> {
        let (mut still, mut runs) = (low, high);
        for _ in 0..CRACK_ROUNDS {
            let place = (still + runs).half();
            if self.runs(place) {
                runs = place;
            } else {
                still = place;
            }
        }
        (low < runs && runs < high).then_some(runs)
    }

    /// From one place to the next, the rubbing summed at three places between them. On a way down
    /// the first of the four places at which friction closes bars it.
    fn go(&self, from: &Way, to: Fix128) -> Way {
        #[cfg(all(test, feature = "std"))]
        super::tally::part_of_a_way();
        let one = Fix128::ONE;
        let mu = self.friction;
        let down = to > from.down;
        let most = one - Fix128::from_ratio(1, 1_000_000_000);
        let closed = |grip: &Grip| down && mu * grip.lean >= most && grip.energy > Fix128::ZERO;
        let grip = self.grip(to, from.tip);
        let middle = (from.down + to).half();
        let reach = Fix128::from_ratio(3, 5).sqrt() * (to - from.down).half();
        let mut way = Way {
            down: to,
            tip: grip.tip,
            energy: grip.energy,
            rubbed: Fix128::from_int(BARRED),
            barred: None,
            open: None,
        };
        let mut force = Fix128::ZERO;
        for (place, part) in [(middle - reach, 5), (middle, 8), (middle + reach, 5)] {
            let grip = self.grip(place, from.tip);
            if closed(&grip) {
                way.barred = way.barred.or(Some(place));
                continue;
            }
            way.open = Some(place);
            if way.barred.is_none() {
                let give = mu * grip.lean;
                let rubbed = grip.press.double() * mu * (one + square(grip.lean)) / (one - give);
                force = force + rubbed * Fix128::from_ratio(part, 18);
            }
        }
        if closed(&grip) {
            way.barred = way.barred.or(Some(to));
        } else {
            way.open = Some(to);
        }
        if way.barred.is_none() {
            way.rubbed = from.rubbed + force * (to - from.down).abs();
        }
        way
    }

    const fn nowhere(&self) -> Way {
        Way {
            down: self.ball.down,
            tip: self.ball.tip,
            energy: self.held,
            rubbed: Fix128::ZERO,
            barred: None,
            open: None,
        }
    }

    /// The whole way up by `way`, paid for or not. What the arms hold counts at its end only.
    fn up_by(&self, way: Fix128) -> Way {
        let mut at = self.nowhere();
        for place in self.places(-way, false).iter() {
            at.rubbed = at.rubbed + self.rubbed_up(at.down, place);
            at.down = place;
        }
        let grip = self.grip(at.down, at.tip);
        (at.tip, at.energy) = (grip.tip, grip.energy);
        at
    }

    /// What rubs on a part of a way up, summed at three places.
    fn rubbed_up(&self, from: Fix128, to: Fix128) -> Fix128 {
        #[cfg(all(test, feature = "std"))]
        super::tally::part_of_a_way();
        let middle = (from + to).half();
        let reach = Fix128::from_ratio(3, 5).sqrt() * (from - to).half();
        let mut force = Fix128::ZERO;
        for (place, part) in [(middle + reach, 5), (middle, 8), (middle - reach, 5)] {
            force = force + self.brake_up(place) * Fix128::from_ratio(part, 18);
        }
        force * (from - to)
    }

    /// Friction against a way up at `place`, along the height (N).
    fn brake_up(&self, place: Fix128) -> Fix128 {
        let (one, mu) = (Fix128::ONE, self.friction);
        let grip = self.grip(place, self.ball.tip);
        grip.press.double() * mu * (one + square(grip.lean)) / (one + mu * grip.lean)
    }

    /// The way up that takes `count`, looked for from `low` on and first up to `high`. `None` if no
    /// way is paid for.
    ///
    /// A coarse sum, in which each place costs a few looks, says where about the way ends. The full
    /// sum of [`Self::up_by`] sets the place right and has the last word.
    fn way_up(&self, low: Fix128, high: Fix128, count: Fix128) -> Option<Way> {
        let zero = Fix128::ZERO;
        #[cfg(all(test, feature = "std"))]
        if super::tally::halves_only() {
            return self.way_up_in_full(low, high, count);
        }
        let mut at = Rise {
            by: zero,
            rubbed: zero,
            owes: -count,
        };
        if count <= zero {
            let start = at;
            at = self.rise(at, low, count);
            if !self.is_paid(&at, count) {
                // the push changes along the way: on from the farthest place that is paid for
                return self.scan_up(start, high, count);
            }
        }
        self.climb(at, high, count)
    }

    /// The farthest of [`SCAN`] places up to `high` that is paid for, and the way on from there.
    ///
    /// The coarse sum picks the place and the full one is asked where it is close. A place that the
    /// coarse sum finds too dear by more than that would be missed; none of some thousand scans met
    /// one, which is no proof.
    fn scan_up(&self, start: Rise, high: Fix128, count: Fix128) -> Option<Way> {
        let part = high / Fix128::from_int(SCAN);
        let mut places = [start; SCAN as usize];
        let mut at = start;
        for (place, i) in places.iter_mut().zip(1..) {
            at = self.rise(at, part * Fix128::from_int(i), count);
            *place = at;
        }
        let at = places.iter().rev().find(|at| self.is_paid(at, count))?;
        #[cfg(all(test, feature = "std"))]
        super::tally::scanned();
        self.climb(*at, at.by + part, count)
    }

    /// Whether a place on a way up is paid for: by the coarse sum, or by the full one where that is
    /// close.
    fn is_paid(&self, at: &Rise, count: Fix128) -> bool {
        let close =
            count.abs() / Fix128::from_int(1_000_000) + Fix128::from_ratio(1, 1_000_000_000_000);
        let owes = if at.owes.abs() <= close {
            self.unpaid(&self.up_by(at.by), count)
        } else {
            at.owes
        };
        owes <= Fix128::ZERO
    }

    /// From a place that is paid for up to the last one that is.
    fn climb(&self, from: Rise, high: Fix128, count: Fix128) -> Option<Way> {
        let (mut at, mut high) = (from, high);
        for _ in 0..GROWTH {
            for end in self.pieces_up(at.by, high) {
                let next = self.rise_in_a_piece(at, end, count);
                if next.owes > Fix128::ZERO {
                    return match self.end_of_way_up(at, next, count) {
                        Some(way) => (way.down < self.ball.down).then_some(way),
                        None => {
                            #[cfg(all(test, feature = "std"))]
                            super::tally::searched_in_full();
                            self.in_full.set(self.in_full.get() + 1);
                            self.way_up_in_full(from.by, next.by, count)
                        }
                    };
                }
                at = next;
            }
            high = high + high.half();
        }
        None
    }

    /// The ends of the pieces of the edge between two places on a way up, and the second of them.
    fn pieces_up(&self, from: Fix128, to: Fix128) -> impl Iterator<Item = Fix128> {
        let down = self.ball.down;
        self.edge
            .joints
            .into_iter()
            .rev()
            .map(move |joint| down - joint)
            .filter(move |by| from < *by && *by < to)
            .chain([to])
    }

    fn rise(&self, from: Rise, to: Fix128, count: Fix128) -> Rise {
        self.pieces_up(from.by, to)
            .fold(from, |at, end| self.rise_in_a_piece(at, end, count))
    }

    /// On to a place on the same piece of the edge, the rubbing summed at two places.
    fn rise_in_a_piece(&self, from: Rise, to: Fix128, count: Fix128) -> Rise {
        #[cfg(all(test, feature = "std"))]
        super::tally::part_of_a_way();
        let long = to - from.by;
        let middle = self.ball.down - (from.by + to).half();
        let reach = long * Fix128::from_ratio(1, 12).sqrt();
        let force = (self.brake_up(middle + reach) + self.brake_up(middle - reach)).half();
        let rubbed = from.rubbed + force * long;
        let down = self.ball.down - to;
        let grip = self.grip(down, self.ball.tip);
        let way = Way {
            down,
            tip: grip.tip,
            energy: grip.energy,
            rubbed,
            barred: None,
            open: None,
        };
        Rise {
            by: to,
            rubbed,
            owes: self.unpaid(&way, count),
        }
    }

    /// Where a way up ends between two places, the second of which isn't paid for. `None` if the
    /// full sum doesn't settle there.
    fn end_of_way_up(&self, from: Rise, past: Rise, count: Fix128) -> Option<Way> {
        let zero = Fix128::ZERO;
        #[cfg(all(test, feature = "std"))]
        if super::tally::uncorrected() {
            return None;
        }
        let (mass, h) = (self.fall.arms.mass, self.fall.substep);
        let fine = self.fall.fine();
        let long = past.by - from.by;
        let owes = |back: Fix128| self.rise_in_a_piece(from, past.by - back, count).owes;
        // counted back from `past`, so that the value falls
        let ends = [(zero, past.owes), (long, from.owes.min(zero))];
        let near = long / Fix128::from_int(4096);
        let mut by = close_in(owes, ends, near, ROUNDS).map_or(from.by, |back| past.by - back);
        let room = long / Fix128::from_int(16);
        for _ in 0..CORRECTIONS {
            let way = self.up_by(by);
            let owes = self.unpaid(&way, count);
            // what a little more way takes
            let slope = by / square(h) + self.fall.gravity.half() - self.pushes(way.down).1 / mass;
            if owes <= zero && (slope <= zero || -owes <= slope * fine) {
                return Some(way);
            }
            if slope <= zero {
                return None;
            }
            // into the middle of what is near enough
            by = by - owes / slope - fine.half();
            if by.is_negative() || by < from.by - room || by > past.by + room {
                return None;
            }
        }
        None
    }

    /// [`Self::way_up`] with every place asked by the full sum.
    fn way_up_in_full(&self, low: Fix128, high: Fix128, count: Fix128) -> Option<Way> {
        let zero = Fix128::ZERO;
        let look = |by: Fix128| {
            let way = self.up_by(by);
            (way, self.unpaid(&way, count))
        };
        let mut high = high;
        let mut low = (low, look(low).1);
        if low.1 > zero {
            let part = high / Fix128::from_int(SCAN);
            low = (1..=SCAN)
                .rev()
                .map(|i| part * Fix128::from_int(i))
                .map(|by| (by, look(by).1))
                .find(|(_, owes)| *owes <= zero)?;
        }
        let mut owed = look(high).1;
        for _ in 0..GROWTH {
            if owed > zero {
                break;
            }
            low = (high, owed);
            high = high + high.half();
            owed = look(high).1;
        }
        last_way_up(low, (high, owed), look)
    }

    /// What a way takes more than `count`, for each kilogram.
    fn unpaid(&self, way: &Way, count: Fix128) -> Fix128 {
        let by = way.down - self.ball.down;
        let split = self.fall.splitting(way.tip - self.ball.tip);
        square(by / self.fall.substep).half() - (self.fall.gravity * by).half()
            + (way.energy - self.held + split + way.rubbed) / self.fall.arms.mass
            - count
    }

    /// The way towards `way` further, up to the first place that isn't paid for. `free` passes a
    /// place where nothing is touched yet.
    fn far(&self, way: Fix128, count: Fix128, free: bool) -> Way {
        let zero = Fix128::ZERO;
        let mut at = self.nowhere();
        for place in self.places(way, way > zero).iter() {
            let next = self.go(&at, place);
            let untouched =
                next.energy.is_zero() && next.rubbed.is_zero() && next.tip == self.ball.tip;
            if self.unpaid(&next, count) > zero && !(untouched && free) {
                return self.last_paid(&at, &next, count);
            }
            at = next;
        }
        at
    }

    /// The last place from `at` on that is paid for, before `next`, which isn't.
    fn last_paid(&self, at: &Way, next: &Way, count: Fix128) -> Way {
        let look = |place| {
            let way = self.go(at, place);
            (way, self.unpaid(&way, count))
        };
        let owed = [self.unpaid(at, count), self.unpaid(next, count)];
        let (way, opens_again) = end_of_way([at, next], owed, look);
        self.shut.set(self.shut.get() || opens_again);
        way
    }

    /// Goes a way and books it. What is left of `count` is lost.
    fn take(&mut self, way: &Way, count: Fix128) {
        let left = -self.unpaid(way, count) * self.fall.arms.mass;
        let ball = &mut *self.ball;
        ball.split = ball.split + self.fall.splitting(way.tip - ball.tip);
        ball.rubbed = ball.rubbed + way.rubbed;
        ball.lost = ball.lost + left;
        ball.speed_down = (way.down - ball.down) / self.fall.substep;
        ball.down = way.down;
        ball.tip = way.tip;
    }

    /// Stands still: the store is filled first, the rest is rubbed.
    fn stand(&mut self, count: Fix128) {
        let mass = self.fall.arms.mass;
        let ball = &mut *self.ball;
        let mut motion = mass * count;
        if self.struck && motion.is_negative() {
            // a push that ends in standing still took no more than there was
            ball.others = ball.others - motion;
            motion = Fix128::ZERO;
        }
        let mut have = motion + ball.store;
        if have.is_negative() {
            // only after a change of gravity or of the substep, which weigh the same motion anew
            ball.others = ball.others - have;
            have = Fix128::ZERO;
        }
        let rest = (have - self.fall.store()).max(Fix128::ZERO);
        ball.rubbed = ball.rubbed + rest;
        ball.store = have - rest;
        ball.speed_down = Fix128::ZERO;
    }

    /// What is set aside on a way down that has `count` for each kilogram: one unit at once if the
    /// motion pays for it, otherwise half of the motion. The half is a choice.
    fn set_aside(&self, count: Fix128, store: Fix128) -> Fix128 {
        let to = store.max(self.fall.store().half());
        let motion = self.fall.arms.mass * count.max(Fix128::ZERO);
        if motion >= to - store {
            to
        } else {
            store + motion.half()
        }
    }

    /// The block falls apart when less than two arm thicknesses are left ahead of the crack.
    fn end(&mut self) {
        let c = &self.fall.arms.block.config;
        let rest = c.height - self.ball.tip;
        if rest >= c.arm * Fix128::from_int(LAST) {
            return;
        }
        let split = self.fall.splitting(rest);
        let held = self.grip(self.ball.down, self.ball.tip).energy;
        let ball = &mut *self.ball;
        ball.lost = ball.lost + held - split + ball.store;
        ball.store = Fix128::ZERO;
        ball.split = ball.split + split;
        ball.tip = c.height;
        ball.at = SplitPlace::Through;
    }
}

#[cfg(test)]
#[path = "../../tests/analytic_split_fall.rs"]
mod analytic_split_fall_oracle;
