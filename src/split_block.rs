//! A block with a slit, split by a ball that falls between its two arms.
//!
//! # MODEL: two arms in balance with a crack
//!
//! - **方程式 (equations)**: the slit runs down the middle and leaves two arms of thickness `H`
//!   and width `B`. Opened by `W` on each side at a distance `C` from where they are held, both
//!   together hold `U = 3 E I W² / C³`, `I = B H³ / 12`, and each presses back with
//!   `P = 3 E I W / C³`. `C` is the distance from the contact to the tip of the crack and
//!   `0.677 H` more, for the give of the material behind the tip. The crack is in balance at
//!   `C = (9 E I W² / (Γ B))^¼`: it goes on while the arms are shorter than that, and never
//!   back. An edge that leans by `T` against the upright touches a round ball of radius `R`
//!   below its centre, at `R T / √(1 + T²)`. Friction `μ` on both sides: to go down the ball
//!   has to overcome `2 P (T + μ) / (1 − μ T)`, and up the arms push with
//!   `2 P (T − μ) / (1 + μ T)`. Over a metre of way `2 μ P (1 + T²) / (1 ∓ μ T)` rubs away, down
//!   and up. With `μ T ≥ 1` at the first touch the ball jams there. With less than `2 H` ahead of
//!   the crack the block falls apart.
//! - **単位 (units)**: metres, kilograms, seconds, joules, newtons, pascals, J/m² for `Γ`.
//! - **保存則 (conservation)**: with the crack in balance the work of the push is bending plus
//!   splitting, so nothing is left over along the way. When the block falls apart, what the arms
//!   hold over the splitting of the rest is named as lost. In a fall the motion and height of the
//!   ball, what the arms hold, what splitting took, what rubbed away, what was lost and what others
//!   gave add up to the same sum after every substep ([`SplitFall::total`]). Off the middle the
//!   ball swings about the middle and no damping is added.
//! - **適用範囲 (range)**: [`SplitBlockError`] and [`SplitReason`] list what is refused,
//!   [`SplitOutside`] what the law goes on with but doesn't claim the end of. The table below says
//!   where it was held against arms with mass.
//! - **近似 (approximations)**: thin arms in plane stress without mass, one toughness, no loss
//!   inside the material. Without shear the tip errs by 0.9 % at `C = 6 H` and 0.3 % at `10 H`;
//!   the terms of the slope squared that are left out are 2 % at `R = C / 10`. The notch thins
//!   the arms at the top, where they are bent least; their thickness is taken as constant.
//! - **検証 (validation)**: `tests/analytic_split_block.rs`, `tests/analytic_split_fall.rs`,
//!   `tests/analytic_split_resident.rs`.
//! - **段 (tiers)**: L0 only.
//!
//! # What was compared, and how far off it is
//!
//! The law was held against arms that have mass, without loss, in two programs of their own, for
//! one block and one ball: arms of 10 mm, 5 mm wide, 300 mm high, a notch of 2 × 8.325 mm and
//! 15 mm deep, a cut of 190 mm, 1.82 GPa, 380 J/m², 1190 kg/m³, a ball of 18.5 mm radius and
//! 208.2 g. The friction was 0.20 to 0.26 and the ball touched with 1.4 to 2.0 m/s, straight down
//! the middle, at 8 substeps of a frame of 1/60 s. There the crack was off by 3.1 mm at most, the
//! depth of the ball by 3.3 mm and the time until it stops by 1.4 ms. The speed from which a block
//! splits right through, 1.853 m/s at a friction of 0.20 and 1.935 at 0.22, was 0.01 to 0.02 m/s
//! higher for arms with mass. [`SplitBlockParticipant::compared`] says whether a drop is one of these.
//! Another block has to be compared before its depths are believed.
//!
//! # Not acrylic, not wood
//!
//! The block is an ideal brittle material with one toughness and no loss inside. The stiffness and
//! the toughness above are from a paper on acrylic whose cracks ran slowly; here the crack runs
//! at 0.2 to 0.8 m/s, and between 4 cm/s and 100 m/s no measured toughness of acrylic was found.
//! With the loss measured in acrylic the arms split clearly less far: 10 to 35 mm less over the range
//! above. At 2 m/s, the crack beyond the cut and the depth of the ball in mm:
//!
//! | | friction 0.3 | friction 0.4 |
//! |---|---|---|
//! | this law | 63.5 / 71.4 | 38.3 / 46.1 |
//! | arms with mass, no loss | 59.2 / 68.4 | 25.3 / 34.3 |
//! | with loss, 1.82 GPa held for the arms' swing, 323 a second | 42.4 / 60.4 | 14.2 / 31.4 |
//! | with loss, 1.82 GPa held for 0.01 a second | 36.7 / 34.4 | 13.5 / 9.4 |
//!
//! The loss was read off a figure by eye (D. T. Capodagli and R. Lakes, Rheologica Acta 47 (2008),
//! 777, figure 2a, in shear). The stiffness has two readings because its paper doesn't say how fast
//! it was measured. The depths of the arms with mass are about 1.7 mm too deep in this table: they
//! touch the ball beside its centre. Nothing here was held against a measured ball in a measured
//! block.

use crate::math::Fix128;
use crate::math_util::{held, past};
use core::cell::Cell;

mod fall;
mod resident;
pub use fall::{SplitBall, SplitFall, SplitPlace, SplitSaid};
pub use resident::{
    looks_paid, reads_paid, SplitBlockParticipant, SplitLedger, SplitOutside, SplitReason,
    SplitRefusal, SPLIT_BLOCK_OBS_DOWN, SPLIT_BLOCK_OBS_TIP, SPLIT_BLOCK_PARTICIPANT_KIND,
};

/// Rounds of the search for the place of contact.
const ROUNDS: u32 = 64;

/// The steepest lean looked at once the crack has reached the block's end. The arm gets short
/// there, and the lean `3 W / (2 C)` passes the one at the first touch. A balance at a steeper lean
/// counts as none: less than 1/4096 of the radius is then left of the arm below the ball.
const STEEPEST_AT_THE_END: i64 = 64;
/// The steepest lean looked at off the middle, where a ball can lie almost flat on the nearer arm.
const STEEPEST_ASIDE: i64 = 1000;
/// The give of the material behind the tip, in arm thicknesses.
const ROOT: (i64, i64) = (677, 1000);
/// The least arm, in arm thicknesses.
const SHORTEST: i64 = 6;
/// Half the opening at most this part of the arm.
const WIDEST: i64 = 10;
/// A ball takes at least this part of the arms' swing to get in.
const SLOWEST: (i64, i64) = (715, 1000);
/// With less than this ahead of the crack, in arm thicknesses, the block falls apart.
const LAST: i64 = 2;
/// The shortest arm in balance, in radii of the ball, with which a contact is read off: the largest
/// value of `λ / (1 + λ²)^(3/2)`, 2 / (3 √3), rounded up. With such an arm the search with the tip
/// kept can't stop at another root before the one in balance.
const READ_OFF: (i64, i64) = (385, 1000);

/// Why a block was not built, or a ball not taken.
///
/// Every limit lets a 2⁻⁴⁰ part more through for the rounding of decimal numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SplitBlockError {
    /// The thickness of an arm or the width of the block: 1 mm to 1 m.
    Arm,
    /// Half the notch's opening: 0.1 mm at least, and less than an arm is thick.
    Notch,
    /// The notch's depth: 0.1 mm at least, and no deeper than the start cut.
    Depth,
    /// The height of the block: at most 10 m.
    Height,
    /// Stiffness: 10⁶ to 10¹² Pa.
    Stiffness,
    /// Toughness: 0.1 to 10⁶ J/m².
    Toughness,
    /// Density: 1 to 10⁵ kg/m³.
    Density,
    /// Strength: 10³ to 10¹² Pa.
    Strength,
    /// Friction: 0 to 10.
    Friction,
    /// The start cut ends nearer than two arm thicknesses to the lower end: the block would fall
    /// apart by itself.
    Through,
    /// The arms would be shorter than six times their thickness.
    Short,
    /// The arms would break off before the crack goes on.
    Weak,
    /// The ball's mass: 10⁻⁵ to 10⁴ kg.
    Mass,
    /// The ball's radius: at most 1 m, and more than half the notch's opening.
    Radius,
    /// The ball would open the arms by more than a tenth of their length on each side.
    Bent,
    /// Friction lets the ball in and would hold it against any force deeper down: see
    /// [`SplitBlock::with_ball`].
    Closing,
    /// Gravity doesn't point down, or is over 1000 m/s².
    Gravity,
    /// A substep is longer than 1/240 s, or shorter than 10⁻⁵ s.
    Substep,
    /// The block would be more than 1000 km from 0.
    Place,
    /// The block has a ball already.
    Listed,
    /// A hand can't let the ball go so deep: see [`SplitArms::deepest_by_hand`].
    Deep,
}

impl SplitBlockError {
    /// A word for what no single number rules out, `None` for a number out of its own range.
    #[must_use]
    pub const fn word(self) -> Option<&'static str> {
        Some(match self {
            Self::Through => "through",
            Self::Short => "short",
            Self::Weak => "weak",
            Self::Mass => "mass",
            Self::Radius => "size",
            Self::Bent => "bent",
            Self::Closing => "closing",
            Self::Gravity => "gravity",
            Self::Substep => "substep",
            Self::Listed => "listed",
            Self::Deep => "deep",
            _ => return None,
        })
    }
}

impl core::fmt::Display for SplitBlockError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Arm => "an arm is 0.001 to 1 m thick and as wide",
            Self::Notch => "half the notch's opening is 1e-4 m at least and less than an arm's thickness",
            Self::Depth => "the notch is 1e-4 m deep at least and no deeper than the start cut",
            Self::Height => "the block is at most 10 m high",
            Self::Stiffness => "the stiffness is 1e6 to 1e12 Pa",
            Self::Toughness => "the toughness is 0.1 to 1e6 J/m^2",
            Self::Density => "the density is 1 to 1e5 kg/m^3",
            Self::Strength => "the strength is 1e3 to 1e12 Pa",
            Self::Friction => "the friction is 0 to 10",
            Self::Through => "the start cut has to end two arm thicknesses above the lower end",
            Self::Short => "the arms would be shorter than six times their thickness: cut deeper, or take thinner arms",
            Self::Weak => "the arms would break off: take a stronger material or thicker arms",
            Self::Mass => "a ball weighs 1e-5 to 1e4 kg",
            Self::Radius => "a ball's radius is at most 1 m and more than half the notch's opening",
            Self::Bent => "the ball is too large for these arms: it would open them by more than a tenth of their length",
            Self::Closing => "friction would let the ball in and bar its way deeper down: take less friction",
            Self::Gravity => "gravity has to point down and be at most 1000 m/s^2",
            Self::Substep => "a substep is 1e-5 s at least and at most 1/240 s: take more substeps a frame",
            Self::Place => "the block stands at most 1000 km from 0, and its ball at most 4000 km from it",
            Self::Listed => "the block has a ball already: take it off the list first",
            Self::Deep => "a hand can't let the ball go so deep: the block would fall apart at once",
        })
    }
}

#[cfg(feature = "std")]
impl std::error::Error for SplitBlockError {}

/// A block as it is handed in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitBlockConfig {
    /// Thickness of an arm `H` (m): the block is twice as thick.
    pub arm: Fix128,
    /// Width of the block `B` (m), along the slit.
    pub width: Fix128,
    /// Height of the block (m).
    pub height: Fix128,
    /// Half the opening of the notch at the top (m).
    pub notch: Fix128,
    /// Depth of the notch (m), where its two faces meet the slit.
    pub notch_depth: Fix128,
    /// Depth of the start cut's tip under the top (m).
    pub cut: Fix128,
    /// Stiffness `E` (Pa).
    pub stiffness: Fix128,
    /// Toughness `Γ` (J/m²).
    pub toughness: Fix128,
    /// Density (kg/m³): it sets how fast a ball may come.
    pub density: Fix128,
    /// Strength (Pa): the stress at which an arm breaks off.
    pub strength: Fix128,
    /// Friction between ball and block.
    pub friction: Fix128,
}

/// A block whose numbers are within the limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitBlock {
    config: SplitBlockConfig,
    /// `3 E I` (N m²)
    bend: Fix128,
    /// `0.677 H` (m)
    root: Fix128,
    /// `√(9 E I / (Γ B))` (m): an opening `W` is in balance at `C² = reach · W`
    reach: Fix128,
}

/// A ball between the arms of a block: what it meets at a depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitArms {
    block: SplitBlock,
    radius: Fix128,
    mass: Fix128,
    /// The largest lean an edge is searched up to
    steepest: Fix128,
    /// Depth of the centre at the first touch, mostly above the top and so below 0 (m)
    first: Fix128,
    /// The contact in the slit in the middle, while the crack goes
    slit: Option<Slit>,
}

/// The contact in the slit while the crack goes, for one place aside.
///
/// The arms are straight there, so the opening is `R / √(1 + λ²)` with `λ` the lean, and the arm in
/// balance follows from that and the place aside. What is looked for has no depth in it: lean,
/// opening and arm are the same however deep the ball is, and only contact and tip move with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Slit {
    /// How far the contact is below the centre (m)
    sink: Fix128,
    /// From the contact to where the arms are held (m)
    arm: Fix128,
    /// What the arms do, with a tip that says nothing
    grip: Grip,
}

/// Where a ball touches the arms, and what they do there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitTouch {
    /// Depth of the contact under the top (m).
    pub depth: Fix128,
    /// How far each arm is pushed aside there (m).
    pub open: Fix128,
    /// Lean of the edge there, sideways over down.
    pub lean: Fix128,
    /// From the contact to where the arms are held, `C` (m).
    pub arm: Fix128,
    /// Depth of the crack's tip (m).
    pub tip: Fix128,
}

/// How the arms are bent, for a picture: each is a beam held at its lower end and pushed aside by the
/// ball. At `s` of its `length` above that end it gives way by `(3 (s/l)² − (s/l)³) / 2` of what it
/// does at the contact, and above the contact it is straight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitBend {
    /// Depth of the contact under the top (m).
    pub depth: Fix128,
    /// How far the arm on the side of smaller x is pushed aside there (m).
    pub left: Fix128,
    /// The same of the other arm (m).
    pub right: Fix128,
    /// From the contact to where the arms are held (m): a little deeper than the crack's tip.
    pub length: Fix128,
}

/// What both arms do to a ball that may be off the middle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Grip {
    /// Depth of the contact (m)
    depth: Fix128,
    /// Opening in the middle (m), below 0 where only the nearer arm is touched
    open: Fix128,
    /// From the contact to where the arms are held (m), 0 if they hold nothing
    arm: Fix128,
    /// Depth of the crack's tip (m)
    tip: Fix128,
    /// What the arms hold (J)
    energy: Fix128,
    /// Half of what both arms press with (N)
    press: Fix128,
    lean: Fix128,
}

/// What is left of a block when it falls apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitRest {
    /// What splitting the last of the block takes (J).
    pub split: Fix128,
    /// What the arms held more than that (J): they swing free with it, which the law leaves out.
    pub lost: Fix128,
}

/// `√Q`, the opening in the middle that holds as much as `open` with the ball `aside` of it:
/// `Q = W² + e²` while both arms are bent, `(W + e)² / 2` when only the nearer one is.
fn spread(open: Fix128, aside: Fix128) -> Fix128 {
    if aside.is_zero() {
        open.max(Fix128::ZERO)
    } else if aside <= open {
        (open * open + aside * aside).sqrt()
    } else {
        (open + aside).max(Fix128::ZERO) * Fix128::from_ratio(1, 2).sqrt()
    }
}

/// `2 Q / Q_W`, in the middle the opening itself.
fn lever(open: Fix128, aside: Fix128) -> Fix128 {
    if aside.is_zero() {
        open.max(Fix128::ZERO)
    } else if aside <= open {
        open + aside * aside / open
    } else {
        (open + aside).max(Fix128::ZERO)
    }
}

fn between(v: Fix128, least: Fix128, most: Fix128) -> Option<Fix128> {
    held(v, most).filter(|v| !past(least, *v))
}

/// Where `f` goes from above 0 to 0 or less between two `ends`, each with its value there. `f` has
/// no jump between them.
///
/// The next look is where the straight line through both ends is 0. An end that stays is weighed
/// less (Anderson & Björck 1973), and where the value is exactly 0 or three looks left more than
/// half, the next look halves. Both ends close in until they are `near` each other, and the line
/// between them gives the place. `None` if that takes more than `rounds` looks.
fn close_in(
    f: impl Fn(Fix128) -> Fix128,
    [(mut low, mut at_low), (mut high, mut at_high)]: [(Fix128, Fix128); 2],
    near: Fix128,
    rounds: u32,
) -> Option<Fix128> {
    #[cfg(all(test, feature = "std"))]
    if tally::halves_only() {
        return None;
    }
    let (zero, one) = (Fix128::ZERO, Fix128::ONE);
    let edge = near.half();
    // the values at both ends as they are, not weighed
    let mut real = (at_low, at_high);
    // what was between the ends one, two and three looks ago, since the last halving
    let mut gaps = [None; 3];
    #[cfg(all(test, feature = "std"))]
    let mut halvings = 0;
    let mut stayed = None;
    let mut flat = false;
    for looks in 0..=rounds {
        let gap = high - low;
        if gap <= near {
            #[cfg(all(test, feature = "std"))]
            tally::note(rounds, looks, halvings, false);
            return Some(low + gap * (real.0 / (real.0 - real.1)));
        }
        if looks == rounds {
            break;
        }
        let slow = gaps[2].is_some_and(|was| gap.double() > was);
        let halve = slow || at_high.is_zero();
        let place = if halve {
            #[cfg(all(test, feature = "std"))]
            {
                halvings += 1;
            }
            gaps = [None; 3];
            // the first 0 met may be the place itself: look right before it
            if flat {
                high - edge
            } else {
                (low + high).half()
            }
        } else {
            gaps = [Some(gap), gaps[0], gaps[1]];
            low + gap * (at_low / (at_low - at_high))
        };
        let place = place.max(low + edge).min(high - edge);
        let value = f(place);
        let above = value > zero;
        if stayed == Some(above) && !halve {
            let was = if above { at_low } else { at_high };
            let share = one - value / was;
            let weight = if share > zero { share } else { one.half() };
            if above {
                at_high = at_high * weight;
            } else {
                at_low = at_low * weight;
            }
        }
        stayed = Some(above);
        flat = value.is_zero() && !halve;
        if above {
            (low, at_low, real.0) = (place, value, value);
        } else {
            (high, at_high, real.1) = (place, value, value);
        }
    }
    #[cfg(all(test, feature = "std"))]
    tally::note(rounds, rounds, halvings, true);
    None
}

impl Slit {
    /// Depth of the tip of the crack (m) with the ball's centre at `down`. `None` if the contact is
    /// above the slit.
    fn tip_at(&self, down: Fix128, block: &SplitBlock) -> Option<Fix128> {
        let depth = down + self.sink;
        (depth >= block.config.notch_depth).then(|| depth + self.arm - block.root)
    }
}

impl SplitBlock {
    /// The block of `config`.
    ///
    /// # Errors
    ///
    /// [`SplitBlockError`] for the first limit that is broken.
    pub fn new(config: &SplitBlockConfig) -> Result<Self, SplitBlockError> {
        use SplitBlockError as E;
        let int = Fix128::from_int;
        let milli = Fix128::from_ratio(1, 1000);
        let tenth = Fix128::from_ratio(1, 10_000);
        let arm = between(config.arm, milli, Fix128::ONE).ok_or(E::Arm)?;
        let width = between(config.width, milli, Fix128::ONE).ok_or(E::Arm)?;
        let notch = between(config.notch, tenth, arm)
            .filter(|n| *n < arm)
            .ok_or(E::Notch)?;
        let height = between(config.height, milli, int(10)).ok_or(E::Height)?;
        let cut = config.cut;
        let notch_depth = between(config.notch_depth, tenth, cut).ok_or(E::Depth)?;
        let stiffness = between(config.stiffness, int(1_000_000), int(1_000_000_000_000))
            .ok_or(E::Stiffness)?;
        let toughness = between(config.toughness, Fix128::from_ratio(1, 10), int(1_000_000))
            .ok_or(E::Toughness)?;
        let density = between(config.density, Fix128::ONE, int(100_000)).ok_or(E::Density)?;
        let strength =
            between(config.strength, int(1000), int(1_000_000_000_000)).ok_or(E::Strength)?;
        let friction = between(config.friction, Fix128::ZERO, int(10)).ok_or(E::Friction)?;
        if past(cut + arm * int(LAST), height) {
            return Err(E::Through);
        }
        let root = arm * Fix128::from_ratio(ROOT.0, ROOT.1);
        if past(arm * int(SHORTEST), cut - notch_depth + root) {
            return Err(E::Short);
        }
        // the greatest stress at the tip of a crack in balance, √(3 E Γ / H)
        if past(
            (stiffness * int(3)).sqrt() * (toughness / arm).sqrt(),
            strength,
        ) {
            return Err(E::Weak);
        }
        let cube = arm * arm * arm;
        Ok(Self {
            config: SplitBlockConfig {
                arm,
                width,
                height,
                notch,
                notch_depth,
                cut,
                stiffness,
                toughness,
                density,
                strength,
                friction,
            },
            bend: stiffness * cube * width / int(4),
            root,
            reach: (stiffness * cube * Fix128::from_ratio(3, 4) / toughness).sqrt(),
        })
    }

    /// The settings.
    #[must_use]
    pub const fn config(&self) -> &SplitBlockConfig {
        &self.config
    }

    /// The arms with a ball of `mass` (kg) and `radius` (m) between them.
    ///
    /// Friction that lets the ball in and bars its way at any place further down is refused, at
    /// every depth and up to an arm's thickness off the middle. Friction that bars the way all
    /// along the notch's face is not: then the ball jams where it first touches.
    ///
    /// # Errors
    ///
    /// [`SplitBlockError`] for the first limit that is broken.
    pub fn with_ball(&self, mass: Fix128, radius: Fix128) -> Result<SplitArms, SplitBlockError> {
        use SplitBlockError as E;
        let int = Fix128::from_int;
        let c = &self.config;
        let mass = between(mass, Fix128::from_ratio(1, 100_000), int(10_000)).ok_or(E::Mass)?;
        let radius = between(radius, Fix128::ZERO, Fix128::ONE)
            .filter(|r| *r > c.notch)
            .ok_or(E::Radius)?;
        // the arms when they are open all the way
        let balance = self.balance(radius);
        if past(c.arm * int(SHORTEST), balance) {
            return Err(E::Short);
        }
        let arm = balance.max(c.cut - c.notch_depth + self.root);
        if past(radius * int(WIDEST), arm) {
            return Err(E::Bent);
        }
        // in the notch an arm is thinner: 1.5 P d / (B w0 (H − w0))
        let press = self.press(radius, arm) / c.width;
        let stress =
            press * Fix128::from_ratio(3, 2) * (c.notch_depth / c.notch) / (c.arm - c.notch);
        if past(stress, c.strength) {
            return Err(E::Weak);
        }
        if self.closes(radius) {
            return Err(E::Closing);
        }
        let rise = (radius * radius - c.notch * c.notch).sqrt();
        let (corner, face) = (rise / c.notch, c.notch / c.notch_depth);
        let first = if corner > face {
            -rise
        } else {
            let slant = (Fix128::ONE + face * face).sqrt();
            c.notch_depth - radius * slant / face
        };
        let mut arms = SplitArms {
            block: *self,
            radius,
            mass,
            steepest: corner.max(face) + Fix128::ONE,
            first,
            slit: None,
        };
        arms.slit = arms.in_the_slit(Fix128::ZERO, &Cell::new(0));
        Ok(arms)
    }

    /// Whether friction closes, `μ T ≥ 1`, at a place the ball gets to after its first touch.
    fn closes(&self, radius: Fix128) -> bool {
        let c = &self.config;
        // a hair early, as the step takes a way for barred
        let most = Fix128::ONE - Fix128::from_ratio(1, 1_000_000_000);
        let face = c.notch / c.notch_depth;
        let arm = c.cut - c.notch_depth + self.root;
        // in the slit below the notch the faces don't lean by themselves, and the arm has no other
        // least length than the one in balance
        let slit = self.steepest_later(radius, Fix128::ZERO, Fix128::ZERO);
        c.friction * slit >= most
            || (c.friction * face < Fix128::ONE
                && c.friction * self.steepest_later(radius, face, arm) >= most)
    }

    /// The most the contact can lean after the first touch on a face that leans by `face` itself,
    /// with arms of `shortest` (m) at least.
    ///
    /// The bent arm adds `3 l / (2 C)` with `l = W + e² / W`, or `W + e` once one arm is free, at
    /// an opening `W` and a ball `e` off the middle. `W` is at most `R / √(1 + T²)` and `e` an
    /// arm's thickness `H`, so `l` is at most the larger of `2 H` and `W + H² / W`. `C` is at
    /// least the arm in balance at `l² / 2`. More lean leaves a smaller `W`, so there is one root.
    fn steepest_later(&self, radius: Fix128, face: Fix128, shortest: Fix128) -> Fix128 {
        let (one, two) = (Fix128::ONE, Fix128::from_int(2));
        let thick = self.config.arm;
        let (mut low, mut high) = (Fix128::ZERO, Fix128::from_int(1000));
        for _ in 0..64 {
            let lean = (low + high).half();
            let open = radius / (one + lean * lean).sqrt();
            let long = if open > thick {
                open + thick * thick / open
            } else {
                thick.double()
            };
            // (reach² l² / 2)^¼
            let arm = (self.balance(long) / two.sqrt().sqrt()).max(shortest);
            if lean < face + long * Fix128::from_ratio(3, 2) / arm {
                low = lean;
            } else {
                high = lean;
            }
        }
        high
    }

    /// The length of arms open by `open` on each side that the crack is in balance with.
    // LIMITATION(COV-FRACT-011): Only for two thin arms opened in the middle, with the toughness as an energy for each square metre: no crack of another shape and no stress intensity
    // LIMITATION(COV-FRACT-099): By beam theory alone, with a fixed length for the give behind the tip: no cohesive zone, so no curve of load against opening past the largest load
    fn balance(&self, open: Fix128) -> Fix128 {
        (self.reach * open).sqrt()
    }

    /// What each arm presses with.
    fn press(&self, open: Fix128, arm: Fix128) -> Fix128 {
        self.bend * open / (arm * arm * arm)
    }
}

impl SplitArms {
    /// The ball's mass (kg).
    #[must_use]
    pub const fn mass(&self) -> Fix128 {
        self.mass
    }

    /// The ball's radius (m).
    #[must_use]
    pub const fn radius(&self) -> Fix128 {
        self.radius
    }

    /// Depth of the ball's centre where it first touches the block (m), below 0 above the top.
    #[must_use]
    pub const fn first_touch(&self) -> Fix128 {
        self.first
    }

    /// The fastest the ball may be at the first touch (m/s) with the crack's tip at depth `tip`:
    /// over it the arms would swing, which the law leaves out.
    #[must_use]
    pub fn fastest(&self, tip: Fix128) -> Fix128 {
        let b = &self.block;
        let c = &b.config;
        let arm = b.balance(self.radius).max(tip + b.root);
        let rise = (self.radius * self.radius - c.notch * c.notch).sqrt();
        // H √(E / (12 ρ)) is √(E I / (ρ B H))
        let swing = c.arm * (c.stiffness / (c.density * Fix128::from_int(12))).sqrt();
        rise * swing / (arm * arm * Fix128::from_ratio(SLOWEST.0, SLOWEST.1))
    }

    /// Where the ball touches with its centre `down` below the top and the crack's tip at `tip`
    /// before. `None` if it does not reach the block, or if it is so near the lower end that no lean
    /// up to 64 lets the arms hold it.
    #[must_use]
    pub fn touch(&self, down: Fix128, tip: Fix128) -> Option<SplitTouch> {
        if down <= self.first {
            return None;
        }
        let b = &self.block;
        // a reading beside the step, whose searches the step doesn't count
        let halved = Cell::new(0);
        let (depth, open, lean) =
            self.search(down, Some(tip), self.steepest, Fix128::ZERO, &halved);
        let arm = tip - depth + b.root;
        if open <= Fix128::ZERO || arm >= b.balance(open) {
            return Some(SplitTouch {
                depth,
                open,
                lean,
                arm,
                tip,
            });
        }
        let (depth, open, lean) = self.search(down, None, self.steepest, Fix128::ZERO, &halved);
        let arm = b.balance(open);
        let found = depth + arm - b.root;
        if found <= b.config.height {
            // rounding may put the tip of a crack just in balance a last place higher
            return Some(SplitTouch {
                depth,
                open,
                lean,
                arm,
                tip: found.max(tip),
            });
        }
        // the crack ends where the block ends
        let tip = tip.max(b.config.height);
        let limit = Fix128::from_int(STEEPEST_AT_THE_END);
        let (depth, open, lean) = self.search(down, Some(tip), limit, Fix128::ZERO, &halved);
        let arm = tip - depth + b.root;
        // where no lean gives a balance the search ends at its limit: nothing holds the ball there
        let balanced = (lean - limit).abs() > Fix128::from_raw(0, 1 << 24);
        (arm > Fix128::ZERO && balanced).then_some(SplitTouch {
            depth,
            open,
            lean,
            arm,
            tip,
        })
    }

    /// What the arms do to a ball `aside` of the middle that touches them from `first` on, with the
    /// crack's tip at `tip` before. `slit` is the contact in the slit for that place aside, where it
    /// is known: a crack that goes is then read off. `halved` counts the searches that had to halve.
    ///
    /// It is read off where the contact is in the slit or where that begins, the arm in balance is at
    /// least 0.385 R, the centre is at the top or below, and the tip in balance is deeper than the
    /// one there was by more than 1e-9 m. The search with the tip kept would find there that the
    /// crack goes, so the same contact comes out. Everywhere else both searches are done.
    fn grip(
        &self,
        down: Fix128,
        tip: Fix128,
        [aside, first]: [Fix128; 2],
        slit: Option<&Slit>,
        halved: &Cell<u32>,
    ) -> Grip {
        let b = &self.block;
        let zero = Fix128::ZERO;
        let free = |tip| Grip {
            depth: zero,
            open: zero,
            arm: zero,
            tip,
            energy: zero,
            press: zero,
            lean: zero,
        };
        if down <= first {
            return free(tip);
        }
        let limit = self.limit(aside);
        let near = Fix128::from_ratio(1, 1_000_000_000);
        let known = slit
            .and_then(|slit| self.going(down, aside, slit))
            .filter(|(_, found)| *found - tip > near);
        let (grip, found) = if let Some(known) = known {
            #[cfg(all(test, feature = "std"))]
            tally::read_off();
            known
        } else {
            let (depth, open, lean) = self.search(down, Some(tip), limit, aside, halved);
            let (arm, root) = (tip - depth + b.root, spread(open, aside));
            if root <= zero || arm >= b.balance(root) {
                return self.hold([depth, open, lean, arm], aside, tip);
            }
            let (depth, open, lean) = self.search(down, None, limit, aside, halved);
            let arm = b.balance(spread(open, aside));
            (
                self.hold([depth, open, lean, arm], aside, tip),
                depth + arm - b.root,
            )
        };
        if found <= b.config.height {
            return Grip {
                tip: found.max(tip),
                ..grip
            };
        }
        let tip = tip.max(b.config.height);
        let limit = Fix128::from_int(if aside.is_zero() {
            STEEPEST_AT_THE_END
        } else {
            STEEPEST_ASIDE
        });
        let (depth, open, lean) = self.search(down, Some(tip), limit, aside, halved);
        let arm = tip - depth + b.root;
        // no lean gives a balance: the arms hold nothing there
        if arm > zero && (lean - limit).abs() > Fix128::from_raw(0, 1 << 24) {
            self.hold([depth, open, lean, arm], aside, tip)
        } else {
            free(tip)
        }
    }

    /// What arms of the length `arm` do that are touched at `depth`, opened by `open` and lean by `lean`.
    fn hold(&self, [depth, open, lean, arm]: [Fix128; 4], aside: Fix128, tip: Fix128) -> Grip {
        let root = spread(open, aside);
        let stiff = self.block.bend / (arm * arm * arm);
        Grip {
            depth,
            open,
            arm,
            tip,
            energy: stiff * root * root,
            // Q_W / 2
            press: stiff
                * if aside <= open {
                    open
                } else {
                    (open + aside).max(Fix128::ZERO).half()
                },
            lean,
        }
    }

    /// The contact while the crack goes and how deep its tip is then (m), without a search: in the
    /// slit, or where the slit begins. There the edge's lean jumps from the face's to 0, and for a
    /// stretch of the way the ball touches just that place. Its lean follows from the ball's depth.
    /// `None` on the notch's face, and with the centre above the top: a search can end right at the
    /// top's corner from there.
    fn going(&self, down: Fix128, aside: Fix128, slit: &Slit) -> Option<(Grip, Fix128)> {
        let (b, zero) = (&self.block, Fix128::ZERO);
        if down.is_negative() {
            return None;
        }
        if let Some(tip) = slit.tip_at(down, b) {
            let depth = tip - slit.arm + b.root;
            return Some((Grip { depth, ..slit.grip }, tip));
        }
        let lean = self
            .lean_at(b.config.notch_depth - down)
            .filter(|lean| *lean < self.limit(aside))?;
        let past = |slit| self.steeper(down, None, aside, lean, slit) > zero;
        // less steep than the face, the ball can't touch the face at all
        if past(true) || (lean > self.face() && !past(false)) {
            return None;
        }
        let (depth, open) = self.place(down, lean);
        let arm = b.balance(spread(open, aside));
        self.is_long(arm).then(|| {
            (
                self.hold([depth, open, lean, arm], aside, zero),
                depth + arm - b.root,
            )
        })
    }

    /// Whether an arm in balance is long enough for its contact to be read off.
    fn is_long(&self, arm: Fix128) -> bool {
        arm >= self.radius * Fix128::from_ratio(READ_OFF.0, READ_OFF.1)
    }

    /// The contact in the slit `aside` of the middle while the crack goes. `None` if no lean up to
    /// the limit is steep enough, or if the arm is too short for the contact to be read off.
    fn in_the_slit(&self, aside: Fix128, halved: &Cell<u32>) -> Option<Slit> {
        let limit = self.limit(aside);
        // any depth from the notch's end on says the same
        let down = self.block.config.notch_depth;
        let (_, open, lean) = self.search(down, None, limit, aside, halved);
        let upright = Fix128::ONE / (Fix128::ONE + lean * lean).sqrt();
        let arm = self.block.balance(spread(open, aside));
        (lean < limit && self.is_long(arm)).then(|| Slit {
            sink: self.radius * lean * upright,
            arm,
            grip: self.hold([Fix128::ZERO, open, lean, arm], aside, Fix128::ZERO),
        })
    }

    /// What the arms hold (J) and push a ball `off` the middle outwards with (N), the crack's tip
    /// kept at `tip`. Below 0 is the other side.
    fn swing(
        &self,
        down: Fix128,
        tip: Fix128,
        off: Fix128,
        halved: &Cell<u32>,
    ) -> (Fix128, Fix128) {
        let b = &self.block;
        let zero = Fix128::ZERO;
        // above the block nothing is touched, however far off it is
        if down <= -self.radius {
            return (zero, zero);
        }
        let aside = off.abs();
        let limit = Fix128::from_int(STEEPEST_ASIDE);
        let (depth, open, _) = self.search(down, Some(tip), limit, aside, halved);
        let arm = tip - depth + b.root;
        if arm <= zero {
            return (zero, zero);
        }
        let stiff = b.bend / (arm * arm * arm);
        let root = spread(open, aside);
        // Q_e
        let out = if aside <= open {
            aside.double()
        } else {
            (open + aside).max(zero)
        };
        let force = stiff * out;
        (
            stiff * root * root,
            if off.is_negative() { -force } else { force },
        )
    }

    /// The lean at which ball and edge fit: with it the depth of the contact and the opening.
    /// `tip` is where the crack stays, or none for a crack in balance. `limit` is the steepest lean
    /// looked at, `aside` how far the centre is off the slit's middle, 0 or more. Off the middle
    /// both arms share one lean, `3 Q / (C Q_W)` past that of the face with `Q` as in [`spread`];
    /// in the middle that is `3 W / (2 C)`.
    ///
    /// The edge has three pieces: the top corner, the face of the notch and the slit below it. The
    /// leans at which the contact gets from one to the next follow from the place alone. Between
    /// them what is looked for has no jump, and [`close_in`] finds it.
    ///
    /// Above the slit no contact leans less than the face does unbent. Where the ball would lean
    /// less there may be nothing it touches yet, and a crack in balance has no arm there: that
    /// says nothing of the leans beyond.
    ///
    /// Closing in takes at most 64 rounds. A search that isn't done by then halves 64 times from the
    /// start, which always ends, and `halved` counts it.
    fn search(
        &self,
        down: Fix128,
        tip: Option<Fix128>,
        limit: Fix128,
        aside: Fix128,
        halved: &Cell<u32>,
    ) -> (Fix128, Fix128, Fix128) {
        #[cfg(all(test, feature = "std"))]
        tally::searched(tip.is_some());
        let zero = Fix128::ZERO;
        let depth = self.block.config.notch_depth;
        let more = |lean, slit| self.steeper(down, tip, aside, lean, slit);
        let at = |lean| {
            let (depth, open) = self.place(down, lean);
            (depth.max(zero), open.max(-aside), lean)
        };
        let (mut low, mut slit) = (zero, down >= depth);
        if down.is_negative() {
            low = self.lean_at(-down).map_or(limit, |lean| lean.min(limit));
        }
        let mut end = None;
        if !slit {
            low = low.max(self.face()).min(limit);
            end = self.lean_at(depth - down).filter(|end| *end < limit);
            if let Some(past) = end.filter(|end| *end <= low) {
                (low, slit) = (past, true);
            }
        }
        let mut at_low = more(low, slit);
        if at_low <= zero {
            return at(low);
        }
        let mut high = None;
        if !slit {
            if let Some(end) = end {
                let face = more(end, false);
                if face <= zero {
                    high = Some((end, face));
                } else {
                    at_low = more(end, true);
                    if at_low <= zero {
                        return at(end);
                    }
                    (low, slit) = (end, true);
                }
            }
        }
        let (high, at_high) = high.unwrap_or_else(|| (limit, more(limit, slit)));
        if at_high > zero {
            return at(limit);
        }
        let near = Fix128::from_raw(0, 1 << 32);
        let ends = [(low, at_low), (high, at_high)];
        let lean = close_in(|lean| more(lean, slit), ends, near, ROUNDS).unwrap_or_else(|| {
            halved.set(halved.get().saturating_add(1));
            self.halved(down, tip, limit, aside)
        });
        at(lean)
    }

    /// The lean of [`Self::search`] by halving alone, should closing in need too many looks.
    fn halved(&self, down: Fix128, tip: Option<Fix128>, limit: Fix128, aside: Fix128) -> Fix128 {
        let (mut low, mut high) = (Fix128::ZERO, limit);
        for _ in 0..ROUNDS {
            let lean = (low + high).half();
            let depth = self.place(down, lean).0;
            let slit = depth >= self.block.config.notch_depth;
            let early = !slit && lean < self.face();
            if depth.is_negative()
                || early
                || self.steeper(down, tip, aside, lean, slit) > Fix128::ZERO
            {
                low = lean;
            } else {
                high = lean;
            }
        }
        (low + high).half()
    }

    /// The lean of the notch's face while the arm is straight.
    fn face(&self) -> Fix128 {
        self.block.config.notch / self.block.config.notch_depth
    }

    /// Depth of the contact and the opening there, for a ball that touches at `lean`.
    fn place(&self, down: Fix128, lean: Fix128) -> (Fix128, Fix128) {
        let (c, one, zero) = (&self.block.config, Fix128::ONE, Fix128::ZERO);
        let upright = one / (one + lean * lean).sqrt();
        let depth = down + self.radius * lean * upright;
        let gap = c.notch * (one - depth.max(zero) / c.notch_depth).max(zero);
        (depth, self.radius * upright - gap)
    }

    /// The lean at which the contact is `below` the centre, 0 or more. `None` if the ball doesn't
    /// reach that far.
    fn lean_at(&self, below: Fix128) -> Option<Fix128> {
        let part = below / self.radius;
        (part < Fix128::ONE).then(|| part / (Fix128::ONE - part * part).sqrt())
    }

    /// Above 0 if the contact is at a steeper lean than `lean`, with the contact in the `slit` or
    /// above it: `3 Q / Q_W` less the arm times the lean past that of the face.
    fn steeper(
        &self,
        down: Fix128,
        tip: Option<Fix128>,
        aside: Fix128,
        lean: Fix128,
        slit: bool,
    ) -> Fix128 {
        let (b, zero) = (&self.block, Fix128::ZERO);
        let (depth, open) = self.place(down, lean);
        let arm = tip.map_or_else(|| b.balance(spread(open, aside)), |t| t - depth + b.root);
        let face = if slit { zero } else { self.face() };
        // 3 W / (2 C), without a division by an arm of no length
        lever(open, aside) * Fix128::from_ratio(3, 2) - (lean - face) * arm.max(zero)
    }

    /// Depth of the tip of a crack in balance (m) with the centre at `down` and `aside` of the
    /// middle, wherever the block ends. Read off `slit` where the contact is in it.
    fn balanced_tip(
        &self,
        down: Fix128,
        aside: Fix128,
        slit: Option<&Slit>,
        halved: &Cell<u32>,
    ) -> Fix128 {
        if let Some((_, tip)) = slit.and_then(|slit| self.going(down, aside, slit)) {
            #[cfg(all(test, feature = "std"))]
            tally::read_off();
            return tip;
        }
        let limit = self.limit(aside);
        let (depth, open, _) = self.search(down, None, limit, aside, halved);
        depth + self.block.balance(spread(open, aside)) - self.block.root
    }

    /// The steepest lean looked at before the crack has reached the block's end.
    fn limit(&self, aside: Fix128) -> Fix128 {
        if aside.is_zero() {
            self.steepest
        } else {
            Fix128::from_int(STEEPEST_ASIDE)
        }
    }

    /// The deepest place of the centre (m) at which a hand may let the ball go: there the crack
    /// in balance leaves two thicknesses of the block. Always below the first touch, where the
    /// arms aren't open yet. Friction isn't in it.
    ///
    /// It follows from the block and the ball alone, no contact is searched at a place. In
    /// balance `C² = reach · W`, so the lean past that of the face is `3 W / (2 C)`, and
    /// `W = u² · reach · 4 / 9` with `u` that lean. Every piece of the edge then has its own
    /// form; on the notch's face depth and `C` both grow with `u`, and one halving between
    /// known ends finds it.
    #[must_use]
    pub fn deepest_by_hand(&self) -> Fix128 {
        let b = &self.block;
        let c = &b.config;
        let one = Fix128::ONE;
        let zero = Fix128::ZERO;
        let tip = c.height - c.arm * Fix128::from_int(LAST);
        let upright = |lean: Fix128| one / (one + lean * lean).sqrt();
        let open = |u: Fix128| u * u * b.reach * Fix128::from_ratio(4, 9);
        // W is at most R, and so u at most this
        let most = (self.radius * Fix128::from_ratio(9, 4) / b.reach).sqrt();
        let halve = |low: Fix128, high: Fix128, more: &dyn Fn(Fix128) -> bool| {
            let (mut low, mut high) = (low, high);
            for _ in 0..ROUNDS {
                let u = (low + high).half();
                if more(u) {
                    low = u;
                } else {
                    high = u;
                }
            }
            (low + high).half()
        };
        // the centre above a contact on an edge, from R / sqrt(1 + T²) = `across`
        let above = |across: Fix128| {
            (self.radius * self.radius - across * across)
                .max(zero)
                .sqrt()
        };

        // below the notch: the same opening at every depth
        let u = halve(zero, most, &|u| open(u) < self.radius * upright(u));
        let arm = b.balance(open(u));
        let depth = tip - arm + b.root;
        if depth >= c.notch_depth {
            depth - self.radius * u * upright(u)
        } else {
            let face = c.notch / c.notch_depth;
            let gap = |u: Fix128| self.radius * upright(u + face) - open(u);
            // the contact at the face's lower end
            let end = halve(zero, most, &|u| gap(u) > zero);
            let arm = tip - c.notch_depth + b.root;
            if b.balance(open(end)) <= arm {
                c.notch_depth - above(arm * arm / b.reach)
            } else {
                // and at its upper end
                let top = halve(zero, end, &|u| gap(u) > c.notch);
                if b.balance(open(top)) <= tip + b.root {
                    let depth = |u: Fix128| c.notch_depth * (one - gap(u) / c.notch);
                    let u = halve(top, end, &|u| depth(u) + b.balance(open(u)) - b.root < tip);
                    let lean = u + face;
                    depth(u) - self.radius * lean * upright(lean)
                } else {
                    let arm = tip + b.root;
                    -above(arm * arm / b.reach + c.notch)
                }
            }
        }
    }

    /// Whether a hand may let the ball go with the centre at `down` and the crack at `tip`:
    /// the longer of the crack and its balance leaves two thicknesses.
    #[must_use]
    pub fn may_let_go(&self, down: Fix128, tip: Fix128) -> bool {
        let c = &self.block.config;
        tip + c.arm * Fix128::from_int(LAST) <= c.height && down <= self.deepest_by_hand()
    }

    /// The most [`Self::coarse_miss`] may be (m).
    pub const MAX_MISS: Fix128 = Fix128::from_raw(0, 0x00d8_44d0_13a9_2a30);

    /// The most the crack's end can be off by because the ball stops somewhere within a substep of
    /// `substep` (s), in metres: `(2/3) h² (Γ B / m) r² f`, with `r` how far the tip runs for each
    /// metre of the ball and `f = (1 + μ / T) / (1 − μ T)`. The larger of the two places where
    /// the crack can begin to go on counts: on the notch's face and on the top corner.
    #[must_use]
    pub fn coarse_miss(&self, substep: Fix128) -> Fix128 {
        let b = &self.block;
        let c = &b.config;
        let (one, int) = (Fix128::ONE, Fix128::from_int);
        let barred = int(1_000_000);
        let pull = c.toughness * c.width / self.mass * substep * substep * Fix128::from_ratio(2, 3);
        let miss = |lean: Fix128, run: Fix128| {
            let left = one - c.friction * lean;
            if left <= Fix128::from_ratio(1, 1_000_000) {
                return barred;
            }
            (pull * run * run * (one + c.friction / lean) / left).min(barred)
        };
        // on the face the contact wanders down with the ball
        let arm = c.cut - c.notch_depth + b.root;
        let open = arm * arm / b.reach;
        let lean = c.notch / c.notch_depth + (open * Fix128::from_ratio(3, 2)) / arm;
        let slant = one + lean * lean;
        let bow = self.radius * Fix128::from_ratio(3, 2) / (b.reach * slant * slant.sqrt());
        let run = one
            + (one + bow) * (b.reach * lean / arm - Fix128::from_ratio(3, 2))
                / (int(2) + bow * Fix128::from_ratio(3, 2));
        let face = miss(lean, run);
        // on the corner it stays, as long as the ball leans steeper there
        let arm = c.cut + b.root;
        let across = c.notch + arm * arm / b.reach;
        if across >= self.radius {
            return face;
        }
        let corner = (self.radius * self.radius - across * across).sqrt() / across;
        if corner <= c.notch / c.notch_depth + (arm * Fix128::from_ratio(3, 2)) / b.reach {
            return face;
        }
        face.max(miss(corner, b.reach * corner / arm.double()))
    }

    /// Whether the crack needs hardly more force than the ball weighs under `gravity` (m/s²):
    /// `1 ≤ F / W < 1 + u² / (8 g (3.3 mm − g h² / 2))` with `h` = 1/240 s and `u = g h`, whatever
    /// the substep is. Below 1 the weight alone splits the block.
    #[must_use]
    pub fn near_balance(&self, gravity: Fix128) -> bool {
        let b = &self.block;
        let c = &b.config;
        let (one, int) = (Fix128::ONE, Fix128::from_int);
        // T⁴ (1 + T²) = (3 R / 4)² Γ B / (E I) = (9 R / (4 reach))²
        let want = self.radius * Fix128::from_ratio(9, 4) / b.reach;
        let (mut low, mut high) = (Fix128::ZERO, int(10));
        for _ in 0..ROUNDS {
            let lean = (low + high).half();
            if lean * lean * (one + lean * lean).sqrt() < want {
                low = lean;
            } else {
                high = lean;
            }
        }
        let lean = (low + high).half();
        let left = one - c.friction * lean;
        if left <= Fix128::ZERO {
            return false;
        }
        let need = c.toughness * c.width * (one + c.friction / lean) / left;
        let weight = self.mass * gravity;
        let h = Fix128::from_ratio(1, 240);
        let room = Self::MAX_MISS - gravity * h * h.half();
        // gravity so strong that one substep's fall is past the room: near at any force over it
        if need < weight {
            return false;
        }
        room <= Fix128::ZERO || (need - weight) * int(8) * room < weight * gravity * h * h
    }

    /// What the two arms hold by being bent (J).
    #[must_use]
    pub fn held(&self, at: &SplitTouch) -> Fix128 {
        self.press(at) * at.open
    }

    /// What each arm presses with (N).
    #[must_use]
    pub fn press(&self, at: &SplitTouch) -> Fix128 {
        self.block.press(at.open, at.arm)
    }

    /// The least force that moves the ball down (N), `None` if it is jammed: no force does.
    #[must_use]
    pub fn down(&self, at: &SplitTouch) -> Option<Fix128> {
        let mu = self.block.config.friction;
        let left = Fix128::ONE - mu * at.lean;
        (left > Fix128::ZERO).then(|| self.press(at).double() * (at.lean + mu) / left)
    }

    /// The force with which the arms push the ball up once friction is overcome (N), below 0 if
    /// friction alone holds it.
    #[must_use]
    pub fn up(&self, at: &SplitTouch) -> Fix128 {
        let mu = self.block.config.friction;
        self.press(at).double() * (at.lean - mu) / (Fix128::ONE + mu * at.lean)
    }

    /// What rubs away for a metre of way down (N), `None` if the ball is jammed.
    #[must_use]
    pub fn rubbed_down(&self, at: &SplitTouch) -> Option<Fix128> {
        let mu = self.block.config.friction;
        let left = Fix128::ONE - mu * at.lean;
        (left > Fix128::ZERO).then(|| self.along(at) / left)
    }

    /// What rubs away for a metre of way up (N). With [`Self::up`] it makes up what the arms give
    /// back for that metre, `2 P T`: who follows a ball on its way back keeps the energy's books with
    /// the two.
    #[must_use]
    pub fn rubbed_up(&self, at: &SplitTouch) -> Fix128 {
        self.along(at) / (Fix128::ONE + self.block.config.friction * at.lean)
    }

    /// `2 μ P (1 + T²)`
    fn along(&self, at: &SplitTouch) -> Fix128 {
        let slant = Fix128::ONE + at.lean * at.lean;
        self.press(at).double() * self.block.config.friction * slant
    }

    /// Whether the ball jams where it first touches: friction holds it there against any force.
    #[must_use]
    pub fn jams(&self) -> bool {
        // `steepest` is the lean at the first touch and 1 more
        self.block.config.friction * (self.steepest - Fix128::ONE) >= Fix128::ONE
    }

    /// What is left when the block falls apart, `None` while two arm thicknesses or more are
    /// ahead of the crack.
    #[must_use]
    pub fn falls_apart(&self, at: &SplitTouch) -> Option<SplitRest> {
        let c = &self.block.config;
        past(at.tip + c.arm * Fix128::from_int(LAST), c.height).then(|| {
            let split = c.toughness * c.width * (c.height - at.tip).max(Fix128::ZERO);
            SplitRest {
                split,
                lost: self.held(at) - split,
            }
        })
    }
}

#[cfg(test)]
#[path = "../tests/analytic_split_block.rs"]
mod analytic_split_block_oracle;

#[cfg(all(test, feature = "std"))]
#[path = "../tests/lib/split_block_search_oracles.rs"]
mod split_block_search_oracles;
#[cfg(all(test, feature = "std"))]
use split_block_search_oracles::tally;
