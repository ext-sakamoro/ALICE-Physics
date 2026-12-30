//! A block that balls press lasting dents into, as a resident of a [`crate::PhysicsWorld`]: a ball
//! falls on clay, lead or aluminium, leaves a dent, jumps back a little and ends up lying in it.
//! The harder the block, the smaller the dent and the higher the rebound. [`crate::pressure`] is a
//! field of pressure and wear at rates one sets; it knows no hardness.
//!
//! # MODEL: constant pressure while it gives way, one balance of energy for a hit
//!
//! - **方程式 (equations)**: while the block gives way the pressure under the ball is its hardness
//!   `H`: the force is `P = H A`, `A` the area of contact seen from above, and pressing away a
//!   volume `V` costs `H V`. When the ball turns round the block springs back and gives
//!   `W = 3 P² / (10 a E*)`, `a` the radius of a circle of area `A` and `E*` the stiffness, which is
//!   `0.3 √π (H / E*) H A^(3/2)`. A ball that arrives with the energy `E` and presses with `w` stops
//!   at the first depth `s` where `H A ≥ w` and `H V + W ≥ E + w s`. What is left, `E + w s − H V`,
//!   springs back; the share `spring_keep` of it returns to the ball.
//! - **単位 (units)**: metres, seconds, kilograms; `H` and `E*` in pascal.
//! - **保存則 (conservation)**: the energy of the balls, plus [`DentLedger::pressed`],
//!   [`DentLedger::lost`], [`DentLedger::rubbed`] and [`DentLedger::spun`], less
//!   [`DentLedger::others`], stays what it was. The energy of a ball never rises by a hit. The
//!   block is fast to the ground, which takes up the momentum: [`DentLedger::push`].
//! - **適用範囲 (range)**: [`DentError`] lists the limits of a block and a ball, [`DentReason`] what
//!   a step is refused for. Gravity points straight down.
//! - **近似 (approximations)**: the block is a grid of heights over a flat ground plan. What is
//!   pressed away is gone, there is no rim. Between the cells the ball is held by a parabola
//!   through the highest cells under it. The ball is pressed straight down, on slopes too, and
//!   leaves along the normal of the surface. The time course of a hit is not followed: depth and
//!   rebound come from the energy, and the way down takes as many substeps as the ball needs at the
//!   speed its remaining energy gives. The world takes a body's speed from its way over the
//!   substep, so the two cannot be chosen apart: a ball goes along the surface only as far as its
//!   energy pays for, `m (g h)² / 8` aside for a turn within the substep.
//! - **検証 (validation)**: `tests/analytic_dent_block.rs`.
//! - **段 (tiers)**: L0 only.
//!
//! The force and the spring-back are eq. 2.8 and 2.12 of A. Ruiz-Angulo, S. Roshankhah and M. L.
//! Hunt, J. Fluid Mech. 871 (2019), 1044, who name K. L. Johnson, Contact Mechanics (1985). There
//! `H V` alone takes up all of `E` and the spring-back is taken from it afterwards; here `W` is part
//! of the balance, so a ball never leaves faster than it came.
//!
//! # Against measurements
//!
//! The paper drops a steel ball of 12.7 mm on three aluminium alloys and gives `e = 0.9 − 0.012 U*`
//! as its best line, `U*` the speed over the one at which the metal yields.
//!
//! | `U*` | measured line | this law, `H` = 1.75 `Y` | this law, `H` = 2.8 `Y` |
//! |---|---|---|---|
//! | 5 | 0.84 | 0.77 | 0.86 |
//! | 10 | 0.78 | 0.70 | 0.81 |
//! | 20 | 0.66 | 0.63 | 0.75 |
//!
//! `Y` is the yield strength. That is no proof: the paper itself says that these speeds are not yet
//! in the fully plastic range the law is made for.
//!
//! # A ball on a ball
//!
//! A ball in the clay carries at most its own weight again; more is refused. A heavier ball is
//! refused only after three averaging times or more, 3/4 s for balls up to 0.09 m, and the dent made
//! until then stays: with 1.2 to 8 kg on 1 kg it was never deeper than that of a single ball with
//! both masses laid on at once, with 19 kg up to 1.9 times as deep. That a load up to the ball's own
//! weight ends at the right depth is covered by the measured cases, not by a proof. Take the upper
//! ball away and let one step pass before another is laid on, or call
//! [`DentBlockParticipant::remove_ball`].
//!
//! The world parts two balls after the block has acted, so the lower one is shown about
//! `(m₂ / m)² g h²` too deep, inside the block: 0.17 mm for an equal ball at 4 substeps of a 60th.
//! A ball about 19 times as heavy or more can press it in by more than its radius that way; the
//! block sees that one substep late, so such a step may pass and the next ones are refused
//! ([`DentReason::Moved`]) until the lower ball is put higher or taken off the list.
//!
//! # What it does not show
//!
//! - No rim, no crack, no hardening, no dependence on how fast it is pressed; balls stay round, and
//!   only listed balls are held.
//! - The block has no sides and no underside: what comes from there passes through, until it is
//!   above the surface or beside the block again. It never moves.
//! - Hardness in a fast hit is higher than that measured in a workshop. Below the speed at which the
//!   metal yields at all the real rebound is 1; here it is nearly 1.
//! - `spring_keep` is a number one sets, no measured value: without it a ball would bounce in its
//!   own dent for ever.
//! - A hit whose dent is narrower than 3 cells is coarse ([`DentHit::is_coarse`]): at 2.7 cells
//!   across its radius the depth was 1.3 % off and the rebound's energy 16 %.
//!
//! # Determinism
//!
//! Cells are gone through in the order of their numbers, balls in the order they were listed, and
//! gaps are joined from the highest down. Every search has a fixed number of halvings.

use crate::math::{Fix128, Vec3Fix};
use crate::math_util::{held, past};
use crate::vehicle::Fnv;
use crate::world_participant::{
    ObservationSink, Participant, ParticipantFault, ParticipantKind, StateError, StepRule,
    SubstepCtx,
};

#[cfg(not(feature = "std"))]
use alloc::{collections::BinaryHeap, vec, vec::Vec};
#[cfg(feature = "std")]
use std::collections::BinaryHeap;

/// Snapshot tag of [`DentBlockParticipant`]: the ASCII code `DENT`, big endian.
pub const DENT_BLOCK_PARTICIPANT_KIND: ParticipantKind =
    ParticipantKind::new(u32::from_be_bytes(*b"DENT"));

/// Observation channel of [`DentBlockParticipant`]: energy pressed into dents (J).
pub const DENT_BLOCK_OBS_PRESSED: u32 = 0;
/// Observation channel of [`DentBlockParticipant`]: how deep the deepest dent is (m).
pub const DENT_BLOCK_OBS_DEEPEST: u32 = 1;

/// The fewest cells along a side.
pub const DENT_BLOCK_MIN_SIDE: usize = 2;
/// The most cells along a side.
pub const DENT_BLOCK_MAX_SIDE: usize = 64;
/// The most balls a block holds.
pub const DENT_BLOCK_MAX_BALLS: usize = 16;
/// A ball's radius is at least so many cells.
pub const DENT_BLOCK_MIN_REACH: i64 = 8;
/// The fewest substeps of a world step with a listed ball.
pub const DENT_BLOCK_MIN_SUBSTEPS: usize = 2;
/// The most looks along the way of one substep, each half a radius on.
pub const DENT_BLOCK_MAX_LOOKS: i64 = 16;

/// Energies end here (J).
const MAX_ENERGY: Fix128 = Fix128::from_int(1 << 60);
/// Speeds end here (m/s): their squares stay in range.
const MAX_SPEED: Fix128 = Fix128::from_int(1 << 30);
/// The corner of a block is at most so far from 0 (m).
const MAX_PLACE: Fix128 = Fix128::from_int(1_000_000);
/// 2⁻⁴⁰: lengths (m) closer than this are the same.
const TINY: Fix128 = Fix128::from_raw(0, 1 << 24);
/// 2⁻³⁰: speeds (m/s) closer than this are the same; also the part of a load or a way left to
/// rounding.
const SLACK: Fix128 = Fix128::from_raw(0, 1 << 34);
/// 2⁻⁵⁰: a bend of the surface (m) or a slip (m/s) below this is none.
const NONE: Fix128 = Fix128::from_raw(0, 1 << 14);
/// One over the time (s) a push must last to count as weight.
const STEADY_RATE: Fix128 = Fix128::from_int(60);
/// Heavy averaging times in a row after which a load is refused.
const HEAVY: u8 = 3;
/// `0.3 √π`, to the nearest.
const SPRING: Fix128 = Fix128::from_raw(0, 0x881f_dc54_fe16_ccbe);
/// The lemniscate constant, to the nearest: a ball laid on at once that sinks exactly one radius
/// is back after so many `√(R / g)`.
const LEMNISCATE: Fix128 = Fix128::from_raw(2, 0x9f3f_29f3_ea16_0dcf);

/// The longest substep a block with a listed ball takes, `1 / 240` s.
#[must_use]
pub fn dent_block_longest_substep() -> Fix128 {
    Fix128::from_ratio(1, 240)
}

/// Why a block or a ball was not taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DentError {
    /// The cells along a side: 2 to 64.
    Cells,
    /// The side of a cell: 2⁻¹⁴ m (0.06 mm) to 1.25 m.
    Cell,
    /// The place of the corner: at most 1,000 km from 0.
    Place,
    /// The thickness: above 0, at most 1,000 m.
    Thickness,
    /// The hardness: 10³ to 10¹⁰ Pa.
    Hardness,
    /// The stiffness: 10⁴ to 10¹² Pa, and not below the hardness.
    Stiffness,
    /// The share of the spring-back that is kept: 0 to 1.
    Keep,
    /// The friction: 0 to 10.
    Friction,
    /// More than 16 balls.
    Balls,
    /// The ball is on the list already.
    Listed,
    /// The ball's mass: 10⁻⁵ to 10⁷ kg.
    Mass,
    /// The ball's radius: 1 mm to 10 m, and at least 8 cells.
    Radius,
}

impl DentError {
    /// The limit in words.
    #[must_use]
    pub const fn word(self) -> &'static str {
        match self {
            Self::Cells => "a side has 2 to 64 cells",
            Self::Cell => "a cell is 0.06 mm to 1.25 m wide",
            Self::Place => "the corner lies at most 1000 km from 0",
            Self::Thickness => "the thickness is above 0 and at most 1000 m",
            Self::Hardness => "the hardness is 1e3 to 1e10 Pa",
            Self::Stiffness => "the stiffness is 1e4 to 1e12 Pa and not below the hardness",
            Self::Keep => "the share of the spring-back that is kept is 0 to 1",
            Self::Friction => "the friction is 0 to 10",
            Self::Balls => "a block holds at most 16 balls",
            Self::Listed => "the ball is on the list already",
            Self::Mass => "a ball weighs 1e-5 to 1e7 kg",
            Self::Radius => "a ball's radius is 1 mm to 10 m and at least 8 cells",
        }
    }
}

impl core::fmt::Display for DentError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.word())
    }
}

#[cfg(feature = "std")]
impl std::error::Error for DentError {}

/// What a step was refused for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DentReason {
    /// A substep longer than 1/240 s, or fewer than 2 of them in a step.
    Substep,
    /// Gravity on the ball does not point straight down, or is not 2⁻¹⁶ to 1,000 m/s².
    Gravity,
    /// The body is no ball the block can hold any more: its mass or radius left the limits.
    Ball,
    /// The ball would go more than 8 radii in one substep.
    Far,
    /// One push would press more than a radius deep.
    Deep,
    /// The dent would be deeper than the block is thick.
    Through,
    /// Something moved the ball more than a radius into the block.
    Moved,
    /// More than the ball's own weight lies on it.
    Load,
    /// An energy passed 2⁶⁰ J, or a speed 2³⁰ m/s.
    Range,
}

impl DentReason {
    /// What for, and what helps.
    #[must_use]
    pub const fn word(self) -> &'static str {
        match self {
            Self::Substep => "a block with balls needs 2 substeps or more, of 1/240 s at most",
            Self::Gravity => {
                "gravity on a listed ball has to point straight down, up to 1000 m/s^2"
            }
            Self::Ball => {
                "a listed body is no ball the block can hold: 1e-5 to 1e7 kg, radius 1 mm to 10 m and at least 8 cells"
            }
            Self::Far => {
                "a listed ball would go more than 8 radii in one substep: slow it down or take more substeps"
            }
            Self::Deep => {
                "one push would press a ball more than its radius deep: slow it down, or take it off the list"
            }
            Self::Through => {
                "the dent would be deeper than the block is thick: slow the ball down, or take it off the list"
            }
            Self::Moved => {
                "something moved a ball more than its radius into the block: put it higher or take \
                 it off the list, to take away what pressed it is not enough"
            }
            Self::Load => {
                "more than its own weight lies on a ball: take the upper ball away and let one step pass, or take the lower one off the list"
            }
            Self::Range => "an energy of a listed ball is past 2^60 J, or its speed past 2^30 m/s",
        }
    }
}

/// Why the last step was refused, and for which ball.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DentRefusal {
    /// What for.
    pub reason: DentReason,
    /// The stable id of the ball ([`crate::PhysicsWorld::body_stable_id`]).
    pub ball: u64,
}

impl core::fmt::Display for DentRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.reason.word())
    }
}

/// A block as it is handed in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DentBlockConfig {
    /// Cells along x and z.
    pub cells: [usize; 2],
    /// Side of a cell (m).
    pub cell: Fix128,
    /// The corner of the upper face with the least x and z (m).
    pub corner: Vec3Fix,
    /// How thick the block is (m): no dent gets deeper.
    pub thickness: Fix128,
    /// Hardness `H` (Pa).
    pub hardness: Fix128,
    /// Stiffness `E*` (Pa).
    pub stiffness: Fix128,
    /// The share of the spring-back that returns to the ball, 0 to 1.
    pub spring_keep: Fix128,
    /// Friction between ball and block.
    pub friction: Fix128,
}

/// Where the energy (J) and the momentum of the listed balls went.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DentLedger {
    /// `H V` of all dents
    pub pressed: Fix128,
    /// Not given back by the spring, and what a ball lost by turning, landing softly or leaving
    /// the list
    pub lost: Fix128,
    /// Heat of the friction
    pub rubbed: Fix128,
    /// Turned into spin by the friction
    pub spun: Fix128,
    /// Work on the balls by anything but the block and gravity
    pub others: Fix128,
    /// The momentum the block gave the balls (kg m/s)
    pub push: Vec3Fix,
}

/// The last finished hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DentHit {
    /// Stable id of the ball
    pub ball: u64,
    /// Where on the block, in the world (m)
    pub x: Fix128,
    /// Where on the block, in the world (m)
    pub z: Fix128,
    /// How deep the ball went from where it touched (m)
    pub depth: Fix128,
    /// Cells in contact at the bottom
    pub cells: u32,
    /// Energy the ball came with, along the normal (J)
    pub energy: Fix128,
}

impl DentHit {
    /// Whether fewer than 3 cells lay across the radius of the contact, so that depth and rebound
    /// are coarse: fewer than `9 π` cells.
    #[must_use]
    pub const fn is_coarse(&self) -> bool {
        self.cells < 29
    }
}

/// A ball on its way into the block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Push {
    /// Energy left
    energy: Fix128,
    /// Speed along the surface
    along: Vec3Fix,
    /// Normal of the surface where it touched
    normal: Vec3Fix,
    /// Momentum taken along the normal, for the friction
    taken: Fix128,
    /// Height at the last start; energy and pressed volume count from there
    start: Fix128,
    /// Height where this push began
    began: Fix128,
    /// Height where the ball touched
    touched: Fix128,
    /// Energy it came with
    came: Fix128,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Ball {
    id: u64,
    push: Option<Push>,
    /// Speed the block last showed; `None` before the first substep
    shown: Option<Vec3Fix>,
    /// The ball's speed less the shown one: a force chooses speed or place, not both
    lag: Vec3Fix,
    /// Energy at the end of the last substep, in the world's step form
    was: Fix128,
    /// What of `was` the shown speed does not have
    hidden: Fix128,
    /// The block carried or pressed it in the last substep
    carried: bool,
    /// Under the surface, from below or a side: `None` before the first substep
    under: Option<bool>,
    /// How far the parabola holds it above the highest cell
    sag: Fix128,
    /// Normal of the last contact
    normal: Vec3Fix,
    /// Mean of what others press along it (N)
    load: Fix128,
    /// Energy it was given too much when it turned on a slope
    owed: Fix128,
    /// Taken by others from its upward speed in this averaging time (N s)
    sum: Fix128,
    /// Length of this averaging time so far (s)
    time: Fix128,
    /// The block touched it in this averaging time
    touched: bool,
    /// Averaging times in a row with too much on it, 4 at most
    heavy: u8,
    /// As `sum`, over the running step without its first substep
    now: Fix128,
}

impl Ball {
    const fn new(id: u64) -> Self {
        const O: Fix128 = Fix128::ZERO;
        Self {
            id,
            push: None,
            shown: None,
            lag: Vec3Fix::ZERO,
            was: O,
            hidden: O,
            carried: false,
            under: None,
            sag: O,
            normal: Vec3Fix::new(O, Fix128::ONE, O),
            load: O,
            owed: O,
            sum: O,
            time: O,
            touched: false,
            heavy: 0,
            now: O,
        }
    }

    fn forget_load(&mut self) {
        self.heavy = 0;
        self.sum = Fix128::ZERO;
        self.time = Fix128::ZERO;
        self.touched = false;
    }
}

/// The height of the centre at which a ball touches its highest cell, and that cell.
#[derive(Clone, Copy)]
struct Top {
    height: Fix128,
    at: [usize; 2],
}

/// The part of the grid under a ball at `(x, z)`.
struct Under {
    x: Fix128,
    z: Fix128,
    /// Radius squared
    rr: Fix128,
    /// Cells from … to (exclusive) along x and z
    from: [usize; 2],
    to: [usize; 2],
}

/// What a ball is during one substep.
#[derive(Clone, Copy)]
struct Body {
    mass: Fix128,
    /// Inverse moment of inertia
    turn: Fix128,
    radius: Fix128,
    /// Fall (m/s²)
    g: Fix128,
    h: Fix128,
    spin: Vec3Fix,
}

/// Where a ball is after the substep and how fast.
#[derive(Clone, Copy)]
struct Moved {
    place: Vec3Fix,
    speed: Vec3Fix,
}

type Step<T> = Result<T, DentReason>;

fn times(a: Fix128, b: Fix128) -> Step<Fix128> {
    a.checked_mul(b).ok_or(DentReason::Range)
}

fn over(a: Fix128, b: Fix128) -> Step<Fix128> {
    a.checked_div(b).ok_or(DentReason::Range)
}

/// `|v|`, to full precision for short vectors
fn long(v: Vec3Fix) -> Fix128 {
    v.normalize_with_length_scaled().1
}

fn up(y: Fix128) -> Vec3Fix {
    Vec3Fix::new(Fix128::ZERO, y, Fix128::ZERO)
}

/// The greatest speed `s ≥ 0` along the unit vector `d` whose step form `s²/2 − g h s d_y / 2` is
/// `k`, 0 if there is none
fn speed_along(d: Vec3Fix, k: Fix128, gh: Fix128) -> Fix128 {
    let b = gh * d.y.half();
    let q = b * b + k.double();
    if q > Fix128::ZERO {
        (b + q.sqrt()).max(Fix128::ZERO)
    } else {
        Fix128::ZERO
    }
}

/// `along + a n`, `a ≥ 0` the greatest with the step form `k`; if there is none, `along` made slower
fn leaving(along: Vec3Fix, n: Vec3Fix, k: Fix128, gh: Fix128) -> Vec3Fix {
    let b = along.dot(n) - gh * n.y.half();
    let c = along.length_squared().half() - gh * along.y.half() - k;
    let q = b * b - c.double();
    if !q.is_negative() {
        let a = q.sqrt() - b;
        if !a.is_negative() {
            return along + n * a;
        }
    }
    let (d, _) = along.normalize_with_length_scaled();
    d * speed_along(d, k, gh)
}

impl Body {
    fn weight(&self) -> Fix128 {
        self.mass * self.g
    }

    /// Kinetic energy
    fn moving(&self, v: Vec3Fix) -> Step<Fix128> {
        times(self.mass, v.length_squared().half())
    }

    /// The speed an energy gives
    fn speed(&self, energy: Fix128) -> Step<Fix128> {
        Ok(over(energy.double(), self.mass)?.sqrt())
    }

    /// Kinetic and potential energy as the world's step keeps them in free fall:
    /// `m (u²/2 + g y − g h u_y / 2)`
    fn energy(&self, u: Vec3Fix, y: Fix128) -> Step<Fix128> {
        let lift = times(self.g, y - self.h * u.y.half())?;
        let e = times(self.mass, u.length_squared().half() + lift)?;
        if e.abs() > MAX_ENERGY {
            return Err(DentReason::Range);
        }
        Ok(e)
    }
}

// LIMITATION(COV-FRACT-079): No rim, no crack, no hardening, no dependence on how fast it is pressed
/// A block of a [`crate::PhysicsWorld`] into which listed balls press dents. See the module
/// documentation.
///
/// # Examples
///
/// ```
/// use alice_physics_core::dent_block::{DentBlockConfig, DentBlockParticipant};
/// use alice_physics_core::{Fix128, Vec3Fix};
///
/// let clay = DentBlockConfig {
///     cells: [64, 64],
///     cell: Fix128::from_ratio(3, 640),
///     corner: Vec3Fix::ZERO,
///     thickness: Fix128::from_ratio(3, 10),
///     hardness: Fix128::from_int(100_000),
///     stiffness: Fix128::from_int(10_000_000),
///     spring_keep: Fix128::from_ratio(4, 5),
///     friction: Fix128::ZERO,
/// };
/// let block = DentBlockParticipant::new(&clay)?;
/// assert!(block.heights().iter().all(|h| h.is_zero()));
/// # Ok::<(), alice_physics_core::dent_block::DentError>(())
/// ```
#[derive(Clone, Debug)]
pub struct DentBlockParticipant {
    config: DentBlockConfig,
    digest: u64,
    /// `H cell²`: the force of one cell in contact, the energy of a metre of it
    cell_force: Fix128,
    /// `W` for 0, 1, 2 … cells in contact
    spring: Vec<Fix128>,
    /// Over the upper face, 0 or less (m), `[i + k nx]`
    heights: Vec<Fix128>,
    balls: Vec<Ball>,
    ledger: DentLedger,
    last_hit: Option<DentHit>,
    refusal: Option<DentRefusal>,
}

impl DentBlockParticipant {
    /// The block of `config`, flat, with no ball listed.
    ///
    /// # Errors
    ///
    /// [`DentError`] for the first limit that is broken.
    pub fn new(config: &DentBlockConfig) -> Result<Self, DentError> {
        let int = Fix128::from_int;
        let side = DENT_BLOCK_MIN_SIDE..=DENT_BLOCK_MAX_SIDE;
        let [nx, nz] = config.cells;
        if !side.contains(&nx) || !side.contains(&nz) {
            return Err(DentError::Cells);
        }
        let within = |v: Fix128, [least, most]: [Fix128; 2], e: DentError| {
            held(v, most).filter(|v| !past(least, *v)).ok_or(e)
        };
        let cell = within(
            config.cell,
            [Fix128::from_raw(0, 1 << 50), Fix128::from_ratio(5, 4)],
            DentError::Cell,
        )?;
        let place = |v: Fix128| held(v, MAX_PLACE).ok_or(DentError::Place);
        let corner = Vec3Fix::new(
            place(config.corner.x)?,
            place(config.corner.y)?,
            place(config.corner.z)?,
        );
        let thickness = held(config.thickness, int(1000))
            .filter(|v| *v > Fix128::ZERO)
            .ok_or(DentError::Thickness)?;
        let hardness = within(
            config.hardness,
            [int(1000), int(10_000_000_000)],
            DentError::Hardness,
        )?;
        let stiffness = within(
            config.stiffness,
            [int(10_000).max(hardness), int(1_000_000_000_000)],
            DentError::Stiffness,
        )?;
        let share = |v: Fix128, most: Fix128, e: DentError| {
            held(v, most).filter(|v| !v.is_negative()).ok_or(e)
        };
        let config = DentBlockConfig {
            cells: config.cells,
            cell,
            corner,
            thickness,
            hardness,
            stiffness,
            spring_keep: share(config.spring_keep, Fix128::ONE, DentError::Keep)?,
            friction: share(config.friction, int(10), DentError::Friction)?,
        };
        // at most 10¹⁰ Pa · 1.6 m²; W for 4096 cells is at most 0.6 · 1.6e10 · 1.25 · 2.7e5 J
        let cell_force = hardness * cell * cell;
        let one = SPRING * (hardness / stiffness) * cell_force * cell;
        let spring = (0..=nx * nz)
            .map(|n| {
                let n = int(n as i64);
                one * (n * n.sqrt())
            })
            .collect();
        let mut made = Self {
            config,
            digest: 0,
            cell_force,
            spring,
            heights: vec![Fix128::ZERO; nx * nz],
            balls: Vec::new(),
            ledger: DentLedger::default(),
            last_hit: None,
            refusal: None,
        };
        made.digest = made.digest_of();
        Ok(made)
    }

    fn digest_of(&self) -> u64 {
        let c = &self.config;
        let mut f = Fnv::new();
        f.word(c.cells[0] as u64);
        f.word(c.cells[1] as u64);
        f.vec(c.corner);
        for v in [
            c.cell,
            c.thickness,
            c.hardness,
            c.stiffness,
            c.spring_keep,
            c.friction,
        ] {
            f.fix(v);
        }
        f.0
    }

    /// The settings.
    #[must_use]
    pub const fn config(&self) -> &DentBlockConfig {
        &self.config
    }

    /// The surface over the upper face of the start (m), 0 or less, `[i + k nx]`.
    #[must_use]
    pub fn heights(&self) -> &[Fix128] {
        &self.heights
    }

    /// Where energy and momentum went.
    #[must_use]
    pub const fn ledger(&self) -> &DentLedger {
        &self.ledger
    }

    /// The energy of all listed balls after the last substep (J), height counted from the upper
    /// face, spin left out, in the form the world's own step keeps in free fall:
    /// `m (u²/2 + g y − g h u_y / 2)`. A ball that has not been through a substep yet counts 0.
    #[must_use]
    pub fn balls_energy(&self) -> Fix128 {
        self.balls
            .iter()
            .fold(Fix128::ZERO, |e, b| e + b.was - b.owed)
    }

    /// The last finished hit.
    #[must_use]
    pub const fn last_hit(&self) -> Option<&DentHit> {
        self.last_hit.as_ref()
    }

    /// Why the last substep was refused, `None` if it was not.
    #[must_use]
    pub const fn last_refusal(&self) -> Option<&DentRefusal> {
        self.refusal.as_ref()
    }

    /// The stable ids of the listed balls, in the order they were listed.
    pub fn balls(&self) -> impl Iterator<Item = u64> + '_ {
        self.balls.iter().map(|b| b.id)
    }

    /// List the body with the stable id `ball` ([`crate::PhysicsWorld::body_stable_id`]), of `mass`
    /// (kg) and `radius` (m): from now on the block holds it.
    ///
    /// A ball that is under the surface when it is listed passes through until it is above it.
    ///
    /// # Errors
    ///
    /// [`DentError`] for a limit that is broken; nothing is changed.
    pub fn add_ball(&mut self, ball: u64, mass: Fix128, radius: Fix128) -> Result<(), DentError> {
        if self.balls().any(|b| b == ball) {
            return Err(DentError::Listed);
        }
        if self.balls.len() >= DENT_BLOCK_MAX_BALLS {
            return Err(DentError::Balls);
        }
        if !mass_fits(mass) {
            return Err(DentError::Mass);
        }
        if !self.radius_fits(radius) {
            return Err(DentError::Radius);
        }
        self.balls.push(Ball::new(ball));
        Ok(())
    }

    /// Take a ball off the list: it falls through the block from now on, and the dent stays as it
    /// is. `false` if it was not listed.
    pub fn remove_ball(&mut self, ball: u64) -> bool {
        let Some(at) = self.balls.iter().position(|b| b.id == ball) else {
            return false;
        };
        let gone = self.balls.remove(at);
        self.ledger.lost = self.ledger.lost + gone.hidden - gone.owed;
        true
    }

    fn radius_fits(&self, radius: Fix128) -> bool {
        let reach = self.config.cell * Fix128::from_int(DENT_BLOCK_MIN_REACH);
        !past(Fix128::from_ratio(1, 1000).max(reach), radius) && !past(radius, Fix128::from_int(10))
    }

    // ---- the surface ----

    /// The middle of cell `i` along an axis
    fn middle(&self, i: usize) -> Fix128 {
        (Fix128::from_int(i as i64) + Fix128::from_ratio(1, 2)) * self.config.cell
    }

    fn under(&self, x: Fix128, z: Fix128, r: Fix128) -> Under {
        let half = Fix128::from_ratio(1, 2);
        // the first cell whose middle is not before `a`
        let first = |a: Fix128, n: usize| {
            if a.is_negative() {
                return 0;
            }
            let t = a
                .checked_div(self.config.cell)
                .map(|t| (t - half).ceil().hi);
            t.map_or(n, |t| usize::try_from(t).unwrap_or(0).min(n))
        };
        let [nx, nz] = self.config.cells;
        Under {
            x,
            z,
            rr: r * r,
            from: [first(x - r, nx), first(z - r, nz)],
            to: [first(x + r, nx), first(z + r, nz)],
        }
    }

    /// `f(i, k, R² − d²)` for every cell under the ball, in order
    fn each(&self, u: &Under, mut f: impl FnMut(usize, usize, Fix128)) {
        for k in u.from[1]..u.to[1] {
            let dz = self.middle(k) - u.z;
            let row = u.rr - dz * dz;
            for i in u.from[0]..u.to[0] {
                let dx = self.middle(i) - u.x;
                let s = row - dx * dx;
                if s > Fix128::ZERO {
                    f(i, k, s);
                }
            }
        }
    }

    /// The height of the centre at which the ball touches this cell, and how far the ball reaches
    /// down there; `None` if the cell is not under it
    fn gap(&self, u: &Under, [i, k]: [usize; 2]) -> Option<[Fix128; 2]> {
        let [nx, nz] = self.config.cells;
        if i >= nx || k >= nz {
            return None;
        }
        let (dx, dz) = (self.middle(i) - u.x, self.middle(k) - u.z);
        let s = u.rr - dz * dz - dx * dx;
        if s <= Fix128::ZERO {
            return None;
        }
        let s = s.sqrt();
        Some([self.heights[i + k * nx] + s, s])
    }

    fn top(&self, u: &Under) -> Option<Top> {
        let mut best: Option<Top> = None;
        let nx = self.config.cells[0];
        self.each(u, |i, k, s| {
            let ground = self.heights[i + k * nx];
            if let Some(b) = best {
                // the root is only drawn where it can matter
                let need = b.height - ground;
                if need > Fix128::ZERO && s + TINY < need * need {
                    return;
                }
            }
            let height = ground + s.sqrt();
            if best.is_none_or(|b| height > b.height) {
                best = Some(Top { height, at: [i, k] });
            }
        });
        best
    }

    /// How far a parabola through the highest gap and its neighbours lies above it, over both axes
    fn sag(&self, u: &Under, top: Top) -> Fix128 {
        let mut out = Fix128::ZERO;
        let Some([o, here]) = self.gap(u, top.at) else {
            return out;
        };
        for axis in 0..2 {
            // the cell `n` further along this axis
            let next = |n: isize| {
                let mut at = top.at;
                at[axis] = at[axis].checked_add_signed(n)?;
                self.gap(u, at)
            };
            let (Some([a, sa]), Some([b, sb])) = (next(-1), next(1)) else {
                continue;
            };
            let bend = o - (a + b).half();
            let lean = (b - a).half();
            let ball = here - (sa + sb).half();
            // the higher neighbour must be round too: on a floor pressed to the ball's own shape
            // nothing sags
            let (higher, beyond) = if b >= a { (b, next(2)) } else { (a, next(-2)) };
            let Some([beyond, _]) = beyond else {
                continue;
            };
            let there = (higher - (o + beyond).half()).max(Fix128::ZERO);
            if bend > NONE {
                let rise = lean * lean / bend.double().double();
                out = out + rise.min(there.shr_bits(2)).min(ball.shr_bits(2));
            }
        }
        out
    }

    /// The lowest height of the centre over `(x, z)`, `None` beside the block
    fn surface(&self, x: Fix128, z: Fix128, r: Fix128) -> Option<Fix128> {
        let u = self.under(x, z, r);
        let top = self.top(&u)?;
        Some(top.height + self.sag(&u, top))
    }

    fn normal(&self, [x, y, z]: [Fix128; 3], r: Fix128) -> Vec3Fix {
        let e = self.config.cell.half();
        // at the rim the side that is there counts for both
        let fall = |a: Option<Fix128>, b: Option<Fix128>| match (a, b) {
            (Some(a), Some(b)) => a - b,
            (Some(a), None) => (a - y).double(),
            (None, Some(b)) => (y - b).double(),
            (None, None) => Fix128::ZERO,
        };
        Vec3Fix::new(
            fall(self.surface(x - e, z, r), self.surface(x + e, z, r)),
            self.config.cell,
            fall(self.surface(x, z - e, r), self.surface(x, z + e, r)),
        )
        .normalize_with_length_scaled()
        .0
    }

    /// Where a ball whose centre is at `y` ends that has `energy` and presses with `weight`: the
    /// height of its centre, and the cells in contact there. No deeper than a radius under `began`.
    fn bottom(
        &self,
        u: &Under,
        [from, sag, began]: [Fix128; 3],
        energy: Fix128,
        weight: Fix128,
    ) -> Step<(Fix128, usize)> {
        let from = from - sag;
        let nx = self.config.cells[0];
        let mut gaps = Vec::new();
        self.each(u, |i, k, s| gaps.push(self.heights[i + k * nx] + s.sqrt()));
        let mut gaps = BinaryHeap::from(gaps);
        let (mut y, mut n, mut sum) = (from, 0_usize, Fix128::ZERO);
        let end = loop {
            while gaps.peek().is_some_and(|q| *q >= y - TINY) {
                gaps.pop();
                n += 1;
            }
            let wide = Fix128::from_int(n as i64);
            let force = self.cell_force * wide;
            let need = energy + times(weight, from - y)?;
            let have = times(self.cell_force, sum)? + self.spring[n];
            if force >= weight && have >= need {
                break y;
            }
            let next = gaps.peek().copied();
            if force > weight {
                let more = (need - have).checked_div(force - weight);
                if let Some(d) = more.filter(|d| next.is_none_or(|q| *d <= y - q)) {
                    break y.checked_sub(d).ok_or(DentReason::Deep)?;
                }
            }
            // with no cell left to meet, the ball is a radius deep and more
            let next = next.ok_or(DentReason::Deep)?;
            sum = sum + wide * (y - next);
            y = next;
        };
        let end = end + sag;
        let deep = began - end;
        if deep > Fix128::from_int(10) || past(deep * deep.abs(), u.rr) {
            return Err(DentReason::Deep);
        }
        Ok((end, n))
    }

    /// The cells a ball at the height `y` would lower, and to what
    fn cut(&self, u: &Under, y: Fix128) -> (Vec<(usize, Fix128)>, Fix128) {
        let nx = self.config.cells[0];
        let mut cells = Vec::new();
        let mut sum = Fix128::ZERO;
        self.each(u, |i, k, s| {
            let at = i + k * nx;
            let clear = y - self.heights[at];
            if clear > Fix128::ZERO && s + TINY < clear * clear {
                return;
            }
            let new = y - s.sqrt();
            if new < self.heights[at] {
                sum = sum + (self.heights[at] - new);
                cells.push((at, new));
            }
        });
        (cells, sum)
    }

    /// Press the block down to a ball at the height `y`: what it cost. `old` keeps the heights.
    fn press(&mut self, u: &Under, y: Fix128, old: &mut Vec<(usize, Fix128)>) -> Step<Fix128> {
        let (cells, sum) = self.cut(u, y);
        for (at, new) in cells {
            let new = held(new, self.config.thickness).ok_or(DentReason::Through)?;
            old.push((at, self.heights[at]));
            self.heights[at] = new;
        }
        let cost = times(self.cell_force, sum)?;
        self.ledger.pressed = self.ledger.pressed + cost;
        Ok(cost)
    }

    // ---- a ball ----

    /// Coulomb friction at the point of contact, for a push of `push` (N s) along `n`: the new
    /// speed; the spin of `body` changes
    fn rub(&mut self, body: &mut Body, v: Vec3Fix, n: Vec3Fix, push: Fix128) -> Step<Vec3Fix> {
        if self.config.friction.is_zero() || push <= Fix128::ZERO {
            return Ok(v);
        }
        let arm = n * -body.radius;
        let slip = v + body.spin.cross(arm);
        let (d, l) = (slip - n * slip.dot(n)).normalize_with_length_scaled();
        if l < NONE {
            return Ok(v);
        }
        // the slip a unit push takes
        let ease = over(Fix128::ONE, body.mass)? + times(body.radius * body.radius, body.turn)?;
        let push = times(self.config.friction, push)?.min(over(l, ease)?);
        let kick = d * -push;
        let dv = kick / body.mass;
        body.spin = body.spin + arm.cross(kick) * body.turn;
        let heat = times(push, l)? - times(times(push, push)?, ease.half())?;
        let gone = -times(body.mass, v.dot(dv) + dv.length_squared().half())?;
        self.ledger.rubbed = self.ledger.rubbed + heat;
        self.ledger.spun = self.ledger.spun + gone - heat;
        Ok(v + dv)
    }

    /// Count what lies on the ball from `taken`, what others took of its upward momentum since the
    /// last substep. Refused when that was more than its own weight for three averaging times and
    /// in this step, or anything after a fourth
    fn weigh(b: &mut Ball, body: &Body, taken: Fix128, [index, count]: [usize; 2]) -> Step<()> {
        b.sum = b.sum + taken;
        b.time = b.time + body.h;
        b.touched |= b.carried;
        let span = Fix128::from_ratio(1, 4).max(LEMNISCATE * over(body.radius, body.g)?.sqrt());
        let weight = body.weight();
        if b.time >= span - SLACK {
            let most = times(weight, b.time + dent_block_longest_substep())?;
            let heavy = b.touched && b.sum > most + most * SLACK;
            b.heavy = if heavy {
                (b.heavy + 1).min(HEAVY + 1)
            } else {
                0
            };
            b.sum = Fix128::ZERO;
            b.time = Fix128::ZERO;
            b.touched = false;
        }
        // what is seen in the first substep is still from the step before
        b.now = if index == 0 {
            Fix128::ZERO
        } else {
            b.now + taken
        };
        if index + 1 < count {
            return Ok(());
        }
        let own = weight * body.h;
        let trace = own * SLACK;
        if b.now.abs() <= trace {
            b.forget_load();
        } else if b.heavy >= HEAVY {
            let least = if b.heavy > HEAVY {
                trace
            } else {
                (own + trace) * Fix128::from_int(count as i64 - 1)
            };
            if b.now > least {
                return Err(DentReason::Load);
            }
        }
        Ok(())
    }

    /// A ball that was on its way into the block: `None` if it still is after this substep, else
    /// the speed it turns round with. `u` is its speed now, `before` the one it was left with
    #[allow(
        clippy::too_many_arguments,
        reason = "one hit is described by all of these, and they are read by nothing else"
    )]
    fn go_on(
        &mut self,
        b: &mut Ball,
        body: &mut Body,
        mut hit: Push,
        p: &mut Vec3Fix,
        u: Vec3Fix,
        before: Vec3Fix,
        extra: Fix128,
        old: &mut Vec<(usize, Fix128)>,
    ) -> Step<Result<Vec3Fix, Moved>> {
        let zero = Fix128::ZERO;
        let (m, h, mg) = (body.mass, body.h, body.weight());
        let gh = body.g * h;
        let weight = mg + extra;
        let under = self.under(p.x, p.z, body.radius);
        let struck = u - before;
        let gained = body.moving(u)? - body.moving(before)?;
        // as deep as the energy there pays for, a blow counted; moved deeper by another contact it
        // goes back up to there. The balance counts from the last start: nothing to book
        let pays = (hit.energy + gained).max(zero);
        let from = [hit.start, b.sag, hit.began];
        let (least, _) = self.bottom(&under, from, pays, weight)?;
        if p.y < least - TINY {
            p.y = least;
        }
        let cost = self.press(&under, p.y - b.sag, old)?;
        let sank = hit.start - p.y;
        let mut turned = long(struck) > SLACK;
        if turned && struck.dot(hit.normal).is_negative() && !sank.is_negative() {
            // pressed on while open: the same hit goes on with what that brought
            let into = struck.dot(hit.normal);
            let along = hit.along + struck - hit.normal * into;
            let energy = hit.energy + body.moving(hit.along)? - body.moving(along)? + gained;
            if !energy.is_negative() {
                hit.energy = energy;
                hit.along = along;
                hit.taken = hit.taken - times(m, into)?;
                hit.began = p.y;
                turned = false;
            }
        }
        if turned {
            // struck while open: the hit is closed, the blow counts
            let (down, lifted) = (sank.max(zero), (-sank).max(zero));
            let left = hit.energy + times(weight, down)? - cost + body.moving(hit.along)? + gained;
            self.ledger.others =
                self.ledger.others + times(mg, lifted)? + times(extra, down)? + (-left).max(zero);
            let most = left.max(zero);
            let mut v = u + hit.along;
            if body.energy(v, zero)? > most {
                let (d, _) = v.normalize_with_length_scaled();
                v = d * speed_along(d, over(most, m)?, gh);
            }
            self.ledger.lost = self.ledger.lost + most - body.energy(v, zero)?;
            self.close(b, &hit, &under, *p)?;
            return Ok(Ok(v));
        }
        let left = hit.energy + times(weight, sank)? - cost;
        // pressed deeper than its own energy goes: the other contact's work
        self.ledger.others = self.ledger.others + times(extra, sank)? + (-left).max(zero);
        hit.energy = left.max(zero);
        let from = [p.y, b.sag, hit.began];
        let (end, _) = self.bottom(&under, from, hit.energy, weight)?;
        let way = p.y - end;
        if way > TINY {
            // still on its way, at the speed its energy gives, less what this dent needs
            let first = way.min(body.speed(hit.energy)?.max(gh) * h);
            let (_, cut) = self.cut(&under, p.y - first - b.sag);
            let kept = (hit.energy - times(self.cell_force, cut)?).max(zero);
            let down = way.min(body.speed(kept)?.max(gh) * h);
            hit.start = p.y;
            b.was = hit.energy + body.moving(hit.along)? + times(mg, hit.start)?;
            b.push = Some(hit);
            b.carried = true;
            return Ok(Err(Moved {
                place: *p - up(down),
                speed: up(-over(down, h)?),
            }));
        }
        // turns round
        let back = hit.energy * self.config.spring_keep;
        self.ledger.lost = self.ledger.lost + hit.energy - back;
        let out = body.speed(back)?;
        let n = hit.normal;
        let along = self.rub(body, hit.along, n, hit.taken + times(m, out)?)?;
        let flat = along.length_squared().half();
        self.close(b, &hit, &under, *p)?;
        if out > gh.double() {
            return Ok(Ok(leaving(along, n, flat + over(back, m)?, gh)));
        }
        self.ledger.lost = self.ledger.lost + back;
        Ok(Ok(leaving(along, n, flat, gh)))
    }

    /// One substep of a ball at `p` (from the corner of the block) with the speed `u`
    fn go(
        &mut self,
        b: &mut Ball,
        body: &mut Body,
        mut p: Vec3Fix,
        mut u: Vec3Fix,
        old: &mut Vec<(usize, Fix128)>,
    ) -> Step<Moved> {
        let zero = Fix128::ZERO;
        let (m, r, h, mg) = (body.mass, body.radius, body.h, body.weight());
        let gh = body.g * h;

        // what others did since the last substep, and which part of it is a load
        let mean = STEADY_RATE * h;
        let mut extra = zero;
        let hit = b.push.take();
        if let Some(before) = b.shown.map(|v| v + b.lag) {
            // the energy the ball has now, its height left out while it is on its way
            let has = |u: Vec3Fix| match hit {
                Some(_) => body.moving(u),
                None => body.energy(u, p.y),
            };
            let had = match hit {
                Some(_) => body.moving(before)?,
                None => b.was,
            };
            let mut now = has(u)?;
            self.ledger.others = self.ledger.others + now - had;
            if b.carried {
                let force = over(times(m, (before - u).dot(b.normal))?.max(zero), h)?;
                // the part that was there the last time too is a load, not a blow
                let steady = force.min(b.load);
                b.load = b.load + (force - b.load) * mean;
                u = u + b.normal * over(times(steady, h)?, m)?;
                let eased = has(u)?;
                self.ledger.others = self.ledger.others + eased - now;
                now = eased;
                // the load presses like weight, its work is the other's
                extra = steady * b.normal.y;
            } else {
                b.load = b.load - b.load * mean;
            }
            b.was = now;
            if let Some(hit) = hit {
                b.carried = false;
                match self.go_on(b, body, hit, &mut p, u, before, extra, old)? {
                    Ok(turned) => u = turned,
                    Err(moved) => return Ok(moved),
                }
            }
        }
        b.carried = false;
        let weight = mg + extra;

        // where it stands: a ball that came from below or a side is not held
        let highest = self.top(&self.under(p.x, p.z, r)).map(|t| t.height);
        let above = highest.is_none_or(|y| p.y >= y - TINY);
        let passing = !above && b.under != Some(false);
        b.under = Some(passing);
        if let (Some(y), false, false) = (highest, above, passing) {
            // another contact moved it down: back onto the surface, the other gets its work back
            if y - p.y > r {
                return Err(DentReason::Moved);
            }
            self.ledger.others = self.ledger.others + times(mg, y - p.y)?;
            p.y = y;
        }

        // the way of this substep, looked at every half radius
        let free = u - up(gh);
        let way = long(free) * h;
        let looks = over(way, r.half())?.ceil();
        if looks > Fix128::from_int(DENT_BLOCK_MAX_LOOKS) {
            return Err(DentReason::Far);
        }
        let line = |t: Fix128| p + free * (t * h);
        let mut part = Fix128::ONE;
        let mut q = p + free * h;
        let mut ground = self.surface(q.x, q.z, r);
        for i in 1..looks.hi {
            let t = Fix128::from_ratio(i, looks.hi);
            let e = line(t);
            let y = self.surface(e.x, e.z, r);
            if y.is_some_and(|y| e.y < y) {
                (q, ground, part) = (e, y, t);
                break;
            }
        }
        let mut out = ground.is_none_or(|y| q.y >= y);
        if !out {
            if self.surface(p.x, p.z, r).is_some() {
                out = passing;
            } else {
                // was beside the block: how high is it when it gets there
                let (mut a, mut c) = (zero, Fix128::ONE);
                for _ in 0..40 {
                    let t = (a + c).half();
                    let e = line(t);
                    if self.surface(e.x, e.z, r).is_some() {
                        c = t;
                    } else {
                        a = t;
                    }
                }
                let e = line(c);
                out = self.surface(e.x, e.z, r).is_some_and(|y| e.y < y - SLACK);
                b.under = Some(out);
            }
        }
        let Some(mut ground) = ground.filter(|_| !out) else {
            // free, or passing through; one that just rests on the surface is still carried
            b.carried = b.under == Some(false) && ground.is_some_and(|y| q.y <= y + SLACK);
            b.was = body.energy(free, q.y)?;
            return Ok(Moved {
                place: q,
                speed: free,
            });
        };

        // as far along the surface as the ball's energy pays for, the lift onto it counted. The
        // world shows the way over the substep as the speed, so the way must not cost more
        let on = |t: Fix128| {
            let e = line(t);
            let y = self.surface(e.x, e.z, r)?;
            Some((e.y, Vec3Fix::new(e.x, y, e.z)))
        };
        let cell = self.config.cell;
        q.y = ground;
        // twice the energy a unit of mass has, over that of rest at `p`; a turn within the substep
        // may cost (g h)² / 8 more, as below
        let pays = free.length_squared() + gh * free.y + gh * gh.shr_bits(2);
        let paid = |e: Vec3Fix| {
            let d = e - p;
            let side = |v: Fix128| v.checked_div(h);
            let (Some(x), Some(y), Some(z)) = (side(d.x), side(d.y), side(d.z)) else {
                return false;
            };
            let v = Vec3Fix::new(x, y, z).checked_length_squared();
            v.is_some_and(|v| v + body.g * d.y <= pays)
        };
        if !paid(q) {
            // slowly downhill a short way costs more than it gives: look from the cheapest on
            let cheapest = (-(gh * free.y))
                .checked_div(free.length_squared().double())
                .map_or(zero, |t| t.max(zero).min(part));
            let fits = |t: Fix128| on(t).map(|(_, e)| e).filter(|e| paid(*e));
            let (mut a, mut c) = (zero, part);
            if fits(cheapest).is_some() {
                a = cheapest;
            }
            for _ in 0..30 {
                let t = (a + c).half();
                if fits(t).is_some() {
                    a = t;
                } else {
                    c = t;
                }
            }
            // to stay is always paid for
            q = fits(a).unwrap_or(p);
            ground = q.y;
        }

        // contact at q, with the energy left there
        let all = over(body.energy(u, p.y)? - b.owed, m)?;
        let mut left = all - body.g * ground;
        let back = left.is_negative();
        if back {
            // cannot climb that far: turns round where it is
            q = p;
            left = all - body.g * p.y;
        }
        // a turn within the substep: at most m (g h)² / 8, paid back at the next contact
        b.owed = times(m, (-left).max(zero))?;
        let left = left.max(zero);
        let n = self.normal([q.x, q.y, q.z], r);
        b.normal = n;
        let (d, l) = free.normalize_with_length_scaled();
        let d = if l.is_zero() { up(-Fix128::ONE) } else { d };
        let into = d.dot(n).min(zero);
        let along = d - n * into;
        let (side, share) = along.normalize_with_length_scaled();
        let sliding = share * l;
        let speed = left.double().sqrt();
        let under = self.under(q.x, q.z, r);
        // no cell stands above the ball at the start
        b.sag = match self.top(&under) {
            Some(top) => self.sag(&under, top).min(q.y - top.height),
            None => zero,
        };
        b.carried = true;
        let from = [q.y, b.sag, q.y];
        let still = self.bottom(&under, from, zero, weight)?.0 >= q.y - TINY;
        let soft = gh.double() + sliding * cell * Fix128::from_ratio(1, 2).sqrt() / r;
        if still && (back || -into * l <= soft) {
            // lies or slides, and the block carries it
            let v = if sliding > TINY {
                side * if back { -speed } else { speed }
            } else {
                self.ledger.lost = self.ledger.lost + times(m, left)?;
                Vec3Fix::ZERO
            };
            let v = self.rub(body, v, n, times(weight * n.y, h)?)?;
            let cost = self.press(&under, q.y - b.sag, old)?;
            let has = body.moving(v)?;
            let v = leaving(v, n, v.length_squared().half(), gh);
            self.ledger.lost = self.ledger.lost + has - body.energy(v, zero)? - cost;
            b.was = body.energy(v, q.y)?;
            return Ok(Moved { place: q, speed: v });
        }

        // a hit begins; the rest of this substep's way goes on into the block
        let came = body.moving(n * (speed * into))?;
        let (end, _) = self.bottom(&under, from, came, weight)?;
        let along = along * speed;
        let mut place = q;
        let gone = p.y - q.y;
        let ahead = body.speed(came)? * h - gone;
        if ahead > zero && q.y > end {
            let first = (q.y - end).min(ahead);
            let (_, cut) = self.cut(&under, q.y - first - b.sag);
            let kept = (came - times(self.cell_force, cut)?).max(zero);
            // the way to the side is the whole substep's: what it takes is not there for the way down
            let (sx, sz) = (over(q.x - p.x, h)?, over(q.z - p.z, h)?);
            let aside = along.length_squared() - sx * sx - sz * sz;
            let rest = over(kept, m)?.double() - (body.g * gone).double() + aside;
            let bend = gh.half();
            let down = bend + (bend * bend + rest).max(zero).sqrt();
            place.y = q.y.min(p.y - down * h).max(end);
        }
        b.was = came + body.moving(along)? + times(mg, q.y)?;
        b.push = Some(Push {
            energy: came,
            along,
            normal: n,
            taken: times(m, speed * -into)?,
            start: q.y,
            began: q.y,
            touched: q.y,
            came,
        });
        let way = place - p;
        Ok(Moved {
            place,
            speed: Vec3Fix::new(over(way.x, h)?, over(way.y, h)?, over(way.z, h)?),
        })
    }

    /// Note a finished hit of a ball at `p`
    fn close(&mut self, b: &Ball, hit: &Push, under: &Under, p: Vec3Fix) -> Step<()> {
        let zero = Fix128::ZERO;
        // with neither energy nor weight the ball stays where it is
        let (_, cells) = self.bottom(under, [p.y, b.sag, p.y], zero, zero)?;
        self.last_hit = Some(DentHit {
            ball: b.id,
            x: p.x + self.config.corner.x,
            z: p.z + self.config.corner.z,
            depth: hit.touched - p.y,
            cells: cells as u32,
            energy: hit.came,
        });
        Ok(())
    }

    /// One substep of `b`, the body `index` of the world, and the force and torque that bring it
    /// there
    fn substep_of(
        &mut self,
        b: &mut Ball,
        index: usize,
        ctx: &SubstepCtx<'_>,
        h: Fix128,
        old: &mut Vec<(usize, Fix128)>,
    ) -> Step<[Vec3Fix; 2]> {
        let zero = Fix128::ZERO;
        if ctx.substeps() < DENT_BLOCK_MIN_SUBSTEPS
            || h <= zero
            || past(h, dent_block_longest_substep())
        {
            return Err(DentReason::Substep);
        }
        let is = &ctx.bodies()[index];
        let g = ctx.gravity().ok_or(DentReason::Gravity)? * is.gravity_scale;
        let fall = -g.y;
        if !g.x.is_zero()
            || !g.z.is_zero()
            || fall < Fix128::from_raw(0, 1 << 48)
            || past(fall, Fix128::from_int(1000))
        {
            return Err(DentReason::Gravity);
        }
        let turn = is.inv_inertia;
        let radius = ctx.body_radius(index).filter(|r| self.radius_fits(*r));
        let mass = Some(is.inv_mass)
            .filter(|i| *i > zero)
            .and_then(|i| Fix128::ONE.checked_div(i))
            .filter(|m| mass_fits(*m));
        let (Some(radius), Some(mass)) = (radius, mass) else {
            return Err(DentReason::Ball);
        };
        if turn.x != turn.y || turn.x != turn.z || turn.x.is_negative() {
            return Err(DentReason::Ball);
        }
        let mut body = Body {
            mass,
            turn: turn.x,
            radius,
            g: fall,
            h,
            spin: is.angular_velocity,
        };
        let v = is.velocity;
        if [v.x, v.y, v.z].iter().any(|v| v.abs() > MAX_SPEED) {
            return Err(DentReason::Range);
        }
        if let Some(shown) = b.shown {
            let taken = times(mass, shown.y - v.y)?;
            Self::weigh(b, &body, taken, [ctx.substep_index(), ctx.substeps()])?;
        }
        let p = is.position - self.config.corner;
        let moved = self.go(b, &mut body, p, v + b.lag, old)?;
        let way = moved.place - p;
        let shown = Vec3Fix::new(over(way.x, h)?, over(way.y, h)?, over(way.z, h)?);
        // a ball the block did not touch is left to the world, to the last bit
        let shown = if long(shown - (v - up(fall * h))) <= NONE {
            v - up(fall * h)
        } else {
            shown
        };
        b.shown = Some(shown);
        b.lag = moved.speed - shown;
        b.hidden = b.was - body.energy(shown, moved.place.y)?;
        let per = |d: Vec3Fix, by: Fix128| -> Step<Vec3Fix> {
            let one = |d: Fix128| over(times(d, by)?, h);
            Ok(Vec3Fix::new(one(d.x)?, one(d.y)?, one(d.z)?))
        };
        let force = per(shown - v + up(fall * h), mass)?;
        self.ledger.push = self.ledger.push + (shown - v + up(fall * h)) * mass;
        let spun = body.spin - is.angular_velocity;
        let torque = if body.turn.is_zero() {
            Vec3Fix::ZERO
        } else {
            per(spun, over(Fix128::ONE, body.turn)?)?
        };
        Ok([force, torque])
    }

    /// Whether every sum of the ledger is within its range
    fn fits(&self) -> bool {
        let l = &self.ledger;
        [
            l.pressed, l.lost, l.rubbed, l.spun, l.others, l.push.x, l.push.y, l.push.z,
        ]
        .iter()
        .all(|v| v.abs() <= MAX_ENERGY)
    }

    fn restored(&self, bytes: &[u8]) -> Result<Self, StateError> {
        let short = StateError::Length {
            expected: STATE_HEAD + 16 * self.heights.len(),
            found: bytes.len(),
        };
        if bytes.len() < STATE_HEAD {
            return Err(short);
        }
        let mut r = Reader { bytes, at: 0 };
        let version = r.u32();
        let digest = r.u64();
        let count = r.u32() as usize;
        let expected = STATE_HEAD + 16 * self.heights.len() + BALL_BYTES * count.min(17);
        if bytes.len() != expected {
            return Err(StateError::Length {
                expected,
                found: bytes.len(),
            });
        }
        let wrong = StateError::InvalidValue;
        if version != STATE_VERSION || digest != self.digest || count > DENT_BLOCK_MAX_BALLS {
            return Err(wrong);
        }
        let mut made = Self {
            ledger: DentLedger {
                pressed: r.fix(),
                lost: r.fix(),
                rubbed: r.fix(),
                spun: r.fix(),
                others: r.fix(),
                push: r.vec(),
            },
            refusal: None,
            ..self.clone()
        };
        let has_hit = r.flag().ok_or(StateError::InvalidValue)?;
        let hit = DentHit {
            ball: r.u64(),
            x: r.fix(),
            z: r.fix(),
            depth: r.fix(),
            cells: r.u32(),
            energy: r.fix(),
        };
        made.last_hit = has_hit.then_some(hit);
        for h in &mut made.heights {
            *h = r.fix();
        }
        let floor = -self.config.thickness;
        if !made.fits()
            || made.ledger.pressed.is_negative()
            || (!has_hit && hit != NO_HIT)
            || hit.cells as usize > self.heights.len()
            || made.heights.iter().any(|h| *h > Fix128::ZERO || *h < floor)
        {
            return Err(wrong);
        }
        made.balls.clear();
        for _ in 0..count {
            let ball = r.ball().ok_or(StateError::InvalidValue)?;
            if !ball.fits() || made.balls().any(|b| b == ball.id) {
                return Err(StateError::InvalidValue);
            }
            made.balls.push(ball);
        }
        Ok(made)
    }
}

fn mass_fits(mass: Fix128) -> bool {
    !past(Fix128::from_ratio(1, 100_000), mass) && !past(mass, Fix128::from_int(10_000_000))
}

// ---- the stored state ----

/// Payload layout version written by [`DentBlockParticipant`].
const STATE_VERSION: u32 = 1;
/// Bytes of the last hit after its flag.
const HIT_BYTES: usize = 8 + 4 * 16 + 4;
/// Bytes before the heights: version, digest, number of balls, ledger, last hit.
const STATE_HEAD: usize = 4 + 8 + 4 + 8 * 16 + 1 + HIT_BYTES;
/// Bytes of a ball: its id, 4 flags and a count, 8 numbers and 3 vectors, then its push.
const BALL_BYTES: usize = 8 + 5 + 8 * 16 + 3 * 48 + PUSH_BYTES;
/// Bytes of a push.
const PUSH_BYTES: usize = 6 * 16 + 2 * 48;
/// What stands in place of a hit when there was none.
const NO_HIT: DentHit = DentHit {
    ball: 0,
    x: Fix128::ZERO,
    z: Fix128::ZERO,
    depth: Fix128::ZERO,
    cells: 0,
    energy: Fix128::ZERO,
};
/// What stands in place of a push when there is none.
const NO_PUSH: Push = Push {
    energy: Fix128::ZERO,
    along: Vec3Fix::ZERO,
    normal: Vec3Fix::ZERO,
    taken: Fix128::ZERO,
    start: Fix128::ZERO,
    began: Fix128::ZERO,
    touched: Fix128::ZERO,
    came: Fix128::ZERO,
};

impl Ball {
    /// Whether a stored ball is one a block can have written
    fn fits(&self) -> bool {
        let zero = Fix128::ZERO;
        let hit = self.push.unwrap_or(NO_PUSH);
        let shown = self.shown.unwrap_or(Vec3Fix::ZERO);
        let speeds = [shown, self.lag, hit.along];
        let units = [self.normal, hit.normal];
        let two = Fix128::from_int(2);
        speeds
            .iter()
            .flat_map(|v| [v.x, v.y, v.z])
            .all(|v| v.abs() <= MAX_SPEED.double())
            && units
                .iter()
                .flat_map(|v| [v.x, v.y, v.z])
                .all(|v| v.abs() <= two)
            && [
                self.was,
                self.hidden,
                self.owed,
                self.load,
                self.sum,
                self.now,
                hit.energy,
                hit.came,
                hit.taken,
                hit.start,
                hit.began,
                hit.touched,
            ]
            .iter()
            .all(|v| v.abs() <= MAX_ENERGY)
            && ![
                self.sag, self.load, self.owed, self.time, hit.energy, hit.came,
            ]
            .iter()
            .any(|v| v.is_negative())
            && self.sag <= Fix128::from_int(10)
            && self.time <= Fix128::from_int(1 << 16)
            && self.heavy <= HEAVY + 1
            && (self.shown.is_some()
                || *self == Self::new(self.id) && self.lag == Vec3Fix::ZERO && self.was == zero)
    }

    fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.id.to_le_bytes());
        let under = match self.under {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        };
        out.push(u8::from(self.push.is_some()));
        out.push(u8::from(self.shown.is_some()));
        out.push(u8::from(self.carried) + 2 * u8::from(self.touched));
        out.push(under);
        out.push(self.heavy);
        for v in [
            self.was,
            self.hidden,
            self.sag,
            self.load,
            self.owed,
            self.sum,
            self.time,
            self.now,
        ] {
            put_fix(out, v);
        }
        put_vec(out, self.shown.unwrap_or(Vec3Fix::ZERO));
        put_vec(out, self.lag);
        put_vec(out, self.normal);
        let hit = self.push.unwrap_or(NO_PUSH);
        for v in [
            hit.energy,
            hit.taken,
            hit.start,
            hit.began,
            hit.touched,
            hit.came,
        ] {
            put_fix(out, v);
        }
        put_vec(out, hit.along);
        put_vec(out, hit.normal);
    }
}

fn put_fix(out: &mut Vec<u8>, f: Fix128) {
    out.extend_from_slice(&f.hi.to_le_bytes());
    out.extend_from_slice(&f.lo.to_le_bytes());
}

fn put_vec(out: &mut Vec<u8>, v: Vec3Fix) {
    put_fix(out, v.x);
    put_fix(out, v.y);
    put_fix(out, v.z);
}

/// Reads a payload whose length has been checked.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let mut b = [0; N];
        b.copy_from_slice(&self.bytes[self.at..self.at + N]);
        self.at += N;
        b
    }

    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take())
    }

    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take())
    }

    fn fix(&mut self) -> Fix128 {
        Fix128 {
            hi: self.u64() as i64,
            lo: self.u64(),
        }
    }

    fn vec(&mut self) -> Vec3Fix {
        Vec3Fix::new(self.fix(), self.fix(), self.fix())
    }

    fn flag(&mut self) -> Option<bool> {
        match self.take::<1>() {
            [0] => Some(false),
            [1] => Some(true),
            _ => None,
        }
    }

    /// `None` for a flag no ball has
    fn ball(&mut self) -> Option<Ball> {
        let id = self.u64();
        let has_push = self.flag()?;
        let has_shown = self.flag()?;
        let [bits, under, heavy] = self.take();
        if bits > 3 {
            return None;
        }
        let under = match under {
            0 => None,
            1 => Some(false),
            2 => Some(true),
            _ => return None,
        };
        let [was, hidden, sag, load, owed, sum, time, now] = core::array::from_fn(|_| self.fix());
        let [shown, lag, normal] = core::array::from_fn(|_| self.vec());
        let [energy, taken, start, began, touched, came] = core::array::from_fn(|_| self.fix());
        let [along, hit_normal] = core::array::from_fn(|_| self.vec());
        let push = Push {
            energy,
            along,
            normal: hit_normal,
            taken,
            start,
            began,
            touched,
            came,
        };
        if !has_push && push != NO_PUSH || !has_shown && shown != Vec3Fix::ZERO {
            return None;
        }
        Some(Ball {
            id,
            push: has_push.then_some(push),
            shown: has_shown.then_some(shown),
            lag,
            was,
            hidden,
            carried: bits & 1 == 1,
            under,
            sag,
            normal,
            load,
            owed,
            sum,
            time,
            touched: bits & 2 == 2,
            heavy,
            now,
        })
    }
}

impl Participant for DentBlockParticipant {
    fn kind(&self) -> ParticipantKind {
        DENT_BLOCK_PARTICIPANT_KIND
    }

    fn step_rule(&self) -> StepRule {
        StepRule::FollowSubstep
    }

    fn substep(&mut self, ctx: &mut SubstepCtx<'_>, h: Fix128) -> Result<(), ParticipantFault> {
        self.refusal = None;
        // a body that left the world leaves the list
        let gone: Vec<u64> = self
            .balls()
            .filter(|id| ctx.body_index_of(*id).is_none())
            .collect();
        let kept = (self.balls.clone(), self.ledger, self.last_hit);
        for id in gone {
            self.remove_ball(id);
        }
        // heights as they were, in case a ball is refused after another has pressed
        let mut old = Vec::new();
        let mut pushes = Vec::with_capacity(self.balls.len());
        for n in 0..self.balls.len() {
            let mut b = self.balls[n];
            let Some(index) = ctx.body_index_of(b.id) else {
                continue;
            };
            let step = self
                .substep_of(&mut b, index, ctx, h, &mut old)
                .and_then(|f| self.fits().then_some(f).ok_or(DentReason::Range));
            match step {
                Ok(f) => {
                    self.balls[n] = b;
                    pushes.push((index, f));
                }
                Err(reason) => {
                    for (at, height) in old.into_iter().rev() {
                        self.heights[at] = height;
                    }
                    (self.balls, self.ledger, self.last_hit) = kept;
                    self.refusal = Some(DentRefusal { reason, ball: b.id });
                    return Err(ParticipantFault::OutOfRange);
                }
            }
        }
        for (index, [force, torque]) in pushes {
            let missing = |_| ParticipantFault::InvalidState;
            ctx.add_force(index, force).map_err(missing)?;
            ctx.add_torque(index, torque).map_err(missing)?;
        }
        Ok(())
    }

    fn observe(&self, out: &mut ObservationSink) {
        let lowest = self.heights.iter().copied().min();
        out.push(DENT_BLOCK_OBS_PRESSED, self.ledger.pressed);
        out.push(DENT_BLOCK_OBS_DEEPEST, -lowest.unwrap_or(Fix128::ZERO));
    }

    fn write_state(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.digest.to_le_bytes());
        out.extend_from_slice(&(self.balls.len() as u32).to_le_bytes());
        let l = &self.ledger;
        for v in [l.pressed, l.lost, l.rubbed, l.spun, l.others] {
            put_fix(out, v);
        }
        put_vec(out, l.push);
        out.push(u8::from(self.last_hit.is_some()));
        let hit = self.last_hit.unwrap_or(NO_HIT);
        out.extend_from_slice(&hit.ball.to_le_bytes());
        for v in [hit.x, hit.z, hit.depth] {
            put_fix(out, v);
        }
        out.extend_from_slice(&hit.cells.to_le_bytes());
        put_fix(out, hit.energy);
        for h in &self.heights {
            put_fix(out, *h);
        }
        for b in &self.balls {
            b.write(out);
        }
    }

    fn check_state(&self, bytes: &[u8]) -> Result<(), StateError> {
        self.restored(bytes).map(|_| ())
    }

    fn read_state(&mut self, bytes: &[u8]) {
        if let Ok(state) = self.restored(bytes) {
            *self = state;
        }
    }
}

#[cfg(test)]
#[path = "../tests/analytic_dent_block.rs"]
mod analytic_dent_block_oracle;
