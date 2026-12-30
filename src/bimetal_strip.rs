//! A strip of two bonded metals that bends with its heat, as a resident of a
//! [`crate::PhysicsWorld`]: ends that are shut or held at a temperature, air that takes heat
//! from both faces, a hand that puts heat in, and a clock of its own that takes any frame time.
//!
//! # MODEL: two layers in balance, and heat along the strip
//!
//! - **方程式 (equations)**: a layer of thickness `t`, modulus `E` and expansion `a` would grow
//!   by `a (T − T0)`; bonded, the strain across the thickness is one straight line, and no force
//!   and no moment are left. These two balances give the bend `b`, curvature for each kelvin
//!   over the temperature of bonding `T0`. The heat: `C ∂T/∂t = Q ∂²T/∂s² − 2 h (T − T_air)`,
//!   `C` and `Q` the sums of heat capacity and conductivity times thickness, `h` the loss
//!   through a face. The strip is cut into elements `ds` long, each at one temperature, with
//!   explicit steps of the smaller of `ds² C / (10 Q)` and `C / (20 h)`. Element `i` turns by
//!   `(coil + b (T_i − T0)) ds`.
//! - **単位 (units)**: metres, seconds, pascals, kelvins or degrees, radians; heat in joules for
//!   a metre of width. `pace` says how many seconds of the strip pass in a second of the world.
//! - **保存則 (conservation)**: what flows is worked out once and booked on both sides, so the
//!   heat of all elements is the heat at the start, plus what the ends, the air and the hand
//!   gave, to the last bit.
//! - **適用範囲 (range)**: [`BimetalStripError`] lists the limits. No element gets warmer than
//!   the warmest or colder than the coldest of the start, the ends, the air and the hand, but for
//!   2 units of 2⁻⁶⁴ of rounding in each step. The clock ends at [`BIMETAL_STRIP_MAX_TIME`].
//! - **近似 (approximations)**: one temperature through both layers. At the limit
//!   [`BimetalStripError::Thick`] the layers can differ by about 5 % of the excess over the air;
//!   against the bend that weighs about `0.05 a / |a_left − a_right|`, much for two metals that
//!   grow nearly alike. The balances are those of a straight strip: at the limit
//!   [`BimetalStripError::Bent`] the bend was off by 0.1 % for one common pair of metals and by at
//!   most 3 % over 400 random pairs. They are those of a narrow strip, too: one that is wide
//!   against its thickness also bends across, and two different Poisson ratios change the figure.
//! - **検証 (validation)**: `tests/analytic_bimetal_strip.rs`.
//! - **段 (tiers)**: L0 only.
//!
//! The closed form that S. Timoshenko gave for the bend in 1925 is not in the code: the tests
//! hold it, as printed in arXiv 1504.03010, Appendix B, and the older one of Villarceau (1863).
//!
//! # The shape
//!
//! A strip that carries nothing takes its shape from its temperatures alone.
//! [`BimetalStripParticipant::shape`] works it out when asked; it is no state, and no step reads
//! it. Turns may be large: a strip can close to rings, or be wound as a coil from the start.
//!
//! A coil of 0.2 mm, five turns of 10 mm radius, as in a dial thermometer, turned its end by 234
//! degrees for 100 kelvins in a float model. Up to the limit of 1000 kelvins it could turn by 72
//! radians, so it needs 145 elements: with 64 it is refused as too coarse.
//!
//! # What it does not do
//!
//! - It carries no load: no weight, no contact, no force on a body, and a coil may pass through
//!   itself. In the float model a strip of 100 mm by 1 mm moves its end by 12.9 mm for 100
//!   kelvins, and its own weight would bend it by 0.10 mm; the sag goes with
//!   `length⁴ / thickness²`.
//! - It has no inertia, so it does not swing.
//! - The metal stays elastic, its numbers do not change with the temperature, and the layers do
//!   not peel.
//! - The strip's own growth in length, about 0.1 % for 100 kelvins, is not drawn.
//! - Heat leaves through the two faces only, not through the narrow edges, and not as light. The
//!   turns of a coil do not warm one another. The hand warms both layers alike.
//! - It bends in one plane.
//!
//! # Determinism
//!
//! Every step has the same length, so the temperatures after `n` steps do not depend on how the
//! frames were cut. Products round to the nearest number and sums are exact, so a strip with its
//! layers exchanged and its coil wound the other way has the same temperatures and the opposite
//! turn, bit for bit.

use crate::math::Fix128;
use crate::math_util::{held, past, share_held};
use crate::vehicle::Fnv;
use crate::world_participant::{
    ObservationSink, Participant, ParticipantFault, ParticipantKind, StateError, StepRule,
    SubstepCtx,
};

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

/// Snapshot tag of [`BimetalStripParticipant`]: the ASCII code `STRP`, big endian.
pub const BIMETAL_STRIP_PARTICIPANT_KIND: ParticipantKind =
    ParticipantKind::new(u32::from_be_bytes(*b"STRP"));

/// Observation channel of [`BimetalStripParticipant`]: steps taken since it was built.
pub const BIMETAL_STRIP_OBS_STEPS: u32 = 0;
/// Observation channel of [`BimetalStripParticipant`]: time owed, in seconds of the strip.
pub const BIMETAL_STRIP_OBS_OWED: u32 = 1;
/// Observation channel of [`BimetalStripParticipant`]: turn from one end to the other (rad).
pub const BIMETAL_STRIP_OBS_TURN: u32 = 2;

/// The fewest elements of a strip.
pub const BIMETAL_STRIP_MIN_ELEMENTS: usize = 8;
/// The most elements of a strip.
pub const BIMETAL_STRIP_MAX_ELEMENTS: usize = 256;
/// The most a temperature may lie from that of bonding.
pub const BIMETAL_STRIP_MAX_TEMPERATURE: i64 = 1000;
/// The most seconds of the strip in a second of the world.
pub const BIMETAL_STRIP_MAX_PACE: i64 = 100_000;
/// The most steps one world step may take.
pub const BIMETAL_STRIP_MAX_STEPS: i64 = 1 << 16;
/// Where the strip's own clock ends (s), some 34 years: a world step past it is a fault. Up to
/// there no ledger can leave the number range, whatever the settings.
pub const BIMETAL_STRIP_MAX_TIME: i64 = 1 << 30;

/// Steps of `ds² C / (STEP_PART Q)` and of `C / (2 STEP_PART h)`: with 10, an element beside a
/// held end keeps at least 0.6 of its own temperature in a step, so every new temperature is a
/// mean of old ones.
const STEP_PART: i64 = 10;
/// The temperature of bonding lies this near to 0 at most.
const MAX_BONDED_AT: i64 = 10_000;
/// The hand's ledger stays within this (J).
const MAX_HAND: i64 = 1 << 61;
/// The most the hand's ledger holds, in kelvins of an element. The air's holds at most
/// `256 · 2000 · (2 h / C) · 2³⁰`, 5.5 × 10¹⁸ with `2 h / C` at most 10⁴; the one of the ends is
/// the elements' heat less the others, so all stay under 2⁶³
const MAX_LEDGER: Fix128 = Fix128::from_raw(1 << 60, 0);
/// How far a payload's temperatures may pass the limits of the entrance: rounding can lift an
/// element past its neighbours by 2 units of 2⁻⁶⁴ a step.
const ROUNDING: Fix128 = Fix128::from_raw(0, 1 << 40);

/// Payload layout version written by [`BimetalStripParticipant`].
const STATE_VERSION: u32 = 1;
/// Bytes before the elements: version, digest, steps, owed time, air, heat at the start, from the
/// ends, from the air and from the hand.
const STATE_HEAD: usize = 4 + 8 + 8 + 6 * 16;

/// Why a [`BimetalStripParticipant`] was not built.
///
/// The thickest layer and the four limits that combine two numbers, the length against the
/// thickness, [`Thick`](Self::Thick), [`Bent`](Self::Bent) and [`Coarse`](Self::Coarse), let a
/// 2⁻⁴⁰ part more through: it covers the rounding of decimal numbers, so that a strip exactly on
/// a limit is built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BimetalStripError {
    /// Fewer than [`BIMETAL_STRIP_MIN_ELEMENTS`] or more than [`BIMETAL_STRIP_MAX_ELEMENTS`]
    /// temperatures.
    Elements,
    /// A layer thinner than 0.01 mm or thicker than 10 mm, or with a modulus outside 10⁸ to
    /// 10¹² Pa, an expansion outside −10⁻⁵ to 3 × 10⁻⁵ for a kelvin, a conductivity outside 0.01
    /// to 1000 W/(m K) or a heat capacity outside 10⁵ to 10⁷ J/(m³ K).
    Layer,
    /// A length outside 1 mm to 10 m, or under ten times the thickness.
    Size,
    /// A loss outside 0 to 10⁴ W/(m² K).
    Loss,
    /// A pace below 0 or above [`BIMETAL_STRIP_MAX_PACE`].
    Pace,
    /// A temperature of bonding more than 10,000 from 0, or an element, an end or the air more
    /// than [`BIMETAL_STRIP_MAX_TEMPERATURE`] from it.
    Temperature,
    /// Loss times thickness over a tenth of a layer's conductivity: the strip would not have one
    /// temperature through its thickness.
    Thick,
    /// Curvature times thickness could pass 1/20 at a temperature within the limits, the coil's
    /// own curvature and the bend together.
    Bent,
    /// An element could turn by more than 1/2 radian at a temperature within the limits. More
    /// elements help.
    Coarse,
}

impl BimetalStripError {
    /// The word for the reasons that lie in no single number, as the WebAssembly package hands
    /// them out.
    #[must_use]
    pub const fn word(self) -> Option<&'static str> {
        match self {
            Self::Thick => Some("thick"),
            Self::Bent => Some("bent"),
            Self::Coarse => Some("coarse"),
            _ => None,
        }
    }
}

impl core::fmt::Display for BimetalStripError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Elements => write!(
                f,
                "a strip must have {BIMETAL_STRIP_MIN_ELEMENTS} to {BIMETAL_STRIP_MAX_ELEMENTS} elements"
            ),
            Self::Layer => write!(
                f,
                "a layer must be 1e-5 to 1e-2 m thick, with a modulus of 1e8 to 1e12 Pa, an expansion of -1e-5 to 3e-5 for a kelvin, a conductivity of 0.01 to 1000 W/(m K) and a heat capacity of 1e5 to 1e7 J/(m^3 K)"
            ),
            Self::Size => write!(
                f,
                "a strip must be 0.001 to 10 m long and at least ten times as long as thick"
            ),
            Self::Loss => write!(f, "the loss through a face must be 0 to 10000 W/(m^2 K)"),
            Self::Pace => write!(f, "the pace must be 0 to {BIMETAL_STRIP_MAX_PACE}"),
            Self::Temperature => write!(
                f,
                "temperatures must lie within {BIMETAL_STRIP_MAX_TEMPERATURE} of that of bonding, and that within {MAX_BONDED_AT} of 0"
            ),
            Self::Thick => write!(
                f,
                "loss times thickness must be at most a tenth of each layer's conductivity"
            ),
            Self::Bent => write!(
                f,
                "curvature times thickness must stay within 1/20 at all temperatures allowed"
            ),
            Self::Coarse => write!(
                f,
                "an element must turn by at most 1/2 radian at all temperatures allowed: use more elements"
            ),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for BimetalStripError {}

/// Why the strip was not warmed, or the air not changed. The strip is then as it was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StripWarmError {
    /// No element has its middle in the stretch.
    Miss,
    /// A temperature would be more than [`BIMETAL_STRIP_MAX_TEMPERATURE`] from that of bonding.
    Limit,
    /// More heat from the hand in all than 2⁶¹ J, or than 2⁶⁰ kelvins of an element.
    Range,
}

impl StripWarmError {
    /// The word for the reason, as the WebAssembly package hands it out.
    #[must_use]
    pub const fn word(self) -> &'static str {
        match self {
            Self::Miss => "miss",
            Self::Limit => "limit",
            Self::Range => "range",
        }
    }
}

impl core::fmt::Display for StripWarmError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Miss => write!(f, "no element has its middle in the stretch"),
            Self::Limit => write!(
                f,
                "a temperature would be more than {BIMETAL_STRIP_MAX_TEMPERATURE} from that of bonding"
            ),
            Self::Range => write!(f, "a number is too large to hold"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for StripWarmError {}

/// One of the two metals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StripLayer {
    /// Thickness (m)
    pub thickness: Fix128,
    /// Young's modulus (Pa)
    pub modulus: Fix128,
    /// Growth in length for a kelvin
    pub expansion: Fix128,
    /// Conductivity (W/(m K))
    pub conductivity: Fix128,
    /// Heat capacity by volume (J/(m³ K))
    pub capacity: Fix128,
}

/// A strip and its heat at the start.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BimetalStripConfig {
    /// The layer on the left and the one on the right, seen along the strip from its first end.
    /// It turns to the left as it warms when the right one grows more
    pub layers: [StripLayer; 2],
    /// Length (m)
    pub length: Fix128,
    /// Curvature at the temperature of bonding (1/m), above 0 to the left: 0 for a straight strip
    pub coil: Fix128,
    /// Heat lost through each face (W/(m² K))
    pub loss: Fix128,
    /// Temperature `T0` at which the layers were bonded, on the scale of all temperatures here
    pub bonded_at: Fix128,
    /// Temperature of the air
    pub air: Fix128,
    /// Seconds of the strip in a second of the world
    pub pace: Fix128,
    /// The temperature the first and the last end are held at, `None` for a shut one
    pub ends: [Option<Fix128>; 2],
    /// Temperature of each element, from the first end on
    pub temperatures: Vec<Fix128>,
}

/// A corner of the drawn strip: where an element ends and the next one begins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StripPoint {
    /// Place along the direction in which the strip leaves its first end (m)
    pub x: Fix128,
    /// Place to the left of that direction (m)
    pub y: Fix128,
    /// Direction of the strip here, against the first end's (rad), above 0 to the left. It counts
    /// whole turns.
    pub angle: Fix128,
}

// LIMITATION(COV-THERM-022): The loss through a face acts on one temperature for both layers, not on a surface apart from the inside
// LIMITATION(COV-THERM-078): An end is held or shut; it loses no heat to the air, and no efficiency or effectiveness is returned
/// A bimetal strip that lives in a [`crate::PhysicsWorld`]. See the module documentation.
///
/// The loss through a face acts on one temperature for both layers, not on a surface apart from the inside.
/// An end is held or shut; it loses no heat to the air, and no efficiency or effectiveness is returned.
///
/// Heat is counted in kelvins of an element over the temperature of bonding.
#[derive(Clone, Debug)]
pub struct BimetalStripParticipant {
    /// The strip without its temperatures and its air
    config: BimetalStripConfig,
    digest: u64,
    /// Length of an element (m)
    element: Fix128,
    /// Length of a step (s of the strip)
    step: Fix128,
    law: Law,
    /// Curvature for each kelvin (1/(m K))
    bend: Fix128,
    /// Heat that warms an element by a kelvin (J for a metre of width)
    joules: Fix128,
    /// Kelvins of each element over the temperature of bonding
    heat: Vec<Fix128>,
    /// Kelvins of the air over the temperature of bonding
    air: Fix128,
    owed: Fix128,
    steps: u64,
    /// Heat of all elements at the start
    start: Fix128,
    from_ends: Fix128,
    from_air: Fix128,
    from_hand: Fix128,
}

/// What flows in a step, for each kelvin of difference.
#[derive(Clone, Copy, Debug)]
struct Law {
    /// Between two elements, `Q dt / (C ds²)`
    along: Fix128,
    /// To the air through both faces, `2 h dt / C`
    away: Fix128,
    /// Kelvins of each held end over the temperature of bonding
    ends: [Option<Fix128>; 2],
}

impl BimetalStripParticipant {
    /// The strip of `config`, with no time owed.
    ///
    /// # Errors
    ///
    /// [`BimetalStripError`] for the first limit that is broken.
    pub fn new(config: &BimetalStripConfig) -> Result<Self, BimetalStripError> {
        let int = Fix128::from_int;
        let ratio = Fix128::from_ratio;
        let count = config.temperatures.len();
        if !(BIMETAL_STRIP_MIN_ELEMENTS..=BIMETAL_STRIP_MAX_ELEMENTS).contains(&count) {
            return Err(BimetalStripError::Elements);
        }
        if !config.layers.iter().all(layer_fits) {
            return Err(BimetalStripError::Layer);
        }
        let [left, right] = config.layers;
        let whole = left.thickness + right.thickness;
        let (length, loss) = (config.length, config.loss);
        if !(ratio(1, 1000)..=int(10)).contains(&length) || past(whole * int(10), length) {
            return Err(BimetalStripError::Size);
        }
        if !(Fix128::ZERO..=int(10_000)).contains(&loss) {
            return Err(BimetalStripError::Loss);
        }
        if !(Fix128::ZERO..=int(BIMETAL_STRIP_MAX_PACE)).contains(&config.pace) {
            return Err(BimetalStripError::Pace);
        }
        let bonded = config.bonded_at;
        let wrong = BimetalStripError::Temperature;
        if !(int(-MAX_BONDED_AT)..=int(MAX_BONDED_AT)).contains(&bonded) {
            return Err(wrong);
        }
        let over = |t: Fix128| over_bonding(t, bonded).ok_or(wrong);
        let heat = config
            .temperatures
            .iter()
            .map(|t| over(*t))
            .collect::<Result<Vec<Fix128>, _>>()?;
        let air = over(config.air)?;
        let mut ends = [None; 2];
        for (end, held) in ends.iter_mut().zip(config.ends) {
            *end = held.map(over).transpose()?;
        }
        let ten = int(STEP_PART);
        if [left, right]
            .iter()
            .any(|l| past(loss * whole, l.conductivity / ten))
        {
            return Err(BimetalStripError::Thick);
        }
        let bend = bend_of(left, right, whole);
        let element = length / int(count as i64);
        // the largest curvature there can be; one past 2500 is too much for the thinnest strip
        let coil = config.coil.abs();
        let most = coil.min(int(2501)) + bend.abs() * int(BIMETAL_STRIP_MAX_TEMPERATURE);
        if past(most * whole, ratio(1, 20)) {
            return Err(BimetalStripError::Bent);
        }
        if past(most * element, ratio(1, 2)) {
            return Err(BimetalStripError::Coarse);
        }
        let holds = left.capacity * left.thickness + right.capacity * right.thickness;
        let conducts = left.conductivity * left.thickness + right.conductivity * right.thickness;
        let part = Fix128::ONE / ten;
        // 2 h ds² / Q, the loss of an element against what flows to its neighbour: at most 10⁹
        let ratio_of_flows = (loss * element).double() / (conducts / element);
        let (along, away, step) = if ratio_of_flows > Fix128::ONE {
            (part / ratio_of_flows, part, holds / (loss * ten).double())
        } else {
            // in this order nothing small is multiplied by something small
            (
                part,
                ratio_of_flows / ten,
                element / conducts * (element * holds) / ten,
            )
        };
        let mut made = Self {
            config: BimetalStripConfig {
                temperatures: Vec::new(),
                ..config.clone()
            },
            digest: 0,
            element,
            step,
            law: Law { along, away, ends },
            bend,
            joules: holds * element,
            start: sum(&heat),
            heat,
            air,
            owed: Fix128::ZERO,
            steps: 0,
            from_ends: Fix128::ZERO,
            from_air: Fix128::ZERO,
            from_hand: Fix128::ZERO,
        };
        made.digest = made.digest_of(count);
        Ok(made)
    }

    /// Spread `heat` (J for a metre of width), taken out if negative, evenly over the elements
    /// whose middle lies from `from` to `to`, both in metres along the strip from its first end.
    /// What the elements got, the rounded share times their number, goes into
    /// [`Self::heat_from_hand`]. Where an element would end exactly at a limit, the share of all is less by
    /// its rounding, so that none passes it.
    ///
    /// # Errors
    ///
    /// [`StripWarmError`]; the strip is then as it was.
    pub fn warm(&mut self, from: Fix128, to: Fix128, heat: Fix128) -> Result<(), StripWarmError> {
        let element = self.element;
        let hit = |i: usize| {
            let middle = element * Fix128::from_ratio(2 * i as i64 + 1, 2);
            from <= middle && middle <= to
        };
        let count = (0..self.heat.len()).filter(|i| hit(*i)).count();
        if count == 0 {
            return Err(StripWarmError::Miss);
        }
        let count = Fix128::from_int(count as i64);
        let share = heat / self.joules / count;
        let most = Fix128::from_int(BIMETAL_STRIP_MAX_TEMPERATURE);
        let taking = (0..self.heat.len()).filter(|i| hit(*i));
        let share = share_held(taking.map(|i| self.heat[i]), share, [-most, most])
            .ok_or(StripWarmError::Limit)?;
        let mut warmed = self.heat.clone();
        for (i, h) in warmed.iter_mut().enumerate() {
            if hit(i) {
                *h = *h + share;
            }
        }
        // a share that fits an element is at most some 2000, and there are at most 256 of them
        let from_hand = self.from_hand + share * count;
        if !self.hand_fits(from_hand) {
            return Err(StripWarmError::Range);
        }
        self.heat = warmed;
        self.from_hand = from_hand;
        Ok(())
    }

    /// From now on the air has this temperature.
    ///
    /// # Errors
    ///
    /// [`StripWarmError::Limit`]; the air is then as it was.
    pub fn set_air(&mut self, temperature: Fix128) -> Result<(), StripWarmError> {
        self.air = over_bonding(temperature, self.config.bonded_at).ok_or(StripWarmError::Limit)?;
        Ok(())
    }

    /// Number of elements.
    #[must_use]
    pub fn elements(&self) -> usize {
        self.heat.len()
    }

    /// Seconds of the strip in a second of the world.
    #[must_use]
    pub const fn pace(&self) -> Fix128 {
        self.config.pace
    }

    /// The temperature of the air.
    #[must_use]
    pub fn air(&self) -> Fix128 {
        self.config.bonded_at + self.air
    }

    /// The temperature of each element, from the first end on.
    #[must_use]
    pub fn temperatures(&self) -> Vec<Fix128> {
        let bonded = self.config.bonded_at;
        self.heat.iter().map(|h| bonded + *h).collect()
    }

    /// Curvature for each kelvin (1/(m K)), above 0 when the strip turns to the left as it warms.
    #[must_use]
    pub const fn bend(&self) -> Fix128 {
        self.bend
    }

    /// The turn from the first end to the last (rad), above 0 to the left.
    #[must_use]
    pub fn turn(&self) -> Fix128 {
        self.heat
            .iter()
            .fold(Fix128::ZERO, |sum, h| sum + self.turn_of(*h))
    }

    /// Both ends of every element, one point more than there are elements. The strip leaves the
    /// first point, at 0, along x. It is no state: the strip does not change.
    #[must_use]
    pub fn shape(&self) -> Vec<StripPoint> {
        let half = Fix128::ONE.half();
        let mut at = StripPoint {
            x: Fix128::ZERO,
            y: Fix128::ZERO,
            angle: Fix128::ZERO,
        };
        let mut points = Vec::with_capacity(self.heat.len() + 1);
        points.push(at);
        for h in &self.heat {
            let turn = self.turn_of(*h);
            // a straight side in the direction of the element's middle
            let (sin, cos) = (at.angle + turn * half).sin_cos();
            at.x = at.x + self.element * cos;
            at.y = at.y + self.element * sin;
            at.angle = at.angle + turn;
            points.push(at);
        }
        points
    }

    /// Steps taken since it was built.
    #[must_use]
    pub const fn steps(&self) -> u64 {
        self.steps
    }

    /// The length of a step in seconds of the strip, the same for all.
    #[must_use]
    pub const fn step_length(&self) -> Fix128 {
        self.step
    }

    /// The strip's own clock (s): the lengths of all steps.
    #[must_use]
    pub fn time(&self) -> Fix128 {
        self.step * Fix128::from_int(self.steps as i64)
    }

    /// Time owed, in seconds of the strip, less than a step.
    #[must_use]
    pub const fn owed(&self) -> Fix128 {
        self.owed
    }

    /// The steps a world step of `dt` takes, `None` for more than [`BIMETAL_STRIP_MAX_STEPS`] or
    /// past [`BIMETAL_STRIP_MAX_TIME`].
    #[must_use]
    pub fn steps_due(&self, dt: Fix128) -> Option<u64> {
        self.due(dt).map(|(steps, _)| steps)
    }

    /// The heat (J for a metre of width) that the held ends gave since the start, less what they
    /// took.
    #[must_use]
    pub fn heat_from_ends(&self) -> Fix128 {
        self.from_ends * self.joules
    }

    /// The heat (J for a metre of width) that the air gave since the start, less what it took:
    /// below 0 for a strip that cooled.
    #[must_use]
    pub fn heat_from_air(&self) -> Fix128 {
        self.from_air * self.joules
    }

    /// The heat (J for a metre of width) that [`Self::warm`] put in since the start, less what it
    /// took out.
    #[must_use]
    pub fn heat_from_hand(&self) -> Fix128 {
        self.from_hand * self.joules
    }

    /// By how much an element with this heat turns.
    fn turn_of(&self, heat: Fix128) -> Fix128 {
        (self.config.coil + self.bend * heat) * self.element
    }

    /// The steps due and all the time owed before them.
    fn due(&self, dt: Fix128) -> Option<(u64, Fix128)> {
        let owed = self.owed.checked_add(dt.checked_mul(self.config.pace)?)?;
        // the quotient is cut off, never rounded up: its whole part is the number of steps
        let due = (owed / self.step).hi;
        let steps = u64::try_from(due)
            .ok()
            .filter(|_| due <= BIMETAL_STRIP_MAX_STEPS)?;
        self.in_time(self.steps.checked_add(steps)?)
            .then_some((steps, owed))
    }

    /// Whether the strip's own clock can show so many steps.
    fn in_time(&self, steps: u64) -> bool {
        i64::try_from(steps)
            .ok()
            .and_then(|n| self.step.checked_mul(Fix128::from_int(n)))
            .is_some_and(|t| t <= Fix128::from_int(BIMETAL_STRIP_MAX_TIME))
    }

    /// One step: every flow from the heat before it.
    fn advance(&mut self) {
        let Law { along, away, ends } = self.law;
        let last = self.heat.len() - 1;
        // half an element away: twice the slope
        let from_end = |end: Option<Fix128>, heat: Fix128| {
            end.map_or(Fix128::ZERO, |t| (t - heat) * along.double())
        };
        let mut came = from_end(ends[0], self.heat[0]);
        let at_last = from_end(ends[1], self.heat[last]);
        self.from_ends = self.from_ends + came + at_last;
        for i in 0..=last {
            let heat = self.heat[i];
            // on to the next element, or against the last end's flow
            let goes = if i == last {
                -at_last
            } else {
                (heat - self.heat[i + 1]) * along
            };
            let from_air = (self.air - heat) * away;
            self.heat[i] = heat + came - goes + from_air;
            self.from_air = self.from_air + from_air;
            came = goes;
        }
        self.owed = self.owed - self.step;
        self.steps += 1;
    }

    /// Whether the hand's ledger can be held and told in joules.
    fn hand_fits(&self, from_hand: Fix128) -> bool {
        let most = Fix128::from_int(MAX_HAND);
        (-MAX_LEDGER..=MAX_LEDGER).contains(&from_hand)
            && from_hand
                .checked_mul(self.joules)
                .is_some_and(|j| (-most..=most).contains(&j))
    }

    /// All settings but the air, which can change.
    fn digest_of(&self, elements: usize) -> u64 {
        let mut h = Fnv::new();
        let c = &self.config;
        h.word(elements as u64);
        for l in c.layers {
            for f in [
                l.thickness,
                l.modulus,
                l.expansion,
                l.conductivity,
                l.capacity,
            ] {
                h.fix(f);
            }
        }
        for f in [c.length, c.coil, c.loss, c.bonded_at, c.pace] {
            h.fix(f);
        }
        for end in c.ends {
            h.word(u64::from(end.is_some()));
            h.fix(end.unwrap_or(Fix128::ZERO));
        }
        h.word(STEP_PART as u64);
        h.0
    }

    /// The payload as the strip it describes, or why it describes none.
    fn restored(&self, bytes: &[u8]) -> Result<Self, StateError> {
        let expected = STATE_HEAD + 16 * self.heat.len();
        if bytes.len() != expected {
            return Err(StateError::Length {
                expected,
                found: bytes.len(),
            });
        }
        let steps = u64_at(bytes, 12);
        let [owed, air, start, from_ends, from_air, from_hand] =
            [20, 36, 52, 68, 84, 100].map(|at| fix_at(bytes, at));
        let heat: Vec<Fix128> = bytes[STATE_HEAD..]
            .chunks_exact(16)
            .map(|b| fix_at(b, 0))
            .collect();
        let most = Fix128::from_int(BIMETAL_STRIP_MAX_TEMPERATURE);
        let allowed = -most - ROUNDING..=most + ROUNDING;
        let all = most * Fix128::from_int(heat.len() as i64);
        let ledgers = start
            .checked_add(from_ends)
            .and_then(|h| h.checked_add(from_air))
            .and_then(|h| h.checked_add(from_hand));
        if u32_at(bytes, 0) != STATE_VERSION
            || u64_at(bytes, 4) != self.digest
            || !self.in_time(steps)
            || owed.is_negative()
            || owed >= self.step
            || !within_limits(&air)
            || !heat.iter().all(|h| allowed.contains(h))
            || !(-all..=all).contains(&start)
            || !self.hand_fits(from_hand)
            || ledgers != Some(sum(&heat))
        {
            return Err(StateError::InvalidValue);
        }
        Ok(Self {
            heat,
            air,
            owed,
            steps,
            start,
            from_ends,
            from_air,
            from_hand,
            ..self.clone()
        })
    }
}

/// Whether the numbers of a layer lie within [`BimetalStripError::Layer`].
fn layer_fits(l: &StripLayer) -> bool {
    let int = Fix128::from_int;
    let ratio = Fix128::from_ratio;
    l.thickness >= ratio(1, 100_000)
        && !past(l.thickness, ratio(1, 100))
        && (int(100_000_000)..=int(1_000_000_000_000)).contains(&l.modulus)
        && (ratio(-1, 100_000)..=ratio(3, 100_000)).contains(&l.expansion)
        && (ratio(1, 100)..=int(1000)).contains(&l.conductivity)
        && (int(100_000)..=int(10_000_000)).contains(&l.capacity)
}

/// Curvature for each kelvin, above 0 when the right layer grows more.
///
/// With `z` from the joint to the right, the strain is `e + κ z`. What the left layer grows is
/// taken off both, so only the right one grows, by `d = a_r − a_l`:
///
/// ```text
/// force:   e (A_l + A_r) + κ (S_r − S_l) = d A_r     A = E t
/// moment:  e (S_r − S_l) + κ (I_l + I_r) = d S_r     S = E t² / 2,  I = E t³ / 3
/// ```
///
/// Without `e` that is `κ (A I − S²) = d (A_l S_r + A_r S_l)`, written alike for both layers.
/// Thicknesses are counted in the whole one and moduli in the larger one: `E t³` spans too much
/// for the number range, and in these every term is at most 1.
fn bend_of(left: StripLayer, right: StripLayer, whole: Fix128) -> Fix128 {
    let stiffer = left.modulus.max(right.modulus);
    let three = Fix128::from_int(3);
    let of = |l: StripLayer| {
        let t = l.thickness / whole;
        let a = l.modulus / stiffer * t;
        let s = a * t;
        (a, s.half(), s * t / three)
    };
    let ((a_l, s_l, i_l), (a_r, s_r, i_r)) = (of(left), of(right));
    let apart = s_r - s_l;
    let stiffness = (a_l + a_r) * (i_l + i_r) - apart * apart;
    let drive = a_l * s_r + a_r * s_l;
    (right.expansion - left.expansion) / whole * (drive / stiffness)
}

/// Kelvins over the temperature of bonding, `None` past the limit. A decimal exactly at the limit
/// is not refused for its rounding.
fn over_bonding(t: Fix128, bonded: Fix128) -> Option<Fix128> {
    let most = Fix128::from_int(BIMETAL_STRIP_MAX_TEMPERATURE);
    held(t.checked_add(-bonded)?, most)
}

/// Whether kelvins over the temperature of bonding lie within the limit.
fn within_limits(over: &Fix128) -> bool {
    let most = Fix128::from_int(BIMETAL_STRIP_MAX_TEMPERATURE);
    (-most..=most).contains(over)
}

fn sum(of: &[Fix128]) -> Fix128 {
    of.iter().fold(Fix128::ZERO, |sum, h| sum + *h)
}

fn put_fix(out: &mut Vec<u8>, f: Fix128) {
    out.extend_from_slice(&f.hi.to_le_bytes());
    out.extend_from_slice(&f.lo.to_le_bytes());
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(b)
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    let mut b = [0u8; 4];
    b.copy_from_slice(&bytes[at..at + 4]);
    u32::from_le_bytes(b)
}

fn fix_at(bytes: &[u8], at: usize) -> Fix128 {
    Fix128 {
        hi: u64_at(bytes, at) as i64,
        lo: u64_at(bytes, at + 8),
    }
}

impl Participant for BimetalStripParticipant {
    fn kind(&self) -> ParticipantKind {
        BIMETAL_STRIP_PARTICIPANT_KIND
    }

    fn step_rule(&self) -> StepRule {
        StepRule::PerFrame(1)
    }

    fn substep(&mut self, _ctx: &mut SubstepCtx<'_>, h: Fix128) -> Result<(), ParticipantFault> {
        let out = ParticipantFault::OutOfRange;
        let (steps, owed) = self.due(h).filter(|_| !h.is_negative()).ok_or(out)?;
        self.owed = owed;
        for _ in 0..steps {
            self.advance();
        }
        Ok(())
    }

    fn observe(&self, out: &mut ObservationSink) {
        out.push(BIMETAL_STRIP_OBS_STEPS, Fix128::from_int(self.steps as i64));
        out.push(BIMETAL_STRIP_OBS_OWED, self.owed);
        out.push(BIMETAL_STRIP_OBS_TURN, self.turn());
    }

    fn write_state(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.digest.to_le_bytes());
        out.extend_from_slice(&self.steps.to_le_bytes());
        for f in [
            self.owed,
            self.air,
            self.start,
            self.from_ends,
            self.from_air,
            self.from_hand,
        ] {
            put_fix(out, f);
        }
        for h in &self.heat {
            put_fix(out, *h);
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
#[path = "../tests/analytic_bimetal_strip.rs"]
mod analytic_bimetal_strip_oracle;
