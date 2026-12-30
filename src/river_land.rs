//! Land that rises while its rivers cut into it, as a resident of a [`crate::PhysicsWorld`]:
//! valleys and ridges that grow out of a nearly flat start, lakes that drain over their lowest
//! outlet, a sea, and a clock in years. This is rivers on a map; [`crate::erosion`] is the wear
//! of any surface by wind, water or acid at a rate one sets.
//!
//! # MODEL: uplift, rivers that cut, slopes that creep
//!
//! - **方程式 (equations)**: `∂z/∂t = U − K Aᵐ S + D ∇²z`: `z` the height, `U` the uplift, `A` the
//!   area whose rain passes the place, `S` the slope of the water towards the next cell on its
//!   way, `K` how easily the rock is cut, `D` the creep of the slopes. A step of `h` years first
//!   adds the uplift and the creep, then cuts cell by cell from the sea upwards: with `y` the
//!   height so far, `b` the new water level downstream and `F = K h Aᵐ / d`, `d` the way there,
//!   the new height is `b + (y − b) / (1 + F)`. It lies between `b` and `y` for every `F`.
//!   Over an open edge creep is a law of its own: `D max(z − sea, 0) / l` for each metre of the
//!   edge, `l` the side of a cell. An edge below the sea gets nothing back.
//! - **単位 (units)**: metres and years. `K` is in metres^(1 − 2 m) a year, so its size depends on
//!   `m`: with `m` = 0.4, `K` = 7 × 10⁻⁴ m^0.2 a year and an area of 1 km² the factor `K Aᵐ` is
//!   0.176 m a year, and a river on a slope of 1/100 cuts 1.8 mm a year. `pace` says how many
//!   years pass in a second of the world.
//! - **保存則 (conservation)**: the sum of all heights is that of the start, plus the uplift, less
//!   what the rivers cut and what crept over the open edges, plus what a hand heaped, to the last
//!   bit. What a river cuts loose leaves the land at once and is counted, but it is never laid
//!   down again: no fans, deltas or flood plains, and no river mud in a lake.
//! - **適用範囲 (range)**: [`RiverLandError`] lists the limits. Without uplift and hand no height
//!   passes the highest or the lowest of the land and the sea.
//! - **近似 (approximations)**: the slope counts with the exponent 1. All water of a cell goes to
//!   one of its 8 neighbours, or over an open edge. Rain is the same everywhere. Creep is slow,
//!   `D h / l²` at most 1/8, and goes on under water too. A lake is full at every step, since it
//!   fills in years and a step is hundreds of them; rain on it, evaporation and leaks are not
//!   followed. A longer step blurs what moves, not where it ends, but which cell becomes a ridge
//!   does depend on the step: the same input gives the same land, another step another land.
//! - **検証 (validation)**: `tests/analytic_river_land.rs`.
//! - **段 (tiers)**: L0 only.
//!
//! The equation is that of J. S. Kwang and G. Parker, Earth Surface Dynamics 5 (2017), 807, eq. 1
//! and 2; the implicit cut is ascribed to Braun and Willett (2013) by S. Hergarten, Earth Surface
//! Dynamics 8 (2020), 841.
//!
//! # Where the water goes
//!
//! Every cell has a water level: the lowest height at which water from it can leave the land. It
//! is found from the open edges inwards by a queue that always takes the lowest level next, and
//! among equal ones the lowest cell number (Barnes, Lehman and Mulla, arXiv 1511.04463). On a
//! slope it is the height itself, in a hollow it is higher: there stands a lake. No height is
//! raised to make water run.
//!
//! A cell sends its water where the level falls steepest, a diagonal being √2 longer. Among equals
//! the first wins in this order: the open edge, −x, +x, −z, +z, (−x, −z), (+x, −z), (−x, +z),
//! (+x, +z). Where the level falls nowhere, on a lake or a plain, it goes to the cell from which the
//! queue came. All the area behind a lake so passes its outlet, which is cut like any other cell: the lake
//! sinks as its outlet wears, and in the end runs dry. A cell under water is not cut.
//!
//! On a perfectly even start the water leans towards low cell numbers, and so does the land that
//! grows from it. A start should have small bumps.
//!
//! # What it does not show
//!
//! - No water in motion, no flood, no season, no width of a river.
//! - One kind of rock, and no landslide: slopes may get steeper than rock would stand.
//! - Nothing in the world touches the land or stands on it.
//! - Without creep the height of a ridge depends on the size of the cells, and for `m` of 0.5 or
//!   more it has no limit as they shrink. At exactly 0.5 the height of the land does not depend on
//!   its width at all (Kwang and Parker 2017). The examples use `m` = 0.4.
//! - The `K`, `m` and `D` used here are settings of such papers' tests, not those of a real
//!   mountain.
//!
//! For land that only has to look weathered, the drops of `ALICE-SDF`'s `terrain::erosion` are the
//! shorter way; they know no years and no area.
//!
//! # Determinism
//!
//! Every step has the same length, so the land after `n` steps does not depend on how the frames
//! were cut. Heights are compared as whole numbers, and equal ones are told apart by the rules above.

use crate::math::Fix128;
use crate::math_util::{held, past, share_held};
use crate::vehicle::Fnv;
use crate::world_participant::{
    ObservationSink, Participant, ParticipantFault, ParticipantKind, StateError, StepRule,
    SubstepCtx,
};
use core::cell::OnceCell;
use core::cmp::Reverse;

#[cfg(not(feature = "std"))]
use alloc::{collections::BinaryHeap, vec, vec::Vec};
#[cfg(feature = "std")]
use std::collections::BinaryHeap;

/// Snapshot tag of [`RiverLandParticipant`]: the ASCII code `RIVR`, big endian.
pub const RIVER_LAND_PARTICIPANT_KIND: ParticipantKind =
    ParticipantKind::new(u32::from_be_bytes(*b"RIVR"));

/// Observation channel of [`RiverLandParticipant`]: steps taken since it was built.
pub const RIVER_LAND_OBS_STEPS: u32 = 0;
/// Observation channel of [`RiverLandParticipant`]: years owed.
pub const RIVER_LAND_OBS_OWED: u32 = 1;
/// Observation channel of [`RiverLandParticipant`]: the highest height (m).
pub const RIVER_LAND_OBS_TOP: u32 = 2;

/// The most cells along a side.
pub const RIVER_LAND_MAX_SIDE: usize = 128;
/// The fewest cells of a land.
pub const RIVER_LAND_MIN_CELLS: usize = 4;
/// The most cells of a land.
pub const RIVER_LAND_MAX_CELLS: usize = 4096;
/// The most a height or the sea may lie from 0 (m).
pub const RIVER_LAND_MAX_HEIGHT: i64 = 100_000;
/// The most years in a second of the world.
pub const RIVER_LAND_MAX_PACE: i64 = 10_000_000;
/// The most steps one world step may take.
pub const RIVER_LAND_MAX_STEPS: i64 = 1 << 16;
/// Where the ledgers (metres, summed over cells) and the years end: a world step past it is a
/// fault.
pub const RIVER_LAND_MAX_TOTAL: i64 = 1 << 60;

/// `1 / √2`, rounded to the nearest: what a fall over a diagonal counts against one over a side.
const DIAGONAL: Fix128 = Fix128::from_raw(0, 0xb504_f333_f9de_6484);
/// A place or a radius of the hand is at most so far from 0 (m); its square stays in range.
const MAX_PLACE: i64 = 100_000_000;
/// The receiver of a cell whose water leaves the land.
const SEA: u32 = u32::MAX;
/// The 8 neighbours in the order that decides between equal falls. The first four share a side.
const AROUND: [(isize, isize); 8] = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (1, -1),
    (-1, 1),
    (1, 1),
];

/// Payload layout version written by [`RiverLandParticipant`].
const STATE_VERSION: u32 = 1;
/// Bytes before the heights: version, digest, steps, years owed, uplift, sea, and the five
/// ledgers.
const STATE_HEAD: usize = 4 + 8 + 8 + 8 * 16;

/// Why a [`RiverLandParticipant`] was not built.
///
/// Limits that a decimal number can lie on, and the two that combine numbers, [`Loose`](Self::Loose)
/// and [`Swift`](Self::Swift), let a 2⁻⁴⁰ part more through for its rounding. A number so far over
/// counts as the limit itself; what `Swift` compares is no number of the land and stays as it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RiverLandError {
    /// A side of 0 or more than [`RIVER_LAND_MAX_SIDE`] cells, fewer than [`RIVER_LAND_MIN_CELLS`]
    /// or more than [`RIVER_LAND_MAX_CELLS`] in all, or not one height for each.
    Cells,
    /// A cell with a side outside 1 m to 10,000 m.
    Cell,
    /// An erodibility outside 0 to 1.
    Erodibility,
    /// An exponent of the area outside 0 to 1.
    Exponent,
    /// A creep outside 0 to 100 m² a year.
    Creep,
    /// An uplift outside 0 to 0.1 m a year.
    Uplift,
    /// A step outside 1 to 10⁶ years.
    Step,
    /// A pace below 0 or above [`RIVER_LAND_MAX_PACE`].
    Pace,
    /// A height or the sea more than [`RIVER_LAND_MAX_HEIGHT`] from 0.
    Height,
    /// No open edge: the water could not leave.
    Shut,
    /// Creep times step over 1/8 of the area of a cell. A shorter step or larger cells help.
    Loose,
    /// `K h Aᵐ / l` over 2⁴⁰ for the water of all cells.
    Swift,
}

impl RiverLandError {
    /// The word for the reasons that lie in no single number, as the WebAssembly package hands
    /// them out.
    #[must_use]
    pub const fn word(self) -> Option<&'static str> {
        match self {
            Self::Shut => Some("shut"),
            Self::Loose => Some("loose"),
            Self::Swift => Some("swift"),
            _ => None,
        }
    }
}

impl core::fmt::Display for RiverLandError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Cells => write!(
                f,
                "a land must have 1 to {RIVER_LAND_MAX_SIDE} cells a side, {RIVER_LAND_MIN_CELLS} to {RIVER_LAND_MAX_CELLS} in all, and a height for each"
            ),
            Self::Cell => write!(f, "the side of a cell must be 1 to 10000 m"),
            Self::Erodibility => write!(f, "the erodibility must be 0 to 1"),
            Self::Exponent => write!(f, "the exponent of the area must be 0 to 1"),
            Self::Creep => write!(f, "the creep must be 0 to 100 m^2 a year"),
            Self::Uplift => write!(f, "the uplift must be 0 to 0.1 m a year"),
            Self::Step => write!(f, "a step must be 1 to 1000000 years"),
            Self::Pace => write!(
                f,
                "the pace must be 0 to {RIVER_LAND_MAX_PACE} years a second"
            ),
            Self::Height => write!(
                f,
                "heights and the sea must lie within {RIVER_LAND_MAX_HEIGHT} m of 0"
            ),
            Self::Shut => write!(f, "at least one edge must be open"),
            Self::Loose => write!(
                f,
                "creep times step must be at most 1/8 of the area of a cell: use a shorter step"
            ),
            Self::Swift => write!(
                f,
                "erodibility times step is too large for the water of all cells: use a shorter step"
            ),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for RiverLandError {}

/// Why the land, its uplift or its sea was not changed. All is then as it was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LandChangeError {
    /// No cell has its middle in the circle.
    Miss,
    /// A height or the sea would lie more than [`RIVER_LAND_MAX_HEIGHT`] from 0, or the uplift
    /// outside 0 to 0.1 m a year.
    Limit,
    /// A place or radius over 10⁸ m from 0, or more heaped by the hand in all than
    /// [`RIVER_LAND_MAX_TOTAL`].
    Range,
}

impl LandChangeError {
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

impl core::fmt::Display for LandChangeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Miss => write!(f, "no cell has its middle in the circle"),
            Self::Limit => write!(
                f,
                "heights and the sea must lie within {RIVER_LAND_MAX_HEIGHT} m of 0, and the uplift within 0 to 0.1 m a year"
            ),
            Self::Range => write!(f, "a number is too large to hold"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for LandChangeError {}

/// A land at the start, and the rates that shape it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RiverLandConfig {
    /// Cells along x and along z
    pub cells: [usize; 2],
    /// Side of a cell (m)
    pub cell: Fix128,
    /// How easily the rock is cut, `K` (m^(1 − 2 m) a year)
    pub erodibility: Fix128,
    /// Exponent of the area, `m`
    pub area_exponent: Fix128,
    /// Creep of the slopes, `D` (m² a year)
    pub creep: Fix128,
    /// Uplift, `U` (m a year)
    pub uplift: Fix128,
    /// Length of a step (years)
    pub years_per_step: Fix128,
    /// Years in a second of the world
    pub pace: Fix128,
    /// Which edges let water and earth out: at the lowest x, the highest x, the lowest z and the
    /// highest z
    pub open: [bool; 4],
    /// Height of the sea beyond the open edges (m)
    pub sea: Fix128,
    /// Height of each cell (m), those along x together, from the lowest z on
    pub heights: Vec<Fix128>,
}

/// Where the water of a land stands and goes.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Water {
    /// Water level of each cell
    level: Vec<Fix128>,
    /// The cell the water goes to, or [`SEA`]
    to: Vec<u32>,
    /// Whether that way is a diagonal
    diagonal: Vec<bool>,
    /// Number of cells whose rain passes each cell, itself among them
    area: Vec<u32>,
    /// Cells in the order the queue gave them: the receiver of a cell always comes before it
    order: Vec<u32>,
}

/// What was added to and taken from the heights since the start, in metres summed over cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Ledger {
    start: Fix128,
    uplift: Fix128,
    rivers: Fix128,
    creep: Fix128,
    hand: Fix128,
}

impl Ledger {
    /// Whether every part stays within [`RIVER_LAND_MAX_TOTAL`].
    fn fits(&self) -> bool {
        [self.start, self.uplift, self.rivers, self.creep, self.hand]
            .iter()
            .all(within_total)
    }

    /// The sum of the heights it tells of. The parts of one that fits cannot leave the range.
    fn sum(&self) -> Fix128 {
        self.start + self.uplift - self.rivers - self.creep + self.hand
    }
}

// LIMITATION(COV-ENV-100): All water of a cell goes to one of its 8 neighbours; it is never shared between two (no D-infinity)
// LIMITATION(COV-ENV-151): All water of a cell goes to one of its 8 neighbours; it is never shared between two (no D-infinity)
/// A land with rivers that lives in a [`crate::PhysicsWorld`]. See the module documentation.
///
/// All water of a cell goes to one of its 8 neighbours; it is never shared between two (no D-infinity).
#[derive(Clone, Debug)]
pub struct RiverLandParticipant {
    /// The settings, without the heights, the uplift and the sea, which can change
    config: RiverLandConfig,
    digest: u64,
    /// `K h Aᵐ / l` for the water of 1, 2, 3 … cells
    cut: Vec<Fix128>,
    /// `D h / l²`
    spread: Fix128,
    uplift: Fix128,
    sea: Fix128,
    heights: Vec<Fix128>,
    ledger: Ledger,
    owed: Fix128,
    steps: u64,
    /// The water of the land as it stands, worked out when first asked for. No state
    water: OnceCell<Water>,
}

impl RiverLandParticipant {
    /// The land of `config`, with no years owed.
    ///
    /// # Errors
    ///
    /// [`RiverLandError`] for the first limit that is broken.
    pub fn new(config: &RiverLandConfig) -> Result<Self, RiverLandError> {
        let int = Fix128::from_int;
        let [nx, nz] = config.cells;
        let side = 1..=RIVER_LAND_MAX_SIDE;
        let all = RIVER_LAND_MIN_CELLS..=RIVER_LAND_MAX_CELLS;
        // two sides within 128 cannot overflow
        if !side.contains(&nx)
            || !side.contains(&nz)
            || !all.contains(&(nx * nz))
            || config.heights.len() != nx * nz
        {
            return Err(RiverLandError::Cells);
        }
        let cell = config.cell;
        if !(Fix128::ONE..=int(10_000)).contains(&cell) {
            return Err(RiverLandError::Cell);
        }
        let upto = |x: Fix128, most: i64| (Fix128::ZERO..=int(most)).contains(&x);
        if !upto(config.erodibility, 1) {
            return Err(RiverLandError::Erodibility);
        }
        if !upto(config.area_exponent, 1) {
            return Err(RiverLandError::Exponent);
        }
        if !upto(config.creep, 100) {
            return Err(RiverLandError::Creep);
        }
        let uplift = uplift_within(config.uplift).ok_or(RiverLandError::Uplift)?;
        let years = config.years_per_step;
        if !(Fix128::ONE..=int(1_000_000)).contains(&years) {
            return Err(RiverLandError::Step);
        }
        if !upto(config.pace, RIVER_LAND_MAX_PACE) {
            return Err(RiverLandError::Pace);
        }
        let most = int(RIVER_LAND_MAX_HEIGHT);
        let height = |z: Fix128| held(z, most).ok_or(RiverLandError::Height);
        let sea = height(config.sea)?;
        let heights = config
            .heights
            .iter()
            .map(|z| height(*z))
            .collect::<Result<Vec<Fix128>, _>>()?;
        if config.open == [false; 4] {
            return Err(RiverLandError::Shut);
        }
        let eighth = Fix128::from_ratio(1, 8);
        let spread = config.creep * years / cell / cell;
        if past(spread, eighth) {
            return Err(RiverLandError::Loose);
        }
        // the area is at most 4096 · 10⁸ m², and years times it at most 4.1 · 10¹⁷
        let cut: Vec<Fix128> = (1..=nx * nz)
            .map(|cells| {
                let area = cell * cell * int(cells as i64);
                area.powf_pos(config.area_exponent) * years * config.erodibility / cell
            })
            .collect();
        if past(cut[nx * nz - 1], int(1 << 40)) {
            return Err(RiverLandError::Swift);
        }
        let mut made = Self {
            config: RiverLandConfig {
                uplift: Fix128::ZERO,
                sea: Fix128::ZERO,
                heights: Vec::new(),
                ..config.clone()
            },
            digest: 0,
            cut,
            spread: spread.min(eighth),
            uplift,
            sea,
            ledger: Ledger {
                start: sum(&heights),
                uplift: Fix128::ZERO,
                rivers: Fix128::ZERO,
                creep: Fix128::ZERO,
                hand: Fix128::ZERO,
            },
            heights,
            owed: Fix128::ZERO,
            steps: 0,
            water: OnceCell::new(),
        };
        made.digest = made.digest_of();
        Ok(made)
    }

    /// Raise every cell whose middle lies within `radius` of (`x`, `z`) by `metres`, or dig it down
    /// if negative. Places are in metres from the corner of the land with the lowest x and z.
    /// Where a cell would end exactly at a limit, all are raised by less by its rounding.
    ///
    /// # Errors
    ///
    /// [`LandChangeError`]; the land is then as it was.
    pub fn raise(
        &mut self,
        x: Fix128,
        z: Fix128,
        radius: Fix128,
        metres: Fix128,
    ) -> Result<(), LandChangeError> {
        let far = Fix128::from_int(MAX_PLACE);
        if ![x, z, radius].iter().all(|p| (-far..=far).contains(p)) {
            return Err(LandChangeError::Range);
        }
        if radius.is_negative() {
            return Err(LandChangeError::Miss);
        }
        let nx = self.config.cells[0];
        let middle = |c: usize| self.config.cell * Fix128::from_ratio(2 * c as i64 + 1, 2);
        let reach = radius * radius;
        let hit: Vec<usize> = (0..self.heights.len())
            .filter(|i| {
                let (dx, dz) = (middle(i % nx) - x, middle(i / nx) - z);
                dx * dx + dz * dz <= reach
            })
            .collect();
        if hit.is_empty() {
            return Err(LandChangeError::Miss);
        }
        let most = Fix128::from_int(RIVER_LAND_MAX_HEIGHT);
        let share = share_held(hit.iter().map(|i| self.heights[*i]), metres, [-most, most])
            .ok_or(LandChangeError::Limit)?;
        // a share that fits a cell is at most 2 · 10⁵, and there are at most 4096 of them
        let hand = self.ledger.hand + share * Fix128::from_int(hit.len() as i64);
        if !within_total(&hand) {
            return Err(LandChangeError::Range);
        }
        for i in hit {
            self.heights[i] = self.heights[i] + share;
        }
        self.ledger.hand = hand;
        self.water = OnceCell::new();
        Ok(())
    }

    /// From now on the land rises by `metres_per_year`.
    ///
    /// # Errors
    ///
    /// [`LandChangeError::Limit`]; the uplift is then as it was.
    pub fn set_uplift(&mut self, metres_per_year: Fix128) -> Result<(), LandChangeError> {
        self.uplift = uplift_within(metres_per_year).ok_or(LandChangeError::Limit)?;
        Ok(())
    }

    /// From now on the sea stands at `height`.
    ///
    /// # Errors
    ///
    /// [`LandChangeError::Limit`]; the sea is then as it was.
    pub fn set_sea(&mut self, height: Fix128) -> Result<(), LandChangeError> {
        let most = Fix128::from_int(RIVER_LAND_MAX_HEIGHT);
        self.sea = held(height, most).ok_or(LandChangeError::Limit)?;
        self.water = OnceCell::new();
        Ok(())
    }

    /// Cells along x and along z.
    #[must_use]
    pub const fn cells(&self) -> [usize; 2] {
        self.config.cells
    }

    /// Side of a cell (m).
    #[must_use]
    pub const fn cell(&self) -> Fix128 {
        self.config.cell
    }

    /// Years in a second of the world.
    #[must_use]
    pub const fn pace(&self) -> Fix128 {
        self.config.pace
    }

    /// The uplift (m a year).
    #[must_use]
    pub const fn uplift(&self) -> Fix128 {
        self.uplift
    }

    /// The height of the sea (m).
    #[must_use]
    pub const fn sea(&self) -> Fix128 {
        self.sea
    }

    /// Height of each cell (m), those along x together, from the lowest z on.
    #[must_use]
    pub fn heights(&self) -> &[Fix128] {
        &self.heights
    }

    /// Water level of each cell (m), at its height or above it: a lake where it is above. The
    /// water is worked out at the first question after the land or the sea changed; ask once a frame,
    /// after the step.
    #[must_use]
    pub fn water_levels(&self) -> &[Fix128] {
        &self.water().level
    }

    /// The number of cells whose rain passes each cell, itself among them: large along a river.
    /// It costs what [`Self::water_levels`] costs, and both together cost it once.
    #[must_use]
    pub fn areas(&self) -> &[u32] {
        &self.water().area
    }

    /// Steps taken since it was built.
    #[must_use]
    pub const fn steps(&self) -> u64 {
        self.steps
    }

    /// The length of a step in years, the same for all.
    #[must_use]
    pub const fn step_length(&self) -> Fix128 {
        self.config.years_per_step
    }

    /// The land's own clock (years): the lengths of all steps.
    #[must_use]
    pub fn years(&self) -> Fix128 {
        self.config.years_per_step * Fix128::from_int(self.steps as i64)
    }

    /// Years owed, less than a step.
    #[must_use]
    pub const fn owed(&self) -> Fix128 {
        self.owed
    }

    /// The steps a world step of `dt` takes, `None` for more than [`RIVER_LAND_MAX_STEPS`] or past
    /// [`RIVER_LAND_MAX_TOTAL`] years.
    #[must_use]
    pub fn steps_due(&self, dt: Fix128) -> Option<u64> {
        self.due(dt).map(|(steps, _)| steps)
    }

    /// The sum of all heights at the start. This and the next four are in metres summed over
    /// cells: times the area of a cell they are cubic metres.
    #[must_use]
    pub const fn at_start(&self) -> Fix128 {
        self.ledger.start
    }

    /// What the uplift added since the start.
    #[must_use]
    pub const fn from_uplift(&self) -> Fix128 {
        self.ledger.uplift
    }

    /// What the rivers cut away since the start.
    #[must_use]
    pub const fn cut_by_rivers(&self) -> Fix128 {
        self.ledger.rivers
    }

    /// What crept out over the open edges since the start.
    #[must_use]
    pub const fn crept_out(&self) -> Fix128 {
        self.ledger.creep
    }

    /// What [`Self::raise`] heaped since the start, less what it dug away.
    #[must_use]
    pub const fn from_hand(&self) -> Fix128 {
        self.ledger.hand
    }

    fn water(&self) -> &Water {
        self.water.get_or_init(|| self.water_over(&self.heights))
    }

    /// The neighbours of a cell and whether they lie across a diagonal, in the order of
    /// [`AROUND`].
    fn around(&self, i: usize) -> impl Iterator<Item = (usize, bool)> {
        let [nx, nz] = self.config.cells;
        let (x, z) = (i % nx, i / nx);
        AROUND.iter().enumerate().filter_map(move |(k, (dx, dz))| {
            let x = x.checked_add_signed(*dx).filter(|x| *x < nx)?;
            let z = z.checked_add_signed(*dz).filter(|z| *z < nz)?;
            Some((x + z * nx, k >= 4))
        })
    }

    /// How many open edges a cell lies on.
    fn open_sides(&self, i: usize) -> i64 {
        let [nx, nz] = self.config.cells;
        let (x, z) = (i % nx, i / nx);
        [x == 0, x == nx - 1, z == 0, z == nz - 1]
            .iter()
            .zip(self.config.open)
            .filter(|(at, open)| **at && *open)
            .count() as i64
    }

    /// Where the water stands and goes on a land of these heights.
    fn water_over(&self, heights: &[Fix128]) -> Water {
        let count = heights.len();
        let sea = self.sea;
        let mut level = heights.to_vec();
        // the cell from which the queue came, and at first whether it came at all
        let mut from: Vec<Option<u32>> = vec![None; count];
        let mut order = Vec::with_capacity(count);
        let mut queue = BinaryHeap::with_capacity(count);
        for (i, z) in heights.iter().enumerate() {
            if self.open_sides(i) > 0 {
                level[i] = (*z).max(sea);
                from[i] = Some(SEA);
                queue.push(Reverse((level[i], i as u32)));
            }
        }
        while let Some(Reverse((lowest, i))) = queue.pop() {
            order.push(i);
            for (j, _) in self.around(i as usize) {
                if from[j].is_none() {
                    level[j] = heights[j].max(lowest);
                    from[j] = Some(i);
                    queue.push(Reverse((level[j], j as u32)));
                }
            }
        }
        let mut to = vec![SEA; count];
        let mut diagonal = vec![false; count];
        for (i, came) in from.iter().enumerate() {
            let mut steepest = Fix128::ZERO;
            // one edge is open, so the queue came to every cell
            let came = came.unwrap_or(SEA);
            if self.open_sides(i) > 0 {
                steepest = level[i] - sea;
            }
            let falls = !steepest.is_zero();
            to[i] = if falls { SEA } else { came };
            for (j, across) in self.around(i) {
                let fall = level[i] - level[j];
                if fall <= Fix128::ZERO {
                    // the way the queue came, unless a fall is found
                    if steepest.is_zero() && came == j as u32 {
                        diagonal[i] = across;
                    }
                    continue;
                }
                let fall = if across { fall * DIAGONAL } else { fall };
                if fall > steepest {
                    steepest = fall;
                    to[i] = j as u32;
                    diagonal[i] = across;
                }
            }
        }
        let mut area = vec![1_u32; count];
        for i in order.iter().rev() {
            let i = *i as usize;
            if to[i] != SEA {
                area[to[i] as usize] += area[i];
            }
        }
        Water {
            level,
            to,
            diagonal,
            area,
            order,
        }
    }

    /// One step: the land after it, and what it did to the ledger.
    fn advanced(&self, heights: &[Fix128], water: &Water, ledger: &mut Ledger) -> Vec<Fix128> {
        let nx = self.config.cells[0];
        let rise = self.uplift * self.config.years_per_step;
        let mut next: Vec<Fix128> = heights.iter().map(|z| *z + rise).collect();
        ledger.uplift = ledger.uplift + rise * Fix128::from_int(heights.len() as i64);
        if !self.spread.is_zero() {
            for i in 0..heights.len() {
                let along_x = (i % nx + 1 < nx).then_some(i + 1);
                let along_z = (i + nx < heights.len()).then_some(i + nx);
                for j in [along_x, along_z].into_iter().flatten() {
                    let flow = (heights[i] - heights[j]) * self.spread;
                    next[i] = next[i] - flow;
                    next[j] = next[j] + flow;
                }
                // over an open edge only outwards: the sea gives no earth
                let over = heights[i] - self.sea;
                if over > Fix128::ZERO {
                    let flow = over * self.spread * Fix128::from_int(self.open_sides(i));
                    next[i] = next[i] - flow;
                    ledger.creep = ledger.creep + flow;
                }
            }
        }
        // the new water levels, from the sea upwards
        let mut level = vec![self.sea; heights.len()];
        for i in &water.order {
            let i = *i as usize;
            let below = match water.to[i] {
                SEA => self.sea,
                j => level[j as usize],
            };
            let dry = water.level[i] == heights[i];
            if dry && next[i] > below {
                let cut = self.cut[water.area[i] as usize - 1];
                let cut = if water.diagonal[i] {
                    cut * DIAGONAL
                } else {
                    cut
                };
                let left = below + (next[i] - below) / (Fix128::ONE + cut);
                ledger.rivers = ledger.rivers + (next[i] - left);
                next[i] = left;
            }
            level[i] = next[i].max(below);
        }
        next
    }

    /// The steps due and all the years owed before them.
    fn due(&self, dt: Fix128) -> Option<(u64, Fix128)> {
        let owed = self.owed.checked_add(dt.checked_mul(self.config.pace)?)?;
        // the quotient is cut off, never rounded up: its whole part is the number of steps
        let due = (owed / self.config.years_per_step).hi;
        let steps = u64::try_from(due)
            .ok()
            .filter(|_| due <= RIVER_LAND_MAX_STEPS)?;
        self.in_time(self.steps.checked_add(steps)?)
            .then_some((steps, owed))
    }

    /// Whether the land's own clock can show so many steps.
    fn in_time(&self, steps: u64) -> bool {
        i64::try_from(steps)
            .ok()
            .and_then(|n| self.config.years_per_step.checked_mul(Fix128::from_int(n)))
            .is_some_and(|t| within_total(&t))
    }

    /// All settings but the uplift and the sea, which can change.
    fn digest_of(&self) -> u64 {
        let mut h = Fnv::new();
        let c = &self.config;
        for n in c.cells {
            h.word(n as u64);
        }
        for f in [
            c.cell,
            c.erodibility,
            c.area_exponent,
            c.creep,
            c.years_per_step,
            c.pace,
        ] {
            h.fix(f);
        }
        for open in c.open {
            h.word(u64::from(open));
        }
        h.0
    }

    /// The payload as the land it describes, or why it describes none.
    fn restored(&self, bytes: &[u8]) -> Result<Self, StateError> {
        let expected = STATE_HEAD + 16 * self.heights.len();
        if bytes.len() != expected {
            return Err(StateError::Length {
                expected,
                found: bytes.len(),
            });
        }
        let steps = u64_at(bytes, 12);
        let [owed, uplift, sea, start, risen, rivers, creep, hand] =
            [20, 36, 52, 68, 84, 100, 116, 132].map(|at| fix_at(bytes, at));
        let heights: Vec<Fix128> = bytes[STATE_HEAD..]
            .chunks_exact(16)
            .map(|b| fix_at(b, 0))
            .collect();
        let ledger = Ledger {
            start,
            uplift: risen,
            rivers,
            creep,
            hand,
        };
        let most = Fix128::from_int(RIVER_LAND_MAX_HEIGHT);
        let allowed = -most..=most;
        let all = most * Fix128::from_int(heights.len() as i64);
        if u32_at(bytes, 0) != STATE_VERSION
            || u64_at(bytes, 4) != self.digest
            || !self.in_time(steps)
            || owed.is_negative()
            || owed >= self.config.years_per_step
            || !(Fix128::ZERO..=most_uplift()).contains(&uplift)
            || !allowed.contains(&sea)
            || !heights.iter().all(|z| allowed.contains(z))
            || !(-all..=all).contains(&start)
            || risen.is_negative()
            || rivers.is_negative()
            || creep.is_negative()
            || !ledger.fits()
            || ledger.sum() != sum(&heights)
        {
            return Err(StateError::InvalidValue);
        }
        Ok(Self {
            uplift,
            sea,
            heights,
            ledger,
            owed,
            steps,
            water: OnceCell::new(),
            config: self.config.clone(),
            digest: self.digest,
            cut: self.cut.clone(),
            spread: self.spread,
        })
    }
}

fn most_uplift() -> Fix128 {
    Fix128::from_ratio(1, 10)
}

/// The uplift, if it lies within 0 to 0.1 m a year.
fn uplift_within(rate: Fix128) -> Option<Fix128> {
    held(rate, most_uplift()).filter(|rate| !rate.is_negative())
}

fn within_total(x: &Fix128) -> bool {
    let most = Fix128::from_int(RIVER_LAND_MAX_TOTAL);
    (-most..=most).contains(x)
}

fn sum(of: &[Fix128]) -> Fix128 {
    of.iter().fold(Fix128::ZERO, |sum, z| sum + *z)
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

impl Participant for RiverLandParticipant {
    fn kind(&self) -> ParticipantKind {
        RIVER_LAND_PARTICIPANT_KIND
    }

    fn step_rule(&self) -> StepRule {
        StepRule::PerFrame(1)
    }

    fn substep(&mut self, _ctx: &mut SubstepCtx<'_>, h: Fix128) -> Result<(), ParticipantFault> {
        let out = ParticipantFault::OutOfRange;
        let (steps, owed) = self.due(h).filter(|_| !h.is_negative()).ok_or(out)?;
        let most = Fix128::from_int(RIVER_LAND_MAX_HEIGHT);
        // nothing of the land is written before the last step has passed
        let mut ledger = self.ledger;
        let mut now: Option<Vec<Fix128>> = None;
        for _ in 0..steps {
            let next = match &now {
                None => self.advanced(&self.heights, self.water(), &mut ledger),
                Some(z) => self.advanced(z, &self.water_over(z), &mut ledger),
            };
            if !ledger.fits() || next.iter().any(|z| *z > most) {
                return Err(out);
            }
            now = Some(next);
        }
        if let Some(heights) = now {
            self.heights = heights;
            self.ledger = ledger;
            self.water = OnceCell::new();
        }
        // whole steps of at least a year, 2¹⁶ of them at most: the product is exact in range
        self.owed = owed - self.config.years_per_step * Fix128::from_int(steps as i64);
        self.steps += steps;
        Ok(())
    }

    fn observe(&self, out: &mut ObservationSink) {
        let top = self.heights.iter().copied().max();
        out.push(RIVER_LAND_OBS_STEPS, Fix128::from_int(self.steps as i64));
        out.push(RIVER_LAND_OBS_OWED, self.owed);
        out.push(RIVER_LAND_OBS_TOP, top.unwrap_or(Fix128::ZERO));
    }

    fn write_state(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.digest.to_le_bytes());
        out.extend_from_slice(&self.steps.to_le_bytes());
        let l = self.ledger;
        for f in [
            self.owed,
            self.uplift,
            self.sea,
            l.start,
            l.uplift,
            l.rivers,
            l.creep,
            l.hand,
        ] {
            put_fix(out, f);
        }
        for z in &self.heights {
            put_fix(out, *z);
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
#[path = "../tests/analytic_river_land.rs"]
mod analytic_river_land_oracle;
