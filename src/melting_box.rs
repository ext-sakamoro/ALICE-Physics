//! A box that melts and freezes as a resident of a [`crate::PhysicsWorld`]: cells that hold
//! heat, walls that are closed or held at a temperature, a hand that puts heat in, a clock of
//! its own that takes any frame time, and the surface of what is still solid.
//!
//! # MODEL: heat conduction with a latent heat, one number a cell
//!
//! - **方程式 (equations)**: `∂H/∂t = ∇·(k ∇T)` for the heat `H` by volume. `T − T_m = H / c_s`
//!   for `H < 0` (solid), `0` for `0 ≤ H ≤ L` (melting), `(H − L) / c_l` for `H > L` (liquid).
//!   Cells `h` wide, explicit steps of `h² / (10 a)`, `a` the larger of `k_s / c_s` and
//!   `k_l / c_l`; a held wall lies half a cell from the centre of the cell next to it.
//! - **単位 (units)**: metres, seconds, kelvins or degrees, joules. Inside, heat is counted in
//!   parts of the latent heat of a cell. `pace` says how many seconds of the box pass in a
//!   second of the world.
//! - **保存則 (conservation)**: what flows through a face is taken from one cell and given to the
//!   other, so the heat of all cells is the heat at the start, plus what the walls and the hand
//!   gave, to the last bit.
//! - **適用範囲 (range)**: [`MeltingBoxError`] lists the limits. No cell gets warmer than the
//!   warmest or colder than the coldest of the start, the walls and the hand, but for units of
//!   2⁻⁶⁴ of rounding in each step.
//! - **近似 (approximations)**: the melt stays where it is: no flow, no convection, no boiling,
//!   and the same density for solid and liquid. A cell that melts is at the melting point as a
//!   whole, so temperatures go in steps while the front crosses a cell. Against the exact front
//!   the largest error was 24 % of the melt's range of temperatures with the front 1 cell deep,
//!   10 % at 4 and 5 % at 8.
//! - **検証 (validation)**: `tests/analytic_melting_box.rs`.
//! - **段 (tiers)**: L0 only.
//!
//! # The surface
//!
//! [`MeltingBoxParticipant::surface`] draws it where a cell is half solid. No step reads it, so
//! asking for it changes nothing. In a float model of melting cubes and balls the volume inside
//! it was off by up to about 6 % of the solid at the start when that was 8 cells across, and
//! about 4 % at 12. A solid under half in every cell has no surface, though
//! [`MeltingBoxParticipant::solid`] still shows it: the last bit of ice vanishes at once.
//!
//! # What it does not do
//!
//! It pushes no body, no body rests on it, and nothing floats in it.
//!
//! # Determinism
//!
//! Every step has the same length, so the heat after `n` steps does not depend on how the
//! frames were cut. Products round to the nearest number and sums are exact, so in a cube with
//! six walls alike turned or mirrored starts give turned or mirrored cells, bit for bit.

use crate::collision_mesh_gen::{generate_collision_mesh, CollisionMesh, CollisionMeshConfig};
use crate::math::{Fix128, Vec3Fix};
use crate::math_util::{held, share_held};
use crate::vehicle::Fnv;
use crate::world_participant::{
    ObservationSink, Participant, ParticipantFault, ParticipantKind, StateError, StepRule,
    SubstepCtx,
};

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

/// Snapshot tag of [`MeltingBoxParticipant`]: the ASCII code `MELT`, big endian.
pub const MELTING_BOX_PARTICIPANT_KIND: ParticipantKind =
    ParticipantKind::new(u32::from_be_bytes(*b"MELT"));

/// Observation channel of [`MeltingBoxParticipant`]: steps taken since it was built.
pub const MELTING_BOX_OBS_STEPS: u32 = 0;
/// Observation channel of [`MeltingBoxParticipant`]: time owed, in seconds of the box.
pub const MELTING_BOX_OBS_OWED: u32 = 1;
/// Observation channel of [`MeltingBoxParticipant`]: volume of the solid (m³).
pub const MELTING_BOX_OBS_SOLID: u32 = 2;

/// The fewest cells along an axis, and the fewest a solid at the start may span.
pub const MELTING_BOX_MIN_CELLS: usize = 8;
/// The most cells along an axis.
pub const MELTING_BOX_MAX_CELLS: usize = 24;
/// The most a temperature may lie from the melting point.
pub const MELTING_BOX_MAX_TEMPERATURE: i64 = 1000;
/// The most seconds of the box in a second of the world.
pub const MELTING_BOX_MAX_PACE: i64 = 100_000;
/// The most steps one world step may take.
pub const MELTING_BOX_MAX_STEPS: i64 = 1 << 16;

/// Steps of `h² / (STEP_PART a)`: with 10, a cell in a corner of three held walls keeps a tenth
/// of its own temperature in a step, so every new temperature is a mean of old ones.
const STEP_PART: i64 = 10;
/// The melting point lies this near to 0 at most.
const MAX_MELTING_POINT: i64 = 10_000;
/// Places and radii of the hand lie within this (m).
const MAX_PLACE: i64 = 1 << 20;
/// The hand's ledger stays within this (J).
const MAX_HAND: i64 = 1 << 61;
/// The most the hand's ledger holds, in cells' latent heat: 2⁶². What is added at once is far
/// smaller, so no sum leaves the number range. The walls' ledger is the heat of the cells less
/// the start and the hand's: with this limit it cannot leave the range either
const MAX_LEDGER: Fix128 = Fix128::from_raw(1 << 62, 0);
/// How far a payload's heat may pass the limits of the entrance, in parts of the latent heat:
/// rounding can lift a cell past its neighbours by 12 units of 2⁻⁶⁴ a step.
const ROUNDING: Fix128 = Fix128::from_raw(0, 1 << 40);

/// Payload layout version written by [`MeltingBoxParticipant`].
const STATE_VERSION: u32 = 1;
/// Bytes before the cells: version, digest, steps, owed time, heat at the start, from the walls
/// and from the hand.
const STATE_HEAD: usize = 4 + 8 + 8 + 4 * 16;

/// Why a [`MeltingBoxParticipant`] was not built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeltingBoxError {
    /// An axis with fewer than [`MELTING_BOX_MIN_CELLS`] or more than [`MELTING_BOX_MAX_CELLS`]
    /// cells.
    Cells,
    /// A cell narrower than 0.1 mm or wider than 1 m.
    Size,
    /// A conductivity outside 0.01 to 1000 W/(m K), a heat capacity outside 10⁵ to
    /// 10⁷ J/(m³ K) or a latent heat outside 10⁶ to 10¹⁰ J/m³.
    Material,
    /// A melting point more than 10,000 from 0, or a temperature more than
    /// [`MELTING_BOX_MAX_TEMPERATURE`] from it, of a wall or a cell.
    Temperature,
    /// A pace below 0 or above [`MELTING_BOX_MAX_PACE`].
    Pace,
    /// Not one temperature for each cell.
    Count,
    /// The solid at the start spans fewer than [`MELTING_BOX_MIN_CELLS`] cells along an axis, so
    /// its surface would be drawn too coarsely. A box without solid is taken.
    Small,
}

impl core::fmt::Display for MeltingBoxError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Cells => write!(
                f,
                "each axis must have {MELTING_BOX_MIN_CELLS} to {MELTING_BOX_MAX_CELLS} cells"
            ),
            Self::Size => write!(f, "a cell must be 0.0001 to 1 m wide"),
            Self::Material => write!(
                f,
                "conductivities must be 0.01 to 1000 W/(m K), heat capacities 1e5 to 1e7 J/(m^3 K), the latent heat 1e6 to 1e10 J/m^3"
            ),
            Self::Temperature => write!(
                f,
                "temperatures must lie within {MELTING_BOX_MAX_TEMPERATURE} of the melting point, and that within {MAX_MELTING_POINT} of 0"
            ),
            Self::Pace => write!(f, "the pace must be 0 to {MELTING_BOX_MAX_PACE}"),
            Self::Count => write!(f, "each cell needs one temperature"),
            Self::Small => write!(
                f,
                "the solid at the start must span at least {MELTING_BOX_MIN_CELLS} cells along each axis"
            ),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for MeltingBoxError {}

/// Why the box was not warmed. It is then as it was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeltWarmError {
    /// No cell has its centre in the ball.
    Miss,
    /// A cell would be more than [`MELTING_BOX_MAX_TEMPERATURE`] from the melting point.
    Limit,
    /// A place or a radius beyond 2²⁰ m, or more heat from the hand in all than 2⁶¹ J.
    Range,
}

impl MeltWarmError {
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

impl core::fmt::Display for MeltWarmError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Miss => write!(f, "no cell has its centre in the ball"),
            Self::Limit => write!(
                f,
                "a cell would be more than {MELTING_BOX_MAX_TEMPERATURE} from the melting point"
            ),
            Self::Range => write!(f, "a number is too large to hold"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for MeltWarmError {}

/// How a solid or a liquid takes and conducts heat.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeatProperties {
    /// Conductivity `k` (W/(m K))
    pub conductivity: Fix128,
    /// Heat capacity by volume `c` (J/(m³ K))
    pub capacity: Fix128,
}

/// A box and its heat at the start.
///
/// Ice has a conductivity of 2.2 and a capacity of 1.93 × 10⁶, water 0.6 and 4.19 × 10⁶, with
/// 3.06 × 10⁸ J/m³ between them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeltingBoxConfig {
    /// Cells along x, y and z
    pub cells: [usize; 3],
    /// Width of a cell (m)
    pub cell: Fix128,
    /// The solid
    pub solid: HeatProperties,
    /// The liquid
    pub liquid: HeatProperties,
    /// Latent heat by volume `L` (J/m³)
    pub latent_heat: Fix128,
    /// The melting point, on the scale of all temperatures here
    pub melting_point: Fix128,
    /// Seconds of the box in a second of the world
    pub pace: Fix128,
    /// The temperature a wall is held at, `None` for a closed one: low and high x, low and high
    /// y, low and high z
    pub walls: [Option<Fix128>; 6],
    /// Temperature of each cell, x running fastest, then y. One at the melting point is solid.
    pub temperatures: Vec<Fix128>,
}

/// A melting box that lives in a [`crate::PhysicsWorld`]. See the module documentation.
///
/// Heat is counted in parts of the latent heat of a cell: below 0 a cell is solid, from 0 to 1
/// it melts, above 1 it is liquid.
#[derive(Clone, Debug)]
pub struct MeltingBoxParticipant {
    /// The box without its temperatures
    config: MeltingBoxConfig,
    digest: u64,
    /// Length of a step (s of the box)
    step: Fix128,
    law: Law,
    /// Latent heat of a cell (J)
    joules: Fix128,
    /// Heat of each cell
    heat: Vec<Fix128>,
    owed: Fix128,
    steps: u64,
    /// Heat of all cells at the start
    start: Fix128,
    from_walls: Fix128,
    from_hand: Fix128,
}

/// What flows, in numbers without a unit.
#[derive(Clone, Copy, Debug)]
struct Law {
    /// `a_s dt / h²`
    solid: Fix128,
    /// `a_l dt / h²`
    liquid: Fix128,
    /// Potential of each held wall
    walls: [Option<Fix128>; 6],
    /// Least and most heat a cell may be given
    limits: [Fix128; 2],
}

impl Law {
    /// What drives the heat out of a cell in a step: 0 while it melts.
    fn potential(&self, heat: Fix128) -> Fix128 {
        if heat.is_negative() {
            heat * self.solid
        } else if heat > Fix128::ONE {
            (heat - Fix128::ONE) * self.liquid
        } else {
            Fix128::ZERO
        }
    }
}

impl MeltingBoxParticipant {
    /// The box of `config`, with no time owed.
    ///
    /// # Errors
    ///
    /// [`MeltingBoxError`] for the first limit that is broken.
    pub fn new(config: &MeltingBoxConfig) -> Result<Self, MeltingBoxError> {
        let int = Fix128::from_int;
        let axis = MELTING_BOX_MIN_CELLS..=MELTING_BOX_MAX_CELLS;
        if !config.cells.iter().all(|n| axis.contains(n)) {
            return Err(MeltingBoxError::Cells);
        }
        let h = config.cell;
        if !(Fix128::from_ratio(1, 10_000)..=Fix128::ONE).contains(&h) {
            return Err(MeltingBoxError::Size);
        }
        let (s, l, latent) = (config.solid, config.liquid, config.latent_heat);
        let conducts = Fix128::from_ratio(1, 100)..=int(1000);
        let holds = int(100_000)..=int(10_000_000);
        if ![s, l]
            .iter()
            .all(|m| conducts.contains(&m.conductivity) && holds.contains(&m.capacity))
            || !(int(1_000_000)..=int(10_000_000_000)).contains(&latent)
        {
            return Err(MeltingBoxError::Material);
        }
        let point = config.melting_point;
        if !(int(-MAX_MELTING_POINT)..=int(MAX_MELTING_POINT)).contains(&point) {
            return Err(MeltingBoxError::Temperature);
        }
        if !(Fix128::ZERO..=int(MELTING_BOX_MAX_PACE)).contains(&config.pace) {
            return Err(MeltingBoxError::Pace);
        }
        if config.temperatures.len() != config.cells.iter().product::<usize>() {
            return Err(MeltingBoxError::Count);
        }
        // the heat of a cell so far above the melting point, products at most 10¹⁰
        let most = int(MELTING_BOX_MAX_TEMPERATURE);
        let above = |t: Fix128| {
            if t > Fix128::ZERO {
                Fix128::ONE + t * l.capacity / latent
            } else {
                t * s.capacity / latent
            }
        };
        let heat_at = |t: Fix128| {
            // a decimal exactly at the limit is not refused for its rounding
            held(t.checked_add(-point)?, most).map(above)
        };
        let wrong = MeltingBoxError::Temperature;
        let heat = config
            .temperatures
            .iter()
            .map(|t| heat_at(*t))
            .collect::<Option<Vec<Fix128>>>()
            .ok_or(wrong)?;
        if spans_too_little(&heat, config.cells) {
            return Err(MeltingBoxError::Small);
        }
        // a_s : a_l = k_s c_l : k_l c_s, products at most 10¹⁰
        let (fast_s, fast_l) = (s.conductivity * l.capacity, l.conductivity * s.capacity);
        let ten = int(STEP_PART);
        let whole = Fix128::ONE / ten;
        let (solid, liquid, faster) = if fast_s >= fast_l {
            (whole, fast_l / fast_s / ten, s)
        } else {
            (fast_s / fast_l / ten, whole, l)
        };
        let mut law = Law {
            solid,
            liquid,
            walls: [None; 6],
            limits: [above(-most), above(most)],
        };
        let mut walls = [None; 6];
        for (wall, held) in walls.iter_mut().zip(config.walls) {
            if let Some(t) = held {
                *wall = Some(law.potential(heat_at(t).ok_or(wrong)?));
            }
        }
        law.walls = walls;
        let mut made = Self {
            config: MeltingBoxConfig {
                temperatures: Vec::new(),
                ..config.clone()
            },
            digest: 0,
            step: h * h * faster.capacity / (ten * faster.conductivity),
            law,
            // in this order nothing small is multiplied by something small
            joules: h * latent * h * h,
            start: sum(&heat),
            heat,
            owed: Fix128::ZERO,
            steps: 0,
            from_walls: Fix128::ZERO,
            from_hand: Fix128::ZERO,
        };
        made.digest = made.digest_of();
        Ok(made)
    }

    /// Spread `heat` (J), taken out if negative, evenly over the cells whose centre lies within
    /// `radius` of `centre`, both in metres from the low corner of the box. What the cells got,
    /// the rounded share times their number, goes into [`Self::heat_from_hand`].
    /// Where a cell would end exactly at a limit, the share of all is less by its rounding, so that
    /// none passes it.
    ///
    /// # Errors
    ///
    /// [`MeltWarmError`]; the box is then as it was.
    pub fn warm(
        &mut self,
        centre: Vec3Fix,
        radius: Fix128,
        heat: Fix128,
    ) -> Result<(), MeltWarmError> {
        let far = Fix128::from_int(MAX_PLACE);
        if ![centre.x, centre.y, centre.z, radius]
            .iter()
            .all(|x| (-far..=far).contains(x))
        {
            return Err(MeltWarmError::Range);
        }
        if radius.is_negative() {
            return Err(MeltWarmError::Miss);
        }
        let reach = radius * radius;
        let middle = |c: usize| self.config.cell * Fix128::from_ratio(2 * c as i64 + 1, 2);
        let hit: Vec<usize> = each_cell(self.config.cells)
            .enumerate()
            .filter(|(_, [x, y, z])| {
                let d = Vec3Fix::new(middle(*x), middle(*y), middle(*z)) - centre;
                d.length_squared() <= reach
            })
            .map(|(i, _)| i)
            .collect();
        if hit.is_empty() {
            return Err(MeltWarmError::Miss);
        }
        let count = Fix128::from_int(hit.len() as i64);
        let share = heat / self.joules / count;
        let share = share_held(hit.iter().map(|i| self.heat[*i]), share, self.law.limits)
            .ok_or(MeltWarmError::Limit)?;
        let mut warmed = self.heat.clone();
        for i in hit {
            warmed[i] = warmed[i] + share;
        }
        // a share that fits a cell is at most some 10⁴, and there are at most 24³ of them
        let from_hand = self.from_hand + share * count;
        if !self.hand_fits(from_hand) {
            return Err(MeltWarmError::Range);
        }
        self.heat = warmed;
        self.from_hand = from_hand;
        Ok(())
    }

    /// Cells along x, y and z.
    #[must_use]
    pub const fn cells(&self) -> [usize; 3] {
        self.config.cells
    }

    /// Seconds of the box in a second of the world.
    #[must_use]
    pub const fn pace(&self) -> Fix128 {
        self.config.pace
    }

    /// The temperature each wall is held at, `None` for a closed one, in the order of
    /// [`MeltingBoxConfig::walls`].
    #[must_use]
    pub const fn walls(&self) -> [Option<Fix128>; 6] {
        self.config.walls
    }

    /// Width of a cell (m).
    #[must_use]
    pub const fn cell(&self) -> Fix128 {
        self.config.cell
    }

    /// The part of each cell that is solid, 0 to 1, x running fastest, then y.
    #[must_use]
    pub fn solid(&self) -> Vec<Fix128> {
        self.heat.iter().map(|h| solid_part(*h)).collect()
    }

    /// Volume of the solid (m³), the sum of the solid parts.
    #[must_use]
    pub fn solid_volume(&self) -> Fix128 {
        let h = self.config.cell;
        sum(&self.solid()) * h * h * h
    }

    /// Temperature of each cell, x running fastest, then y. A cell that melts is at the melting
    /// point as a whole, see the module documentation.
    #[must_use]
    pub fn temperatures(&self) -> Vec<Fix128> {
        let c = &self.config;
        let of = |h: &Fix128| {
            let above = if h.is_negative() {
                *h * c.latent_heat / c.solid.capacity
            } else if *h > Fix128::ONE {
                (*h - Fix128::ONE) * c.latent_heat / c.liquid.capacity
            } else {
                Fix128::ZERO
            };
            c.melting_point + above
        };
        self.heat.iter().map(of).collect()
    }

    /// The surface where a cell is half solid, in metres from the low corner of the box: closed,
    /// with its triangles turned outward, and empty when no cell is half solid. It is drawn
    /// between the centres of the cells and a layer around the box that is not solid. It is no
    /// state: the box does not change.
    #[must_use]
    pub fn surface(&self) -> CollisionMesh {
        let [nx, ny, nz] = self.config.cells;
        let solid = self.solid();
        let half = Fix128::ONE.half();
        // In cells: the centres are whole numbers, the layer lies at -1 and past the last cell.
        // The generator takes the same number of cubes along each axis.
        let cubes = nx.max(ny).max(nz) + 1;
        let at = |p: Vec3Fix| {
            let inside = |x: Fix128, n: usize| usize::try_from(x.hi).ok().filter(|i| *i < n);
            match (inside(p.x, nx), inside(p.y, ny), inside(p.z, nz)) {
                (Some(x), Some(y), Some(z)) => half - solid[(z * ny + y) * nx + x],
                _ => half,
            }
        };
        let low = Fix128::from_int(-1);
        let high = Fix128::from_int(cubes as i64 - 1);
        let mut mesh = generate_collision_mesh(
            at,
            &CollisionMeshConfig {
                resolution: cubes,
                bounds_min: Vec3Fix::new(low, low, low),
                bounds_max: Vec3Fix::new(high, high, high),
            },
        );
        let place = |x: Fix128| (x + half) * self.config.cell;
        for v in &mut mesh.vertices {
            *v = Vec3Fix::new(place(v.x), place(v.y), place(v.z));
        }
        mesh
    }

    /// Steps taken since it was built.
    #[must_use]
    pub const fn steps(&self) -> u64 {
        self.steps
    }

    /// The length of a step in seconds of the box, the same for all.
    #[must_use]
    pub const fn step_length(&self) -> Fix128 {
        self.step
    }

    /// The box's own clock (s): the lengths of all steps.
    #[must_use]
    pub fn time(&self) -> Fix128 {
        self.step * Fix128::from_int(self.steps as i64)
    }

    /// Time owed, in seconds of the box, less than a step.
    #[must_use]
    pub const fn owed(&self) -> Fix128 {
        self.owed
    }

    /// The steps a world step of `dt` takes, `None` for more than [`MELTING_BOX_MAX_STEPS`].
    #[must_use]
    pub fn steps_due(&self, dt: Fix128) -> Option<u64> {
        self.due(dt).map(|(steps, _)| steps)
    }

    /// The heat (J) that the walls gave since the start, less what they took.
    #[must_use]
    pub fn heat_from_walls(&self) -> Fix128 {
        self.from_walls * self.joules
    }

    /// The heat (J) that [`Self::warm`] put in since the start, less what it took out.
    #[must_use]
    pub fn heat_from_hand(&self) -> Fix128 {
        self.from_hand * self.joules
    }

    /// The steps due and all the time owed before them.
    fn due(&self, dt: Fix128) -> Option<(u64, Fix128)> {
        let owed = self.owed.checked_add(dt.checked_mul(self.config.pace)?)?;
        // the quotient is cut off, never rounded up: its whole part is the number of steps
        let due = (owed / self.step).hi;
        let steps = u64::try_from(due)
            .ok()
            .filter(|_| due <= MELTING_BOX_MAX_STEPS)?;
        Some((steps, owed))
    }

    /// One step: every flow from the heat before it.
    fn advance(&mut self) {
        let law = self.law;
        let p: Vec<Fix128> = self.heat.iter().map(|h| law.potential(*h)).collect();
        let n = self.config.cells;
        let along = [1, n[0], n[0] * n[1]];
        for (i, at) in each_cell(n).enumerate() {
            for (k, ((place, count), stride)) in at.iter().zip(n).zip(along).enumerate() {
                if place + 1 < count {
                    let j = i + stride;
                    let flow = p[i] - p[j];
                    self.heat[i] = self.heat[i] - flow;
                    self.heat[j] = self.heat[j] + flow;
                }
                for (side, last) in [(0, 0), (1, count - 1)] {
                    if *place != last {
                        continue;
                    }
                    if let Some(wall) = law.walls[2 * k + side] {
                        // half a cell away: twice the slope
                        let flow = (wall - p[i]).double();
                        self.heat[i] = self.heat[i] + flow;
                        self.from_walls = self.from_walls + flow;
                    }
                }
            }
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

    fn digest_of(&self) -> u64 {
        let mut h = Fnv::new();
        let c = &self.config;
        for n in c.cells {
            h.word(n as u64);
        }
        for f in [
            c.cell,
            c.solid.conductivity,
            c.solid.capacity,
            c.liquid.conductivity,
            c.liquid.capacity,
            c.latent_heat,
            c.melting_point,
            c.pace,
        ] {
            h.fix(f);
        }
        for wall in c.walls {
            h.word(u64::from(wall.is_some()));
            h.fix(wall.unwrap_or(Fix128::ZERO));
        }
        h.word(STEP_PART as u64);
        h.0
    }

    /// The payload as the box it describes, or why it describes none.
    fn restored(&self, bytes: &[u8]) -> Result<Self, StateError> {
        let expected = STATE_HEAD + 16 * self.heat.len();
        if bytes.len() != expected {
            return Err(StateError::Length {
                expected,
                found: bytes.len(),
            });
        }
        let steps = u64_at(bytes, 12);
        let [owed, start, from_walls, from_hand] = [20, 36, 52, 68].map(|at| fix_at(bytes, at));
        let time = i64::try_from(steps)
            .ok()
            .and_then(|k| self.step.checked_mul(Fix128::from_int(k)));
        let heat: Vec<Fix128> = bytes[STATE_HEAD..]
            .chunks_exact(16)
            .map(|b| fix_at(b, 0))
            .collect();
        let [least, most] = self.law.limits;
        let allowed = least - ROUNDING..=most + ROUNDING;
        let ledgers = start
            .checked_add(from_walls)
            .and_then(|h| h.checked_add(from_hand));
        let count = Fix128::from_int(heat.len() as i64);
        if u32_at(bytes, 0) != STATE_VERSION
            || u64_at(bytes, 4) != self.digest
            || time.is_none()
            || owed.is_negative()
            || owed >= self.step
            || !heat.iter().all(|h| allowed.contains(h))
            || !(least * count..=most * count).contains(&start)
            || !self.hand_fits(from_hand)
            || ledgers != Some(sum(&heat))
        {
            return Err(StateError::InvalidValue);
        }
        Ok(Self {
            heat,
            owed,
            steps,
            start,
            from_walls,
            from_hand,
            ..self.clone()
        })
    }
}

/// The places of all cells, x running fastest, then y.
fn each_cell([nx, ny, nz]: [usize; 3]) -> impl Iterator<Item = [usize; 3]> {
    (0..nz).flat_map(move |z| (0..ny).flat_map(move |y| (0..nx).map(move |x| [x, y, z])))
}

/// The part of a cell with this heat that is solid.
fn solid_part(heat: Fix128) -> Fix128 {
    if heat.is_negative() {
        Fix128::ONE
    } else if heat > Fix128::ONE {
        Fix128::ZERO
    } else {
        Fix128::ONE - heat
    }
}

/// Whether there is solid, but over fewer than [`MELTING_BOX_MIN_CELLS`] cells along an axis.
fn spans_too_little(heat: &[Fix128], cells: [usize; 3]) -> bool {
    let (mut low, mut high) = ([usize::MAX; 3], [0; 3]);
    for (at, h) in each_cell(cells).zip(heat) {
        if *h <= Fix128::ZERO {
            for ((low, high), place) in low.iter_mut().zip(&mut high).zip(at) {
                *low = place.min(*low);
                *high = (place + 1).max(*high);
            }
        }
    }
    // without solid every `high` is 0
    low.iter()
        .zip(high)
        .any(|(low, high)| high > 0 && high - low < MELTING_BOX_MIN_CELLS)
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

impl Participant for MeltingBoxParticipant {
    fn kind(&self) -> ParticipantKind {
        MELTING_BOX_PARTICIPANT_KIND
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
        out.push(MELTING_BOX_OBS_STEPS, Fix128::from_int(self.steps as i64));
        out.push(MELTING_BOX_OBS_OWED, self.owed);
        out.push(MELTING_BOX_OBS_SOLID, self.solid_volume());
    }

    fn write_state(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.digest.to_le_bytes());
        out.extend_from_slice(&self.steps.to_le_bytes());
        for f in [self.owed, self.start, self.from_walls, self.from_hand] {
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
#[path = "../tests/analytic_melting_box.rs"]
mod analytic_melting_box_oracle;
