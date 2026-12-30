//! A tube of gas as a resident of a [`crate::PhysicsWorld`]: shocks, expansion fans and heat
//! pulses on [`EulerFv1d`], with a clock that takes any frame time, a second try for the steps
//! the fine scheme cannot take, and a gas that stops alone when nothing can.
//!
//! # MODEL: the one-dimensional Euler equations on equal cells
//!
//! - **方程式 (equations)**: `∂U/∂t + ∂F(U)/∂x = 0` with `U = (ρ, ρu, E)` and the ideal gas
//!   `p = (γ − 1)(E − ρu²/2)`; the fluxes are those of [`crate::euler_fv`]. A gas step takes
//!   van Leer slopes, HLLC fluxes and two stages (SSP-RK2) over
//!   `τ = Δx / (2 max |S|)`, `S` being the wave speeds at the faces between the cell values,
//!   both ends included. When a cell of the result, or of the first stage, breaks a limit
//!   ([`GasStop`]) or a number leaves the range, the whole step is taken again from the same
//!   start in one first-order stage of the same `τ`. The waves from the two faces of a cell
//!   do not meet in `τ`, and then that stage keeps density and pressure positive up to
//!   rounding (Batten, Clarke, Lambert and Causon, SIAM J. Sci. Comput. 18 (1997) 1553).
//!   A world step of width `h` adds `h` to the time owed; whole gas steps are taken as long
//!   as they fit into it, and the rest stays owed.
//! - **単位 (units)**: density and pressure in those of a rest state `(ρ₀, p₀)`, speeds in
//!   `√(p₀/ρ₀)`; `speed` says how many metres a second one such unit is in the world.
//!   Ratios are those of the gas; the clock is not, unless `speed` is that of a real gas.
//! - **保存則 (conservation)**: every flux is taken from one cell and given to the next as the
//!   same number, in both tries. Between closed ends the mass, and the energy less the heat
//!   that was put in ([`GasTubeParticipant::heat_added`]), stay the same bit for bit.
//! - **適用範囲 (range)**: [`GasTubeError`] lists the limits at the start. Every product,
//!   quotient and sum of a step is checked, so no wrapped number is ever stored. An open end
//!   continues the gas beyond it as it is in the last cell: waves leave, and gas flows in when
//!   the last cell moves inwards. An open tube can run empty by itself: at `γ = 3` two halves
//!   of 8 cells each at density and pressure 1 that part at a speed of 3 each reach the lowest
//!   pressure after about 180 gas steps, and the gas stops.
//! - **近似 (approximations)**: no viscosity, no heat conduction, one gas, one dimension and
//!   one cross-section. A shock is spread over two or three cells. The step from the fine to
//!   the first-order scheme spreads the waves of that one step further.
//! - **検証 (validation)**: `tests/analytic_gas_tube_participant.rs`.
//! - **段 (tiers)**: L0 only.
//!
//! # What it does not do
//!
//! It pushes no body and no body pushes it. Because nothing depends on it, a gas that cannot
//! go on raises no fault in the world: it stops with its last valid cells, and
//! [`GasTubeParticipant::stopped`] says why.
//!
//! # Determinism
//!
//! The length of a gas step comes from the cells alone, so the cells after `n` steps do not
//! depend on how the frames were cut. With heat pulses that holds for pulses at the same step
//! counts. Faces and cells are walked from left to right and the first refusal gives the name.

use crate::euler_fv::{
    Arith, Boundary, Conserved, EulerConfig, EulerFv1d, Fan, Flow, Limiter, Primitive,
    Reconstruction, RiemannSolver,
};
use crate::math::Fix128;
use crate::math_util::past;
use crate::vehicle::Fnv;
use crate::world_participant::{
    ObservationSink, Participant, ParticipantFault, ParticipantKind, StateError, StepRule,
    SubstepCtx,
};
use core::ops::{Add, Div, Mul, Neg, Sub};

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

/// Snapshot tag of [`GasTubeParticipant`]: the ASCII code `GASX`, big endian.
pub const GAS_TUBE_PARTICIPANT_KIND: ParticipantKind =
    ParticipantKind::new(u32::from_be_bytes(*b"GASX"));

/// Observation channel of [`GasTubeParticipant`]: gas steps taken since it was built.
pub const GAS_TUBE_OBS_STEPS: u32 = 0;
/// Observation channel of [`GasTubeParticipant`]: time owed (s).
pub const GAS_TUBE_OBS_OWED: u32 = 1;
/// Observation channel of [`GasTubeParticipant`]: steps taken in the second try.
pub const GAS_TUBE_OBS_SECOND_TRIES: u32 = 2;
/// Observation channel of [`GasTubeParticipant`]: 0 while it runs, else [`GasStop::code`].
pub const GAS_TUBE_OBS_STOPPED: u32 = 3;

/// The fewest cells of a tube.
pub const GAS_TUBE_MIN_CELLS: usize = 4;
/// The most cells of a tube. The time of a gas step was measured up to 512 cells
/// (`examples/gas_tube_step_time.rs`), not beyond.
pub const GAS_TUBE_MAX_CELLS: usize = 4096;
/// Density and pressure at the start lie between the inverse of this number and it.
pub const GAS_TUBE_MAX_START: i64 = 64;
/// The largest speed at the start, either way.
pub const GAS_TUBE_MAX_START_SPEED: i64 = 8;
/// The largest energy of one heat pulse.
pub const GAS_TUBE_MAX_PULSE: i64 = 1 << 20;
/// A heat pulse may lift the pressure of its cell to this many times the lowest in the tube.
pub const GAS_TUBE_MAX_PULSE_RISE: i64 = 1024;
/// The largest sum of the cells' energies. With it a cell's energy flux stays below `2^60.1`.
pub const GAS_TUBE_MAX_ENERGY: i64 = 1 << 32;

/// The lowest density a gas goes on with, `2⁻²⁰`.
const MIN_DENSITY: Fix128 = Fix128::from_raw(0, 1 << 44);
/// The lowest pressure a gas goes on with, `2⁻⁴⁰`: far below it the sound speed rounds to 0.
const MIN_PRESSURE: Fix128 = Fix128::from_raw(0, 1 << 24);
/// The lowest density a heat pulse takes, `2⁻⁶`.
const MIN_PULSE_DENSITY: Fix128 = Fix128::from_raw(0, 1 << 58);
/// The shortest time that a unit of speed may take for a cell, `2⁻²⁰` s.
const MIN_CELL_TIME: Fix128 = Fix128::from_raw(0, 1 << 44);
/// The most gas steps a payload may owe.
const MAX_STEPS_OWED: i64 = 1 << 16;

/// Payload layout version written by [`GasTubeParticipant`].
const STATE_VERSION: u32 = 1;
/// Bytes before the cells: version, digest, steps, second tries, time, owed time, heat, stop.
const STATE_HEAD: usize = 4 + 8 + 8 + 8 + 16 + 16 + 16 + 4;
/// Bytes of a cell.
const STATE_CELL: usize = 3 * 16;

/// Why a gas stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GasStop {
    /// A cell would be thinner than `2⁻²⁰`.
    TooThin,
    /// The pressure of a cell would be below `2⁻⁴⁰`.
    TooCold,
    /// The energies would sum to more than [`GAS_TUBE_MAX_ENERGY`].
    TooMuchEnergy,
    /// A number of the step leaves the number range. Known only from states no start within the
    /// limits is known to reach: cells far denser than [`GAS_TUBE_MAX_START`] that run together.
    OutOfRange,
}

impl GasStop {
    /// Every reason, in the order of [`Self::code`].
    pub const ALL: [Self; 4] = [
        Self::TooThin,
        Self::TooCold,
        Self::TooMuchEnergy,
        Self::OutOfRange,
    ];

    /// The word for the reason, as the WebAssembly package hands it out: plain lower case, since a
    /// package without the engine's names in it overwrites text spelled like them.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::TooThin => "thin",
            Self::TooCold => "cold",
            Self::TooMuchEnergy => "full",
            Self::OutOfRange => "range",
        }
    }

    /// 1 to 4 in the order of the variants.
    #[must_use]
    pub fn code(self) -> u32 {
        match self {
            Self::TooThin => 1,
            Self::TooCold => 2,
            Self::TooMuchEnergy => 3,
            Self::OutOfRange => 4,
        }
    }

    fn of_code(code: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.code() == code)
    }
}

impl core::fmt::Display for GasStop {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::TooThin => "the gas is too thin in a cell",
            Self::TooCold => "the pressure is too low in a cell",
            Self::TooMuchEnergy => "the tube holds too much energy",
            Self::OutOfRange => "a number of the gas step leaves the number range",
        })
    }
}

/// Why a [`GasTubeParticipant`] was not built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GasTubeError {
    /// Fewer than [`GAS_TUBE_MIN_CELLS`] or more than [`GAS_TUBE_MAX_CELLS`] cells.
    Cells,
    /// `γ` outside 1.05 to 3.
    Gamma,
    /// A cell or a speed that is not positive, or `cell / speed` outside `2⁻²⁰` s to 1 s.
    CellTime,
    /// A density outside 1/64 to 64.
    Density {
        /// The first such cell
        cell: usize,
    },
    /// A speed past [`GAS_TUBE_MAX_START_SPEED`].
    Velocity {
        /// The first such cell
        cell: usize,
    },
    /// A pressure outside 1/64 to 64.
    Pressure {
        /// The first such cell
        cell: usize,
    },
}

impl core::fmt::Display for GasTubeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Cells => write!(
                f,
                "a gas tube has {GAS_TUBE_MIN_CELLS} to {GAS_TUBE_MAX_CELLS} cells"
            ),
            Self::Gamma => write!(f, "gamma must lie between 1.05 and 3"),
            Self::CellTime => write!(
                f,
                "cell and speed must be positive and cell / speed between 2^-20 s and 1 s"
            ),
            Self::Density { cell } => {
                write!(f, "the density of cell {cell} is not between 1/64 and 64")
            }
            Self::Velocity { cell } => write!(
                f,
                "the speed of cell {cell} is past {GAS_TUBE_MAX_START_SPEED}"
            ),
            Self::Pressure { cell } => {
                write!(f, "the pressure of cell {cell} is not between 1/64 and 64")
            }
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for GasTubeError {}

/// Why a heat pulse was not taken. The gas is then as it was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GasPulseError {
    /// The tube has no such cell.
    Cell,
    /// An energy that is not positive, or past [`GAS_TUBE_MAX_PULSE`].
    Energy,
    /// The cell is thinner than `2⁻⁶`: earlier pulses drove the gas out of it.
    TooThin,
    /// The cell's pressure would be more than [`GAS_TUBE_MAX_PULSE_RISE`] times the lowest one.
    TooStrong,
    /// The energies would sum to more than [`GAS_TUBE_MAX_ENERGY`].
    TooMuchEnergy,
    /// The next gas step would leave the number range.
    OutOfRange,
    /// The gas has stopped.
    Stopped(GasStop),
}

impl core::fmt::Display for GasPulseError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Cell => write!(f, "the tube has no such cell"),
            Self::Energy => write!(f, "the energy must be above 0 and at most 2^20"),
            Self::TooThin => write!(f, "the gas in the cell is too thin to heat"),
            Self::TooStrong => write!(
                f,
                "the pulse would lift the pressure past {GAS_TUBE_MAX_PULSE_RISE} times the lowest one"
            ),
            Self::TooMuchEnergy => write!(f, "the tube would hold too much energy"),
            Self::OutOfRange => write!(f, "the next gas step would leave the number range"),
            Self::Stopped(why) => write!(f, "the gas has stopped: {why}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for GasPulseError {}

/// A tube of gas and its state at the start.
#[derive(Clone, Debug)]
pub struct GasTubeConfig {
    /// Length of a cell (m)
    pub cell: Fix128,
    /// Metres a second that one unit of the gas's speed is in the world
    pub speed: Fix128,
    /// Ratio of the specific heats, 1.4 for air
    pub gamma: Fix128,
    /// Whether waves leave at the left end, else it is a wall
    pub open_left: bool,
    /// Whether waves leave at the right end, else it is a wall
    pub open_right: bool,
    /// The gas in each cell, from left to right
    pub gas: Vec<Primitive>,
}

/// A number, or nothing once a step on the way to it left the range of [`Fix128`]. Where there
/// is a number it has the bits of the plain arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
struct Checked(Option<Fix128>);

impl Checked {
    fn both(self, o: Self, f: impl Fn(Fix128, Fix128) -> Option<Fix128>) -> Self {
        Self(match (self.0, o.0) {
            (Some(a), Some(b)) => f(a, b),
            _ => None,
        })
    }
}

impl Add for Checked {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        self.both(o, Fix128::checked_add)
    }
}

impl Sub for Checked {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        self.both(o, Fix128::checked_sub)
    }
}

impl Mul for Checked {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        self.both(o, Fix128::checked_mul)
    }
}

impl Div for Checked {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        self.both(o, |a, b| {
            // `/` gives 0 for a divisor of 0 and stops at the ends of the range
            let q = a / b;
            let inside = q < Fix128::from_raw(i64::MAX, u64::MAX)
                && q > -Fix128::from_raw(i64::MAX, u64::MAX);
            (!b.is_zero() && inside).then_some(q)
        })
    }
}

impl Neg for Checked {
    type Output = Self;
    fn neg(self) -> Self {
        Self::of(Fix128::ZERO) - self
    }
}

impl Arith for Checked {
    fn of(x: Fix128) -> Self {
        Self(Some(x))
    }
    fn halved(self) -> Self {
        // the lowest number of all has no opposite, so `Fix128`'s own way would miss it
        Self(self.0.and_then(|x| {
            if x.is_negative() {
                Fix128::ZERO.checked_sub(x).map(|y| -y.half())
            } else {
                Some(x.half())
            }
        }))
    }
    fn root(self) -> Self {
        Self(self.0.map(Fix128::sqrt))
    }
    fn known(self) -> bool {
        self.0.is_some()
    }
}

/// The three numbers, or [`GasStop::OutOfRange`] when one of them left the range.
fn stored([rho, mom, energy]: [Checked; 3]) -> Result<Conserved, GasStop> {
    match (rho.0, mom.0, energy.0) {
        (Some(rho), Some(mom), Some(energy)) => Ok(Conserved { rho, mom, energy }),
        _ => Err(GasStop::OutOfRange),
    }
}

/// A tube of gas that lives in a [`crate::PhysicsWorld`]. See the module documentation.
#[derive(Clone, Debug)]
pub struct GasTubeParticipant {
    solver: EulerFv1d,
    digest: u64,
    /// The length of the next gas step (s), 0 once the gas has stopped
    next: Fix128,
    owed: Fix128,
    steps: u64,
    second_tries: u64,
    heat: Fix128,
    stop: Option<GasStop>,
    try_limit: u64,
}

impl GasTubeParticipant {
    /// The tube of `config`, with no time owed.
    ///
    /// # Errors
    ///
    /// [`GasTubeError`] for the first value outside its limits.
    pub fn new(config: &GasTubeConfig) -> Result<Self, GasTubeError> {
        let n = config.gas.len();
        if !(GAS_TUBE_MIN_CELLS..=GAS_TUBE_MAX_CELLS).contains(&n) {
            return Err(GasTubeError::Cells);
        }
        if !(Fix128::from_ratio(21, 20)..=Fix128::from_int(3)).contains(&config.gamma) {
            return Err(GasTubeError::Gamma);
        }
        if config.cell <= Fix128::ZERO || config.speed <= Fix128::ZERO {
            return Err(GasTubeError::CellTime);
        }
        let dx = config.cell / config.speed;
        if !(MIN_CELL_TIME..=Fix128::ONE).contains(&dx) {
            return Err(GasTubeError::CellTime);
        }
        let most = Fix128::from_int(GAS_TUBE_MAX_START);
        let usual = Fix128::from_ratio(1, GAS_TUBE_MAX_START)..=most;
        let fastest = Fix128::from_int(GAS_TUBE_MAX_START_SPEED);
        for (cell, w) in config.gas.iter().enumerate() {
            if !usual.contains(&w.rho) {
                return Err(GasTubeError::Density { cell });
            }
            if !(-fastest..=fastest).contains(&w.u) {
                return Err(GasTubeError::Velocity { cell });
            }
            if !usual.contains(&w.p) {
                return Err(GasTubeError::Pressure { cell });
            }
        }
        let end = |open| {
            if open {
                Boundary::Transmissive
            } else {
                Boundary::ReflectiveWall
            }
        };
        let mut scheme = EulerConfig::muscl(config.gamma, RiemannSolver::Hllc, Limiter::VanLeer);
        scheme.left = end(config.open_left);
        scheme.right = end(config.open_right);
        // what `EulerFv1d::new` refuses is refused above, under a name of its own
        let solver = EulerFv1d::new(scheme, dx, &config.gas).map_err(|_| GasTubeError::CellTime)?;
        let next = next_step(&solver, solver.cells()).map_err(|_| GasTubeError::CellTime)?;
        Ok(Self {
            digest: digest_of(&solver),
            solver,
            next,
            owed: Fix128::ZERO,
            steps: 0,
            second_tries: 0,
            heat: Fix128::ZERO,
            stop: None,
            try_limit: u64::MAX,
        })
    }

    /// Refuse a world step that needs more than `limit` gas steps, second tries counted as
    /// steps ([`ParticipantFault::OutOfRange`], the gas stays as it was).
    #[must_use]
    pub fn with_try_limit(mut self, limit: u64) -> Self {
        self.set_try_limit(limit);
        self
    }

    /// [`Self::with_try_limit`] for a tube that already lives in a world. The limit is not
    /// part of the state.
    pub fn set_try_limit(&mut self, limit: u64) {
        self.try_limit = limit;
    }

    /// Put `energy` into cell `cell` at once, in units of `p₀`; its density and its momentum
    /// stay. The next gas step is then shorter.
    ///
    /// # Errors
    ///
    /// [`GasPulseError`]; the gas is then as it was.
    pub fn heat(&mut self, cell: usize, energy: Fix128) -> Result<(), GasPulseError> {
        if let Some(why) = self.stop {
            return Err(GasPulseError::Stopped(why));
        }
        let mut cells = self.solver.cells().to_vec();
        let c = cells.get_mut(cell).ok_or(GasPulseError::Cell)?;
        if energy <= Fix128::ZERO || energy > Fix128::from_int(GAS_TUBE_MAX_PULSE) {
            return Err(GasPulseError::Energy);
        }
        if c.rho < MIN_PULSE_DENSITY {
            return Err(GasPulseError::TooThin);
        }
        // every sum here is far inside the range: a cell holds at most 2³²
        c.energy = c.energy + energy;
        let pressure = |c: &Conserved| self.flow(c).p;
        let lowest = self.solver.cells().iter().map(pressure).min();
        let most = lowest.map(|p| p * Fix128::from_int(GAS_TUBE_MAX_PULSE_RISE));
        if most.is_none_or(|most| past(pressure(&cells[cell]), most)) {
            return Err(GasPulseError::TooStrong);
        }
        if !energy_fits(&cells) {
            return Err(GasPulseError::TooMuchEnergy);
        }
        let heat = self.heat.checked_add(energy);
        let heat = heat.ok_or(GasPulseError::TooMuchEnergy)?;
        let next = next_step(&self.solver, &cells).map_err(|_| GasPulseError::OutOfRange)?;
        self.solver.replace(cells, self.solver.time());
        self.heat = heat;
        self.next = next;
        Ok(())
    }

    /// The gas in each cell, from left to right. A gas that has stopped keeps its last one.
    #[must_use]
    pub fn gas(&self) -> Vec<Primitive> {
        self.solver.primitives()
    }

    /// The conserved numbers of each cell, as they are stored.
    #[must_use]
    pub fn cells(&self) -> &[Conserved] {
        self.solver.cells()
    }

    /// Gas steps taken since it was built.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// How many of [`Self::steps`] were taken in the second try.
    #[must_use]
    pub fn second_tries(&self) -> u64 {
        self.second_tries
    }

    /// The gas's own clock (s): the lengths of all its steps. Once it has stopped, the time
    /// it stopped at.
    #[must_use]
    pub fn time(&self) -> Fix128 {
        self.solver.time()
    }

    /// Time owed to the world (s), less than a gas step after a world step.
    #[must_use]
    pub fn owed(&self) -> Fix128 {
        self.owed
    }

    /// The length of the next gas step (s), 0 once the gas has stopped.
    #[must_use]
    pub fn next_step(&self) -> Fix128 {
        self.next
    }

    /// The sum of all heat pulses.
    #[must_use]
    pub fn heat_added(&self) -> Fix128 {
        self.heat
    }

    /// Why the gas stopped, `None` while it runs.
    #[must_use]
    pub fn stopped(&self) -> Option<GasStop> {
        self.stop
    }

    fn flow(&self, c: &Conserved) -> Flow<Fix128> {
        Flow::of_cell(self.solver.config().gamma - Fix128::ONE, c)
    }

    /// The gas stops with the cells it has. It owes nothing any more: its steps would
    /// otherwise pile up in a clock that no longer runs.
    fn halt(&mut self, why: GasStop) {
        self.stop = Some(why);
        self.owed = Fix128::ZERO;
        self.next = Fix128::ZERO;
    }

    /// One gas step, or the stop. `true` when it needed the second try.
    fn advance(&mut self) -> bool {
        let dt = self.next;
        let fine = attempt(&self.solver, dt, self.solver.config().reconstruction);
        let second = fine.is_err();
        let taken = fine.or_else(|_| attempt(&self.solver, dt, Reconstruction::FirstOrder));
        let cells = match taken {
            Ok(cells) if energy_fits(&cells) => cells,
            Ok(_) => {
                self.halt(GasStop::TooMuchEnergy);
                return second;
            }
            Err(why) => {
                self.halt(why);
                return second;
            }
        };
        let next = next_step(&self.solver, &cells);
        self.solver.replace(cells, self.solver.time() + dt);
        self.owed = self.owed - dt;
        self.steps += 1;
        self.second_tries += u64::from(second);
        match next {
            Ok(next) => self.next = next,
            Err(why) => self.halt(why),
        }
        second
    }

    fn state_len(&self) -> usize {
        STATE_HEAD + STATE_CELL * self.solver.cells().len()
    }
}

/// Whether the energies sum to at most [`GAS_TUBE_MAX_ENERGY`].
fn energy_fits(cells: &[Conserved]) -> bool {
    let most = Fix128::from_int(GAS_TUBE_MAX_ENERGY);
    cells
        .iter()
        .try_fold(Fix128::ZERO, |sum, c| sum.checked_add(c.energy))
        .is_some_and(|sum| sum <= most)
}

/// The limits a gas goes on with.
fn check_cell(solver: &EulerFv1d, c: &Conserved) -> Result<(), GasStop> {
    if c.rho < MIN_DENSITY {
        return Err(GasStop::TooThin);
    }
    let less_one = Checked::of(solver.config().gamma - Fix128::ONE);
    match Flow::of_cell(less_one, c).p.0 {
        Some(p) if p < MIN_PRESSURE => Err(GasStop::TooCold),
        Some(_) => Ok(()),
        None => Err(GasStop::OutOfRange),
    }
}

/// The fan at a face of `solver`'s gas.
fn fan(solver: &EulerFv1d, l: &Flow<Checked>, r: &Flow<Checked>) -> Fan<Checked> {
    let gamma = solver.config().gamma;
    Fan::new(Checked::of(gamma), Checked::of(gamma - Fix128::ONE), l, r)
}

/// `Δx / (2 max |S|)` over the faces between the values of `cells`, both ends included.
fn next_step(solver: &EulerFv1d, cells: &[Conserved]) -> Result<Fix128, GasStop> {
    let ext = solver.extended::<Checked>(cells);
    // cells −1 to N, without the outer ghosts
    let near = &ext[1..ext.len() - 1];
    let mut fastest = Fix128::ZERO;
    for pair in near.windows(2) {
        let (sl, sr) = fan(solver, &pair[0], &pair[1]).speeds();
        let (Some(sl), Some(sr)) = (sl.0, sr.0) else {
            return Err(GasStop::OutOfRange);
        };
        fastest = fastest.max(sl.abs()).max(sr.abs());
    }
    let half = Checked::of(solver.config().cfl) * Checked::of(solver.dx());
    (half / Checked::of(fastest))
        .0
        .filter(|dt| *dt > Fix128::ZERO)
        .ok_or(GasStop::OutOfRange)
}

/// The cells a time `dt` later: two stages with slopes, or one stage without. Every cell of
/// every stage keeps the limits, and no number left the range.
fn attempt(
    solver: &EulerFv1d,
    dt: Fix128,
    reconstruction: Reconstruction,
) -> Result<Vec<Conserved>, GasStop> {
    let lambda = Checked::of(dt) / Checked::of(solver.dx());
    let fluxes = |u: &[Conserved]| {
        solver.faces(reconstruction, u, |l, r| {
            stored(fan(solver, l, r).flux().map(|f| lambda * f))
        })
    };
    let start = solver.cells();
    let first = fluxes(start)?;
    if reconstruction == Reconstruction::FirstOrder {
        return apply(solver, start, &first);
    }
    let second = fluxes(&apply(solver, start, &first)?)?;
    let mean: Vec<Conserved> = first
        .iter()
        .zip(&second)
        .map(|(a, b)| {
            let half = |a: Fix128, b: Fix128| (Checked::of(a) + Checked::of(b)).halved();
            stored([
                half(a.rho, b.rho),
                half(a.mom, b.mom),
                half(a.energy, b.energy),
            ])
        })
        .collect::<Result<_, _>>()?;
    apply(solver, start, &mean)
}

/// `U_i − (G_{i+½} − G_{i−½})` for every cell, each within the limits.
fn apply(solver: &EulerFv1d, u: &[Conserved], g: &[Conserved]) -> Result<Vec<Conserved>, GasStop> {
    let less = |u: Fix128, a: Fix128, b: Fix128| Checked::of(u) - (Checked::of(b) - Checked::of(a));
    u.iter()
        .zip(g.windows(2))
        .map(|(c, g)| {
            let new = stored([
                less(c.rho, g[0].rho, g[1].rho),
                less(c.mom, g[0].mom, g[1].mom),
                less(c.energy, g[0].energy, g[1].energy),
            ])?;
            check_cell(solver, &new)?;
            Ok(new)
        })
        .collect()
}

fn digest_of(solver: &EulerFv1d) -> u64 {
    let mut h = Fnv::new();
    let c = solver.config();
    h.word(solver.cells().len() as u64);
    h.fix(solver.dx());
    h.fix(c.gamma);
    h.word(u64::from(c.left == Boundary::Transmissive));
    h.word(u64::from(c.right == Boundary::Transmissive));
    h.0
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

/// What a payload of the right length holds.
struct Stored {
    steps: u64,
    second_tries: u64,
    time: Fix128,
    owed: Fix128,
    heat: Fix128,
    stop: u32,
    cells: Vec<Conserved>,
}

fn read_payload(bytes: &[u8]) -> Stored {
    Stored {
        steps: u64_at(bytes, 12),
        second_tries: u64_at(bytes, 20),
        time: fix_at(bytes, 28),
        owed: fix_at(bytes, 44),
        heat: fix_at(bytes, 60),
        stop: u32_at(bytes, 76),
        cells: bytes[STATE_HEAD..]
            .chunks_exact(STATE_CELL)
            .map(|c| Conserved {
                rho: fix_at(c, 0),
                mom: fix_at(c, 16),
                energy: fix_at(c, 32),
            })
            .collect(),
    }
}

impl GasTubeParticipant {
    /// The payload as the tube it describes, or why it describes none.
    fn restored(&self, bytes: &[u8]) -> Result<Self, StateError> {
        let expected = self.state_len();
        if bytes.len() != expected {
            return Err(StateError::Length {
                expected,
                found: bytes.len(),
            });
        }
        let s = read_payload(bytes);
        let wrong = StateError::InvalidValue;
        let negative = [s.time, s.owed, s.heat].iter().any(|x| x.is_negative());
        if u32_at(bytes, 0) != STATE_VERSION
            || u64_at(bytes, 4) != self.digest
            || i64::try_from(s.steps).is_err()
            || s.second_tries > s.steps
            || negative
            || s.cells.iter().any(|c| check_cell(&self.solver, c).is_err())
            || !energy_fits(&s.cells)
        {
            return Err(wrong);
        }
        let (stop, next) = if s.stop == 0 {
            let next = next_step(&self.solver, &s.cells).map_err(|_| wrong)?;
            // both are positive; a quotient past the range is given as the largest number
            if (s.owed / next).hi >= MAX_STEPS_OWED {
                return Err(wrong);
            }
            (None, next)
        } else {
            let stop = GasStop::of_code(s.stop).filter(|_| s.owed.is_zero());
            (Some(stop.ok_or(wrong)?), Fix128::ZERO)
        };
        let mut tube = self.clone();
        tube.solver.replace(s.cells, s.time);
        tube.next = next;
        tube.owed = s.owed;
        tube.steps = s.steps;
        tube.second_tries = s.second_tries;
        tube.heat = s.heat;
        tube.stop = stop;
        Ok(tube)
    }
}

impl Participant for GasTubeParticipant {
    fn kind(&self) -> ParticipantKind {
        GAS_TUBE_PARTICIPANT_KIND
    }

    fn step_rule(&self) -> StepRule {
        StepRule::PerFrame(1)
    }

    fn substep(&mut self, _ctx: &mut SubstepCtx<'_>, h: Fix128) -> Result<(), ParticipantFault> {
        if self.stop.is_some() {
            return Ok(());
        }
        if h.is_negative() {
            return Err(ParticipantFault::OutOfRange);
        }
        // on a copy: a refusal part way leaves this gas as it was
        let mut tube = self.clone();
        tube.owed = self
            .owed
            .checked_add(h)
            .ok_or(ParticipantFault::OutOfRange)?;
        let mut tries = 0_u64;
        while tube.stop.is_none() && tube.owed >= tube.next {
            tries += 1 + u64::from(tube.advance());
            if tries > self.try_limit {
                return Err(ParticipantFault::OutOfRange);
            }
        }
        *self = tube;
        Ok(())
    }

    fn observe(&self, out: &mut ObservationSink) {
        out.push(GAS_TUBE_OBS_STEPS, Fix128::from_int(self.steps as i64));
        out.push(GAS_TUBE_OBS_OWED, self.owed);
        out.push(
            GAS_TUBE_OBS_SECOND_TRIES,
            Fix128::from_int(self.second_tries as i64),
        );
        let code = self.stop.map_or(0, GasStop::code);
        out.push(GAS_TUBE_OBS_STOPPED, Fix128::from_int(i64::from(code)));
    }

    fn write_state(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.digest.to_le_bytes());
        out.extend_from_slice(&self.steps.to_le_bytes());
        out.extend_from_slice(&self.second_tries.to_le_bytes());
        for f in [self.solver.time(), self.owed, self.heat] {
            put_fix(out, f);
        }
        out.extend_from_slice(&self.stop.map_or(0, GasStop::code).to_le_bytes());
        for c in self.solver.cells() {
            for f in [c.rho, c.mom, c.energy] {
                put_fix(out, f);
            }
        }
    }

    fn check_state(&self, bytes: &[u8]) -> Result<(), StateError> {
        self.restored(bytes).map(|_| ())
    }

    fn read_state(&mut self, bytes: &[u8]) {
        if let Ok(tube) = self.restored(bytes) {
            *self = tube;
        }
    }
}

#[cfg(test)]
#[path = "../tests/analytic_gas_tube_participant.rs"]
mod analytic_gas_tube_participant_oracle;
