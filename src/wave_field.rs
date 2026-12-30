//! A flat wave field as a resident of a [`crate::PhysicsWorld`]: sine sources, glass and
//! metal on a [`YeeGrid`] one cell thick, with a clock that takes any frame time.
//!
//! # MODEL: the transverse field of a Yee lattice one cell thick
//!
//! - **方程式 (equations)**: Maxwell's curl equations for `Ez`, `Hx`, `Hy` on the
//!   lattice of [`crate::maxwell_fdtd`]; no update is written here. One lattice step lasts
//!   `τ = Δx / (2c)`, so the Courant number is `S = 1/2`. A world step of width `h`
//!   adds `h` to the time owed, takes `n = ⌊owed / τ⌋` lattice steps and leaves
//!   `owed − n τ`. A source drives a straight row of nodes with the current
//!   `J = A(ramp) · sin(2π · phase)`; the phase is a 64-bit fraction of a turn and
//!   grows by the whole number nearest to `2⁶⁴ τ / period` in every lattice step.
//!   `A` goes from the old amplitude to the new one as `3u² − 2u³` over
//!   [`WAVE_FIELD_RAMP_TURNS`] turns of the phase.
//! - **単位 (units)**: metres and seconds for `Δx`, `c`, the period and the clock; the
//!   field and `J` in the lattice's own units (`c = Δx = 1`). Lengths and angles go
//!   by the wave length, so every ratio is that of light; the clock is not, unless
//!   `c` is.
//! - **保存則 (conservation)**: none added. The lattice between metal walls keeps its
//!   discrete energy; sources add to it, absorbing edges and conducting cells take
//!   from it.
//! - **適用範囲 (range)**: [`WaveFieldError`] lists the limits. The field cannot leave
//!   the number range: with free cells, glass and metal every step adds at most
//!   `S |J|` per driven node to the discrete energy norm, below `2.4·10⁴` with
//!   [`WAVE_FIELD_MAX_SOURCES`] rows of 4096 nodes, so `2⁶³` lies beyond
//!   `3·10¹⁴` steps (proven). In the absorbing cells that norm can grow for a while;
//!   there it is measured: one unit put into any free node never gave more than
//!   `1.0` in `Ez`, `1.9` in `H` and `3.2` in a split half, over 2,500 to 6,000 steps
//!   of lattices of 24 and 32 cells.
//! - **近似 (approximations)**: the lattice's own dispersion: a wave of 8 cells is 2.0 %
//!   too short along an axis, one of 20 cells 0.3 %, and glass shortens the wave by
//!   `√ε`, hence the shortest period `16 √ε_max τ`. Slanted edges are staircases.
//!   A metal cell is a strong conductor, not a perfect one. The absorbing edges send
//!   back about `10⁻⁴` of a wave.
//! - **検証 (validation)**: `tests/analytic_wave_field_participant.rs`.
//! - **段 (tiers)**: L0 only.
//!
//! # What it does not do
//!
//! It pushes no body and no body moves its glass. Permittivity does not depend on
//! the frequency, so there are no colours. The other polarisation (`Hz`, `Ex`, `Ey`)
//! is not there.

use crate::math::Fix128;
use crate::math_util::past;
use crate::maxwell_fdtd::{Absorber, Component, Material, MaterialMap, YeeGrid};
use crate::vehicle::Fnv;
use crate::world_participant::{
    ObservationSink, Participant, ParticipantFault, ParticipantKind, StateError, StepRule,
    SubstepCtx,
};

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

/// Snapshot tag of [`WaveFieldParticipant`]: the ASCII code `WAVE`, big endian.
pub const WAVE_FIELD_PARTICIPANT_KIND: ParticipantKind =
    ParticipantKind::new(u32::from_be_bytes(*b"WAVE"));

/// Observation channel of [`WaveFieldParticipant`]: lattice steps taken.
pub const WAVE_FIELD_OBS_STEPS: u32 = 0;
/// Observation channel of [`WaveFieldParticipant`]: the time still owed (s).
pub const WAVE_FIELD_OBS_OWED: u32 = 1;
/// Observation channel of [`WaveFieldParticipant`]: the largest absolute field sample.
pub const WAVE_FIELD_OBS_MAX_FIELD: u32 = 2;

/// Thickness in cells of an open edge.
pub const WAVE_FIELD_EDGE: usize = 10;
/// The fewest cells along a side: two open edges and four cells between them.
pub const WAVE_FIELD_MIN_SIDE: usize = 2 * WAVE_FIELD_EDGE + 4;
/// The most cells along a side.
pub const WAVE_FIELD_MAX_SIDE: usize = 4096;
/// The most cells of a wave field.
pub const WAVE_FIELD_MAX_CELLS: usize = 1 << 20;
/// The most sources of a wave field.
pub const WAVE_FIELD_MAX_SOURCES: usize = 8;
/// Turns of its phase over which a source runs to a new amplitude.
pub const WAVE_FIELD_RAMP_TURNS: i64 = 2;
/// The largest relative permittivity of a cell.
pub const WAVE_FIELD_MAX_EPS: i64 = 16;
/// The largest conductivity of a cell (lattice units).
pub const WAVE_FIELD_MAX_SIGMA: i64 = 1000;
/// The longest period of a source, in lattice steps.
pub const WAVE_FIELD_MAX_PERIOD_STEPS: i64 = 1 << 20;

/// Payload layout version.
const STATE_VERSION: u32 = 1;
/// Bytes before the sources: version, digest, step count, owed time.
const STATE_HEAD: usize = 4 + 8 + 8 + 16;
/// Bytes of a source: phase, period, two amplitudes, ramp.
const STATE_SOURCE: usize = 8 + 4 * 16;
/// A field value a payload may hold, either way.
const MAX_STORED_FIELD: i64 = 1 << 40;

/// The Courant number, 1/2.
const COURANT: Fix128 = Fix128::from_raw(0, 1 << 63);

/// Conductivity at the outer face of an open edge: `2 ln(1/R) / 10` for a wave that
/// comes back `R = 10⁻⁵` as strong in the continuum
/// ([`crate::maxwell_fdtd::theoretical_pml_reflection`]).
fn edge_sigma() -> Fix128 {
    Fix128::from_ratio(2303, 1000)
}

/// Why a [`WaveFieldParticipant`] was not built, or a source not driven.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WaveFieldError {
    /// A side below [`WAVE_FIELD_MIN_SIDE`] or above [`WAVE_FIELD_MAX_SIDE`], or more
    /// cells than [`WAVE_FIELD_MAX_CELLS`].
    Size,
    /// The cell size or the wave speed is not positive or above `2⁴⁰`, or one lattice
    /// step would last less than `2⁻²⁰ s` or more than `1 s`.
    LatticeStep,
    /// A list of cell values is neither empty nor one value per cell.
    CellCount,
    /// The permittivity of a cell is outside `1..=`[`WAVE_FIELD_MAX_EPS`].
    Permittivity {
        /// Cell along x.
        x: usize,
        /// Cell along z.
        z: usize,
    },
    /// The conductivity of a cell is outside `0..=`[`WAVE_FIELD_MAX_SIGMA`].
    Conductivity {
        /// Cell along x.
        x: usize,
        /// Cell along z.
        z: usize,
    },
    /// Glass or metal in or against an open edge.
    CellInEdge {
        /// Cell along x.
        x: usize,
        /// Cell along z.
        z: usize,
    },
    /// More sources than [`WAVE_FIELD_MAX_SOURCES`].
    SourceCount,
    /// The source has no node, or one on the outer wall, in an open edge or outside.
    SourcePlace {
        /// Index of the source.
        source: usize,
    },
    /// The amplitude is outside `−1..=1`.
    Amplitude {
        /// Index of the source.
        source: usize,
    },
    /// The period is below `16 √ε τ` for the largest `ε` of the lattice, so that the
    /// wave would have fewer than 8 cells there, or above
    /// [`WAVE_FIELD_MAX_PERIOD_STEPS`] lattice steps.
    Period {
        /// Index of the source.
        source: usize,
    },
    /// There is no source with this index.
    NoSuchSource {
        /// The index asked for.
        source: usize,
    },
}

impl core::fmt::Display for WaveFieldError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Size => write!(
                f,
                "a side needs {WAVE_FIELD_MIN_SIDE} to {WAVE_FIELD_MAX_SIDE} cells and the field at most {WAVE_FIELD_MAX_CELLS}"
            ),
            Self::LatticeStep => f.write_str(
                "cell size and wave speed must be positive, with a lattice step between 2^-20 s and 1 s",
            ),
            Self::CellCount => f.write_str("a list of cell values needs one value per cell"),
            Self::Permittivity { x, z } => write!(
                f,
                "the permittivity of cell ({x}, {z}) is outside 1 to {WAVE_FIELD_MAX_EPS}"
            ),
            Self::Conductivity { x, z } => write!(
                f,
                "the conductivity of cell ({x}, {z}) is outside 0 to {WAVE_FIELD_MAX_SIGMA}"
            ),
            Self::CellInEdge { x, z } => {
                write!(f, "cell ({x}, {z}) is glass or metal at an open edge")
            }
            Self::SourceCount => write!(f, "more than {WAVE_FIELD_MAX_SOURCES} sources"),
            Self::SourcePlace { source } => write!(
                f,
                "source {source} needs nodes inside the walls and clear of the open edges"
            ),
            Self::Amplitude { source } => {
                write!(f, "the amplitude of source {source} is outside -1 to 1")
            }
            Self::Period { source } => write!(
                f,
                "the period of source {source} is shorter than 8 cells of a wave in the densest cell, or too long"
            ),
            Self::NoSuchSource { source } => write!(f, "there is no source {source}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for WaveFieldError {}

/// The axis a [`WaveSource`] runs along.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveAxis {
    /// Along x.
    X,
    /// Along z.
    Z,
}

/// A straight row of driven nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaveSource {
    /// First node along x, `0..=nx`; node `x` lies at `x Δx`.
    pub x: usize,
    /// First node along z, `0..=nz`.
    pub z: usize,
    /// The axis the row runs along.
    pub along: WaveAxis,
    /// Number of nodes.
    pub nodes: usize,
    /// Current amplitude, `−1..=1`.
    pub amplitude: Fix128,
    /// Period (s).
    pub period: Fix128,
}

/// The settings of a [`WaveFieldParticipant`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaveFieldConfig {
    /// Cells along x.
    pub nx: usize,
    /// Cells along z.
    pub nz: usize,
    /// Side of a cell `Δx` (m).
    pub cell: Fix128,
    /// Speed of the wave in a free cell `c` (m/s).
    pub speed: Fix128,
    /// Whether the two edges across x let waves out; otherwise they are metal.
    pub open_x: bool,
    /// Whether the two edges across z let waves out; otherwise they are metal.
    pub open_z: bool,
    /// Relative permittivity of cell `(x, z)` at `x + nx z`; empty for 1 everywhere.
    pub eps: Vec<Fix128>,
    /// Conductivity of cell `(x, z)` at `x + nx z` (lattice units); empty for 0
    /// everywhere.
    pub sigma: Vec<Fix128>,
    /// The sources.
    pub sources: Vec<WaveSource>,
}

/// A source as it runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Drive {
    /// Fraction of a turn, in `2⁻⁶⁴`.
    phase: u64,
    /// What `phase` grows by in a lattice step; worked out from `period`.
    turn: u64,
    period: Fix128,
    from: Fix128,
    to: Fix128,
    /// Turns since the amplitude was last changed, up to [`WAVE_FIELD_RAMP_TURNS`].
    ramp: Fix128,
}

impl Drive {
    fn amplitude(&self) -> Fix128 {
        let u = self.ramp.half();
        let rise = u * u * (Fix128::from_int(3) - u.double());
        self.from + (self.to - self.from) * rise
    }

    fn current(&self) -> Fix128 {
        let angle = Fix128::from_raw(0, self.phase) * Fix128::TWO_PI;
        self.amplitude() * angle.sin()
    }

    fn advance(&mut self) {
        self.phase = self.phase.wrapping_add(self.turn);
        let turns = Fix128::from_int(WAVE_FIELD_RAMP_TURNS);
        self.ramp = (self.ramp + Fix128::from_raw(0, self.turn)).min(turns);
    }
}

/// Whether `period` is one a source may have on a lattice of step `tau` whose largest
/// permittivity is `eps_max`: `16² ε_max ≤ (period / τ)²`, and the upper limit. Both as [`past`]
/// sees them: `τ` is a rounded quotient, and so is a period a page works out from it.
fn period_fits(period: Fix128, tau: Fix128, eps_max: Fix128) -> bool {
    // the upper limit first: then the quotient is at most 2²⁰ but for that rounding, and its
    // square is far inside the range
    let longest = tau * Fix128::from_int(WAVE_FIELD_MAX_PERIOD_STEPS);
    if period <= Fix128::ZERO || past(period, longest) {
        return false;
    }
    let steps = period / tau;
    !past(Fix128::from_int(256) * eps_max, steps * steps)
}

/// `2⁶⁴ τ / period`, to the nearest whole number. The quotient is at most 1/16 but for rounding.
fn turn_of(period: Fix128, tau: Fix128) -> u64 {
    let twice = (tau.double() / period).lo;
    (twice >> 1) + (twice & 1)
}

/// A flat wave field that advances inside the world's step (see the module's MODEL).
///
/// # Scheduling
///
/// Once a world step ([`StepRule::PerFrame`]`(1)`), with the whole width of the step.
/// The number of lattice steps after any sequence of world steps is
/// `⌊(sum of their widths) / τ⌋` exactly, and the field depends on that number (and
/// on when the sources were driven), not on how the time was cut.
///
/// # Snapshot payload
///
/// Little endian: `version: u32` (1), `digest: u64`, lattice steps (`u64`), owed
/// time; for each source its phase (`u64`), period, the amplitudes it runs from and
/// to, and its ramp; then `Ez`, `Hx`, `Hy` and, with an open edge, their four split
/// halves. The digest is FNV-1a 64 over everything set at the start: cells, cell
/// size, lattice step, edges, permittivity and conductivity of every cell, and the
/// place of every source. [`Participant::check_state`] refuses a payload of another
/// length, version or digest, a field value beyond `2⁴⁰`, an owed time outside
/// `[0, τ)` and a source outside its limits.
#[derive(Clone, Debug)]
pub struct WaveFieldParticipant {
    grid: YeeGrid,
    tau: Fix128,
    eps_max: Fix128,
    places: Vec<WaveSource>,
    drives: Vec<Drive>,
    owed: Fix128,
    steps: u64,
    step_limit: u64,
    digest: u64,
}

impl WaveFieldParticipant {
    /// The wave field `config` describes, at rest, its sources at phase 0.
    ///
    /// Every limit is checked before the lattice is built.
    ///
    /// # Errors
    ///
    /// [`WaveFieldError`] says which limit was not kept.
    pub fn new(config: &WaveFieldConfig) -> Result<Self, WaveFieldError> {
        let (nx, nz) = (config.nx, config.nz);
        let side = WAVE_FIELD_MIN_SIDE..=WAVE_FIELD_MAX_SIDE;
        // both at most 2¹², so the product fits every word size
        if !side.contains(&nx) || !side.contains(&nz) || nx * nz > WAVE_FIELD_MAX_CELLS {
            return Err(WaveFieldError::Size);
        }
        let tau = lattice_step(config.cell, config.speed).ok_or(WaveFieldError::LatticeStep)?;
        let cells = nx * nz;
        let whole = |list: &[Fix128]| list.is_empty() || list.len() == cells;
        if !whole(&config.eps) || !whole(&config.sigma) {
            return Err(WaveFieldError::CellCount);
        }
        let mut eps_max = Fix128::ONE;
        for (c, &eps) in config.eps.iter().enumerate() {
            if !(Fix128::ONE..=Fix128::from_int(WAVE_FIELD_MAX_EPS)).contains(&eps) {
                let (x, z) = (c % nx, c / nx);
                return Err(WaveFieldError::Permittivity { x, z });
            }
            eps_max = eps_max.max(eps);
        }
        for (c, &sigma) in config.sigma.iter().enumerate() {
            if !(Fix128::ZERO..=Fix128::from_int(WAVE_FIELD_MAX_SIGMA)).contains(&sigma) {
                let (x, z) = (c % nx, c / nx);
                return Err(WaveFieldError::Conductivity { x, z });
            }
        }
        // the nodes clear of an open edge: `lo..=hi`, and never the outer wall
        let clear = |open: bool, n: usize| {
            let lo = if open { WAVE_FIELD_EDGE } else { 1 };
            (lo, n - lo)
        };
        let (x_lo, x_hi) = clear(config.open_x, nx);
        let (z_lo, z_hi) = clear(config.open_z, nz);
        let at = |list: &[Fix128], c: usize, free: Fix128| list.get(c).copied().unwrap_or(free);
        let mut map = MaterialMap::vacuum(nx, nz, 1);
        for z in 0..nz {
            for x in 0..nx {
                let c = x + nx * z;
                let eps = at(&config.eps, c, Fix128::ONE);
                let sigma = at(&config.sigma, c, Fix128::ZERO);
                if eps == Fix128::ONE && sigma.is_zero() {
                    continue;
                }
                let in_edge =
                    |open: bool, p: usize, lo: usize, hi: usize| open && (p < lo || p >= hi);
                if in_edge(config.open_x, x, x_lo, x_hi) || in_edge(config.open_z, z, z_lo, z_hi) {
                    return Err(WaveFieldError::CellInEdge { x, z });
                }
                map.set(x, z, 0, Material::new(eps, Fix128::ONE, sigma));
            }
        }
        if config.sources.len() > WAVE_FIELD_MAX_SOURCES {
            return Err(WaveFieldError::SourceCount);
        }
        let mut drives = Vec::with_capacity(config.sources.len());
        for (source, s) in config.sources.iter().enumerate() {
            let last = |first: usize, runs: bool| {
                first.checked_add(if runs { s.nodes.checked_sub(1)? } else { 0 })
            };
            let ends = last(s.x, s.along == WaveAxis::X).zip(last(s.z, s.along == WaveAxis::Z));
            let inside = s.nodes > 0
                && s.x >= x_lo
                && s.z >= z_lo
                && ends.is_some_and(|(x, z)| x <= x_hi && z <= z_hi);
            if !inside {
                return Err(WaveFieldError::SourcePlace { source });
            }
            check_drive(source, s.amplitude, s.period, tau, eps_max)?;
            drives.push(Drive {
                phase: 0,
                turn: turn_of(s.period, tau),
                period: s.period,
                from: Fix128::ZERO,
                to: s.amplitude,
                ramp: Fix128::ZERO,
            });
        }

        let edge = |open: bool| if open { WAVE_FIELD_EDGE } else { 0 };
        let absorber = if config.open_x || config.open_z {
            Absorber::GradedPml {
                depth: [edge(config.open_x), edge(config.open_z), 0],
                sigma_max: edge_sigma(),
            }
        } else {
            Absorber::None
        };
        let bare = YeeGrid::new_with_absorber(nx, nz, 1, COURANT, absorber);
        let glass = config.eps.iter().any(|&e| e != Fix128::ONE);
        let metal = config.sigma.iter().any(|s| !s.is_zero());
        let grid = if glass || metal {
            // everything `with_materials` refuses was refused above
            bare.with_materials(&map)
                .map_err(|_| WaveFieldError::CellCount)?
        } else {
            bare
        };
        Ok(Self {
            grid,
            tau,
            eps_max,
            digest: digest_of(config, tau),
            places: config.sources.clone(),
            drives,
            owed: Fix128::ZERO,
            steps: 0,
            step_limit: u64::MAX,
        })
    }

    /// Refuse a world step that asks for more than `limit` lattice steps
    /// ([`ParticipantFault::OutOfRange`], nothing moves).
    #[must_use]
    pub fn with_step_limit(mut self, limit: u64) -> Self {
        self.step_limit = limit;
        self
    }

    /// Lattice steps a world step of width `h` would take now, `None` when `h` is
    /// negative or the count leaves the number range.
    #[must_use]
    pub fn steps_due(&self, h: Fix128) -> Option<u64> {
        if h.is_negative() {
            return None;
        }
        // both are positive, so the quotient is rounded down and its whole part is
        // the number of whole lattice steps
        let owed = self.owed.checked_add(h)?;
        // a quotient past the range is given as the largest number
        let quotient = owed / self.tau;
        if quotient.hi == i64::MAX {
            return None;
        }
        u64::try_from(quotient.hi).ok()
    }

    /// Give source `source` another amplitude and period from the next lattice step on.
    /// The phase goes on, and the amplitude runs from its present value to the new one
    /// over [`WAVE_FIELD_RAMP_TURNS`] turns; setting the values it already has changes
    /// nothing.
    ///
    /// # Errors
    ///
    /// [`WaveFieldError`]; the source is then as it was.
    pub fn drive(
        &mut self,
        source: usize,
        amplitude: Fix128,
        period: Fix128,
    ) -> Result<(), WaveFieldError> {
        let Some(d) = self.drives.get_mut(source) else {
            return Err(WaveFieldError::NoSuchSource { source });
        };
        check_drive(source, amplitude, period, self.tau, self.eps_max)?;
        if amplitude != d.to {
            d.from = d.amplitude();
            d.to = amplitude;
            d.ramp = Fix128::ZERO;
        }
        d.period = period;
        d.turn = turn_of(period, self.tau);
        Ok(())
    }

    /// `Ez` at node `(x, z)`, `None` outside `0..=nx`, `0..=nz`.
    #[must_use]
    pub fn field(&self, x: usize, z: usize) -> Option<Fix128> {
        let (nx, nz, _) = self.grid.dims();
        (x <= nx && z <= nz).then(|| self.grid.get(Component::Ez, x, z, 0))
    }

    /// The lattice: its first axis is x, its second z, its third one cell thick.
    #[must_use]
    pub fn grid(&self) -> &YeeGrid {
        &self.grid
    }

    /// The time `τ` of one lattice step (s).
    #[must_use]
    pub fn lattice_step(&self) -> Fix128 {
        self.tau
    }

    /// World time not yet taken as a lattice step (s), in `[0, τ)`.
    #[must_use]
    pub fn owed(&self) -> Fix128 {
        self.owed
    }

    /// Lattice steps taken.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// The sources as they were placed.
    #[must_use]
    pub fn sources(&self) -> &[WaveSource] {
        &self.places
    }

    /// One lattice step with the currents of this moment.
    fn lattice_advance(&mut self) {
        let row = |s: &WaveSource| {
            let (x, z, along) = (s.x, s.z, s.along);
            (0..s.nodes).map(move |n| match along {
                WaveAxis::X => (x + n, z),
                WaveAxis::Z => (x, z + n),
            })
        };
        // rows may cross: their currents add up
        for s in &self.places {
            for (x, z) in row(s) {
                self.grid.set_current(Component::Ez, x, z, 0, Fix128::ZERO);
            }
        }
        for (s, d) in self.places.iter().zip(&mut self.drives) {
            let j = d.current();
            for (x, z) in row(s) {
                let sum = self.grid.current(Component::Ez, x, z, 0) + j;
                self.grid.set_current(Component::Ez, x, z, 0, sum);
            }
            d.advance();
        }
        self.grid.step();
    }

    fn state_len(&self) -> usize {
        let fields: usize = self.grid.flat_state().iter().map(|v| v.len()).sum();
        STATE_HEAD + STATE_SOURCE * self.drives.len() + 16 * fields
    }
}

/// `Δx / (2c)` when both are in `(0, 2⁴⁰]` and the quotient in `[2⁻²⁰, 1]`.
fn lattice_step(cell: Fix128, speed: Fix128) -> Option<Fix128> {
    let most = Fix128::from_int(1 << 40);
    if cell <= Fix128::ZERO || speed <= Fix128::ZERO || cell > most || speed > most {
        return None;
    }
    let tau = cell / speed.double();
    (Fix128::from_raw(0, 1 << 44)..=Fix128::ONE)
        .contains(&tau)
        .then_some(tau)
}

fn check_drive(
    source: usize,
    amplitude: Fix128,
    period: Fix128,
    tau: Fix128,
    eps_max: Fix128,
) -> Result<(), WaveFieldError> {
    if !(-Fix128::ONE..=Fix128::ONE).contains(&amplitude) {
        return Err(WaveFieldError::Amplitude { source });
    }
    if !period_fits(period, tau, eps_max) {
        return Err(WaveFieldError::Period { source });
    }
    Ok(())
}

fn digest_of(config: &WaveFieldConfig, tau: Fix128) -> u64 {
    let mut h = Fnv::new();
    h.word(config.nx as u64);
    h.word(config.nz as u64);
    h.fix(config.cell);
    h.fix(tau);
    h.word(u64::from(config.open_x));
    h.word(u64::from(config.open_z));
    for c in 0..config.nx * config.nz {
        h.fix(config.eps.get(c).copied().unwrap_or(Fix128::ONE));
        h.fix(config.sigma.get(c).copied().unwrap_or(Fix128::ZERO));
    }
    h.word(config.sources.len() as u64);
    for s in &config.sources {
        h.word(s.x as u64);
        h.word(s.z as u64);
        h.word(u64::from(s.along == WaveAxis::Z));
        h.word(s.nodes as u64);
    }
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

fn fix_at(bytes: &[u8], at: usize) -> Fix128 {
    Fix128 {
        hi: u64_at(bytes, at) as i64,
        lo: u64_at(bytes, at + 8),
    }
}

/// The source stored at `at`.
fn drive_at(bytes: &[u8], at: usize, tau: Fix128) -> Drive {
    let period = fix_at(bytes, at + 8);
    Drive {
        phase: u64_at(bytes, at),
        turn: turn_of(period, tau),
        period,
        from: fix_at(bytes, at + 24),
        to: fix_at(bytes, at + 40),
        ramp: fix_at(bytes, at + 56),
    }
}

impl Participant for WaveFieldParticipant {
    fn kind(&self) -> ParticipantKind {
        WAVE_FIELD_PARTICIPANT_KIND
    }

    fn step_rule(&self) -> StepRule {
        StepRule::PerFrame(1)
    }

    fn substep(&mut self, _ctx: &mut SubstepCtx<'_>, h: Fix128) -> Result<(), ParticipantFault> {
        // everything that can refuse comes before the lattice moves
        let n = self
            .steps_due(h)
            .filter(|&n| n <= self.step_limit)
            .ok_or(ParticipantFault::OutOfRange)?;
        let steps = self
            .steps
            .checked_add(n)
            .ok_or(ParticipantFault::OutOfRange)?;
        // `n` came out of a quotient below 2⁶³, and `n τ` is at most `owed + h`
        let taken = Fix128::from_raw(n as i64, 0) * self.tau;
        let owed = self.owed + h - taken;
        for _ in 0..n {
            self.lattice_advance();
        }
        self.owed = owed;
        self.steps = steps;
        Ok(())
    }

    fn observe(&self, out: &mut ObservationSink) {
        out.push(WAVE_FIELD_OBS_STEPS, Fix128::from_int(self.steps as i64));
        out.push(WAVE_FIELD_OBS_OWED, self.owed);
        out.push(WAVE_FIELD_OBS_MAX_FIELD, self.grid.max_abs_field());
    }

    fn write_state(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.digest.to_le_bytes());
        out.extend_from_slice(&self.steps.to_le_bytes());
        put_fix(out, self.owed);
        for d in &self.drives {
            out.extend_from_slice(&d.phase.to_le_bytes());
            for f in [d.period, d.from, d.to, d.ramp] {
                put_fix(out, f);
            }
        }
        for v in self.grid.flat_state() {
            for &f in v {
                put_fix(out, f);
            }
        }
    }

    fn check_state(&self, bytes: &[u8]) -> Result<(), StateError> {
        let expected = self.state_len();
        if bytes.len() != expected {
            return Err(StateError::Length {
                expected,
                found: bytes.len(),
            });
        }
        let version = STATE_VERSION.to_le_bytes();
        let owed = fix_at(bytes, 20);
        if bytes[..4] != version
            || u64_at(bytes, 4) != self.digest
            || owed.is_negative()
            || owed >= self.tau
        {
            return Err(StateError::InvalidValue);
        }
        let fields = STATE_HEAD + STATE_SOURCE * self.drives.len();
        let unit = -Fix128::ONE..=Fix128::ONE;
        let turns = Fix128::ZERO..=Fix128::from_int(WAVE_FIELD_RAMP_TURNS);
        for at in (STATE_HEAD..fields).step_by(STATE_SOURCE) {
            // the period before anything is divided by it
            if !period_fits(fix_at(bytes, at + 8), self.tau, self.eps_max) {
                return Err(StateError::InvalidValue);
            }
            let d = drive_at(bytes, at, self.tau);
            if !unit.contains(&d.from) || !unit.contains(&d.to) || !turns.contains(&d.ramp) {
                return Err(StateError::InvalidValue);
            }
        }
        let most = Fix128::from_int(MAX_STORED_FIELD);
        let stored = -most..=most;
        if (fields..expected)
            .step_by(16)
            .any(|at| !stored.contains(&fix_at(bytes, at)))
        {
            return Err(StateError::InvalidValue);
        }
        Ok(())
    }

    fn read_state(&mut self, bytes: &[u8]) {
        if self.check_state(bytes).is_err() {
            return;
        }
        self.steps = u64_at(bytes, 12);
        self.owed = fix_at(bytes, 20);
        let mut at = STATE_HEAD;
        for d in &mut self.drives {
            *d = drive_at(bytes, at, self.tau);
            at += STATE_SOURCE;
        }
        for v in self.grid.flat_state_mut() {
            for f in v {
                *f = fix_at(bytes, at);
                at += 16;
            }
        }
    }
}

#[cfg(test)]
#[path = "../tests/analytic_wave_field_participant.rs"]
mod analytic_wave_field_participant_oracle;
