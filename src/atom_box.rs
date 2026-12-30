//! A box of atoms as a resident of a [`crate::PhysicsWorld`]: [`VelocityVerlet`] with
//! Lennard-Jones atoms, a clock of its own that takes any frame time, heating and cooling, and
//! a box that stops alone when its atoms get too fast for the step.
//!
//! # MODEL: Lennard-Jones atoms of one kind in a periodic box
//!
//! - **方程式 (equations)**: `d²xᵢ/dt² = Σⱼ F(r) (xᵢ − xⱼ)/r` over the nearest images, with
//!   `F(r) = 24 (2/r¹³ − 1/r⁷) − F(1.8)` below `r = 1.8` and 0 beyond: force and energy go to 0
//!   at the cutoff without a jump. Velocity Verlet with a fixed step of 1/128. A world step of
//!   width `h` adds `h` to the time owed; `⌊owed / step⌋` whole steps are taken and the rest
//!   stays owed. Heating scales every velocity about the common drift by one factor.
//! - **単位 (units)**: inside, lengths in diameters `σ`, energies in the depth `ε` of the well
//!   between two atoms, masses in that of an atom, so time in `σ √(m/ε)`. `diameter` (m) and
//!   `speed` (m/s, one unit `√(ε/m)`) say what those are in the world. Real argon has 0.34 nm
//!   and 158 m/s; in the world the ratios are those of atoms, the size and the clock are not.
//! - **保存則 (conservation)**: the forces of a pair cancel bit for bit; the momentum moves only
//!   by the rounding of the kicks. The energy less the heat put in
//!   ([`AtomBoxParticipant::heat_added`]) stays within 1 an atom of its value at the start, or
//!   the box stops ([`AtomStop::Drift`]).
//! - **適用範囲 (range)**: [`AtomBoxError`] lists the limits at the start; energy and speed keep
//!   them after heating too. In a float model of this law the energy moved by at most 0.18 an
//!   atom within them, in 50,000 time units with 25 atoms: a sample, not a bound. The bound of 1
//!   is a mean: in a box of 256 atoms a single one could gain 256 before it shows.
//! - **近似 (approximations)**: one kind of atom, no charges, bonds or quantum effects, no walls
//!   and no thermostat. Melting and boiling are those of this cut and shifted potential, not the
//!   published ones of the full one.
//! - **検証 (validation)**: `tests/analytic_atom_box_participant.rs`.
//! - **段 (tiers)**: L0 only.
//!
//! # What it does not do
//!
//! It pushes no body and no body pushes it: an atom that leaves through one side comes in
//! through the opposite one. Because nothing depends on it, a box that cannot go on raises no
//! fault in the world: it stops with its last good places, and [`AtomBoxParticipant::stopped`]
//! says why.
//!
//! # Determinism
//!
//! Every step has the same length, so the atoms after `n` steps do not depend on how the frames
//! were cut. With heating that holds for heating at the same step counts.

use crate::math::{Fix128, Vec3Fix};
use crate::math_util::past;
use crate::molecular_dynamics::{PeriodicBox, VelocityVerlet};
use crate::pair_potential::{LennardJones, ShiftMode, Truncated};
use crate::vehicle::Fnv;
use crate::world_participant::{
    ObservationSink, Participant, ParticipantFault, ParticipantKind, StateError, StepRule,
    SubstepCtx,
};

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

/// Snapshot tag of [`AtomBoxParticipant`]: the ASCII code `ATOM`, big endian.
pub const ATOM_BOX_PARTICIPANT_KIND: ParticipantKind =
    ParticipantKind::new(u32::from_be_bytes(*b"ATOM"));

/// Observation channel of [`AtomBoxParticipant`]: steps taken since it was built.
pub const ATOM_BOX_OBS_STEPS: u32 = 0;
/// Observation channel of [`AtomBoxParticipant`]: time owed (s).
pub const ATOM_BOX_OBS_OWED: u32 = 1;
/// Observation channel of [`AtomBoxParticipant`]: temperature.
pub const ATOM_BOX_OBS_TEMPERATURE: u32 = 2;
/// Observation channel of [`AtomBoxParticipant`]: 0 while it runs, else [`AtomStop::code`].
pub const ATOM_BOX_OBS_STOPPED: u32 = 3;

/// The fewest atoms of a box.
pub const ATOM_BOX_MIN_ATOMS: usize = 2;
/// The most atoms of a box.
pub const ATOM_BOX_MAX_ATOMS: usize = 256;
/// The longest side of a box, in diameters.
pub const ATOM_BOX_MAX_SIDE: i64 = 64;
/// The total energy an atom, and the kinetic energy an atom, are at most this at the start and
/// after a heating by more than 1.
pub const ATOM_BOX_MAX_ENERGY: i64 = 3;
/// The largest speed of an atom at the start and after a heating by more than 1.
pub const ATOM_BOX_MAX_SPEED: i64 = 12;
/// The largest factor [`AtomBoxParticipant::heat`] takes.
pub const ATOM_BOX_MAX_HEAT: i64 = 2;
/// The most steps one world step may take.
pub const ATOM_BOX_MAX_STEPS: i64 = 1 << 16;
/// Steps in one time unit `diameter / speed`.
const STEPS_A_UNIT: i64 = 128;

/// Payload layout version written by [`AtomBoxParticipant`].
const STATE_VERSION: u32 = 1;
/// Bytes before the atoms: version, digest, steps, owed time, heat, energy at the start,
/// potential energy, stop.
const STATE_HEAD: usize = 4 + 8 + 8 + 4 * 16 + 4;
/// Bytes of an atom: place, velocity and force.
const STATE_ATOM: usize = 9 * 16;

/// Why a box stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomStop {
    /// The energy moved by more than 1 an atom, not counting the heat put in: atoms too fast for
    /// the step.
    Drift,
    /// A number of the step leaves the number range.
    OutOfRange,
}

impl AtomStop {
    /// Every reason, in the order of [`Self::code`].
    pub const ALL: [Self; 2] = [Self::Drift, Self::OutOfRange];

    /// The word for the reason, as the WebAssembly package hands it out.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Drift => "drift",
            Self::OutOfRange => "range",
        }
    }

    /// 1 or 2 in the order of the variants.
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Drift => 1,
            Self::OutOfRange => 2,
        }
    }

    fn of_code(code: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.code() == code)
    }
}

impl core::fmt::Display for AtomStop {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Drift => "the energy of the atoms drifted: they are too fast for the step",
            Self::OutOfRange => "a number of the atoms' step leaves the number range",
        })
    }
}

/// Why an [`AtomBoxParticipant`] was not built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomBoxError {
    /// Fewer than [`ATOM_BOX_MIN_ATOMS`] or more than [`ATOM_BOX_MAX_ATOMS`] places.
    Atoms,
    /// Not one velocity for each place.
    Velocities,
    /// A diameter or a speed that is not positive, or `speed / diameter` outside `2⁻¹⁰` to `2⁶`.
    Clock,
    /// A side below 3.6 or above [`ATOM_BOX_MAX_SIDE`] diameters.
    Side,
    /// More than 4096 cells as wide as the cutoff.
    Room,
    /// A place outside the box.
    Place {
        /// The first such atom
        atom: usize,
    },
    /// Two atoms nearer than 7/8 of a diameter, through a side of the box too.
    Near {
        /// The first atom of the pair
        a: usize,
        /// The second
        b: usize,
    },
    /// An atom faster than [`ATOM_BOX_MAX_SPEED`].
    Fast {
        /// The first such atom
        atom: usize,
    },
    /// More energy than [`ATOM_BOX_MAX_ENERGY`] an atom, in all or in motion alone.
    Hot,
    /// The forces at the start leave the number range. The other limits are there to keep them in.
    OutOfRange,
}

impl core::fmt::Display for AtomBoxError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Atoms => write!(
                f,
                "a box holds {ATOM_BOX_MIN_ATOMS} to {ATOM_BOX_MAX_ATOMS} atoms"
            ),
            Self::Velocities => write!(f, "each atom needs one place and one velocity"),
            Self::Clock => write!(
                f,
                "diameter and speed must be positive and speed / diameter between 2^-10 and 2^6 a second"
            ),
            Self::Side => write!(
                f,
                "each side of the box must be 3.6 to {ATOM_BOX_MAX_SIDE} diameters long"
            ),
            Self::Room => write!(f, "the box has more than 4096 cells as wide as the reach of the atoms"),
            Self::Place { atom } => write!(f, "atom {atom} is outside the box"),
            Self::Near { a, b } => {
                write!(f, "atoms {a} and {b} are nearer than 7/8 of a diameter")
            }
            Self::Fast { atom } => write!(
                f,
                "atom {atom} is faster than {ATOM_BOX_MAX_SPEED} times the unit of speed"
            ),
            Self::Hot => write!(
                f,
                "the atoms hold more energy than {ATOM_BOX_MAX_ENERGY} an atom"
            ),
            Self::OutOfRange => write!(f, "the forces at the start leave the number range"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for AtomBoxError {}

/// Why the atoms were not heated. They are then as they were.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomHeatError {
    /// A factor below 0 or above [`ATOM_BOX_MAX_HEAT`].
    Factor,
    /// An atom would be faster than [`ATOM_BOX_MAX_SPEED`].
    Fast,
    /// The atoms would hold more energy than [`ATOM_BOX_MAX_ENERGY`] an atom.
    Hot,
    /// The box has stopped.
    Stopped(AtomStop),
}

impl AtomHeatError {
    /// The word for the reason, as the WebAssembly package hands it out.
    #[must_use]
    pub const fn word(self) -> &'static str {
        match self {
            Self::Factor => "factor",
            Self::Fast => "fast",
            Self::Hot => "hot",
            Self::Stopped(_) => "stopped",
        }
    }
}

impl core::fmt::Display for AtomHeatError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Factor => write!(f, "the factor must be 0 to {ATOM_BOX_MAX_HEAT}"),
            Self::Fast => write!(f, "an atom would be too fast"),
            Self::Hot => write!(f, "the atoms would be too hot"),
            Self::Stopped(why) => write!(f, "the box has stopped: {why}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for AtomHeatError {}

/// A box of atoms and their state at the start, in metres and metres a second. Places count
/// from the corner of the box.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AtomBoxConfig {
    /// Diameter `σ` of an atom (m): two atoms this far apart have potential energy 0
    pub diameter: Fix128,
    /// What one unit of speed, `√(ε/m)`, is in the world (m/s)
    pub speed: Fix128,
    /// Width, height and depth of the box (m)
    pub sides: Vec3Fix,
    /// Place of each atom (m)
    pub places: Vec<Vec3Fix>,
    /// Velocity of each atom (m/s)
    pub velocities: Vec<Vec3Fix>,
}

type System = VelocityVerlet<LennardJones>;

/// A box of atoms that lives in a [`crate::PhysicsWorld`]. See the module documentation.
#[derive(Clone, Debug)]
pub struct AtomBoxParticipant {
    system: System,
    digest: u64,
    diameter: Fix128,
    speed: Fix128,
    /// Length of a step (s)
    step: Fix128,
    /// 2 for a flat sheet, else 3
    directions: i64,
    owed: Fix128,
    steps: u64,
    heat: Fix128,
    /// Energy at the start
    start: Fix128,
    stop: Option<AtomStop>,
}

impl AtomBoxParticipant {
    /// The box of `config`, with no time owed. It is a flat sheet, whose temperature counts two
    /// directions, if all atoms have the same depth and none moves along it.
    ///
    /// # Errors
    ///
    /// [`AtomBoxError`] for the first limit that is broken.
    pub fn new(config: &AtomBoxConfig) -> Result<Self, AtomBoxError> {
        let n = config.places.len();
        if !(ATOM_BOX_MIN_ATOMS..=ATOM_BOX_MAX_ATOMS).contains(&n) {
            return Err(AtomBoxError::Atoms);
        }
        if config.velocities.len() != n {
            return Err(AtomBoxError::Velocities);
        }
        let step = step_length(config.diameter, config.speed).ok_or(AtomBoxError::Clock)?;
        let over = |v: Vec3Fix, by: Fix128| Vec3Fix::new(v.x / by, v.y / by, v.z / by);
        let potential = atoms()?;
        // a side rounded past an end of its range is that end: the nearest image of an atom is
        // the only one in reach from twice the cutoff on, and not a bit below
        let least = potential.cutoff().double();
        let most = Fix128::from_int(ATOM_BOX_MAX_SIDE);
        let sides = over(config.sides, config.diameter);
        if [sides.x, sides.y, sides.z]
            .iter()
            .any(|l| past(least, *l) || past(*l, most))
        {
            return Err(AtomBoxError::Side);
        }
        let [x, y, z] = [sides.x, sides.y, sides.z].map(|l| l.clamp(least, most));
        let sides = Vec3Fix::new(x, y, z);
        let bounds = PeriodicBox::new(sides).map_err(|_| AtomBoxError::Side)?;
        // at most 36 cells a side
        if bounds.cells(potential.cutoff()).iter().product::<usize>() > 4096 {
            return Err(AtomBoxError::Room);
        }
        let places: Vec<Vec3Fix> = config
            .places
            .iter()
            .map(|x| over(*x, config.diameter))
            .collect();
        if let Some(atom) = places.iter().position(|x| !inside(*x, sides)) {
            return Err(AtomBoxError::Place { atom });
        }
        let near = Fix128::from_ratio(49, 64);
        for b in 1..n {
            for a in 0..b {
                let d = bounds.minimum_image(places[a] - places[b]);
                if d.length_squared() < near {
                    return Err(AtomBoxError::Near { a, b });
                }
            }
        }
        let velocities: Vec<Vec3Fix> = config
            .velocities
            .iter()
            .map(|v| over(*v, config.speed))
            .collect();
        if let Some(atom) = velocities.iter().position(|v| !slow_enough(*v)) {
            return Err(AtomBoxError::Fast { atom });
        }
        let flat = is_flat(&places, &velocities);
        let system = System::new(potential, bounds, places, velocities, vec![Fix128::ONE; n])
            .map_err(|_| AtomBoxError::OutOfRange)?;
        let kinetic = kinetic(system.velocities()).ok_or(AtomBoxError::OutOfRange)?;
        let start = kinetic
            .checked_add(system.potential_energy())
            .ok_or(AtomBoxError::OutOfRange)?;
        if too_hot(kinetic, start, n) {
            return Err(AtomBoxError::Hot);
        }
        let mut made = Self {
            system,
            digest: 0,
            diameter: config.diameter,
            speed: config.speed,
            step,
            directions: if flat { 2 } else { 3 },
            owed: Fix128::ZERO,
            steps: 0,
            heat: Fix128::ZERO,
            start,
            stop: None,
        };
        made.digest = made.digest_of();
        Ok(made)
    }

    /// Multiply every atom's velocity relative to the common drift by `factor`: 0 stops them,
    /// below 1 cools, above 1 heats. The energy it takes goes into [`Self::heat_added`].
    ///
    /// # Errors
    ///
    /// [`AtomHeatError`]; the atoms are then as they were. An atom that would be too fast is
    /// named before a box that would be too hot. Both are asked only of a factor above 1: a
    /// smaller one raises neither, and atoms that drifted a little past a limit can be cooled.
    pub fn heat(&mut self, factor: Fix128) -> Result<(), AtomHeatError> {
        if let Some(why) = self.stop {
            return Err(AtomHeatError::Stopped(why));
        }
        if !(Fix128::ZERO..=Fix128::from_int(ATOM_BOX_MAX_HEAT)).contains(&factor) {
            return Err(AtomHeatError::Factor);
        }
        let drift = self.drift();
        // speeds of a box that runs are at most √(8 · 256) or so: far inside the range
        let velocities: Vec<Vec3Fix> = self
            .system
            .velocities()
            .iter()
            .map(|v| drift + (*v - drift) * factor)
            .collect();
        let hotter = factor > Fix128::ONE;
        if hotter && !velocities.iter().all(|v| slow_enough(*v)) {
            return Err(AtomHeatError::Fast);
        }
        let too_much = AtomHeatError::Hot;
        let before = kinetic(self.system.velocities()).ok_or(too_much)?;
        let after = kinetic(&velocities).ok_or(too_much)?;
        let total = after.checked_add(self.system.potential_energy());
        if hotter && too_hot(after, total.ok_or(too_much)?, velocities.len()) {
            return Err(too_much);
        }
        let heat = self.heat.checked_add(after - before).ok_or(too_much)?;
        self.system.set_velocities(velocities);
        self.heat = heat;
        Ok(())
    }

    /// Place of each atom (m), counted from the corner of the box. A box that has stopped keeps
    /// its last ones.
    #[must_use]
    pub fn places(&self) -> Vec<Vec3Fix> {
        let out = |x: &Vec3Fix| *x * self.diameter;
        self.system.positions().iter().map(out).collect()
    }

    /// Velocity of each atom (m/s).
    #[must_use]
    pub fn velocities(&self) -> Vec<Vec3Fix> {
        let out = |v: &Vec3Fix| *v * self.speed;
        self.system.velocities().iter().map(out).collect()
    }

    /// The atoms in their own units.
    #[must_use]
    pub const fn system(&self) -> &VelocityVerlet<LennardJones> {
        &self.system
    }

    /// Steps taken since it was built.
    #[must_use]
    pub const fn steps(&self) -> u64 {
        self.steps
    }

    /// The length of a step (s), the same for all.
    #[must_use]
    pub const fn step_length(&self) -> Fix128 {
        self.step
    }

    /// The atoms' own clock (s): the lengths of all steps.
    #[must_use]
    pub fn time(&self) -> Fix128 {
        self.step * Fix128::from_int(self.steps as i64)
    }

    /// Time owed to the world (s), less than a step.
    #[must_use]
    pub const fn owed(&self) -> Fix128 {
        self.owed
    }

    /// The steps a world step of `dt` takes, `None` for more than [`ATOM_BOX_MAX_STEPS`]. 0 for a
    /// box that has stopped.
    #[must_use]
    pub fn steps_due(&self, dt: Fix128) -> Option<u64> {
        if self.stop.is_some() {
            return Some(0);
        }
        // the quotient is cut off, never rounded up: its whole part is the number of steps
        let due = (self.owed.checked_add(dt)? / self.step).hi;
        u64::try_from(due)
            .ok()
            .filter(|_| due <= ATOM_BOX_MAX_STEPS)
    }

    /// Kinetic energy of all atoms, the common drift counted.
    #[must_use]
    pub fn kinetic_energy(&self) -> Fix128 {
        self.system.kinetic_energy()
    }

    /// Potential energy of all pairs.
    #[must_use]
    pub const fn potential_energy(&self) -> Fix128 {
        self.system.potential_energy()
    }

    /// The sum of the energies that heating put in, less what cooling took out.
    #[must_use]
    pub const fn heat_added(&self) -> Fix128 {
        self.heat
    }

    /// `2 K / (D (N − 1))`: `K` is the kinetic energy without the common drift, `D` the number
    /// of directions, 2 for a flat sheet and else 3.
    #[must_use]
    pub fn temperature(&self) -> Fix128 {
        let drift = self.drift();
        let twice = self
            .system
            .velocities()
            .iter()
            .fold(Fix128::ZERO, |sum, v| sum + (*v - drift).length_squared());
        let n = self.system.positions().len() as i64;
        twice / Fix128::from_int(self.directions * (n - 1))
    }

    /// The number of directions the atoms move in: 2 for a flat sheet, else 3.
    #[must_use]
    pub const fn directions(&self) -> i64 {
        self.directions
    }

    /// Why the box stopped, `None` while it runs.
    #[must_use]
    pub const fn stopped(&self) -> Option<AtomStop> {
        self.stop
    }

    /// The mean velocity.
    fn drift(&self) -> Vec3Fix {
        let v = self.system.velocities();
        let sum = v.iter().fold(Vec3Fix::ZERO, |sum, v| sum + *v);
        let n = Fix128::from_int(v.len() as i64);
        Vec3Fix::new(sum.x / n, sum.y / n, sum.z / n)
    }

    /// One step, or a stop with the atoms as they were.
    fn advance(&mut self) {
        let mut next = self.system.clone();
        let why = match next.try_step(Fix128::from_ratio(1, STEPS_A_UNIT)) {
            Ok(()) => energy_stop(&next, self.start, self.heat),
            Err(_) => Some(AtomStop::OutOfRange),
        };
        if why.is_some() {
            self.stop = why;
            self.owed = Fix128::ZERO;
            return;
        }
        self.system = next;
        self.owed = self.owed - self.step;
        self.steps += 1;
    }

    fn digest_of(&self) -> u64 {
        let mut h = Fnv::new();
        h.word(self.system.positions().len() as u64);
        h.word(self.directions as u64);
        let l = self.system.periodic_box().lengths();
        // the places in metres hang on the diameter, which `step` holds only over the speed
        h.fix(self.diameter);
        for f in [l.x, l.y, l.z, self.system.potential().cutoff(), self.step] {
            h.fix(f);
        }
        h.word(STEPS_A_UNIT as u64);
        h.0
    }

    fn state_len(&self) -> usize {
        STATE_HEAD + STATE_ATOM * self.system.positions().len()
    }

    /// The payload as the box it describes, or why it describes none.
    fn restored(&self, bytes: &[u8]) -> Result<Self, StateError> {
        let expected = self.state_len();
        if bytes.len() != expected {
            return Err(StateError::Length {
                expected,
                found: bytes.len(),
            });
        }
        let wrong = StateError::InvalidValue;
        let steps = u64_at(bytes, 12);
        let [owed, heat, start, potential] = [20, 36, 52, 68].map(|at| fix_at(bytes, at));
        let code = u32_at(bytes, 84);
        let time = i64::try_from(steps)
            .ok()
            .and_then(|k| self.step.checked_mul(Fix128::from_int(k)));
        let stop = AtomStop::of_code(code);
        if u32_at(bytes, 0) != STATE_VERSION
            || u64_at(bytes, 4) != self.digest
            || time.is_none()
            || (code != 0 && (stop.is_none() || !owed.is_zero()))
            || owed.is_negative()
            || owed >= self.step
        {
            return Err(wrong);
        }
        let (mut places, mut velocities, mut forces) = (Vec::new(), Vec::new(), Vec::new());
        for atom in bytes[STATE_HEAD..].chunks_exact(STATE_ATOM) {
            let at = |k: usize| {
                Vec3Fix::new(
                    fix_at(atom, 48 * k),
                    fix_at(atom, 48 * k + 16),
                    fix_at(atom, 48 * k + 32),
                )
            };
            places.push(at(0));
            velocities.push(at(1));
            forces.push(at(2));
        }
        let sides = self.system.periodic_box().lengths();
        if !places.iter().all(|x| inside(*x, sides))
            || (self.directions == 2 && !is_flat(&places, &velocities))
        {
            return Err(wrong);
        }
        // the forces belong to the places: worked out again, they have the same bits
        let system = self.system.with_atoms(places, velocities);
        let system = system.map_err(|_| wrong)?;
        if system.forces() != forces.as_slice()
            || system.potential_energy() != potential
            || energy_stop(&system, start, heat).is_some()
        {
            return Err(wrong);
        }
        Ok(Self {
            system,
            owed,
            steps,
            heat,
            start,
            stop,
            ..self.clone()
        })
    }
}

/// The potential between two atoms.
fn atoms() -> Result<Truncated<LennardJones>, AtomBoxError> {
    LennardJones::new(Fix128::ONE, Fix128::ONE)
        .and_then(|lj| Truncated::new(lj, Fix128::from_ratio(9, 5), ShiftMode::ForceShift))
        .map_err(|_| AtomBoxError::OutOfRange)
}

/// `diameter / (128 speed)`, rounded once; `None` outside the limits of [`AtomBoxError::Clock`].
fn step_length(diameter: Fix128, speed: Fix128) -> Option<Fix128> {
    if diameter <= Fix128::ZERO || speed <= Fix128::ZERO {
        return None;
    }
    let slowest = speed.checked_mul(Fix128::from_int(1 << 10))?;
    let fastest = diameter.checked_mul(Fix128::from_int(1 << 6))?;
    if slowest < diameter || speed > fastest {
        return None;
    }
    let step = diameter / speed.checked_mul(Fix128::from_int(STEPS_A_UNIT))?;
    (step > Fix128::ZERO).then_some(step)
}

fn inside(x: Vec3Fix, sides: Vec3Fix) -> bool {
    [(x.x, sides.x), (x.y, sides.y), (x.z, sides.z)]
        .iter()
        .all(|(x, l)| !x.is_negative() && x < l)
}

/// Whether all atoms have one depth and no speed along it.
fn is_flat(places: &[Vec3Fix], velocities: &[Vec3Fix]) -> bool {
    places.iter().all(|x| x.z == places[0].z) && velocities.iter().all(|v| v.z.is_zero())
}

/// Whether an atom keeps [`ATOM_BOX_MAX_SPEED`]. The parts first: the square of a part past it
/// could leave the range.
fn slow_enough(v: Vec3Fix) -> bool {
    let most = Fix128::from_int(ATOM_BOX_MAX_SPEED);
    [v.x, v.y, v.z].iter().all(|v| !past(v.abs(), most)) && !past(v.length_squared(), most * most)
}

/// Kinetic energy, `None` when a number leaves the range.
fn kinetic(velocities: &[Vec3Fix]) -> Option<Fix128> {
    velocities.iter().try_fold(Fix128::ZERO, |sum, v| {
        sum.checked_add(v.checked_length_squared()?.half())
    })
}

/// Whether `n` atoms pass [`ATOM_BOX_MAX_ENERGY`] an atom.
fn too_hot(kinetic: Fix128, total: Fix128, n: usize) -> bool {
    kinetic.max(total) > Fix128::from_int(ATOM_BOX_MAX_ENERGY * n as i64)
}

/// Why a box that started with `start` and got `heat` cannot go on with these atoms.
fn energy_stop(system: &System, start: Fix128, heat: Fix128) -> Option<AtomStop> {
    let off = || {
        let now = kinetic(system.velocities())?.checked_add(system.potential_energy())?;
        now.checked_add(-start.checked_add(heat)?)
    };
    let most = Fix128::from_int(system.positions().len() as i64);
    match off() {
        None => Some(AtomStop::OutOfRange),
        Some(off) => (off > most || off < -most).then_some(AtomStop::Drift),
    }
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

impl Participant for AtomBoxParticipant {
    fn kind(&self) -> ParticipantKind {
        ATOM_BOX_PARTICIPANT_KIND
    }

    fn step_rule(&self) -> StepRule {
        StepRule::PerFrame(1)
    }

    fn substep(&mut self, _ctx: &mut SubstepCtx<'_>, h: Fix128) -> Result<(), ParticipantFault> {
        if self.stop.is_some() {
            return Ok(());
        }
        let out = ParticipantFault::OutOfRange;
        let due = self.steps_due(h).filter(|_| !h.is_negative()).ok_or(out)?;
        // known to fit: `steps_due` added the same two numbers
        self.owed = self.owed + h;
        for _ in 0..due {
            if self.stop.is_none() {
                self.advance();
            }
        }
        Ok(())
    }

    fn observe(&self, out: &mut ObservationSink) {
        out.push(ATOM_BOX_OBS_STEPS, Fix128::from_int(self.steps as i64));
        out.push(ATOM_BOX_OBS_OWED, self.owed);
        out.push(ATOM_BOX_OBS_TEMPERATURE, self.temperature());
        let code = self.stop.map_or(0, AtomStop::code);
        out.push(ATOM_BOX_OBS_STOPPED, Fix128::from_int(i64::from(code)));
    }

    fn write_state(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.digest.to_le_bytes());
        out.extend_from_slice(&self.steps.to_le_bytes());
        let potential = self.system.potential_energy();
        for f in [self.owed, self.heat, self.start, potential] {
            put_fix(out, f);
        }
        out.extend_from_slice(&self.stop.map_or(0, AtomStop::code).to_le_bytes());
        let s = &self.system;
        let atoms = s.positions().iter().zip(s.velocities()).zip(s.forces());
        for ((x, v), f) in atoms {
            for v in [x, v, f] {
                for f in [v.x, v.y, v.z] {
                    put_fix(out, f);
                }
            }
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
#[path = "../tests/analytic_atom_box_participant.rs"]
mod analytic_atom_box_participant_oracle;
