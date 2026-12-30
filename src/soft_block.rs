//! A soft block that falls, lands, slides and comes to rest as a resident of a
//! [`crate::PhysicsWorld`]: a co-rotated elastic solid on a flat ground with friction, solved
//! directly once a frame.
//!
//! # MODEL: co-rotated linear elasticity on tetrahedra, backward Euler, Coulomb contact
//!
//! - **方程式 (equations)**: the block is `nx × ny × nz` cubes of six tetrahedra that share the
//!   cube's diagonal. An element with deformation gradient `F` and rotation `R` has the stress
//!   `R (2μ ε + λ tr(ε) I)`, `ε = sym(Rᵀ F) − I` (Müller and Gross, Graphics Interface 2004),
//!   `μ = E / (2(1+ν))`, `λ = Eν / ((1+ν)(1−2ν))`. A step of `h = 1/60 s` holds the rotations and
//!   solves for the displacement `d` of the step
//!   `(M/h² + (1 + β/h) K') d = M (v/h + g) + f(x) + r`, `x' = x + d`, `v' = d / h`: backward
//!   Euler with lumped mass `M`, turned stiffness `K'`, elastic force `f` and damping `β K'`. The
//!   matrix is factorised as `L D Lᵀ` in its band; there is no iteration and no tolerance. The
//!   push `r` of the ground keeps Signorini's and Coulomb's conditions at the end of the step on
//!   the matrix condensed to the touching vertices, by [`SOFT_BLOCK_SWEEPS`] Gauss-Seidel sweeps
//!   that begin at the last step's push (Duriez et al., IEEE TVCG 12(1), 2006).
//!   `R` is the polar factor of `F`; where `F` is flat or inside out it is the proper rotation
//!   nearest to `F`, the largest eigenvector of Horn's matrix (JOSA A 4(4), 1987).
//! - **単位 (units)**: SI: m, s, kg, N, Pa.
//! - **保存則 (conservation)**: linear momentum in the air to rounding, as the elastic forces of an
//!   element add up to zero exactly. Angular momentum is **not** kept: the rotations are frozen
//!   over a step. A free spin of 20 rad/s drifts by up to 1.4 % in a second; a poke of 10 m/s at
//!   one corner in the air can cost a single cube half of it. Backward Euler takes energy out,
//!   more of it for stiff blocks: a stiff block bounces less than a real one.
//! - **適用範囲 (range)**: [`SoftBlockError`] lists the limits. The block's weight must not press
//!   it flat: `ρ |g| H ≤ E/2`, `H` its longest side, checked before every step because the gravity
//!   is the world's. Every pivot of the factorisation is at least the lightest `M/h²` less the
//!   rounding, which is below `7·10⁻⁵` of it for every block within the limits (proven from the
//!   band and the largest entry, for `L` divided by the pivot and not multiplied by a cut
//!   reciprocal).
//! - **近似 (approximations)**: constant strain in an element; small strain in the turned frame.
//!   After the fixed sweeps a touching vertex can stay a little below the ground, and the answer
//!   depends on the order in which they take the vertices: in the tilted landing of the tests, at
//!   step 20, by 0.8·10⁻⁶ m at the middle and up to 1.7·10⁻⁶ m at a vertex. A block that is
//!   more than one cube thick everywhere has at most as many touching vertices in a step as its
//!   largest face, the deepest first; a soft one that lands fast goes deeper for a few steps. All
//!   tetrahedra lean the same way, so a block dropped flat drifts a little to the side. A block
//!   thrown into a wild shape (every vertex moved by about a cell) can settle in a wrong one.
//! - **検証 (validation)**: `tests/analytic_soft_block.rs`.
//! - **段 (tiers)**: L0 only.
//!
//! # What it does not do
//!
//! Bodies, water and other blocks don't touch it, nor does it touch itself. No vertex can be held
//! and nothing tears.
//!
//! # Beside the other soft solids of this crate
//!
//! [`crate::dynamic_fem`] has an average-acceleration step with conjugate gradients: more exact
//! for ringing solids, but its time depends on the scene, its ground has no friction, and a block
//! that lands with steps of 1/60 s can fly apart. [`crate::deformable`] projects constraints; at
//! the few substeps a page can pay it is far softer than its material.

use crate::math::{Fix128, Mat3Fix, Vec3Fix};
use crate::math_util::past;
use crate::vehicle::Fnv;
use crate::world_participant::{
    ObservationSink, Participant, ParticipantFault, ParticipantKind, StateError, StepRule,
    SubstepCtx,
};

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

/// Snapshot tag of [`SoftBlockParticipant`]: the ASCII code `SOFT`, big endian.
pub const SOFT_BLOCK_PARTICIPANT_KIND: ParticipantKind =
    ParticipantKind::new(u32::from_be_bytes(*b"SOFT"));

/// Observation channel of [`SoftBlockParticipant`]: steps taken.
pub const SOFT_BLOCK_OBS_STEPS: u32 = 0;
/// Observation channel of [`SoftBlockParticipant`]: the time still owed (s).
pub const SOFT_BLOCK_OBS_OWED: u32 = 1;
/// Observation channel of [`SoftBlockParticipant`]: height of the lowest vertex over the ground
/// (m), negative below it.
pub const SOFT_BLOCK_OBS_LOWEST: u32 = 2;

/// Steps in a second. The clock counts a step as [`SoftBlockParticipant::clock_step`].
pub const SOFT_BLOCK_RATE: i64 = 60;
/// Sweeps over the touching vertices in a step.
pub const SOFT_BLOCK_SWEEPS: usize = 30;
/// The most cubes along a side.
pub const SOFT_BLOCK_MAX_SIDE: usize = 16;
/// The farthest a corner of the block may be placed from the origin along an axis (m).
pub const SOFT_BLOCK_MAX_START: i64 = 1000;
/// The farthest a vertex may get along an axis (m).
pub const SOFT_BLOCK_MAX_PLACE: i64 = 1 << 20;
/// The largest velocity component of a vertex (m/s).
pub const SOFT_BLOCK_MAX_SPEED: i64 = 1000;
/// The largest velocity component of a poke (m/s).
pub const SOFT_BLOCK_MAX_POKE: i64 = 10;
/// The largest gravity component (m/s²).
pub const SOFT_BLOCK_MAX_GRAVITY: i64 = 1000;

/// The largest Poisson's ratio: the 64-bit float nearest to 0.45. It lies above 9/20, so the
/// number is taken whether it comes as a float or as that quotient.
const MOST_POISSON: Fix128 = Fix128::from_raw(0, 0x7333_3333_3333_3400);
/// The longest damping time (s): the 64-bit float nearest to 0.1, above 1/10 likewise.
const MOST_DAMPING: Fix128 = Fix128::from_raw(0, 0x1999_9999_9999_9a00);

/// The most an edge may be longer than at rest, along an axis.
const MAX_STRETCH: i64 = 1024;
/// The largest component of a push (N).
const MAX_PUSH: i64 = 1 << 50;
/// Below this determinant the rotation is Horn's.
const DET_FLOOR: Fix128 = Fix128::from_raw(0, 1 << 44);
const POLAR_STEPS: u32 = 64;
/// Rounds of plane turns in [`nearest_rotation`]; a 4×4 matrix settles in five or six.
const HORN_ROUNDS: usize = 8;

/// Payload layout version.
const STATE_VERSION: u32 = 1;
/// Bytes before the vertices: version, digest, step count, owed time.
const STATE_HEAD: usize = 4 + 8 + 8 + 16;
/// Bytes of a vertex: place, velocity, push.
const STATE_VERTEX: usize = 9 * 16;

type Triple = [Fix128; 3];
const NOUGHT: Triple = [Fix128::ZERO; 3];

/// Why a [`SoftBlockParticipant`] was not built, not poked or not stepped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SoftBlockError {
    /// A side of no cube or of more than [`SOFT_BLOCK_MAX_SIDE`].
    Size,
    /// The cube is not between 5 mm and 1 m.
    Cell,
    /// The corner is below the ground, or it or the ground is farther out than
    /// [`SOFT_BLOCK_MAX_START`].
    Place,
    /// Young's modulus is outside 10⁴ to 10⁷ Pa.
    Young,
    /// Poisson's ratio is outside 0 to 0.45.
    Poisson,
    /// The density is outside 10 to 5000 kg/m³.
    Density,
    /// The damping time is outside 0 to 0.1 s.
    Damping,
    /// The friction is outside 0 to 1.
    Friction,
    /// The weight would press the block flat: `ρ |g| H > E/2`, `H` the longest side; or a
    /// component of the gravity is over [`SOFT_BLOCK_MAX_GRAVITY`].
    Weight,
    /// The radius of a poke is not between 0 and [`SOFT_BLOCK_MAX_START`], or a component of its
    /// velocity is over [`SOFT_BLOCK_MAX_POKE`].
    Poke,
    /// No vertex lies within the radius of the poke.
    Missed,
    /// A vertex would get farther than [`SOFT_BLOCK_MAX_PLACE`], faster than
    /// [`SOFT_BLOCK_MAX_SPEED`] or be pushed with more than `2⁵⁰ N`.
    OutOfRange,
    /// An edge is more than 1024 cells long.
    Torn,
    /// A pivot of the factorisation is not positive.
    Pivot,
}

impl core::fmt::Display for SoftBlockError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Size => write!(f, "a side needs 1 to {SOFT_BLOCK_MAX_SIDE} cubes"),
            Self::Cell => f.write_str("a cube must measure 5 mm to 1 m"),
            Self::Place => write!(
                f,
                "the block must start on or above the ground, within {SOFT_BLOCK_MAX_START} m of the origin"
            ),
            Self::Young => f.write_str("Young's modulus is outside 1e4 to 1e7 Pa"),
            Self::Poisson => f.write_str("Poisson's ratio is outside 0 to 0.45"),
            Self::Density => f.write_str("the density is outside 10 to 5000 kg/m3"),
            Self::Damping => f.write_str("the damping time is outside 0 to 0.1 s"),
            Self::Friction => f.write_str("the friction is outside 0 to 1"),
            Self::Weight => f.write_str(
                "the soft block is too soft for its weight: density times gravity times its longest side is more than half of Young's modulus",
            ),
            Self::Poke => write!(
                f,
                "a poke needs a radius of 0 to {SOFT_BLOCK_MAX_START} m and at most {SOFT_BLOCK_MAX_POKE} m/s along each axis"
            ),
            Self::Missed => f.write_str("no vertex lies within the radius of the poke"),
            Self::OutOfRange => write!(
                f,
                "a vertex would be over {SOFT_BLOCK_MAX_PLACE} m out or faster than {SOFT_BLOCK_MAX_SPEED} m/s"
            ),
            Self::Torn => write!(f, "an edge is longer than {MAX_STRETCH} cells"),
            Self::Pivot => f.write_str("a pivot of the factorisation is not positive"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for SoftBlockError {}

/// The settings of a [`SoftBlockParticipant`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SoftBlockConfig {
    /// Cubes along x, y and z.
    pub cubes: [usize; 3],
    /// Side of a cube (m).
    pub cell: Fix128,
    /// The corner with the smallest coordinates at the start (m).
    pub corner: Vec3Fix,
    /// Height of the ground, a plane with its normal along +y (m).
    pub ground: Fix128,
    /// Young's modulus (Pa).
    pub young: Fix128,
    /// Poisson's ratio, up to the 64-bit float nearest to 0.45.
    pub poisson: Fix128,
    /// Density (kg/m³).
    pub density: Fix128,
    /// Damping time `β`: the damping is `β` times the stiffness (s); up to the 64-bit float
    /// nearest to 0.1.
    pub damping: Fix128,
    /// Coulomb's friction with the ground, sticking and sliding alike.
    pub friction: Fix128,
}

/// How a block of `cubes` is numbered and what its step works on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    /// The axes from the shortest side to the longest, equal ones in the order x, y, z.
    axes: [usize; 3],
    /// Vertices along `axes`.
    sides: [usize; 3],
    /// Entries of the matrix beside the diagonal in a row.
    pub(crate) band: usize,
    /// Touching vertices taken in a step at most.
    pub(crate) most_touching: usize,
}

impl Layout {
    pub(crate) fn of(cubes: [usize; 3]) -> Self {
        let mut axes = [0, 1, 2];
        axes.sort_by_key(|&a| cubes[a]);
        let sides = axes.map(|a| cubes[a] + 1);
        let thin = cubes[axes[0]] == 1;
        Self {
            axes,
            sides,
            band: 3 * (sides[0] * sides[1] + sides[0] + 1) + 2,
            most_touching: sides[1] * sides[2] * if thin { sides[0] } else { 1 },
        }
    }

    pub(crate) fn vertices(&self) -> usize {
        self.sides[0] * self.sides[1] * self.sides[2]
    }

    /// What a step counts at the most: elements; products of the factorisation, of the columns
    /// of the touching vertices, of what a push at one moves at another; and of the sweeps. A
    /// column costs the more the earlier its vertex is numbered, so the first ones are taken to
    /// touch, as when a block stands on its smallest end.
    #[cfg(any(feature = "wasm", test))]
    pub(crate) fn most_work(&self) -> [u64; 5] {
        let rows = 3 * self.vertices();
        let band = self.band.min(rows);
        let elements = 6 * self.sides.iter().map(|n| n - 1).product::<usize>();
        // the counts of the largest block leave 32 bits
        let [rows, band, elements] = [rows, band, elements].map(|n| n as u64);
        let most = self.most_touching as u64;
        let (columns, pairs) = (0..most).fold((0, 0), |(columns, pairs), v| {
            let below = 3 * (rows - 3 * v);
            (columns + below * band, pairs + below * (3 * v + 2))
        });
        let pushes = 3 * most;
        [
            elements,
            band * band * (3 * rows - 2 * band) / 6,
            columns,
            pairs,
            SOFT_BLOCK_SWEEPS as u64 * pushes * pushes,
        ]
    }

    /// The longest side outermost, so that the band is the narrowest.
    fn index(&self, at: [usize; 3]) -> usize {
        let [a, b, c] = self.axes.map(|axis| at[axis]);
        (c * self.sides[1] + b) * self.sides[0] + a
    }
}

/// One tetrahedron: the way from the cube's low corner along `axes` to its high corner.
#[derive(Clone, Copy, Debug)]
struct Element {
    vertices: [usize; 4],
    axes: [usize; 3],
}

/// What moves.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Motion {
    places: Vec<Triple>,
    velocities: Vec<Triple>,
    /// Push of the ground (N) in the last step; the next step's sweeps begin with it.
    pushes: Vec<Triple>,
}

/// A soft block that advances inside the world's step (see the module's MODEL).
///
/// # Scheduling
///
/// Once a world step ([`StepRule::PerFrame`]`(1)`) with the whole width of the step. It keeps its
/// own clock in steps of [`Self::clock_step`], the 64-bit float nearest to 1/60 s: world steps of
/// 1/60 s take exactly one each, others the whole steps that fit, and what is left over is owed.
///
/// # Snapshot payload
///
/// Little endian: `version: u32` (1), `digest: u64`, steps (`u64`), owed time; for each vertex its
/// place, velocity and the last push of the ground. The digest is FNV-1a 64 over cubes, cell,
/// ground and material. [`Participant::check_state`] refuses a payload of another length, version
/// or digest, an owed time outside a step, places and velocities beyond their limits and a push
/// that pulls or is beyond `2⁵⁰ N`.
#[derive(Clone, Debug)]
pub struct SoftBlockParticipant {
    config: SoftBlockConfig,
    layout: Layout,
    elements: Vec<Element>,
    masses: Vec<Fix128>,
    /// Lamé's constants λ and μ (Pa).
    lame: [Fix128; 2],
    motion: Motion,
    owed: Fix128,
    steps: u64,
    step_limit: u64,
    digest: u64,
}

fn dot(a: &Triple, b: &Triple) -> Fix128 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn less(a: &Triple, b: &Triple) -> Triple {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn within(values: &Triple, most: i64) -> bool {
    let most = Fix128::from_int(most);
    values.iter().all(|v| (-most..=most).contains(v))
}

impl SoftBlockParticipant {
    /// The block `config` describes, at rest.
    ///
    /// # Errors
    ///
    /// [`SoftBlockError`] says which limit was not kept. The weight is not checked here: the
    /// gravity is the world's ([`Self::check_weight`]).
    pub fn new(config: &SoftBlockConfig) -> Result<Self, SoftBlockError> {
        let ratio = Fix128::from_ratio;
        let whole = Fix128::from_int;
        if !config
            .cubes
            .iter()
            .all(|n| (1..=SOFT_BLOCK_MAX_SIDE).contains(n))
        {
            return Err(SoftBlockError::Size);
        }
        if !(ratio(1, 200)..=Fix128::ONE).contains(&config.cell) {
            return Err(SoftBlockError::Cell);
        }
        let corner = [config.corner.x, config.corner.y, config.corner.z];
        if !within(&corner, SOFT_BLOCK_MAX_START)
            || !within(&[config.ground; 3], SOFT_BLOCK_MAX_START)
            || corner[1] < config.ground
        {
            return Err(SoftBlockError::Place);
        }
        if !(whole(10_000)..=whole(10_000_000)).contains(&config.young) {
            return Err(SoftBlockError::Young);
        }
        if !(Fix128::ZERO..=MOST_POISSON).contains(&config.poisson) {
            return Err(SoftBlockError::Poisson);
        }
        if !(whole(10)..=whole(5000)).contains(&config.density) {
            return Err(SoftBlockError::Density);
        }
        if !(Fix128::ZERO..=MOST_DAMPING).contains(&config.damping) {
            return Err(SoftBlockError::Damping);
        }
        if !(Fix128::ZERO..=Fix128::ONE).contains(&config.friction) {
            return Err(SoftBlockError::Friction);
        }

        let layout = Layout::of(config.cubes);
        let count = layout.vertices();
        let [nx, ny, nz] = config.cubes;
        let mut places = vec![NOUGHT; count];
        let mut elements = Vec::with_capacity(6 * nx * ny * nz);
        let mut shares = vec![0_i64; count];
        for (i, j, k) in grid([nx + 1, ny + 1, nz + 1]) {
            let at = [i, j, k];
            places[layout.index(at)] =
                [0, 1, 2].map(|c| corner[c] + config.cell * whole(at[c] as i64));
        }
        for (i, j, k) in grid(config.cubes) {
            for axes in [
                [0, 1, 2],
                [0, 2, 1],
                [1, 0, 2],
                [1, 2, 0],
                [2, 0, 1],
                [2, 1, 0],
            ] {
                let mut at = [i, j, k];
                let mut vertices = [layout.index(at); 4];
                for (vertex, axis) in vertices[1..].iter_mut().zip(axes) {
                    at[axis] += 1;
                    *vertex = layout.index(at);
                }
                for &v in &vertices {
                    shares[v] += 1;
                }
                elements.push(Element { vertices, axes });
            }
        }
        // a quarter of a tetrahedron, a sixth of the cube each
        let share = config.density * (config.cell * config.cell * config.cell) / whole(24);
        let nu = config.poisson;
        let mu = config.young / (Fix128::ONE + nu).double();
        let lambda = config.young * nu / ((Fix128::ONE + nu) * (Fix128::ONE - nu.double()));
        Ok(Self {
            config: *config,
            layout,
            elements,
            masses: shares.iter().map(|&n| share * whole(n)).collect(),
            lame: [lambda, mu],
            motion: Motion {
                places,
                velocities: vec![NOUGHT; count],
                pushes: vec![NOUGHT; count],
            },
            owed: Fix128::ZERO,
            steps: 0,
            step_limit: u64::MAX,
            digest: digest_of(config),
        })
    }

    /// Refuse a world step that asks for more than `limit` steps of the block
    /// ([`ParticipantFault::OutOfRange`], nothing moves).
    #[must_use]
    pub fn with_step_limit(mut self, limit: u64) -> Self {
        self.step_limit = limit;
        self
    }

    /// The time the clock counts for a step (s): the 64-bit float nearest to 1/60.
    #[must_use]
    pub const fn clock_step() -> Fix128 {
        Fix128::from_raw(0, 0x0444_4444_4444_4440)
    }

    /// Steps a world step of width `h` would take now, `None` when `h` is negative or the count
    /// leaves the number range.
    #[must_use]
    pub fn steps_due(&self, h: Fix128) -> Option<u64> {
        if h.is_negative() {
            return None;
        }
        let quotient = self.owed.checked_add(h)? / Self::clock_step();
        // a quotient past the range is given as the largest number
        if quotient.hi == i64::MAX {
            return None;
        }
        u64::try_from(quotient.hi).ok()
    }

    /// Whether the block can stand under `gravity` (m/s²): `ρ |g| H ≤ E/2` with its longest side
    /// `H`.
    ///
    /// # Errors
    ///
    /// [`SoftBlockError::Weight`]
    pub fn check_weight(&self, gravity: Vec3Fix) -> Result<(), SoftBlockError> {
        let c = &self.config;
        let longest = c.cubes[self.layout.axes[2]] as i64;
        let fits = within(&[gravity.x, gravity.y, gravity.z], SOFT_BLOCK_MAX_GRAVITY) && {
            let pressed = c.density * c.cell * Fix128::from_int(longest) * gravity.length();
            !past(pressed, c.young.half())
        };
        fits.then_some(()).ok_or(SoftBlockError::Weight)
    }

    /// Add `velocity` (m/s) to every vertex within `radius` (m) of `centre`; gives their number.
    ///
    /// # Errors
    ///
    /// [`SoftBlockError`]; the block is then as it was.
    pub fn poke(
        &mut self,
        centre: Vec3Fix,
        radius: Fix128,
        velocity: Vec3Fix,
    ) -> Result<usize, SoftBlockError> {
        let centre = [centre.x, centre.y, centre.z];
        let velocity = [velocity.x, velocity.y, velocity.z];
        let reach = Fix128::ZERO..=Fix128::from_int(SOFT_BLOCK_MAX_START);
        if !reach.contains(&radius)
            || !within(&centre, SOFT_BLOCK_MAX_PLACE)
            || !within(&velocity, SOFT_BLOCK_MAX_POKE)
        {
            return Err(SoftBlockError::Poke);
        }
        let mut velocities = self.motion.velocities.clone();
        let mut poked = 0;
        for (v, place) in velocities.iter_mut().zip(&self.motion.places) {
            let away = less(place, &centre);
            if dot(&away, &away) > radius * radius {
                continue;
            }
            for (v, add) in v.iter_mut().zip(velocity) {
                *v = *v + add;
            }
            if !within(v, SOFT_BLOCK_MAX_SPEED) {
                return Err(SoftBlockError::OutOfRange);
            }
            poked += 1;
        }
        if poked == 0 {
            return Err(SoftBlockError::Missed);
        }
        self.motion.velocities = velocities;
        Ok(poked)
    }

    /// The settings it was built from.
    #[must_use]
    pub fn config(&self) -> &SoftBlockConfig {
        &self.config
    }

    /// The number of vertex `(i, j, k)`, `None` outside the block.
    #[must_use]
    pub fn vertex(&self, at: [usize; 3]) -> Option<usize> {
        let inside = at.iter().zip(self.config.cubes).all(|(&a, n)| a <= n);
        inside.then(|| self.layout.index(at))
    }

    /// The places of the vertices (m).
    pub fn places(&self) -> impl ExactSizeIterator<Item = Vec3Fix> + '_ {
        self.motion
            .places
            .iter()
            .map(|p| Vec3Fix::new(p[0], p[1], p[2]))
    }

    /// The velocities of the vertices (m/s).
    pub fn velocities(&self) -> impl ExactSizeIterator<Item = Vec3Fix> + '_ {
        let velocities = self.motion.velocities.iter();
        velocities.map(|v| Vec3Fix::new(v[0], v[1], v[2]))
    }

    /// What the ground pushed each vertex with in the last step (N).
    pub fn pushes(&self) -> impl ExactSizeIterator<Item = Vec3Fix> + '_ {
        self.motion
            .pushes
            .iter()
            .map(|p| Vec3Fix::new(p[0], p[1], p[2]))
    }

    /// The masses of the vertices (kg).
    #[must_use]
    pub fn masses(&self) -> &[Fix128] {
        &self.masses
    }

    /// The outer triangles, three vertex numbers each, anticlockwise seen from outside.
    #[must_use]
    pub fn surface(&self) -> Vec<[usize; 3]> {
        let cubes = self.config.cubes;
        let mut triangles = Vec::new();
        for normal in 0..3 {
            let (a, b) = ((normal + 1) % 3, (normal + 2) % 3);
            for (p, q, _) in grid([cubes[a], cubes[b], 1]) {
                for far in [false, true] {
                    let corner = |da: usize, db: usize| {
                        let mut at = [0; 3];
                        at[normal] = if far { cubes[normal] } else { 0 };
                        at[a] = p + da;
                        at[b] = q + db;
                        self.layout.index(at)
                    };
                    let [low, along, high, up] =
                        [corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)];
                    if far {
                        triangles.extend([[low, along, high], [low, high, up]]);
                    } else {
                        triangles.extend([[low, high, along], [low, up, high]]);
                    }
                }
            }
        }
        triangles
    }

    /// World time not yet taken as a step (s), in `[0, clock step)`.
    #[must_use]
    pub fn owed(&self) -> Fix128 {
        self.owed
    }

    /// Steps taken.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// The motion after one step under `gravity`.
    fn advanced(&self, from: &Motion, gravity: &Triple) -> Result<Motion, SoftBlockError> {
        let (mut matrix, mut right) = self.elastic(from)?;
        let rate = Fix128::from_int(SOFT_BLOCK_RATE);
        let rate2 = Fix128::from_int(SOFT_BLOCK_RATE * SOFT_BLOCK_RATE);
        for (p, &mass) in self.masses.iter().enumerate() {
            for c in 0..3 {
                matrix.add(3 * p + c, 3 * p + c, mass * rate2);
                right[3 * p + c] =
                    right[3 * p + c] + mass * (from.velocities[p][c] * rate + gravity[c]);
            }
        }
        let factors = matrix.factorised().ok_or(SoftBlockError::Pivot)?;
        factors.forward(&mut right, 0);
        let mut free = right.clone();
        factors.backward(&mut free);

        let touching = self.touching(from, &free);
        let mut pushes = vec![NOUGHT; from.places.len()];
        let mut moved = right;
        if touching.is_empty() {
            moved = free;
        } else {
            self.push_back(from, &factors, &free, &touching, &mut pushes, &mut moved);
            factors.backward(&mut moved);
        }
        if !pushes.iter().all(|p| within(p, MAX_PUSH)) {
            return Err(SoftBlockError::OutOfRange);
        }

        let mut next = Motion {
            places: from.places.clone(),
            velocities: Vec::with_capacity(from.places.len()),
            pushes,
        };
        for (place, d) in next.places.iter_mut().zip(moved.chunks_exact(3)) {
            let velocity = [d[0] * rate, d[1] * rate, d[2] * rate];
            for (x, d) in place.iter_mut().zip(d) {
                *x = *x + *d;
            }
            if !within(place, SOFT_BLOCK_MAX_PLACE) || !within(&velocity, SOFT_BLOCK_MAX_SPEED) {
                return Err(SoftBlockError::OutOfRange);
            }
            next.velocities.push(velocity);
        }
        Ok(next)
    }

    /// The turned stiffness with its damping, and the elastic forces where the block is.
    fn elastic(&self, from: &Motion) -> Result<(Band, Vec<Fix128>), SoftBlockError> {
        let cell = self.config.cell;
        let [lambda, mu] = self.lame;
        // with gradients of the unit cube: a force has cell²/6 before it, a stiffness cell/6
        let six = Fix128::from_int(6);
        let area = cell * cell / six;
        let damped = Fix128::ONE + self.config.damping * Fix128::from_int(SOFT_BLOCK_RATE);
        let stiff = [lambda, mu].map(|l| l * cell / six * damped);
        let most = cell * Fix128::from_int(MAX_STRETCH);
        let mut matrix = Band::new(3 * from.places.len(), self.layout.band);
        let mut forces = vec![Fix128::ZERO; 3 * from.places.len()];
        for element in &self.elements {
            let place = element.vertices.map(|v| from.places[v]);
            // F, column by column: the edge that runs along an axis at rest, by its length
            let mut f = [NOUGHT; 3];
            for (n, &axis) in element.axes.iter().enumerate() {
                let edge = less(&place[n + 1], &place[n]);
                if !edge.iter().all(|e| (-most..=most).contains(e)) {
                    return Err(SoftBlockError::Torn);
                }
                f[axis] = edge.map(|e| e / cell);
            }
            let r = rotation(&f);

            // Rᵀ F, then the stress in the turned frame
            let q = f.map(|f| [dot(&r[0], &f), dot(&r[1], &f), dot(&r[2], &f)]);
            let stretch = q[0][0] + q[1][1] + q[2][2] - Fix128::from_int(3);
            let mut stress = [NOUGHT; 3];
            for (c, row) in stress.iter_mut().enumerate() {
                for (d, s) in row.iter_mut().enumerate() {
                    *s = mu * (q[d][c] + q[c][d]);
                }
                row[c] = row[c] - mu.double() + lambda * stretch;
            }
            // force over the face an axis stands on; what one vertex gets the next one gives
            let faces = element.axes.map(|axis| {
                let s = &stress[axis];
                [0, 1, 2].map(|c| area * (r[0][c] * s[0] + r[1][c] * s[1] + r[2][c] * s[2]))
            });
            for (n, face) in faces.iter().enumerate() {
                let (low, high) = (3 * element.vertices[n], 3 * element.vertices[n + 1]);
                for (c, &push) in face.iter().enumerate() {
                    forces[low + c] = forces[low + c] + push;
                    forces[high + c] = forces[high + c] - push;
                }
            }

            let [a, b, c] = element.axes.map(|axis| r[axis]);
            let gradients = [less(&NOUGHT, &a), less(&a, &b), less(&b, &c), c];
            for (i, &p) in element.vertices.iter().enumerate() {
                let by_lambda = gradients[i].map(|g| stiff[0] * g);
                let by_mu = gradients[i].map(|g| stiff[1] * g);
                for (j, &q) in element.vertices.iter().enumerate() {
                    if q > p {
                        continue;
                    }
                    let across = dot(&by_mu, &gradients[j]);
                    for c in 0..3 {
                        for d in 0..if q == p { c + 1 } else { 3 } {
                            let mut k = by_lambda[c] * gradients[j][d] + by_mu[d] * gradients[j][c];
                            if c == d {
                                k = k + across;
                            }
                            matrix.add(3 * p + c, 3 * q + d, k);
                        }
                    }
                }
            }
        }
        Ok((matrix, forces))
    }

    /// The vertices that would end below the ground and those it pushed in the last step, at most
    /// [`Layout::most_touching`], the deepest first, equal ones by number; given by number.
    fn touching(&self, from: &Motion, free: &[Fix128]) -> Vec<usize> {
        let height = |p: usize| from.places[p][1] - self.config.ground + free[3 * p + 1];
        let mut found: Vec<usize> = (0..from.places.len())
            .filter(|&p| from.pushes[p][1] > Fix128::ZERO || height(p).is_negative())
            .collect();
        if found.len() > self.layout.most_touching {
            found.sort_by_key(|&p| (height(p), p));
            found.truncate(self.layout.most_touching);
            found.sort_unstable();
        }
        found
    }

    /// The push of the ground on the `touching` vertices, written into `pushes` and added to the
    /// half solved right side `half`.
    fn push_back(
        &self,
        from: &Motion,
        factors: &Factors,
        free: &[Fix128],
        touching: &[usize],
        pushes: &mut [Triple],
        half: &mut [Fix128],
    ) {
        let n = 3 * touching.len();
        let unknown = |i: usize| 3 * touching[i / 3] + i % 3;
        let columns: Vec<Vec<Fix128>> = (0..n)
            .map(|i| {
                let mut column = vec![Fix128::ZERO; free.len()];
                column[unknown(i)] = Fix128::ONE;
                factors.forward(&mut column, unknown(i));
                column
            })
            .collect();
        // what a push at one vertex moves at another
        let mut yields = vec![Fix128::ZERO; n * n];
        for (i, column) in columns.iter().enumerate() {
            let first = unknown(i);
            let scaled: Vec<Fix128> = column[first..]
                .iter()
                .zip(&factors.inverse[first..])
                .map(|(y, d)| *y * *d)
                .collect();
            for (j, other) in columns[..=i].iter().enumerate() {
                let sum = scaled
                    .iter()
                    .zip(&other[first..])
                    .fold(Fix128::ZERO, |sum, (a, b)| sum + *a * *b);
                yields[i * n + j] = sum;
                yields[j * n + i] = sum;
            }
        }
        // where a vertex goes without a push: its height, and its way along the ground
        let gaps: Vec<Fix128> = (0..n)
            .map(|i| {
                let d = free[unknown(i)];
                if i % 3 == 1 {
                    from.places[touching[i / 3]][1] - self.config.ground + d
                } else {
                    d
                }
            })
            .collect();
        let mut push: Vec<Fix128> = (0..n)
            .map(|i| from.pushes[touching[i / 3]][i % 3])
            .collect();
        let gains: Vec<[Fix128; 2]> = (0..touching.len())
            .map(|t| {
                let own = |c: usize| yields[(3 * t + c) * (n + 1)];
                [Fix128::ONE / own(1), Fix128::ONE / own(0).max(own(2))]
            })
            .collect();
        let gap = |push: &[Fix128], i: usize| {
            yields[i * n..(i + 1) * n]
                .iter()
                .zip(push)
                .fold(gaps[i], |sum, (w, p)| sum + *w * *p)
        };
        for _ in 0..SOFT_BLOCK_SWEEPS {
            for (t, gain) in gains.iter().enumerate() {
                let [x, y, z] = [3 * t, 3 * t + 1, 3 * t + 2];
                push[y] = (push[y] - gap(&push, y) * gain[0]).max(Fix128::ZERO);
                let along = [x, z].map(|i| push[i] - gap(&push, i) * gain[1]);
                [push[x], push[z]] = held(along, self.config.friction * push[y]);
            }
        }
        for (i, (column, &p)) in columns.iter().zip(&push).enumerate() {
            pushes[touching[i / 3]][i % 3] = p;
            let first = unknown(i);
            for (h, y) in half[first..].iter_mut().zip(&column[first..]) {
                *h = *h + *y * p;
            }
        }
    }

    fn state_len(&self) -> usize {
        STATE_HEAD + STATE_VERTEX * self.masses.len()
    }
}

/// Every `(i, j, k)` below `n`.
fn grid(n: [usize; 3]) -> impl Iterator<Item = (usize, usize, usize)> {
    (0..n[0] * n[1] * n[2]).map(move |c| (c % n[0], c / n[0] % n[1], c / (n[0] * n[1])))
}

/// `along`, shortened to `limit` when it is longer.
fn held(along: [Fix128; 2], limit: Fix128) -> [Fix128; 2] {
    let [a, b] = along.map(Fix128::abs);
    let (long, short) = if a >= b { (a, b) } else { (b, a) };
    if long.is_zero() {
        return along;
    }
    // the longer side taken out: squares of small pushes keep their digits, large ones fit
    let slope = short / long;
    let length = long * (Fix128::ONE + slope * slope).sqrt();
    if length <= limit {
        return along;
    }
    along.map(|p| p / length * limit)
}

/// The rotation of a deformation given by columns, by columns.
fn rotation(f: &[Triple; 3]) -> [Triple; 3] {
    let column = |c: &Triple| Vec3Fix::new(c[0], c[1], c[2]);
    let matrix = Mat3Fix::from_cols(column(&f[0]), column(&f[1]), column(&f[2]));
    matrix.polar_rotation(DET_FLOOR, POLAR_STEPS).map_or_else(
        |_| nearest_rotation(f),
        |r| [r.col0, r.col1, r.col2].map(|c| [c.x, c.y, c.z]),
    )
}

/// The proper rotation nearest to `f`, both by columns: the unit quaternion `q` with the largest
/// `qᵀ N q = tr(R(q)ᵀ F)`, found by plane turns on `N`. Of equally large ones the first in the
/// order of the turned axes is taken, so a matrix of zeros gives no turn.
fn nearest_rotation(f: &[Triple; 3]) -> [Triple; 3] {
    let large = f.iter().flatten().fold(Fix128::ZERO, |m, v| m.max(v.abs()));
    if large.is_zero() {
        let (o, i) = (Fix128::ZERO, Fix128::ONE);
        return [[i, o, o], [o, i, o], [o, o, i]];
    }
    // the rotation doesn't change with the size of `f`; the turns below want entries near 1
    let f = f.map(|c| c.map(|v| v / large));
    let mut n = horn_matrix(&f);
    let mut axes = [[Fix128::ZERO; 4]; 4];
    for (i, row) in axes.iter_mut().enumerate() {
        row[i] = Fix128::ONE;
    }
    for _ in 0..HORN_ROUNDS {
        for p in 0..3 {
            for q in p + 1..4 {
                if n[p][q].abs() <= Fix128::from_raw(0, 16) {
                    continue;
                }
                let (c, s) = plane_turn(n[p][p], n[q][q], n[p][q]);
                for row in &mut n {
                    (row[p], row[q]) = (c * row[p] - s * row[q], s * row[p] + c * row[q]);
                }
                let (a, b) = (n[p], n[q]);
                n[p] = core::array::from_fn(|k| c * a[k] - s * b[k]);
                n[q] = core::array::from_fn(|k| s * a[k] + c * b[k]);
                for row in &mut axes {
                    (row[p], row[q]) = (c * row[p] - s * row[q], s * row[p] + c * row[q]);
                }
            }
        }
    }
    let mut best = 0;
    for i in 1..4 {
        if n[i][i] > n[best][best] {
            best = i;
        }
    }
    let [w, x, y, z] = axes.map(|row| row[best]);
    let one = Fix128::ONE;
    [
        [
            one - (y * y + z * z).double(),
            (x * y + w * z).double(),
            (x * z - w * y).double(),
        ],
        [
            (x * y - w * z).double(),
            one - (x * x + z * z).double(),
            (y * z + w * x).double(),
        ],
        [
            (x * z + w * y).double(),
            (y * z - w * x).double(),
            one - (x * x + y * y).double(),
        ],
    ]
}

/// Horn's matrix `N` of `f` (by columns) for quaternions `(w, x, y, z)`.
fn horn_matrix(f: &[Triple; 3]) -> [[Fix128; 4]; 4] {
    // entry of row r and column c
    let at = |r: usize, c: usize| f[c][r];
    let (xx, yy, zz) = (at(0, 0), at(1, 1), at(2, 2));
    let (wx, wy, wz) = (
        at(2, 1) - at(1, 2),
        at(0, 2) - at(2, 0),
        at(1, 0) - at(0, 1),
    );
    let (xy, xz, yz) = (
        at(0, 1) + at(1, 0),
        at(0, 2) + at(2, 0),
        at(1, 2) + at(2, 1),
    );
    [
        [xx + yy + zz, wx, wy, wz],
        [wx, xx - yy - zz, xy, xz],
        [wy, xy, yy - xx - zz, yz],
        [wz, xz, yz, zz - xx - yy],
    ]
}

/// Cosine and sine of the turn that takes the entry `off` between the diagonal entries `a` and
/// `b` away.
fn plane_turn(a: Fix128, b: Fix128, off: Fix128) -> (Fix128, Fix128) {
    let one = Fix128::ONE;
    let theta = (b - a) / off.double();
    let size = theta.abs();
    // beyond this the turn is below 2⁻³¹ and its square below the resolution of the sum
    if size > Fix128::from_int(1 << 30) {
        return (one, Fix128::ZERO);
    }
    let t = one / (size + (size * size + one).sqrt());
    let t = if theta.is_negative() { -t } else { t };
    let c = one / (t * t + one).sqrt();
    (c, t * c)
}

/// The lower half of a symmetric matrix with `band` entries beside the diagonal in a row.
#[derive(Debug)]
struct Band {
    n: usize,
    band: usize,
    /// Entry `(i, j)`, `i − band ≤ j ≤ i`, at `i (band + 1) + band + j − i`.
    entries: Vec<Fix128>,
}

/// `L D Lᵀ`: `L` below the diagonal of `lower`, and the inverse of `D`.
#[derive(Debug)]
struct Factors {
    lower: Band,
    inverse: Vec<Fix128>,
}

impl Band {
    fn new(n: usize, band: usize) -> Self {
        let entries = vec![Fix128::ZERO; n * (band + 1)];
        Self { n, band, entries }
    }

    fn slot(&self, i: usize, j: usize) -> usize {
        i * (self.band + 1) + self.band + j - i
    }

    fn add(&mut self, i: usize, j: usize, value: Fix128) {
        let slot = self.slot(i, j);
        self.entries[slot] = self.entries[slot] + value;
    }

    /// Row `i` from column `from` up to, without, column `to`.
    fn row(&self, i: usize, from: usize, to: usize) -> &[Fix128] {
        let at = self.slot(i, from);
        &self.entries[at..at + (to - from)]
    }

    /// `None` when a pivot is not positive.
    fn factorised(mut self) -> Option<Factors> {
        let mut pivots: Vec<Fix128> = Vec::with_capacity(self.n);
        for i in 0..self.n {
            let low = i.saturating_sub(self.band);
            // first the row of L D, then L and the pivot from it
            for j in low..i {
                let from = low.max(j.saturating_sub(self.band));
                let slot = self.slot(i, j);
                let sum = (self.row(i, from, j).iter())
                    .zip(self.row(j, from, j))
                    .fold(self.entries[slot], |s, (a, b)| s - *a * *b);
                self.entries[slot] = sum;
            }
            let mut pivot = self.entries[self.slot(i, i)];
            for (j, d) in pivots.iter().enumerate().skip(low) {
                let slot = self.slot(i, j);
                let scaled = self.entries[slot];
                // divided, not multiplied by a cut reciprocal: see the MODEL's range
                let l = scaled / *d;
                pivot = pivot - scaled * l;
                self.entries[slot] = l;
            }
            if pivot <= Fix128::ZERO {
                return None;
            }
            pivots.push(pivot);
        }
        let inverse = pivots.iter().map(|d| Fix128::ONE / *d).collect();
        Some(Factors {
            lower: self,
            inverse,
        })
    }
}

impl Factors {
    /// `L⁻¹ x` in place, for an `x` that is zero before `from`.
    fn forward(&self, x: &mut [Fix128], from: usize) {
        for i in from..x.len() {
            let low = i.saturating_sub(self.lower.band).max(from);
            x[i] = (self.lower.row(i, low, i).iter())
                .zip(&x[low..i])
                .fold(x[i], |s, (l, x)| s - *l * *x);
        }
    }

    /// `L⁻ᵀ D⁻¹ x` in place.
    fn backward(&self, x: &mut [Fix128]) {
        for (x, d) in x.iter_mut().zip(&self.inverse) {
            *x = *x * *d;
        }
        for i in (0..x.len()).rev() {
            let low = i.saturating_sub(self.lower.band);
            let solved = x[i];
            for (x, l) in x[low..i].iter_mut().zip(self.lower.row(i, low, i)) {
                *x = *x - *l * solved;
            }
        }
    }
}

fn digest_of(config: &SoftBlockConfig) -> u64 {
    let mut h = Fnv::new();
    for n in config.cubes {
        h.word(n as u64);
    }
    for value in [
        config.cell,
        config.ground,
        config.young,
        config.poisson,
        config.density,
        config.damping,
        config.friction,
    ] {
        h.fix(value);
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

/// Place, velocity and push of the vertex stored in `bytes`.
fn vertex_in(bytes: &[u8]) -> [Triple; 3] {
    [0, 48, 96].map(|at| [0, 16, 32].map(|c| fix_at(bytes, at + c)))
}

impl Participant for SoftBlockParticipant {
    fn kind(&self) -> ParticipantKind {
        SOFT_BLOCK_PARTICIPANT_KIND
    }

    fn step_rule(&self) -> StepRule {
        StepRule::PerFrame(1)
    }

    fn substep(&mut self, ctx: &mut SubstepCtx<'_>, h: Fix128) -> Result<(), ParticipantFault> {
        let gravity = ctx.gravity().ok_or(ParticipantFault::InvalidState)?;
        self.check_weight(gravity)
            .map_err(|_| ParticipantFault::OutOfRange)?;
        let n = self
            .steps_due(h)
            .filter(|&n| n <= self.step_limit)
            .ok_or(ParticipantFault::OutOfRange)?;
        let steps = self
            .steps
            .checked_add(n)
            .ok_or(ParticipantFault::OutOfRange)?;
        let gravity = [gravity.x, gravity.y, gravity.z];
        // the block keeps its own motion until the last step is through
        let mut motion = None;
        for _ in 0..n {
            let from = motion.as_ref().unwrap_or(&self.motion);
            let next = self.advanced(from, &gravity).map_err(|e| match e {
                SoftBlockError::Pivot => ParticipantFault::InvalidState,
                _ => ParticipantFault::OutOfRange,
            })?;
            motion = Some(next);
        }
        // `n` came out of a quotient below 2⁶³, and `n` clock steps are at most `owed + h`
        let taken = Fix128::from_raw(n as i64, 0) * Self::clock_step();
        self.owed = self.owed + h - taken;
        self.steps = steps;
        if let Some(motion) = motion {
            self.motion = motion;
        }
        Ok(())
    }

    fn observe(&self, out: &mut ObservationSink) {
        let heights = self.motion.places.iter().map(|p| p[1]);
        let lowest = heights.min().unwrap_or(self.config.ground) - self.config.ground;
        out.push(SOFT_BLOCK_OBS_STEPS, Fix128::from_int(self.steps as i64));
        out.push(SOFT_BLOCK_OBS_OWED, self.owed);
        out.push(SOFT_BLOCK_OBS_LOWEST, lowest);
    }

    fn write_state(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.digest.to_le_bytes());
        out.extend_from_slice(&self.steps.to_le_bytes());
        put_fix(out, self.owed);
        let m = &self.motion;
        for ((place, velocity), push) in m.places.iter().zip(&m.velocities).zip(&m.pushes) {
            for &f in place.iter().chain(velocity).chain(push) {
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
        let owed = fix_at(bytes, 20);
        let vertices = bytes[STATE_HEAD..].chunks_exact(STATE_VERTEX);
        let whole = bytes[..4] == STATE_VERSION.to_le_bytes()
            && u64_at(bytes, 4) == self.digest
            && !owed.is_negative()
            && owed < Self::clock_step()
            && vertices.map(vertex_in).all(|[place, velocity, push]| {
                within(&place, SOFT_BLOCK_MAX_PLACE)
                    && within(&velocity, SOFT_BLOCK_MAX_SPEED)
                    && within(&push, MAX_PUSH)
                    && !push[1].is_negative()
            });
        whole.then_some(()).ok_or(StateError::InvalidValue)
    }

    fn read_state(&mut self, bytes: &[u8]) {
        if self.check_state(bytes).is_err() {
            return;
        }
        self.steps = u64_at(bytes, 12);
        self.owed = fix_at(bytes, 20);
        let m = &mut self.motion;
        let vertices = bytes[STATE_HEAD..].chunks_exact(STATE_VERTEX);
        for (i, vertex) in vertices.map(vertex_in).enumerate() {
            [m.places[i], m.velocities[i], m.pushes[i]] = vertex;
        }
    }
}

#[cfg(test)]
#[path = "../tests/analytic_soft_block.rs"]
mod analytic_soft_block_oracle;

#[cfg(test)]
#[path = "../tests/lib/soft_block_parts.rs"]
mod soft_block_parts;
