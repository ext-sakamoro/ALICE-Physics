//! # MODEL
//!
//! - **Equations**: water leaving a [`crate::water_film::WaterFilm`] over an open edge
//!   (a free overfall) leaves as a nappe. Each face
//!   gathers its water and lets it go as one parcel a [`release_interval`] `T`, so the number
//!   of parcels does not grow with the substep rate: a clock `c` per face runs with the
//!   substeps, and at the first one with `c ≥ T' = T (1 − 1/1024)` the `e` quanta gathered
//!   leave together and `c` returns to 0 (no water, no parcel). The volume `V = e·Q·l²`
//!   (`e` quanta of depth `Q = 2⁻³²` m over a cell of side `l`) gives the discharge per unit
//!   width `q = e·Q·l / c` over the time `c` gathered ([`brink_state`]). The critical depth is
//!   `h_c = (q²/g)^{1/3}` ([`cbrt`]) and the depth at the brink of a free overfall from a
//!   horizontal channel is `h_b = 0.715·h_c` (Rouse, "Discharge characteristics of the free
//!   overfall", Civil Engineering 6(4), 1936; [`brink_depth_ratio`]), so the nappe leaves at
//!   `u_b = q / h_b` horizontally along the face's outward normal, its centre at
//!   `bed + h_b/2` (`WaterSpray::emit_parcel`). A parcel is
//!   droplets of diameter `d` carrying the parcel's whole quanta. A parcel moves
//!   under gravity and quadratic air drag `a = g − k|v|v` with `k = 3 ρ_a C_d / (4 ρ_w d)`
//!   ([`SprayConfig::drag_constant`]), stepped semi-implicitly
//!   `v₁ = (v₀ + g h) / (1 + k|v₀| h)`, `x₁ = x₀ + (v₀ + v₁) h / 2` ([`advance_parcel`]).
//!   Without drag (`k = 0`) this is the exact parabola `x₁ = x₀ + v₀h + g h²/2`; with drag
//!   its fixed point is the terminal speed `v_t = √(g/k)` exactly. A parcel lands at the
//!   end of the substep in which its height is at or below the water surface `b + h` of the
//!   target film cell under it (`WaterSpray::land_or_keep`); its quanta go to that cell
//!   through the target's land port. A parcel below the declared floor is booked to the
//!   floor, one outside the declared box is booked as escaped (`WaterSpray::outside`).
//! - **Units**: SI. Lengths m, time s, speeds m/s, `g` m/s² (positive, acting along −y),
//!   densities kg/m³, `d` m, `C_d` dimensionless. Volume travels as whole depth quanta of
//!   the films' common cell; positions and velocities are [`Fix128`].
//! - **Conservation**: water is conserved exactly, as integers: every quantum that leaves a
//!   film over an open edge is gathered at its face ([`WaterSpray::gathered`]) and then
//!   enters one parcel, so the film's outflow of the substep before is `emitted + gathered`;
//!   a parcel's quanta go whole to one film cell,
//!   the floor or the escaped count. The ledger `emitted = airborne + landed + floor +
//!   escaped` holds to the last quantum ([`SprayLedger::airborne`], checked on every
//!   restore in [`WaterSpray::check_state`]). Momentum is not exchanged with the air (the
//!   air is still; drag removes the parcel's momentum and kinetic energy) nor with the film
//!   on landing (the film takes the volume, not the momentum).
//! - **Range of validity**: the brink ratio holds for a free overfall with a subcritical
//!   approach on a horizontal or mild bed (approach Froude number below 1), the regime the
//!   film hands over (critical flow or a weir at the edge). Parcels do not interact (dilute
//!   spray). All films the spray reads or writes must share one cell size, so a quantum
//!   keeps its volume ([`WaterSpray::new`] refuses another); a non-integer or negative
//!   emission is refused ([`ParticipantFault::InvalidState`]); a parcel speed past
//!   [`MAX_SPEED`] is [`ParticipantFault::OutOfRange`]. Films may overlap in plan: a
//!   parcel lands on a target cell only from above (at or below its surface at the end of
//!   the substep, at or above its bed at the start), so spray flying under a raised film
//!   passes it. The start is compared with the bed, not the surface, on purpose: a parcel
//!   that begins a substep inside the water layer (bed ≤ y < surface, e.g. launched there
//!   or overtaken by a rising surface) has not crossed the surface from above, and a strict
//!   crossing rule would let it fall through the film to the floor and lose its water.
//! - **Number of parcels**: at most [`WaterSpray::parcel_bound`] from the films. Proven for
//!   every mix of substeps up to `T`; for longer substeps it was measured (no case above it
//!   in 840, substeps up to 1 s), not proven. More parcels than that cost time, never water.
//! - **Drawing**: a parcel is the water of a face over `T`, not one drop: at a `T` of 1/60 s it
//!   holds twice what it would at 1/120 s. Under steady outflow the parcels stand at the same
//!   heights every `T` (measured over 0.3 m of fall: within 0.001 mm from one 1/60 s to the
//!   next), so dots at the positions look still at 60 pictures a second. Draw a line back
//!   along the velocity of each parcel, as long as it falls between two pictures.
//! - **Cost**: `examples/spray_parcel_cost.rs`, WebAssembly on an x86-64 server, droplets of
//!   1 mm, one world step of 1/60 s in eight substeps; the slowest step of three runs. 28 open
//!   faces: 2.7 ms over 0.1 m of fall, 3.4 ms over 0.3 m, 5.5 ms over 1 m. 88 faces: 7.0 ms
//!   over 0.1 m, 10.3 ms over 0.3 m, past 8 ms. 240 world steps a second cost 2.5 to
//!   3.3 times as much as 60, since a shorter step is only a little cheaper.
//! - **Approximations**: the nappe is a set of ballistic parcels, not a coherent sheet (no
//!   surface tension, no break-up law, no aeration); a parcel leaves with the mean discharge
//!   of the time its face gathered, and a face's clock runs on while its edge is dry, so the
//!   first parcel after a dry spell is reckoned with too long a time and leaves too slowly,
//!   by at most the cube root of the ratio of the two times; neighbouring faces start apart
//!   by a fixed part of `T`, which shows only while a substep is well below `T`; a parcel's droplets share one
//!   diameter; the air is still; a landing is detected at the end of the substep, so the
//!   landing point lies up to one substep of travel past the crossing; the surface read is
//!   the target's as committed at the end of the previous substep ([`WaterSpray::substep`]).
//! - **Validation**: `tests/analytic_water_spray.rs::a_parcel_flies_the_closed_form_parabola::a_droplet_falls_at_its_terminal_speed::the_brink_follows_the_rouse_ratio::the_cube_root_is_exact_on_cubes::a_nappe_lands_at_the_closed_form_throw::the_number_of_parcels_does_not_follow_the_substep::a_face_starts_a_parcel_every_eighth_part_of_eight::neighbouring_faces_start_apart::a_steady_nappe_flies_the_closed_form_at_two_substeps::a_dried_edge_sends_its_last_water::water_is_exact_at_every_substep_length::a_rewind_inside_an_interval_is_bit_identical::the_parcels_stay_within_the_bound::the_bound_has_the_counted_values::a_box_too_tall_for_the_bound_is_refused::water_stays_exact_past_the_bound::water_past_64_bits_stops_the_step::water_is_conserved_to_the_last_quantum_across_film_and_spray::a_parcel_past_every_film_goes_to_the_floor::a_parcel_under_a_raised_film_passes_it::rewind_and_rerun_are_bit_identical::parcel_order_does_not_change_the_state::a_tampered_payload_is_refused::degenerate_inputs_are_refused::a_parcel_four_billion_cells_away_does_not_land`
//! - **Tiers**: L0 only.

use crate::det_hash::DetHasher;
use crate::math::Fix128;
use crate::water_film::{
    cell_index, quanta_to_metres, FilmEdgeFace, FilmSprayPorts, WaterFilm, MAX_FACE_DEPTH,
};
use crate::world_participant::{
    ObservationSink, Participant, ParticipantFault, ParticipantKind, Port, StateError, StepRule,
    SubstepCtx,
};
use core::hash::Hasher;

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

/// Snapshot tag of [`WaterSpray`]: the ASCII code `SPRY`, big endian.
pub const WATER_SPRAY_PARTICIPANT_KIND: ParticipantKind =
    ParticipantKind::new(u32::from_be_bytes(*b"SPRY"));

/// Observation channel: airborne water volume (m³).
pub const WATER_SPRAY_OBS_AIRBORNE: u32 = 0;
/// Observation channel: number of airborne parcels.
pub const WATER_SPRAY_OBS_PARCELS: u32 = 1;
/// Observation channel: water landed on films so far (m³).
pub const WATER_SPRAY_OBS_LANDED: u32 = 2;

/// Fastest parcel speed accepted (m/s); beyond it the step is out of range.
pub const MAX_SPEED: i64 = 1000;

/// Brink depth over critical depth of a free overfall, `h_b / h_c = 0.715` (Rouse 1936).
#[must_use]
pub fn brink_depth_ratio() -> Fix128 {
    Fix128::from_ratio(715, 1000)
}

/// The time `T` between two parcels of the same open face, 1/60 s.
#[must_use]
pub fn release_interval() -> Fix128 {
    Fix128::from_ratio(1, 60)
}

/// `T' = T (1 − 1/1024)`, the clock reading at which a face lets its water go. The margin
/// takes up the rounding of a substep: 1/480 cut to `2⁻⁶⁴`, taken eight times, is less than
/// 1/60 cut to `2⁻⁶⁴`, and a bare `T` would wait for a ninth substep.
fn release_at() -> Fix128 {
    let t = release_interval();
    t - t / Fix128::from_int(1024)
}

/// Face `f` starts its clock at `((RELEASE_STRIDE · f) mod 8) / 8` of the interval, so that
/// neighbours do not let go together (0 would start all faces at once).
const RELEASE_STRIDE: usize = 5;

/// The step of [`WaterSpray::parcel_bound`]'s flight time, `1/8192` s (exact), and the most
/// steps it takes (8 s).
const FLIGHT_STEPS_PER_SECOND: i64 = 8192;
const MAX_FLIGHT_STEPS: i64 = 65_536;

const STATE_VERSION: u32 = 2;
// version, config digest, steps, ledger (4), parcel count
const HEADER_LEN: usize = 4 + 8 + 8 + 8 * 4 + 4;
// position (3), velocity (3), quanta
const PER_PARCEL: usize = 16 * 6 + 8;
// clock, gathered quanta (one block per open face, after the parcels)
const PER_FACE: usize = 16 + 8;

/// A film the spray takes water from: its edge faces and the ports it writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpraySource {
    ports: FilmSprayPorts,
    grid: Grid,
    edges: Vec<FilmEdgeFace>,
}

impl SpraySource {
    /// The source `film`, coupled through `ports` (the ones given to
    /// [`WaterFilm::with_spray_ports`]).
    #[must_use]
    pub fn from_film(film: &WaterFilm, ports: FilmSprayPorts) -> Self {
        Self {
            ports,
            grid: Grid::of(film),
            edges: film.edge_faces(),
        }
    }
}

/// A film the spray lands on: its grid and the ports it reads and writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SprayTarget {
    ports: FilmSprayPorts,
    grid: Grid,
}

impl SprayTarget {
    /// The target `film`, coupled through `ports`.
    #[must_use]
    pub fn from_film(film: &WaterFilm, ports: FilmSprayPorts) -> Self {
        Self {
            ports,
            grid: Grid::of(film),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Grid {
    cell: Fix128,
    origin_x: Fix128,
    origin_z: Fix128,
    nx: usize,
    nz: usize,
}

impl Grid {
    fn of(film: &WaterFilm) -> Self {
        let ((cell, origin_x, origin_z), (nx, nz)) = film.grid();
        Self {
            cell,
            origin_x,
            origin_z,
            nx,
            nz,
        }
    }

    fn cell_under(&self, x: Fix128, z: Fix128) -> Option<usize> {
        let i = cell_index((x - self.origin_x) / self.cell, self.nx)?;
        let k = cell_index((z - self.origin_z) / self.cell, self.nz)?;
        Some(i + k * self.nx)
    }

    fn centre(&self, c: usize) -> (Fix128, Fix128) {
        let (i, k) = (c % self.nx, c / self.nx);
        let half = self.cell.half();
        (
            self.origin_x + self.cell * Fix128::from_int(i as i64) + half,
            self.origin_z + self.cell * Fix128::from_int(k as i64) + half,
        )
    }

    fn hash_into(&self, h: &mut DetHasher) {
        for f in [self.cell, self.origin_x, self.origin_z] {
            h.write_i64(f.hi);
            h.write_u64(f.lo);
        }
        h.write_u64(self.nx as u64);
        h.write_u64(self.nz as u64);
    }
}

/// The air and droplet properties and the bounds of the spray. Start from
/// [`SprayConfig::water_in_air`]; [`WaterSpray::new`] checks every field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SprayConfig {
    /// Gravity (m/s², positive, acting along −y).
    pub gravity: Fix128,
    /// Droplet diameter `d` (m); drag needs it positive.
    pub droplet_diameter: Fix128,
    /// Drag coefficient `C_d` of a droplet (0 turns drag off).
    pub drag_coefficient: Fix128,
    /// Air density `ρ_a` (kg/m³).
    pub air_density: Fix128,
    /// Water density `ρ_w` (kg/m³).
    pub water_density: Fix128,
    /// Height below which a parcel is booked to the floor (m).
    pub floor_y: Fix128,
    /// Lower corner of the box outside which a parcel is booked as escaped.
    pub bounds_min: [Fix128; 3],
    /// Upper corner of that box.
    pub bounds_max: [Fix128; 3],
}

impl SprayConfig {
    /// Water droplets of diameter `d` in air at 20 °C (`ρ_a = 1.204`, `ρ_w = 998.2`,
    /// `C_d = 0.47` of a sphere at high Reynolds number), standard gravity, the floor and
    /// the box given.
    #[must_use]
    pub fn water_in_air(
        d: Fix128,
        floor_y: Fix128,
        bounds_min: [Fix128; 3],
        bounds_max: [Fix128; 3],
    ) -> Self {
        Self {
            gravity: Fix128::from_ratio(980_665, 100_000),
            droplet_diameter: d,
            drag_coefficient: Fix128::from_ratio(47, 100),
            air_density: Fix128::from_ratio(1204, 1000),
            water_density: Fix128::from_ratio(9982, 10),
            floor_y,
            bounds_min,
            bounds_max,
        }
    }

    /// `k = 3 ρ_a C_d / (4 ρ_w d)` (1/m), the drag of `a = g − k|v|v`; 0 when `C_d = 0`.
    #[must_use]
    pub fn drag_constant(&self) -> Fix128 {
        if self.drag_coefficient.is_zero() {
            return Fix128::ZERO;
        }
        Fix128::from_int(3) * self.air_density * self.drag_coefficient
            / (Fix128::from_int(4) * self.water_density * self.droplet_diameter)
    }

    fn valid(&self) -> bool {
        self.gravity > Fix128::ZERO
            && !self.drag_coefficient.is_negative()
            && (self.drag_coefficient.is_zero()
                || (self.droplet_diameter > Fix128::ZERO
                    && self.air_density > Fix128::ZERO
                    && self.water_density > Fix128::ZERO))
            && (0..3).all(|a| self.bounds_min[a] < self.bounds_max[a])
    }

    fn hash_into(&self, h: &mut DetHasher) {
        let mut put = |f: Fix128| {
            h.write_i64(f.hi);
            h.write_u64(f.lo);
        };
        for f in [
            self.gravity,
            self.droplet_diameter,
            self.drag_coefficient,
            self.air_density,
            self.water_density,
            self.floor_y,
        ] {
            put(f);
        }
        for f in self.bounds_min.iter().chain(&self.bounds_max) {
            put(*f);
        }
    }
}

/// Why a spray could not be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SprayBuildError {
    /// A config value is out of range (gravity not positive, negative drag, drag without a
    /// positive diameter or densities, an empty box).
    BadConfig,
    /// No source, or no source with an open edge.
    NoSource,
    /// Two films with different cell sizes (a quantum would change its volume).
    CellMismatch,
}

/// Why [`WaterSpray::parcel_bound`] has no answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SprayBoundError {
    /// A droplet may need more than 8 s from the box's top to its floor.
    BoxTooTall,
}

/// Where the spray's water is, in quanta.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SprayLedger {
    /// Started as parcels (from the films' edges and [`WaterSpray::launch`]); the water a
    /// face still gathers is not in it ([`WaterSpray::gathered`]).
    pub emitted: i64,
    /// Given to film cells.
    pub landed: i64,
    /// Fallen below the floor.
    pub floor: i64,
    /// Left the box.
    pub escaped: i64,
}

impl SprayLedger {
    /// `emitted − landed − floor − escaped`: what the airborne parcels must hold.
    #[must_use]
    pub fn airborne(&self) -> i64 {
        self.emitted - self.landed - self.floor - self.escaped
    }
}

/// One parcel of droplets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parcel {
    /// Position (m).
    pub pos: [Fix128; 3],
    /// Velocity (m/s).
    pub vel: [Fix128; 3],
    /// Water carried (depth quanta of the common cell).
    pub quanta: i64,
}

/// The state of a nappe at its brink.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BrinkState {
    /// Discharge per unit width `q = e·Q·l / h` (m²/s).
    pub q: Fix128,
    /// Critical depth `h_c = (q²/g)^{1/3}` (m).
    pub critical_depth: Fix128,
    /// Brink depth `h_b = 0.715 h_c` (m).
    pub brink_depth: Fix128,
    /// Brink speed `u_b = q / h_b` (m/s).
    pub speed: Fix128,
}

/// The brink of `e` quanta leaving one face of side `cell` over a substep `h` under
/// gravity `g`, or `None` for `e ≤ 0`, a non-positive `h`, `cell` or `g`, or overflow.
#[must_use]
pub fn brink_state(e: i64, cell: Fix128, h: Fix128, g: Fix128) -> Option<BrinkState> {
    if e <= 0 || h <= Fix128::ZERO || cell <= Fix128::ZERO || g <= Fix128::ZERO {
        return None;
    }
    let q = quanta_to_metres(e).checked_mul(cell)?.checked_div(h)?;
    // h_c = (q²/g)^{1/3} as cbrt(q)² / cbrt(g): q² of a thin film is near the 2⁻⁶⁴ ulp
    // (q ≈ 10⁻⁷ m²/s gives q² ≈ 10⁻¹⁴), the roots keep the full relative precision
    let cq = cbrt(q)?;
    let critical_depth = cq.checked_mul(cq)?.checked_div(cbrt(g)?)?;
    let brink_depth = critical_depth.checked_mul(brink_depth_ratio())?;
    if brink_depth <= Fix128::ZERO {
        return None;
    }
    Some(BrinkState {
        q,
        critical_depth,
        brink_depth,
        speed: q.checked_div(brink_depth)?,
    })
}

/// The real cube root of `a ≥ 0` in [`Fix128`]: Newton's iteration
/// `x ← (2x + a/x²)/3` from above (`max(a, 1)` is at or above the root), stopped at the
/// first step that does not decrease, then raised by one ulp at a time while the raised
/// value still cubes to at most `a` (so a cube of a [`Fix128`] returns its root exactly);
/// `None` for a negative `a` or overflow.
#[must_use]
pub fn cbrt(a: Fix128) -> Option<Fix128> {
    if a.is_negative() {
        return None;
    }
    if a.is_zero() {
        return Some(Fix128::ZERO);
    }
    let three = Fix128::from_int(3);
    let mut x = if a > Fix128::ONE { a } else { Fix128::ONE };
    // from above, Newton for x³ − a decreases monotonically to the root; 256 steps cover the
    // 2⁶⁴ range of the start (each step at least divides the excess by 3/2)
    for _ in 0..256 {
        let next = (x + x + a.checked_div(x.checked_mul(x)?)?) / three;
        if next >= x {
            break;
        }
        x = next;
    }
    // the truncating division can leave the iterate one ulp under the root; step up while
    // the next value still cubes to at most `a` (exact cubes then return their root)
    let ulp = Fix128::from_raw(0, 1);
    while let Some(up) = x.checked_add(ulp) {
        match up.checked_mul(up).and_then(|u2| u2.checked_mul(up)) {
            Some(c) if c <= a => x = up,
            _ => break,
        }
    }
    Some(x)
}

/// One substep `h` of a parcel under gravity `g` (along −y) and drag `k`:
/// `v₁ = (v₀ + g h)/(1 + k|v₀| h)`, `x₁ = x₀ + (v₀ + v₁) h/2`; `None` on overflow.
#[must_use]
pub fn advance_parcel(p: &Parcel, h: Fix128, g: Fix128, k: Fix128) -> Option<Parcel> {
    let accel = [Fix128::ZERO, -g, Fix128::ZERO];
    let denom = if k.is_zero() {
        Fix128::ONE
    } else {
        let s2 = p.vel[0]
            .checked_mul(p.vel[0])?
            .checked_add(p.vel[1].checked_mul(p.vel[1])?)?
            .checked_add(p.vel[2].checked_mul(p.vel[2])?)?;
        Fix128::ONE.checked_add(k.checked_mul(s2.sqrt())?.checked_mul(h)?)?
    };
    let mut out = *p;
    for (a, acc) in accel.iter().enumerate() {
        let v1 = p.vel[a].checked_add(acc.checked_mul(h)?)?;
        let v1 = if k.is_zero() {
            v1
        } else {
            v1.checked_div(denom)?
        };
        out.vel[a] = v1;
        out.pos[a] = p.pos[a].checked_add(p.vel[a].checked_add(v1)?.half().checked_mul(h)?)?;
    }
    Some(out)
}

/// One open face between two parcels: the time since its last start and the water
/// gathered in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Release {
    clock: Fix128,
    gathered: i64,
}

/// The highest speed at which a film may leave its edge: a free overfall at the 4 m a film
/// may hold ([`MAX_FACE_DEPTH`]) passes `q = √g (2H/3)^{3/2}`, so `h_c = 2H/3` and
/// `u = q / (0.715 h_c) = √(2 g H / 3) / 0.715` (7.15 m/s).
fn fastest_brink(g: Fix128) -> Option<Fix128> {
    let h = quanta_to_metres(MAX_FACE_DEPTH as i64);
    g.checked_mul(h * Fix128::from_ratio(2, 3))?
        .sqrt()
        .checked_div(brink_depth_ratio())
}

/// One step `d` of a speed that stays at or below the fall speed of every droplet: the fall
/// speed `w` of a parcel stepped with any substeps up to `t` is at least the solution of
/// `w' = g − k (u + w)(w + g t)`, and this step takes the braking at `w + g d`, the highest
/// speed the solution can have inside the step (braking rounded up, speed down).
fn slow_fall_step(
    w: Fix128,
    d: Fix128,
    g: Fix128,
    k: Fix128,
    u: Fix128,
    t: Fix128,
) -> Option<Fix128> {
    let ulp = Fix128::from_raw(0, 1);
    let top = w.checked_add(g.checked_mul(d)?)?.checked_add(ulp)?;
    let lead = top.checked_add(g.checked_mul(t)?)?.checked_add(ulp)?;
    let brake = k
        .checked_mul(u.checked_add(top)?)?
        .checked_add(ulp)?
        .checked_mul(lead)?
        .checked_add(ulp)?;
    let next = w
        .checked_add(g.checked_sub(brake)?.checked_mul(d)?)?
        .checked_sub(ulp)?;
    Some(if next.is_negative() {
        Fix128::ZERO
    } else {
        next
    })
}

/// Spray from the open edges of water films, as a world participant.
///
/// Built from [`SpraySource`]s (films whose edge water becomes parcels) and
/// [`SprayTarget`]s (films the parcels land on, tried in order); the world must declare
/// each film's [`FilmSprayPorts`] fields. The payload holds the steps, the ledger, every
/// parcel, and the clock and gathered water of every open face;
/// [`Participant::check_state`] refuses another version or config digest, a length that does
/// not match the parcel count, a parcel with no water, a clock outside `0 ≤ c < T'`,
/// gathered water below 0, a ledger whose airborne water is not the parcels' sum, or emitted
/// and gathered water that together do not fit 64 bits ([`StateError::InvalidValue`]). The
/// version is looked at before the length.
#[derive(Clone, Debug)]
pub struct WaterSpray {
    config: SprayConfig,
    sources: Vec<SpraySource>,
    targets: Vec<SprayTarget>,
    ports: Vec<Port>,
    digest: u64,
    drag: Fix128,
    steps: u64,
    ledger: SprayLedger,
    parcels: Vec<Parcel>,
    /// One per open face, source by source and face by face.
    releases: Vec<Release>,
    reverse: bool,
}

impl WaterSpray {
    /// A spray with no parcels.
    ///
    /// # Errors
    ///
    /// [`SprayBuildError::BadConfig`], [`SprayBuildError::NoSource`] or
    /// [`SprayBuildError::CellMismatch`].
    pub fn new(
        config: SprayConfig,
        sources: Vec<SpraySource>,
        targets: Vec<SprayTarget>,
    ) -> Result<Self, SprayBuildError> {
        if !config.valid() {
            return Err(SprayBuildError::BadConfig);
        }
        if sources.iter().all(|s| s.edges.is_empty()) {
            return Err(SprayBuildError::NoSource);
        }
        let cell = sources[0].grid.cell;
        if sources
            .iter()
            .map(|s| s.grid.cell)
            .chain(targets.iter().map(|t| t.grid.cell))
            .any(|c| c != cell)
        {
            return Err(SprayBuildError::CellMismatch);
        }
        let mut ports: Vec<Port> = Vec::new();
        let mut add = |p: Port| {
            if !ports.contains(&p) {
                ports.push(p);
            }
        };
        for s in &sources {
            add(Port::reads_committed(s.ports.emit));
            add(Port::reads_committed(s.ports.surface));
        }
        for t in &targets {
            add(Port::reads_committed(t.ports.surface));
            add(Port::writes(t.ports.land));
        }
        let mut h = DetHasher::default();
        config.hash_into(&mut h);
        let interval = release_interval();
        h.write_i64(interval.hi);
        h.write_u64(interval.lo);
        h.write_u64(RELEASE_STRIDE as u64);
        for s in &sources {
            h.write_u32(s.ports.emit.get());
            h.write_u32(s.ports.surface.get());
            s.grid.hash_into(&mut h);
            h.write_u64(s.edges.len() as u64);
            for e in &s.edges {
                h.write_u64(e.face as u64);
                h.write_u64(e.cell as u64);
                h.write_u8(e.dx as u8);
                h.write_u8(e.dz as u8);
            }
        }
        for t in &targets {
            h.write_u32(t.ports.surface.get());
            h.write_u32(t.ports.land.get());
            t.grid.hash_into(&mut h);
        }
        let releases = sources
            .iter()
            .flat_map(|s| 0..s.edges.len())
            .map(|f| Release {
                clock: interval * Fix128::from_ratio(((f * RELEASE_STRIDE) % 8) as i64, 8),
                gathered: 0,
            })
            .collect();
        Ok(Self {
            drag: config.drag_constant(),
            config,
            sources,
            targets,
            ports,
            digest: h.finish(),
            steps: 0,
            ledger: SprayLedger::default(),
            parcels: Vec::new(),
            releases,
            reverse: false,
        })
    }

    /// The airborne parcels.
    #[must_use]
    pub fn parcels(&self) -> &[Parcel] {
        &self.parcels
    }

    /// The ledger.
    #[must_use]
    pub fn ledger(&self) -> SprayLedger {
        self.ledger
    }

    /// The water that has left the films and waits at their open faces for the next parcel
    /// (quanta).
    #[must_use]
    pub fn gathered(&self) -> i64 {
        self.releases.iter().map(|r| r.gathered).sum()
    }

    /// Whether one of the sources writes its water to field `emit`.
    #[cfg(any(feature = "wasm", test))]
    pub(crate) fn takes_from(&self, emit: crate::world_participant::PortId) -> bool {
        self.sources.iter().any(|s| s.ports.emit == emit)
    }

    /// The most parcels the films' open faces can have in the air at once:
    /// `faces · (⌊F / T'⌋ + 2)`, with `F` a time no droplet needs longer than to fall from
    /// the box's top to the higher of the floor and the box's bottom. One of the two extra
    /// parcels is the landing, seen only at the end of a substep. Parcels added by
    /// [`WaterSpray::launch`] come on top. Proven for substeps up to [`release_interval`],
    /// measured for longer ones (see the module's MODEL).
    ///
    /// # Errors
    ///
    /// [`SprayBoundError::BoxTooTall`] when `F` is over 8 s: from about 18 m of fall for
    /// droplets of 1 mm, 30 m for 2 mm, 56 m for 5 mm and 314 m without drag (standard
    /// gravity, water in air). The spray itself runs in such a box.
    pub fn parcel_bound(&self) -> Result<u64, SprayBoundError> {
        let per_face = self
            .flight_time()
            .and_then(|f| f.checked_div(release_at()))
            .ok_or(SprayBoundError::BoxTooTall)?
            .hi as u64
            + 2;
        Ok(per_face.saturating_mul(self.releases.len() as u64))
    }

    /// `F` of [`WaterSpray::parcel_bound`], `None` past [`MAX_FLIGHT_STEPS`].
    fn flight_time(&self) -> Option<Fix128> {
        let (floor, bottom) = (self.config.floor_y, self.config.bounds_min[1]);
        let low = if floor > bottom { floor } else { bottom };
        let height = self.config.bounds_max[1].checked_sub(low)?;
        let g = self.config.gravity;
        let u = fastest_brink(g)?;
        let d = Fix128::from_ratio(1, FLIGHT_STEPS_PER_SECOND);
        let ulp = Fix128::from_raw(0, 1);
        let (mut w, mut y) = (Fix128::ZERO, Fix128::ZERO);
        let mut n = 0;
        while y < height {
            if n == MAX_FLIGHT_STEPS {
                return None;
            }
            y = y.checked_add(w.checked_mul(d)?)?.checked_sub(ulp)?;
            w = slow_fall_step(w, d, g, self.drag, u, release_interval())?;
            n += 1;
        }
        Some(Fix128::from_ratio(n, FLIGHT_STEPS_PER_SECOND))
    }

    /// The drag constant `k` (1/m).
    #[must_use]
    pub fn drag_constant(&self) -> Fix128 {
        self.drag
    }

    // emitted and gathered water in one sum: it grows only by what the edges give and by
    // `launch`, and while it fits 64 bits so does every count of the ledger
    fn taken_in(&self) -> Option<i64> {
        self.releases
            .iter()
            .try_fold(self.ledger.emitted, |sum, r| sum.checked_add(r.gathered))
    }

    /// Visit the parcels in reverse order (a check of order independence; the state is
    /// the same).
    pub fn set_reverse_order(&mut self, reverse: bool) {
        self.reverse = reverse;
    }

    /// Add a parcel directly (a scripted source); its quanta count as emitted. `false`
    /// (nothing added) for a parcel without water, or one with which the water of the ledger
    /// and the faces would no longer fit 64 bits.
    pub fn launch(&mut self, parcel: Parcel) -> bool {
        let fits = self
            .taken_in()
            .is_some_and(|q| q.checked_add(parcel.quanta).is_some());
        if parcel.quanta <= 0 || !fits {
            return false;
        }
        self.ledger.emitted += parcel.quanta;
        self.parcels.push(parcel);
        true
    }

    /// The parcel for `e` quanta leaving edge face `edge` of a source, the bed of its cell
    /// at `bed` quanta, gathered over a time `t`.
    fn emit_parcel(
        &self,
        grid: &Grid,
        edge: &FilmEdgeFace,
        bed: i64,
        e: i64,
        t: Fix128,
    ) -> Option<Parcel> {
        let b = brink_state(e, grid.cell, t, self.config.gravity)?;
        let (cx, cz) = grid.centre(edge.cell);
        let half = grid.cell.half();
        let dx = Fix128::from_int(i64::from(edge.dx));
        let dz = Fix128::from_int(i64::from(edge.dz));
        Some(Parcel {
            pos: [
                cx + dx * half,
                quanta_to_metres(bed) + b.brink_depth.half(),
                cz + dz * half,
            ],
            vel: [dx * b.speed, Fix128::ZERO, dz * b.speed],
            quanta: e,
        })
    }

    /// Where a stepped parcel lands: `Some((target, cell))` when it is at or below the water
    /// surface of a target cell under it (targets in order), `None` to keep it.
    fn land_or_keep(
        &self,
        start_y: Fix128,
        p: &Parcel,
        surfaces: &[&[Fix128]],
    ) -> Option<(usize, usize)> {
        for (ti, t) in self.targets.iter().enumerate() {
            if let Some(c) = t.grid.cell_under(p.pos[0], p.pos[2]) {
                let s = surfaces[ti];
                let bed = s[2 * c].hi;
                let eta = bed + s[2 * c + 1].hi;
                // it lands from above: at or below the surface now, and at or above the
                // bed when the substep began (a parcel flying under a raised film passes)
                if p.pos[1] <= quanta_to_metres(eta) && start_y >= quanta_to_metres(bed) {
                    return Some((ti, c));
                }
            }
        }
        None
    }

    /// Whether a parcel is outside the declared box.
    fn outside(&self, p: &Parcel) -> bool {
        (0..3).any(|a| p.pos[a] < self.config.bounds_min[a] || p.pos[a] > self.config.bounds_max[a])
    }

    /// The state length of this spray now (header, parcels and open faces).
    #[must_use]
    pub fn payload_len(&self) -> usize {
        HEADER_LEN + PER_PARCEL * self.parcels.len() + PER_FACE * self.releases.len()
    }
}

fn whole(v: Fix128) -> Option<i64> {
    (v.lo == 0 && v.hi >= 0).then_some(v.hi)
}

impl Participant for WaterSpray {
    fn kind(&self) -> ParticipantKind {
        WATER_SPRAY_PARTICIPANT_KIND
    }

    fn step_rule(&self) -> StepRule {
        StepRule::FollowSubstep
    }

    fn ports(&self) -> &[Port] {
        &self.ports
    }

    /// (1) the edge water the sources committed last substep is gathered, source by source
    /// and face by face, and a face whose clock has reached `T'` starts it as one
    /// parcel; (2) every parcel flies one substep; (3) it lands on the
    /// first target whose surface (committed last substep) it reached from above, falls to the
    /// floor, escapes the box, or flies on. Nothing changes on an error.
    fn substep(&mut self, ctx: &mut SubstepCtx<'_>, h: Fix128) -> Result<(), ParticipantFault> {
        let bad = |_| ParticipantFault::InvalidState;
        let mut parcels = self.parcels.clone();
        let mut ledger = self.ledger;
        let mut releases = self.releases.clone();
        let mut faces = releases.iter_mut();
        let mut taken_in = self.taken_in().ok_or(ParticipantFault::OutOfRange)?;
        let due = release_at();
        // a clock never runs backwards
        if h.is_negative() {
            return Err(ParticipantFault::OutOfRange);
        }
        for s in &self.sources {
            let emit = ctx.field(s.ports.emit).map_err(bad)?;
            let surface = ctx.field(s.ports.surface).map_err(bad)?;
            if emit.len() != s.edges.len() || surface.len() != 2 * s.grid.nx * s.grid.nz {
                return Err(ParticipantFault::InvalidState);
            }
            for ((edge, v), r) in s.edges.iter().zip(emit).zip(faces.by_ref()) {
                let e = whole(*v).ok_or(ParticipantFault::InvalidState)?;
                taken_in = taken_in
                    .checked_add(e)
                    .ok_or(ParticipantFault::OutOfRange)?;
                let e = r
                    .gathered
                    .checked_add(e)
                    .ok_or(ParticipantFault::OutOfRange)?;
                let clock = r.clock.checked_add(h).ok_or(ParticipantFault::OutOfRange)?;
                if clock < due {
                    *r = Release { clock, gathered: e };
                    continue;
                }
                *r = Release {
                    clock: Fix128::ZERO,
                    gathered: 0,
                };
                if e == 0 {
                    continue;
                }
                let bed = surface[2 * edge.cell].hi;
                let p = self
                    .emit_parcel(&s.grid, edge, bed, e, clock)
                    .ok_or(ParticipantFault::OutOfRange)?;
                ledger.emitted = ledger
                    .emitted
                    .checked_add(e)
                    .ok_or(ParticipantFault::OutOfRange)?;
                parcels.push(p);
            }
        }
        let surfaces: Vec<&[Fix128]> = self
            .targets
            .iter()
            .map(|t| ctx.field(t.ports.surface))
            .collect::<Result<_, _>>()
            .map_err(bad)?;
        for (t, s) in self.targets.iter().zip(&surfaces) {
            if s.len() != 2 * t.grid.nx * t.grid.nz {
                return Err(ParticipantFault::InvalidState);
            }
        }
        let max = Fix128::from_int(MAX_SPEED);
        let mut landed: Vec<Vec<i64>> = self
            .targets
            .iter()
            .map(|t| vec_zeros(t.grid.nx * t.grid.nz))
            .collect();
        let mut keep: Vec<Option<Parcel>> = Vec::with_capacity(parcels.len());
        keep.resize(parcels.len(), None);
        let n = parcels.len();
        for j in 0..n {
            let i = if self.reverse { n - 1 - j } else { j };
            let p = advance_parcel(&parcels[i], h, self.config.gravity, self.drag)
                .ok_or(ParticipantFault::OutOfRange)?;
            if p.vel.iter().any(|v| v.abs() > max) {
                return Err(ParticipantFault::OutOfRange);
            }
            if let Some((ti, c)) = self.land_or_keep(parcels[i].pos[1], &p, &surfaces) {
                landed[ti][c] += p.quanta;
                ledger.landed += p.quanta;
            } else if p.pos[1] < self.config.floor_y {
                ledger.floor += p.quanta;
            } else if self.outside(&p) {
                ledger.escaped += p.quanta;
            } else {
                keep[i] = Some(p);
            }
        }
        for (t, l) in self.targets.iter().zip(&landed) {
            let stage = ctx.stage_field(t.ports.land).map_err(bad)?;
            if stage.len() != l.len() {
                return Err(ParticipantFault::InvalidState);
            }
            for (slot, q) in stage.iter_mut().zip(l) {
                if *q != 0 {
                    *slot = *slot + Fix128::from_int(*q);
                }
            }
        }
        parcels.clear();
        self.parcels = keep.into_iter().flatten().collect();
        self.releases = releases;
        self.ledger = ledger;
        self.steps += 1;
        Ok(())
    }

    fn observe(&self, out: &mut ObservationSink) {
        let area = self.sources[0].grid.cell * self.sources[0].grid.cell;
        out.push(
            WATER_SPRAY_OBS_AIRBORNE,
            quanta_to_metres(self.ledger.airborne()) * area,
        );
        out.push(
            WATER_SPRAY_OBS_PARCELS,
            Fix128::from_int(self.parcels.len() as i64),
        );
        out.push(
            WATER_SPRAY_OBS_LANDED,
            quanta_to_metres(self.ledger.landed) * area,
        );
    }

    fn write_state(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.digest.to_le_bytes());
        out.extend_from_slice(&self.steps.to_le_bytes());
        for v in [
            self.ledger.emitted,
            self.ledger.landed,
            self.ledger.floor,
            self.ledger.escaped,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&(self.parcels.len() as u32).to_le_bytes());
        for p in &self.parcels {
            for f in p.pos.iter().chain(&p.vel) {
                out.extend_from_slice(&f.hi.to_le_bytes());
                out.extend_from_slice(&f.lo.to_le_bytes());
            }
            out.extend_from_slice(&p.quanta.to_le_bytes());
        }
        for r in &self.releases {
            out.extend_from_slice(&r.clock.hi.to_le_bytes());
            out.extend_from_slice(&r.clock.lo.to_le_bytes());
            out.extend_from_slice(&r.gathered.to_le_bytes());
        }
    }

    fn check_state(&self, bytes: &[u8]) -> Result<(), StateError> {
        if bytes.len() < HEADER_LEN {
            return Err(StateError::Length {
                expected: HEADER_LEN,
                found: bytes.len(),
            });
        }
        if u32_at(bytes, 0) != STATE_VERSION || u64_at(bytes, 4) != self.digest {
            return Err(StateError::InvalidValue);
        }
        let n = u32_at(bytes, HEADER_LEN - 4) as usize;
        let faces_at = PER_PARCEL.saturating_mul(n).saturating_add(HEADER_LEN);
        let expected = faces_at.saturating_add(PER_FACE * self.releases.len());
        if bytes.len() != expected {
            return Err(StateError::Length {
                expected,
                found: bytes.len(),
            });
        }
        let ledger = ledger_at(bytes);
        let mut sum = 0i128;
        for i in 0..n {
            let q = i64_at(bytes, HEADER_LEN + i * PER_PARCEL + 96);
            if q <= 0 {
                return Err(StateError::InvalidValue);
            }
            sum += i128::from(q);
        }
        let due = release_at();
        let mut taken_in = i128::from(ledger.emitted);
        for f in 0..self.releases.len() {
            let r = release_from(bytes, faces_at + f * PER_FACE);
            if r.clock.is_negative() || r.clock >= due || r.gathered < 0 {
                return Err(StateError::InvalidValue);
            }
            taken_in += i128::from(r.gathered);
        }
        let down = [ledger.landed, ledger.floor, ledger.escaped];
        let all = down.iter().map(|v| i128::from(*v)).sum::<i128>() + sum;
        if down.iter().any(|v| *v < 0)
            || all != i128::from(ledger.emitted)
            || taken_in > i128::from(i64::MAX)
        {
            return Err(StateError::InvalidValue);
        }
        Ok(())
    }

    fn read_state(&mut self, bytes: &[u8]) {
        self.steps = u64_at(bytes, 12);
        self.ledger = ledger_at(bytes);
        let n = u32_at(bytes, HEADER_LEN - 4) as usize;
        self.parcels = (0..n)
            .map(|i| {
                let at = HEADER_LEN + i * PER_PARCEL;
                let f = |j: usize| fix_at(bytes, at + 16 * j);
                Parcel {
                    pos: [f(0), f(1), f(2)],
                    vel: [f(3), f(4), f(5)],
                    quanta: i64_at(bytes, at + 96),
                }
            })
            .collect();
        let faces_at = HEADER_LEN + n * PER_PARCEL;
        for (f, r) in self.releases.iter_mut().enumerate() {
            *r = release_from(bytes, faces_at + f * PER_FACE);
        }
    }
}

fn release_from(bytes: &[u8], at: usize) -> Release {
    Release {
        clock: fix_at(bytes, at),
        gathered: i64_at(bytes, at + 16),
    }
}

fn vec_zeros(n: usize) -> Vec<i64> {
    core::iter::repeat_n(0, n).collect()
}

fn ledger_at(bytes: &[u8]) -> SprayLedger {
    SprayLedger {
        emitted: i64_at(bytes, 20),
        landed: i64_at(bytes, 28),
        floor: i64_at(bytes, 36),
        escaped: i64_at(bytes, 44),
    }
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    let mut x = [0u8; 4];
    x.copy_from_slice(&b[at..at + 4]);
    u32::from_le_bytes(x)
}
fn u64_at(b: &[u8], at: usize) -> u64 {
    let mut x = [0u8; 8];
    x.copy_from_slice(&b[at..at + 8]);
    u64::from_le_bytes(x)
}
fn i64_at(b: &[u8], at: usize) -> i64 {
    u64_at(b, at) as i64
}
fn fix_at(b: &[u8], at: usize) -> Fix128 {
    Fix128::from_raw(i64_at(b, at), u64_at(b, at + 8))
}

// The spray's oracles compile as lib tests too, so its lines count in the `--lib` coverage
// (the same file runs as the integration test `analytic_water_spray`).
#[cfg(test)]
#[path = "../tests/analytic_water_spray.rs"]
mod analytic_water_spray_oracle;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::det_math::exp64;

    /// A clock never runs backwards: a substep below zero is out of range before any field is
    /// read (this context has none, so a substep of 1/240 s stops at the first), and the state
    /// keeps every byte.
    #[test]
    fn a_substep_below_zero_is_out_of_range() {
        use crate::water_film::{FilmBed, FilmConfig, FilmEdge, FilmScheme};
        use crate::world_participant::{ForceAccumulator, PortId};
        let cm = Fix128::from_ratio(1, 100);
        let origin = (Fix128::ZERO, Fix128::ZERO);
        let bed = FilmBed::from_heights(1, 1, cm, origin, &[cm], 1).expect("bed");
        let ports = FilmSprayPorts {
            emit: PortId::new(1),
            surface: PortId::new(2),
            land: PortId::new(3),
        };
        let film = WaterFilm::new(
            FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Open),
            bed,
        )
        .expect("film")
        .with_spray_ports(ports)
        .expect("ports");
        let one = Fix128::ONE;
        let air = SprayConfig::water_in_air(cm.half(), Fix128::ZERO, [-one; 3], [one; 3]);
        let mut s = WaterSpray::new(air, vec![SpraySource::from_film(&film, ports)], vec![])
            .expect("spray");
        assert!(s.launch(Parcel {
            pos: [Fix128::ZERO; 3],
            vel: [Fix128::ZERO; 3],
            quanta: 3,
        }));
        let mut before = Vec::new();
        s.write_state(&mut before);
        let step = Fix128::from_ratio(1, 240);
        for (h, fault) in [
            (-Fix128::from_raw(0, 1), ParticipantFault::OutOfRange),
            (-step, ParticipantFault::OutOfRange),
            (step, ParticipantFault::InvalidState),
        ] {
            let mut forces = ForceAccumulator::new(0);
            let mut ctx = SubstepCtx::new(&[], &mut forces, 0, 1, h).expect("ctx");
            assert_eq!(s.substep(&mut ctx, h), Err(fault));
            let mut after = Vec::new();
            s.write_state(&mut after);
            assert_eq!(after, before);
        }
    }

    /// oracle: from rest and with `u = 0`, `w' = g − k w (w + g T) = k (a − w)(w + b)` with
    /// `a, b = √(p²/4 + g/k) ∓ p/2`, `p = g T`, has the solution `w = (a E − b)/(1 + E)`,
    /// `E = (b/a) e^{k (a + b) t}`. One coarse step of 1/4 s must not pass it, or the flight
    /// time of the bound could come out too short. The step that takes the braking at the
    /// speed it starts from gives `g d = 2.45` m/s, above it for every droplet here. The
    /// step must also move: at least half the closed form.
    #[test]
    fn the_slow_fall_step_stays_below_the_closed_form() {
        let g = Fix128::from_ratio(980_665, 100_000);
        let (gf, t) = (g.to_f64(), release_interval());
        for mm in [1i64, 2, 5] {
            let one = Fix128::ONE;
            let c = SprayConfig::water_in_air(
                Fix128::from_ratio(mm, 1000),
                Fix128::ZERO,
                [-one; 3],
                [one; 3],
            );
            let k = 3.0 * 1.204 * 0.47 / (4.0 * 998.2 * mm as f64 / 1000.0);
            let p = gf * t.to_f64();
            let root = (p * p / 4.0 + gf / k).sqrt();
            let (a, b) = (root - p / 2.0, root + p / 2.0);
            let e = b / a * exp64(k * (a + b) * 0.25);
            let closed = (a * e - b) / (1.0 + e);
            let w = slow_fall_step(
                Fix128::ZERO,
                Fix128::from_ratio(1, 4),
                g,
                c.drag_constant(),
                Fix128::ZERO,
                t,
            )
            .expect("step")
            .to_f64();
            assert!(w <= closed, "{mm} mm: step {w}, closed form {closed}");
            assert!(w >= closed / 2.0, "{mm} mm: step {w}, closed form {closed}");
            assert!(gf * 0.25 > closed, "{mm} mm: the coarse step tells nothing");
        }
    }
}
