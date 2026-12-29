//! # MODEL
//!
//! - **Equations**: a thin water layer of depth `h ≥ 0` over a fixed bed `b` on a square grid
//!   of cells of side `l`, gravity along −y. Mass: `∂h/∂t + ∇·q = r − e`, with `r` the rain
//!   rate and `e` the evaporation rate (both m/s) ([`WaterFilm::step_once`]). The regimes,
//!   chosen per face from the declared deepest film `h_film` ([`FilmConfig::film_depth_max`])
//!   and join step `J` ([`FilmConfig::pool_join_step`], [`join_step`]):
//!
//!   | regime | where | treated by | holds exactly |
//!   |---|---|---|---|
//!   | film | `h_f ≤ h_film` | explicit flux `q = sign(Δη)·min(g h_f³ \|Δη\| / (3ν l), h_f √(g h_f))`, lubrication (viscous, Nusselt) capped by critical | steady film depth (Nusselt, a stroke's sampled section), critical outflow over a free edge |
//!   | still pool | `h_f > h_film` and `\|Δη\| ≤ J`, its throughflow within its level tolerance | the faces' cells are joined (union-find) and levelled exactly in integers | level surface, overflow at the rim height, fill level against volume |
//!   | deep flow | a pool whose throughflow (rim flow, rain and deposits inside it) needs a gradient `ΔH = 3 ν Q L² / (g h̄³ A)` beyond its tolerance, or any other deep face on level ground, wet or dry ahead, or over a bed step up to `h_film` | its cells step on their own: the film flux, stiffness `⌈8 min(lub, crit) / E⌉` (the face's diffusion number), step (4) | uniform flow in a channel deeper than the film, the gradient of a pool fed from inside, a letter filling from its runoff |
//!   | step in the bed | `h_f > h_film` over a bed step taller than `h_film`, or an open edge | with `H`, `h₂` the two surfaces over the crest: the broad-crested weir `q = (2/3)^{3/2} √g H^{3/2}` for `h₂ ≤ 2H/3`, the submerged weir `q = h₂ √(2g (H − h₂))` above, at most the lubrication flux ([`weir_transfer`]), stiffness `⌈8 t_w / E⌉`, step (4) | the head of a pool spilling over a sill, the time two basins take to level over a submerged step |
//!   | out of range | more passes over the deep faces than [`FilmConfig::max_local_substeps`], in stages too | [`ParticipantFault::OutOfRange`], the state unchanged, the cells in [`WaterFilm::last_band_cells`] | — |
//!
//!   `η = b + h`; `h_f = max(η_L, η_R) − max(b_L, b_R)` (zero or above) is the depth over the
//!   higher bed of the two cells ([`face_depth`]), so no water crosses a face while the
//!   surface stands below the higher bed: a basin holds water until its surface passes the
//!   rim. On a steady incline of angle `α` the film flux is the Nusselt flux
//!   `q = g h³ sinα / (3ν)`. The film flux is evaluated in integers: with `H = h_f` and
//!   `E = |Δη|` in quanta, the lubrication transfer is `⌊H³E / D_l⌋` and the critical transfer
//!   `⌊⌊√(H³)⌋ · N_c / 2⁶⁴⌋`, both floored, with `D_l = 3 ν l² 2⁹⁶ / (g Δt)` and
//!   `N_c = √g Δt / l · 2⁴⁸` taken once per substep as the raw bits of their [`Fix128`] values
//!   ([`FluxConstants`]); a product past 128 bits saturates, which is exact because it then
//!   exceeds the `⌊h_f/4⌋` cap ([`MAX_LUBRICATION_DIVISOR`], [`MAX_FACE_DEPTH`]).
//!
//!   Discretisation: each substep (1) adds rain and removes evaporation, (2) joins pools
//!   and levels each exactly: the common surface `η*` is the largest with
//!   `Σ max(η* − b, 0) ≤ V` over its cells (bisection on integers), the remainder one quantum
//!   each to the lowest-index cells with `b ≤ η*`, (3) moves water across every other face
//!   at once, each face read from the same state:
//!   `t = min(⌊|q|·Δt/l⌋, ⌊|Δη|/8⌋, ⌊h_f/4⌋)` with the sign of `Δη`
//!   ([`simultaneous_transfer`]), the moves summed per cell, so the result does not depend on
//!   the order the faces are visited and no cell gives more than it holds. The potential
//!   `P = Σ (η² − b²)` falls with every film move: with `δ` the change per cell,
//!   `ΔP = −2 Σ_f t_f Δη_f + Σ_c δ_c²`; `t ≤ Δη/8` gives `Σ t Δη ≥ 8 Σ t²` and four faces per
//!   cell give `Σ δ² ≤ 8 Σ t²`, so `ΔP ≤ −8 Σ t² < 0` when anything moves; levelling a pool
//!   never raises it. (4) the faces of the deep-flow and
//!   overfall regimes then take `k` local substeps of `Δt / k` each, every one from the state
//!   the last left and with the still pools they touch levelled after it; `k` is the largest
//!   stiffness of any of them, from the state at the start of the substep
//!   ([`WaterFilm::last_local_substeps`]). Where `k` passes the ceiling
//!   [`FilmConfig::max_local_substeps`] (and only there: the ceiling selects the method) they
//!   take eight equal parts of `s` stages of the first-order Runge-Kutta-Legendre method (Meyer,
//!   Balsara and Aslam 2014) on the water across each face, a touched still pool being one
//!   node. Each part counts its stages from the state it starts from: `s` is the smallest odd
//!   number, three or more, with `s (s + 1) ≥ 1.5 · 8 H³ / D` over the faces, `D` being `D_l`
//!   for an eighth of `Δt`; no face moves more than its lubrication flux `H³ E / D`, so the
//!   flux over surface step of the weirs and of the critical flux is covered too. The factor
//!   1.5 is the margin for the slope of the flux against the depth; it does not cover a ceiling
//!   set far below 256, nor depth that grows inside one part after its count was taken: there
//!   the check on `P` is the guard. The stages carry 16 bits below the
//!   quantum; what crossed a face in a part is cut to whole quanta and moved once, so the
//!   volume is exact whatever the stages did. The advance is refused, the state unchanged,
//!   before the first pass if the first count and seven times three pass the ceiling, before a
//!   later part if its count does with the passes already made, if a wave crosses more than
//!   eight cells in the substep, or if after a part a cell holds less than nothing or `P`, with
//!   the water past an open edge counted at the bed of its cell, has risen by more than
//!   rounding can raise it, `Σ 2 s (|Δη| + 1)` over the faces at the end of the part (a stage
//!   reads heights cut to whole quanta and multiplies them by the stiffness of the face, which
//!   puts what crosses it off by up to `s` quanta); unlike in (3) that is checked, not proved,
//!   and a fault smaller than this allowance is not seen. Stages
//!   can leave a cell lower than all its neighbours for a substep, which the equation does not:
//!   such holes are counted ([`WaterFilm::last_deep_work`]) and stop nothing. The substep is
//!   `Δt = h / ⌈h / Δt_s⌉` with
//!   `Δt_s = min(Δt_max, 3 ν l² / (8 g h_film³))` ([`WaterFilm::substep`],
//!   [`WaterFilm::subcycles`]), from declared inputs only: no film face then meets the
//!   `⌊|Δη|/8⌋` cap ([`WaterFilm::last_cap_faces`] counts any that does).
//! - **Units**: SI. Lengths and depths m, time s, `q` m²/s, `g` m/s², `ν` m²/s, rates m/s
//!   (rain given in mm/h converts with [`FilmConfig::rain_mm_per_hour`]). The depth is held
//!   as an integer number of quanta of `2⁻³²` m ([`DEPTH_QUANTUM_BITS`],
//!   [`metres_to_quanta`]); fluxes and rates are [`Fix128`]. `h_film` m, `J` and the pool
//!   tolerance as fractions of a depth.
//! - **Conservation**: volume is conserved exactly, as integers: a transfer leaves one cell
//!   and enters the other, levelling redistributes a pool's own volume
//!   ([`WaterFilm::step_once`]); the ledger `Σ depth = initial + rain + deposits − evaporation
//!   − outflow over open edges` holds to the last quantum ([`FilmLedger::expected`]). Momentum
//!   is not modelled (no inertia).
//! - **Range**: cell side `l` from 1 mm to 1 m ([`FilmBed::from_heights`]). The lubrication
//!   flux holds for `Re ≤ 500` and `Fr < 1`; at `Fr ≥ 1` the critical cap gives the critical
//!   depth `(q²/g)^{1/3}`. The film regime is resolved at the derived substep (a stroke of
//!   1 mm at slope 1/200 matches the sampled-section closed form to `5·10⁻⁶` at 1 cm cells,
//!   one notch longer `Δt` misses by +9 % at 2 cm and −20 % at 1 cm). Measured on 2 cm cells:
//!   between the deepest film the substep serves and the depth where a flowing pool stays
//!   within 1 % of level lies a band (1.6–5.4 mm at slope 1/1000, 1.6–3.1 mm at 1/200, none at
//!   1/50 where the flow is supercritical); the cells in it step at local substeps (measured:
//!   uniform flow 2.5 mm deep at 1/200 and 3 mm at 1/1000 on 2 cm cells within `5·10⁻⁵` of
//!   the closed form at 6 and 8 local substeps), only where it is. That stages give the answer
//!   of short steps is measured, not proved: a mound of 1 mm on 5 mm of water stays within a
//!   twentieth of what the water moved, and a basin 20 mm deep that empties through an outlet
//!   holds after 1.5 s the volume of a sixteenth of the substep to `10⁻³` of what left it.
//!   A pool stays levelled while
//!   its throughflow needs `ΔH ≤ max(tolerance · h̄, 7 quanta per cell of length)`
//!   ([`FilmConfig::pool_level_tolerance`], default 1 %): a level pool stands in for that
//!   gradient, and the tolerance is the error accepted. A free overfall matches the
//!   broad-crested weir to `1.1·10⁻³` at the film substep. The submerged
//!   weir is Bernoulli's equation without a loss, an upper estimate: no measured accuracy at a
//!   broad crest is known to us. An edge one cell wide meets the rule on both its faces and
//!   carries 0.81 of the flux of one edge, 0.71 near equal levels. A smooth slope that falls
//!   by more than `h_film` per cell (10 % on 1 cm cells, 5 % on 2 cm) is a stair of such
//!   steps, not a slope: uniform flow of `5·10⁻⁴` m²/s stands 2.9 mm deep on 9 % and 4.5 mm on
//!   11 % (1 cm cells). A front runs onto dry ground at the critical flux, without inertia:
//!   for a steady pour into one 1 cm cell on level ground it lies 0.25 s to 2 s after the
//!   start within 1 % of the shallow-water equations with laminar drag at 20 ml/s, up to 14 %
//!   behind them at 50 ml/s and up to 31 % at 200 ml/s (from our own programs, their
//!   shallow-water solver checked against Ritter's dam break without drag only). The depth
//!   where the water comes down is set by the cell, `(Q / (4 l √g))^{2/3}`, and is no
//!   prediction. A dam let go passes up to 2.7 times too much water at first (3 mm to 30 mm
//!   deep, 0.2 s). More than [`FilmConfig::max_subcycles`]
//!   substeps, a depth leaving the integer range, a cell or face depth above 4 m ([`MAX_FACE_DEPTH`])
//!   or more passes than [`FilmConfig::max_local_substeps`], a substep so short that
//!   `D_l` passes 2⁹⁸ is [`ParticipantFault::OutOfRange`] and
//!   changes nothing ([`WaterFilm::advance`]).
//! - **Approximations**: 2.5D, one depth per column, the bed a height field sampled once per
//!   cell centre ([`FilmBed::from_height_fn`], [`FilmBed::from_sdf`]); gravity along −y only;
//!   no inertia, surface tension, contact angle or infiltration ([`simultaneous_transfer`]);
//!   rain uniform over the grid and evaporation at a fixed rate on wet cells; a still pool
//!   rises everywhere at once (no waves, surges or sloshing: a 7 m groove 3 cm deep would
//!   take 13 s for a gravity wave to cross), no splash; a point inflow lands in one cell at once
//!   (feed per substep, not per second);
//!   the bed is fixed while the film steps, a new one is
//!   set with [`WaterFilm::set_bed`]. Rest: pools are level to one quantum; a film stops
//!   where its lubrication transfer rounds to zero, `H³E < D_l`, so a flat film rests at
//!   about `D_l^{1/4}` (37 µm at `l` = 1 cm and `Δt` = 1/256 s, measured 38 µm). The join
//!   step bounds the jump when two pools meet: they join only when their surfaces are within
//!   `J` of each other, so levelling at the join moves at most `J`.
//! - **Cost**: `examples/water_film_step_time.rs`, WebAssembly on three x86-64 servers, cells
//!   of 1 cm, eight advances of 1/480 s a frame, at most 256 passes; the dearest frame by the
//!   median of three runs, on the fastest and on the slowest server, over the length of time
//!   named. The cost follows the number of deep faces: a puddle on a dry floor gets dearer
//!   while it spreads, until it is one still pool. Over 30 s, rain of 100 mm/h, an outlet one
//!   cell wide with 10 mm of water behind it: 4.1 to 8.1 ms on 50 × 40 cells (second 4), 8.7
//!   to 16.8 ms on 74 × 64 (second 5). Over 30 s, poured on one cell of a dry floor between
//!   walls: 20 ml/s 9.2 to 17.0 ms on 40 × 40 (second 11 or 12) and 23.6 to 45.7 ms on 64 × 64
//!   (second 29, still growing), 50 ml/s 17.3 to 33.5 ms and 44.4 to 83.8 ms (second 13). On
//!   the slowest server such a pour passes 8 ms after 6 to 7 s at 20 ml/s and after 1 s at 50
//!   ml/s. Over 30 s, a channel one cell wide with 10 to 20 mm, fed at its upper end: 0.2 ms.
//!   Over 10 s, a letter of 18 × 22 cells, nearly full, poured 100 ml/s: 6 mm deep 5.3 to 9.9
//!   ms, 30 mm deep 4.9 to 8.7 ms, 100 mm deep 22.9 to 39.7 ms. Over 1.5 to 2 s only, and not
//!   past their dearest frame: an outlet two cells wide with 20 mm, 34 to 124 ms; 200 ml/s,
//!   230 to 474 ms. The first frame of a program is dearer while the engine warms up (7.0 to
//!   10.4 ms in the outlet scene on 50 × 40), less so after one frame of another small world
//!   (2.6 to 5.1 ms).
//! - **Tiers**: L0 only.
//! - **Validation**: `tests/analytic_water_film.rs::piled_deep_water_levels::a_pour_runs_over_dry_ground::a_pour_stands_at_the_critical_depth_of_its_cell::a_dam_break_passes_no_more_than_the_critical_flux::the_potential_never_rises_without_a_source::a_column_spilling_four_ways_never_goes_negative::volume_is_conserved_to_the_last_quantum::a_groove_overflows_at_its_rim_height::a_groove_fills_in_the_closed_form_time::rewind_and_rerun_are_bit_identical::face_order_does_not_change_the_state::a_tampered_payload_is_refused::degenerate_inputs_are_refused::the_film_steps_and_rewinds_inside_a_world::a_steady_film_on_an_incline_has_the_nusselt_depth::a_wet_cell_dries_in_the_closed_form_time::an_sdf_bed_and_a_height_bed_agree::the_substep_count_depends_on_declared_inputs_only::the_mixed_scene_digest_is_pinned::the_integer_square_root_is_exact::the_flux_law_holds_at_its_bounds::a_cell_drains_over_its_edges_at_the_critical_rate::a_flowing_channel_deeper_than_the_film_is_stepped_not_levelled::a_filling_groove_is_accepted_and_levels::flow_along_a_stroke_has_the_lubrication_depth::a_spill_onto_a_dry_floor_finds_its_level::two_basins_join_over_a_sill_without_a_jump::the_join_step_is_one_percent_of_the_shallower_side::a_free_overfall_drains_at_the_weir_rate::flow_in_the_band_has_the_lubrication_depth::a_pool_fed_from_inside_keeps_its_gradient::a_pool_fed_by_rain_keeps_its_gradient::a_letter_fills_from_its_runoff::a_new_bed_keeps_every_cells_water::a_face_deeper_than_the_law_accepts_is_refused::a_drowned_sill_finds_its_level::a_step_in_the_bed_takes_the_free_and_the_submerged_weir::two_basins_level_over_a_submerged_step_in_the_closed_form_time::a_slope_steeper_than_the_film_per_cell_is_a_stair_of_weirs::a_gently_fed_pool_stays_level::a_supercritical_deep_face_takes_its_critical_count::a_pool_deeper_than_the_law_accepts_is_refused::water_poured_four_billion_cells_away_is_outside::a_grid_whose_cell_count_overflows_is_refused::stages_match_many_short_steps_in_two_dimensions::a_wave_faster_than_a_cell_a_substep_keeps_its_shape::a_checkerboard_dies_out::a_basin_empties_through_its_outlet_as_with_short_steps::ordinary_scenes_stay_below_the_ceiling::the_height_of_the_ground_does_not_matter::stages_carry_less_than_a_quantum::a_wave_past_eight_cells_a_substep_is_refused::the_ceiling_selects_the_method::each_eighth_counts_its_own_stages::two_small_pools_level_in_stages::a_drop_on_still_water_digs_no_hole::stages_leave_the_holes_that_local_substeps_leave`
//!
//! Author: Moroya Sakamoto

use crate::det_hash::DetHasher;
use crate::math::Fix128;
use crate::sdf_collider::SdfField;
use crate::world_participant::{
    ObservationSink, Participant, ParticipantFault, ParticipantKind, Port, PortId, StateError,
    StepRule, SubstepCtx,
};
use core::hash::Hasher;

#[cfg(not(feature = "std"))]
use alloc::sync::Arc;
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;
#[cfg(feature = "std")]
use std::sync::Arc;

/// Snapshot tag of [`WaterFilm`]: the ASCII code `FILM`, big endian.
pub const WATER_FILM_PARTICIPANT_KIND: ParticipantKind =
    ParticipantKind::new(u32::from_be_bytes(*b"FILM"));

/// Bits below the metre in a depth quantum: one quantum is `2⁻³²` m.
pub const DEPTH_QUANTUM_BITS: u32 = 32;

/// Observation channel: total water volume (m³).
pub const WATER_FILM_OBS_VOLUME: u32 = 0;
/// Observation channel: substeps taken by the last [`Participant::substep`].
pub const WATER_FILM_OBS_SUBCYCLES: u32 = 1;
/// Observation channel: number of wet cells.
pub const WATER_FILM_OBS_WET_CELLS: u32 = 2;

const STATE_VERSION: u32 = 2;
// version, digest, generation, steps, two carries, ledger (5), last substeps, last moved
const HEADER_LEN: usize = 4 + 8 + 8 + 8 + 16 + 16 + 8 * 5 + 4 + 8;
// per cell: depth i64, substeps since wet u32, water deposited since the last advance i64
const PER_CELL: usize = 8 + 4 + 8;

/// Metres to whole depth quanta, floored.
#[must_use]
pub fn metres_to_quanta(m: Fix128) -> i64 {
    let raw = ((m.hi as i128) << 64) | (m.lo as i128);
    (raw >> (64 - DEPTH_QUANTUM_BITS)) as i64
}

/// Depth quanta to metres (exact).
#[must_use]
pub fn quanta_to_metres(q: i64) -> Fix128 {
    let raw = (q as i128) << (64 - DEPTH_QUANTUM_BITS);
    Fix128::from_raw((raw >> 64) as i64, raw as u64)
}

/// Metres as a fractional number of quanta (`m · 2³²`, exact shift).
fn metres_in_quanta(m: Fix128) -> Fix128 {
    let raw = (((m.hi as i128) << 64) | (m.lo as i128)) << DEPTH_QUANTUM_BITS;
    Fix128::from_raw((raw >> 64) as i64, raw as u64)
}

/// How the face flux is computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FilmScheme {
    /// Lubrication flux capped by the critical flux, every face at once from the same state,
    /// each face moving at most `⌊|Δη|/8⌋` and `⌊h_f/4⌋`; no inertia, no flux state.
    DiffusionWave,
}

/// What happens at the edge of the grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilmEdge {
    /// A wall: nothing crosses the edge.
    Closed,
    /// Water leaves over the edge as onto a dry cell with the same bed; it is counted in
    /// [`FilmLedger::outflow`] and never comes back.
    Open,
}

/// Why a bed or film could not be built.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FilmBuildError {
    /// The grid has no cells, the heights do not match it, or a new bed is on another grid
    /// or does not raise the generation.
    BadGrid,
    /// The cell side is outside 1 mm .. 1 m.
    CellOutOfRange,
    /// The SDF has no surface between the two heights at some column.
    NoSurface,
    /// A configuration value is out of range.
    BadConfig,
    /// The SDF of [`FilmBed::from_sdf`] has walls with no positive clearance, so the sign
    /// of its distance at a point cannot be trusted; checked right before each read.
    Walled(crate::sdf_collider::WalledFieldRefusal),
}

/// The bed under the film: one height per cell centre, in depth quanta, with a generation
/// number that a rebuilt bed must raise ([`WaterFilm::set_bed`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FilmBed {
    nx: usize,
    nz: usize,
    cell: Fix128,
    origin_x: Fix128,
    origin_z: Fix128,
    heights: Vec<i64>,
    generation: u64,
}

impl FilmBed {
    /// A bed of `nx × nz` cells of side `cell` (m), cell `(i, k)` centred at
    /// `(origin.0 + (i + ½)·cell, origin.1 + (k + ½)·cell)`, heights in metres row-major
    /// (`i + k·nx`), quantised (floored) once.
    ///
    /// # Errors
    ///
    /// [`FilmBuildError::BadGrid`] or [`FilmBuildError::CellOutOfRange`].
    pub fn from_heights(
        nx: usize,
        nz: usize,
        cell: Fix128,
        origin: (Fix128, Fix128),
        heights_m: &[Fix128],
        generation: u64,
    ) -> Result<Self, FilmBuildError> {
        if nx == 0 || nz == 0 || nx.checked_mul(nz) != Some(heights_m.len()) {
            return Err(FilmBuildError::BadGrid);
        }
        if cell < Fix128::from_ratio(1, 1000) || cell > Fix128::ONE {
            return Err(FilmBuildError::CellOutOfRange);
        }
        Ok(Self {
            nx,
            nz,
            cell,
            origin_x: origin.0,
            origin_z: origin.1,
            heights: heights_m.iter().map(|h| metres_to_quanta(*h)).collect(),
            generation,
        })
    }

    /// The centre of cell `(i, k)` in metres.
    #[must_use]
    pub fn centre(&self, i: usize, k: usize) -> (Fix128, Fix128) {
        let half = self.cell.half();
        (
            self.origin_x + self.cell * Fix128::from_int(i as i64) + half,
            self.origin_z + self.cell * Fix128::from_int(k as i64) + half,
        )
    }

    /// A bed sampled from a height function `height(x, z)` (m, f32) at the cell centres.
    ///
    /// # Errors
    ///
    /// As [`Self::from_heights`].
    pub fn from_height_fn(
        nx: usize,
        nz: usize,
        cell: Fix128,
        origin: (Fix128, Fix128),
        generation: u64,
        height: impl Fn(f32, f32) -> f32,
    ) -> Result<Self, FilmBuildError> {
        let mut bed = Self::from_heights(
            nx,
            nz,
            cell,
            origin,
            &vec_of(
                nx.checked_mul(nz).ok_or(FilmBuildError::BadGrid)?,
                Fix128::ZERO,
            ),
            generation,
        )?;
        for k in 0..nz {
            for i in 0..nx {
                let (x, z) = bed.centre(i, k);
                bed.heights[i + k * nx] =
                    metres_to_quanta(Fix128::from_f32(height(x.to_f32(), z.to_f32())));
            }
        }
        Ok(bed)
    }

    /// A bed sampled from the zero set of an SDF: at each cell centre the surface height
    /// between `y_range.0` (inside, distance < 0) and `y_range.1` (outside, distance > 0),
    /// found by 48 bisections on the distance's sign (f32).
    ///
    /// # Errors
    ///
    /// [`FilmBuildError::NoSurface`] when a column has no sign change between the two
    /// heights, [`FilmBuildError::Walled`] when a read of the field is refused (each is a
    /// point read, reach 0, checked right before it is made: a field answers through
    /// `&self` and may change its walls at any time), otherwise as [`Self::from_heights`].
    pub fn from_sdf(
        nx: usize,
        nz: usize,
        cell: Fix128,
        origin: (Fix128, Fix128),
        generation: u64,
        field: &dyn SdfField,
        y_range: (f32, f32),
    ) -> Result<Self, FilmBuildError> {
        let mut bed = Self::from_heights(
            nx,
            nz,
            cell,
            origin,
            &vec_of(
                nx.checked_mul(nz).ok_or(FilmBuildError::BadGrid)?,
                Fix128::ZERO,
            ),
            generation,
        )?;
        for k in 0..nz {
            for i in 0..nx {
                let (xf, zf) = bed.centre(i, k);
                let (x, z) = (xf.to_f32(), zf.to_f32());
                let (mut lo, mut hi) = y_range;
                let distance = |y: f32| {
                    let _point_read = crate::sdf_collider::checked_reach(field, 1.0, 0.0)
                        .map_err(FilmBuildError::Walled)?;
                    Ok::<f32, FilmBuildError>(field.distance(x, y, z))
                };
                if distance(lo)? >= 0.0 || distance(hi)? <= 0.0 {
                    return Err(FilmBuildError::NoSurface);
                }
                for _ in 0..48 {
                    let mid = lo + (hi - lo) * 0.5;
                    if distance(mid)? < 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                bed.heights[i + k * nx] = metres_to_quanta(Fix128::from_f32(lo + (hi - lo) * 0.5));
            }
        }
        Ok(bed)
    }

    /// Cells along x.
    #[must_use]
    pub fn nx(&self) -> usize {
        self.nx
    }
    /// Cells along z.
    #[must_use]
    pub fn nz(&self) -> usize {
        self.nz
    }
    /// Cell side (m).
    #[must_use]
    pub fn cell(&self) -> Fix128 {
        self.cell
    }
    /// Generation number.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }
    /// Bed heights in depth quanta, row-major.
    #[must_use]
    pub fn heights(&self) -> &[i64] {
        &self.heights
    }

    fn hash_into(&self, h: &mut DetHasher) {
        h.write(&(self.nx as u64).to_le_bytes());
        h.write(&(self.nz as u64).to_le_bytes());
        for f in [self.cell, self.origin_x, self.origin_z] {
            h.write(&f.hi.to_le_bytes());
            h.write(&f.lo.to_le_bytes());
        }
        h.write(&self.generation.to_le_bytes());
        for b in &self.heights {
            h.write(&b.to_le_bytes());
        }
    }
}

/// The cell along one axis of a grid of `n` cells that a distance of `cells` cell sides from
/// the grid's first edge falls in; `None` outside the grid. The whole 64-bit count is compared
/// before it becomes a `usize`, so a point 2³² cells away is outside on a 32-bit target too.
pub(crate) fn cell_index(cells: Fix128, n: usize) -> Option<usize> {
    usize::try_from(cells.floor().hi).ok().filter(|&i| i < n)
}

fn vec_of<T: Clone>(n: usize, v: T) -> Vec<T> {
    let mut out = Vec::with_capacity(n);
    out.resize(n, v);
    out
}

/// Constants of the film. Build it with [`FilmConfig::water`] and change fields from there;
/// [`WaterFilm::new`] checks the values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct FilmConfig {
    /// Flux scheme.
    pub scheme: FilmScheme,
    /// Edge condition.
    pub edge: FilmEdge,
    /// Gravity magnitude `g` (m/s², > 0), along −y.
    pub gravity: Fix128,
    /// Kinematic viscosity `ν` (m²/s, > 0).
    pub viscosity: Fix128,
    /// Rain rate (m/s, ≥ 0), uniform over the grid.
    pub rain: Fix128,
    /// Evaporation rate (m/s, ≥ 0) on wet cells.
    pub evaporation: Fix128,
    /// Depth (quanta, ≥ 0) above which a cell counts as wet.
    pub wet_threshold: i64,
    /// Longest substep `Δt_max` (s, > 0); the substep count depends on this and the step
    /// only ([`WaterFilm::subcycles`]).
    pub max_substep: Fix128,
    /// Most substeps one [`WaterFilm::advance`] may take (≥ 1).
    pub max_subcycles: u32,
    /// Deepest film (m, > 0) the lubrication flux serves: a face deeper than this joins its
    /// cells into a pool, levelled exactly. The substep is at most `3 ν l² / (8 g h³)` for
    /// this depth, so no lubrication face meets the `⌊|Δη|/8⌋` cap.
    pub film_depth_max: Fix128,
    /// How far a pool's surface may be from level (a fraction of its mean depth, ≥ 0)
    /// before a pool carrying flow is refused as outside the model: a level pool stands in
    /// for a surface that falls by `ΔH = 3 ν Q L² / (g h̄³ A)` across it, and the error is
    /// accepted while `ΔH ≤ tolerance · h̄` (never less than 7 quanta per cell of length).
    pub pool_level_tolerance: Fix128,
    /// Largest surface step (a fraction of the shallower side's depth, ≥ 0; never less than
    /// 7 quanta) across which a face deeper than the film joins two cells into one pool. A
    /// deeper face with a larger step (water standing over a sill against a lower basin)
    /// stays a face carrying the capped (critical) flux, so the lower side fills over time
    /// and the two join when their levels meet: levelling at a join moves at most this step.
    pub pool_join_step: Fix128,
    /// Most passes (≥ 1) a substep may take over the faces deeper than the film (a pool
    /// carrying throughflow, a deep lubrication face, a free overfall). It also selects the
    /// method: as many local substeps as are needed up to this ceiling, stages past it, and
    /// [`ParticipantFault::OutOfRange`] where the stages (24 passes or more) pass it too. Two
    /// films that differ only here can therefore differ in their water.
    pub max_local_substeps: u32,
}

impl FilmConfig {
    /// Water at 20 °C (`ν = 1.0e-6` m²/s) under standard gravity (`9.80665` m/s²), no rain,
    /// no evaporation, wet above 1 µm, substeps of at most 1/256 s, at most 65 536 substeps
    /// per advance.
    #[must_use]
    pub fn water(scheme: FilmScheme, edge: FilmEdge) -> Self {
        Self {
            scheme,
            edge,
            gravity: Fix128::from_ratio(980_665, 100_000),
            viscosity: Fix128::from_ratio(1, 1_000_000),
            rain: Fix128::ZERO,
            evaporation: Fix128::ZERO,
            wet_threshold: metres_to_quanta(Fix128::from_ratio(1, 1_000_000)),
            max_substep: Fix128::from_ratio(1, 256),
            max_subcycles: 1 << 16,
            film_depth_max: Fix128::from_ratio(1, 1000),
            pool_level_tolerance: Fix128::from_ratio(1, 100),
            pool_join_step: Fix128::from_ratio(1, 100),
            max_local_substeps: 1 << 12,
        }
    }

    /// A rate in mm/h as m/s (`mm_per_hour / 3 600 000`).
    #[must_use]
    pub fn rain_mm_per_hour(mm_per_hour: Fix128) -> Fix128 {
        mm_per_hour.div_int(3_600_000)
    }

    fn hash_into(&self, h: &mut DetHasher) {
        h.write(&[self.scheme as u8, self.edge as u8]);
        for f in [
            self.gravity,
            self.viscosity,
            self.rain,
            self.evaporation,
            self.max_substep,
        ] {
            h.write(&f.hi.to_le_bytes());
            h.write(&f.lo.to_le_bytes());
        }
        h.write(&self.wet_threshold.to_le_bytes());
        h.write(&self.max_subcycles.to_le_bytes());
        h.write(&self.film_depth_max.hi.to_le_bytes());
        h.write(&self.film_depth_max.lo.to_le_bytes());
        h.write(&self.pool_level_tolerance.hi.to_le_bytes());
        h.write(&self.pool_level_tolerance.lo.to_le_bytes());
        h.write(&self.pool_join_step.hi.to_le_bytes());
        h.write(&self.pool_join_step.lo.to_le_bytes());
        h.write(&self.max_local_substeps.to_le_bytes());
    }
}

/// Volume bookkeeping in depth quanta (one quantum over one cell).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FilmLedger {
    /// Water set at the start ([`WaterFilm::set_initial_depth`]).
    pub initial: i64,
    /// Rain added.
    pub rain: i64,
    /// Point deposits added ([`WaterFilm::deposit`]).
    pub deposits: i64,
    /// Evaporated.
    pub evaporated: i64,
    /// Left over open edges.
    pub outflow: i64,
}

impl FilmLedger {
    /// `initial + rain + deposits − evaporated − outflow`: what the film must hold.
    #[must_use]
    pub fn expected(&self) -> i64 {
        self.initial + self.rain + self.deposits - self.evaporated - self.outflow
    }
}

/// The depth over the higher bed of two cells: `max(η_L, η_R) − max(b_L, b_R)`, zero or
/// above (quanta).
#[must_use]
pub fn face_depth(b_l: i64, h_l: i64, b_r: i64, h_r: i64) -> i64 {
    let eta = (b_l + h_l).max(b_r + h_r);
    (eta - b_l.max(b_r)).max(0)
}

/// The join step of a face in quanta: `max(⌊fraction · min(h_a, h_b)⌋, 7)`.
#[must_use]
pub fn join_step(fraction: Fix128, h_a: i64, h_b: i64) -> i64 {
    (fraction * Fix128::from_int(h_a.min(h_b))).hi.max(7)
}

/// Largest face depth the flux law accepts, `2³⁴` quanta (4 m): `h_f³` then fits in 102 bits.
pub const MAX_FACE_DEPTH: u64 = 1 << 34;

/// Largest lubrication divisor `D_l` the flux law accepts (`2⁹⁸`): with `h_f ≤ 2³⁴` a product
/// `h_f³ |Δη|` that overflows 128 bits then means a lubrication transfer above `2³⁰` quanta,
/// more than any `⌊h_f/4⌋`, so saturating it is exact.
pub const MAX_LUBRICATION_DIVISOR: u128 = 1 << 98;

/// The two per-substep constants of the integer flux law, from the cell side `l`, the
/// substep `Δt`, gravity `g` and viscosity `ν` (all [`Fix128`]):
/// `lubrication = ⌊3 ν l² 2⁹⁶ / (g Δt)⌋` and `critical = ⌊√g · Δt / l · 2⁻¹⁶ · 2⁶⁴⌋`, each the
/// raw Q64.64 bits of the [`Fix128`] value (so rounded as [`Fix128`] multiplication, division
/// and square root round).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FluxConstants {
    /// `D_l`: the lubrication transfer is `⌊h_f³ |Δη| / D_l⌋` quanta.
    pub lubrication: u128,
    /// `N_c`: the critical transfer is `⌊⌊√(h_f³)⌋ · N_c / 2⁶⁴⌋` quanta.
    pub critical: u128,
    /// `N_w = C_w N_c` with `C_w = (2/3)^{3/2}`: the free-overfall (broad-crested weir)
    /// transfer is `⌊⌊√(H³)⌋ · N_w / 2⁶⁴⌋` quanta for a head `H` over the crest.
    pub weir: u128,
}

/// `(2/3)^{3/2} = √(8/27)`, the broad-crested weir coefficient of `q = C_w √g H^{3/2}`.
fn weir_coefficient() -> Fix128 {
    Fix128::from_ratio(8, 27).sqrt()
}

fn fix_bits(f: Fix128) -> u128 {
    ((f.hi as u128) << 64) | u128::from(f.lo)
}

impl FluxConstants {
    /// The constants for a substep `dt`; `None` when `dt`, `g`, `ν` or `l` is not positive or
    /// `D_l` exceeds [`MAX_LUBRICATION_DIVISOR`].
    #[must_use]
    pub fn new(cell: Fix128, dt: Fix128, g: Fix128, nu: Fix128) -> Option<Self> {
        if cell <= Fix128::ZERO || dt <= Fix128::ZERO || g <= Fix128::ZERO || nu <= Fix128::ZERO {
            return None;
        }
        let x = Fix128::from_int(3) * nu * cell * cell * Fix128::from_int(1i64 << 32) / (g * dt);
        let c = (g.sqrt() * dt / cell).shr_bits(16);
        let w = weir_coefficient() * c;
        if x.is_negative() || c.is_negative() || w.is_negative() {
            return None;
        }
        let lubrication = fix_bits(x);
        if lubrication == 0 || lubrication > MAX_LUBRICATION_DIVISOR {
            return None;
        }
        Some(Self {
            lubrication,
            critical: fix_bits(c),
            weir: fix_bits(w),
        })
    }
}

/// `⌊√n⌋` for a `u128` (exact).
#[must_use]
pub fn isqrt_u128(n: u128) -> u128 {
    crate::math::isqrt(n)
}

/// The lesser of the lubrication transfer `⌊v / D_l⌋` and another one, and whether the other is
/// the strictly lesser. The first is above `other` iff `v ≥ (other + 1) D_l`, so it is divided
/// out only where it counts. `v` is `None` past 128 bits, where the first has no end.
fn lesser_transfer(v: Option<u128>, lubrication: u128, other: u128) -> (u128, bool) {
    let above = other
        .checked_add(1)
        .and_then(|o| o.checked_mul(lubrication));
    match (v, above) {
        (None, _) => (other, other < u128::MAX),
        (Some(v), Some(above)) if v >= above => (other, true),
        (Some(v), _) => (v / lubrication, false),
    }
}

/// The film transfer over a face depth (its cube `h3`) and a surface step `e` without the
/// stability caps, and whether the critical flux holds it below the lubrication flux.
fn film_flow(h3: u128, e: u128, k: FluxConstants) -> (u128, bool) {
    let v = h3.checked_mul(e);
    // `⌊√h3⌋ ≥ 2^half`, so the critical transfer is at least `low`: a lubrication transfer up
    // to that is the lesser one without a square root
    let half = (127 - h3.max(1).leading_zeros()) / 2;
    let low = k.critical >> (64 - half);
    let in_reach = |v: &u128| {
        (low + 1)
            .checked_mul(k.lubrication)
            .is_none_or(|bound| *v < bound)
    };
    if let Some(v) = v.filter(in_reach) {
        return (v / k.lubrication, false);
    }
    lesser_transfer(v, k.lubrication, critical(h3, k.critical))
}

/// The critical transfer `⌊⌊√(H³)⌋ · N_c / 2⁶⁴⌋` (saturating).
fn critical(h3: u128, n_c: u128) -> u128 {
    isqrt_u128(h3)
        .checked_mul(n_c)
        .map_or(u128::MAX, |v| v >> 64)
}

/// The film transfer of a face and whether a stability cap held it below the lubrication
/// flux while that flux was below the critical one, computed once.
fn film_transfer(first: (i64, i64), second: (i64, i64), k: FluxConstants) -> Option<(i64, bool)> {
    let d_eta = (first.0 + first.1) - (second.0 + second.1);
    let hf = face_depth(first.0, first.1, second.0, second.1).unsigned_abs();
    if hf > MAX_FACE_DEPTH {
        return None;
    }
    let e = d_eta.unsigned_abs();
    if hf == 0 || e == 0 {
        return Some((0, false));
    }
    let caps = u128::from((e / 8).min(hf / 4));
    let h3 = u128::from(hf) * u128::from(hf) * u128::from(hf);
    let (flow, critical) = film_flow(h3, u128::from(e), k);
    let t = flow.min(caps);
    let capped = !critical && t < flow;
    let t = t as i64;
    Some((if d_eta > 0 { t } else { -t }, capped))
}

/// The water (quanta) a face moves in a substep when every face moves at once from the same
/// state, in integers: with `H = h_f` and `E = |Δη|` in quanta,
/// `t = min(⌊H³E / D_l⌋, ⌊⌊√(H³)⌋·N_c / 2⁶⁴⌋, ⌊E/8⌋, ⌊H/4⌋)` with the sign of `Δη`
/// (the lubrication and the critical transfer, each floored; a product past 128 bits
/// saturates, which is exact by [`MAX_LUBRICATION_DIVISOR`]). `None` when `H` exceeds
/// [`MAX_FACE_DEPTH`].
#[must_use]
pub fn simultaneous_transfer(
    first: (i64, i64),
    second: (i64, i64),
    k: FluxConstants,
) -> Option<i64> {
    film_transfer(first, second, k).map(|(t, _)| t)
}

/// [`simultaneous_transfer`] and whether a stability cap (`⌊|Δη|/8⌋` or `⌊h_f/4⌋`) held the
/// transfer below the lubrication flux while that flux was below the critical one (a
/// lubrication face outside its diffusion number).
#[must_use]
pub fn simultaneous_transfer_report(
    first: (i64, i64),
    second: (i64, i64),
    k: FluxConstants,
) -> Option<(i64, bool)> {
    film_transfer(first, second, k)
}

/// The transfer over a bed step before the stability caps, for a depth `h` of the higher
/// surface over the crest and a depth `below` of the lower one (0 when it stands at or below
/// the crest): the broad-crested weir while `below ≤ 2h/3`, the submerged weir above that,
/// neither above the lubrication flux of the drive `h − below`.
fn weir_flow(h: u64, below: u64, k: FluxConstants) -> u128 {
    let (h, below) = (u128::from(h), u128::from(below));
    let drive = h.saturating_sub(below);
    let h3 = h * h * h;
    let weir = if 3 * below > 2 * h {
        critical(2 * below * below * drive, k.critical)
    } else {
        critical(h3, k.weir)
    };
    lesser_transfer(h3.checked_mul(drive), k.lubrication, weir).0
}

/// The depths over the crest (the higher bed) of the higher and of the lower surface of a
/// face, each zero or above (quanta).
fn over_crest(first: (i64, i64), second: (i64, i64)) -> (u64, u64) {
    let crest = first.0.max(second.0);
    let (a, b) = (first.0 + first.1, second.0 + second.1);
    let over = |eta: i64| (eta - crest).max(0).unsigned_abs();
    (over(a.max(b)), over(a.min(b)))
}

/// The water (quanta) that crosses a step in the bed or an open edge in a substep. With `H`
/// and `h₂` the depths of the higher and the lower surface over the higher bed (the crest),
/// `h₂ = 0` when the lower one stands at or below it, the flux per unit width is
///
/// - `q = (2/3)^{3/2} √g H^{3/2}` for `h₂ ≤ 2H/3`: a broad-crested weir, which the water
///   below does not reach back over;
/// - `q = h₂ √(2g (H − h₂))` for `h₂ > 2H/3`: a submerged weir (Bernoulli from the upper
///   surface to the depth `h₂` over the crest, without a loss). At `h₂ = 2H/3` it has the
///   value and the slope of the first, at equal levels it is 0;
/// - never more than the lubrication flux `g H³ (H − h₂) / (3ν l)`.
///
/// `t = min(⌊H³(H−h₂) / D_l⌋, ⌊⌊√(H³)⌋·N_w / 2⁶⁴⌋ or ⌊⌊√(2h₂²(H−h₂))⌋·N_c / 2⁶⁴⌋, ⌊E/8⌋,
/// ⌊H/4⌋)` with `E = |Δη|` and the sign of `Δη`. `None` when `H` exceeds [`MAX_FACE_DEPTH`].
#[must_use]
pub fn weir_transfer(first: (i64, i64), second: (i64, i64), k: FluxConstants) -> Option<i64> {
    let d_eta = (first.0 + first.1) - (second.0 + second.1);
    let (h, below) = over_crest(first, second);
    if h > MAX_FACE_DEPTH {
        return None;
    }
    let caps = (d_eta.unsigned_abs() / 8).min(h / 4);
    if caps == 0 {
        return Some(0);
    }
    let t = weir_flow(h, below, k).min(u128::from(caps)) as i64;
    Some(if d_eta > 0 { t } else { -t })
}

/// How a face deeper than the film is stepped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FaceLaw {
    /// The film flux (lubrication capped by critical).
    Film,
    /// A free or submerged weir over a step in the bed or an open edge.
    Weir,
}

/// Pool id of a cell in no pool.
const NOT_POOLED: u32 = u32::MAX;

/// Equal parts a substep in stages is cut into. The stages of one part leave a Legendre
/// polynomial of a drop on still water, which can be negative (a hole, down to −0.4 of the
/// drop); its eighth power cannot.
const STAGED_PARTS: u32 = 8;

/// The least number of stages of a part.
const MIN_STAGES: u32 = 3;

/// A cell lower than all its neighbours by more than this (quanta, `10⁻⁸` m) is a hole.
const HOLE_QUANTA: i64 = 43;

/// Fraction bits of a face's running transfer between two stages (a stage rounds to `2⁻¹⁶`
/// quanta, only the sum of a whole part to quanta).
const STAGE_BITS: u32 = 16;

/// Most stages one part may take: with them a running transfer below `2⁶²` quanta stays in
/// 128 bits.
const MAX_STAGES: u32 = 1 << 13;

/// How the faces deeper than the film were stepped during the last advance
/// ([`WaterFilm::last_deep_work`]). A substep without such faces counts in none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct DeepWork {
    /// Substeps taken in local substeps.
    pub local: u32,
    /// Substeps taken in stages, because local substeps would have passed the ceiling.
    pub staged: u32,
    /// Holes the stages left: cells that end a substep lower than all their neighbours, by
    /// more than `10⁻⁸` m, and did not begin it so (counted at every such substep).
    pub holes: u32,
    /// The deepest of them below its lowest neighbour (depth quanta).
    pub deepest_hole: i64,
    /// Passes over the deep faces in all (stages and local substeps, a refused try included).
    pub passes: u64,
    /// The work [`WaterFilm::with_work_limit`] counts: [`WORK_PER_FACE`] for each face and 1 for
    /// each cell of the grid in every pass (a refused try included), and [`WORK_PER_CELL`] for
    /// each cell in every substep.
    pub work: u64,
    /// Most passes in one substep (a refused try included).
    pub most_passes: u32,
    /// Most faces stepped in stages or local substeps in one substep.
    pub faces: u32,
    /// The deepest water over the crest of such a face at the start of a substep (depth quanta).
    pub deepest: i64,
}

/// The least odd number of stages `s ≥` [`MIN_STAGES`] with `s (s + 1) ≥ least`; `u32::MAX` past
/// [`MAX_STAGES`].
fn stage_count(least: u128) -> u32 {
    if least > u128::from(MAX_STAGES) * u128::from(MAX_STAGES) {
        return u32::MAX;
    }
    let mut s = (isqrt_u128(least) as u32).max(MIN_STAGES) | 1;
    while u128::from(s) * u128::from(s + 1) < least {
        s += 2;
    }
    s
}

/// The transfer (quanta, with the sign of `Δη`) of a deep face over `Δt` without the stability
/// caps; `None` for a face deeper than [`MAX_FACE_DEPTH`] or a transfer past `2⁶²`.
fn uncapped_transfer(
    first: (i64, i64),
    second: (i64, i64),
    law: FaceLaw,
    k: FluxConstants,
) -> Option<i128> {
    let d_eta = (first.0 + first.1) - (second.0 + second.1);
    let (h, below) = over_crest(first, second);
    if h > MAX_FACE_DEPTH {
        return None;
    }
    if d_eta == 0 || h == 0 {
        return Some(0);
    }
    let t = match law {
        FaceLaw::Weir => weir_flow(h, below, k),
        FaceLaw::Film => film_flow(u128::from(h).pow(3), u128::from(d_eta.unsigned_abs()), k).0,
    };
    if t > 1 << 62 {
        return None;
    }
    let t = t as i128;
    Some(if d_eta > 0 { t } else { -t })
}

/// A still pool beside deep faces: during the stages it is one cell that holds a volume.
struct StillPool {
    /// Its cells, ascending.
    cells: Vec<usize>,
    /// Their beds, sorted, and the sums of the first `1, 2, …` of them.
    beds: Vec<i64>,
    sums: Vec<i128>,
}

impl DeepWork {
    fn add_passes(&mut self, spent: u128, faces: usize, cells: usize) {
        let spent = u32::try_from(spent).unwrap_or(u32::MAX);
        self.work = self
            .work
            .saturating_add(work_of(u64::from(spent), faces, cells));
        self.passes = self.passes.saturating_add(u64::from(spent));
        self.most_passes = self.most_passes.max(spent);
    }
}

/// What a deep face counts in the work of one pass, where a cell of the grid counts 1
/// ([`DeepWork::work`]).
pub const WORK_PER_FACE: u64 = 20;
/// What a cell of the grid counts in the work of one substep of the film, beside its passes.
pub const WORK_PER_CELL: u64 = 10;

/// The work of `passes` passes over `faces` deep faces on a grid of `cells` cells.
fn work_of(passes: u64, faces: usize, cells: usize) -> u64 {
    let of = |n: usize| u64::try_from(n).unwrap_or(u64::MAX);
    let pass = WORK_PER_FACE
        .saturating_mul(of(faces))
        .saturating_add(of(cells));
    passes.saturating_mul(pass)
}

/// The cells beside the faces in `local`, ascending.
fn cells_beside(faces: &[(u32, u32)], local: &[(usize, FaceLaw)]) -> Vec<usize> {
    let mut cells: Vec<usize> = local
        .iter()
        .flat_map(|(f, _)| {
            let (a, b) = faces[*f];
            side_cell(a).into_iter().chain(side_cell(b))
        })
        .collect();
    cells.sort_unstable();
    cells.dedup();
    cells
}

/// The cells `√(g h) Δt / l`, rounded up, that a wave over water `h` deep (quanta) crosses in
/// `Δt`.
fn waves_across(h: u64, k: FluxConstants) -> u32 {
    let root = isqrt_u128(u128::from(h) << 64) + u128::from(h > 0);
    root.checked_mul(k.critical)
        .and_then(|v| u32::try_from(v.div_ceil(1 << 96)).ok())
        .unwrap_or(u32::MAX)
}

/// Which pools (by their id) the deep faces touch.
fn touched_pools(pool: &[u32], local: &[(usize, FaceLaw)], faces: &[(u32, u32)]) -> Vec<bool> {
    let mut touches = vec_of(pool.len(), false);
    for (f, _) in local {
        let (a, b) = faces[*f];
        for c in side_cell(a).into_iter().chain(side_cell(b)) {
            if pool[c] != NOT_POOLED {
                touches[pool[c] as usize] = true;
            }
        }
    }
    touches
}

impl StillPool {
    fn new(cells: Vec<usize>, heights: &[i64]) -> Self {
        let mut beds: Vec<i64> = cells.iter().map(|c| heights[*c]).collect();
        beds.sort_unstable();
        let mut sum = 0i128;
        let sums = beds
            .iter()
            .map(|b| {
                sum += i128::from(*b);
                sum
            })
            .collect();
        Self { cells, beds, sums }
    }

    /// The largest surface `η` with `Σ max(η − b, 0) ≤ volume`, for a volume of zero or more:
    /// with `n` cells below it, `η = ⌊(volume + Σ b) / n⌋` over those `n`.
    fn level(&self, volume: i128) -> Option<i64> {
        let (mut lo, mut hi) = (1usize, self.beds.len() + 1);
        // the first `lo` beds stand at or below the surface
        while hi - lo > 1 {
            let n = lo + (hi - lo) / 2;
            if n as i128 * i128::from(self.beds[n - 1]) - self.sums[n - 1] <= volume {
                lo = n;
            } else {
                hi = n;
            }
        }
        i64::try_from((volume + self.sums[lo - 1]).div_euclid(lo as i128)).ok()
    }

    /// Level what the cells hold.
    fn settle(&self, heights: &[i64], depth: &mut [i64]) -> Option<()> {
        let volume = self.cells.iter().map(|c| i128::from(depth[*c])).sum();
        self.fill(volume, heights, depth)
    }

    /// Set the depths of the cells to the level of `volume`, the remainder one quantum each to
    /// the lowest-index cells with `b ≤ η`.
    fn fill(&self, volume: i128, heights: &[i64], depth: &mut [i64]) -> Option<()> {
        let eta = self.level(volume)?;
        let mut left = volume;
        for &c in &self.cells {
            depth[c] = (eta - heights[c]).max(0);
            left -= i128::from(depth[c]);
        }
        for &c in &self.cells {
            if left <= 0 {
                break;
            }
            if heights[c] <= eta {
                depth[c] += 1;
                left -= 1;
            }
        }
        Some(())
    }
}

fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let up = parent[parent[x as usize] as usize];
        parent[x as usize] = up;
        x = up;
    }
    x
}

/// A thin water film over a [`FilmBed`]; a [`Participant`] of kind `FILM`.
///
/// # Snapshot payload
///
/// Little endian: `version: u32` (2), `digest: u64` (FNV-1a 64 over the configuration and the
/// bed), the bed generation `u64`, the substep count `u64`, the rain and evaporation carries
/// (two [`Fix128`] as `hi: i64, lo: u64`), the ledger (five `i64`), the last substep count
/// `u32`, the quanta moved in the last substep `u64`, then per cell the depth `i64`, the
/// substeps since it was last wet `u32` and the water deposited since the last advance `i64`.
/// [`Participant::check_state`] refuses another length ([`StateError::Length`]), version or
/// digest (which covers the bed and its generation), or a negative depth or deposit
/// ([`StateError::InvalidValue`]).
#[derive(Clone, Debug)]
pub struct WaterFilm {
    config: FilmConfig,
    bed: FilmBed,
    digest: u64,
    depth: Vec<i64>,
    dry_age: Vec<u32>,
    rain_carry: Fix128,
    evap_carry: Fix128,
    ledger: FilmLedger,
    steps: u64,
    last_subcycles: u32,
    last_moved: u64,
    reverse_faces: bool,
    // per-substep work buffer, not state
    scratch: Vec<i64>,
    // the substep used: min(max_substep, 3 ν l² / (8 g h_film³)), from declared inputs
    substep: Fix128,
    last_pooled_cells: Vec<usize>,
    last_band_cells: Vec<usize>,
    last_refusal: Option<FilmRefusal>,
    last_cap_faces: u32,
    // water deposited per cell since the last advance (quanta): a source inside a pool counts
    // as its inflow through every substep of the advance
    fed: Vec<i64>,
    last_local_substeps: u32,
    deep_work: DeepWork,
    // the most work a step of the world may take ([`Self::with_work_limit`]) and what its
    // substeps have taken so far; neither is state
    work_limit: u64,
    step_work: u64,
    // the substeps of the advance in progress, over which a deposit's inflow is spread (1
    // outside an advance)
    fed_share: u32,
    // the faces of the grid (x faces then z faces) as cell pairs, `NO_CELL` past an edge;
    // built once from the grid's shape and shared by every copy
    faces: Arc<[(u32, u32)]>,
    // water (quanta) that left over each face of the grid during the last advance, indexed
    // like `faces` (non-zero only on faces past an open edge); not state: written to the
    // spray port in the substep that produced it
    face_out: Vec<i64>,
    // the ports of the spray coupling ([`Self::with_spray_ports`]), empty without it
    spray: Option<FilmSprayPorts>,
    spray_ports: Vec<Port>,
}

/// Why the law refused a substep ([`WaterFilm::last_refusal`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FilmRefusalCause {
    /// The faces deeper than the film need at least this many passes in one substep, in stages
    /// too, more than [`FilmConfig::max_local_substeps`].
    Passes(u64),
    /// The work of this step of the world would come to at least this many, more than
    /// [`WaterFilm::with_work_limit`] allows.
    Work(u64),
    /// A wave would cross more than eight cells in a substep taken in stages.
    FastWave,
    /// The stages left a cell with less than no water, a higher potential or a number past its
    /// range.
    Stages,
    /// A cell or a face deeper than [`MAX_FACE_DEPTH`].
    TooDeep,
}

/// Where and why the law refused a substep: a report, not part of the state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FilmRefusal {
    /// The cause.
    pub cause: FilmRefusalCause,
    /// The cells on the two sides of the face, `None` past the edge of the grid. For a cell
    /// that is too deep itself, that cell and `None`.
    pub cells: (Option<usize>, Option<usize>),
    /// Their depths (quanta) in the refused substep, 0 past the edge.
    pub depths: (i64, i64),
}

impl core::fmt::Display for FilmRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self.cause {
            FilmRefusalCause::Passes(n) => {
                write!(
                    f,
                    "deep water needs at least {n} passes in a substep, more than the film may take"
                )?;
            }
            FilmRefusalCause::Work(n) => write!(
                f,
                "deep water is at least {n} units of work, more than the film may take"
            )?,
            FilmRefusalCause::FastWave => f.write_str("a wave in deep water is too fast")?,
            FilmRefusalCause::Stages => f.write_str("deep water could not be stepped")?,
            FilmRefusalCause::TooDeep => f.write_str("water deeper than the film can hold")?,
        }
        for (cell, depth) in [(self.cells.0, self.depths.0), (self.cells.1, self.depths.1)] {
            if let Some(c) = cell {
                let mm = quanta_to_metres(depth).to_f64() * 1e3;
                write!(f, ", cell {c} at {mm:.3} mm")?;
            }
        }
        Ok(())
    }
}

/// The ports through which a [`WaterFilm`] hands the water leaving its open edges to a
/// spray participant ([`crate::water_spray::WaterSpray`]) and takes back what lands on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FilmSprayPorts {
    /// Written each substep ([`crate::world_participant::FieldMode::Replace`],
    /// [`crate::world_participant::FieldLayout::Channels`] with one channel per edge face,
    /// [`WaterFilm::edge_faces`]): the quanta that left over the face during the substep.
    pub emit: PortId,
    /// Written each substep (`Replace`, two channels per cell): the bed and the depth of
    /// cell `c` in quanta at channels `2c` and `2c + 1`.
    pub surface: PortId,
    /// Read committed ([`crate::world_participant::FieldMode::Sum`], one channel per cell):
    /// whole quanta landed on the cell in the previous substep, added to it as a deposit
    /// before the film steps.
    pub land: PortId,
}

/// A face of the grid past an open edge, in the order the spray coupling numbers them
/// ([`WaterFilm::edge_faces`]: x faces row by row, then z faces).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FilmEdgeFace {
    /// Index of the face in the film's face list.
    pub face: usize,
    /// The cell inside the grid.
    pub cell: usize,
    /// Outward direction along x (`-1`, `0`, `1`).
    pub dx: i8,
    /// Outward direction along z (`-1`, `0`, `1`).
    pub dz: i8,
}

/// A face side past the edge of the grid.
const NO_CELL: u32 = u32::MAX;

// x faces then z faces, each as (cell on the low side, cell on the high side)
fn build_faces(nx: usize, nz: usize) -> Arc<[(u32, u32)]> {
    let mut faces = Vec::with_capacity((nx + 1) * nz + nx * (nz + 1));
    let cell = |i: usize, k: usize| (i + k * nx) as u32;
    for k in 0..nz {
        for i in 0..=nx {
            faces.push((
                if i > 0 { cell(i - 1, k) } else { NO_CELL },
                if i < nx { cell(i, k) } else { NO_CELL },
            ));
        }
    }
    for k in 0..=nz {
        for i in 0..nx {
            faces.push((
                if k > 0 { cell(i, k - 1) } else { NO_CELL },
                if k < nz { cell(i, k) } else { NO_CELL },
            ));
        }
    }
    faces.into()
}

fn alloc_ports(p: &[Port]) -> Vec<Port> {
    p.to_vec()
}

/// The integer a coupling channel holds, or `None` when it has a fraction or is negative.
fn whole_quanta(v: Fix128) -> Option<i64> {
    (v.lo == 0 && v.hi >= 0).then_some(v.hi)
}

fn side_cell(c: u32) -> Option<usize> {
    if c == NO_CELL {
        None
    } else {
        Some(c as usize)
    }
}

// the cells of each pool with more than one cell, grouped (pools in order of their root,
// cells ascending)
fn pool_groups(pool: &[u32]) -> Vec<Vec<usize>> {
    let mut pairs: Vec<(u32, usize)> = pool
        .iter()
        .enumerate()
        .filter(|(_, p)| **p != NOT_POOLED)
        .map(|(c, p)| (*p, c))
        .collect();
    pairs.sort_unstable();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut last = NOT_POOLED;
    for (p, c) in pairs {
        if p != last {
            groups.push(Vec::new());
            last = p;
        }
        if let Some(g) = groups.last_mut() {
            g.push(c);
        }
    }
    groups.retain(|g| g.len() > 1);
    groups
}

impl WaterFilm {
    /// A dry film over `bed`.
    ///
    /// # Errors
    ///
    /// [`FilmBuildError::BadConfig`] for a non-positive gravity, viscosity or substep, a
    /// negative rate or threshold, or no substeps.
    pub fn new(config: FilmConfig, bed: FilmBed) -> Result<Self, FilmBuildError> {
        if config.gravity <= Fix128::ZERO
            || config.viscosity <= Fix128::ZERO
            || config.max_substep <= Fix128::ZERO
            || config.rain.is_negative()
            || config.evaporation.is_negative()
            || config.wet_threshold < 0
            || config.max_subcycles == 0
            || config.film_depth_max <= Fix128::ZERO
            || config.pool_level_tolerance.is_negative()
            || config.pool_join_step.is_negative()
            || config.max_local_substeps == 0
        {
            return Err(FilmBuildError::BadConfig);
        }
        let n = bed.nx * bed.nz;
        let mut film = Self {
            config,
            digest: 0,
            depth: vec_of(n, 0),
            dry_age: vec_of(n, u32::MAX),
            bed,
            rain_carry: Fix128::ZERO,
            evap_carry: Fix128::ZERO,
            ledger: FilmLedger::default(),
            steps: 0,
            last_subcycles: 0,
            last_moved: 0,
            reverse_faces: false,
            scratch: Vec::new(),
            substep: Fix128::ZERO,
            last_pooled_cells: Vec::new(),
            last_band_cells: Vec::new(),
            last_refusal: None,
            last_cap_faces: 0,
            fed: vec_of(n, 0),
            last_local_substeps: 0,
            deep_work: DeepWork::default(),
            work_limit: u64::MAX,
            step_work: 0,
            fed_share: 1,
            faces: Arc::from(Vec::new()),
            face_out: Vec::new(),
            spray: None,
            spray_ports: Vec::new(),
        };
        film.faces = build_faces(film.bed.nx, film.bed.nz);
        film.face_out = vec_of(film.faces.len(), 0);
        film.digest = film.config_digest();
        let l = film.bed.cell;
        let h = film.config.film_depth_max;
        let limit = Fix128::from_int(3) * film.config.viscosity * l * l
            / (Fix128::from_int(8) * film.config.gravity * h * h * h);
        film.substep = limit.min(film.config.max_substep);
        if film.substep <= Fix128::ZERO {
            return Err(FilmBuildError::BadConfig);
        }
        Ok(film)
    }

    fn config_digest(&self) -> u64 {
        let mut h = DetHasher::default();
        self.config.hash_into(&mut h);
        self.bed.hash_into(&mut h);
        h.finish()
    }

    /// Set the water of cell `(i, k)` (quanta), counted in [`FilmLedger::initial`]. Returns
    /// `false` (and changes nothing) for a cell outside the grid or a negative depth.
    pub fn set_initial_depth(&mut self, i: usize, k: usize, quanta: i64) -> bool {
        if i >= self.bed.nx || k >= self.bed.nz || quanta < 0 {
            return false;
        }
        let c = i + k * self.bed.nx;
        self.ledger.initial += quanta - self.depth[c];
        self.depth[c] = quanta;
        self.refresh_wet(c);
        true
    }

    /// Add `volume` (m³) at the point `(x, z)` to the cell under it, as whole quanta
    /// (floored); returns the quanta added (0 outside the grid or for a negative volume).
    /// Landed rain parcels from [`crate::particle`] become film water this way.
    pub fn deposit(&mut self, x: Fix128, z: Fix128, volume: Fix128) -> i64 {
        if volume.is_negative() {
            return 0;
        }
        let (Some(i), Some(k)) = (
            cell_index((x - self.bed.origin_x) / self.bed.cell, self.bed.nx),
            cell_index((z - self.bed.origin_z) / self.bed.cell, self.bed.nz),
        ) else {
            return 0;
        };
        let q = metres_to_quanta(volume / (self.bed.cell * self.bed.cell));
        let c = i + k * self.bed.nx;
        self.depth[c] += q;
        self.fed[c] += q;
        self.ledger.deposits += q;
        self.refresh_wet(c);
        q
    }

    /// Replace the bed (same grid). The water depth per cell is kept; the generation must
    /// grow, and the digest changes with the bed, so a snapshot taken over the old bed is
    /// refused.
    ///
    /// # Errors
    ///
    /// [`FilmBuildError::BadGrid`] for another grid or a generation that does not grow.
    pub fn set_bed(&mut self, bed: FilmBed) -> Result<(), FilmBuildError> {
        if bed.nx != self.bed.nx
            || bed.nz != self.bed.nz
            || bed.cell != self.bed.cell
            || bed.generation <= self.bed.generation
        {
            return Err(FilmBuildError::BadGrid);
        }
        self.bed = bed;
        self.digest = self.config_digest();
        Ok(())
    }

    /// The bed.
    #[must_use]
    pub fn bed(&self) -> &FilmBed {
        &self.bed
    }
    /// The configuration.
    #[must_use]
    pub fn config(&self) -> &FilmConfig {
        &self.config
    }
    /// Depth per cell (quanta), row-major.
    #[must_use]
    pub fn depths(&self) -> &[i64] {
        &self.depth
    }
    /// Depth of cell `(i, k)` in metres.
    #[must_use]
    pub fn depth_m(&self, i: usize, k: usize) -> Fix128 {
        quanta_to_metres(self.depth[i + k * self.bed.nx])
    }
    /// Substeps since each cell was last wet (`0` = wet now, `u32::MAX` = never wet).
    #[must_use]
    pub fn dry_ages(&self) -> &[u32] {
        &self.dry_age
    }
    /// Total water (quanta over one cell).
    #[must_use]
    pub fn total(&self) -> i64 {
        self.depth.iter().sum()
    }

    /// The faces past an open edge, in the order of the spray port's channels: x faces row
    /// by row (`k` then `i`), then z faces. Empty for [`FilmEdge::Closed`], where no water
    /// leaves.
    #[must_use]
    pub fn edge_faces(&self) -> Vec<FilmEdgeFace> {
        if self.config.edge != FilmEdge::Open {
            return Vec::new();
        }
        let nxf = (self.bed.nx + 1) * self.bed.nz;
        self.faces
            .iter()
            .enumerate()
            .filter_map(|(f, (a, b))| {
                let along_x = f < nxf;
                let (cell, out) = match (side_cell(*a), side_cell(*b)) {
                    (None, Some(c)) => (c, -1i8),
                    (Some(c), None) => (c, 1i8),
                    _ => return None,
                };
                Some(FilmEdgeFace {
                    face: f,
                    cell,
                    dx: if along_x { out } else { 0 },
                    dz: if along_x { 0 } else { out },
                })
            })
            .collect()
    }

    /// The film's cell size and the lower corner of cell `(0, 0)` as `(cell, x, z)`, and
    /// the grid `(nx, nz)`.
    #[must_use]
    pub fn grid(&self) -> ((Fix128, Fix128, Fix128), (usize, usize)) {
        (
            (self.bed.cell, self.bed.origin_x, self.bed.origin_z),
            (self.bed.nx, self.bed.nz),
        )
    }

    /// The same film coupled to a spray participant through `ports`: each substep it adds
    /// the quanta landed on it in the previous substep (read committed from
    /// [`FilmSprayPorts::land`]) as deposits, steps, then writes the water that left over
    /// each edge face ([`FilmSprayPorts::emit`]) and its bed and depth
    /// ([`FilmSprayPorts::surface`]). The three ids must differ; the fields must be
    /// declared in the world with the layouts and modes [`FilmSprayPorts`] names. A film
    /// with no open edge (a landing target only) neither declares nor writes `emit`.
    ///
    /// # Errors
    ///
    /// [`FilmBuildError::BadConfig`] when two of the ids are the same.
    pub fn with_spray_ports(mut self, ports: FilmSprayPorts) -> Result<Self, FilmBuildError> {
        if ports.emit == ports.surface || ports.emit == ports.land || ports.surface == ports.land {
            return Err(FilmBuildError::BadConfig);
        }
        self.spray = Some(ports);
        // a film with no open edge (a closed film, a landing target only) emits nothing, so it
        // neither declares nor writes the emit field (a field holds at least one value)
        self.spray_ports = if self.edge_faces().is_empty() {
            alloc_ports(&[
                Port::writes(ports.surface),
                Port::reads_committed(ports.land),
            ])
        } else {
            alloc_ports(&[
                Port::writes(ports.emit),
                Port::writes(ports.surface),
                Port::reads_committed(ports.land),
            ])
        };
        Ok(self)
    }

    /// The ports of [`Self::with_spray_ports`], `None` for a film without them.
    #[cfg(any(feature = "wasm", test))]
    pub(crate) fn spray_coupling(&self) -> Option<FilmSprayPorts> {
        self.spray
    }

    /// The same film with a limit on its work in one step of the world, the sum of
    /// [`DeepWork::work`] over the substeps ([`Self::advance`] called directly counts each call
    /// on its own). It is compared before the first substep, before each run of local substeps
    /// and before each part taken in stages. Past it the
    /// substep is refused with [`ParticipantFault::OutOfRange`] and [`FilmRefusalCause::Work`],
    /// the film unchanged. An integer from the state, the same on every machine; it changes no
    /// result, so it is in neither the state nor its digest. Without it there is no limit.
    #[must_use]
    pub fn with_work_limit(mut self, limit: u64) -> Self {
        self.work_limit = limit;
        self
    }
    /// The work of the last step of the world, or of the one under way, as
    /// [`Self::with_work_limit`] counts it. After a step refused for its work it is the work the
    /// step would have come to at least, more than the limit. Not part of the state, and a
    /// state read back leaves it as it is.
    #[must_use]
    pub fn last_step_work(&self) -> u64 {
        self.step_work
    }

    /// Add `q` whole quanta to cell `c` as a deposit (the ledger counts it).
    fn deposit_quanta(&mut self, c: usize, q: i64) {
        self.depth[c] += q;
        self.fed[c] += q;
        self.ledger.deposits += q;
        self.refresh_wet(c);
    }

    // one coupled substep: landings in, step, edge outflow and surface out
    fn spray_substep(
        &mut self,
        ctx: &mut SubstepCtx<'_>,
        h: Fix128,
        ports: FilmSprayPorts,
    ) -> Result<(), ParticipantFault> {
        let ncell = self.depth.len();
        let landed: Vec<i64> = {
            let land = ctx
                .field(ports.land)
                .map_err(|_| ParticipantFault::InvalidState)?;
            if land.len() != ncell {
                return Err(ParticipantFault::InvalidState);
            }
            land.iter()
                .map(|v| whole_quanta(*v))
                .collect::<Option<Vec<i64>>>()
                .ok_or(ParticipantFault::InvalidState)?
        };
        let edges = self.edge_faces();
        let mut next = self.clone();
        for (c, q) in landed.iter().enumerate() {
            if *q > 0 {
                next.deposit_quanta(c, *q);
            }
        }
        next.advance(h)?;
        if !edges.is_empty() {
            let emit = ctx
                .stage_field(ports.emit)
                .map_err(|_| ParticipantFault::InvalidState)?;
            if emit.len() != edges.len() {
                return Err(ParticipantFault::InvalidState);
            }
            for (slot, e) in emit.iter_mut().zip(&edges) {
                *slot = Fix128::from_int(next.face_out[e.face]);
            }
        }
        {
            let surface = ctx
                .stage_field(ports.surface)
                .map_err(|_| ParticipantFault::InvalidState)?;
            if surface.len() != 2 * ncell {
                return Err(ParticipantFault::InvalidState);
            }
            for c in 0..ncell {
                surface[2 * c] = Fix128::from_int(next.bed.heights[c]);
                surface[2 * c + 1] = Fix128::from_int(next.depth[c]);
            }
        }
        *self = next;
        Ok(())
    }
    /// The ledger.
    #[must_use]
    pub fn ledger(&self) -> FilmLedger {
        self.ledger
    }
    /// Substeps taken so far.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.steps
    }
    /// Quanta moved across faces in the last substep (0 = no face moved water).
    #[must_use]
    pub fn last_moved(&self) -> u64 {
        self.last_moved
    }
    /// Visit the faces in reverse order. The state must not depend on it; this exists so a
    /// test can show that.
    pub fn set_reverse_faces(&mut self, reverse: bool) {
        self.reverse_faces = reverse;
    }

    fn refresh_wet(&mut self, c: usize) {
        if self.depth[c] > self.config.wet_threshold {
            self.dry_age[c] = 0;
        }
    }

    /// The number of substeps `advance(h)` takes: `⌈h / Δt_max⌉` (at least 1), from the step
    /// and [`FilmConfig::max_substep`] only; `None` above [`FilmConfig::max_subcycles`].
    #[must_use]
    pub fn subcycles(&self, h: Fix128) -> Option<u32> {
        let need = (h / self.substep).ceil();
        if need.hi < 1 {
            return Some(1);
        }
        if need.hi > i64::from(self.config.max_subcycles) {
            return None;
        }
        Some(need.hi as u32)
    }

    // (bed, depth) of one side of a face; past an open edge, a dry cell with the inside bed
    fn side(&self, me: Option<usize>, other: Option<usize>) -> Option<(i64, i64)> {
        match (me, other) {
            (Some(c), _) => Some((self.bed.heights[c], self.depth[c])),
            (None, Some(o)) if self.config.edge == FilmEdge::Open => Some((self.bed.heights[o], 0)),
            _ => None,
        }
    }

    // level each pool exactly: the common surface η* is the largest with
    // Σ max(η* − b, 0) ≤ V over its cells, and the r quanta left over go one each to the r
    // lowest-index cells whose bed is at or below η*
    fn level_pools(&mut self, pool: &[u32]) -> Result<(), ParticipantFault> {
        for cells in pool_groups(pool) {
            StillPool::new(cells, &self.bed.heights)
                .settle(&self.bed.heights, &mut self.depth)
                .ok_or(ParticipantFault::OutOfRange)?;
        }
        Ok(())
    }

    // the holes the depths have and `begin` has not: cells lower than all their neighbours
    fn count_holes(&mut self, begin: &[i64]) {
        let heights = &self.bed.heights[..];
        // how far each cell stands below its lowest neighbour
        let below = |depth: &[i64]| -> Vec<i64> {
            let mut lowest = vec_of(heights.len(), i64::MAX);
            for (a, b) in self.faces.iter() {
                if let (Some(a), Some(b)) = (side_cell(*a), side_cell(*b)) {
                    lowest[a] = lowest[a].min(heights[b] + depth[b]);
                    lowest[b] = lowest[b].min(heights[a] + depth[a]);
                }
            }
            (0..heights.len())
                .map(|c| match lowest[c] {
                    i64::MAX => 0,
                    low => low - heights[c] - depth[c],
                })
                .collect()
        };
        for (was, is) in below(begin).into_iter().zip(below(&self.depth)) {
            if was <= HOLE_QUANTA && is > HOLE_QUANTA {
                self.deep_work.holes += 1;
                self.deep_work.deepest_hole = self.deep_work.deepest_hole.max(is);
            }
        }
    }

    // the still pools beside the deep faces
    fn still_pools(&self, pool: &[u32], local: &[(usize, FaceLaw)]) -> Vec<StillPool> {
        let touches = touched_pools(pool, local, &self.faces);
        pool_groups(pool)
            .into_iter()
            .filter(|cells| touches[pool[cells[0]] as usize])
            .map(|cells| StillPool::new(cells, &self.bed.heights))
            .collect()
    }

    // the deep faces in stages: their depths and counters are taken and what crossed each face
    // is returned, or the substep is refused with the cause and no depth changed
    fn run_stages(
        &mut self,
        local: &[(usize, FaceLaw)],
        pool: &[u32],
        dt: Fix128,
        count: fn(u128) -> u32,
    ) -> Result<Vec<i64>, FilmRefusalCause> {
        let still = self.still_pools(pool, local);
        let mut spent = 0;
        let mut cause = FilmRefusalCause::Stages;
        let done = self.stage_deep_faces(local, &still, dt, count, (&mut spent, &mut cause));
        self.deep_work
            .add_passes(u128::from(spent), local.len(), self.depth.len());
        let (depth, crossed) = done.ok_or(cause)?;
        self.deep_work.staged += 1;
        self.depth = depth;
        Ok(crossed)
    }

    // The deep faces over `dt` in [`STAGED_PARTS`] equal parts of `s` stages each (first-order
    // Runge-Kutta-Legendre, Meyer, Balsara and Aslam 2014), `s` the `count` ([`stage_count`])
    // of the least `s (s + 1)` the part starts with. With `M(F)` the uncapped transfers
    // at the state the transfers `F` lead to and `w = 2 / (s² + s)`,
    //   F_1 = w M(0),  F_j = ((2j−1) F_{j−1} − (j−1) F_{j−2} + (2j−1) w M(F_{j−1})) / j.
    // Only whole quanta of `F_s` move. `None`, nothing changed, when a cell or a pool would
    // hold less than nothing, a face leaves the law's range, the potential would rise or the
    // passes would exceed the ceiling: before the first part when even the smallest counts
    // after it would, before a later part when its own count does; or the work limit in the
    // same way. `spent` is what was made, `cause` why it stopped when it did.
    // Returns the depths and what crossed each face.
    fn stage_deep_faces(
        &self,
        local: &[(usize, FaceLaw)],
        still: &[StillPool],
        dt: Fix128,
        count: fn(u128) -> u32,
        (spent, cause): (&mut u32, &mut FilmRefusalCause),
    ) -> Option<(Vec<i64>, Vec<i64>)> {
        let cfg = self.config;
        let heights = &self.bed.heights[..];
        let ncell = heights.len();
        let k = FluxConstants::new(
            self.bed.cell,
            dt.div_int(i64::from(STAGED_PARTS)),
            cfg.gravity,
            cfg.viscosity,
        )?;
        let mut depth = self.depth.clone();
        // a node is a cell, or a pool past the cells
        let mut node: Vec<usize> = (0..ncell).collect();
        let mut volume = Vec::with_capacity(still.len());
        for (n, p) in still.iter().enumerate() {
            let v: i128 = p.cells.iter().map(|c| i128::from(depth[*c])).sum();
            p.fill(v, heights, &mut depth)?;
            volume.push(v);
            for &c in &p.cells {
                node[c] = ncell + n;
            }
        }
        let sides: Vec<(Option<usize>, Option<usize>)> = local
            .iter()
            .map(|(f, _)| (side_cell(self.faces[*f].0), side_cell(self.faces[*f].1)))
            .collect();
        let mut single: Vec<usize> = sides
            .iter()
            .flat_map(|(a, b)| a.iter().chain(b).copied())
            .filter(|c| node[*c] == *c)
            .collect();
        single.sort_unstable();
        single.dedup();
        let potential = |depth: &[i64]| -> i128 {
            let of = |c: &usize| {
                let (b, h) = (i128::from(heights[*c]), i128::from(depth[*c]));
                h * (2 * b + h)
            };
            single.iter().map(of).sum::<i128>()
                + still.iter().flat_map(|p| &p.cells).map(of).sum::<i128>()
        };
        let net_of = |across: &[i128], net: &mut Vec<i128>| {
            net.clear();
            net.resize(ncell + still.len(), 0);
            for ((a, b), t) in sides.iter().zip(across) {
                if let Some(a) = a {
                    net[node[*a]] -= t;
                }
                if let Some(b) = b {
                    net[node[*b]] += t;
                }
            }
        };
        let mut crossed = vec_of(local.len(), 0i64);
        let mut net: Vec<i128> = Vec::new();
        for part in 0..STAGED_PARTS {
            let stages = count(self.stage_need(local, &depth, k)?);
            let after = if part == 0 {
                (STAGED_PARTS - 1) * MIN_STAGES
            } else {
                0
            };
            let least = spent.saturating_add(stages).saturating_add(after);
            if stages > MAX_STAGES || least > cfg.max_local_substeps {
                *cause = FilmRefusalCause::Passes(u64::from(least));
                return None;
            }
            if let Some(over) = self.over_work(work_of(u64::from(least), local.len(), ncell)) {
                *cause = over;
                return None;
            }
            *spent += stages;
            let s = i128::from(stages);
            let before = potential(&depth);
            let mut at = depth.clone();
            let mut last = vec_of(local.len(), 0i128);
            let mut across = vec_of(local.len(), 0i128);
            for j in 1..=s {
                if j > 1 {
                    net_of(&across, &mut net);
                    for &c in &single {
                        let h = i128::from(depth[c]) + (net[c] >> STAGE_BITS);
                        at[c] = i64::try_from(h.max(0)).ok()?;
                    }
                    for (n, p) in still.iter().enumerate() {
                        let v = volume[n] + (net[ncell + n] >> STAGE_BITS);
                        let eta = p.level(v.max(0))?;
                        for &c in &p.cells {
                            at[c] = (eta - heights[c]).max(0);
                        }
                    }
                }
                for (n, (_, law)) in local.iter().enumerate() {
                    let of = |me: Option<usize>, other: Option<usize>| match (me, other) {
                        (Some(c), _) => Some((heights[c], at[c])),
                        (None, Some(o)) => Some((heights[o], 0)),
                        _ => None,
                    };
                    let (a, b) = sides[n];
                    let m = uncapped_transfer(of(a, b)?, of(b, a)?, *law, k)? << STAGE_BITS;
                    let next = (((2 * j - 1) * across[n] - (j - 1) * last[n]) * (s * s + s)
                        + (2 * j - 1) * 2 * m)
                        / (j * (s * s + s));
                    last[n] = across[n];
                    across[n] = next;
                }
            }
            let whole = i128::from(1u32 << STAGE_BITS);
            for (sum, t) in crossed.iter_mut().zip(&mut across) {
                *t /= whole;
                *sum += i64::try_from(*t).ok()?;
            }
            net_of(&across, &mut net);
            for &c in &single {
                depth[c] = i64::try_from(i128::from(depth[c]) + net[c]).ok()?;
                if depth[c] < 0 {
                    return None;
                }
            }
            for (n, p) in still.iter().enumerate() {
                volume[n] += net[ncell + n];
                if volume[n] < 0 {
                    return None;
                }
                p.fill(volume[n], heights, &mut depth)?;
            }
            // water past an open edge lies at the height of the edge cell's bed
            let left: i128 = sides
                .iter()
                .zip(&across)
                .map(|((a, b), t)| match (a, b) {
                    (Some(a), None) => 2 * i128::from(heights[*a]) * t,
                    (None, Some(b)) => -2 * i128::from(heights[*b]) * t,
                    _ => 0,
                })
                .sum();
            // Rounding alone can raise the potential. The stages read heights cut to whole
            // quanta and multiply them by the stiffness of the face: over a part that puts what
            // crosses it off by up to 0.86 s quanta with the margin 1.5 of `stage_need`, the
            // floor of the fluxes (their weights sum to 1) and the last cut by one each; `s`
            // holds them together. An error `e` across a face changes the potential by
            // `−2 e Δη − (its square, which lowers it)`, `Δη` the step of the surface at the
            // end, and a pool's surface is level to one quantum.
            let rounding: i128 = sides
                .iter()
                .map(|(a, b)| {
                    let eta = |me: Option<usize>, other: Option<usize>| match (me, other) {
                        (Some(c), _) => i128::from(heights[c]) + i128::from(depth[c]),
                        (None, Some(o)) => i128::from(heights[o]),
                        _ => 0,
                    };
                    2 * s * ((eta(*a, *b) - eta(*b, *a)).abs() + 1)
                })
                .sum();
            if potential(&depth) + left > before + rounding {
                return None;
            }
        }
        Some((depth, crossed))
    }

    // The least `s (s + 1)` for stages from `depth` under the constants `k` of one part: 1.5
    // times the largest `8 H³ / D` of the deep faces. No face moves more than the lubrication
    // flux `H³ E / D` (a weir's depth over the crest is `H` and its drive at most `E`), so the
    // flux over surface step of every law here is within it. `None` past [`MAX_FACE_DEPTH`].
    fn stage_need(
        &self,
        local: &[(usize, FaceLaw)],
        depth: &[i64],
        k: FluxConstants,
    ) -> Option<u128> {
        let heights = &self.bed.heights[..];
        let mut deepest = 0u64;
        for (f, _) in local {
            let (a, b) = self.faces[*f];
            let of = |me: Option<usize>, other: Option<usize>| match (me, other) {
                (Some(c), _) => Some((heights[c], depth[c])),
                (None, Some(o)) => Some((heights[o], 0)),
                _ => None,
            };
            let (a, b) = (side_cell(a), side_cell(b));
            deepest = deepest.max(over_crest(of(a, b)?, of(b, a)?).0);
        }
        (deepest <= MAX_FACE_DEPTH)
            .then(|| (12 * u128::from(deepest).pow(3)).div_ceil(k.lubrication))
    }

    // the cells of every pool whose throughflow needs a surface gradient beyond the rest band
    fn pool_band(&self, pool: &[u32], inflow: &[i64], outflow: &[i64], dt: Fix128) -> Vec<usize> {
        let nx = self.bed.nx;
        let l = self.bed.cell;
        let cfg = self.config;
        let mut band = Vec::new();
        for cells in &pool_groups(pool) {
            let id = pool[cells[0]] as usize;
            let through = inflow[id].min(outflow[id]);
            if through <= 0 {
                continue;
            }
            let count = Fix128::from_int(cells.len() as i64);
            let (mut i0, mut i1, mut k0, mut k1) = (usize::MAX, 0, usize::MAX, 0);
            for &c in cells {
                let (i, k) = (c % nx, c / nx);
                i0 = i0.min(i);
                i1 = i1.max(i);
                k0 = k0.min(k);
                k1 = k1.max(k);
            }
            let span = Fix128::from_int(((i1 - i0).max(k1 - k0) + 1) as i64);
            let total: i64 = cells.iter().map(|c| self.depth[*c]).sum();
            let mean_h = quanta_to_metres(total) / count;
            // Q (m³/s) = through quanta × l² / Δt; ΔH = 3 ν Q L² / (g h̄³ A), L = span·l, A = count·l²
            let q = quanta_to_metres(through) * l * l / dt;
            let need = Fix128::from_int(3) * cfg.viscosity * q * span * span
                / (cfg.gravity * mean_h * mean_h * mean_h * count);
            let floor = quanta_to_metres(7) * span;
            let relative = cfg.pool_level_tolerance * mean_h;
            let allowed = relative.max(floor);
            if mean_h.is_zero() || need > allowed {
                band.extend_from_slice(cells);
            }
        }
        band
    }

    /// Cells levelled as a pool in the last substep, ascending.
    #[must_use]
    pub fn last_pooled_cells(&self) -> &[usize] {
        &self.last_pooled_cells
    }
    /// Cells beside the faces stepped at local substeps in the substep that was refused for
    /// more passes than [`FilmConfig::max_local_substeps`], for a wave that would cross more
    /// than eight cells, or for stages that would leave less than no water or a higher
    /// potential, ascending (empty when the last advance succeeded).
    #[must_use]
    pub fn last_band_cells(&self) -> &[usize] {
        &self.last_band_cells
    }
    /// Why the last advance was refused, `None` when it succeeded or failed for a reason that
    /// has no face (a bad step, too many substeps, a number out of its range). With several
    /// faces at fault the one numbered lowest; for the passes over the deep faces, their work and
    /// their stages the face that needs most passes.
    #[must_use]
    pub fn last_refusal(&self) -> Option<FilmRefusal> {
        self.last_refusal
    }
    /// The refusal of `more` work on top of what this step of the world has taken, `None` within
    /// the limit.
    fn over_work(&self, more: u64) -> Option<FilmRefusalCause> {
        let work = self
            .step_work
            .saturating_add(self.deep_work.work)
            .saturating_add(more);
        (work > self.work_limit).then_some(FilmRefusalCause::Work(work))
    }
    /// Report a refusal of the deep faces in `local`, at the face that needs most.
    fn refuse_deep(
        &mut self,
        cause: FilmRefusalCause,
        local: &[(usize, FaceLaw)],
        neediest: usize,
    ) {
        self.last_band_cells = cells_beside(&self.faces, local);
        // level faces need none: then the first of them
        let face = self.faces.get(neediest);
        let face = face.or_else(|| self.faces.get(local.first()?.0));
        let (a, b) = face.map_or((None, None), |(a, b)| (side_cell(*a), side_cell(*b)));
        self.last_refusal = Some(self.refusal(cause, a, b));
    }
    /// The report of a refusal at the face between `a` and `b`.
    fn refusal(&self, cause: FilmRefusalCause, a: Option<usize>, b: Option<usize>) -> FilmRefusal {
        let depth = |c: Option<usize>| c.map_or(0, |c| self.depth[c]);
        FilmRefusal {
            cause,
            cells: (a, b),
            depths: (depth(a), depth(b)),
        }
    }
    /// Lubrication faces held below their flux by a stability cap in the last substep (0 when
    /// the substep is within the diffusion number of the deepest film).
    #[must_use]
    pub fn last_cap_faces(&self) -> u32 {
        self.last_cap_faces
    }
    /// Local substeps the faces that need a shorter step ask for in the last substep (1 when
    /// none did). Past
    /// [`FilmConfig::max_local_substeps`] stages took their place ([`Self::last_deep_work`]).
    #[must_use]
    pub fn last_local_substeps(&self) -> u32 {
        self.last_local_substeps
    }
    /// How the faces deeper than the film were stepped during the last advance: with how many
    /// passes, over how many faces, and which holes stages left. A refused advance leaves the
    /// work it did up to its refusal. Not part of the state.
    #[must_use]
    pub fn last_deep_work(&self) -> DeepWork {
        self.deep_work
    }
    /// The substep this film takes (s): `min(max_substep, 3 ν l² / (8 g h_film³))`.
    #[must_use]
    pub fn substep(&self) -> Fix128 {
        self.substep
    }

    /// Advance by `h` seconds in [`Self::subcycles`] substeps; returns their number.
    ///
    /// # Errors
    ///
    /// [`ParticipantFault::OutOfRange`] for a non-positive `h`, too many substeps, or a depth
    /// leaving the integer range; the film is then unchanged.
    pub fn advance(&mut self, h: Fix128) -> Result<u32, ParticipantFault> {
        self.last_refusal = None;
        if h <= Fix128::ZERO {
            return Err(ParticipantFault::OutOfRange);
        }
        let n = self.subcycles(h).ok_or(ParticipantFault::OutOfRange)?;
        let dt = h.div_int(i64::from(n));
        self.last_band_cells.clear();
        let mut next = self.clone();
        // a deposit is spread over the advance it fed: each substep counts its share as a
        // pool's inflow, so the throughflow is the deposit's rate
        next.fed_share = n;
        next.deep_work = DeepWork {
            work: work_of(WORK_PER_CELL * u64::from(n), 0, self.depth.len()),
            ..DeepWork::default()
        };
        if let Some(over) = next.over_work(0) {
            self.last_refusal = Some(self.refusal(over, None, None));
            return Err(ParticipantFault::OutOfRange);
        }
        next.face_out.iter_mut().for_each(|o| *o = 0);
        for _ in 0..n {
            if let Err(e) = next.step_once(dt) {
                // keep the report of a refused substep (the band), not its state
                self.last_band_cells = core::mem::take(&mut next.last_band_cells);
                self.deep_work = next.deep_work;
                self.last_refusal = next.last_refusal;
                return Err(e);
            }
        }
        next.last_subcycles = n;
        next.fed.iter_mut().for_each(|d| *d = 0);
        next.fed_share = 1;
        *self = next;
        Ok(n)
    }

    /// One substep of width `dt`: rain, the transfers across every face, evaporation.
    ///
    /// # Errors
    ///
    /// [`ParticipantFault::OutOfRange`] when a depth leaves the integer range (the film may
    /// then be partly stepped; [`Self::advance`] discards it).
    pub fn step_once(&mut self, dt: Fix128) -> Result<(), ParticipantFault> {
        let cfg = self.config;
        let ncell = self.depth.len();
        let mut rained = 0i64;
        // rain: the same whole quanta on every cell, the fraction carried
        if !cfg.rain.is_zero() {
            let total = self.rain_carry + metres_in_quanta(cfg.rain * dt);
            let whole = total.floor();
            self.rain_carry = total - whole;
            let k = whole.hi;
            if k > 0 {
                for d in &mut self.depth {
                    *d = d.checked_add(k).ok_or(ParticipantFault::OutOfRange)?;
                }
                self.ledger.rain += k * ncell as i64;
                rained = k;
            }
        }
        // the depth limit holds in every cell, pooled or not: a pool's faces are levelled,
        // not stepped by the flux law, and its band sums the depth cubed in fixed point
        let deep = |d: &i64| d.unsigned_abs() > MAX_FACE_DEPTH;
        if let Some(c) = self.depth.iter().position(deep) {
            self.last_refusal = Some(self.refusal(FilmRefusalCause::TooDeep, Some(c), None));
            return Err(ParticipantFault::OutOfRange);
        }
        let begin = self.depth.clone();
        let faces = Arc::clone(&self.faces);
        let nf = faces.len();
        let face = |f: usize| -> (Option<usize>, Option<usize>) {
            let (a, b) = faces[f];
            (side_cell(a), side_cell(b))
        };
        // pools: faces whose depth over the higher bed exceeds the deepest film and whose
        // surface step is within the join step join their cells
        let h_film = metres_to_quanta(cfg.film_depth_max);
        let mut parent: Vec<u32> = (0..ncell as u32).collect();
        let mut joined = vec_of(ncell, false);
        for f in 0..nf {
            if let (Some(a), Some(b)) = face(f) {
                let hf = face_depth(
                    self.bed.heights[a],
                    self.depth[a],
                    self.bed.heights[b],
                    self.depth[b],
                );
                let (ea, eb) = (
                    self.bed.heights[a] + self.depth[a],
                    self.bed.heights[b] + self.depth[b],
                );
                if hf > h_film
                    && (ea - eb).abs()
                        <= join_step(cfg.pool_join_step, self.depth[a], self.depth[b])
                {
                    let (ra, rb) = (find(&mut parent, a as u32), find(&mut parent, b as u32));
                    if ra != rb {
                        let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
                        parent[hi as usize] = lo;
                    }
                    joined[a] = true;
                    joined[b] = true;
                }
            }
        }
        let mut pool = vec_of(ncell, NOT_POOLED);
        for c in 0..ncell {
            if joined[c] {
                pool[c] = find(&mut parent, c as u32);
            }
        }
        let k = FluxConstants::new(self.bed.cell, dt, cfg.gravity, cfg.viscosity)
            .ok_or(ParticipantFault::OutOfRange)?;
        // the throughflow of each pool at the state before levelling: water crossing its rim
        // (by the film flux), and the rain and deposits that fall inside it
        let mut pool_in: Vec<i64> = vec_of(ncell, 0);
        let mut pool_out: Vec<i64> = vec_of(ncell, 0);
        for f in 0..nf {
            let (a, b) = face(f);
            let (pa, pb) = (
                a.map_or(NOT_POOLED, |c| pool[c]),
                b.map_or(NOT_POOLED, |c| pool[c]),
            );
            if pa == pb {
                continue;
            }
            let (sa, sb) = match (self.side(a, b), self.side(b, a)) {
                (Some(x), Some(y)) => (x, y),
                _ => continue,
            };
            let t = simultaneous_transfer(sa, sb, k).ok_or(ParticipantFault::OutOfRange)?;
            let (from, to) = if t > 0 { (pa, pb) } else { (pb, pa) };
            if from != NOT_POOLED {
                pool_out[from as usize] += t.abs();
            }
            if to != NOT_POOLED {
                pool_in[to as usize] += t.abs();
            }
        }
        for c in 0..ncell {
            if pool[c] != NOT_POOLED {
                // deposits are never negative: the ceiling of fed / share in integers
                let share = i64::from(self.fed_share.max(1));
                pool_in[pool[c] as usize] += (self.fed[c] + share - 1) / share + rained;
            }
        }
        // the band: a pool carrying throughflow Q needs a lubrication gradient across its
        // length L, ΔH = 3 ν Q L² / (g h̄³ A); one that needs more than its tolerance is not
        // levelled, its cells step on their own at local substeps
        let mut free = vec_of(ncell, false);
        for c in self.pool_band(&pool, &pool_in, &pool_out, dt) {
            pool[c] = NOT_POOLED;
            free[c] = true;
        }
        self.level_pools(&pool)?;
        self.last_pooled_cells = (0..ncell).filter(|c| pool[*c] != NOT_POOLED).collect();
        let mut moved = 0u64;
        let mut edge_out = 0i64;
        let mut cap_faces = 0u32;
        // faces stepped at local substeps, how many each needs, and the lowest face that needs most
        let mut local: Vec<(usize, FaceLaw)> = Vec::new();
        let mut need: u128 = 1;
        let mut neediest = usize::MAX;
        let mut raise = |f: usize, count: u128| {
            if count > need || (count == need && f < neediest) {
                (need, neediest) = (count, f);
            }
        };
        // the deepest of these faces
        let mut deepest: u64 = 0;
        // every face from the same state; the moves are summed per cell, so the order the
        // faces are visited does not matter
        let mut delta = core::mem::take(&mut self.scratch);
        delta.clear();
        delta.resize(ncell, 0);
        for n in 0..nf {
            let f = if self.reverse_faces { nf - 1 - n } else { n };
            let (a, b) = face(f);
            if let (Some(a), Some(b)) = (a, b) {
                if pool[a] != NOT_POOLED && pool[a] == pool[b] {
                    continue;
                }
            }
            let (sa, sb) = match (self.side(a, b), self.side(b, a)) {
                (Some(x), Some(y)) => (x, y),
                _ => continue,
            };
            if sa.1 == 0 && sb.1 == 0 {
                continue;
            }
            let hf = face_depth(sa.0, sa.1, sb.0, sb.1);
            let near_free = a.is_some_and(|c| free[c]) || b.is_some_and(|c| free[c]);
            if hf.unsigned_abs() > MAX_FACE_DEPTH {
                self.last_refusal = Some(self.refusal(FilmRefusalCause::TooDeep, a, b));
                return Err(ParticipantFault::OutOfRange);
            }
            let h3 = u128::from(hf.unsigned_abs()).pow(3);
            if hf <= h_film && !near_free {
                let (t, capped) =
                    simultaneous_transfer_report(sa, sb, k).ok_or(ParticipantFault::OutOfRange)?;
                cap_faces += u32::from(capped);
                if t == 0 {
                    continue;
                }
                match a {
                    Some(c) => delta[c] -= t,
                    None => {
                        edge_out -= t;
                        self.face_out[f] -= t;
                    }
                }
                match b {
                    Some(c) => delta[c] += t,
                    None => {
                        edge_out += t;
                        self.face_out[f] += t;
                    }
                }
                moved += t.unsigned_abs();
                continue;
            }
            // local substeps a lubrication face needs: 8 h_f³ / D_l (its diffusion number)
            let diffusion = h3.saturating_mul(8).div_ceil(k.lubrication);
            deepest = deepest.max(hf.unsigned_abs());
            if hf <= h_film {
                local.push((f, FaceLaw::Film));
                raise(f, diffusion);
                continue;
            }
            // deeper than the film: a step in the bed taller than the film, and an open edge,
            // is a weir, free or submerged
            let e = u128::from((sa.0 + sa.1 - sb.0 - sb.1).unsigned_abs());
            if a.is_none() || b.is_none() || (sa.0 - sb.0).abs() > h_film {
                let (h, below) = over_crest(sa, sb);
                if e > 0 {
                    raise(f, weir_flow(h, below, k).saturating_mul(8).div_ceil(e));
                }
                local.push((f, FaceLaw::Weir));
                continue;
            }
            // otherwise the film flux (lubrication, capped by critical) at enough local
            // substeps that it never meets the ⌊|Δη|/8⌋ cap
            local.push((f, FaceLaw::Film));
            if e > 0 {
                let moved = film_flow(h3, e, k).0;
                raise(f, moved.saturating_mul(8).div_ceil(e));
            }
        }
        let limit = u128::from(cfg.max_local_substeps);
        // past the ceiling the substep is taken in stages; no wave may cross more than a cell in
        // a part
        let staged = need > limit;
        let stop = if staged && waves_across(deepest, k) > STAGED_PARTS {
            Some(FilmRefusalCause::FastWave)
        } else if staged {
            None
        } else {
            self.over_work(work_of(
                u64::try_from(need).unwrap_or(u64::MAX),
                local.len(),
                ncell,
            ))
        };
        if let Some(cause) = stop {
            self.refuse_deep(cause, &local, neediest);
            return Err(ParticipantFault::OutOfRange);
        }
        for (d, dd) in self.depth.iter_mut().zip(&delta) {
            *d += dd;
        }
        self.last_local_substeps = u32::try_from(need).unwrap_or(u32::MAX);
        let faces = u32::try_from(local.len()).unwrap_or(u32::MAX);
        self.deep_work.faces = self.deep_work.faces.max(faces);
        let most = i64::try_from(deepest).unwrap_or(i64::MAX);
        self.deep_work.deepest = self.deep_work.deepest.max(most);
        if staged {
            let crossed = match self.run_stages(&local, &pool, dt, stage_count) {
                Ok(crossed) => crossed,
                Err(cause) => {
                    self.refuse_deep(cause, &local, neediest);
                    return Err(ParticipantFault::OutOfRange);
                }
            };
            for ((f, _), t) in local.iter().zip(crossed) {
                let (a, b) = face(*f);
                if a.is_none() {
                    edge_out -= t;
                    self.face_out[*f] -= t;
                }
                if b.is_none() {
                    edge_out += t;
                    self.face_out[*f] += t;
                }
                moved += t.unsigned_abs();
            }
        }
        // local substeps: the faces that need a shorter step, `need` times at `Δt / need`,
        // each from the state the last one left; a pool they touch is levelled after each
        if !local.is_empty() && !staged {
            let count = need as u32;
            self.deep_work.add_passes(need, local.len(), ncell);
            self.deep_work.local += 1;
            let kl = FluxConstants::new(
                self.bed.cell,
                dt.div_int(i64::from(count)),
                cfg.gravity,
                cfg.viscosity,
            )
            .ok_or(ParticipantFault::OutOfRange)?;
            let still = self.still_pools(&pool, &local);
            for _ in 0..count {
                delta.iter_mut().for_each(|d| *d = 0);
                for (f, law) in &local {
                    let (a, b) = face(*f);
                    let (sa, sb) = match (self.side(a, b), self.side(b, a)) {
                        (Some(x), Some(y)) => (x, y),
                        _ => continue,
                    };
                    let t = match law {
                        FaceLaw::Film => {
                            let (t, capped) = simultaneous_transfer_report(sa, sb, kl)
                                .ok_or(ParticipantFault::OutOfRange)?;
                            cap_faces += u32::from(capped);
                            t
                        }
                        FaceLaw::Weir => {
                            weir_transfer(sa, sb, kl).ok_or(ParticipantFault::OutOfRange)?
                        }
                    };
                    if t == 0 {
                        continue;
                    }
                    match a {
                        Some(c) => delta[c] -= t,
                        None => {
                            edge_out -= t;
                            self.face_out[*f] -= t;
                        }
                    }
                    match b {
                        Some(c) => delta[c] += t,
                        None => {
                            edge_out += t;
                            self.face_out[*f] += t;
                        }
                    }
                    moved += t.unsigned_abs();
                }
                for (d, dd) in self.depth.iter_mut().zip(&delta) {
                    *d += dd;
                }
                for p in &still {
                    p.settle(&self.bed.heights, &mut self.depth)
                        .ok_or(ParticipantFault::OutOfRange)?;
                }
            }
        }
        self.scratch = delta;
        self.ledger.outflow += edge_out;
        self.last_moved = moved;
        self.last_cap_faces = cap_faces;
        // evaporation: the same whole quanta off every cell that has them, never below zero
        if !cfg.evaporation.is_zero() {
            let total = self.evap_carry + metres_in_quanta(cfg.evaporation * dt);
            let whole = total.floor();
            self.evap_carry = total - whole;
            let k = whole.hi;
            if k > 0 {
                for d in &mut self.depth {
                    let take = (*d).min(k);
                    *d -= take;
                    self.ledger.evaporated += take;
                }
            }
        }
        for (d, age) in self.depth.iter().zip(self.dry_age.iter_mut()) {
            if *d > cfg.wet_threshold {
                *age = 0;
            } else if *age != u32::MAX {
                *age = age.saturating_add(1).min(u32::MAX - 1);
            }
        }
        if staged {
            self.count_holes(&begin);
        }
        self.steps += 1;
        Ok(())
    }

    /// The depths (quanta, row-major) in a state [`Participant::write_state`] wrote, `None`
    /// when the bytes are not such a state.
    #[cfg(any(feature = "wasm", test))]
    pub(crate) fn state_depths(bytes: &[u8]) -> Option<Vec<i64>> {
        let cells = bytes.len().checked_sub(HEADER_LEN)?;
        if u32_at(bytes, 0) != STATE_VERSION || cells % PER_CELL != 0 {
            return None;
        }
        Some(
            bytes[HEADER_LEN..]
                .chunks_exact(PER_CELL)
                .map(|c| i64_at(c, 0))
                .collect(),
        )
    }

    /// The ledger in a state [`Participant::write_state`] wrote, `None` when the bytes are not
    /// such a state.
    #[cfg(any(feature = "wasm", test))]
    pub(crate) fn state_ledger(bytes: &[u8]) -> Option<FilmLedger> {
        if bytes.len() < HEADER_LEN || u32_at(bytes, 0) != STATE_VERSION {
            return None;
        }
        Some(ledger_at(bytes))
    }

    fn state_len(&self) -> usize {
        HEADER_LEN + self.depth.len() * PER_CELL
    }
}

fn put_fix(out: &mut Vec<u8>, f: Fix128) {
    out.extend_from_slice(&f.hi.to_le_bytes());
    out.extend_from_slice(&f.lo.to_le_bytes());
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

/// The ledger of a state (its header must be there whole).
fn ledger_at(b: &[u8]) -> FilmLedger {
    FilmLedger {
        initial: i64_at(b, 60),
        rain: i64_at(b, 68),
        deposits: i64_at(b, 76),
        evaporated: i64_at(b, 84),
        outflow: i64_at(b, 92),
    }
}

impl Participant for WaterFilm {
    fn kind(&self) -> ParticipantKind {
        WATER_FILM_PARTICIPANT_KIND
    }

    fn step_rule(&self) -> StepRule {
        StepRule::Subcycle
    }

    fn ports(&self) -> &[Port] {
        &self.spray_ports
    }

    fn substep(&mut self, ctx: &mut SubstepCtx<'_>, h: Fix128) -> Result<(), ParticipantFault> {
        if ctx.substep_index() == 0 {
            self.step_work = 0;
        }
        let ran = match self.spray {
            Some(ports) => self.spray_substep(ctx, h, ports),
            None => self.advance(h).map(|_| ()),
        };
        self.step_work = match self.last_refusal.map(|r| r.cause) {
            Some(FilmRefusalCause::Work(reached)) => reached,
            _ => self.step_work.saturating_add(self.deep_work.work),
        };
        ran
    }

    fn observe(&self, out: &mut ObservationSink) {
        let area = self.bed.cell * self.bed.cell;
        out.push(WATER_FILM_OBS_VOLUME, quanta_to_metres(self.total()) * area);
        out.push(
            WATER_FILM_OBS_SUBCYCLES,
            Fix128::from_int(i64::from(self.last_subcycles)),
        );
        let wet = self.dry_age.iter().filter(|a| **a == 0).count();
        out.push(WATER_FILM_OBS_WET_CELLS, Fix128::from_int(wet as i64));
    }

    fn write_state(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.digest.to_le_bytes());
        out.extend_from_slice(&self.bed.generation.to_le_bytes());
        out.extend_from_slice(&self.steps.to_le_bytes());
        put_fix(out, self.rain_carry);
        put_fix(out, self.evap_carry);
        for v in [
            self.ledger.initial,
            self.ledger.rain,
            self.ledger.deposits,
            self.ledger.evaporated,
            self.ledger.outflow,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.last_subcycles.to_le_bytes());
        out.extend_from_slice(&self.last_moved.to_le_bytes());
        for c in 0..self.depth.len() {
            out.extend_from_slice(&self.depth[c].to_le_bytes());
            out.extend_from_slice(&self.dry_age[c].to_le_bytes());
            out.extend_from_slice(&self.fed[c].to_le_bytes());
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
        // the digest covers the bed and its generation
        if u32_at(bytes, 0) != STATE_VERSION || u64_at(bytes, 4) != self.digest {
            return Err(StateError::InvalidValue);
        }
        if (0..self.depth.len()).any(|c| {
            i64_at(bytes, HEADER_LEN + c * PER_CELL) < 0
                || i64_at(bytes, HEADER_LEN + c * PER_CELL + 12) < 0
        }) {
            return Err(StateError::InvalidValue);
        }
        Ok(())
    }

    fn read_state(&mut self, bytes: &[u8]) {
        self.steps = u64_at(bytes, 20);
        self.rain_carry = fix_at(bytes, 28);
        self.evap_carry = fix_at(bytes, 44);
        self.ledger = ledger_at(bytes);
        self.last_subcycles = u32_at(bytes, 100);
        self.last_moved = u64_at(bytes, 104);
        self.last_refusal = None;
        let mut at = HEADER_LEN;
        for c in 0..self.depth.len() {
            self.depth[c] = i64_at(bytes, at);
            self.dry_age[c] = u32_at(bytes, at + 8);
            self.fed[c] = i64_at(bytes, at + 12);
            at += PER_CELL;
        }
    }
}

// The film's oracles compile as lib tests too, so the film's lines count in the `--lib`
// coverage (the same file runs as the integration test `analytic_water_film`).
#[cfg(test)]
#[path = "../tests/analytic_water_film.rs"]
mod analytic_water_film_oracle;

// What the entrance cannot reach, because the count of the stages keeps clear of it: the
// checks on what the stages leave, with stages far too few for the length of the step.
#[cfg(test)]
mod tests {
    use super::*;

    /// A row of 1 cm cells with the given beds and depths (mm).
    fn row(beds_mm: &[i64], depths_mm: &[i64]) -> WaterFilm {
        let mm = |v: i64| Fix128::from_ratio(v, 1000);
        let beds: Vec<Fix128> = beds_mm.iter().map(|b| mm(*b)).collect();
        let origin = (Fix128::ZERO, Fix128::ZERO);
        let bed = FilmBed::from_heights(beds.len(), 1, mm(10), origin, &beds, 1).expect("bed");
        let cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed);
        let mut f = WaterFilm::new(cfg, bed).expect("film");
        for (i, d) in depths_mm.iter().enumerate() {
            f.set_initial_depth(i, 0, metres_to_quanta(mm(*d)));
        }
        f
    }

    /// The level is the largest surface that holds no more than the volume, by adding the
    /// cells up one by one: beds in no order, some equal, volumes from nothing to far over the
    /// highest bed, and what is left over goes one quantum each to the first cells under it.
    #[test]
    fn a_pools_level_is_the_largest_that_holds_no_more_than_its_volume() {
        let heights = [70i64, -300, 5, 5, 900, -300, 41, 5000, -1];
        let cells = vec![0usize, 1, 3, 4, 5, 7, 8];
        let pool = StillPool::new(cells.clone(), &heights);
        let held = |eta: i64| -> i128 {
            let over = |c: &usize| i128::from((eta - heights[*c]).max(0));
            cells.iter().map(over).sum()
        };
        let mut left_over = 0;
        for volume in (0..2_000i128).chain((2_000..60_000).step_by(97)) {
            let eta = pool.level(volume).expect("a level");
            assert!(
                held(eta) <= volume && volume < held(eta + 1),
                "{volume}: {eta}"
            );
            let mut depth = heights.map(|_| 7);
            pool.fill(volume, &heights, &mut depth).expect("filled");
            let mut left = volume - held(eta);
            left_over += i32::from(left > 0);
            for c in &cells {
                let one = left > 0 && heights[*c] <= eta;
                left -= i128::from(one);
                assert_eq!(
                    depth[*c],
                    (eta - heights[*c]).max(0) + i64::from(one),
                    "{volume}, {c}"
                );
            }
            assert_eq!((left, depth[2], depth[6]), (0, 7, 7), "{volume}");
        }
        assert!(left_over > 1000, "{left_over}");
    }

    /// oracle: `min(⌊v / D⌋, other)` and `other < ⌊v / D⌋` as written, with the division, for
    /// values up to and past 128 bits and on both sides of `v = (other + 1) D`.
    #[test]
    fn the_lesser_transfer_is_the_minimum() {
        let mut compared = 0;
        let d = (1u128 << 77) + 12_345;
        for other in [0, 1, 7, 1 << 20, (1 << 40) + 3, (1 << 50) - 1] {
            for v in [
                0,
                d - 1,
                d,
                other * d,
                (other + 1) * d - 1,
                (other + 1) * d,
                u128::MAX,
            ] {
                let lub = v / d;
                let want = (lub.min(other), other < lub);
                assert_eq!(lesser_transfer(Some(v), d, other), want, "{v} {other}");
                compared += 1;
            }
            assert_eq!(lesser_transfer(None, d, other), (other, true));
        }
        assert_eq!(compared, 42);
        let far = u128::MAX;
        assert_eq!(lesser_transfer(None, d, far), (far, false));
        assert_eq!(lesser_transfer(Some(far), d, far), (far / d, false));
        assert_eq!(lesser_transfer(Some(far), d, far - 1), (far / d, false));
    }

    /// oracle: the lesser of `⌊H³ E / D_l⌋` and `⌊⌊√(H³)⌋ N_c / 2⁶⁴⌋`, both written out, for depths
    /// from a quantum to 1 m and surface steps that put the first from a quarter to four times
    /// the second.
    #[test]
    fn the_film_flow_is_the_lesser_of_both_fluxes() {
        let mm = |n: i64| Fix128::from_ratio(n, 1000);
        let g = Fix128::from_ratio(980_665, 100_000);
        let nu = Fix128::from_ratio(1, 1_000_000);
        let (mut by_viscosity, mut by_critical) = (0, 0);
        for (cell, per_second) in [(1, 26_000), (10, 480), (10, 77_000), (50, 480)] {
            let dt = Fix128::from_ratio(1, per_second);
            let k = FluxConstants::new(mm(cell), dt, g, nu).expect("constants");
            for bits in 0..32 {
                for h in [1u128 << bits, (1 << bits) * 5 / 4, (1 << bits) * 3 / 2 + 1] {
                    let h3 = h * h * h;
                    let critical = (isqrt_u128(h3) * k.critical) >> 64;
                    for tenths in [2, 5, 9, 10, 11, 12, 14, 20, 40] {
                        let e = (critical * k.lubrication / h3 * tenths / 10).max(1);
                        let viscous = h3 * e / k.lubrication;
                        let want = (viscous.min(critical), critical < viscous);
                        assert_eq!(film_flow(h3, e, k), want, "{cell} mm, {h}, {tenths}");
                        by_critical += u32::from(want.1);
                        by_viscosity += u32::from(!want.1 && viscous > 0);
                    }
                }
            }
            assert_eq!(film_flow(0, 7, k), (0, false));
        }
        assert!(by_viscosity > 500, "{by_viscosity}");
        assert!(by_critical > 500, "{by_critical}");
    }

    /// The stages over `dt` on all faces between cells, refused or not, and whether every
    /// depth is as before.
    fn stages_over(f: &mut WaterFilm, law: FaceLaw, pool: &[u32], dt: Fix128) -> (bool, bool) {
        let local: Vec<(usize, FaceLaw)> = (0..f.faces.len())
            .filter(|n| {
                let (a, b) = f.faces[*n];
                side_cell(a).is_some() && side_cell(b).is_some()
            })
            .map(|n| (n, law))
            .collect();
        assert!(!local.is_empty());
        let before = f.depth.clone();
        let refused = match f.run_stages(&local, pool, dt, |_| 3) {
            Ok(_) => false,
            Err(e) => {
                assert_eq!(e, FilmRefusalCause::Stages);
                true
            }
        };
        assert_eq!(f.deep_work.staged, u32::from(!refused));
        assert!(refused || f.deep_work.passes == 24, "{:?}", f.deep_work);
        (refused, f.depth == before)
    }

    /// 3 mm of water a metre above dry ground: over a long step three stages take more out of
    /// the cell than it holds. The potential falls by far, so only the check on the cell can
    /// refuse. A short step is taken.
    #[test]
    fn stages_that_empty_a_cell_below_nothing_are_refused() {
        let long = Fix128::from_ratio(8, 1);
        let mut f = row(&[1000, 0], &[3, 0]);
        let none = [NOT_POOLED; 2];
        assert_eq!(
            stages_over(&mut f, FaceLaw::Weir, &none, long),
            (true, true)
        );
        let mut f = row(&[1000, 0], &[3, 0]);
        let short = Fix128::from_ratio(1, 300);
        assert_eq!(
            stages_over(&mut f, FaceLaw::Weir, &none, short),
            (false, false)
        );
    }

    /// The same with a still pool of two cells above the ground.
    #[test]
    fn stages_that_empty_a_pool_below_nothing_are_refused() {
        let pool = [0, 0, NOT_POOLED];
        let over = |dt: Fix128| {
            let mut f = row(&[1000, 1000, 0], &[3, 3, 0]);
            let edge = f.faces.iter().position(|(a, b)| {
                let mut sides = [side_cell(*a), side_cell(*b)];
                sides.sort_unstable();
                sides == [Some(1), Some(2)]
            });
            let local = [(edge.expect("the face over the step"), FaceLaw::Weir)];
            let before = f.depth.clone();
            let r = f.run_stages(&local, &pool, dt, |_| 3);
            (r.is_err(), f.depth == before)
        };
        assert_eq!(over(Fix128::from_ratio(16, 1)), (true, true));
        assert_eq!(over(Fix128::from_ratio(1, 300)), (false, false));
    }

    /// Deep water that is not level, over a step so long that the flux throws the surface past
    /// level and higher than it was: no cell runs empty, the potential refuses it.
    #[test]
    fn stages_that_raise_the_potential_are_refused() {
        let mut f = row(&[0, 0], &[20, 18]);
        let none = [NOT_POOLED; 2];
        let long = Fix128::from_ratio(1, 4);
        assert_eq!(
            stages_over(&mut f, FaceLaw::Film, &none, long),
            (true, true)
        );
    }
    /// Two cells 20 mm deep, the surfaces some quanta apart, and three stages a part. At
    /// 1/5500 s the step is stable: every difference up to 400 is taken, though the potential
    /// rises by a few quanta squared where they are one apart. At 1/5425 s a part throws the
    /// surface 1.07 times as far to the other side, so the potential really rises: by less
    /// than rounding might (six times the difference and one) for small differences, by more
    /// from 193 quanta on, and from 40 on by more than two times that. The two numbers are of
    /// an integer program of the same step, written apart from this code.
    #[test]
    fn a_rise_is_taken_up_to_the_rounding_and_no_further() {
        let taken = |apart: i64, per_second: i64| {
            let mut f = row(&[0, 0], &[20, 20]);
            f.depth[0] += apart;
            let dt = Fix128::from_ratio(1, per_second);
            let (refused, same) = stages_over(&mut f, FaceLaw::Film, &[NOT_POOLED; 2], dt);
            assert!(!refused || same, "{apart}");
            !refused
        };
        for apart in 1..=400 {
            assert!(taken(apart, 5500), "{apart} at a stable step");
        }
        assert!(taken(100, 5425), "less than the rounding");
        assert!(!taken(250, 5425), "more than the rounding");
        let first = (1..=400).find(|d| !taken(*d, 5425));
        assert!(first.is_some_and(|d| (188..=198).contains(&d)), "{first:?}");
    }
    /// Two cells 400 mm deep over a quarter of a second ask for 1.5 (400 mm)³ 8 / 8 / D =
    /// 7.8·10⁸ for `s (s + 1)`, some 28,000 stages a part: past [`MAX_STAGES`], so they are
    /// refused with nothing run, whatever the ceiling.
    #[test]
    fn a_part_past_the_most_stages_is_refused_under_any_ceiling() {
        let mut f = row(&[0, 0], &[400, 390]);
        f.config.max_local_substeps = u32::MAX;
        let local: Vec<(usize, FaceLaw)> = (0..f.faces.len())
            .filter(|n| side_cell(f.faces[*n].0).is_some() && side_cell(f.faces[*n].1).is_some())
            .map(|n| (n, FaceLaw::Film))
            .collect();
        assert_eq!(local.len(), 1);
        let before = f.depth.clone();
        let quarter = Fix128::from_ratio(1, 4);
        let done = f.run_stages(&local, &[NOT_POOLED; 2], quarter, stage_count);
        assert_eq!(
            done.err(),
            Some(FilmRefusalCause::Passes(u64::from(u32::MAX)))
        );
        assert_eq!((f.deep_work.passes, f.depth), (0, before));
    }
}
