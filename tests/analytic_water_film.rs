//! Oracles for the water film (`water_film`): still water stands level at the height its
//! volume fixes, volume is conserved to the last quantum, a groove holds water up to its rim
//! and no lower and fills in the time the rain rate gives, films and deeper flow carry the
//! lubrication flux, a free overfall drains at the weir rate, a submerged one at Bernoulli's,
//! water let go runs over dry ground, a
//! rewound run and a rerun are bit identical, and the order the faces are visited does not
//! change the state.
//!
//! Every expected value here comes from a closed form or a ledger written independently of
//! the stepping code; none is taken from a run of the film.

use alice_physics_core::det_math::{exp64, ln64};
use alice_physics_core::sdf_collider::SdfField;
use alice_physics_core::water_film::{
    isqrt_u128, join_step, metres_to_quanta, quanta_to_metres, simultaneous_transfer,
    weir_transfer, FilmBed, FilmBuildError, FilmConfig, FilmEdge, FilmRefusalCause, FilmScheme,
    FluxConstants, WaterFilm, DEPTH_QUANTUM_BITS, MAX_FACE_DEPTH, MAX_LUBRICATION_DIVISOR,
};
use alice_physics_core::world_participant::{
    Participant, ParticipantFault, StateError, StepError, WorldFault,
};
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, Vec3Fix};
use sha2::{Digest, Sha256};

const CELL_MM: i64 = 10;
/// One depth quantum in metres (`2⁻³²`, exact in f64).
const QUANTUM_M: f64 = 1.0 / 4_294_967_296.0;
const RIM_MM: i64 = 0;
const FLOOR_MM: i64 = -30;
const BEVEL_MM: i64 = -15;

fn mm(v: i64) -> Fix128 {
    Fix128::from_ratio(v, 1000)
}

/// A groove along x in the middle row of a 3-row strip: columns `first..=last` are the floor
/// (30 mm below the rim), the column on each side a 45° bevel (half way), everything else
/// plateau at the rim height.
fn groove_bed(nx: usize, first: usize, last: usize, groove_only: bool) -> FilmBed {
    let nz = if groove_only { 1 } else { 3 };
    let row = if groove_only { 0 } else { 1 };
    let mut h = vec![mm(RIM_MM); nx * nz];
    for i in 0..nx {
        let v = if i >= first && i <= last {
            FLOOR_MM
        } else if i + 1 == first || i == last + 1 {
            BEVEL_MM
        } else {
            RIM_MM
        };
        h[i + row * nx] = mm(v);
    }
    FilmBed::from_heights(nx, nz, mm(CELL_MM), (Fix128::ZERO, Fix128::ZERO), &h, 1).expect("bed")
}

/// Still water in row `row` up to `level` (quanta): every cell whose bed is below it holds
/// `level − b` (a level pool, inside the model at any depth).
fn fill_level(f: &mut WaterFilm, row: usize, level: i64) {
    let nx = f.bed().nx();
    for i in 0..nx {
        let b = f.bed().heights()[i + row * nx];
        if b < level {
            f.set_initial_depth(i, row, level - b);
        }
    }
}

/// Thin films (`depth`, below the deepest film) on the plateau rows 0 and 2.
fn wet_plateau(f: &mut WaterFilm, depth: i64) {
    for k in [0usize, 2] {
        for i in 0..f.bed().nx() {
            f.set_initial_depth(i, k, depth);
        }
    }
}

fn film(bed: FilmBed, scheme: FilmScheme, edge: FilmEdge) -> WaterFilm {
    WaterFilm::new(FilmConfig::water(scheme, edge), bed).expect("film")
}

/// The level `η*` (quanta) a volume `v` (quanta over one cell) stands at over `beds`
/// (cells of equal area): the largest `η` with `Σ max(η − b, 0) ≤ v`, by bisection on
/// integers. oracle: hydrostatics, a still free surface is level.
fn level_for(beds: &[i64], v: i64) -> i64 {
    let fill = |eta: i64| -> i128 { beds.iter().map(|b| i128::from((eta - b).max(0))).sum() };
    let (mut lo, mut hi) = (*beds.iter().min().expect("beds"), i64::MAX / 4);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if fill(mid) <= i128::from(v) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Substep (at `Δt_max`) until a whole cycle of the four face sets moves nothing; returns the
/// substeps taken. Panics if the film never comes to rest.
fn settle(f: &mut WaterFilm, cap: u64) -> u64 {
    let dt = f.config().max_substep;
    let mut quiet = 0;
    for n in 0..cap {
        f.step_once(dt).expect("substep");
        if f.last_moved() == 0 {
            quiet += 1;
            if quiet == 4 {
                return n + 1;
            }
        } else {
            quiet = 0;
        }
    }
    panic!("the film did not come to rest in {cap} substeps");
}

/// `Σ (η² − b²)` over the cells, in quanta² (the potential energy over `g·l²/2`).
fn potential(f: &WaterFilm) -> i128 {
    f.bed()
        .heights()
        .iter()
        .zip(f.depths())
        .map(|(b, d)| {
            let (b, eta) = (i128::from(*b), i128::from(b + d));
            eta * eta - b * b
        })
        .sum()
}

fn state(f: &WaterFilm) -> Vec<u8> {
    let mut out = Vec::new();
    f.write_state(&mut out);
    out
}

/// oracle: water piled 40 mm deep in half of a closed groove runs over the dry floor ahead of
/// it and comes to rest level, at the height its volume fixes, to one quantum.
#[test]
fn piled_deep_water_levels() {
    let mut f = film(
        groove_bed(12, 3, 8, true),
        FilmScheme::DiffusionWave,
        FilmEdge::Closed,
    );
    let pile = metres_to_quanta(mm(40));
    for i in 3..6 {
        assert!(f.set_initial_depth(i, 0, pile));
    }
    let volume = f.total();
    f.advance(Fix128::from_int(5)).expect("a pile let go");
    assert_eq!(f.total(), volume);
    let beds = f.bed().heights().to_vec();
    let level = level_for(&beds, volume);
    let mut compared = 0;
    for (c, (b, d)) in beds.iter().zip(f.depths()).enumerate() {
        if *b < level {
            assert!((b + d - level).abs() <= 1, "cell {c}: {} vs {level}", b + d);
            compared += 1;
        } else {
            assert_eq!(*d, 0, "cell {c} above the level is wet");
        }
    }
    assert!(compared >= 6, "{compared} cells below the level");
}

/// A level square of `n × n` cells of side `l_um` micrometres with open edges.
fn level_square(n: usize, l_um: i64, max_substep: Fix128) -> WaterFilm {
    let bed = FilmBed::from_heights(
        n,
        n,
        Fix128::from_ratio(l_um, 1_000_000),
        (Fix128::ZERO, Fix128::ZERO),
        &vec![Fix128::ZERO; n * n],
        1,
    )
    .expect("bed");
    let mut cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Open);
    cfg.max_substep = max_substep;
    WaterFilm::new(cfg, bed).expect("film")
}

/// The radius (m) of the circle with the area of the cells wetter than 0.1 mm.
fn wet_radius(f: &WaterFilm, l: f64) -> f64 {
    let threshold = metres_to_quanta(Fix128::from_ratio(1, 10_000));
    let wet = f.depths().iter().filter(|d| **d > threshold).count();
    l * (wet as f64 / core::f64::consts::PI).sqrt()
}

/// 20, 50 and 200 ml/s poured for a second into one cell of dry level ground: every advance is
/// accepted, the ledger closes, and ground that carries one quantum per cell beforehand (wet to
/// the law, 0.2 nm to the eye) gives the same front to one cell: a dry neighbour is no other
/// case than a wet one. At 20 ml/s the front lies where the shallow-water equations with
/// laminar drag put it, 0.087 m from the middle after 1 s, to one cell, on 1 cm and on 5 mm
/// cells.
#[test]
fn a_pour_runs_over_dry_ground() {
    for (ml, l_um, n) in [
        (20i64, 10_000i64, 41usize),
        (20, 5_000, 61),
        (50, 10_000, 51),
        (200, 10_000, 81),
    ] {
        let l = l_um as f64 * 1.0e-6;
        let run = |ground: i64| {
            let mut f = level_square(n, l_um, Fix128::from_ratio(1, 256));
            if ground > 0 {
                for c in 0..n * n {
                    assert!(f.set_initial_depth(c % n, c / n, ground));
                }
            }
            let step = f.substep();
            let (x, z) = f.bed().centre(n / 2, n / 2);
            let volume = Fix128::from_ratio(ml, 1_000_000) * step;
            for _ in 0..((1.0 / step.to_f64()).round() as usize) {
                assert!(f.deposit(x, z, volume) > 0);
                f.advance(step).expect("a pour");
            }
            assert_eq!(f.total(), f.ledger().expected());
            wet_radius(&f, l)
        };
        let (dry, damp) = (run(0), run(1));
        println!(
            "{ml} ml/s on {l_um} µm cells: front {dry:.4} m on dry, {damp:.4} m on damp ground"
        );
        assert!((dry - damp).abs() <= l, "{ml} ml/s: {dry} against {damp}");
        if ml == 20 {
            assert!((dry - 0.087).abs() <= l, "front at {dry} m");
        }
    }
}

/// oracle: a steady pour `Q` into one cell on level ground leaves over its four faces at the
/// critical flux, `Q = 4 l √g h^{3/2}`, so the cell stands `h = (Q / (4 l √g))^{2/3}` deep. The
/// pour arrives once per substep, `δ = Q Δt / l²`, and runs off within it: the depth falls
/// from `h_end + δ` to `h_end`, the flux rises with the depth and carries `Q` on average, so
/// `h` lies between the two.
#[test]
fn a_pour_stands_at_the_critical_depth_of_its_cell() {
    for (ml, l_um, n) in [
        (20i64, 10_000i64, 31usize),
        (50, 10_000, 31),
        (20, 5_000, 41),
        (50, 5_000, 41),
    ] {
        let mut f = level_square(n, l_um, Fix128::from_ratio(1, 4096));
        let step = f.substep();
        let (x, z) = f.bed().centre(n / 2, n / 2);
        for _ in 0..((0.25 / step.to_f64()).round() as usize) {
            assert!(f.deposit(x, z, Fix128::from_ratio(ml, 1_000_000) * step) > 0);
            f.advance(step).expect("a pour");
        }
        let (q, l) = (ml as f64 * 1.0e-6, l_um as f64 * 1.0e-6);
        let h = exp64(2.0 / 3.0 * ln64(q / (4.0 * l * 9.80665_f64.sqrt())));
        let end = f.depth_m(n / 2, n / 2).to_f64();
        let pulse = q * step.to_f64() / (l * l);
        println!(
            "{ml} ml/s on {l_um} µm cells: {end:.5e} m to {:.5e} m, closed form {h:.5e} m",
            end + pulse
        );
        assert!(pulse < 0.1 * h, "the pulse {pulse} hides the depth {h}");
        assert!(
            end <= h && h <= end + pulse,
            "{end} .. {} against {h}",
            end + pulse
        );
    }
}

/// oracle: a dam let go onto a dry level floor. A reservoir of length `L` that sinks level and
/// loses `c √g h^{3/2}` over its edge has `h(t) = (h₀^{-1/2} + c √g t / (2L))^{-2}` and has lost
/// `L (h₀ − h)`. What passes the dam lies between that with `c = (2/3)^{3/2}`, the free weir a
/// dry floor ahead is not, and with `c = 1`, the critical flux of the mean depth. The upper
/// bound rests on the water at the dam being no deeper than the reservoir's mean, which holds
/// while the surface falls towards the dam. Depths of 5, 10 and 30 mm, 0.1 s.
#[test]
fn a_dam_break_passes_no_more_than_the_critical_flux() {
    for h_mm in [5i64, 10, 30] {
        let nx = 122usize;
        let mut beds = vec![Fix128::ZERO; nx];
        beds[0] = mm(50);
        beds[nx - 1] = mm(50);
        let cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed);
        let mut f = walled_row(nx, CELL_MM, &beds, cfg);
        let depth = metres_to_quanta(mm(h_mm));
        for i in 1..=50 {
            assert!(f.set_initial_depth(i, 1, depth));
        }
        let volume = f.total();
        let step = f.substep();
        let n = (0.1 / step.to_f64()).round();
        for _ in 0..n as usize {
            f.advance(step).expect("a dam let go");
        }
        assert_eq!(f.total(), volume);
        let passed: i64 = f.depths()[nx + 51..2 * nx].iter().sum();
        let h0 = h_mm as f64 / 1000.0;
        let t = n * step.to_f64();
        let lost = |c: f64| {
            let root = 1.0 / h0.sqrt() + c * 9.80665_f64.sqrt() * t / (2.0 * 0.5);
            0.5 * (h0 - 1.0 / (root * root))
        };
        let (least, most) = (lost((8.0_f64 / 27.0).sqrt()), lost(1.0));
        let got = passed as f64 * QUANTUM_M * 0.01;
        println!("dam {h_mm} mm: {got:.4e} m² passed, between {least:.4e} and {most:.4e}");
        assert!(
            least < got && got < most,
            "{h_mm} mm: {got} outside {least} .. {most}"
        );
    }
}

/// oracle: without a source the potential `Σ g(η² − b²)/2` never rises: every substep of a
/// closed groove and of an open strip draining over its edges lowers it or leaves it.
#[test]
fn the_potential_never_rises_without_a_source() {
    let mut compared = 0;
    for edge in [FilmEdge::Closed, FilmEdge::Open] {
        let mut f = film(groove_bed(14, 4, 9, false), FilmScheme::DiffusionWave, edge);
        // a still pool in the groove, plateau films running into it, and one 0.9 mm cell
        fill_level(&mut f, 1, metres_to_quanta(mm(-10)));
        wet_plateau(&mut f, metres_to_quanta(Fix128::from_ratio(8, 10_000)));
        f.set_initial_depth(0, 0, metres_to_quanta(Fix128::from_ratio(9, 10_000)));
        let dt = f.config().max_substep;
        let mut last = potential(&f);
        let mut fell = 0;
        for n in 0..20_000 {
            f.step_once(dt).expect("substep");
            let p = potential(&f);
            assert!(
                p <= last,
                "{edge:?} substep {n}: potential rose by {}",
                p - last
            );
            fell += usize::from(p < last);
            last = p;
            compared += 1;
        }
        assert!(fell > 100, "{edge:?}: the potential fell only {fell} times");
    }
    // a deep flat pool (four wet neighbours per cell) with a bump of 8 quanta and a bump of
    // 0.15 mm, both within the join step: the pool takes them in and stands level
    let bed = FilmBed::from_heights(
        9,
        9,
        mm(CELL_MM),
        (Fix128::ZERO, Fix128::ZERO),
        &[Fix128::ZERO; 81],
        1,
    )
    .expect("bed");
    let mut f = film(bed, FilmScheme::DiffusionWave, FilmEdge::Closed);
    let base = metres_to_quanta(mm(20));
    for k in 0..9 {
        for i in 0..9 {
            f.set_initial_depth(i, k, base);
        }
    }
    f.set_initial_depth(4, 4, base + 8);
    // within the join step (1 % of 20 mm): a deeper bump would be a wave, outside the model
    f.set_initial_depth(
        2,
        6,
        base + metres_to_quanta(Fix128::from_ratio(15, 100_000)),
    );
    let dt = f.config().max_substep;
    let mut last = potential(&f);
    let mut fell = 0;
    for n in 0..2_000 {
        f.step_once(dt).expect("substep");
        let p = potential(&f);
        assert!(
            p <= last,
            "pool substep {n}: potential rose by {}",
            p - last
        );
        fell += usize::from(p < last);
        last = p;
        compared += 1;
    }
    // the deep pool is one component of faces deeper than the film: it levels at once
    assert!(fell >= 1, "pool: the potential never fell");
    let s: Vec<i64> = f
        .bed()
        .heights()
        .iter()
        .zip(f.depths())
        .map(|(b, d)| b + d)
        .collect();
    let spread = s.iter().max().unwrap_or(&0) - s.iter().min().unwrap_or(&0);
    assert!(
        spread <= 1,
        "pool: surface spread {spread} quanta after levelling"
    );
    assert_eq!(compared, 42_000);
}

/// oracle: no cell gives more than it holds. A 0.9 mm film on a pedestal 10 cm above four
/// lower neighbours spills on all four sides at once (each side alone could carry more than a
/// quarter of the column in one substep); every depth stays at or above zero and the volume
/// is exact at every substep.
#[test]
fn a_column_spilling_four_ways_never_goes_negative() {
    let mut h = vec![Fix128::ZERO; 25];
    h[12] = mm(100);
    let bed =
        FilmBed::from_heights(5, 5, mm(CELL_MM), (Fix128::ZERO, Fix128::ZERO), &h, 1).expect("bed");
    let mut f = film(bed, FilmScheme::DiffusionWave, FilmEdge::Closed);
    let start = metres_to_quanta(Fix128::from_ratio(9, 10_000));
    f.set_initial_depth(2, 2, start);
    let dt = f.config().max_substep;
    let mut compared = 0;
    for n in 0..500 {
        f.step_once(dt).expect("substep");
        assert!(
            f.depths().iter().all(|d| *d >= 0),
            "substep {n}: a depth below zero"
        );
        assert_eq!(f.total(), f.ledger().expected(), "substep {n}");
        compared += 1;
    }
    assert!(f.depths()[12] < start, "the column did not spill");
    assert_eq!(compared, 500);
}

/// oracle: conservation as integers. Through rain, evaporation, point deposits and open
/// edges, the water held equals initial + rain + deposits − evaporated − outflow to the last
/// quantum, at every advance, and no depth is ever negative.
#[test]
fn volume_is_conserved_to_the_last_quantum() {
    for scheme in [FilmScheme::DiffusionWave] {
        let mut cfg = FilmConfig::water(scheme, FilmEdge::Open);
        cfg.rain = FilmConfig::rain_mm_per_hour(Fix128::from_int(200));
        cfg.evaporation = FilmConfig::rain_mm_per_hour(Fix128::from_int(70));
        let mut f = WaterFilm::new(cfg, groove_bed(14, 4, 9, false)).expect("film");
        fill_level(&mut f, 1, metres_to_quanta(mm(-10)));
        wet_plateau(&mut f, metres_to_quanta(Fix128::from_ratio(8, 10_000)));
        let mut compared = 0;
        for n in 0..600 {
            if n % 7 == 0 {
                let (x, z) = f.bed().centre(n % 14, 1);
                f.deposit(x, z, Fix128::from_ratio(1, 100_000_000));
            }
            f.advance(Fix128::from_ratio(1, 20)).expect("advance");
            assert_eq!(f.total(), f.ledger().expected(), "{scheme:?} after {n}");
            assert!(
                f.depths().iter().all(|d| *d >= 0),
                "{scheme:?} negative depth"
            );
            compared += 1;
        }
        let l = f.ledger();
        assert!(
            l.rain > 0 && l.evaporated > 0 && l.deposits > 0 && l.outflow > 0,
            "{l:?}"
        );
        assert_eq!(compared, 600);
    }
}

/// oracle: a basin holds water up to its rim. (1) Below the rim nothing leaves the groove:
/// the plateau stays dry to the quantum and nothing crosses the open edges. (2) Filled over
/// the rim, the groove spills until its surface stands at the rim and never below it.
#[test]
fn a_groove_overflows_at_its_rim_height() {
    for scheme in [FilmScheme::DiffusionWave] {
        let rim = metres_to_quanta(mm(RIM_MM));
        // (1) below the rim
        let mut f = film(groove_bed(14, 4, 9, false), scheme, FilmEdge::Open);
        fill_level(&mut f, 1, rim - metres_to_quanta(mm(5)));
        settle(&mut f, 10_000_000);
        assert_eq!(f.ledger().outflow, 0, "{scheme:?}");
        let nx = f.bed().nx();
        for k in [0usize, 2] {
            for i in 0..nx {
                assert_eq!(f.depths()[i + k * nx], 0, "{scheme:?} plateau ({i},{k})");
            }
        }
        // (2) rising past the rim: the groove starts level 2 mm below the rim and rain raises it
        // past the rim; after the rain stops it comes to rest no lower than the rim (less the
        // rest band of `L` quanta) and the water that left over the edges is what came in
        // above the capacity, less the films left on the plateau.
        let mut cfg = FilmConfig::water(scheme, FilmEdge::Open);
        cfg.rain = FilmConfig::rain_mm_per_hour(Fix128::from_int(200));
        let mut f = WaterFilm::new(cfg, groove_bed(14, 4, 9, false)).expect("film");
        let start = rim - metres_to_quanta(mm(2));
        for i in 0..nx {
            let b = f.bed().heights()[i + nx];
            if b < start {
                f.set_initial_depth(i, 1, start - b);
            }
        }
        // 200 mm/h for 60 s: 3.3 mm, past the rim
        for _ in 0..1200 {
            f.advance(Fix128::from_ratio(1, 20)).expect("rain");
        }
        let mut cfg = *f.config();
        cfg.rain = Fix128::ZERO;
        let mut dry = WaterFilm::new(cfg, f.bed().clone()).expect("film");
        // the configuration (rain) differs, so carry the water over cell by cell
        for k in 0..f.bed().nz() {
            for i in 0..nx {
                dry.set_initial_depth(i, k, f.depths()[i + k * nx]);
            }
        }
        settle(&mut dry, 10_000_000);
        let groove: Vec<usize> = (0..nx)
            .filter(|i| f.bed().heights()[i + nx] < rim)
            .collect();
        let band = 7 * groove.len() as i64;
        let mut compared = 0;
        for &i in &groove {
            let eta = dry.bed().heights()[i + nx] + dry.depths()[i + nx];
            assert!(
                eta >= rim - band,
                "{scheme:?} cell {i}: {} quanta below the rim",
                rim - eta
            );
            assert!(
                eta - rim < metres_to_quanta(Fix128::from_ratio(1, 10_000)),
                "{scheme:?} cell {i}: {} m over the rim at rest",
                quanta_to_metres(eta - rim).to_f64()
            );
            compared += 1;
        }
        assert!(f.ledger().outflow > 0, "{scheme:?}: nothing spilled");
        assert_eq!(compared, 8);
    }
}

/// oracle: the fill time. Rain at rate `R` over a closed groove of `N` cells fills the
/// capacity below the rim, `V = Σ (rim − b)`, at `t = V / (R·N)` (same cell area on both
/// sides). The first advance at which the groove holds `V` ends within one advance of `t`.
/// The rate is 200 mm/h (in range: a filling pool stays within its level tolerance); the same formula gives the site's 4 and 20 mm/h
/// groove times (also checked against the hand value).
#[test]
fn a_groove_fills_in_the_closed_form_time() {
    let bed = groove_bed(10, 2, 7, true);
    let rim = metres_to_quanta(mm(RIM_MM));
    let cap_q: i64 = bed.heights().iter().map(|b| rim - b).sum();
    let n = bed.nx() as i64;
    let cap_m = quanta_to_metres(cap_q).to_f64();
    // the site's rate: a 30 mm groove of 6 floor + 2 bevel + 2 rim cells at 4 mm/h
    let r4 = FilmConfig::rain_mm_per_hour(Fix128::from_int(4)).to_f64();
    let t4 = cap_m / (r4 * n as f64);
    let hand = (6.0 * 0.030 + 2.0 * 0.015) / (4.0e-3 / 3600.0 * 10.0);
    assert!((t4 - hand).abs() / hand < 1e-6, "{t4} s vs {hand} s");
    for scheme in [FilmScheme::DiffusionWave] {
        let mut cfg = FilmConfig::water(scheme, FilmEdge::Closed);
        // 200 mm/h: a filling pool 1 mm deep stays within its 1 % level tolerance (at
        // 1 800 mm/h it is refused as outside the model)
        cfg.rain = FilmConfig::rain_mm_per_hour(Fix128::from_int(200));
        let r = cfg.rain.to_f64();
        let t_closed = cap_m / (r * n as f64);
        let mut f = WaterFilm::new(cfg, bed.clone()).expect("film");
        let h = Fix128::from_ratio(1, 4);
        let mut t = 0.0;
        let mut filled_at = None;
        for _ in 0..2000 {
            if f.advance(h).is_err() {
                panic!("{scheme:?}: refused, band cells {:?}", f.last_band_cells());
            }
            t += 0.25;
            if f.total() >= cap_q {
                filled_at = Some(t);
                break;
            }
        }
        let at = filled_at.expect("filled");
        assert!(
            (at - t_closed).abs() <= 0.25,
            "{scheme:?}: filled at {at} s, closed form {t_closed} s"
        );
        assert_eq!(f.ledger().outflow, 0);
        assert_eq!(f.total(), f.ledger().rain);
    }
}

fn busy_film(scheme: FilmScheme) -> WaterFilm {
    let mut cfg = FilmConfig::water(scheme, FilmEdge::Open);
    cfg.rain = FilmConfig::rain_mm_per_hour(Fix128::from_int(200));
    cfg.evaporation = FilmConfig::rain_mm_per_hour(Fix128::from_int(70));
    let mut f = WaterFilm::new(cfg, groove_bed(14, 4, 9, false)).expect("film");
    // a pool 20 mm deep in the groove, films draining into it from the plateau
    fill_level(&mut f, 1, metres_to_quanta(mm(-10)));
    wet_plateau(&mut f, metres_to_quanta(Fix128::from_ratio(8, 10_000)));
    f
}

/// determinism: two runs give the same bytes; a run stopped half way, written, read into a
/// fresh film and continued gives the same bytes as the run that never stopped (the substep
/// count that picks the face set, the carries and the ledger all travel in the payload).
#[test]
fn rewind_and_rerun_are_bit_identical() {
    for scheme in [FilmScheme::DiffusionWave] {
        let h = Fix128::from_ratio(1, 20);
        let run = |steps: usize| {
            let mut f = busy_film(scheme);
            for _ in 0..steps {
                f.advance(h).expect("advance");
            }
            f
        };
        let whole = state(&run(300));
        assert_eq!(whole, state(&run(300)), "{scheme:?} rerun");
        let half = run(150);
        let saved = state(&half);
        let mut fresh = busy_film(scheme);
        assert_eq!(fresh.check_state(&saved), Ok(()));
        fresh.read_state(&saved);
        // the substep count of the next advance comes from the state, so it matches too
        assert_eq!(fresh.subcycles(h), half.subcycles(h), "{scheme:?}");
        for _ in 0..150 {
            fresh.advance(h).expect("advance");
        }
        assert_eq!(state(&fresh), whole, "{scheme:?} restore");
    }
}

/// determinism: every face reads the state at the start of the substep and the moves are
/// summed, so visiting the faces backwards gives the same bytes. The scene moves water every
/// substep, which the counter asserts.
#[test]
fn face_order_does_not_change_the_state() {
    for scheme in [FilmScheme::DiffusionWave] {
        let mut a = busy_film(scheme);
        let mut b = busy_film(scheme);
        b.set_reverse_faces(true);
        let h = Fix128::from_ratio(1, 20);
        let mut moved = 0u64;
        for _ in 0..300 {
            a.advance(h).expect("a");
            b.advance(h).expect("b");
            assert_eq!(state(&a), state(&b), "{scheme:?} after {}", a.steps());
            moved += a.last_moved();
        }
        assert!(moved > 0, "{scheme:?}: no water moved");
    }
}

/// oracle: a payload of another length, version, bed or bed generation is refused, and a
/// negative depth too; nothing is read.
#[test]
fn a_tampered_payload_is_refused() {
    let f = busy_film(FilmScheme::DiffusionWave);
    let good = state(&f);
    assert_eq!(f.check_state(&good), Ok(()));
    let mut v = good.clone();
    v[0] ^= 1;
    assert_eq!(f.check_state(&v), Err(StateError::InvalidValue));
    // a payload of the first version of the law, whose deep faces took another way
    let mut first = good.clone();
    first[..4].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(f.check_state(&first), Err(StateError::InvalidValue));
    assert_eq!(state(&f), good);
    let mut d = good.clone();
    d[4] ^= 1;
    assert_eq!(f.check_state(&d), Err(StateError::InvalidValue));
    assert!(matches!(
        f.check_state(&good[..good.len() - 1]),
        Err(StateError::Length { .. })
    ));
    let mut neg = good.clone();
    let at = 112; // first cell's depth
    neg[at..at + 8].copy_from_slice(&(-1i64).to_le_bytes());
    assert_eq!(f.check_state(&neg), Err(StateError::InvalidValue));
    // a negative deposit since the last advance (after the depth and the dry age)
    let mut neg_fed = good.clone();
    neg_fed[at + 12..at + 20].copy_from_slice(&(-1i64).to_le_bytes());
    assert_eq!(f.check_state(&neg_fed), Err(StateError::InvalidValue));
    // a rebuilt bed (generation 2) refuses the payload written over generation 1
    let mut g = busy_film(FilmScheme::DiffusionWave);
    let mut bed2 = groove_bed(14, 4, 9, false);
    bed2 = FilmBed::from_heights(
        bed2.nx(),
        bed2.nz(),
        bed2.cell(),
        (Fix128::ZERO, Fix128::ZERO),
        &bed2
            .heights()
            .iter()
            .map(|q| quanta_to_metres(*q))
            .collect::<Vec<_>>(),
        2,
    )
    .expect("bed2");
    g.set_bed(bed2).expect("rebuild");
    assert_eq!(g.check_state(&good), Err(StateError::InvalidValue));
    // and a bed that does not raise the generation is refused
    assert_eq!(
        g.set_bed(groove_bed(14, 4, 9, false)),
        Err(FilmBuildError::BadGrid)
    );
}

/// degenerate inputs: each refused with the stated error, nothing changed.
#[test]
fn degenerate_inputs_are_refused() {
    let one = [Fix128::ZERO];
    let o = (Fix128::ZERO, Fix128::ZERO);
    assert_eq!(
        FilmBed::from_heights(0, 1, mm(10), o, &[], 1),
        Err(FilmBuildError::BadGrid)
    );
    assert_eq!(
        FilmBed::from_heights(2, 1, mm(10), o, &one, 1),
        Err(FilmBuildError::BadGrid)
    );
    assert_eq!(
        FilmBed::from_heights(1, 1, Fix128::from_ratio(1, 10_000), o, &one, 1),
        Err(FilmBuildError::CellOutOfRange)
    );
    assert_eq!(
        FilmBed::from_heights(1, 1, Fix128::from_int(2), o, &one, 1),
        Err(FilmBuildError::CellOutOfRange)
    );
    let bed = FilmBed::from_heights(1, 1, mm(10), o, &one, 1).expect("bed");
    let mut cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed);
    cfg.viscosity = Fix128::ZERO;
    assert_eq!(
        WaterFilm::new(cfg, bed.clone()).err(),
        Some(FilmBuildError::BadConfig)
    );
    let mut cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed);
    cfg.rain = -Fix128::ONE;
    assert_eq!(
        WaterFilm::new(cfg, bed.clone()).err(),
        Some(FilmBuildError::BadConfig)
    );

    let mut f = film(
        groove_bed(6, 2, 3, true),
        FilmScheme::DiffusionWave,
        FilmEdge::Closed,
    );
    assert!(!f.set_initial_depth(6, 0, 1));
    assert!(!f.set_initial_depth(0, 0, -1));
    assert_eq!(f.deposit(-Fix128::ONE, Fix128::ZERO, mm(1)), 0);
    assert_eq!(f.deposit(Fix128::from_int(5), Fix128::ZERO, mm(1)), 0);
    assert_eq!(f.deposit(mm(5), mm(5), -mm(1)), 0);
    let before = state(&f);
    assert_eq!(f.advance(Fix128::ZERO), Err(ParticipantFault::OutOfRange));
    assert_eq!(f.advance(-Fix128::ONE), Err(ParticipantFault::OutOfRange));
    // a step needing more substeps than allowed: deep water, a long step, a cap of 1
    let mut cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed);
    cfg.max_subcycles = 1;
    let mut g = WaterFilm::new(cfg, groove_bed(6, 2, 3, true)).expect("film");
    g.set_initial_depth(2, 0, metres_to_quanta(mm(30)));
    let g_before = state(&g);
    assert_eq!(g.advance(Fix128::ONE), Err(ParticipantFault::OutOfRange));
    assert_eq!(state(&g), g_before);
    assert_eq!(state(&f), before);
}

/// The film registered in a `PhysicsWorld` steps with the world (subcycling on its own) and
/// the world's snapshot restores it: a world rewound to step 64 and stepped again ends with
/// the same snapshot as the world that ran straight through.
#[test]
fn the_film_steps_and_rewinds_inside_a_world() {
    let make = || {
        let mut w = PhysicsWorld::new(PhysicsConfig {
            gravity: Vec3Fix::new(
                Fix128::ZERO,
                -Fix128::from_ratio(980_665, 100_000),
                Fix128::ZERO,
            ),
            ..PhysicsConfig::default()
        });
        w.add_participant(Box::new(busy_film(FilmScheme::DiffusionWave)))
            .expect("register");
        w
    };
    let dt = Fix128::from_ratio(1, 60);
    let mut straight = make();
    for _ in 0..128 {
        straight.step(dt).expect("step");
    }
    let mut rewound = make();
    for _ in 0..64 {
        rewound.step(dt).expect("step");
    }
    let snap = rewound.snapshot_world();
    for _ in 0..10 {
        rewound.step(dt).expect("step");
    }
    rewound.restore_world(&snap).expect("restore");
    for _ in 0..64 {
        rewound.step(dt).expect("step");
    }
    assert_eq!(rewound.snapshot_world(), straight.snapshot_world());
    let state = straight.participant_state(0).expect("state");
    let held = i64::from_le_bytes(state[112..120].try_into().expect("8 bytes"));
    assert!(held >= 0);
    let digest: String = Sha256::digest(straight.snapshot_world())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(digest.len(), 64);
    // one quantum is 2^-32 m
    assert_eq!(
        quanta_to_metres(1),
        Fix128::from_raw(0, 1u64 << (64 - DEPTH_QUANTUM_BITS))
    );
}

/// oracle: the Nusselt film. A steady inflow `q` per unit width fed at the top of a plane of
/// slope `tan α` runs down as a film of uniform depth `h = (3 ν q / (g tan α))^(1/3)` (the
/// model's flux `g h³ ∇η / (3ν)` with `∇η = tan α`; for the small angle here `tan α` and
/// `sin α` differ by 0.1 %). Every face of a uniform steady film reads the same state, so the
/// only error is the truncation of each transfer to whole quanta: at most one quantum in
/// `q·Δt/l`, a relative flux error `ε = 2⁻³² l / (q Δt)` and, since `h ∝ q^(1/3)`, a depth
/// error `ε/3`. Cells away from the inlet and the outlet are within `ε` of it.
#[test]
fn a_steady_film_on_an_incline_has_the_nusselt_depth() {
    // a channel one cell wide between walls 0.1 m high (open edges drain every side, so the
    // walls keep the water in the channel), closed at the top by a wall cell, open at the foot
    let nx = 42;
    let tan: f64 = 0.05;
    let cell = mm(CELL_MM);
    let wall = Fix128::from_ratio(1, 10);
    let mut h = vec![wall; nx * 3];
    for i in 1..nx {
        h[i + nx] = -Fix128::from_ratio(5, 100) * cell * Fix128::from_int(i as i64);
    }
    let bed = FilmBed::from_heights(nx, 3, cell, (Fix128::ZERO, Fix128::ZERO), &h, 1).expect("bed");
    let mut f = film(bed, FilmScheme::DiffusionWave, FilmEdge::Open);
    // q = 2e-5 m²/s per unit width, fed into the top channel cell as volume q·Δt·l per advance
    let q = Fix128::from_ratio(2, 100_000);
    let dt = Fix128::from_ratio(1, 64);
    let (x0, z0) = f.bed().centre(1, 1);
    for _ in 0..(64 * 60) {
        f.deposit(x0, z0, q * dt * cell);
        f.advance(dt).expect("advance");
    }
    // compare the flux the depth carries, `g h³ tan α / (3ν)`, with the inflow: a relative
    // flux error within `ε` (equivalently a depth error within `ε/3`)
    let q_f = 2.0e-5;
    let eps = QUANTUM_M * 0.01 / (q_f * f.config().max_substep.to_f64());
    let mut compared = 0;
    for i in 10..30 {
        let d = f.depth_m(i, 1).to_f64();
        let carried = 9.80665 * d * d * d * tan / (3.0 * 1.0e-6);
        assert!(
            (carried - q_f).abs() / q_f <= eps,
            "cell {i}: depth {d:.6e} m carries {carried:.6e} m²/s, inflow {q_f:.1e}, bound {eps:.2e}"
        );
        compared += 1;
    }
    assert_eq!(compared, 20);
}

/// oracle: evaporation. A layer of mean depth `h̄` on a flat closed bed under evaporation `E`
/// and no rain is gone at `t = h̄ / E` (to one substep), and every cell is dry (depth at or
/// below the wet threshold) at `(h̄ − threshold) / E` (to one substep). One cell starts at a
/// third of the others: on a flat bed it is refilled by its neighbours faster than it
/// evaporates, so it dries with them (at the mean), never early and never below zero.
#[test]
fn a_wet_cell_dries_in_the_closed_form_time() {
    let bed = FilmBed::from_heights(
        4,
        3,
        mm(CELL_MM),
        (Fix128::ZERO, Fix128::ZERO),
        &[Fix128::ZERO; 12],
        1,
    )
    .expect("bed");
    let mut cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed);
    cfg.evaporation = FilmConfig::rain_mm_per_hour(Fix128::from_int(360));
    let threshold = cfg.wet_threshold;
    let mut f = WaterFilm::new(cfg, bed).expect("film");
    let h0 = metres_to_quanta(mm(1));
    for k in 0..3 {
        for i in 0..4 {
            f.set_initial_depth(i, k, h0);
        }
    }
    // one shallower cell: it must dry first and never go below zero
    f.set_initial_depth(3, 2, h0 / 3);
    let dt = f.config().max_substep;
    let e = f.config().evaporation.to_f64();
    let q = QUANTUM_M;
    let mean = f.total() as f64 / 12.0;
    let t_gone = mean * q / e;
    let t_dry = (mean - threshold as f64) * q / e;
    let (mut gone_at, mut dry_at) = (None, None);
    for n in 1..200_000u64 {
        f.step_once(dt).expect("substep");
        assert!(
            f.depths().iter().all(|d| *d >= 0),
            "substep {n}: a depth below zero"
        );
        let t = n as f64 * dt.to_f64();
        if dry_at.is_none() && f.dry_ages().iter().all(|a| *a > 0) {
            dry_at = Some(t);
        }
        if f.total() == 0 {
            gone_at = Some(t);
            break;
        }
    }
    let step = dt.to_f64();
    let gone = gone_at.expect("gone");
    let dry = dry_at.expect("dry");
    assert!(
        (gone - t_gone).abs() <= step,
        "gone at {gone} s, closed form {t_gone} s"
    );
    assert!(
        (dry - t_dry).abs() <= step,
        "dry at {dry} s, closed form {t_dry} s"
    );
    assert_eq!(f.ledger().evaporated, f.ledger().initial);
}

/// A tilted plane `y = a·x + c` as an SDF (exact distance).
struct TiltedPlane {
    a: f32,
    c: f32,
}

impl SdfField for TiltedPlane {
    fn distance(&self, x: f32, y: f32, _z: f32) -> f32 {
        (y - self.a * x - self.c) / (1.0 + self.a * self.a).sqrt()
    }
    fn normal(&self, _x: f32, _y: f32, _z: f32) -> (f32, f32, f32) {
        let n = (1.0 + self.a * self.a).sqrt();
        (-self.a / n, 1.0 / n, 0.0)
    }
}

/// oracle: the bed from an SDF is the bed from the same surface as a height function: the
/// sampled heights agree to within the f32 resolution at that height (the bisection works in
/// f32), and both agree with the closed form `a·x + c` at the cell centres.
#[test]
fn an_sdf_bed_and_a_height_bed_agree() {
    let plane = TiltedPlane { a: -0.25, c: 0.02 };
    let cell = mm(CELL_MM);
    let o = (Fix128::ZERO, Fix128::ZERO);
    let from_sdf = FilmBed::from_sdf(16, 2, cell, o, 1, &plane, (-1.0, 1.0)).expect("sdf bed");
    let from_fn =
        FilmBed::from_height_fn(16, 2, cell, o, 1, |x, _| plane.a * x + plane.c).expect("fn bed");
    let mut compared = 0;
    for k in 0..2 {
        for i in 0..16 {
            let c = i + k * 16;
            let (x, _) = from_fn.centre(i, k);
            let exact = metres_to_quanta(Fix128::from_f64(-0.25 * x.to_f64() + 0.02));
            // one f32 step at |y| (and at the bisection bounds' scale, 1 m), in quanta, plus one
            let ulp = (f32::EPSILON as f64 * (1.0 / QUANTUM_M)).ceil() as i64 + 1;
            let (s, h) = (from_sdf.heights()[c], from_fn.heights()[c]);
            assert!(
                (s - h).abs() <= ulp,
                "cell {c}: sdf {s} vs fn {h} quanta (bound {ulp})"
            );
            assert!(
                (h - exact).abs() <= ulp,
                "cell {c}: fn {h} vs exact {exact} quanta"
            );
            compared += 1;
        }
    }
    assert_eq!(compared, 32);
    // a column with no surface between the bounds is refused
    assert_eq!(
        FilmBed::from_sdf(2, 1, cell, o, 1, &plane, (0.5, 1.0)).err(),
        Some(FilmBuildError::NoSurface)
    );
}

/// The substep count is `⌈h / Δt⌉`, `Δt = min(Δt_max, 3 ν l² / (8 g h_film³))`, whatever the water: dry, deep, flowing, raining
/// (a count read from the moving water changes `Δt` in phase with the motion).
#[test]
fn the_substep_count_depends_on_declared_inputs_only() {
    let mut f = busy_film(FilmScheme::DiffusionWave);
    // the substep from declared inputs: min(max_substep, 3 ν l² / (8 g h_film³))
    let dt_max = f.substep();
    let mut compared = 0;
    for _ in 0..200 {
        for h in [
            Fix128::from_ratio(1, 20),
            Fix128::from_ratio(1, 300),
            Fix128::from_ratio(7, 3),
        ] {
            let want = (h / dt_max).ceil().hi.max(1) as u32;
            assert_eq!(f.subcycles(h), Some(want), "h = {}", h.to_f64());
            compared += 1;
        }
        f.advance(Fix128::from_ratio(1, 20)).expect("advance");
    }
    assert_eq!(compared, 600);
}

/// A mixed scene: an uneven bed with a trough, scattered thin films (up to 0.78 mm, below the
/// deepest film), rain, evaporation and point deposits, stepped 400 times; returns the SHA-256
/// of the state bytes.
fn mixed_scene(edge: FilmEdge, rev: bool) -> String {
    let (nx, nz) = (23usize, 17usize);
    let h: Vec<Fix128> = (0..nx * nz)
        .map(|c| {
            let (i, k) = (c % nx, c / nx);
            mm(((i * 7 + k * 13) % 11) as i64 - 5)
                - if (5..9).contains(&k) && (3..19).contains(&i) {
                    mm(30)
                } else {
                    Fix128::ZERO
                }
        })
        .collect();
    let bed = FilmBed::from_heights(nx, nz, mm(10), (Fix128::ZERO, Fix128::ZERO), &h, 1).unwrap();
    let mut cfg = FilmConfig::water(FilmScheme::DiffusionWave, edge);
    cfg.rain = FilmConfig::rain_mm_per_hour(Fix128::from_int(200));
    cfg.evaporation = FilmConfig::rain_mm_per_hour(Fix128::from_int(70));
    // this scene pins bytes, not accuracy: its small pools on a bumpy bed may stand level
    // whatever flow they carry
    cfg.pool_level_tolerance = Fix128::ONE;
    let mut f = WaterFilm::new(cfg, bed).unwrap();
    f.set_reverse_faces(rev);
    for c in (0..nx * nz).step_by(5) {
        f.set_initial_depth(
            c % nx,
            c / nx,
            metres_to_quanta(Fix128::from_ratio(((c * 3) % 40) as i64, 50_000)),
        );
    }
    for n in 0..400 {
        if n % 9 == 0 {
            let (x, z) = f.bed().centre(n % nx, (n / 3) % nz);
            f.deposit(x, z, Fix128::from_ratio(1, 100_000_000));
        }
        f.advance(Fix128::from_ratio(1, 20)).unwrap();
    }
    let mut s = Vec::new();
    f.write_state(&mut s);
    Sha256::digest(&s)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// golden (determinism): the state of the mixed scene, closed and open, visited forwards and
/// backwards. Re-pinned when the step gained pools (faces deeper than the film levelled
/// exactly) and the derived substep, and the scene moved inside the model's range (thin
/// initial films, 200 mm/h), and again when pools joined only across steps within the join
/// step and deep spills over a step became out of range, and again when pools carrying
/// throughflow stepped at local substeps and free overfalls became weirs: the bytes moved,
/// every validation oracle passes. Re-pinned with version 2 of the state's format, whose first
/// four bytes are that number: with the 1 put back the earlier pins hold, so no depth moved.
#[test]
fn the_mixed_scene_digest_is_pinned() {
    const CLOSED: &str = "1e52a56d3d476fde70d7ebe341a50880d6ca4af8f5c9b6c8e685672a96804ca4";
    const OPEN: &str = "c891407e503a42317e353e1d4a7050825233e117f1ab3e82980ec13b87fdbd6d";
    for rev in [false, true] {
        assert_eq!(
            mixed_scene(FilmEdge::Closed, rev),
            CLOSED,
            "closed, reverse {rev}"
        );
        assert_eq!(
            mixed_scene(FilmEdge::Open, rev),
            OPEN,
            "open, reverse {rev}"
        );
    }
}

/// The integer square root is the floor of the square root at both ends of its range and
/// across perfect squares.
#[test]
fn the_integer_square_root_is_exact() {
    let mut compared = 0;
    for r in [
        0u128,
        1,
        2,
        3,
        1 << 20,
        (1 << 51) - 1,
        1 << 51,
        (1u128 << 64) - 1,
    ] {
        for n in [r * r, r * r + r, (r * r + 2 * r).max(r * r)] {
            assert_eq!(isqrt_u128(n), r, "√{n}");
            compared += 1;
        }
        if r > 0 {
            assert_eq!(isqrt_u128(r * r - 1), r - 1, "√({r}² − 1)");
        }
    }
    assert_eq!(isqrt_u128(u128::MAX), (1u128 << 64) - 1);
    assert!(compared >= 24);
    // every length of `n`, 200 roots each: the squares, the numbers before and after them, and
    // the last before the next square
    let (mut seed, mut spread) = (1u64, 0u32);
    for bits in 1..=64u32 {
        for _ in 0..200 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let r = u128::from((seed | 1 << 63) >> (64 - bits));
            for (n, root) in [
                (r * r - 1, r - 1),
                (r * r, r),
                (r * r + 1, r),
                (r * r + 2 * r, r),
            ] {
                assert_eq!(isqrt_u128(n), root, "√{n}");
                spread += 1;
            }
        }
    }
    assert_eq!(spread, 51_200);
}

/// The flux law's bounds: a face of [`MAX_FACE_DEPTH`] is accepted and one quantum more is
/// refused; at that depth with the largest surface difference the products saturate and the
/// transfer is exactly the `⌊h_f/4⌋` cap; a substep so short that `D_l` passes
/// [`MAX_LUBRICATION_DIVISOR`] is refused, and a film stepping it reports `OutOfRange` and
/// does not change.
#[test]
fn the_flux_law_holds_at_its_bounds() {
    let g = Fix128::from_ratio(980_665, 100_000);
    let nu = Fix128::from_ratio(1, 1_000_000);
    let k = FluxConstants::new(mm(CELL_MM), Fix128::from_ratio(1, 256), g, nu).expect("constants");
    let h = MAX_FACE_DEPTH as i64;
    // high side: bed 0, depth h; low side: a dry bed far below
    let t = simultaneous_transfer((0, h), (-(1i64 << 40), 0), k).expect("at the bound");
    assert_eq!(t, h / 4, "saturated products give the cap");
    assert_eq!(
        simultaneous_transfer((0, h + 1), (-(1i64 << 40), 0), k),
        None
    );
    // D_l = 3 ν l² 2⁹⁶ / (g Δt) passes 2⁹⁸ when 3 ν l² / (g Δt) > 4: l = 1 m, Δt = 2⁻²⁶ s
    let tiny = Fix128::from_raw(0, 1u64 << 38);
    assert_eq!(FluxConstants::new(Fix128::ONE, tiny, g, nu), None);
    let at =
        FluxConstants::new(Fix128::ONE, Fix128::from_ratio(1, 1_000_000), g, nu).expect("1 µs");
    assert!(at.lubrication <= MAX_LUBRICATION_DIVISOR);
    let bed = FilmBed::from_heights(
        2,
        1,
        Fix128::ONE,
        (Fix128::ZERO, Fix128::ZERO),
        &[Fix128::ZERO; 2],
        1,
    )
    .expect("bed");
    let mut cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed);
    cfg.max_substep = tiny;
    cfg.max_subcycles = 4;
    let mut f = WaterFilm::new(cfg, bed).expect("film");
    f.set_initial_depth(0, 0, metres_to_quanta(mm(10)));
    let before = state(&f);
    assert_eq!(f.advance(tiny), Err(ParticipantFault::OutOfRange));
    assert_eq!(state(&f), before);
}

/// oracle: critical outflow over a free edge. A single cell holding a film 0.9 mm deep
/// (thinner than the deepest film; a deeper spill over an edge is outside the model), open
/// on all four edges, empties
/// over them at the critical flux `q = h √(g h)` per unit width (the lubrication flux of a
/// fall the depth of the cell is far larger), so `dh/dt = −4 √g h^(3/2) / l` and
/// `h(t) = (h₀^(−1/2) + 2 √g t / l)^(−2)`. The step is explicit, so the depth follows the
/// closed form to a relative error of the order of one substep's change, `4 √(g h₀) Δt / l`
/// (the bound used), measured at the time the closed form reaches 0.7 mm.
#[test]
fn a_cell_drains_over_its_edges_at_the_critical_rate() {
    let bed = FilmBed::from_heights(
        1,
        1,
        mm(CELL_MM),
        (Fix128::ZERO, Fix128::ZERO),
        &[Fix128::ZERO],
        1,
    )
    .expect("bed");
    let mut cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Open);
    cfg.max_substep = Fix128::from_ratio(1, 4096);
    let mut f = WaterFilm::new(cfg, bed).expect("film");
    let h0 = 0.0009;
    f.set_initial_depth(0, 0, metres_to_quanta(Fix128::from_ratio(9, 10_000)));
    let (g, l) = (9.80665_f64, 0.01_f64);
    let sqrt_g = 3.131_557_121_916_5_f64; // √9.80665
    let h0_inv_sqrt = 33.333_333_333_333_336_f64; // 1/√0.0009
                                                  // the time the closed form reaches 0.7 mm (below 0.62 mm the lubrication flux of the
                                                  // fall becomes the smaller one and the drain is no longer critical)
    let h1_inv_sqrt = 37.796_447_300_922_72_f64; // 1/√0.0007
    let t_half = (h1_inv_sqrt - h0_inv_sqrt) * l / (2.0 * sqrt_g);
    let dt = f.config().max_substep.to_f64();
    let steps = (t_half / dt).round() as u64;
    for _ in 0..steps {
        f.step_once(f.config().max_substep).expect("substep");
    }
    let t = steps as f64 * dt;
    let s = h0_inv_sqrt + 2.0 * sqrt_g * t / l;
    let expected = 1.0 / (s * s);
    let got = f.depth_m(0, 0).to_f64();
    let bound = 4.0 * (g * h0).sqrt_approx() * dt / l;
    assert!(
        (got - expected).abs() / expected <= bound,
        "depth {got:.6e} m at {t:.5} s, closed form {expected:.6e} m, bound {bound:.3e}"
    );
    assert!(f.ledger().outflow > 0);
}

trait SqrtApprox {
    fn sqrt_approx(self) -> f64;
}
impl SqrtApprox for f64 {
    // Newton iterations: a bound only, no libm
    fn sqrt_approx(self) -> f64 {
        let mut x = self.max(1.0e-300);
        for _ in 0..60 {
            x = 0.5 * (x + self / x);
        }
        x
    }
}

/// The band is stepped, not levelled: water 3 mm deep flowing down a channel at slope
/// 1/1000 (Re ≈ 88, Fr ≈ 0.17: lubrication is the right closure) is deeper than the declared
/// deepest film of 1.5 mm, so its faces would pool; a level pool cannot carry the flow (it
/// needs a surface fall of about 1.2 mm along the 1.2 m channel, against 1 % of the 3 mm
/// depth), so its cells step on their own at local substeps and the surface keeps a gradient
/// to carry the flow: over the middle 20 cells it falls far more than the rest band of a
/// levelled pool (7 quanta per cell).
#[test]
fn a_flowing_channel_deeper_than_the_film_is_stepped_not_levelled() {
    let (nx, nz) = (60usize, 3usize);
    let cell = mm(20);
    let wall = Fix128::from_ratio(1, 10);
    let mut h = vec![wall; nx * nz];
    for i in 0..nx {
        h[i + nx] = -Fix128::from_ratio(1, 1000) * cell * Fix128::from_int(i as i64);
    }
    let bed =
        FilmBed::from_heights(nx, nz, cell, (Fix128::ZERO, Fix128::ZERO), &h, 1).expect("bed");
    let mut cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Open);
    cfg.film_depth_max = Fix128::from_ratio(15, 10_000);
    let mut f = WaterFilm::new(cfg, bed).expect("film");
    for i in 0..nx {
        f.set_initial_depth(i, 1, metres_to_quanta(mm(3)));
    }
    let q = Fix128::from_ratio(88, 1_000_000) * cell;
    let step = f.substep();
    let (x0, z0) = f.bed().centre(1, 1);
    let mut most = 0;
    for _ in 0..((10.0 / step.to_f64()) as usize) {
        f.deposit(x0, z0, q * step);
        f.advance(step).expect("advance");
        most = most.max(f.last_local_substeps());
    }
    assert!(most > 1, "the channel never took local substeps");
    let eta = |i: usize| f.bed().heights()[i + nx] + f.depths()[i + nx];
    let fall = quanta_to_metres(eta(20) - eta(40)).to_f64();
    // a levelled pool stands within its rest band (7 quanta per cell); the stepped channel
    // keeps a fall far above it (its uniform-flow depth is checked against the closed form in
    // flow_in_the_band_has_the_lubrication_depth)
    let rest = 7 * 20;
    println!(
        "flowing channel: surface fell {fall:.3e} m over 20 cells (rest band {:.1e} m), local substeps up to {most}",
        quanta_to_metres(rest).to_f64()
    );
    assert!(
        eta(20) - eta(40) > 100 * rest,
        "the channel stood level: fall {fall:.3e} m"
    );
}

/// A closed groove filling under 200 mm/h of rain (no water enters or leaves the domain, a
/// pool exchanges water only with its own bevels) is never refused and ends level: once the
/// rain stops, every wet groove cell stands within the rest band of the closed-form level.
#[test]
fn a_filling_groove_is_accepted_and_levels() {
    let bed = groove_bed(12, 3, 8, true);
    let mut cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed);
    cfg.rain = FilmConfig::rain_mm_per_hour(Fix128::from_int(200));
    let mut f = WaterFilm::new(cfg, bed.clone()).expect("film");
    let step = Fix128::from_ratio(1, 6);
    for n in 0..(6 * 120) {
        if f.advance(step).is_err() {
            panic!("refused at step {n}: band cells {:?}", f.last_band_cells());
        }
    }
    let mut dry_cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed);
    dry_cfg.rain = Fix128::ZERO;
    let mut g = WaterFilm::new(dry_cfg, bed).expect("film");
    for i in 0..12 {
        g.set_initial_depth(i, 0, f.depths()[i]);
    }
    settle(&mut g, 10_000_000);
    let beds = g.bed().heights().to_vec();
    // the level of the water below it (the films stalled above it are their own residue)
    let first = level_for(&beds, g.total());
    let below: Vec<usize> = (0..12).filter(|c| beds[*c] < first).collect();
    let pool_beds: Vec<i64> = below.iter().map(|c| beds[*c]).collect();
    let eta = level_for(&pool_beds, below.iter().map(|c| g.depths()[*c]).sum());
    // above the level only thin films remain, each stopped where its lubrication transfer
    // rounds to zero: on every face between two such cells h_f³ |Δη| < D_l with
    // D_l = 3 ν l² 2⁹⁶ / (g Δt) (the film rest set)
    let dt = g.config().max_substep.to_f64();
    let d_l = 3.0e-6 * 1.0e-4 / (QUANTUM_M * QUANTUM_M * QUANTUM_M) / (9.80665 * dt);
    let pool: Vec<usize> = (0..12).filter(|c| beds[*c] < eta).collect();
    assert!(pool.len() >= 6, "only {} cells below the level", pool.len());
    for &c in &pool {
        let off = (beds[c] + g.depths()[c] - eta).abs();
        assert!(
            off <= 7 * pool.len() as i64,
            "cell {c}: {off} quanta from the level"
        );
    }
    let mut films = 0;
    for c in 0..11 {
        let (a, b) = (c, c + 1);
        if beds[a] < eta || beds[b] < eta {
            continue;
        }
        let (ea, eb) = (beds[a] + g.depths()[a], beds[b] + g.depths()[b]);
        let hf = (ea.max(eb) - beds[a].max(beds[b])).max(0) as f64;
        let e = (ea - eb).abs() as f64;
        assert!(
            hf * hf * hf * e < d_l,
            "face {a}|{b}: film still moving at rest"
        );
        films += 1;
    }
    assert!(films >= 2, "compared {films} film faces");
}

/// oracle: steady flow along one straight stroke (floor 11.8 cm, 1 cm walls 3 cm deep,
/// slope 1/200, 1.9e-6 m³/s: depth ≈ 1 mm, Re ≈ 16, Fr ≈ 0.17, drawdown length h/S ≈ 0.2 m
/// against a 1.2 m channel). At the substep derived from the deepest film (1.5 mm) no face is
/// capped and the depth at the middle equals the lubrication closed form over the sampled
/// section, `Σ_columns g h_c³ S l / (3ν) = Q`, to the transfer rounding (flux error
/// `ε = 2⁻³² l / (q Δt)`, depth `ε/3`), at 2 cm and at 1 cm cells. The continuous section is
/// reported (the 2 cm grid samples the 11.8 cm floor as 10 cm).
#[test]
fn flow_along_a_stroke_has_the_lubrication_depth() {
    let (w, wall, depth, slope, q_total) = (0.118_f64, 0.01_f64, 0.03_f64, 0.005_f64, 1.9e-6_f64);
    for cm in [2i64, 1] {
        let l = cm as f64 / 100.0;
        let (nx, nz) = ((1.2 / l) as usize, (0.16 / l) as usize);
        let cell = Fix128::from_ratio(cm, 100);
        let bed = FilmBed::from_height_fn(
            nx,
            nz,
            cell,
            (Fix128::ZERO, Fix128::from_ratio(-8, 100)),
            1,
            move |x, z| {
                let (a, x) = (f64::from(z).abs(), f64::from(x));
                let cut = if x < 0.04 {
                    0.0
                } else if a <= w / 2.0 {
                    depth
                } else if a <= w / 2.0 + wall {
                    depth * (1.0 - (a - w / 2.0) / wall)
                } else {
                    0.0
                };
                (-(slope * x) - cut) as f32
            },
        )
        .expect("bed");
        let mut cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Open);
        // the deepest film 1.5 mm: the depth plus the feed's bump each step (0.26 mm at 1 cm)
        cfg.film_depth_max = Fix128::from_ratio(15, 10_000);
        let mut f = WaterFilm::new(cfg, bed).expect("film");
        let im = (0.6 / l) as usize;
        let beds: Vec<f64> = (0..nz)
            .map(|k| quanta_to_metres(f.bed().heights()[im + k * nx]).to_f64())
            .collect();
        let kc = nz / 2;
        let floor_bed = beds[kc];
        let carried = |hf: f64| -> f64 {
            beds.iter()
                .map(|b| {
                    let h = (hf - (b - floor_bed)).max(0.0);
                    9.80665 * h * h * h * slope / 3.0e-6 * l
                })
                .sum()
        };
        let (mut lo, mut hi) = (0.0, 0.01);
        for _ in 0..80 {
            let m = 0.5 * (lo + hi);
            if carried(m) < q_total {
                lo = m;
            } else {
                hi = m;
            }
        }
        let h_closed = 0.5 * (lo + hi);
        // start at the closed-form depth everywhere in the channel, then let it run
        for i in 0..nx {
            for k in 0..nz {
                let b = quanta_to_metres(f.bed().heights()[i + k * nx]).to_f64();
                let surface = floor_bed + h_closed - slope * (i as f64 - im as f64) * l;
                if surface > b {
                    f.set_initial_depth(i, k, metres_to_quanta(Fix128::from_f64(surface - b)));
                }
            }
        }
        let i0 = (0.06 / l) as usize;
        let floor_cells: Vec<usize> = (0..nz)
            .filter(|&k| f.bed().centre(i0, k).1.to_f64().abs() <= w / 2.0)
            .collect();
        let step = Fix128::from_ratio(1, 6);
        let per = Fix128::from_f64(q_total / floor_cells.len() as f64) * step;
        let mut capped = 0u64;
        for _ in 0..(6 * 40) {
            for &k in &floor_cells {
                let (x, z) = f.bed().centre(i0, k);
                f.deposit(x, z, per);
            }
            f.advance(step).expect("advance");
            capped += u64::from(f.last_cap_faces());
        }
        assert_eq!(capped, 0, "{cm} cm: lubrication faces were capped");
        assert!(
            f.last_pooled_cells().is_empty(),
            "{cm} cm: the stroke pooled"
        );
        let h = f.depth_m(im, kc).to_f64();
        let q_face = q_total / (floor_cells.len() as f64 * l);
        let eps = QUANTUM_M * l / (q_face * f.substep().to_f64());
        let rel = (h - h_closed) / h_closed;
        println!("{cm} cm: depth {h:.5e} m, sampled-section closed form {h_closed:.5e} m ({rel:+.2e}), bound {:.2e}, substep {:.2e} s", eps, f.substep().to_f64());
        assert!(
            rel.abs() <= eps,
            "{cm} cm: depth {h:.5e} vs {h_closed:.5e} ({rel:+.3e}, bound {eps:.2e})"
        );
    }
}

/// The sill scene: one row of 1 cm cells, closed: a left basin (10 cells, floor −30 mm), a
/// sill (bed −10 mm) and a right basin (10 cells, floor −15 mm).
fn sill_scene(rain_mm_h: i64) -> WaterFilm {
    let beds: Vec<Fix128> = (0..21)
        .map(|i| match i {
            0..=9 => mm(-30),
            10 => mm(-10),
            _ => mm(-15),
        })
        .collect();
    let bed = FilmBed::from_heights(21, 1, mm(CELL_MM), (Fix128::ZERO, Fix128::ZERO), &beds, 1)
        .expect("bed");
    let mut cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed);
    cfg.rain = FilmConfig::rain_mm_per_hour(Fix128::from_int(rain_mm_h));
    WaterFilm::new(cfg, bed).expect("film")
}

/// oracle: water standing 15 mm over the sill spills into the dry right basin as a free
/// overfall, runs over that basin's dry flat floor, and drowns the sill: all 21 cells come to
/// rest at one level, the one the volume fixes, to one quantum.
#[test]
fn a_spill_onto_a_dry_floor_finds_its_level() {
    let mut f = sill_scene(0);
    let level = metres_to_quanta(mm(5));
    for i in 0..=10 {
        f.set_initial_depth(i, 0, level - f.bed().heights()[i]);
    }
    let volume = f.total();
    f.advance(Fix128::from_int(10)).expect("a spill");
    assert_eq!(f.total(), volume);
    let beds = f.bed().heights().to_vec();
    let rest = level_for(&beds, volume);
    assert!(rest > beds[10], "the sill is dry");
    for (c, (b, d)) in beds.iter().zip(f.depths()).enumerate() {
        assert!((b + d - rest).abs() <= 1, "cell {c}: {} vs {rest}", b + d);
    }
}

/// oracle: two basins joined over a sill by rain (200 mm/h). The left basin starts 3.5 mm
/// below the sill, the right one dry, so the right basin is 3.5 mm deep (past the band where
/// a pool carrying inflow is refused) when the left one starts to spill.
/// (1) From then the left basin's rain crosses the sill as a film (its depth over the sill
/// stays below the deepest film), so the right basin reaches the sill when the rain on all
/// 21 cells has filled the rest of its 50 mm·cell deficit:
/// `t = x/r + (0.05 − 10x) / (21 r)` with `x` = 3.5 mm, later by at most the water the films
/// over the left basin and the sill hold (`11 h_film / (21 r)`).
/// (2) The two sides join into one pool only when the step across the sill is within the
/// join step, so at the join the left level moves by at most that step (besides the rain).
/// (3) After the join the surface is the level of the whole volume over all 21 beds.
#[test]
fn two_basins_join_over_a_sill_without_a_jump() {
    let mut f = sill_scene(200);
    let sill = f.bed().heights()[10];
    let x = metres_to_quanta(Fix128::from_ratio(35, 10_000));
    for i in 0..=9 {
        f.set_initial_depth(i, 0, sill - x - f.bed().heights()[i]);
    }
    let cfg = *f.config();
    let r = cfg.rain.to_f64();
    let dt = f.substep().to_f64();
    let rain_q = (r * dt / QUANTUM_M).ceil() as i64;
    let h_film = cfg.film_depth_max.to_f64();
    let xm = quanta_to_metres(x).to_f64();
    let t_fill = xm / r + (0.05 - 10.0 * xm) / (21.0 * r);
    let late = 11.0 * h_film / (21.0 * r);
    let surface = |f: &WaterFilm, c: usize| f.bed().heights()[c] + f.depths()[c];
    let (mut reached, mut joined) = (None, None);
    let mut n = 0u64;
    while joined.is_none() && n < 2_000_000 {
        let before = (surface(&f, 0), f.depths()[10], f.depths()[11]);
        f.step_once(f.substep()).expect("substep");
        n += 1;
        let t = n as f64 * dt;
        if reached.is_none() && surface(&f, 20) >= sill {
            reached = Some(t);
        }
        let pooled = f.last_pooled_cells();
        if [0usize, 9, 10, 11, 20].iter().all(|c| pooled.contains(c))
            && (surface(&f, 0) - surface(&f, 20)).abs() <= 1
        {
            let j = join_step(cfg.pool_join_step, before.1, before.2);
            let jump = (surface(&f, 0) - before.0).abs();
            assert!(
                jump <= j + rain_q,
                "join at t {t:.2} s: left level moved {jump} quanta, join step {j} + rain {rain_q}"
            );
            joined = Some(t);
            // (3) one level over all 21 beds
            let all: Vec<i64> = f.bed().heights().to_vec();
            let eta = level_for(&all, f.total());
            for c in 0..21 {
                let off = (surface(&f, c) - eta).abs();
                assert!(
                    off <= 1,
                    "cell {c}: {off} quanta from the level after the join"
                );
            }
            println!(
                "join at {t:.2} s: left level moved {jump} quanta (join step {j}, rain {rain_q})"
            );
        }
    }
    let reached = reached.expect("the right basin never reached the sill");
    assert!(joined.is_some(), "the basins never joined");
    assert!(
        reached >= t_fill - dt && reached <= t_fill + late + dt,
        "right basin at the sill at {reached:.3} s, closed form {t_fill:.3} s (+ at most {late:.3} s)"
    );
    println!("right basin at the sill at {reached:.3} s (closed form {t_fill:.3} s, + at most {late:.3} s)");
}

/// The join step, at its edges. Two deep cells side by side (beds 10 mm apart, depths 20 mm
/// and 30 mm, so the shallower side is 20 mm) whose surfaces differ by `s`: with the default
/// fraction (1 %) the join step is `⌊0.01 · 20 mm⌋` in quanta; at `s` equal to it the two
/// join and stand level, one quantum more leaves them two pools with a weir between them.
/// The scene allows one local substep: joined cells need none, that weir needs more, so the
/// advance is refused and names both cells. With the ceiling of the default configuration
/// the same weir runs. With the fraction 0 the step is the floor of 7 quanta.
#[test]
fn the_join_step_is_one_percent_of_the_shallower_side() {
    let run = |fraction: Fix128, s: i64, ceiling: Option<u32>| {
        let beds = [Fix128::ZERO, mm(-10)];
        let bed = FilmBed::from_heights(2, 1, mm(CELL_MM), (Fix128::ZERO, Fix128::ZERO), &beds, 1)
            .expect("bed");
        let mut cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed);
        cfg.pool_join_step = fraction;
        if let Some(n) = ceiling {
            cfg.max_local_substeps = n;
        }
        let mut f = WaterFilm::new(cfg, bed).expect("film");
        let d = metres_to_quanta(mm(20));
        f.set_initial_depth(0, 0, d);
        let (b0, b1) = (f.bed().heights()[0], f.bed().heights()[1]);
        f.set_initial_depth(1, 0, b0 + d + s - b1);
        let r = f.step_once(f.substep());
        let level = r.is_ok() && {
            let e: Vec<i64> = (0..2)
                .map(|c| f.bed().heights()[c] + f.depths()[c])
                .collect();
            (e[0] - e[1]).abs() <= 1 && f.last_pooled_cells() == [0, 1]
        };
        (r, level, f.last_band_cells().to_vec())
    };
    let j = metres_to_quanta(mm(20)) / 100;
    let mut compared = 0;
    for (fraction, step) in [(Fix128::from_ratio(1, 100), j), (Fix128::ZERO, 7)] {
        let (r, level, _) = run(fraction, step, Some(1));
        assert!(
            r.is_ok() && level,
            "step {step}: {r:?}, joined and level {level}"
        );
        let (r, _, band) = run(fraction, step + 1, Some(1));
        assert_eq!(r, Err(ParticipantFault::OutOfRange), "step {}", step + 1);
        assert_eq!(band, [0, 1], "step {}", step + 1);
        compared += 2;
    }
    assert_eq!(compared, 4);
    let (r, ..) = run(Fix128::from_ratio(1, 100), j + 1, None);
    assert!(r.is_ok(), "the weir under the default ceiling: {r:?}");
    // 8 quanta apart that weir asks for 6,279 local substeps, more than the default ceiling:
    // stages, which grow with the square root of that, take it
    let (r, ..) = run(Fix128::ZERO, 8, None);
    assert!(r.is_ok(), "a step of 8 quanta: {r:?}");
}

/// A row of cells between two dry rims 50 mm high (rows 0 and 2), open edges.
fn walled_row(nx: usize, l_mm: i64, beds: &[Fix128], cfg: FilmConfig) -> WaterFilm {
    let mut h = vec![mm(50); nx * 3];
    h[nx..2 * nx].copy_from_slice(beds);
    let bed =
        FilmBed::from_heights(nx, 3, mm(l_mm), (Fix128::ZERO, Fix128::ZERO), &h, 1).expect("bed");
    WaterFilm::new(cfg, bed).expect("film")
}

/// oracle: a free overfall. A basin (10 cells, floor −30 mm) behind a sill (bed −10 mm) at an
/// open edge, walled on its other sides, starts level at +5 mm (head `h₀` = 15 mm over the
/// sill). The sill spills over the edge as a broad-crested weir, `q = (2/3)^{3/2} √g h^{3/2}`
/// per unit width, so the head of the pool (area `11 l²`, the sill included) follows
/// `h(t) = (h₀^{-1/2} + (2/3)^{3/2} √g t / (22 l))⁻²`, to the explicit step's error
/// `(2/3)^{3/2} √(g h₀) Δt_local / (11 l)` (one local substep's relative change). Three
/// cases: the sill at the open edge with 1 cm cells at the film substep (one local substep),
/// and with 2 cm cells and a substep of 15 ms (the weir moves more than `|Δη|/8` per substep
/// and needs local substeps); and the sill over an interior drop into a sump 1 m deep.
#[test]
fn a_free_overfall_drains_at_the_weir_rate() {
    for (l_mm, max_substep, t_end, local_needed, sump) in [
        (CELL_MM, Fix128::from_ratio(1, 256), 0.125, false, false),
        (20, Fix128::from_ratio(1, 64), 0.5, true, false),
        (CELL_MM, Fix128::from_ratio(1, 256), 0.125, false, true),
    ] {
        let mut beds = vec![mm(50)];
        beds.extend(core::iter::repeat_n(mm(-30), 10));
        beds.push(mm(-10));
        if sump {
            beds.push(mm(-1000));
        }
        let nx = beds.len();
        let mut cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Open);
        cfg.max_substep = max_substep;
        let mut f = walled_row(nx, l_mm, &beds, cfg);
        let level = metres_to_quanta(mm(5));
        for i in 1..12 {
            f.set_initial_depth(i, 1, level - f.bed().heights()[nx + i]);
        }
        let sill = f.bed().heights()[nx + 11];
        let (g, l, h0) = (9.80665_f64, l_mm as f64 / 1000.0, 0.015_f64);
        let cw = (8.0_f64 / 27.0).sqrt();
        let dt = f.substep().to_f64();
        let n = (t_end / dt).round() as u64;
        let mut most = 0;
        for _ in 0..n {
            f.step_once(f.substep()).expect("substep");
            most = most.max(f.last_local_substeps());
        }
        let t = n as f64 * dt;
        let head = quanta_to_metres(f.bed().heights()[nx + 1] + f.depths()[nx + 1] - sill).to_f64();
        let s = 1.0 / h0.sqrt() + cw * g.sqrt() * t / (22.0 * l);
        let closed = 1.0 / (s * s);
        let bound = cw * (g * h0).sqrt() * dt / f64::from(most) / (11.0 * l);
        let rel = (head - closed) / closed;
        println!("overfall at {l_mm} mm (sump {sump}): head {head:.5e} m, closed form {closed:.5e} m ({rel:+.2e}, bound {bound:.2e}), local substeps up to {most}");
        assert_eq!(most > 1, local_needed, "{l_mm} mm: local substeps {most}");
        assert!(
            rel.abs() <= bound,
            "{l_mm} mm: head {head:.5e} vs {closed:.5e} ({rel:+.3e}, bound {bound:.2e})"
        );
        assert!(f.ledger().outflow > 0);
        assert_eq!(f.total(), f.ledger().expected());
    }
}

/// oracle: uniform flow inside the band. A channel at slope `S` (one walled row of 2 cm
/// cells), fed `q` per unit width at its head and spilling over an open edge at its foot,
/// starts at the lubrication depth `h = (3 ν q / (g S))^{1/3}`. The depth is deeper than the
/// film, so its faces step at local substeps; at its middle the depth stays at `h` to the
/// transfer rounding at the local substep, `ε = 2⁻³² l / (q Δt_local)` (depth `ε/3`), plus
/// `10⁻⁴` for the drawdown from the brink, read 3 to 4.5 backwater lengths `h/S` away.
#[test]
fn flow_in_the_band_has_the_lubrication_depth() {
    // the channel is long against the drawdown from the brink, which decays over h/S
    // (0.5 m and 3 m); the depth is read 1.5 m and 9 m from it
    for (s_num, s_den, h_um, nx, at) in [
        (1i64, 200i64, 2_500i64, 151usize, 75usize),
        (1, 1_000, 3_000, 601, 150),
    ] {
        let slope = s_num as f64 / s_den as f64;
        let mut beds = vec![mm(50)];
        beds.extend((1..nx).map(|i| -Fix128::from_ratio(s_num * 20 * i as i64, s_den * 1000)));
        let mut f = walled_row(
            nx,
            20,
            &beds,
            FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Open),
        );
        let h = h_um as f64 * 1e-6;
        let q = 9.80665 * h * h * h * slope / 3.0e-6;
        for i in 1..nx {
            f.set_initial_depth(i, 1, metres_to_quanta(Fix128::from_f64(h)));
        }
        // fed once per substep (a whole 1/6 s of feed at once would be a 2 mm surge at the
        // head)
        let step = f.substep();
        let (x0, z0) = f.bed().centre(1, 1);
        let mut most = 0;
        for _ in 0..((20.0 / step.to_f64()) as usize) {
            f.deposit(x0, z0, Fix128::from_f64(q * 0.02) * step);
            if f.advance(step).is_err() {
                let c = f.last_band_cells().to_vec();
                let d: Vec<f64> = c
                    .iter()
                    .map(|c| quanta_to_metres(f.depths()[*c]).to_f64() * 1e3)
                    .collect();
                panic!("S {slope}: refused, cells {c:?} depths mm {d:?}");
            }
            most = most.max(f.last_local_substeps());
        }
        let got = f.depth_m(at, 1).to_f64();
        let local = f.substep().to_f64() / f64::from(most);
        let eps = QUANTUM_M * 0.02 / (q * local) / 3.0 + 1.0e-4;
        let rel = (got - h) / h;
        println!("band channel S {slope}: depth {got:.6e} m vs {h:.6e} m ({rel:+.2e}, bound {eps:.2e}), local substeps up to {most}");
        assert!(most > 1, "S {slope}: no local substeps");
        assert!(
            rel.abs() <= eps,
            "S {slope}: depth {got:.6e} vs {h:.6e} ({rel:+.3e})"
        );
    }
}

/// oracle: a source inside a pool is inflow. A flat channel (40 cells of 1 cm, walled) fed
/// `q` per unit width at its head and spilling over an open edge at its foot carries a
/// lubrication gradient: `q = g h³ (dη/dx)/(3ν)`, so `h(x)⁴ = h_b⁴ + 12 ν q x / g` with `x`
/// from the brink. Its deeper part is a pool (steps between cells within the join step)
/// whose only inflow is the water deposited into it: counted as throughflow it is stepped on
/// its own and keeps the gradient, at 0.3 m and 0.4 m from the brink within 1 % of the
/// scheme's steady profile (which samples the gradient at the upstream face depth and lies
/// within 3 % of the closed form); not counted, it would be levelled flat.
#[test]
fn a_pool_fed_from_inside_keeps_its_gradient() {
    let nx = 42;
    let mut beds = vec![mm(50)];
    beds.extend(core::iter::repeat_n(Fix128::ZERO, nx - 1));
    let mut f = walled_row(
        nx,
        CELL_MM,
        &beds,
        FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Open),
    );
    let (q, g, nu, l) = (5.0e-6_f64, 9.80665_f64, 1.0e-6_f64, 0.01_f64);
    let profile = |x: f64| (12.0 * nu * q * x / g).sqrt().sqrt();
    for i in 1..nx {
        let x = (nx - i) as f64 * l - l / 2.0;
        f.set_initial_depth(i, 1, metres_to_quanta(Fix128::from_f64(profile(x))));
    }
    let step = Fix128::from_ratio(1, 6);
    let (x0, z0) = f.bed().centre(1, 1);
    let mut freed = 0;
    for _ in 0..(6 * 40) {
        f.deposit(x0, z0, Fix128::from_f64(q * l) * step);
        f.advance(step).expect("advance");
        freed = freed.max(f.last_local_substeps());
    }
    // the scheme's own steady profile: from the brink (the critical film, q = h √(g h)),
    // each face upstream carries q at its upstream depth, q = g h_up³ (h_up − h_dn) / (3 ν l);
    // it differs from the continuous closed form by the face sampling (reported)
    let brink = {
        let (mut lo, mut hi) = (0.0_f64, 0.01_f64);
        for _ in 0..200 {
            let m = 0.5 * (lo + hi);
            if m * m * m < q * q / g {
                lo = m;
            } else {
                hi = m;
            }
        }
        0.5 * (lo + hi)
    };
    let mut discrete = vec![brink];
    for _ in 0..nx {
        let dn = discrete[discrete.len() - 1];
        let (mut lo, mut hi) = (dn, dn + 0.01);
        for _ in 0..200 {
            let m = 0.5 * (lo + hi);
            if g * m * m * m * (m - dn) / (3.0 * nu * l) < q {
                lo = m;
            } else {
                hi = m;
            }
        }
        discrete.push(0.5 * (lo + hi));
    }
    let mut compared = 0;
    for x_cm in [30usize, 40] {
        let i = nx - x_cm;
        let x = x_cm as f64 * l - l / 2.0;
        let (got, want, scheme) = (f.depth_m(i, 1).to_f64(), profile(x), discrete[x_cm - 1]);
        let sampling = (scheme - want).abs() / want;
        let rel = (got - scheme) / scheme;
        println!("fed pool at {x:.3} m: depth {got:.5e} m, scheme's steady profile {scheme:.5e} m ({rel:+.2e}), closed form {want:.5e} m (sampling {sampling:.2e})");
        assert!(
            rel.abs() <= 0.01,
            "x {x}: depth {got:.5e} vs the steady profile {scheme:.5e} ({rel:+.3e})"
        );
        assert!(
            sampling <= 0.03,
            "x {x}: the steady profile is {sampling:.3e} from the closed form"
        );
        compared += 1;
    }
    assert_eq!(compared, 2);
    assert!(freed >= 1);
}

/// The site's letter: a groove 3 cm deep (12 × 3 cells of 1 cm) cut in flat ground (24 × 9),
/// closed, under 20 mm/h of rain for 120 s. The ground's runoff (five times the groove's own
/// rain) fills the groove through the band (a pool 1–5 mm deep carrying inflow), which is
/// stepped at local substeps: no advance is refused, the groove stands level, the volume
/// ledger holds, and the groove holds at least its own rain.
#[test]
fn a_letter_fills_from_its_runoff() {
    let (nx, nz) = (24, 9);
    let groove = |x: f32, z: f32| -> f32 {
        if (0.06..0.18).contains(&x) && (0.03..0.06).contains(&z) {
            -0.03
        } else {
            0.0
        }
    };
    let bed = FilmBed::from_height_fn(nx, nz, mm(CELL_MM), (Fix128::ZERO, Fix128::ZERO), 1, groove)
        .expect("bed");
    let mut cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed);
    cfg.rain = FilmConfig::rain_mm_per_hour(Fix128::from_int(20));
    let mut f = WaterFilm::new(cfg, bed).expect("film");
    let step = Fix128::from_ratio(1, 6);
    let mut most = 0;
    for n in 0..(6 * 120) {
        if f.advance(step).is_err() {
            panic!("refused at step {n}: cells {:?}", f.last_band_cells());
        }
        most = most.max(f.last_local_substeps());
        assert_eq!(f.total(), f.ledger().expected());
    }
    let cells: Vec<usize> = (0..nx * nz).filter(|c| f.bed().heights()[*c] < 0).collect();
    assert_eq!(cells.len(), 36);
    let s: Vec<i64> = cells
        .iter()
        .map(|c| f.bed().heights()[*c] + f.depths()[*c])
        .collect();
    let spread = s.iter().max().unwrap_or(&0) - s.iter().min().unwrap_or(&0);
    let held: i64 = cells.iter().map(|c| f.depths()[*c]).sum();
    // the groove carries its runoff Q (the ground's rain) to the far end at most: a
    // lubrication gradient across its length L = 12 cm, ΔH = 3 ν Q L² / (g h̄³ A)
    let r = cfg.rain.to_f64();
    let q_in = 180.0 * r * 1.0e-4;
    let h_bar = quanta_to_metres(held / 36).to_f64();
    let dh = 3.0e-6 * q_in * 0.12 * 0.12 / (9.80665 * h_bar * h_bar * h_bar * 36.0e-4);
    let bound = (dh / QUANTUM_M).ceil() as i64 + 7 * 12;
    assert!(
        spread <= bound,
        "groove spread {spread} quanta, gradient bound {bound}"
    );
    let rain_per_cell = f.ledger().rain / (nx * nz) as i64;
    assert!(
        held >= 36 * rain_per_cell,
        "the groove holds less than its own rain"
    );
    println!(
        "letter: groove {:.3} mm deep, spread {spread} quanta (bound {bound}), ground holds {:.3} mm·cell, local substeps up to {most}",
        quanta_to_metres(held / 36).to_f64() * 1e3,
        quanta_to_metres(f.total() - held).to_f64() * 1e3
    );
}

/// The scheme's steady profile on a flat row draining to a brink at its last cell: `q[j]` is
/// the flux (per unit width) across the face downstream of cell `j`; the brink cell carries
/// `q` over its edge at the critical film depth `(q²/g)^{1/3}`, and each face upstream at
/// its upstream depth, `q = g h_up³ (h_up − h_dn) / (3 ν l)` (bisection).
fn steady_row(q: &[f64], l: f64) -> Vec<f64> {
    let (g, nu) = (9.80665_f64, 1.0e-6_f64);
    let bisect = |f: &dyn Fn(f64) -> bool, lo: f64| {
        let (mut lo, mut hi) = (lo, lo + 0.01);
        for _ in 0..200 {
            let m = 0.5 * (lo + hi);
            if f(m) {
                lo = m;
            } else {
                hi = m;
            }
        }
        0.5 * (lo + hi)
    };
    let n = q.len();
    let mut h = vec![0.0; n];
    let qb = q[n - 1];
    h[n - 1] = bisect(&|m| m * m * m < qb * qb / g, 0.0);
    for j in (0..n - 1).rev() {
        let (dn, qj) = (h[j + 1], q[j]);
        h[j] = bisect(&|m| g * m * m * m * (m - dn) / (3.0 * nu * l) < qj, dn);
    }
    h
}

/// oracle: rain inside a pool is inflow. A flat channel 0.8 m long (one row of 1 cm cells,
/// closed at its head) drains over a drop into a deep sump at its foot, under 30 mm/h of
/// rain: the flux grows with the rain caught upstream, `q = r (L − x)` with `x` from the
/// brink and `L` = 0.8 m, so `h(x)⁴ = h_b⁴ + 12 ν r (L x − x²/2) / g`. Its deeper part (over 1 mm) is a pool whose only inflow is
/// the rain on it: counted as throughflow it steps on its own and keeps its gradient (within
/// 1 % of the scheme's steady profile at 0.6 m and 0.8 m from the brink, which lies within
/// 3 % of the closed form); not counted, it would be levelled flat.
#[test]
fn a_pool_fed_by_rain_keeps_its_gradient() {
    let n = 80;
    let mut beds = vec![Fix128::ZERO; n];
    beds.push(mm(-1000));
    let bed = FilmBed::from_heights(
        n + 1,
        1,
        mm(CELL_MM),
        (Fix128::ZERO, Fix128::ZERO),
        &beds,
        1,
    )
    .expect("bed");
    let mut cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed);
    cfg.rain = FilmConfig::rain_mm_per_hour(Fix128::from_int(30));
    let r = cfg.rain.to_f64();
    let mut f = WaterFilm::new(cfg, bed).expect("film");
    let l = 0.01_f64;
    let q: Vec<f64> = (0..n).map(|j| r * l * (j + 1) as f64).collect();
    let steady = steady_row(&q, l);
    for (j, h) in steady.iter().enumerate() {
        f.set_initial_depth(j, 0, metres_to_quanta(Fix128::from_f64(*h)));
    }
    let step = Fix128::from_ratio(1, 6);
    let mut most = 0;
    for _ in 0..(6 * 40) {
        f.advance(step).expect("advance");
        most = most.max(f.last_local_substeps());
    }
    let mut compared = 0;
    for x_cm in [60usize, 80] {
        let j = n - x_cm;
        let x = x_cm as f64 * l - l / 2.0;
        let want = (12.0e-6 * r * (0.8 * x - x * x / 2.0) / 9.80665)
            .sqrt()
            .sqrt();
        let got = f.depth_m(j, 0).to_f64();
        let scheme = steady[j];
        let sampling = (scheme - want).abs() / want;
        let rel = (got - scheme) / scheme;
        println!("rain-fed pool at {x:.3} m: depth {got:.5e} m, scheme's steady profile {scheme:.5e} m ({rel:+.2e}), closed form {want:.5e} m (sampling {sampling:.2e}), local substeps up to {most}");
        assert!(
            got > 1.0e-3,
            "x {x}: {got:.3e} m is not deeper than the film"
        );
        assert!(
            rel.abs() <= 0.01,
            "x {x}: depth {got:.5e} vs the steady profile {scheme:.5e} ({rel:+.3e})"
        );
        assert!(
            sampling <= 0.03,
            "x {x}: the steady profile is {sampling:.3e} from the closed form"
        );
        compared += 1;
    }
    assert_eq!(compared, 2);
}

/// oracle: a new bed keeps the water. Replacing the bed (every third cell 3 µm lower, the next
/// 2 µm higher: within the join step, so the pool stays a still pool) keeps every cell's
/// depth, so no water is made or lost: the total and the ledger are unchanged, and stepping
/// on the new bed keeps the ledger to the last quantum. (A bed change of millimetres under a
/// deep pool leaves its surface in steps, which then flow level.)
#[test]
fn a_new_bed_keeps_every_cells_water() {
    let mut f = busy_film(FilmScheme::DiffusionWave);
    for _ in 0..30 {
        f.advance(Fix128::from_ratio(1, 6)).expect("advance");
    }
    let (depths, total, ledger) = (f.depths().to_vec(), f.total(), f.ledger());
    let old = f.bed().clone();
    let heights: Vec<Fix128> = old
        .heights()
        .iter()
        .enumerate()
        .map(|(c, q)| {
            let m = quanta_to_metres(*q);
            match c % 3 {
                0 => m - Fix128::from_ratio(3, 1_000_000),
                1 => m + Fix128::from_ratio(2, 1_000_000),
                _ => m,
            }
        })
        .collect();
    let new = FilmBed::from_heights(
        old.nx(),
        old.nz(),
        old.cell(),
        (Fix128::ZERO, Fix128::ZERO),
        &heights,
        2,
    )
    .expect("bed");
    assert_ne!(new.heights(), old.heights());
    f.set_bed(new).expect("set_bed");
    assert_eq!(f.depths(), depths.as_slice());
    assert_eq!(f.total(), total);
    assert_eq!(f.ledger(), ledger);
    for _ in 0..30 {
        f.advance(Fix128::from_ratio(1, 6))
            .expect("advance on the new bed");
        assert_eq!(f.total(), f.ledger().expected());
    }
}

/// A face deeper than the flux law accepts (4 m) is refused before its depth is cubed: the
/// advance returns out of range and changes nothing.
#[test]
fn a_face_deeper_than_the_law_accepts_is_refused() {
    let bed = FilmBed::from_heights(
        2,
        1,
        mm(CELL_MM),
        (Fix128::ZERO, Fix128::ZERO),
        &[Fix128::ZERO; 2],
        1,
    )
    .expect("bed");
    let mut f = film(bed, FilmScheme::DiffusionWave, FilmEdge::Closed);
    assert!(f.set_initial_depth(0, 0, 1i64 << 44));
    let before = state(&f);
    assert_eq!(
        f.advance(Fix128::from_ratio(1, 256)),
        Err(ParticipantFault::OutOfRange)
    );
    assert_eq!(state(&f), before);
}

/// A pool deeper than the law accepts: two cells side by side, both 2⁴⁴ quanta (4 096 m)
/// deep and level, join as one still pool, so their face is levelled and never stepped by
/// the flux law. The depth limit still holds there (a pool's band sums `h̄³` in fixed point,
/// which wraps far above it): the advance is refused and changes nothing. Both cells at the
/// limit itself (the depth a face accepts) step.
#[test]
fn a_pool_deeper_than_the_law_accepts_is_refused() {
    let bed = FilmBed::from_heights(
        2,
        1,
        mm(CELL_MM),
        (Fix128::ZERO, Fix128::ZERO),
        &[Fix128::ZERO; 2],
        1,
    )
    .expect("bed");
    let mut f = film(bed, FilmScheme::DiffusionWave, FilmEdge::Closed);
    assert!(f.set_initial_depth(0, 0, 1i64 << 44));
    assert!(f.set_initial_depth(1, 0, 1i64 << 44));
    let before = state(&f);
    assert_eq!(
        f.advance(Fix128::from_ratio(1, 256)),
        Err(ParticipantFault::OutOfRange)
    );
    assert_eq!(state(&f), before);
    let at_limit = MAX_FACE_DEPTH as i64;
    let bed = f.bed().clone();
    let mut g = film(bed, FilmScheme::DiffusionWave, FilmEdge::Closed);
    assert!(g.set_initial_depth(0, 0, at_limit));
    assert!(g.set_initial_depth(1, 0, at_limit));
    assert!(g.advance(Fix128::from_ratio(1, 256)).is_ok());
}

/// A drowned sill: water 28 mm deep (surface −2 mm) beside a sill 20 mm higher than its bed
/// holding water whose surface (−8 mm) stands over the sill's crest. The water runs over the
/// submerged step until both surfaces are one, at the level the volume fixes: −5 mm over the
/// two beds of equal area. With one local substep allowed the step needs more: the advance is
/// refused, names both cells and changes nothing, and a later advance that is accepted clears
/// the report.
#[test]
fn a_drowned_sill_finds_its_level() {
    let beds = [mm(50), mm(-30), mm(-10), mm(50)];
    let scene = |max_local_substeps: u32| {
        let mut cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed);
        cfg.max_local_substeps = max_local_substeps;
        let mut f = walled_row(4, CELL_MM, &beds, cfg);
        let (b1, b2) = (f.bed().heights()[5], f.bed().heights()[6]);
        assert!(f.set_initial_depth(1, 1, metres_to_quanta(mm(-2)) - b1));
        assert!(f.set_initial_depth(2, 1, metres_to_quanta(mm(-8)) - b2));
        f
    };
    let mut f = scene(4096);
    let beds_q = [f.bed().heights()[5], f.bed().heights()[6]];
    let volume = f.total();
    f.advance(Fix128::from_ratio(1, 2)).expect("a drowned sill");
    assert_eq!(f.total(), volume);
    let level = level_for(&beds_q, volume);
    assert!((level - metres_to_quanta(mm(-5))).abs() <= 2, "{level}");
    for (c, b) in [5, 6].into_iter().zip(beds_q) {
        let eta = b + f.depths()[c];
        assert!((eta - level).abs() <= 1, "cell {c} at {eta}, level {level}");
    }

    let mut f = scene(1);
    let before = state(&f);
    assert_eq!(
        f.advance(Fix128::from_ratio(1, 20)),
        Err(ParticipantFault::OutOfRange)
    );
    assert!(
        f.last_band_cells().contains(&5) && f.last_band_cells().contains(&6),
        "band {:?}",
        f.last_band_cells()
    );
    assert_eq!(state(&f), before);
    f.set_initial_depth(1, 1, metres_to_quanta(mm(-11)) - beds_q[0]);
    f.set_initial_depth(2, 1, 0);
    f.advance(Fix128::from_ratio(1, 20))
        .expect("still water below the crest");
    assert!(
        f.last_band_cells().is_empty(),
        "stale report {:?}",
        f.last_band_cells()
    );
}

/// The flux per unit width (m²/s) over a step in the bed, written out from the closed forms:
/// with `h` and `h2` (m) the depths of the two surfaces over the crest, the broad-crested weir
/// `(2/3)^{3/2} √g h^{3/2}` up to `h2 = 2h/3`, `h2 √(2g (h − h2))` above, at most the
/// lubrication flux `g h³ (h − h2) / (3ν l)`.
fn step_flux(h: f64, h2: f64, l: f64) -> f64 {
    let g = 9.80665_f64;
    let weir = if h2 > 2.0 * h / 3.0 {
        h2 * (2.0 * g * (h - h2)).sqrt()
    } else {
        (8.0_f64 / 27.0).sqrt() * g.sqrt() * h * h.sqrt()
    };
    weir.min(g * h * h * h * (h - h2) / (3.0e-6 * l))
}

/// oracle: the flux over a step 30 mm high, for a head of 4 to 40 mm, the lower surface from
/// below the crest to level with the upper one, and cells of 1 cm to 1 m, against the closed
/// forms to the last quantum. It never exceeds the free weir, is 0 at equal levels, and
/// changes sign with the sides. At `h2 = 2h/3` and at `h2 = 0` one quantum to either side
/// changes it by no more than its own slope allows: there is no jump.
#[test]
fn a_step_in_the_bed_takes_the_free_and_the_submerged_weir() {
    let (g, nu) = (
        Fix128::from_ratio(980_665, 100_000),
        Fix128::from_ratio(1, 1_000_000),
    );
    let dt = Fix128::from_ratio(1, 100_000);
    let bed = metres_to_quanta(mm(-30));
    let (mut free, mut submerged, mut viscous) = (0, 0, 0);
    for l_mm in [10i64, 50, 100, 1000] {
        let l = l_mm as f64 / 1000.0;
        let k = FluxConstants::new(mm(l_mm), dt, g, nu).expect("constants");
        for h_mm in [4i64, 10, 40] {
            let h = metres_to_quanta(mm(h_mm));
            let metres = |q: i64| q as f64 * QUANTUM_M;
            let transfer = |h2: i64| {
                let t = weir_transfer((bed, h - bed), (0, h2), k).expect("in range");
                assert_eq!(weir_transfer((0, h2), (bed, h - bed), k), Some(-t));
                t
            };
            let open = weir_transfer((0, h), (bed, 0), k).expect("free");
            for part in 0..=48 {
                let h2 = h * part / 48;
                let t = transfer(h2);
                let want = step_flux(metres(h), metres(h2), l) * 1.0e-5 / l / QUANTUM_M;
                assert!(
                    (t as f64 - want).abs() <= 1.0 + 1.0e-8 * want,
                    "l {l_mm} mm, h {h_mm} mm, part {part}/48: {t} against {want}"
                );
                assert!(t <= open + 1, "above the free weir: {t} > {open}");
                let weir_only = step_flux(metres(h), metres(h2), 1.0e-9) * 1.0e-5 / l / QUANTUM_M;
                if want < 0.999 * weir_only {
                    viscous += 1;
                } else if 3 * part > 96 {
                    submerged += 1;
                } else {
                    free += 1;
                }
            }
            assert_eq!(transfer(h), 0, "level surfaces");
            // the slope of either branch is at most the flux over the depth, times 2 here
            let slope = 2.0 * open as f64 / h as f64;
            for at in [2 * h / 3, 0] {
                let (a, b) = (transfer(at + 1), transfer(at.max(1) - 1));
                assert!(
                    (a - b).abs() as f64 <= 2.0 + 2.0 * slope,
                    "l {l_mm} mm, h {h_mm} mm: a jump of {} at {at}",
                    a - b
                );
            }
        }
    }
    println!(
        "faces compared: {free} free, {submerged} submerged, {viscous} at the lubrication flux"
    );
    assert!(free > 0 && submerged > 0 && viscous > 0);
}

/// oracle: two basins of one 1 cm cell each, the right one's bed 30 mm above the left one's.
/// The surfaces stand `H` and `h2` over that crest, `H + h2 = 2S` = 20 mm for good. While
/// `h2 ≤ 2H/3` the free weir gives `dH/dt = −(2/3)^{3/2} √g H^{3/2} / l`, so
/// `H(t) = (H₀^{-1/2} + (2/3)^{3/2} √g t / (2l))⁻²`; after that `E = H − h2` follows
/// `dE/dt = −(2/l)(S − E/2) √(2gE)`, so `√E = √(2S) tanh(θ₀ − √(gS) (t − t₀) / l)`. From
/// 15 mm over 5 mm the change comes at `E₀ = 2S/5` and the run ends at `E` = 0.4 mm, before the
/// two sides join. An explicit step of first order is off by a multiple of its length: halving
/// it halves the error, and the two runs extrapolated to a step of 0 lie on the closed form.
#[test]
fn two_basins_level_over_a_submerged_step_in_the_closed_form_time() {
    let (g, l, s) = (9.80665_f64, 0.01_f64, 0.010_f64);
    let (h0, e_end) = (0.015_f64, 0.0004_f64);
    let c = (8.0_f64 / 27.0).sqrt() * g.sqrt() / (2.0 * l);
    let e_turn = 0.4 * s;
    let t_turn = (1.0 / (s + e_turn / 2.0).sqrt() - 1.0 / h0.sqrt()) / c;
    let atanh = |x: f64| 0.5 * ln64((1.0 + x) / (1.0 - x));
    let theta = atanh((e_turn / (2.0 * s)).sqrt());
    let rate = (g * s).sqrt() / l;
    let t_end = t_turn + (theta - atanh((e_end / (2.0 * s)).sqrt())) / rate;
    let closed = |t: f64| {
        if t < t_turn {
            let root = 1.0 / h0.sqrt() + c * t;
            2.0 * (1.0 / (root * root) - s)
        } else {
            let w = exp64(-2.0 * (theta - rate * (t - t_turn)));
            let y = (1.0 - w) / (1.0 + w);
            2.0 * s * y * y
        }
    };
    let run = |per_second: i64| {
        let beds = [mm(50), mm(-30), Fix128::ZERO, mm(50)];
        let cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed);
        let mut f = walled_row(4, CELL_MM, &beds, cfg);
        assert!(f.set_initial_depth(1, 1, metres_to_quanta(mm(45))));
        assert!(f.set_initial_depth(2, 1, metres_to_quanta(mm(5))));
        let volume = f.total();
        let steps = (t_end * per_second as f64) as usize / 8 * 8;
        let mut fall = Vec::new();
        for n in 1..=steps {
            f.step_once(Fix128::from_ratio(1, per_second))
                .expect("substep");
            assert!(f.last_pooled_cells().is_empty(), "joined at substep {n}");
            if n % (steps / 8) == 0 {
                let t = n as f64 / per_second as f64;
                let e = f.bed().heights()[5] + f.depths()[5] - f.depths()[6];
                fall.push((t, e as f64 * QUANTUM_M));
            }
        }
        assert_eq!(f.total(), volume);
        fall
    };
    let coarse = run(8192);
    let fine = run(16384);
    let (mut before, mut after) = (0, 0);
    for ((t, a), (u, b)) in coarse.into_iter().zip(fine) {
        // the two runs end their eighths within one coarse substep of each other
        let (ea, eb) = (a - closed(t), b - closed(u));
        let limit = 2.0 * eb - ea;
        println!("t {t:.5} s: E {b:.6e} m, closed form {:.6e} m, errors {ea:+.2e} and {eb:+.2e}, at a step of 0 {limit:+.2e}", closed(u));
        assert!(
            ea.abs() <= 0.02 * h0,
            "E {a} at {t} s, closed form {}",
            closed(t)
        );
        assert!(
            limit.abs() <= 0.1 * ea.abs() + 1.0e-7,
            "not first order at {t} s: {ea:+.3e}, {eb:+.3e}"
        );
        if t < t_turn {
            before += 1;
        } else {
            after += 1;
        }
    }
    assert!(before >= 2 && after >= 2, "{before} and {after}");
}

/// oracle: a smooth slope on 1 cm cells turns into a stair of steps where it falls by more
/// than the deepest film (1 mm) per cell. Uniform flow of `q` = 5·10⁻⁴ m²/s on 9 % is critical,
/// `h = (q²/g)^{1/3}`; on 11 % (`s` = 1.1 mm a cell) each step is a submerged weir,
/// `q = (h − s) √(2g s)`, so `h = s + q / √(2g s)`, half as deep again. The change of law is
/// part of the model's range, stated there; this pins its size. Read 17 cells above the open
/// foot, whose drawdown falls by `1 − 2s/(h − s)` = 0.35 a cell.
#[test]
fn a_slope_steeper_than_the_film_per_cell_is_a_stair_of_weirs() {
    let (g, q) = (9.80665_f64, 5.0e-4_f64);
    let mut depths = Vec::new();
    for tenths in [9i64, 11] {
        let s = tenths as f64 * 1.0e-4;
        let h = if tenths < 10 {
            exp64(ln64(q * q / g) / 3.0)
        } else {
            s + q / (2.0 * g * s).sqrt()
        };
        let nx = 30usize;
        let mut beds = vec![mm(50)];
        beds.extend((1..nx).map(|i| -Fix128::from_ratio(tenths * i as i64, 10_000)));
        let cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Open);
        let mut f = walled_row(nx, CELL_MM, &beds, cfg);
        for i in 1..nx {
            assert!(f.set_initial_depth(i, 1, metres_to_quanta(Fix128::from_f64(h))));
        }
        let step = f.substep();
        let (x0, z0) = f.bed().centre(1, 1);
        for _ in 0..((3.0 / step.to_f64()) as usize) {
            f.deposit(x0, z0, Fix128::from_f64(q * 0.01) * step);
            f.advance(step).expect("a stair");
        }
        assert_eq!(f.total(), f.ledger().expected());
        let got = f.depth_m(12, 1).to_f64();
        println!(
            "slope {tenths} %: depth {got:.6e} m, closed form {h:.6e} m ({:+.2e})",
            (got - h) / h
        );
        assert!(
            (got - h).abs() <= 1.0e-4 * h,
            "{tenths} %: {got} against {h}"
        );
        depths.push(got);
    }
    assert!(depths[1] > 1.5 * depths[0], "{depths:?}");
}

/// A deposit is a rate, not a burst: a flat pool 3 mm deep (19 cells of 1 cm, walled) fed
/// 5·10⁻⁶ m²/s at its head drains over a crest 0.6 mm below its surface into a sump. Its
/// throughflow is the smaller of what enters and what leaves, here the feed: carrying it needs
/// a fall of `ΔH = 3 ν q L / (g h̄³)` ≈ 11 µm, within its 1 % level tolerance (30 µm), so it
/// stays a still pool, levelled. While it drains faster than it is fed, counting each 1/6 s
/// deposit as inflow in every one of the advance's substeps (43 times its rate) would make
/// the throughflow the outflow over the crest, beyond the tolerance, and free the pool.
#[test]
fn a_gently_fed_pool_stays_level() {
    let nx = 22;
    let mut beds = vec![mm(50)];
    beds.extend(core::iter::repeat_n(Fix128::ZERO, nx - 3));
    // a crest 2.4 mm high before a drop into a sump: the pool drains over it towards the
    // film that carries the feed alone (about 0.2 mm deep)
    beds.push(Fix128::from_ratio(24, 10_000));
    beds.push(mm(-1000));
    let mut f = walled_row(
        nx,
        CELL_MM,
        &beds,
        FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed),
    );
    for i in 1..nx - 2 {
        f.set_initial_depth(i, 1, metres_to_quanta(mm(3)));
    }
    f.set_initial_depth(nx - 2, 1, metres_to_quanta(Fix128::from_ratio(6, 10_000)));
    let (q, l) = (5.0e-6_f64, 0.01_f64);
    let step = Fix128::from_ratio(1, 6);
    let (x0, z0) = f.bed().centre(1, 1);
    let mut levelled = 0;
    for _ in 0..30 {
        f.deposit(x0, z0, Fix128::from_f64(q * l) * step);
        f.advance(step).expect("advance");
        let interior = (3..nx - 3).map(|i| i + nx);
        if interior.clone().all(|c| f.last_pooled_cells().contains(&c)) {
            levelled += 1;
        }
    }
    assert_eq!(
        levelled,
        30,
        "the pool was freed in {} of 30 advances",
        30 - levelled
    );
}

/// The local substep count of a supercritical deep face, against its closed form. Two cells
/// on one floor, 5 mm and 4 mm deep (walled): the face is deeper than the film, its step
/// (1 mm) is above the join step, the lower side is submerged and the beds are level, so it
/// steps by the film flux, which here is the critical one (the lubrication flux of a 1 mm
/// step at 5 mm depth is far larger). It needs `⌈8 t_c / E⌉` local substeps for the critical
/// transfer `t_c = ⌊⌊√(H³)⌋ · N_c / 2⁶⁴⌋` never to meet the `⌊E/8⌋` cap (the count decides the
/// state's bits, so it is pinned here).
#[test]
fn a_supercritical_deep_face_takes_its_critical_count() {
    let beds = [mm(50), Fix128::ZERO, Fix128::ZERO, mm(50)];
    let mut f = walled_row(
        4,
        CELL_MM,
        &beds,
        FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed),
    );
    let (h, e) = (metres_to_quanta(mm(5)), metres_to_quanta(mm(1)));
    f.set_initial_depth(1, 1, h);
    f.set_initial_depth(2, 1, h - e);
    let k = FluxConstants::new(
        mm(CELL_MM),
        f.substep(),
        Fix128::from_ratio(980_665, 100_000),
        Fix128::from_ratio(1, 1_000_000),
    )
    .expect("constants");
    let h3 = u128::from(h.unsigned_abs()).pow(3);
    let critical = (isqrt_u128(h3) * k.critical) >> 64;
    let lubrication = h3 * u128::from(e.unsigned_abs()) / k.lubrication;
    assert!(critical < lubrication, "the face is not critical-bound");
    let want = (8 * critical).div_ceil(u128::from(e.unsigned_abs()));
    f.step_once(f.substep()).expect("substep");
    assert_eq!(u128::from(f.last_local_substeps()), want);
    assert!(want > 1, "the scene needs no local substeps");
}

/// Cells in `2³²`: a cell count that is 0 when only its low 32 bits are kept.
const FOUR_BILLION: i64 = 1 << 32;

/// oracle: a point lies in cell `⌊x / l⌋`, so water poured `2³²` cells past a cell is outside
/// the grid on every target, also where a `usize` has 32 bits and the low half of that count is
/// the cell itself. The grid is 3 × 2 cells of 0.5 m (exact in binary, so each point is the
/// centre of its cell). The far points are cell `(1, 1)` moved `±2³²` cells along x, along z
/// and along both, then the first cells past each side. None adds water: the whole state
/// (depths, ledger, water fed) keeps its bytes. The same pour on cell `(1, 1)` adds
/// `V / l² = 1 mm`, `⌊2³² / 1000⌋` quanta, to that cell alone.
#[test]
fn water_poured_four_billion_cells_away_is_outside() {
    let l = Fix128::from_ratio(1, 2);
    let (nx, nz) = (3usize, 2usize);
    let heights = vec![Fix128::ZERO; nx * nz];
    let bed =
        FilmBed::from_heights(nx, nz, l, (Fix128::ZERO, Fix128::ZERO), &heights, 1).expect("bed");
    let mut f = film(bed, FilmScheme::DiffusionWave, FilmEdge::Closed);
    let at = |i: i64| l * Fix128::from_int(i) + l.half();
    let volume = l * l * mm(1);
    let far = FOUR_BILLION;
    let outside = [
        (1 + far, 1),
        (1, 1 + far),
        (1 + far, 1 + far),
        (1 - far, 1),
        (1, 1 - far),
        (1 - far, 1 - far),
        (-1, 1),
        (1, -1),
        (3, 1),
        (1, 2),
    ];
    let before = state(&f);
    for (i, k) in outside {
        assert_eq!(
            f.deposit(at(i), at(k), volume),
            0,
            "cell ({i}, {k}) is outside"
        );
        assert_eq!(state(&f), before, "cell ({i}, {k}) changed the film");
    }
    let q = FOUR_BILLION / 1000;
    assert_eq!(f.deposit(at(1), at(1), volume), q);
    let want: Vec<i64> = (0..nx * nz)
        .map(|c| if c == 1 + nx { q } else { 0 })
        .collect();
    assert_eq!(f.depths(), want.as_slice());
    assert_eq!(f.ledger().deposits, q);
}

/// oracle: a grid of `2^(b/2) × 2^(b/2)` cells, `b` the bits of a `usize`, has `2^b` cells, a
/// count that wraps to 0. No list of heights has that length, so the empty list is refused as
/// a wrong length, and the beds built from a height function and from a distance field refuse
/// the grid before they ask for a height.
#[test]
fn a_grid_whose_cell_count_overflows_is_refused() {
    let side = 1usize << (usize::BITS / 2);
    let o = (Fix128::ZERO, Fix128::ZERO);
    for (nx, nz) in [(side, side), (2 * side, side), (usize::MAX, 2)] {
        assert_eq!(nx.checked_mul(nz), None, "{nx} x {nz} overflows");
        let plane = TiltedPlane { a: 0.0, c: 0.0 };
        assert_eq!(
            FilmBed::from_sdf(nx, nz, mm(10), o, 1, &plane, (-1.0, 1.0)),
            Err(FilmBuildError::BadGrid)
        );
        assert_eq!(
            FilmBed::from_heights(nx, nz, mm(10), o, &[], 1),
            Err(FilmBuildError::BadGrid)
        );
        assert_eq!(
            FilmBed::from_height_fn(nx, nz, mm(10), o, 1, |_, _| panic!(
                "a height was asked for"
            )),
            Err(FilmBuildError::BadGrid)
        );
    }
}

/// Water on level or gently falling ground, stepped by itself in `f64` with no pools: every
/// face carries `min(g h³ |Δη| / (3 ν l), h √(g h))` with `h` the higher surface over the
/// higher bed, all faces read from one state, `n` explicit steps over `t` seconds. It has no
/// cap, so `n` has to be large enough for its own result not to change. Closed grid.
struct Fine<'a> {
    bed: &'a [f64],
    nx: usize,
    l: f64,
    nu: f64,
}

impl Fine<'_> {
    fn run(&self, start: &[f64], t: f64, n: usize) -> Vec<f64> {
        let (g, b, nx) = (9.80665_f64, self.bed, self.nx);
        let mut faces = Vec::new();
        for c in 0..b.len() {
            if c % nx + 1 < nx {
                faces.push((c, c + 1));
            }
            if c + nx < b.len() {
                faces.push((c, c + nx));
            }
        }
        let per_step = t / n as f64 / self.l;
        let mut h = start.to_vec();
        let mut change = vec![0.0; h.len()];
        for _ in 0..n {
            change.fill(0.0);
            for &(a, z) in &faces {
                let (ea, ez) = (b[a] + h[a], b[z] + h[z]);
                let depth = (ea.max(ez) - b[a].max(b[z])).max(0.0);
                let cube = g * depth * depth * depth;
                let q = (cube * (ea - ez).abs() / (3.0 * self.nu * self.l)).min(cube.sqrt());
                let moved = if ea > ez { q * per_step } else { -q * per_step };
                change[a] -= moved;
                change[z] += moved;
            }
            for (h, d) in h.iter_mut().zip(&change) {
                *h += d;
            }
        }
        h
    }
}

/// Mean and largest difference between two rows of depths over some cells (m).
fn apart(a: &[f64], b: &[f64], over: core::ops::Range<usize>) -> (f64, f64) {
    let n = over.len() as f64;
    let (sum, most) = over
        .map(|c| (a[c] - b[c]).abs())
        .fold((0.0, 0.0_f64), |(sum, most), d| (sum + d, most.max(d)));
    (sum / n, most)
}

fn metres(f: &WaterFilm) -> Vec<f64> {
    f.depths().iter().map(|d| *d as f64 * QUANTUM_M).collect()
}

/// A film over the bed heights `bed` with the depths `h` (both in metres).
fn sheet(nx: usize, l_mm: i64, bed: &[f64], h: &[f64], cfg: FilmConfig) -> WaterFilm {
    let beds: Vec<Fix128> = bed.iter().map(|b| Fix128::from_f64(*b)).collect();
    let origin = (Fix128::ZERO, Fix128::ZERO);
    let bed = FilmBed::from_heights(nx, bed.len() / nx, mm(l_mm), origin, &beds, 1).expect("bed");
    let mut f = WaterFilm::new(cfg, bed).expect("film");
    for (c, h) in h.iter().enumerate() {
        f.set_initial_depth(c % nx, c / nx, metres_to_quanta(Fix128::from_f64(*h)));
    }
    f
}

/// Water on a closed grid whose pools join only across seven quanta, so that [`Fine`] is the
/// same law.
fn unpooled() -> FilmConfig {
    let mut cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed);
    cfg.pool_join_step = Fix128::ZERO;
    cfg
}

/// oracle: many short explicit steps, written out here. A mound 1 mm high on water 5 mm deep
/// (24x24 cells of 5 mm), in stages (the ceiling set below the local substeps asked for) and
/// in local substeps. Both are of first order in the substep: at a quarter of it the error of
/// the stages has to be under half of what it was; at the full substep it is under a
/// twentieth of what the water moved and at most twice that of the local substeps.
#[test]
fn stages_match_many_short_steps_in_two_dimensions() {
    let (n, l) = (24usize, 0.005);
    let bed = vec![0.0; n * n];
    let start: Vec<f64> = (0..n * n)
        .map(|c| {
            let (x, z) = ((c % n) as f64 - 9.0, (c / n) as f64 - 13.0);
            0.005 * (1.0 + 0.2 * exp64(-(x * x + z * z) / 40.0))
        })
        .collect();
    let at = |parts: i64, ceiling: u32| {
        let mut cfg = unpooled();
        cfg.max_local_substeps = ceiling;
        let mut f = sheet(n, 5, &bed, &start, cfg);
        let dt = f.substep().div_int(parts);
        for _ in 0..4 * parts {
            f.step_once(dt).expect("substep");
        }
        let work = f.last_deep_work();
        let all = u32::try_from(4 * parts).expect("count");
        let want = if ceiling < 4096 { (0, all) } else { (all, 0) };
        assert_eq!((work.local, work.staged), want, "{work:?}");
        (metres(&f), dt.to_f64() * (4 * parts) as f64)
    };
    let ((whole, t), (quarter, _), (local, _)) = (at(1, 64), at(4, 24), at(1, 4096));
    let fine = Fine {
        bed: &bed,
        nx: n,
        l,
        nu: 1.0e-6,
    };
    let want = fine.run(&start, t, 40_000);
    let own = apart(&fine.run(&start, t, 20_000), &want, 0..n * n);
    let moved = apart(&start, &want, 0..n * n).1;
    let [off, off_quarter, off_local] = [whole, quarter, local].map(|h| apart(&h, &want, 0..n * n));
    println!("mound: moved {moved:.3e} m, off {off:?} m, at a quarter {off_quarter:?} m, in local substeps {off_local:?} m, reference {own:?} m");
    assert!(
        own.0 < 0.01 * off_quarter.0,
        "the reference moves by {own:?}"
    );
    assert!(2.0 * off_quarter.0 < off.0, "not of first order");
    assert!(20.0 * off.1 < moved, "off by {} of {moved}", off.1);
    assert!(off.1 < 2.0 * off_local.1, "worse than local substeps");
}

/// oracle: many short explicit steps, written out here. Water 10 mm deep whose surface falls by
/// 20 quanta (5 nm) a cell: a stage moves less than a quantum across a face, a whole part some
/// tens. The end cells have to change as in the reference, to the one quantum a part may cut
/// off at a face and what a step of first order leaves.
#[test]
fn stages_carry_less_than_a_quantum() {
    let n = 24usize;
    let mut cfg = unpooled();
    cfg.max_local_substeps = 128;
    let start: Vec<f64> = (0..n)
        .map(|i| 0.010 + (11.5 - i as f64) * 20.0 * QUANTUM_M)
        .collect();
    let mut f = sheet(n, 10, &[0.0; 24], &start, cfg);
    let was = metres(&f);
    f.step_once(f.substep()).expect("substep");
    assert_eq!(f.last_deep_work().staged, 1, "no stages");
    let fine = Fine {
        bed: &[0.0; 24],
        nx: n,
        l: 0.010,
        nu: 1.0e-6,
    };
    let want = fine.run(&was, f.substep().to_f64(), 20_000);
    let (moved, off) = (
        apart(&was, &want, 0..n).1 / QUANTUM_M,
        apart(&metres(&f), &want, 0..n).1 / QUANTUM_M,
    );
    println!("a gentle slope: {moved:.1} quanta moved, {off:.1} off");
    assert!(moved > 40.0, "{moved} quanta moved");
    assert!(off < 9.0, "{off} quanta off of {moved}");
}

/// oracle: many short explicit steps, written out here. Liquid a hundred times as viscous as
/// water, 30 mm deep on a slope of 0.8 mm per cell of 1 mm, with a bump 3 mm high: its waves
/// cross `√(g h) Δt / l = 2.1` cells in the film's own substep, a quarter of one in each of the
/// eight parts. After three such substeps in stages every depth is within a twentieth of the
/// bump; a quarter of the substep, in local substeps, checks the reference.
#[test]
fn a_wave_faster_than_a_cell_a_substep_keeps_its_shape() {
    let (nx, h0) = (200usize, 0.03);
    let bed: Vec<f64> = (0..nx).map(|i| -0.0008 * i as f64).collect();
    let start: Vec<f64> = (0..nx)
        .map(|i| {
            let x = (i as f64 - 60.0) / 6.0;
            h0 * (1.0 + 0.1 * exp64(-x * x))
        })
        .collect();
    let mut cfg = unpooled();
    cfg.viscosity = Fix128::from_ratio(1, 10_000);
    let mut at = |parts: i64, ceiling: u32| {
        cfg.max_local_substeps = ceiling;
        let mut f = sheet(nx, 1, &bed, &start, cfg);
        let dt = f.substep().div_int(parts);
        for _ in 0..3 * parts {
            f.step_once(dt).expect("substep");
        }
        println!(
            "wave: asked for {}, {:?}",
            f.last_local_substeps(),
            f.last_deep_work()
        );
        let w = f.last_deep_work();
        assert_eq!((w.local > 0, w.staged > 0), (parts == 4, parts == 1));
        let cells = (9.80665 * h0).sqrt() * dt.to_f64() / 0.001;
        (f, cells, dt.to_f64() * (3 * parts) as f64)
    };
    let ((whole, cells, t), (quarter, cells_quarter, _)) = (at(1, 1400), at(4, 1 << 16));
    assert!(
        cells > 2.0 && cells_quarter < 0.6,
        "{cells}, {cells_quarter}"
    );
    let fine = Fine {
        bed: &bed,
        nx,
        l: 0.001,
        nu: 1.0e-4,
    };
    // away from the two walls
    let want = fine.run(&start, t, 262_144);
    let own = apart(&fine.run(&start, t, 131_072), &want, 25..150);
    let off = apart(&metres(&whole), &want, 25..150);
    let off_quarter = apart(&metres(&quarter), &want, 25..150);
    println!("wave: off {off:?} m, at a quarter {off_quarter:?} m, reference {own:?} m");
    assert!(
        own.1 < 0.01 * off_quarter.1,
        "the reference moves by {own:?}"
    );
    assert!(off_quarter.1 < 0.000_01, "local substeps");
    assert!(off.1 < 0.000_15, "stages");
}

/// Stages take no wave across more than eight cells in a substep: a liquid ten thousand times
/// as viscous as water on cells of 1 mm, its surface tilted, runs 0.40 m deep (7.7 cells) and
/// is refused by name, unchanged, 0.45 m deep (8.2 cells). Both ask for more local substeps
/// than the ceiling, and their stages would stay under it: the waves alone refuse.
#[test]
fn a_wave_past_eight_cells_a_substep_is_refused() {
    let run = |deep: f64| {
        let mut cfg = unpooled();
        cfg.viscosity = Fix128::from_ratio(1, 100);
        let start: Vec<f64> = (0..12).map(|i| deep - 1.0e-6 * f64::from(i)).collect();
        let mut f = sheet(12, 1, &[0.0; 12], &start, cfg);
        let cells = (9.80665 * deep).sqrt() * f.substep().to_f64() / 0.001;
        let before = state(&f);
        let r = f.advance(f.substep());
        (r.is_ok(), cells, state(&f) == before, f)
    };
    let (ok, cells, _, f) = run(0.40);
    assert!(ok && cells < 8.0, "{cells} cells");
    assert_eq!(f.last_deep_work().staged, 1);
    let (ok, cells, same, f) = run(0.45);
    assert!(!ok && cells > 8.0 && same, "{cells} cells");
    assert_eq!(f.last_band_cells().len(), 12);
    let work = f.last_deep_work();
    assert_eq!(
        (work.passes, work.faces, work.work),
        (0, 0, 120),
        "12 cells once"
    );
    let why = f.last_refusal().expect("a report");
    assert_eq!(why.cause, FilmRefusalCause::FastWave);
}

/// 24x24 cells of `l_mm`, 10 mm deep, every other one higher and lower by `amplitude`.
fn board(l_mm: i64, amplitude: f64, ceiling: u32) -> WaterFilm {
    let n = 24;
    let start: Vec<f64> = (0..n * n)
        .map(|c| {
            if (c % n + c / n) % 2 == 0 {
                0.01 + amplitude
            } else {
                0.01 - amplitude
            }
        })
        .collect();
    let mut cfg = unpooled();
    cfg.max_local_substeps = ceiling;
    sheet(n, l_mm, &vec![0.0; n * n], &start, cfg)
}

/// A checkerboard of 10 mm ± 0.03 mm is the stiffest pattern of the grid. In stages the
/// potential falls at every substep until the water is level to a quantum. The flux over the
/// surface step, which the critical flux holds down, would size them too small; the
/// lubrication flux alone does.
#[test]
fn a_checkerboard_dies_out() {
    let mut f = board(10, 0.000_03, 120);
    let (mut staged, mut fell) = (0, 0);
    for step in 0..8 {
        let before = potential(&f);
        f.advance(f.substep()).expect("substep");
        let after = potential(&f);
        assert!(
            after < before || (f.last_moved(), after) == (0, before),
            "substep {step}: the potential went from {before} to {after}"
        );
        fell += u32::from(after < before);
        staged += f.last_deep_work().staged;
    }
    let spread = f.depths().iter().max().unwrap() - f.depths().iter().min().unwrap();
    assert!(spread <= 1, "still {spread} quanta apart");
    assert!(staged >= 1, "no stages");
    assert!(fell >= 1, "the potential fell {fell} times");
}

/// The ways through a substep with deep faces, each named by its counters: as many local
/// substeps as are asked for up to the ceiling, stages once they are over it,
/// and the two refusals where the stages pass the ceiling too, which change nothing. Worked
/// out by hand: the checkerboard's flux is critical, `√g h^{3/2} Δt / l` over a step of
/// 0.06 mm, eight times which is 160.4 local substeps; with `8 h³ / D_l = 10.03³` each eighth
/// needs `s (s + 1) ≥ 1.5 · 1009 / 8 = 189`, so 15 stages. At least 15 and seven times 3 are
/// needed: 35 passes are refused before the first, 36 after two parts, 119 after seven.
#[test]
fn the_ceiling_selects_the_method() {
    let mut run = 0;
    for (ceiling, want) in [
        (4096, Ok([161, 1, 0])),
        (161, Ok([161, 1, 0])),
        (160, Ok([120, 0, 1])),
        (120, Ok([120, 0, 1])),
        (119, Err((105, 120))),
        (36, Err((30, 45))),
        (35, Err((0, 36))),
        (1, Err((0, 36))),
    ] {
        let mut f = board(10, 0.000_03, ceiling);
        let before = state(&f);
        let got = f.advance(f.substep());
        let w = f.last_deep_work();
        assert_eq!(w.passes, u64::from(w.most_passes), "one substep");
        // all 2 · 24 · 23 faces between the 576 cells are deep: a pass counts 20 a face and 1 a
        // cell, the substep 10 a cell
        let work = w.passes * (20 * 1104 + 576) + 10 * 576;
        assert_eq!(w.work, work, "ceiling {ceiling}");
        match want {
            Ok(want) => {
                assert_eq!(got, Ok(1), "ceiling {ceiling}");
                assert_eq!(
                    [w.most_passes, w.local, w.staged],
                    want,
                    "ceiling {ceiling}"
                );
                assert_eq!(f.last_local_substeps(), 161);
                assert!(f.last_band_cells().is_empty());
            }
            Err((spent, least)) => {
                let why = f.last_refusal().expect("a report");
                assert_eq!(
                    why.cause,
                    FilmRefusalCause::Passes(least),
                    "ceiling {ceiling}"
                );
                let refused = Err(ParticipantFault::OutOfRange);
                assert_eq!(got, refused, "ceiling {ceiling}");
                assert_eq!(state(&f), before, "ceiling {ceiling}");
                assert_eq!(
                    [w.most_passes, w.local, w.staged],
                    [spent, 0, 0],
                    "ceiling {ceiling}"
                );
                assert_eq!(f.last_band_cells().len(), 24 * 24);
            }
        }
        run += 1;
    }
    assert_eq!(run, 8);
    // the ceiling belongs to the film: a payload of the other method is refused
    let (local, staged) = (board(10, 0.000_03, 161), board(10, 0.000_03, 160));
    assert_eq!(
        local.check_state(&state(&staged)),
        Err(StateError::InvalidValue)
    );
    // the report is of the last advance only
    let mut f = board(10, 0.0, 4096);
    f.advance(f.substep()).expect("level water");
    let idle = f.last_deep_work();
    assert_eq!((idle.passes, idle.faces, idle.work), (0, 0, 10 * 576));
}

/// The limit on the work on deep faces is met exactly: with the counts of the test above, 161
/// local substeps or 120 stages over 1104 faces, the substep is taken at that limit and refused
/// one under it, named and unchanged. The bits are those of the film without a limit.
#[test]
fn the_work_on_deep_faces_has_a_limit() {
    let faces = 2 * 24 * 23;
    let mut run = 0;
    for (ceiling, passes) in [(161, 161), (160, 120)] {
        let work = passes * (20 * faces + 576) + 10 * 576;
        let mut free = board(10, 0.000_03, ceiling);
        free.advance(free.substep()).expect("no limit");
        let mut at = board(10, 0.000_03, ceiling).with_work_limit(work);
        at.advance(at.substep()).expect("at the limit");
        assert_eq!(at.last_deep_work().work, work);
        assert_eq!(state(&at), state(&free));
        let mut under = board(10, 0.000_03, ceiling).with_work_limit(work - 1);
        let before = state(&under);
        assert_eq!(
            under.advance(under.substep()),
            Err(ParticipantFault::OutOfRange)
        );
        let why = under.last_refusal().expect("a report");
        assert_eq!(why.cause, FilmRefusalCause::Work(work));
        assert_eq!(state(&under), before);
        run += 1;
    }
    assert_eq!(run, 2);
}

/// In a world the limit is on a whole step: eight substeps together take the sum of what each
/// takes when it is a step of its own, that sum passes at the limit and is refused one under
/// it, and the next step starts from nothing again.
#[test]
fn the_limit_on_deep_work_is_per_step_of_the_world() {
    let world = |f: WaterFilm, substeps: usize| {
        let mut w = PhysicsWorld::new(PhysicsConfig {
            substeps,
            ..PhysicsConfig::default()
        });
        w.add_participant_typed(f).expect("registered");
        w
    };
    let last = |w: &mut PhysicsWorld| {
        w.with_participant_mut::<WaterFilm, _>(0, |f| (f.last_deep_work(), f.depths().to_vec()))
            .expect("the film")
    };
    // a square of 8 x 8 cells 20 mm deep on a dry floor, still running down in step two: at its
    // critical speed, 0.44 m/s, the edge has come less than a cell in the first
    let film = || {
        let start: Vec<f64> = (0..24 * 24)
            .map(|c| {
                let mid = |i: usize| (8..16).contains(&i);
                if mid(c % 24) && mid(c / 24) {
                    0.02
                } else {
                    0.0
                }
            })
            .collect();
        let mut cfg = unpooled();
        cfg.max_local_substeps = 256;
        sheet(24, 10, &[0.0; 24 * 24], &start, cfg)
    };
    let (step, part) = (Fix128::from_ratio(1, 60), Fix128::from_ratio(1, 480));
    let mut one = world(film(), 1);
    let mut sums = Vec::new();
    for _ in 0..2 {
        let mut sum = 0;
        for _ in 0..8 {
            one.step(part).expect("no limit");
            let w = last(&mut one).0;
            assert!(w.passes > 0, "no deep water in a substep");
            sum += w.work;
        }
        sums.push(sum);
    }
    let (first, second) = (sums[0], sums[1]);
    assert!(second > first, "{sums:?}");
    let mut at = world(film().with_work_limit(second), 8);
    at.step(step).expect("at the limit");
    at.step(step).expect("the next step counts from nothing");
    assert_eq!(last(&mut at).1, last(&mut one).1);
    let mut under = world(film().with_work_limit(second - 1), 8);
    under.step(step).expect("the first step takes less");
    let err = under.step(step).expect_err("one under");
    assert!(matches!(
        err,
        StepError::FaultRaised(WorldFault::Participant {
            fault: ParticipantFault::OutOfRange,
            ..
        })
    ));
}

/// A column 40 mm high on a dry floor and, behind a wall, two cells 30 mm deep whose surfaces
/// are 1000 quanta apart. The calm cells ask for 8 H³ / D = 23,500 local substeps, so the
/// substep goes in stages. The column is the deepest face at first and asks for 103 stages in
/// an eighth; it runs down at once, and what is left is the count of the calm cells, 67. Eight
/// times the first count would pass the ceiling, the counts of the eighths themselves do not.
/// oracle: the counts are written out here from 12 H³ / D ≤ s (s + 1) for an eighth.
#[test]
fn each_eighth_counts_its_own_stages() {
    let n = 7usize;
    let count = |mm: f64| {
        let least = 1.5 * mm * mm * mm * (1000.0 / 300.0 / 3.824) / 8.0;
        (3u32..)
            .step_by(2)
            .find(|s| f64::from(s * (s + 1)) >= least)
            .expect("a count")
    };
    let (first, calm) = (count(40.0), count(30.0));
    let wall: Vec<f64> = (0..n * n)
        .map(|c| if c % n == 5 { 0.1 } else { 0.0 })
        .collect();
    let mut h = vec![0.0; n * n];
    h[2 * n + 2] = 0.040;
    for k in 0..n {
        h[k * n + 6] = if k < 2 { 0.030 } else { 0.0 };
    }
    // the calm cells are shut in by a wall below them
    let mut bed = wall;
    bed[2 * n + 6] = 0.1;
    let mut cfg = unpooled();
    let ceiling = 8 * first - 40;
    cfg.max_local_substeps = ceiling;
    let mut f = sheet(n, 10, &bed, &h, cfg);
    f.set_initial_depth(6, 0, f.depths()[6] + 1000);
    let water: i64 = f.depths().iter().sum();
    f.advance(Fix128::from_ratio(1, 300))
        .expect("the ceiling holds the falling counts");
    let w = f.last_deep_work();
    println!(
        "a column: first count {first}, calm count {calm}, {} passes under {ceiling}, {} local substeps asked for",
        w.passes,
        f.last_local_substeps()
    );
    assert_eq!((w.local, w.staged), (0, 1));
    assert!(f.last_local_substeps() > ceiling);
    assert!(w.passes >= u64::from(first + 7 * calm) && w.passes < u64::from(ceiling));
    assert_eq!(f.depths().iter().sum::<i64>(), water);
    let left = f.depths()[2 * n + 2];
    assert!(left < metres_to_quanta(mm(30)), "the column stands: {left}");
}

struct Taken {
    counts: [u32; 3],
    deepest: i64,
    asked: u32,
    most: u32,
}

/// Run a scene; the water is counted here, apart from the film's ledger: what stood at the
/// start, what was poured (as [`WaterFilm::deposit`] reports it) and rained, less what left.
fn take(name: &str, f: WaterFilm, pour: Option<(usize, usize, i64)>, frames: i64) -> Taken {
    take_in(name, f, pour, frames, 8)
}

/// The same with `advances` a frame of 1/60 s, the pour given at the start of each.
fn take_in(
    name: &str,
    mut f: WaterFilm,
    pour: Option<(usize, usize, i64)>,
    frames: i64,
    advances: i64,
) -> Taken {
    let cells = i64::try_from(f.depths().len()).expect("cells");
    let rate = f.config().rain;
    let mut given: i64 = f.depths().iter().sum();
    let mut taken = Taken {
        counts: [0; 3],
        deepest: 0,
        asked: 0,
        most: 0,
    };
    let half = f.bed().cell().half();
    for step in 0..frames * advances {
        if let Some((i, k, ml)) = pour {
            let centre = |c: usize| half * Fix128::from_int(2 * c as i64 + 1);
            let poured = Fix128::from_ratio(ml, 60_000_000 * advances);
            given += f.deposit(centre(i), centre(k), poured);
        }
        f.advance(Fix128::from_ratio(1, 60 * advances))
            .unwrap_or_else(|e| {
                panic!(
                    "{name}, advance {step}: {e:?}, asked {} substeps, {:?}",
                    f.last_local_substeps(),
                    f.last_deep_work()
                )
            });
        let w = f.last_deep_work();
        for (sum, n) in taken.counts.iter_mut().zip([w.local, w.staged, w.holes]) {
            *sum += n;
        }
        taken.asked = taken.asked.max(f.last_local_substeps());
        taken.most = taken.most.max(w.most_passes);
        taken.deepest = taken.deepest.max(w.deepest_hole);
    }
    let rained = f.ledger().rain;
    let want = rate.to_f64() * frames as f64 / 60.0 / QUANTUM_M * cells as f64;
    assert!(
        (rained as f64 - want).abs() <= cells as f64,
        "{name}: rained {rained} quanta, {want} expected"
    );
    let held: i64 = f.depths().iter().sum();
    assert_eq!(held + f.ledger().outflow, given + rained, "{name}: volume");
    let ([local, staged, holes], deepest) = (taken.counts, taken.deepest);
    println!("{name}: local {local}, staged {staged}, holes {holes} (deepest {deepest} quanta); most passes {}, asked for {}", taken.most, taken.asked);
    taken
}

/// oracle: many short steps. A basin 20 mm deep empties through an outlet two cells wide at
/// the level of its floor into a catch 0.2 m lower, for 1.5 s. The basin is a still pool, the
/// water before the outlet deep flow, the outlet a weir. Under a ceiling of 260 more than half
/// of the substeps are taken in stages; what is left in the basin and its depths then agree
/// with a sixteenth of the substep as well as they do in local substeps alone, to a tenth.
#[test]
fn a_basin_empties_through_its_outlet_as_with_short_steps() {
    let (nx, nz) = (34usize, 24usize);
    let at = |c: usize| {
        let (i, k) = (c % nx, c / nx);
        let wall = i == 0 || i == 24 || k == 0 || k == nz - 1;
        match (i > 24, wall && !(i == 24 && (11..13).contains(&k))) {
            (true, _) => (-0.2, 0.0),
            (_, true) => (0.03, 0.0),
            _ => (0.0, if i < 24 { 0.02 } else { 0.0 }),
        }
    };
    let (bed, h): (Vec<f64>, Vec<f64>) = (0..nx * nz).map(at).unzip();
    let run = |parts: i64, ceiling: u32| {
        let mut cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed);
        cfg.max_local_substeps = ceiling;
        let mut f = sheet(nx, 10, &bed, &h, cfg);
        let (mut staged, mut pooled) = (0, 0);
        for _ in 0..384 * parts {
            f.advance(Fix128::from_ratio(1, 256 * parts)).expect("step");
            let n = f.last_deep_work().staged;
            staged += n;
            pooled += u32::from(n > 0 && f.last_pooled_cells().len() > 100);
        }
        let d = metres(&f);
        let inside = |c: &usize| c % nx < 24;
        let left: f64 = (0..nx * nz).filter(inside).map(|c| d[c]).sum::<f64>() * 1.0e-4;
        let depths: Vec<f64> = (0..nx * nz).filter(inside).map(|c| d[c]).collect();
        (left, depths, staged, pooled)
    };
    let (stages, local, fine) = (run(1, 260), run(1, 4096), run(16, 4096));
    let start = h.iter().sum::<f64>() * 1.0e-4;
    let gone = start - fine.0;
    let (off, off_local) = ((stages.0 - fine.0).abs(), (local.0 - fine.0).abs());
    let (d, dl) = (
        apart(&stages.1, &fine.1, 0..fine.1.len()),
        apart(&local.1, &fine.1, 0..fine.1.len()),
    );
    println!(
        "basin: {start:.4e} m3, {gone:.4e} left it, off {off:.2e}, in local substeps {off_local:.2e}; depths off {d:?}, in local substeps {dl:?}; staged {} {} {}, with a pool {}",
        stages.2, local.2, fine.2, stages.3
    );
    assert!(gone > 0.1 * start, "too little left the basin");
    assert!(stages.2 > 192 && stages.3 > 50 && local.2 + fine.2 == 0);
    assert!(off < 1.1 * off_local && off < 1.0e-3 * gone, "volume");
    assert!(d.0 < 1.1 * dl.0 && d.1 < 1.1 * dl.1, "depths");
}

/// Three cells 10.02 mm deep beside five cells 10 mm deep in a closed trough: two still pools
/// with one deep face between them, taken in stages. The face would carry `g h³ Δt / (3 ν l²)`,
/// some 125 times the difference of the surfaces, in one substep, so a pool whose level stood
/// still while the stages run would be asked for far more than levels it. oracle: after the
/// substep both stand at the common level, (3 · 10.02 + 5 · 10) / 8 = 10.0075 mm, from either
/// side.
#[test]
fn two_small_pools_level_in_stages() {
    let mut run = 0;
    for deep_first in [true, false] {
        let start: Vec<f64> = (0..8usize)
            .map(|c| {
                let from_deep = if deep_first { c } else { 7 - c };
                if from_deep < 3 {
                    0.010_02
                } else {
                    0.010
                }
            })
            .collect();
        let mut cfg = unpooled();
        cfg.max_local_substeps = 256;
        let mut f = sheet(8, 10, &[0.0; 8], &start, cfg);
        let held: i64 = f.depths().iter().sum();
        f.advance(f.substep()).expect("step");
        let w = f.last_deep_work();
        assert_eq!((w.staged, w.local, w.faces), (1, 0, 1), "{w:?}");
        assert_eq!(f.last_pooled_cells().len(), 8, "two pools before the step");
        assert_eq!(f.depths().iter().sum::<i64>(), held, "volume");
        for (c, d) in metres(&f).iter().enumerate() {
            assert!((d - 0.010_007_5).abs() < 1e-7, "cell {c}: {d} m");
        }
        run += 1;
    }
    assert_eq!(run, 2);
}

/// Still water and a small still basin (3x3 cells), at several depths, cell sides, substeps
/// and drop sizes: a drop spreads and leaves no cell below the still surface. The default
/// ceiling: local substeps.
#[test]
fn a_drop_on_still_water_digs_no_hole() {
    let (nx, nz) = (13usize, 9usize);
    let at = 4 * nx + 6;
    let (mut runs, mut local) = (0, 0);
    for l_mm in [5i64, 10] {
        for depth_mm in [2, 5, 10, 20] {
            for basin in [false, true] {
                let wet =
                    |c: usize| !basin || ((c % nx).abs_diff(6) < 2 && (c / nx).abs_diff(4) < 2);
                let of = |yes: f64, no: f64| -> Vec<f64> {
                    (0..nx * nz)
                        .map(|c| if wet(c) { yes } else { no })
                        .collect()
                };
                let (start, bed) = (of(f64::from(depth_mm) * 1.0e-3, 0.0), of(0.0, 0.025));
                for (drop_um, per_second) in [35, 140, 650, 2000]
                    .into_iter()
                    .flat_map(|d| [60, 256, 480].map(|p| (d, p)))
                {
                    let cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed);
                    let mut f = sheet(nx, l_mm, &bed, &start, cfg);
                    let still = f.depths().to_vec();
                    let half = f.bed().cell().half();
                    let centre = |c: usize| half * Fix128::from_int(2 * c as i64 + 1);
                    let area = f.bed().cell() * f.bed().cell();
                    let volume = Fix128::from_ratio(drop_um, 1_000_000) * area;
                    assert!(f.deposit(centre(at % nx), centre(at / nx), volume) > 0);
                    for _ in 0..4 {
                        f.advance(Fix128::from_ratio(1, per_second))
                            .expect("advance");
                        local += f.last_deep_work().local;
                        let hole = still.iter().zip(f.depths()).map(|(s, d)| s - d).max();
                        assert!(
                            hole <= Some(0),
                            "{hole:?} quanta: {depth_mm} mm, cells of {l_mm} mm, a drop of {drop_um} um, 1/{per_second} s"
                        );
                    }
                    runs += 1;
                }
            }
        }
    }
    println!("{runs} runs, {local} substeps in local substeps");
    assert!(runs == 192 && local > 100, "{runs} runs, {local}");
}

/// A channel of 40 cells of 1 cm, one cell wide between walls 50 mm high, closed at its upper
/// end and open at the lower one, `deep` everywhere, on a bed that falls by `slope`.
fn channel(deep: f64, slope: f64, cfg: FilmConfig) -> WaterFilm {
    let nx = 41usize;
    let (bed, h): (Vec<f64>, Vec<f64>) = (0..nx * 3)
        .map(|c| {
            let (i, k) = (c % nx, c / nx);
            let bed = -slope * 0.01 * i as f64;
            if k == 1 && i > 0 {
                (bed, deep)
            } else {
                (bed + 0.05, 0.0)
            }
        })
        .unzip();
    sheet(nx, 10, &bed, &h, cfg)
}

/// Cells of the row `row` that are lower than all their neighbours by more than `10⁻⁸` m (43
/// quanta) and were not before, and the deepest of them, from the two rows of surfaces.
fn new_holes(was: &[i64], is: &[i64], row: core::ops::Range<usize>) -> (u32, i64) {
    let below = |s: &[i64], c: usize| {
        let next = if c + 1 < row.end { s[c + 1] } else { i64::MAX };
        s[c - 1].min(next) - s[c]
    };
    row.clone()
        .filter(|c| below(was, *c) <= 43 && below(is, *c) > 43)
        .fold((0, 0), |(n, most), c| (n + 1, most.max(below(is, c))))
}

/// Channels fed at the upper end, 48 substeps old, with a drop of 2 mm on one of their cells
/// at every cell and every other one of twelve substeps, followed for sixteen more: once under a ceiling
/// of 256, which the local substeps asked for pass, and once in local substeps alone. The
/// holes counted here from the surfaces are those of the counter; none that the stages leave
/// is deeper than 0.05 mm; and the channels in stages have no more holes than those in local
/// substeps (a drop beside levelled water leaves some whatever the method), to 2 %. Every
/// substep taken in stages is also taken in local substeps from the same depths: the same
/// cells are levelled as pools, and the depths agree to 0.1 mm.
#[test]
fn stages_leave_the_holes_that_local_substeps_leave() {
    let row = 42..82usize;
    let centre = |c: usize| Fix128::from_ratio(2 * c as i64 + 1, 200);
    let surface = |f: &WaterFilm| -> Vec<i64> {
        let beds = f.bed().heights();
        beds.iter().zip(f.depths()).map(|(b, d)| b + d).collect()
    };
    let (mut drops, mut staged, mut deepest) = (0, 0, 0);
    let (mut compared, mut apart_most) = (0, 0);
    let mut holes = [0u32; 2];
    for (deep, ml, slope, per) in [
        (0.010, 10, 0.0, 480i64),
        (0.010, 10, 0.003, 480),
        (0.010, 10, 0.01, 480),
        (0.015, 18, 0.0, 262),
    ] {
        let feed = Fix128::from_ratio(ml, 60_000_000);
        let dt = Fix128::from_ratio(1, per);
        let under = |ceiling: u32| {
            let mut cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Open);
            cfg.max_local_substeps = ceiling;
            channel(deep, slope, cfg)
        };
        let mut films = [256, 4096].map(under);
        for step in 0..60usize {
            for cell in (1..41usize).filter(|_| step >= 48 && step % 2 == 0) {
                let mut twins = films.clone();
                drops += 1;
                for more in 0..16usize {
                    let mut begin = Vec::new();
                    for (n, (f, found)) in twins.iter_mut().zip(&mut holes).enumerate() {
                        if more == 0 {
                            let volume = mm(2) * mm(10) * mm(10);
                            assert!(f.deposit(centre(cell), mm(15), volume) > 0);
                        }
                        if (step + more) % 8 == 0 {
                            f.deposit(centre(1), mm(15), feed);
                        }
                        let was = surface(f);
                        if n == 0 {
                            begin = f.depths().to_vec();
                        }
                        assert_eq!(f.advance(dt), Ok(1));
                        let (new, most) = new_holes(&was, &surface(f), row.clone());
                        *found += new;
                        let w = f.last_deep_work();
                        let want = if w.staged > 0 { (new, most) } else { (0, 0) };
                        assert_eq!((w.holes, w.deepest_hole), want, "cell {cell}, step {step}");
                        staged += w.staged;
                        deepest = deepest.max(w.deepest_hole);
                    }
                    if twins[0].last_deep_work().staged > 0 {
                        // the same substep from the same depths, in local substeps
                        let mut local = under(4096);
                        for (c, d) in begin.iter().enumerate() {
                            local.set_initial_depth(c % 41, c / 41, *d);
                        }
                        assert_eq!(local.advance(dt), Ok(1));
                        assert_eq!(local.last_deep_work().local, 1);
                        assert_eq!(local.last_pooled_cells(), twins[0].last_pooled_cells());
                        let depths = twins[0].depths().iter().zip(local.depths());
                        let here = depths.map(|(a, b)| (a - b).abs()).max().unwrap_or(0);
                        apart_most = apart_most.max(here);
                        compared += 1;
                    }
                }
            }
            for f in &mut films {
                if step % 8 == 0 {
                    f.deposit(centre(1), mm(15), feed);
                }
                assert_eq!(f.advance(dt), Ok(1));
            }
        }
    }
    let [deepest, apart_most] = [deepest, apart_most].map(|q| q as f64 * QUANTUM_M);
    println!("{drops} drops, {staged} substeps in stages, holes {holes:?}, the deepest the stages left {deepest:.3e} m, {compared} compared, depths up to {apart_most:.3e} m apart");
    assert!(drops == 960 && staged > 1000, "{drops}, {staged}");
    assert!(deepest > 0.0 && deepest < 5.0e-5, "a hole of {deepest} m");
    assert!(
        holes[1] > 100 && 50 * holes[0] <= 51 * holes[1],
        "{holes:?}"
    );
    assert_eq!(compared, staged);
    assert!(apart_most < 1.0e-4, "{apart_most} m apart");
}

/// Outlets one and two cells wide in rain, pours, channels and a letter under a pour (given
/// as a stream and once a frame), one to three seconds each on 1 cm cells, one pour also on
/// 2 mm and 20 mm, under a ceiling of 256 passes: none is refused, the
/// volume is kept to the quantum, and what each took is printed. Some of them ask for more than
/// 256 local substeps, so without the stages they would be refused: the nearest to a refusal of
/// all is named, the channel 15 mm deep.
#[test]
fn ordinary_scenes_stay_below_the_ceiling() {
    let water = |rain: i64, edge| {
        let mut cfg = FilmConfig::water(FilmScheme::DiffusionWave, edge);
        cfg.max_local_substeps = 256;
        cfg.rain = FilmConfig::rain_mm_per_hour(Fix128::from_int(rain));
        cfg
    };
    let (closed, open) = (FilmEdge::Closed, FilmEdge::Open);
    let mut all = Vec::new();
    // a basin with a wall 30 mm high; the outlet drops into a catch 0.2 m lower
    let (nx, nz) = (34usize, 24usize);
    for (rain, wide, full) in [
        (100, 1, 0.01),
        (100, 2, 0.01),
        (300, 1, 0.01),
        (300, 2, 0.01),
        (100, 2, 0.02),
        (300, 2, 0.02),
    ] {
        let at = |c: usize| {
            let (i, k) = (c % nx, c / nx);
            let wall = i == 0 || i == 24 || k == 0 || k == nz - 1;
            match (i > 24, wall && !(i == 24 && (11..11 + wide).contains(&k))) {
                (true, _) => (-0.2, 0.0),
                (_, true) => (0.03, 0.0),
                _ => (0.0, if i < 24 { full } else { 0.0 }),
            }
        };
        let (bed, h): (Vec<f64>, Vec<f64>) = (0..nx * nz).map(at).unzip();
        let name = format!("outlet of {wide}, {rain} mm/h, {full} m full");
        let f = sheet(nx, 10, &bed, &h, water(rain, closed));
        all.push(take(&name, f, None, 180));
    }
    for ml in [20, 50, 200] {
        let dry = vec![0.0; 41 * 41];
        let f = sheet(41, 10, &dry, &dry, water(0, closed));
        all.push(take(
            &format!("pour of {ml} ml/s"),
            f,
            Some((20, 20, ml)),
            90,
        ));
    }
    // cells twice and a fifth as wide
    for (l_mm, n) in [(20, 21), (2, 41)] {
        let dry = vec![0.0; n * n];
        let f = sheet(n, l_mm, &dry, &dry, water(0, closed));
        let name = format!("pour of 50 ml/s on cells of {l_mm} mm");
        all.push(take(&name, f, Some((n / 2, n / 2, 50)), 60));
    }
    let mut channels = Vec::new();
    for (deep, ml) in [(0.010, 10), (0.015, 18), (0.020, 28)] {
        let f = channel(deep, 0.0, water(0, open));
        channels.push(take(
            &format!("channel {deep} m deep"),
            f,
            Some((1, 1, ml)),
            120,
        ));
    }
    all.extend(channels);
    // the pour as eight advances a frame, and as one with the water of the whole frame at once
    for (deep, advances) in [(0.006, 8), (0.030, 8), (0.100, 8), (0.012, 1), (0.100, 1)] {
        let nx = 18;
        let bed: Vec<f64> = (0..nx * 22)
            .map(|c| {
                let (i, k) = (c % nx, c / nx);
                let bars = match k {
                    3..=5 | 16..=18 => 3..15,
                    9..=11 => 3..12,
                    6..=8 | 12..=15 => 3..6,
                    _ => 0..0,
                };
                if bars.contains(&i) {
                    -deep
                } else {
                    0.0
                }
            })
            .collect();
        let h: Vec<f64> = bed.iter().map(|b| -0.95 * b).collect();
        let f = sheet(nx, 10, &bed, &h, water(0, closed));
        let name = format!("letter {deep} m deep under 100 ml/s, {advances} a frame");
        all.push(take_in(&name, f, Some((10, 10, 100)), 60, advances));
    }
    assert_eq!(all.len(), 19);
    let staged: u32 = all.iter().map(|t| t.counts[1]).sum();
    let most = all.iter().map(|t| t.most).max().expect("scenes");
    println!("all: staged {staged}, most passes {most}");
    assert!(staged > 0 && most <= 256, "staged {staged}, most {most}");
}

/// Raising or lowering the whole bed is a change of coordinates: a channel fed at one end
/// and open at both, 2 m below, at, and 2 m above the zero of height keeps the same depths, takes the
/// same work and never needs local substeps after its stages (the potential of the water that
/// left is counted at the height of the edge).
#[test]
fn the_height_of_the_ground_does_not_matter() {
    let run = |ground: f64| {
        let mut cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Open);
        cfg.max_local_substeps = 80;
        let mut f = sheet(40, 10, &[ground; 40], &[0.015; 40], cfg);
        let mut works = Vec::new();
        let mut given: i64 = f.depths().iter().sum();
        for _ in 0..960 {
            given += f.deposit(mm(5), mm(5), Fix128::from_ratio(18, 480_000_000));
            f.advance(Fix128::from_ratio(1, 480)).expect("advance");
            works.push(f.last_deep_work());
        }
        let held: i64 = f.depths().iter().sum();
        assert_eq!(held + f.ledger().outflow, given, "{ground} m: volume");
        (f.depths().to_vec(), works)
    };
    let (depths, works) = run(0.0);
    assert!(works.iter().any(|w| w.staged > 0), "no stages");
    for ground in [-2.0, 2.0] {
        assert_eq!(run(ground), (depths.clone(), works.clone()), "{ground} m");
    }
}
