//! What a frame of the water film costs: the law alone ([`WaterFilm::advance`], eight advances
//! of 1/480 s a frame) on cells of 1 cm, at most 256 passes over the deep faces a substep.
//! One line per scene:
//!
//!   FILM|scene=<name>|grid=<nx>x<nz>|frames=<n>|median_ms=<t>|max_ms=<t>|max_frame=<n>|
//!   passes_in_max=<p>|passes=<p>|most_passes=<p>|asked=<n>|staged=<n>|holes=<n>|stopped=<frame or no>|bits=<sum>
//!
//! (on one line), and for a checkerboard, on which every face is deep:
//!
//!   PASS|grid=<nx>x<nz>|passes=<p>|ms=<t>|ns_per_pass_and_cell=<t>|ceiling_ms=<t>
//!
//! `asked` is the most local substeps a substep asked for, `staged` counts the substeps taken
//! in stages because that was above the ceiling, and `ceiling_ms` is a substep of 256 passes
//! reckoned from the time of one.
//!
//! Run with `cargo run --release --example water_film_step_time`.
//!
//! Author: Moroya Sakamoto

use alice_physics_core::math::Fix128;
use alice_physics_core::water_film::{
    metres_to_quanta, FilmBed, FilmConfig, FilmEdge, FilmScheme, WaterFilm,
};
use std::time::Instant;

/// Most passes over the deep faces in one substep
const CEILING: u32 = 256;

#[expect(
    clippy::disallowed_methods,
    reason = "this program measures wall time; nothing it steps reads the clock"
)]
fn now() -> Instant {
    Instant::now()
}

fn film(nx: usize, bed: &[f64], h: &[f64], rain: i64, edge: FilmEdge) -> WaterFilm {
    let cfg = FilmConfig::water(FilmScheme::DiffusionWave, edge);
    film_of(cfg, nx, bed, h, rain)
}

fn film_of(mut cfg: FilmConfig, nx: usize, bed: &[f64], h: &[f64], rain: i64) -> WaterFilm {
    cfg.max_local_substeps = CEILING;
    cfg.rain = FilmConfig::rain_mm_per_hour(Fix128::from_int(rain));
    let beds: Vec<Fix128> = bed.iter().map(|b| Fix128::from_f64(*b)).collect();
    let bed = FilmBed::from_heights(
        nx,
        bed.len() / nx,
        Fix128::from_ratio(1, 100),
        (Fix128::ZERO, Fix128::ZERO),
        &beds,
        1,
    )
    .expect("bed");
    let mut f = WaterFilm::new(cfg, bed).expect("film");
    for (c, h) in h.iter().enumerate() {
        f.set_initial_depth(c % nx, c / nx, metres_to_quanta(Fix128::from_f64(*h)));
    }
    f
}

fn run(name: &str, mut f: WaterFilm, pour: Option<(usize, usize, i64)>, frames: usize) {
    let centre = |c: usize| Fix128::from_ratio(2 * c as i64 + 1, 200);
    let mut times = Vec::new();
    let (mut most, mut asked, mut total) = (0u32, 0u32, 0u64);
    let (mut staged, mut holes) = (0u32, 0u32);
    let mut worst = (0.0, 0usize, 0u64);
    // passes in local substeps and in stages, of the frame and of all, faces, depth, pools
    let mut both = [[0u64; 2]; 3];
    let (mut faces, mut deepest, mut pooled) = (0u32, 0i64, 0usize);
    let mut stopped = None;
    // slowest frame, most work of a frame and most deep faces of each second
    let mut seconds: Vec<(f64, u64, u32)> = Vec::new();
    let mut over = 0;
    'frames: for frame in 0..frames {
        if name.starts_with("wide") && over >= 60 {
            break;
        }
        let mut passes = 0;
        both[0] = [0; 2];
        let (mut work, mut wide, mut substeps) = (0u64, 0u32, 0u64);
        let start = now();
        for _ in 0..8 {
            if let Some((i, k, ml)) = pour {
                f.deposit(centre(i), centre(k), Fix128::from_ratio(ml, 480_000_000));
            }
            let Ok(taken) = f.advance(Fix128::from_ratio(1, 480)) else {
                stopped = Some(frame);
                break 'frames;
            };
            substeps += u64::from(taken);
            let w = f.last_deep_work();
            passes += w.passes;
            work += w.passes * u64::from(w.faces);
            wide = wide.max(w.faces);
            most = most.max(w.most_passes);
            asked = asked.max(f.last_local_substeps());
            staged += w.staged;
            holes += w.holes;
            if w.faces > 0 {
                both[0][0] += u64::from(f.last_local_substeps());
                both[0][1] += eighths(w.deepest);
            }
            faces = faces.max(w.faces);
            deepest = deepest.max(w.deepest);
            pooled += f.last_pooled_cells().len();
        }
        let ms = now().duration_since(start).as_secs_f64() * 1e3;
        times.push(ms);
        let (nx, nz) = (f.bed().nx(), f.bed().nz());
        let cells = (nx * nz) as u64;
        let units = passes * cells + 20 * work + 10 * cells * substeps;
        println!(
            "F,{name},{nx}x{nz},{cells},{frame},{ms:.4},{work},{wide},{passes},{substeps},{units}"
        );
        over += usize::from(units >= PROVISIONAL);
        if frame % 60 == 0 {
            seconds.push((0.0, 0, 0));
        }
        if let Some(s) = seconds.last_mut() {
            *s = (s.0.max(ms), s.1.max(work), s.2.max(wide));
        }
        total += passes;
        both[2] = [both[2][0] + both[0][0], both[2][1] + both[0][1]];
        if ms > worst.0 {
            worst = (ms, frame, passes);
            both[1] = both[0];
        }
    }
    times.sort_by(f64::total_cmp);
    let median = times.get(times.len() / 2).copied().unwrap_or(0.0);
    // FNV-1a over the depths at the end: two builds that step alike print the same
    let bits = f
        .depths()
        .iter()
        .flat_map(|d| d.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
    let stopped = stopped.map_or_else(|| "no".to_string(), |f| f.to_string());
    println!(
        "FILM|scene={name}|grid={}x{}|frames={}|median_ms={median:.4}|max_ms={:.4}|max_frame={}|passes_in_max={}|passes={total}|most_passes={most}|asked={asked}|staged={staged}|holes={holes}|stopped={stopped}|bits={bits:016x}",
        f.bed().nx(),
        f.bed().nz(),
        times.len(),
        worst.0,
        worst.1,
        worst.2
    );
    let wet = f.depths().iter().filter(|d| **d > 0).count();
    let deep = f.depths().iter().max().copied().unwrap_or(0);
    println!(
        "END|scene={name}|grid={}|wet_cells={wet}|deepest_mm={:.3}",
        f.bed().nx(),
        deep as f64 / 4_294_967.296
    );
    for (n, (ms, work, wide)) in seconds.iter().enumerate() {
        println!(
            "SECOND|scene={name}|grid={}|second={n}|max_ms={ms:.4}|most_work={work}|most_faces={wide}",
            f.bed().nx()
        );
    }
    println!(
        "COUNT|scene={name}|grid={}|max_frame_local={}|max_frame_stages={}|all_local={}|all_stages={}|faces={faces}|deepest_mm={:.2}|pooled={pooled}",
        f.bed().nx(),
        both[1][0],
        both[1][1],
        both[2][0],
        both[2][1],
        deepest as f64 / 4_294_967.296
    );
}

/// The passes of eight eighths of 1/480 s in stages over faces up to `deepest` quanta deep on
/// cells of 1 cm: eight times the least odd `s ≥ 3` with `s (s + 1) ≥ 12 H³ / D`, and with
/// `Δt = 3 ν l² / (8 g h³)` = 3.824 ms for 1 mm `8 H³ / D` = H³ (mm) `Δt` / 3.824 ms.
fn eighths(deepest: i64) -> u64 {
    let mm = deepest as f64 / 4_294_967.296;
    let least = 1.5 * mm * mm * mm * (1000.0 / 480.0 / 3.824) / 8.0;
    let s = (3u64..)
        .step_by(2)
        .find(|s| (s * (s + 1)) as f64 >= least)
        .unwrap_or(u64::MAX);
    s.saturating_mul(8)
}

/// A basin of `n` by `n` cells, `full` deep, with a wall 30 mm high; its outlet, `wide` cells
/// at the level of the floor, drops into a catch 0.2 m lower.
fn outlet(n: usize, wide: usize, full: f64, rain: i64) -> WaterFilm {
    let nx = n + 10;
    let (bed, h): (Vec<f64>, Vec<f64>) = (0..nx * n)
        .map(|c| {
            let (i, k) = (c % nx, c / nx);
            let wall = i == 0 || i == n || k == 0 || k == n - 1;
            let open = i == n && (n / 2..n / 2 + wide).contains(&k);
            match (i > n, wall && !open) {
                (true, _) => (-0.2, 0.0),
                (_, true) => (0.03, 0.0),
                _ => (0.0, if i < n { full } else { 0.0 }),
            }
        })
        .unzip();
    film(nx, &bed, &h, rain, FilmEdge::Closed)
}

/// A channel of 40 cells, one cell wide between walls 50 mm high, open at its lower end.
fn channel(deep: f64) -> WaterFilm {
    let nx = 41;
    let (bed, h): (Vec<f64>, Vec<f64>) = (0..nx * 3)
        .map(|c| {
            if c / nx == 1 && c % nx > 0 {
                (0.0, deep)
            } else {
                (0.05, 0.0)
            }
        })
        .unzip();
    film(nx, &bed, &h, 0, FilmEdge::Open)
}

/// Three bars and a stroke, `deep` below the ground and nearly full.
fn letter(deep: f64) -> WaterFilm {
    let nx = 18;
    let bed: Vec<f64> = (0..nx * 22)
        .map(|c| {
            let bars = match c / nx {
                3..=5 | 16..=18 => 3..15,
                9..=11 => 3..12,
                6..=8 | 12..=15 => 3..6,
                _ => 0..0,
            };
            if bars.contains(&(c % nx)) {
                -deep
            } else {
                0.0
            }
        })
        .collect();
    let h: Vec<f64> = bed.iter().map(|b| -0.95 * b).collect();
    film(nx, &bed, &h, 0, FilmEdge::Closed)
}

fn checkerboard(n: usize) {
    let h: Vec<f64> = (0..n * n)
        .map(|c| {
            if (c % n + c / n) % 2 == 0 {
                0.0105
            } else {
                0.0095
            }
        })
        .collect();
    let bed = vec![0.0; n * n];
    // pools only across seven quanta: every face stays a deep face
    let mut cfg = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed);
    cfg.pool_join_step = Fix128::ZERO;
    let mut best = f64::MAX;
    let mut passes = 0;
    for _ in 0..5 {
        let mut f = film_of(cfg, n, &bed, &h, 0);
        // the first substep smooths the board, the later ones take the most stages
        let _ = f.advance(Fix128::from_ratio(1, 480));
        let (mut ms, mut p) = (0.0, 0);
        for _ in 0..3 {
            let start = now();
            let r = f.advance(Fix128::from_ratio(1, 480));
            ms += now().duration_since(start).as_secs_f64() * 1e3;
            assert!(r.is_ok(), "the board of {n} was refused: {r:?}");
            p += f.last_deep_work().passes;
        }
        if ms < best {
            (best, passes) = (ms, p);
        }
    }
    assert!(passes > 0, "no deep faces");
    let one = best / passes as f64;
    println!(
        "PASS|grid={n}x{n}|passes={passes}|ms={best:.4}|ns_per_pass_and_cell={:.2}|ceiling_ms={:.1}",
        one * 1e6 / (n * n) as f64,
        one * f64::from(CEILING)
    );
}

/// The limit the run before this one gave: where the wide scenes may end.
const PROVISIONAL: u64 = 2_448_388;

/// A film with nothing in motion: dry, or `deep` under rain between walls.
fn still(n: usize, deep: f64, rain: i64) -> WaterFilm {
    let n2 = n * n;
    film(n, &vec![0.0; n2], &vec![deep; n2], rain, FilmEdge::Closed)
}

/// Pour until a frame's work reaches `stop`, then not any more: the dearest frame after that.
fn stop_at(n: usize, ml: i64, stop: u64) {
    let dry = vec![0.0; n * n];
    let mut f = film(n, &dry, &dry, 0, FilmEdge::Closed);
    let at = Fix128::from_ratio(2 * (n / 2) as i64 + 1, 200);
    let mut frame_work = |pour: bool| {
        let mut work = 0;
        for _ in 0..8 {
            if pour {
                f.deposit(at, at, Fix128::from_ratio(ml, 480_000_000));
            }
            f.advance(Fix128::from_ratio(1, 480)).expect("no limit");
            let w = f.last_deep_work();
            let cells = (n * n) as u64;
            work += w.passes * (20 * u64::from(w.faces) + cells) + 10 * cells;
        }
        work
    };
    let mut last = 0;
    let mut frames = 0;
    while last < stop && frames < 7200 {
        last = frame_work(true);
        frames += 1;
    }
    let reached = last >= stop;
    let (mut peak, mut when) = (0, 0);
    for after in 1..=3600 {
        let w = frame_work(false);
        if w > peak {
            (peak, when) = (w, after);
        }
    }
    println!("STOP|grid={n}|ml={ml}|stop={stop}|reached={reached}|poured_frames={frames}|at_stop={last}|peak_after={peak}|after_frames={when}");
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("stops") {
        for n in [40, 64] {
            for ml in [20, 50] {
                for tenths in 5..=40 {
                    stop_at(n, ml, tenths * 100_000);
                }
            }
        }
        return;
    }
    if std::env::args().nth(1).as_deref() == Some("warm") {
        // one frame of a small film first, as a page may take while it loads
        let dry = vec![0.0; 64];
        let f = film(8, &dry, &dry, 100, FilmEdge::Closed);
        run("scratch", f, Some((4, 4, 100)), 1);
        run(
            "warm-outlet-1-100mmh-10mm",
            outlet(40, 1, 0.01, 100),
            None,
            1800,
        );
        return;
    }
    if std::env::args().nth(1).as_deref() == Some("outlet") {
        run(
            "check-outlet-1-100mmh-10mm",
            outlet(40, 1, 0.01, 100),
            None,
            1800,
        );
        return;
    }
    if std::env::args().nth(1).as_deref() == Some("check") {
        let dry = vec![0.0; 50 * 50];
        let f = film(50, &dry, &dry, 0, FilmEdge::Closed);
        run("check-pour-20ml", f, Some((25, 25, 20)), 1800);
        for (nx, nz) in [(90, 90), (117, 70)] {
            let dry = vec![0.0; nx * nz];
            let f = film(nx, &dry, &dry, 0, FilmEdge::Closed);
            run("wide-pour-20ml", f, Some((nx / 2, nz / 2, 20)), 3600);
        }
        return;
    }
    for n in [40, 64] {
        let dry = vec![0.0; n * n];
        let f = film(n, &dry, &dry, 0, FilmEdge::Closed);
        run("pour-200ml", f, Some((n / 2, n / 2, 200)), 90);
    }
    for n in [24, 40, 64, 90] {
        run("dry", still(n, 0.0, 0), None, 120);
        run("thin-rain", still(n, 0.0, 300), None, 600);
        run("still-10mm", still(n, 0.01, 100), None, 300);
    }
    for n in [24, 40, 64] {
        run("outlet-2-100mmh-20mm", outlet(n, 2, 0.02, 100), None, 120);
    }
    for n in [24, 40, 64] {
        for (wide, full, rain) in [(1, 0.01, 100)] {
            let name = format!("outlet-{wide}-{rain}mmh-{:.0}mm", full * 1e3);
            run(&name, outlet(n, wide, full, rain), None, 1800);
        }
    }
    for n in [40, 64] {
        for ml in [20, 50] {
            let dry = vec![0.0; n * n];
            let f = film(n, &dry, &dry, 0, FilmEdge::Closed);
            run(&format!("pour-{ml}ml"), f, Some((n / 2, n / 2, ml)), 1800);
        }
    }
    for (deep, ml) in [(0.010, 10), (0.015, 18), (0.020, 28)] {
        run(
            &format!("channel-{:.0}mm", deep * 1e3),
            channel(deep),
            Some((1, 1, ml)),
            1800,
        );
    }
    for deep in [0.006, 0.030, 0.100] {
        run(
            &format!("letter-{:.0}mm-100ml", deep * 1e3),
            letter(deep),
            Some((10, 10, 100)),
            600,
        );
    }
    if std::env::args().nth(1).as_deref() == Some("boards") {
        for n in [24, 40, 64] {
            checkerboard(n);
        }
    }
}
