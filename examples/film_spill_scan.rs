//! Which scenes the film law refuses, and why: basins that fill under a running edge, basins
//! that run over, channels and a letter (a measurement, not part of the crate). The film is
//! driven as a world with 8 substeps drives it: 8 advances of 1/480 s per frame.

use alice_physics_core::math::Fix128;
use alice_physics_core::water_film::{FilmBed, FilmConfig, FilmEdge, FilmScheme, WaterFilm};
use std::time::Instant;

const MM: f64 = 4_294_967.296;

fn main() {
    // the face that sets the count: the same scenes with the ceiling just under the count
    // measured before, so that the law names it
    channel(0.01, 0.0, 300);
    channel(0.015, 0.0, 1000);
    filling("outlet", 1, 300.0, 0.0, 150, 0);
    filling("outlet", 1, 100.0, 0.0, 60, 0);
    spill(64, 10000.0, 0.005, 400);
    spill(40, 10000.0, 0.004, 300);
    // a jug over dry ground, and over ground holding one quantum (2^-32 m) in every cell
    for ml_per_s in [5.0, 20.0, 50.0, 200.0] {
        for wet in [0, 1, 429_497] {
            filling("jug", 0, 0.0, ml_per_s, 1 << 12, wet);
        }
    }
}

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}

fn film_of(nx: usize, l: f64, heights: &[f64], edge: FilmEdge, rain: f64, most: u32) -> WaterFilm {
    let raw: Vec<Fix128> = heights.iter().map(|h| fx(*h)).collect();
    let origin = (Fix128::ZERO, Fix128::ZERO);
    let bed = FilmBed::from_heights(nx, heights.len() / nx, fx(l), origin, &raw, 1).expect("bed");
    let mut config = FilmConfig::water(FilmScheme::DiffusionWave, edge);
    config.rain = FilmConfig::rain_mm_per_hour(fx(rain));
    config.max_local_substeps = most;
    WaterFilm::new(config, bed).expect("film")
}

/// The largest local count of all substeps so far, and the longest frame
#[derive(Default)]
struct Seen {
    local: u32,
    ms: Vec<f64>,
}

/// One frame of 1/60 s; every substep's local count is seen. The words of a refusal.
#[allow(
    clippy::disallowed_methods,
    reason = "timing harness: the wall clock times the frames and never feeds the simulation"
)]
fn frame(film: &mut WaterFilm, seen: &mut Seen) -> Result<(), String> {
    let h = Fix128::from_ratio(1, 480);
    let own = film.subcycles(h).expect("a step the law takes");
    let t = Instant::now();
    for _ in 0..8 {
        // one film substep: the advance itself (it spreads a pour); several: one by one, so
        // that no count is missed (such scenes pour nothing)
        for _ in 0..own {
            let done = if own == 1 {
                film.advance(h).map(|_| ())
            } else {
                film.step_once(h.div_int(i64::from(own)))
            };
            done.map_err(|e| {
                let why = film.last_refusal().map_or_else(
                    || format!("{e}"),
                    |r| {
                        let mm = |q: i64| q as f64 / MM;
                        format!(
                            "{:?}, cells {:?}, depths {:.3} and {:.3} mm",
                            r.cause,
                            r.cells,
                            mm(r.depths.0),
                            mm(r.depths.1)
                        )
                    },
                );
                format!("STOP {why}")
            })?;
            seen.local = seen.local.max(film.last_local_substeps());
        }
    }
    let took = t.elapsed().as_secs_f64() * 1e3;
    seen.ms.push(took);
    if took > 2000.0 {
        return Err(format!(
            "CUT after a frame of {took:.0} ms, local {}",
            seen.local
        ));
    }
    Ok(())
}

fn times(seen: &Seen) -> String {
    let mut ms = seen.ms.clone();
    ms.sort_by(f64::total_cmp);
    let mid = ms.get(ms.len() / 2).copied().unwrap_or(f64::NAN);
    let last = ms.last().copied().unwrap_or(f64::NAN);
    format!("frames={}|median_ms={mid:.2}|max_ms={last:.2}", ms.len())
}

/// A closed basin 5 cm below an upper level, filled to 5 mm under the edge at the start, until
/// it stands 5 mm over the edge. `outlet` 0: the upper level (20 cells deep, 64 wide) ends in
/// a straight edge. Otherwise 64 x 64 cells of ground fall by 2 % towards an outlet of that
/// many cells in a wall. `pour`: ml/s into one cell of the upper level, once per frame.
fn filling(name: &str, outlet: usize, rain: f64, pour: f64, most: u32, wet: i64) {
    let (l, nz, low) = (0.01, 64_usize, 4_usize);
    let wall = usize::from(outlet > 0);
    let up = if outlet > 0 { 64 } else { 20 };
    let nx = up + wall + low;
    let first = (nz - outlet) / 2;
    let gap = |k: usize| k >= first && k < first + outlet;
    let mut heights = Vec::new();
    for k in 0..nz {
        for i in 0..nx {
            heights.push(if i >= up + wall {
                -0.05
            } else if i == up && wall == 1 {
                if gap(k) {
                    0.0
                } else {
                    0.05
                }
            } else if outlet > 0 {
                let x = (up - i) as f64;
                let z = k as f64 + 0.5 - nz as f64 / 2.0;
                0.02 * l * (x * x + z * z).sqrt()
            } else {
                0.0
            });
        }
    }
    let mut film = film_of(nx, l, &heights, FilmEdge::Closed, rain, most);
    for k in 0..nz {
        for i in 0..up {
            assert!(film.set_initial_depth(i, k, wet));
        }
        for i in up + wall..nx {
            assert!(film.set_initial_depth(i, k, (45.0 * MM) as i64));
        }
    }
    // the last cells before the drop, whose bed is the edge
    let edge: Vec<usize> = (0..nz)
        .filter(|k| outlet == 0 || gap(*k))
        .map(|k| up + wall - 1 + k * nx)
        .collect();
    let (mut seen, mut over, mut end) = (Seen::default(), 0, String::from("ran out of time"));
    let (mut before, mut level) = (0, 0.0);
    for n in 0..54_000 {
        if pour > 0.0 {
            let volume = fx(pour * 1e-6 / 60.0);
            assert!(film.deposit(fx(10.5 * l), fx(32.5 * l), volume) > 0);
        }
        if let Err(why) = frame(&mut film, &mut seen) {
            end = format!("frame {n}: {why}");
            break;
        }
        over = edge
            .iter()
            .map(|c| film.depths()[*c])
            .max()
            .unwrap_or(0)
            .max(over);
        level = film.depths()[nx - 1 + 32 * nx] as f64 / MM - 50.0;
        if level < 0.0 {
            before = over;
        }
        if n % 60 == 0 && seen.ms.iter().sum::<f64>() > 240_000.0 {
            end = format!("frame {n}: CUT after 240 s of computing");
            break;
        }
        if level >= 5.0 {
            end = format!("frame {n}: full");
            break;
        }
    }
    println!(
        "FILLING|{name}|outlet={outlet}|rain={rain}|pour_ml_s={pour}|wet={wet}|over_edge_mm={:.3}|over_edge_before_full_mm={:.3}|basin_over_edge_mm={level:.2}|local={}|{}|{end}",
        over as f64 / MM,
        before as f64 / MM,
        seen.local,
        times(&seen)
    );
}

/// A basin of depth `basin`, full, running over its low rim under heavy rain
fn spill(n: usize, rain: f64, basin: f64, most: u32) {
    let (a, b) = (n / 4, 3 * n / 4);
    let inside = |x: usize| x >= a && x < b;
    let mut heights = Vec::with_capacity(n * n);
    for k in 0..n {
        for i in 0..n {
            heights.push(if i > b {
                -0.02
            } else if i == b && inside(k) {
                0.0
            } else if inside(i) && inside(k) {
                -basin
            } else {
                0.01
            });
        }
    }
    let mut film = film_of(n, 0.01, &heights, FilmEdge::Open, rain, most);
    for k in a..b {
        for i in a..b {
            assert!(film.set_initial_depth(i, k, ((basin * 1e3 - 0.1) * MM) as i64));
        }
    }
    let (mut seen, mut deepest, mut end) = (Seen::default(), 0, String::from("ran"));
    for f in 0..90 {
        if let Err(why) = frame(&mut film, &mut seen) {
            end = format!("frame {f}: {why}");
            break;
        }
        deepest = deepest.max(film.depths()[n / 2 + (n / 2) * n]);
    }
    println!(
        "SPILL|n={n}|rain={rain}|basin_mm={}|deep_mm={:.2}|local={}|{}|{end}",
        basin * 1e3,
        deepest as f64 / MM,
        seen.local,
        times(&seen)
    );
}

/// A trench one cell wide and 64 cells of 1 cm long, `depth` deep, over a bed falling by `slope`
/// to a drop at its end, its first eight cells filled up to the brim before every frame
fn channel(depth: f64, slope: f64, most: u32) {
    let (n, l) = (64_usize, 0.01);
    let mut heights: Vec<f64> = (0..n).map(|i| (n - i) as f64 * l * slope).collect();
    heights.push(-3.9);
    let mut film = film_of(n + 1, l, &heights, FilmEdge::Closed, 0.0, most);
    let brim = (depth * 1e3 * MM) as i64;
    for i in 0..n {
        assert!(film.set_initial_depth(i, 0, brim));
    }
    let (mut seen, mut end) = (Seen::default(), String::from("ran"));
    for f in 0..240 {
        for i in 0..8 {
            let short = (brim - film.depths()[i]) as f64 / (MM * 1e3);
            if short > 0.0 {
                film.deposit(fx((i as f64 + 0.5) * l), fx(l / 2.0), fx(short * l * l));
            }
        }
        if let Err(why) = frame(&mut film, &mut seen) {
            end = format!("frame {f}: {why}");
            break;
        }
    }
    println!(
        "CHANNEL|depth_mm={}|slope={slope}|cell8_mm={:.2}|cell32_mm={:.2}|catch_mm={:.0}|local={}|{}|{end}",
        depth * 1e3,
        film.depths()[8] as f64 / MM,
        film.depths()[32] as f64 / MM,
        film.depths()[n] as f64 / MM,
        seen.local,
        times(&seen)
    );
}
