//! Which scenes the film law refuses, and why: basins that fill under a running edge, basins
//! that run over, channels and a letter (a measurement, not part of the crate). The film is
//! driven as a world with 8 substeps drives it: 8 advances of 1/480 s per frame.

use alice_physics_core::math::Fix128;
use alice_physics_core::water_film::{FilmBed, FilmConfig, FilmEdge, FilmScheme, WaterFilm};
use std::time::Instant;

const MM: f64 = 4_294_967.296;

fn main() {
    // a wide edge: less than 1 mm of water over it
    filling("wide", 0, 300.0, 0.0);
    // the ground gathered into an outlet
    filling("outlet", 4, 10.0, 0.0);
    for cells in [1, 2] {
        for rain in [100.0, 300.0] {
            filling("outlet", cells, rain, 0.0);
        }
    }
    // a jug over the upper level, one pour per frame into one cell
    for ml_per_s in [5.0, 20.0, 50.0, 200.0] {
        filling("wide", 0, 0.0, ml_per_s);
    }
    for (open, fill, rain) in [
        (false, 0.0, 300.0),
        (true, 0.0, 300.0),
        (true, 0.0099, 300.0),
        (true, 0.0099, 1000.0),
    ] {
        letter(open, fill, rain);
    }
    for depth in [0.01, 0.015, 0.02] {
        for slope in [0.0, 0.001, 0.01, 0.05] {
            channel(depth, slope);
        }
    }
    for n in [40_usize, 64] {
        for rain in [100.0, 1000.0, 3000.0, 6000.0, 10000.0] {
            for basin in [0.001, 0.002, 0.003, 0.004, 0.005, 0.01] {
                spill(n, rain, basin);
            }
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

fn times(seen: &mut Seen) -> String {
    seen.ms.sort_by(f64::total_cmp);
    let mid = seen.ms.get(seen.ms.len() / 2).copied().unwrap_or(f64::NAN);
    let last = seen.ms.last().copied().unwrap_or(f64::NAN);
    format!(
        "frames={}|median_ms={mid:.2}|max_ms={last:.2}",
        seen.ms.len()
    )
}

/// A closed basin 5 cm below an upper level, filled to 5 mm under the edge at the start, until
/// it stands 5 mm over the edge. `outlet` 0: the upper level (20 cells deep, 64 wide) ends in
/// a straight edge. Otherwise 64 x 64 cells of ground fall by 2 % towards an outlet of that
/// many cells in a wall. `pour`: ml/s into one cell of the upper level, once per frame.
fn filling(name: &str, outlet: usize, rain: f64, pour: f64) {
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
    let mut film = film_of(nx, l, &heights, FilmEdge::Closed, rain, 1 << 12);
    for k in 0..nz {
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
        "FILLING|{name}|outlet={outlet}|rain={rain}|pour_ml_s={pour}|over_edge_mm={:.3}|over_edge_before_full_mm={:.3}|basin_over_edge_mm={level:.2}|local={}|{}|{end}",
        over as f64 / MM,
        before as f64 / MM,
        seen.local,
        times(&mut seen)
    );
}

/// A basin of depth `basin`, full, running over its low rim under heavy rain
fn spill(n: usize, rain: f64, basin: f64) {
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
    let mut film = film_of(n, 0.01, &heights, FilmEdge::Open, rain, 1 << 12);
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
        times(&mut seen)
    );
}

/// Distance (m) of a point to the segment from `p` to `q`
fn distance(x: f64, z: f64, p: (f64, f64), q: (f64, f64)) -> f64 {
    let (dx, dz) = (q.0 - p.0, q.1 - p.1);
    let t = (((x - p.0) * dx + (z - p.1) * dz) / (dx * dx + dz * dz)).clamp(0.0, 1.0);
    let (ex, ez) = (x - p.0 - t * dx, z - p.1 - t * dz);
    (ex * ex + ez * ez).sqrt()
}

/// The letter A as a trench 10 mm deep in 60 x 44 cells of 5 mm, filled `fill` deep at the
/// start; one line per second for 10 s. Closed: on slopes that run to it. Open: level ground
/// around it, so that the full trench runs over its rim to the edge of the grid.
fn letter(open: bool, fill: f64, rain: f64) {
    let (nx, nz, l) = (60_usize, 44_usize, 0.005);
    let at = |a: f64, b: f64| (a * l, b * l);
    let strokes = [
        (at(14.0, 38.0), at(30.0, 6.0)),
        (at(30.0, 6.0), at(46.0, 38.0)),
        (at(20.5, 25.0), at(39.5, 25.0)),
    ];
    let (mut heights, mut trench) = (Vec::new(), Vec::new());
    for k in 0..nz {
        for i in 0..nx {
            let (x, z) = ((i as f64 + 0.5) * l, (k as f64 + 0.5) * l);
            let d = strokes
                .iter()
                .map(|s| distance(x, z, s.0, s.1))
                .fold(f64::INFINITY, f64::min);
            let slope = if open { 0.0 } else { 0.4 };
            if d <= 0.0075 {
                trench.push(i + k * nx);
                heights.push(-0.01);
            } else {
                heights.push(slope * (d - 0.0075));
            }
        }
    }
    let edge = if open {
        FilmEdge::Open
    } else {
        FilmEdge::Closed
    };
    let mut film = film_of(nx, l, &heights, edge, rain, 1 << 12);
    for c in &trench {
        assert!(film.set_initial_depth(c % nx, c / nx, (fill * 1e3 * MM) as i64));
    }
    for s in 1..=10 {
        let (mut seen, mut deep, mut end) = (Seen::default(), 0, String::from("ran"));
        for f in 0..60 {
            if let Err(why) = frame(&mut film, &mut seen) {
                end = format!("frame {f}: {why}");
                break;
            }
            deep = trench
                .iter()
                .map(|c| film.depths()[*c])
                .max()
                .unwrap_or(0)
                .max(deep);
        }
        println!(
            "LETTER|open={open}|fill_mm={}|rain={rain}|s={s}|deep_mm={:.3}|local={}|{}|{end}",
            fill * 1e3,
            deep as f64 / MM,
            seen.local,
            times(&mut seen)
        );
        if end != "ran" {
            return;
        }
    }
}

/// A trench one cell wide and 64 cells of 1 cm long, `depth` deep, over a bed falling by `slope`
/// to a drop at its end, its first eight cells filled up to the brim before every frame
fn channel(depth: f64, slope: f64) {
    let (n, l) = (64_usize, 0.01);
    let mut heights: Vec<f64> = (0..n).map(|i| (n - i) as f64 * l * slope).collect();
    heights.push(-3.9);
    let mut film = film_of(n + 1, l, &heights, FilmEdge::Closed, 0.0, 1 << 12);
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
        times(&mut seen)
    );
}
