//! Step time and local substeps of a basin of depth `P` running over its low rim under heavy
//! rain, for grids of 1 cm cells (a measurement, not part of the crate).

use alice_physics_core::math::Fix128;
use alice_physics_core::solver::{PhysicsWorld, SolverConfig};
use alice_physics_core::water_film::{FilmBed, FilmConfig, FilmEdge, FilmScheme, WaterFilm};
use std::time::Instant;

fn main() {
    let fx = Fix128::from_f64;
    for open in [false, true] {
        letter(fx, open);
    }
    for depth in [0.01, 0.015, 0.02] {
        for slope in [0.0, 0.001, 0.01, 0.05] {
            channel(fx, depth, slope);
        }
    }
    for n in [40_usize, 64] {
        for rain in [100.0, 1000.0, 3000.0, 6000.0, 10000.0] {
            for basin in [0.001, 0.002, 0.003, 0.004, 0.005, 0.01] {
                scan(fx, n, rain, basin);
            }
        }
    }
}

#[allow(
    clippy::disallowed_methods,
    reason = "timing harness: the wall clock times the frames and never feeds the simulation"
)]
fn scan(fx: fn(f64) -> Fix128, n: usize, rain: f64, basin: f64) {
    let l = 0.01;
    let (a, b) = (n / 4, 3 * n / 4);
    let inside = |x: usize| x >= a && x < b;
    let mut heights = Vec::with_capacity(n * n);
    for k in 0..n {
        for i in 0..n {
            heights.push(fx(if i > b {
                -0.02
            } else if i == b && inside(k) {
                0.0
            } else if inside(i) && inside(k) {
                -basin
            } else {
                0.01
            }));
        }
    }
    let mut w = PhysicsWorld::new(SolverConfig::default());
    let bed =
        FilmBed::from_heights(n, n, fx(l), (Fix128::ZERO, Fix128::ZERO), &heights, 1).expect("bed");
    let mut config = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Open);
    config.gravity = -w.config.gravity.y;
    config.rain = FilmConfig::rain_mm_per_hour(fx(rain));
    let mut film = WaterFilm::new(config, bed).expect("film");
    for k in a..b {
        for i in a..b {
            film.deposit(
                fx((i as f64 + 0.5) * l),
                fx((k as f64 + 0.5) * l),
                fx(l * l * (basin - 0.0001)),
            );
        }
    }
    let index = w.add_participant_typed(film).expect("registered");
    let (mut ms, mut local, mut deepest, mut stop) = (Vec::new(), 0, 0, None);
    for frame in 0..90 {
        let t = Instant::now();
        if w.step(fx(1.0 / 60.0)).is_err() {
            stop = Some(frame);
            break;
        }
        let took = t.elapsed().as_secs_f64() * 1e3;
        let (c, d) = w
            .with_participant_mut::<WaterFilm, _>(index, |f| {
                (f.last_local_substeps(), f.depths()[n / 2 + (n / 2) * n])
            })
            .expect("the film");
        if frame >= 60 {
            local = local.max(c);
            deepest = deepest.max(d);
            ms.push(took);
        }
        if took > 400.0 {
            stop = Some(frame);
            break;
        }
    }
    ms.sort_by(f64::total_cmp);
    println!(
        "SCAN|n={n}|rain={rain}|basin_mm={}|local={local}|deep_mm={:.2}|median_ms={:.2}|max_ms={:.2}|frames={}|stop={stop:?}",
        basin * 1e3,
        deepest as f64 / 4_294_967.296,
        ms.get(ms.len() / 2).copied().unwrap_or(f64::NAN),
        ms.last().copied().unwrap_or(f64::NAN),
        ms.len()
    );
}

/// Distance (m) of a point to the segment from `p` to `q`
fn distance(x: f64, z: f64, p: (f64, f64), q: (f64, f64)) -> f64 {
    let (dx, dz) = (q.0 - p.0, q.1 - p.1);
    let t = (((x - p.0) * dx + (z - p.1) * dz) / (dx * dx + dz * dz)).clamp(0.0, 1.0);
    let (ex, ez) = (x - p.0 - t * dx, z - p.1 - t * dz);
    (ex * ex + ez * ez).sqrt()
}

/// The letter A as a trench 10 mm deep in 60 x 44 cells of 5 mm, 300 mm/h on slopes that run
/// to it; one line per second of the largest local count and the deepest trench cell
fn letter(fx: fn(f64) -> Fix128, open: bool) {
    let (nx, nz, l) = (60_usize, 44_usize, 0.005);
    let at = |a: f64, b: f64| (a * l, b * l);
    let strokes = [
        (at(14.0, 38.0), at(30.0, 6.0)),
        (at(30.0, 6.0), at(46.0, 38.0)),
        (at(20.5, 25.0), at(39.5, 25.0)),
    ];
    let mut heights = Vec::new();
    let mut trench = Vec::new();
    for k in 0..nz {
        for i in 0..nx {
            let (x, z) = ((i as f64 + 0.5) * l, (k as f64 + 0.5) * l);
            let d = strokes
                .iter()
                .map(|s| distance(x, z, s.0, s.1))
                .fold(f64::INFINITY, f64::min);
            // open: level ground around the letter, so that the full trench runs over the edge
            let slope = if open { 0.0 } else { 0.4 };
            trench.push(d <= 0.0075);
            heights.push(fx(if d <= 0.0075 {
                -0.01
            } else {
                slope * (d - 0.0075)
            }));
        }
    }
    let mut w = PhysicsWorld::new(SolverConfig::default());
    let bed = FilmBed::from_heights(nx, nz, fx(l), (Fix128::ZERO, Fix128::ZERO), &heights, 1)
        .expect("bed");
    let edge = if open {
        FilmEdge::Open
    } else {
        FilmEdge::Closed
    };
    let mut config = FilmConfig::water(FilmScheme::DiffusionWave, edge);
    config.gravity = -w.config.gravity.y;
    config.rain = FilmConfig::rain_mm_per_hour(fx(300.0));
    let film = WaterFilm::new(config, bed).expect("film");
    for l in [0.001, 0.002, 0.005, 0.01] {
        let bed =
            FilmBed::from_heights(1, 1, fx(l), (Fix128::ZERO, Fix128::ZERO), &heights[..1], 1)
                .expect("bed");
        let own = WaterFilm::new(config, bed)
            .expect("film")
            .subcycles(Fix128::from_ratio(1, 480));
        println!("OWN|cell_mm={}|own={own:?}", l * 1e3);
    }
    let index = w.add_participant_typed(film).expect("registered");
    let (mut local, mut deep) = (0, 0);
    for frame in 1..=1200 {
        if let Err(e) = w.step(fx(1.0 / 60.0)) {
            println!("LETTER|open={open}|stop={frame}|{e}");
            return;
        }
        let (c, d) = w
            .with_participant_mut::<WaterFilm, _>(index, |f| {
                let deep = (0..trench.len()).filter(|c| trench[*c]);
                let deep = deep.map(|c| f.depths()[c]).max();
                (f.last_local_substeps(), deep.unwrap_or(0))
            })
            .expect("the film");
        local = local.max(c);
        deep = deep.max(d);
        if frame % 60 == 0 {
            let mm = deep as f64 / 4_294_967.296;
            println!(
                "LETTER|open={open}|s={}|local={local}|deep_mm={mm:.3}",
                frame / 60
            );
            local = 0;
        }
    }
}

/// A trench one cell wide and 64 cells of 1 cm long, `depth` deep, over a bed falling by `slope`
/// to a drop at its end, its first eight cells filled up to the brim before every step
#[allow(
    clippy::disallowed_methods,
    reason = "timing harness: the wall clock times the frames and never feeds the simulation"
)]
fn channel(fx: fn(f64) -> Fix128, depth: f64, slope: f64) {
    let (n, l) = (64_usize, 0.01);
    let mut heights: Vec<Fix128> = (0..n).map(|i| fx((n - i) as f64 * l * slope)).collect();
    heights.push(fx(-0.1));
    let mut w = PhysicsWorld::new(SolverConfig::default());
    let origin = (Fix128::ZERO, Fix128::ZERO);
    let bed = FilmBed::from_heights(n + 1, 1, fx(l), origin, &heights, 1).expect("bed");
    let mut config = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed);
    config.gravity = -w.config.gravity.y;
    let mut film = WaterFilm::new(config, bed).expect("film");
    let half = fx(l / 2.0);
    for i in 0..n {
        film.deposit(fx((i as f64 + 0.5) * l), half, fx(depth * l * l));
    }
    let index = w.add_participant_typed(film).expect("registered");
    let (mut ms, mut local, mut stop) = (Vec::new(), 0, None);
    let (mut head, mut mid) = (0.0, 0.0);
    for frame in 0..240 {
        w.with_participant_mut::<WaterFilm, _>(index, |f| {
            for i in 0..8 {
                let short = depth - f.depths()[i] as f64 / 4_294_967_296.0;
                if short > 0.0 {
                    f.deposit(fx((i as f64 + 0.5) * l), half, fx(short * l * l));
                }
            }
        })
        .expect("the film");
        let t = Instant::now();
        if w.step(fx(1.0 / 60.0)).is_err() {
            stop = Some(frame);
            break;
        }
        ms.push(t.elapsed().as_secs_f64() * 1e3);
        w.with_participant_mut::<WaterFilm, _>(index, |f| {
            local = local.max(f.last_local_substeps());
            head = f.depths()[8] as f64 / 4_294_967.296;
            mid = f.depths()[32] as f64 / 4_294_967.296;
        })
        .expect("the film");
    }
    ms.sort_by(f64::total_cmp);
    println!(
        "CHANNEL|depth_mm={}|slope={slope}|local={local}|cell8_mm={head:.2}|cell32_mm={mid:.2}|median_ms={:.2}|max_ms={:.2}|stop={stop:?}",
        depth * 1e3,
        ms.get(ms.len() / 2).copied().unwrap_or(f64::NAN),
        ms.last().copied().unwrap_or(f64::NAN)
    );
}
