//! Step time of a water film as the bindings' `addWaterFilm` makes it, by cell side, grid
//! and scene: under the default solver (8 world substeps per step), timed over world steps
//! of 1/60 s after 30 warm-up steps. Prints one line per case:
//!
//!   FILM|scene=<s>|cell_mm=<l>|grid=<nx>x<nz>|own=<k>|local=<m>|median_ms=<t>|max_ms=<t>|frames=<f>
//!
//! `own` is the film's substeps in one world substep, `local` the most local substeps of
//! one of them (deep flow and overfalls), 1 when no face needs them. Scenes:
//!
//! - `dry`: a slope with no water
//! - `rain`: 100 mm/h on the slope, running off over the open edge
//! - `pool`: a basin 5 mm deep that holds standing water, fed by the rain
//! - `spill`: the basin full, spilling over its low side to a floor below
//! - `channel`: a trench 5 mm deep along the slope, fed at its upper end by a pour per step
//!
//! A step the film refuses ends the case with `refused=<frame>`.
//!
//! Run with `cargo run --release --example water_film_step_time [side of the grid]`
//! (default 32).
//!
//! Author: Moroya Sakamoto

use alice_physics_core::math::Fix128;
use alice_physics_core::solver::{PhysicsWorld, SolverConfig};
use alice_physics_core::water_film::{FilmBed, FilmConfig, FilmEdge, FilmScheme, WaterFilm};
use std::time::Instant;

fn fx(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

/// The bed height (m) of cell `(i, k)` of an `n × n` grid of side `l`
fn bed(scene: &str, i: usize, k: usize, n: usize, l: f64) -> f64 {
    let fall = (n - i) as f64 * l * 0.05;
    let inside = |x: usize| x >= n / 4 && x < 3 * n / 4;
    match scene {
        "pool" if inside(i) && inside(k) => -0.005,
        "pool" => 0.0,
        // a basin 5 mm deep whose rim is lowest at its far end, the floor below that
        "spill" if i >= 3 * n / 4 => -0.02,
        "spill" if inside(i) && inside(k) => -0.005,
        "spill" if inside(k) => 0.0,
        "spill" => 0.01,
        "channel" if k == n / 2 || k + 1 == n / 2 => fall - 0.005,
        _ => fall,
    }
}

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(32);
    for l in [0.001, 0.01] {
        for scene in ["dry", "rain", "pool", "spill", "channel"] {
            run(scene, n, l);
        }
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "the measured quantity is wall-clock time; nothing of the simulation reads it"
)]
fn run(scene: &str, n: usize, l: f64) {
    let mut w = PhysicsWorld::new(SolverConfig::default());
    let mut heights = Vec::with_capacity(n * n);
    for k in 0..n {
        for i in 0..n {
            heights.push(fx(bed(scene, i, k, n, l)));
        }
    }
    let bed =
        FilmBed::from_heights(n, n, fx(l), (Fix128::ZERO, Fix128::ZERO), &heights, 1).expect("bed");
    let mut config = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Open);
    config.gravity = -w.config.gravity.y;
    config.max_local_substeps = 256;
    if scene != "dry" {
        config.rain = FilmConfig::rain_mm_per_hour(fx(100.0));
    }
    let mut film = WaterFilm::new(config, bed).expect("film");
    let dt = fx(1.0 / 60.0);
    let own = film
        .subcycles(dt.div_int(w.config.substeps as i64))
        .expect("substeps");
    let area = fx(l * l);
    if scene == "pool" || scene == "spill" {
        for k in n / 4..3 * n / 4 {
            for i in n / 4..3 * n / 4 {
                let at = |c: usize| fx((c as f64 + 0.5) * l);
                film.deposit(at(i), at(k), area * fx(0.0049));
            }
        }
    }
    let index = w.add_participant_typed(film).expect("registered");
    let mut local = 0;
    let mut ms: Vec<f64> = Vec::new();
    let mut refused = None;
    for frame in 0..150 {
        let access = w.with_participant_mut::<WaterFilm, _>(index, |f| {
            if scene == "channel" {
                f.deposit(
                    fx(0.5 * l),
                    fx((n as f64 / 2.0 + 0.5) * l),
                    area * fx(0.001),
                );
            }
        });
        access.expect("the film");
        #[allow(
            clippy::disallowed_methods,
            reason = "timing harness: the wall clock times the frames and never feeds the simulation"
        )]
        let t = Instant::now();
        if w.step(dt).is_err() {
            refused = Some(frame);
            break;
        }
        let took = t.elapsed().as_secs_f64() * 1e3;
        local = local.max(
            w.with_participant_mut::<WaterFilm, _>(index, |f| f.last_local_substeps())
                .expect("the film"),
        );
        if frame >= 30 {
            ms.push(took);
        }
    }
    ms.sort_by(f64::total_cmp);
    let (median, max) = match (ms.get(ms.len() / 2), ms.last()) {
        (Some(a), Some(b)) => (*a, *b),
        _ => (f64::NAN, f64::NAN),
    };
    let end = refused.map_or_else(String::new, |f| format!("|refused={f}"));
    println!(
        "FILM|scene={scene}|cell_mm={}|grid={n}x{n}|own={own}|local={local}|median_ms={median:.3}|max_ms={max:.3}|frames={}{end}",
        l * 1e3,
        ms.len()
    );
}
