//! Wall time of the steps of a melting box and of its surface, printed as `MELT|...` lines,
//! `MELT-CUBE|...` for a single cube, `MELT-SOLID|...` and `MELT-LIQUID|...` for a box in which
//! nothing melts: every cell of it has a temperature that drives heat, one that melts has none.
//!
//! The work an entrance charges for a box is a number of units for each cell, for each cell at a
//! held wall and for each step. This program measures boxes that differ in those numbers and in
//! what melts, so that the weights can be taken from times and not from a guess. The boxes of
//! the `MELT-OTHER|...` lines are not for the fit: they show whether it holds for other sizes.
//!
//! Run: `cargo run --release --example melting_box_step_time`

use std::time::Instant;

use alice_physics_core::melting_box::{HeatProperties, MeltingBoxConfig, MeltingBoxParticipant};
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld};

/// World steps timed in each scene.
const STEPS: usize = 200;

fn now() -> Instant {
    #[expect(
        clippy::disallowed_methods,
        reason = "timing harness: this program measures wall time; nothing it steps reads the clock"
    )]
    let t = Instant::now();
    t
}

/// Sorted times: the median and the 95th percentile.
fn middle_and_high(mut times: Vec<f64>) -> (f64, f64) {
    times.sort_by(f64::total_cmp);
    (times[times.len() / 2], times[times.len() * 95 / 100])
}

/// Time one scene: cells, held walls and steps of the box in a world step.
fn scene(
    (cells, held, each): ([usize; 3], usize, i64),
    name: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let int = Fix128::from_int;
    let mut temperatures = Vec::new();
    for z in 0..cells[2] {
        for y in 0..cells[1] {
            for x in 0..cells[0] {
                // solid along the edges too, so that it spans the box; the rest is warm
                let lump = (x / 2 + y / 2 + z / 2) % 2 == 0;
                let ice = match name {
                    "MELT-CUBE" => [x, y, z].iter().zip(cells).all(|(i, n)| {
                        // at least the 8 cells a solid has to span
                        let wide = (n / 2).max(8);
                        ((n - wide) / 2..(n + wide) / 2).contains(i)
                    }),
                    "MELT-OTHER" => z < (cells[2] / 2).max(8),
                    _ => lump,
                };
                temperatures.push(int(match (name, ice) {
                    ("MELT-SOLID", true) => -400,
                    ("MELT-SOLID", false) => -300,
                    ("MELT-LIQUID", true) => 300,
                    ("MELT-LIQUID", false) => 400,
                    (_, true) => -5,
                    (_, false) => 18,
                }));
            }
        }
    }
    let mut walls = [None; 6];
    for (k, wall) in walls.iter_mut().enumerate().take(held) {
        *wall = Some(int(if k % 2 == 0 { 30 } else { -10 }));
    }
    let mut melting = MeltingBoxParticipant::new(&MeltingBoxConfig {
        cells,
        cell: Fix128::from_ratio(2, 1000),
        solid: HeatProperties {
            conductivity: Fix128::from_ratio(22, 10),
            capacity: int(1_930_000),
        },
        liquid: HeatProperties {
            conductivity: Fix128::from_ratio(6, 10),
            capacity: int(4_190_000),
        },
        latent_heat: int(306_000_000),
        melting_point: Fix128::ZERO,
        pace: Fix128::ONE,
        walls,
        temperatures,
    })?;
    let mut drawn = Vec::with_capacity(STEPS);
    let mut triangles = 0;
    for _ in 0..STEPS {
        let start = now();
        triangles = melting.surface().triangles.len();
        drawn.push((now() - start).as_secs_f64() * 1e6);
    }
    melting.warm(
        alice_physics_core::Vec3Fix::ZERO,
        Fix128::from_ratio(4, 1000),
        Fix128::ONE,
    )?;
    let h = melting.step_length() * int(each);
    let mut world = PhysicsWorld::new(PhysicsConfig::default());
    let index = world
        .add_participant_typed(melting)
        .map_err(|e| format!("register: {e:?}"))?;
    let mut times = Vec::with_capacity(STEPS);
    for _ in 0..STEPS {
        let start = now();
        world.step(h).map_err(|e| format!("step: {e:?}"))?;
        times.push((now() - start).as_secs_f64() * 1e6 / each as f64);
    }
    let (steps, half) = world
        .with_participant_mut::<MeltingBoxParticipant, _>(index, |b| {
            let part = |s: &&Fix128| !s.is_zero() && **s != Fix128::ONE;
            (b.steps(), b.solid().iter().filter(part).count())
        })
        .map_err(|e| format!("{e:?}"))?;
    if steps != STEPS as u64 * each as u64 {
        return Err(format!("{cells:?} took {steps} steps").into());
    }
    let all: usize = cells.iter().product();
    let at_walls: usize = (0..held).map(|k| all / cells[k / 2]).sum();
    let ((median, p95), (draw, draw_p95)) = (middle_and_high(times), middle_and_high(drawn));
    println!(
        "{name}|{}x{}x{}|each={each}|cells={all}|at_walls={at_walls}|melting={half}|median={median:.2}|p95={p95:.2}|triangles={triangles}|surface={draw:.2}|surface_p95={draw_p95:.2}",
        cells[0], cells[1], cells[2],
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // cells along x, y and z, how many walls are held, steps of the box in each world step; then
    // boxes with one cube of half their width, at least 8 cells, instead of small lumps, and boxes all solid
    // or all liquid
    let scenes: [([usize; 3], usize, i64); 20] = [
        ([8, 8, 8], 0, 1),
        ([8, 8, 8], 6, 1),
        ([8, 8, 8], 0, 50),
        ([8, 8, 8], 6, 50),
        ([8, 8, 12], 0, 1),
        ([8, 8, 12], 6, 1),
        ([24, 8, 8], 0, 1),
        ([24, 8, 8], 6, 1),
        ([8, 24, 8], 6, 1),
        ([8, 8, 24], 6, 1),
        ([12, 12, 12], 0, 10),
        ([12, 12, 12], 6, 10),
        ([16, 16, 16], 0, 1),
        ([16, 16, 16], 6, 1),
        ([16, 16, 16], 0, 10),
        ([16, 16, 16], 6, 10),
        ([24, 24, 8], 2, 1),
        ([24, 24, 24], 0, 1),
        ([24, 24, 24], 6, 1),
        ([24, 24, 24], 6, 4),
    ];
    let others = [
        ([12, 12, 12], 0, 50),
        ([12, 12, 12], 6, 50),
        ([16, 16, 16], 0, 1),
        ([16, 16, 16], 6, 1),
        ([24, 24, 24], 0, 1),
        ([24, 24, 24], 6, 1),
    ];
    let lumps = scenes.into_iter().map(|s| (s, "MELT"));
    let rest = ["MELT-CUBE", "MELT-SOLID", "MELT-LIQUID"]
        .into_iter()
        .flat_map(|name| others.into_iter().map(move |s| (s, name)));
    // the lower half solid, at least 8 cells, in sizes the weights were not fitted to
    let new = [
        ([10, 10, 10], 0, 1),
        ([10, 10, 10], 6, 1),
        ([8, 9, 10], 0, 1),
        ([8, 9, 10], 6, 1),
        ([10, 14, 18], 3, 20),
        ([20, 9, 16], 6, 1),
        ([18, 18, 16], 0, 5),
        ([9, 11, 20], 6, 50),
    ];
    let new = new.into_iter().map(|s| (s, "MELT-OTHER"));
    let mut refused = 0;
    for (one, name) in lumps.chain(rest).chain(new) {
        // a scene that fails is named, and the others are still measured
        if let Err(why) = scene(one, name) {
            println!("REFUSED|{name}|{one:?}|{why}");
            refused += 1;
        }
    }
    if refused > 0 {
        return Err(format!("{refused} scenes were not measured").into());
    }
    Ok(())
}
