//! What a gas step of [`GasTubeParticipant`] costs, by the number of cells and by the gas: Sod's
//! tube, a hot cell in a gas at rest, and two halves that part or are blown against a wall, which
//! need many second tries.
//!
//! One line for each tube and each way of stepping the world, by one gas step or by about 100 at
//! once. `steps` and `second` are the gas steps and second tries timed, `median` and `p95` the
//! time of a gas step in microseconds: of world steps, each divided by the gas steps in it.
//! `ns_per_cell` is that median by cell, `ns_per_cell_try` the mean over all tries by cell.
//! Comparing the two ways shows what belongs to the world step and what to the gas step.
//!
//! ```text
//! cargo run --release --example gas_tube_step_time
//! ```

use std::time::Instant;

use alice_physics_core::euler_fv::Primitive;
use alice_physics_core::gas_tube::{GasTubeConfig, GasTubeParticipant};
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld};

/// Gas steps in a world step, and how many such world steps are timed.
const WAYS: [(i64, usize); 2] = [(1, 300), (100, 20)];

fn now() -> Instant {
    #[expect(
        clippy::disallowed_methods,
        reason = "timing harness: this program measures wall time; nothing it steps reads the clock"
    )]
    let t = Instant::now();
    t
}

/// A gas by its name: gamma, the two halves as `(density, speed, pressure)` in quarters, and the
/// energy put into the middle cell before every 20th step.
type Gas = (&'static str, (i64, i64), [i64; 3], [i64; 3], i64);

const GASES: [Gas; 4] = [
    ("sod", (7, 5), [8, 0, 8], [1, 0, 1], 0),
    ("hot", (7, 5), [4, 0, 4], [4, 0, 4], 100),
    ("blown", (3, 1), [4, 16, 4], [4, 0, 4], 0),
    ("parting", (3, 1), [4, -12, 4], [4, 12, 4], 0),
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for (name, gamma, left, right, heat) in GASES {
        let lengths = [4_usize, 8, 16, 32, 64, 128, 256, 512];
        for (cells, (at_once, rounds)) in lengths.into_iter().flat_map(|c| WAYS.map(|w| (c, w))) {
            let part = |k: i64| Fix128::from_ratio(k, 4);
            let gas = (0..cells)
                .map(|i| if 2 * i < cells { left } else { right })
                .map(|[rho, u, p]| Primitive {
                    rho: part(rho),
                    u: part(u),
                    p: part(p),
                })
                .collect();
            let tube = GasTubeParticipant::new(&GasTubeConfig {
                cell: Fix128::from_ratio(1, cells as i64),
                speed: Fix128::ONE,
                gamma: Fix128::from_ratio(gamma.0, gamma.1),
                open_left: false,
                open_right: false,
                gas,
            })?;
            let mut world = PhysicsWorld::new(PhysicsConfig::default());
            let index = world
                .add_participant_typed(tube)
                .map_err(|e| format!("register: {e:?}"))?;
            let mut times = Vec::with_capacity(rounds);
            let mut tries = 0;
            let mut sum = 0.0;
            let mut all_steps = 0;
            for round in 0..rounds {
                let (dt, before) = world
                    .with_participant_mut::<GasTubeParticipant, _>(index, |g| {
                        if heat > 0 && (at_once > 1 || round % 20 == 0) {
                            // refused when the gas in the cell is too thin: then it runs on as it is
                            let _ = g.heat(cells / 2, Fix128::from_int(heat));
                        }
                        let dt = g.next_step() * Fix128::from_int(at_once) - g.owed();
                        (dt, (g.steps(), g.second_tries()))
                    })
                    .map_err(|e| format!("{e:?}"))?;
                if dt <= Fix128::ZERO {
                    break;
                }
                let start = now();
                world.step(dt).map_err(|e| format!("step: {e:?}"))?;
                let took = (now() - start).as_secs_f64() * 1e6;
                let (steps, second) = world
                    .with_participant_mut::<GasTubeParticipant, _>(index, |g| {
                        (g.steps() - before.0, g.second_tries() - before.1)
                    })
                    .map_err(|e| format!("{e:?}"))?;
                // a gas that stopped in this step did part of the work without a count
                if steps == 0 {
                    break;
                }
                times.push(took / steps as f64);
                sum += took;
                tries += steps + second;
                all_steps += steps;
            }
            times.sort_by(f64::total_cmp);
            if times.is_empty() {
                return Err(format!("{name} with {cells} cells took no step").into());
            }
            let (n, median) = (times.len(), times[times.len() / 2]);
            println!(
                "GAS|{name}|cells={cells}|at_once={at_once}|worlds={n}|steps={all_steps}|second={}|median={median:.1}|p95={:.1}|ns_per_cell={:.0}|ns_per_cell_try={:.0}",
                tries - all_steps,
                times[n * 95 / 100],
                median * 1e3 / cells as f64,
                sum * 1e3 / (tries as f64 * cells as f64)
            );
        }
    }
    Ok(())
}
