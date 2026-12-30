//! What a gas step of [`GasTubeParticipant`] costs, by the number of cells and by the gas: Sod's
//! tube, a hot cell in a gas at rest, and two halves that part or are blown against a wall, which
//! need many second tries.
//!
//! One line a tube: over single gas steps the median and the 95th percentile in microseconds, the
//! number of second tries, and the median by cell and by cell and try in nanoseconds.
//!
//! ```text
//! cargo run --release --example gas_tube_step_time
//! ```

use std::time::Instant;

use alice_physics_core::euler_fv::Primitive;
use alice_physics_core::gas_tube::{GasTubeConfig, GasTubeParticipant};
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld};

const STEPS: usize = 300;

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
        for cells in [64_usize, 128, 256, 512] {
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
            let mut times = Vec::with_capacity(STEPS);
            let mut second = 0;
            for step in 0..STEPS {
                let dt = world
                    .with_participant_mut::<GasTubeParticipant, _>(index, |g| {
                        if heat > 0 && step % 20 == 0 {
                            // refused when the gas in the cell is too thin: then it runs on as it is
                            let _ = g.heat(cells / 2, Fix128::from_int(heat));
                        }
                        second = g.second_tries();
                        g.next_step() - g.owed()
                    })
                    .map_err(|e| format!("{e:?}"))?;
                if dt <= Fix128::ZERO {
                    break;
                }
                let start = now();
                world.step(dt).map_err(|e| format!("step: {e:?}"))?;
                times.push((now() - start).as_secs_f64() * 1e6);
            }
            times.sort_by(f64::total_cmp);
            let (n, median) = (times.len(), times[times.len() / 2]);
            let sum: f64 = times.iter().sum();
            println!(
                "GAS|{name}|cells={cells}|steps={n}|second={second}|median={median:.1}|p95={:.1}|ns_per_cell={:.0}|ns_per_cell_try={:.0}",
                times[n * 95 / 100],
                median * 1e3 / cells as f64,
                sum * 1e3 / ((n as f64 + second as f64) * cells as f64)
            );
        }
    }
    Ok(())
}
