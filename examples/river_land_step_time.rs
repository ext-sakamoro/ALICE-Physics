//! Time of one step of a land with rivers (`river_land::RiverLandParticipant`) in a world of its
//! own, by the number of cells and the kind of land, and the time of its water, which a page asks
//! for outside the steps.
//!
//! The way of the water costs the more, the more often a queue has to sort: rough land with lakes,
//! level land under the sea, a slope, and a land that rises and stands still are timed.
//!
//! Run: `cargo run --release --example river_land_step_time`

use alice_physics_core::river_land::{RiverLandConfig, RiverLandParticipant};
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld};
use std::time::Instant;

/// World steps timed in each scene
const STEPS: usize = 60;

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

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Lakes,
    Level,
    Slope,
    Standing,
}

fn land(kind: Kind, [nx, nz]: [usize; 2]) -> RiverLandConfig {
    let int = Fix128::from_int;
    let ratio = Fix128::from_ratio;
    let mut n: i64 = 1;
    let heights = (0..nx * nz)
        .map(|i| {
            n = n * 48_271 % 2_147_483_647;
            let bump = ratio(n % 1000, 1000);
            match kind {
                Kind::Lakes => bump * int(200),
                Kind::Level => Fix128::ZERO,
                Kind::Slope => int((i % nx) as i64 * 5) + bump,
                Kind::Standing => bump,
            }
        })
        .collect();
    let rises = kind == Kind::Standing;
    RiverLandConfig {
        cells: [nx, nz],
        cell: int(100),
        // the other three keep their form while they are timed
        erodibility: if rises {
            ratio(7, 10_000)
        } else {
            ratio(1, 1_000_000_000)
        },
        area_exponent: ratio(4, 10),
        creep: ratio(1, 100_000),
        uplift: if rises { ratio(1, 1000) } else { Fix128::ZERO },
        years_per_step: int(2000),
        pace: int(2000),
        open: [true, true, true, false],
        sea: if kind == Kind::Level {
            int(10)
        } else {
            Fix128::ZERO
        },
        heights,
    }
}

/// Time one scene: steps of the land in a world step.
fn scene(kind: Kind, cells: [usize; 2], each: i64) -> Result<(), Box<dyn std::error::Error>> {
    let mut world = PhysicsWorld::new(PhysicsConfig::default());
    let index = world
        .add_participant_typed(RiverLandParticipant::new(&land(kind, cells))?)
        .map_err(|e| format!("register: {e:?}"))?;
    let mut step = |seconds: i64| {
        let start = now();
        world
            .step(Fix128::from_int(seconds))
            .map_err(|e| format!("step: {e:?}"))?;
        let took = (now() - start).as_secs_f64() * 1e6;
        // the water of the new land is asked for only here, so a step always works it out itself
        let (water, wet) = world
            .with_participant_mut::<RiverLandParticipant, _>(index, |l| {
                let own = l.clone();
                let start = now();
                let levels = own.water_levels();
                let took = (now() - start).as_secs_f64() * 1e6;
                let wet = levels.iter().zip(own.heights()).filter(|(w, z)| w > z);
                (took, wet.count())
            })
            .map_err(|e| format!("{e:?}"))?;
        Ok::<_, String>((took, water, wet))
    };
    if kind == Kind::Standing {
        // until its valleys have formed
        step(250)?;
    }
    let (mut times, mut waters, mut wet) = (Vec::new(), Vec::new(), 0);
    for _ in 0..STEPS {
        let (took, water, under) = step(each)?;
        times.push(took / each as f64);
        waters.push(water);
        wet = under;
    }
    let count = cells[0] * cells[1];
    let as_meant = match kind {
        Kind::Lakes => wet * 20 > count,
        Kind::Level => wet == count,
        Kind::Slope | Kind::Standing => wet * 10 < count,
    };
    if !as_meant {
        return Err(format!("{wet} of {count} cells are under water").into());
    }
    let ((median, p95), (water, water_p95)) = (middle_and_high(times), middle_and_high(waters));
    println!(
        "RIVER|{kind:?}|nx={}|nz={}|each={each}|wet={wet}|median={median:.2}|p95={p95:.2}|water={water:.2}|water_p95={water_p95:.2}",
        cells[0], cells[1]
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut refused = 0;
    for cells in [
        [2, 2],
        [8, 8],
        [16, 16],
        [32, 32],
        [64, 64],
        // not for the fit: they show whether it holds for other sizes
        [24, 24],
        [128, 20],
        [128, 32],
    ] {
        for kind in [Kind::Lakes, Kind::Level, Kind::Slope, Kind::Standing] {
            // four cells on open edges can hold no lake
            if kind == Kind::Lakes && cells == [2, 2] {
                continue;
            }
            for each in [1, 5] {
                // a scene that fails is named, and the others are still measured
                if let Err(why) = scene(kind, cells, each) {
                    println!("REFUSED|{kind:?}|{cells:?}|{each}|{why}");
                    refused += 1;
                }
            }
        }
    }
    if refused > 0 {
        return Err(format!("{refused} scenes were not measured").into());
    }
    Ok(())
}
