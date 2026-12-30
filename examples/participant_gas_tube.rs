//! A tube of gas as a world participant: a shock runs down a closed tube, a heat pulse sends a
//! blast after it, and in a second tube, open at both ends, a gas parts until it runs empty and
//! stops alone while the world goes on.
//!
//! The gas keeps its own clock: a frame of any length takes the whole gas steps that fit into it
//! and carries the rest over to the next frame.
//!
//! Run: `cargo run --example participant_gas_tube`

use alice_physics_core::euler_fv::Primitive;
use alice_physics_core::gas_tube::{
    GasPulseError, GasStop, GasTubeConfig, GasTubeError, GasTubeParticipant, GAS_TUBE_MAX_CELLS,
    GAS_TUBE_MAX_ENERGY, GAS_TUBE_MAX_PULSE, GAS_TUBE_MAX_PULSE_RISE, GAS_TUBE_MAX_START,
    GAS_TUBE_MAX_START_SPEED, GAS_TUBE_MIN_CELLS, GAS_TUBE_OBS_OWED, GAS_TUBE_OBS_SECOND_TRIES,
    GAS_TUBE_OBS_STEPS, GAS_TUBE_OBS_STOPPED, GAS_TUBE_PARTICIPANT_KIND,
};
use alice_physics_core::world_participant::Observed;
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld};

/// `n` cells in two halves of `(density, speed, pressure)`.
fn halves(n: usize, left: [Fix128; 3], right: [Fix128; 3]) -> Vec<Primitive> {
    (0..n)
        .map(|i| if 2 * i < n { left } else { right })
        .map(|[rho, u, p]| Primitive { rho, u, p })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (one, zero) = (Fix128::ONE, Fix128::ZERO);
    let shock = GasTubeConfig {
        cell: Fix128::from_ratio(1, 64),
        speed: one,
        gamma: Fix128::from_ratio(7, 5),
        open_left: false,
        open_right: false,
        gas: halves(
            64,
            [one, zero, one],
            [Fix128::from_ratio(1, 8), zero, Fix128::from_ratio(1, 10)],
        ),
    };
    let three = Fix128::from_int(3);
    let parting = GasTubeConfig {
        cell: Fix128::from_ratio(1, 512),
        gamma: three,
        open_left: true,
        open_right: true,
        gas: halves(16, [one, -three, one], [one, three, one]),
        ..shock.clone()
    };
    println!(
        "a tube has {GAS_TUBE_MIN_CELLS} to {GAS_TUBE_MAX_CELLS} cells, starts within 1/{GAS_TUBE_MAX_START} to {GAS_TUBE_MAX_START} and a speed of {GAS_TUBE_MAX_START_SPEED}, holds an energy of {GAS_TUBE_MAX_ENERGY}"
    );
    println!(
        "a pulse has an energy of at most {GAS_TUBE_MAX_PULSE} and lifts the pressure to at most {GAS_TUBE_MAX_PULSE_RISE} times the lowest"
    );
    let short = GasTubeConfig {
        gas: Vec::new(),
        ..shock.clone()
    };
    if let Err(why @ GasTubeError::Cells) = GasTubeParticipant::new(&short) {
        println!("no cells: {why}");
    }

    let mut world = PhysicsWorld::new(PhysicsConfig::default());
    let mut add = |config: &GasTubeConfig| -> Result<usize, String> {
        // a frame of more than 4096 gas steps is refused instead of run
        let gas = GasTubeParticipant::new(config)
            .map_err(|e| e.to_string())?
            .with_try_limit(4096);
        world
            .add_participant_typed(gas)
            .map_err(|e| format!("{e:?}"))
    };
    let (closed, open) = (add(&shock)?, add(&parting)?);

    let mut stopped: Option<GasStop> = None;
    for frame in 1..=300 {
        world
            .step(Fix128::from_ratio(1, 60))
            .map_err(|e| format!("step: {e:?}"))?;
        world
            .with_participant_mut::<GasTubeParticipant, _>(closed, |g| {
                if frame % 60 != 0 {
                    return Ok(());
                }
                let top = g.gas().iter().map(|w| w.p).max().unwrap_or(Fix128::ZERO);
                println!(
                    "frame {frame}: {} steps, {} of them in the second try, highest pressure {:.3}",
                    g.steps(),
                    g.second_tries(),
                    top.to_f64()
                );
                g.heat(20, Fix128::from_int(25))
            })
            .map_err(|e| format!("{e:?}"))?
            .map_err(|e: GasPulseError| e.to_string())?;
        let now = world
            .with_participant_mut::<GasTubeParticipant, _>(open, |g| g.stopped())
            .map_err(|e| format!("{e:?}"))?;
        if let (Some(why), None) = (now, stopped) {
            println!(
                "frame {frame}: the open tube stopped ({}): {why}",
                why.code()
            );
            stopped = now;
        }
    }

    world
        .with_participant_mut::<GasTubeParticipant, _>(closed, |g| {
            // the next frames may take any number of steps
            g.set_try_limit(u64::MAX);
            let mass: Fix128 = g.cells().iter().fold(Fix128::ZERO, |m, c| m + c.rho);
            println!(
                "mass {:.6} (36 at the start), heat {}, clock {:.4} s, owed {:.4} of {:.4} s",
                mass.to_f64(),
                g.heat_added().to_f64(),
                g.time().to_f64(),
                g.owed().to_f64(),
                g.next_step().to_f64()
            );
        })
        .map_err(|e| format!("{e:?}"))?;
    for index in [closed, open] {
        let Some(Observed::Exact(sink)) = world.observe_participant(index) else {
            continue;
        };
        for (channel, name) in [
            (GAS_TUBE_OBS_STEPS, "steps"),
            (GAS_TUBE_OBS_OWED, "owed"),
            (GAS_TUBE_OBS_SECOND_TRIES, "second tries"),
            (GAS_TUBE_OBS_STOPPED, "stopped"),
        ] {
            if let Some((_, value)) = sink.values().iter().find(|(c, _)| *c == channel) {
                println!("tube {index}: {name} {:.4}", value.to_f64());
            }
        }
    }
    let tubes = world
        .participant_kinds()
        .into_iter()
        .filter(|k| *k == GAS_TUBE_PARTICIPANT_KIND)
        .count();
    println!("{tubes} tubes in the world");
    Ok(())
}
