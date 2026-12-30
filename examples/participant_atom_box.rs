//! A box of atoms as a world participant: a small crystal in empty space is heated until it
//! melts and boils off, then cooled until the atoms gather again.
//!
//! The atoms keep their own clock: a frame of any length takes the whole steps that fit into it
//! and carries the rest over to the next frame.
//!
//! Run: `cargo run --release --example participant_atom_box`

use alice_physics_core::atom_box::{
    AtomBoxConfig, AtomBoxError, AtomBoxParticipant, AtomHeatError, ATOM_BOX_MAX_ATOMS,
    ATOM_BOX_MAX_ENERGY, ATOM_BOX_MAX_HEAT, ATOM_BOX_MAX_SIDE, ATOM_BOX_MAX_SPEED,
    ATOM_BOX_MAX_STEPS, ATOM_BOX_MIN_ATOMS, ATOM_BOX_OBS_OWED, ATOM_BOX_OBS_STEPS,
    ATOM_BOX_OBS_STOPPED, ATOM_BOX_OBS_TEMPERATURE, ATOM_BOX_PARTICIPANT_KIND,
};
use alice_physics_core::world_participant::Observed;
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, Vec3Fix};

/// Two layers of a crystal, 32 atoms, in the middle of a box 12 diameters wide.
fn crystal() -> AtomBoxConfig {
    let at = |half_steps: i64| Fix128::from_ratio(77 * half_steps, 100) + Fix128::from_int(4);
    let mut places = Vec::new();
    for z in 0..4 {
        for y in 0..4 {
            for x in 0..4 {
                // the places of a chessboard in space: each atom has its neighbours at 1.09
                if (x + y + z) % 2 == 0 {
                    places.push(Vec3Fix::new(at(x), at(y), at(z)));
                }
            }
        }
    }
    // small speeds that differ from atom to atom
    let part = |k: usize| Fix128::from_ratio((k % 9) as i64 - 4, 16);
    let velocities = (0..places.len())
        .map(|i| Vec3Fix::new(part(5 * i + 1), part(7 * i + 3), part(2 * i)))
        .collect();
    AtomBoxConfig {
        diameter: Fix128::ONE,
        speed: Fix128::from_int(4),
        sides: Vec3Fix::from_int(12, 12, 12),
        places,
        velocities,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "a box holds {ATOM_BOX_MIN_ATOMS} to {ATOM_BOX_MAX_ATOMS} atoms and is at most {ATOM_BOX_MAX_SIDE} diameters long; they start with an energy of at most {ATOM_BOX_MAX_ENERGY} an atom, none faster than {ATOM_BOX_MAX_SPEED}"
    );
    println!(
        "heating takes a factor of 0 to {ATOM_BOX_MAX_HEAT}; a world step takes at most {ATOM_BOX_MAX_STEPS} steps"
    );
    let config = crystal();
    let far = AtomBoxConfig {
        speed: Fix128::from_int(1000),
        ..config.clone()
    };
    if let Err(why @ AtomBoxError::Clock) = AtomBoxParticipant::new(&far) {
        println!("a clock too fast: {why}");
    }
    let mut world = PhysicsWorld::new(PhysicsConfig::default());
    let index = world
        .add_participant_typed(AtomBoxParticipant::new(&config)?)
        .map_err(|e| format!("register: {e:?}"))?;

    for second in 1..=12 {
        for _ in 0..60 {
            world
                .step(Fix128::from_ratio(1, 60))
                .map_err(|e| format!("step: {e:?}"))?;
        }
        // six seconds of heating, then six of cooling
        let factor = Fix128::from_ratio(if second <= 6 { 5 } else { 3 }, 4);
        world
            .with_participant_mut::<AtomBoxParticipant, _>(index, |a| {
                let n = Fix128::from_int(a.system().positions().len() as i64);
                println!(
                    "{second} s: {} steps, temperature {:.3}, energy between the atoms {:.3} each",
                    a.steps(),
                    a.temperature().to_f64(),
                    (a.potential_energy() / n).to_f64()
                );
                match a.heat(factor) {
                    Err(why @ (AtomHeatError::Fast | AtomHeatError::Hot)) => {
                        println!("  not heated further ({}): {why}", why.word());
                        Ok(())
                    }
                    other => other,
                }
            })
            .map_err(|e| format!("{e:?}"))??;
    }

    world
        .with_participant_mut::<AtomBoxParticipant, _>(index, |a| {
            let n = Fix128::from_int(a.system().positions().len() as i64);
            let kept = (a.kinetic_energy() + a.potential_energy() - a.heat_added()) / n;
            println!(
                "energy less the heat put in: {:.4} an atom; {} directions; clock {:.4} s in steps of {:.5} s, owed {:.5} s",
                kept.to_f64(),
                a.directions(),
                a.time().to_f64(),
                a.step_length().to_f64(),
                a.owed().to_f64()
            );
            if let (Some(x), Some(v)) = (a.places().first(), a.velocities().first()) {
                println!(
                    "the first atom is at {:.3} m and moves at {:.3} m/s",
                    x.x.to_f64(),
                    v.length().to_f64()
                );
            }
            if let Some(why) = a.stopped() {
                println!("the atoms stopped ({}, {}): {why}", why.code(), why.name());
            }
            println!(
                "a frame of 1/30 s would take {:?} steps",
                a.steps_due(Fix128::from_ratio(1, 30))
            );
        })
        .map_err(|e| format!("{e:?}"))?;
    if let Some(Observed::Exact(sink)) = world.observe_participant(index) {
        for (channel, name) in [
            (ATOM_BOX_OBS_STEPS, "steps"),
            (ATOM_BOX_OBS_OWED, "owed"),
            (ATOM_BOX_OBS_TEMPERATURE, "temperature"),
            (ATOM_BOX_OBS_STOPPED, "stopped"),
        ] {
            if let Some((_, value)) = sink.values().iter().find(|(c, _)| *c == channel) {
                println!("{name} {:.4}", value.to_f64());
            }
        }
    }
    let boxes = world
        .participant_kinds()
        .into_iter()
        .filter(|k| *k == ATOM_BOX_PARTICIPANT_KIND)
        .count();
    println!("{boxes} box of atoms in the world");
    Ok(())
}
