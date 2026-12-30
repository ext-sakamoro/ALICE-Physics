//! A box that melts as a world participant: a cube of ice in warm water between a warm floor
//! and a cold lid, a hand that warms one corner of it, and the surface of what is still solid.
//!
//! The box keeps its own clock: a frame of any length takes the whole steps that fit into it
//! and carries the rest over to the next frame.
//!
//! Run: `cargo run --release --example participant_melting_box`

use alice_physics_core::melting_box::{
    HeatProperties, MeltWarmError, MeltingBoxConfig, MeltingBoxError, MeltingBoxParticipant,
    MELTING_BOX_MAX_CELLS, MELTING_BOX_MAX_PACE, MELTING_BOX_MAX_STEPS,
    MELTING_BOX_MAX_TEMPERATURE, MELTING_BOX_MIN_CELLS, MELTING_BOX_OBS_OWED,
    MELTING_BOX_OBS_SOLID, MELTING_BOX_OBS_STEPS, MELTING_BOX_PARTICIPANT_KIND,
};
use alice_physics_core::world_participant::Observed;
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, Vec3Fix};

/// Ice of 10 cells a side in the middle of 16, cells of 2 mm, a minute of the box in a second.
fn ice_in_water() -> MeltingBoxConfig {
    let int = Fix128::from_int;
    let cells = [16; 3];
    let mut temperatures = Vec::new();
    for z in 0..16 {
        for y in 0..16 {
            for x in 0..16 {
                let ice = [x, y, z].iter().all(|c| (3..13).contains(c));
                temperatures.push(int(if ice { -5 } else { 18 }));
            }
        }
    }
    let mut walls = [None; 6];
    walls[2] = Some(int(30));
    walls[3] = Some(int(-10));
    MeltingBoxConfig {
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
        pace: int(60),
        walls,
        temperatures,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "a box has {MELTING_BOX_MIN_CELLS} to {MELTING_BOX_MAX_CELLS} cells along an axis, temperatures within {MELTING_BOX_MAX_TEMPERATURE} of the melting point and a pace of at most {MELTING_BOX_MAX_PACE}; a world step takes at most {MELTING_BOX_MAX_STEPS} steps"
    );
    let config = ice_in_water();
    let mut crumb = config.clone();
    for t in &mut crumb.temperatures[..2048] {
        *t = Fix128::from_int(18);
    }
    if let Err(why @ MeltingBoxError::Small) = MeltingBoxParticipant::new(&crumb) {
        println!("half of the ice is too little: {why}");
    }
    let mut world = PhysicsWorld::new(PhysicsConfig::default());
    let index = world
        .add_participant_typed(MeltingBoxParticipant::new(&config)?)
        .map_err(|e| format!("register: {e:?}"))?;

    for second in 1..=10 {
        for _ in 0..60 {
            world
                .step(Fix128::from_ratio(1, 60))
                .map_err(|e| format!("step: {e:?}"))?;
        }
        world
            .with_participant_mut::<MeltingBoxParticipant, _>(index, |b| {
                let surface = b.surface();
                println!(
                    "{second} s: {} steps, {:.2} cm^3 of ice, {} triangles",
                    b.steps(),
                    b.solid_volume().to_f64() * 1e6,
                    surface.triangles.len()
                );
                // a warm finger at one corner of the ice, 50 J at a time
                let corner = Vec3Fix::new(
                    b.cell() * Fix128::from_int(4),
                    b.cell() * Fix128::from_int(4),
                    b.cell() * Fix128::from_int(4),
                );
                match b.warm(corner, Fix128::from_ratio(5, 1000), Fix128::from_int(50)) {
                    Err(why @ MeltWarmError::Limit) => {
                        println!("  not warmed further ({}): {why}", why.word());
                        Ok(())
                    }
                    other => other,
                }
            })
            .map_err(|e| format!("{e:?}"))??;
    }

    world
        .with_participant_mut::<MeltingBoxParticipant, _>(index, |b| {
            println!(
                "the walls gave {:.1} J, the hand {:.1} J; clock {:.1} s in steps of {:.4} s, owed {:.4} s",
                b.heat_from_walls().to_f64(),
                b.heat_from_hand().to_f64(),
                b.time().to_f64(),
                b.step_length().to_f64(),
                b.owed().to_f64()
            );
            let [nx, ny, nz] = b.cells();
            let middle = (nz / 2 * ny + ny / 2) * nx + nx / 2;
            if let (Some(t), Some(s)) = (b.temperatures().get(middle), b.solid().get(middle)) {
                println!(
                    "the cell in the middle is at {:.2} and {:.2} of it is solid",
                    t.to_f64(),
                    s.to_f64()
                );
            }
            println!(
                "a frame of 1/30 s would take {:?} steps",
                b.steps_due(Fix128::from_ratio(1, 30))
            );
        })
        .map_err(|e| format!("{e:?}"))?;
    if let Some(Observed::Exact(sink)) = world.observe_participant(index) {
        for (channel, name) in [
            (MELTING_BOX_OBS_STEPS, "steps"),
            (MELTING_BOX_OBS_OWED, "owed"),
            (MELTING_BOX_OBS_SOLID, "solid"),
        ] {
            if let Some((_, value)) = sink.values().iter().find(|(c, _)| *c == channel) {
                println!("{name} {:.8}", value.to_f64());
            }
        }
    }
    let boxes = world
        .participant_kinds()
        .into_iter()
        .filter(|k| *k == MELTING_BOX_PARTICIPANT_KIND)
        .count();
    println!("{boxes} melting box in the world");
    Ok(())
}
