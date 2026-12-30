//! A bimetal strip as a world participant: the coil of a dial thermometer whose end turns as the
//! air warms, and a straight strip with a flame held under its middle.
//!
//! The strip keeps its own clock: a frame of any length takes the whole steps that fit into it
//! and carries the rest over to the next frame.
//!
//! Run: `cargo run --release --example participant_bimetal_strip`

use alice_physics_core::bimetal_strip::{
    BimetalStripConfig, BimetalStripError, BimetalStripParticipant, StripLayer, StripWarmError,
    BIMETAL_STRIP_MAX_ELEMENTS, BIMETAL_STRIP_MAX_PACE, BIMETAL_STRIP_MAX_STEPS,
    BIMETAL_STRIP_MAX_TEMPERATURE, BIMETAL_STRIP_MAX_TIME, BIMETAL_STRIP_MIN_ELEMENTS,
    BIMETAL_STRIP_OBS_OWED, BIMETAL_STRIP_OBS_STEPS, BIMETAL_STRIP_OBS_TURN,
    BIMETAL_STRIP_PARTICIPANT_KIND,
};
use alice_physics_core::world_participant::Observed;
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld};

/// Two metals of the same thickness (in micrometres), one that grows little on the left and one
/// that grows much on the right.
fn layers(thickness: i64) -> [StripLayer; 2] {
    let int = Fix128::from_int;
    let of = |modulus: i64, expansion: i64, conductivity: i64, capacity: i64| StripLayer {
        thickness: Fix128::from_ratio(thickness, 1_000_000),
        modulus: int(modulus * 1_000_000_000),
        expansion: Fix128::from_ratio(expansion, 10_000_000),
        conductivity: int(conductivity),
        capacity: int(capacity * 100_000),
    };
    [of(140, 12, 11, 41), of(100, 190, 110, 32)]
}

fn strip(thickness: i64, length: Fix128, coil: i64, elements: usize) -> BimetalStripConfig {
    let room = Fix128::from_int(20);
    BimetalStripConfig {
        layers: layers(thickness),
        length,
        coil: Fix128::from_int(coil),
        loss: Fix128::from_int(10),
        bonded_at: room,
        air: room,
        pace: Fix128::from_int(20),
        ends: [None; 2],
        temperatures: vec![room; elements],
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "a strip has {BIMETAL_STRIP_MIN_ELEMENTS} to {BIMETAL_STRIP_MAX_ELEMENTS} elements, temperatures within {BIMETAL_STRIP_MAX_TEMPERATURE} of that of bonding and a pace of at most {BIMETAL_STRIP_MAX_PACE}; a world step takes at most {BIMETAL_STRIP_MAX_STEPS} steps, and the clock ends at {BIMETAL_STRIP_MAX_TIME} s"
    );
    // five turns of 10 mm radius
    let length = Fix128::from_ratio(314_159, 1_000_000);
    match BimetalStripParticipant::new(&strip(100, length, 100, 64)) {
        Err(why @ BimetalStripError::Coarse) => {
            println!("64 elements ({}): {why}", why.word().unwrap_or("number"));
        }
        other => return Err(format!("64 elements should be too few: {other:?}").into()),
    }
    let mut world = PhysicsWorld::new(PhysicsConfig::default());
    let mut add = |config: &BimetalStripConfig| -> Result<usize, Box<dyn std::error::Error>> {
        let strip = BimetalStripParticipant::new(config)?;
        Ok(world
            .add_participant_typed(strip)
            .map_err(|e| format!("register: {e:?}"))?)
    };
    let dial = add(&strip(100, length, 100, 160))?;
    let bar = add(&strip(500, Fix128::from_ratio(1, 10), 0, 64))?;
    let degrees = 180.0 / core::f64::consts::PI;

    for second in 1..=10 {
        for _ in 0..60 {
            world
                .step(Fix128::from_ratio(1, 60))
                .map_err(|e| format!("step: {e:?}"))?;
        }
        world
            .with_participant_mut::<BimetalStripParticipant, _>(dial, |s| {
                let own = (s.turn() - Fix128::from_ratio(314_159, 10_000)).to_f64();
                println!(
                    "{second} s: air {:.0}, pointer at {:.1} degrees",
                    s.air().to_f64(),
                    own * degrees
                );
                if second == 3 {
                    s.set_air(Fix128::from_int(60))
                } else {
                    Ok(())
                }
            })
            .map_err(|e| format!("{e:?}"))??;
        world
            .with_participant_mut::<BimetalStripParticipant, _>(bar, |s| {
                if let Some(end) = s.shape().last() {
                    println!(
                        "      the bar's end at {:.1} mm, {:.1} mm, {:.1} degrees",
                        end.x.to_f64() * 1e3,
                        end.y.to_f64() * 1e3,
                        end.angle.to_f64() * degrees
                    );
                }
                // a flame under two centimetres, for a metre of width
                let (from, to) = (Fix128::from_ratio(4, 100), Fix128::from_ratio(6, 100));
                match s.warm(from, to, Fix128::from_int(12_000)) {
                    Err(why @ StripWarmError::Limit) => {
                        println!("      not warmed further ({}): {why}", why.word());
                        Ok(())
                    }
                    other => other,
                }
            })
            .map_err(|e| format!("{e:?}"))??;
    }

    world
        .with_participant_mut::<BimetalStripParticipant, _>(bar, |s| {
            println!(
                "for a metre of width the hand gave {:.0} J, the air {:.0} J, the ends {:.0} J",
                s.heat_from_hand().to_f64(),
                s.heat_from_air().to_f64(),
                s.heat_from_ends().to_f64()
            );
            println!(
                "clock {:.1} s in {} steps of {:.4} s, owed {:.4} s, pace {}",
                s.time().to_f64(),
                s.steps(),
                s.step_length().to_f64(),
                s.owed().to_f64(),
                s.pace().to_f64()
            );
            if let Some(t) = s.temperatures().get(s.elements() / 2) {
                println!(
                    "{:.1} in the middle, {:.4} of curvature for a kelvin",
                    t.to_f64(),
                    s.bend().to_f64()
                );
            }
            println!(
                "a frame of 1/30 s would take {:?} steps",
                s.steps_due(Fix128::from_ratio(1, 30))
            );
        })
        .map_err(|e| format!("{e:?}"))?;
    if let Some(Observed::Exact(sink)) = world.observe_participant(dial) {
        for (channel, name) in [
            (BIMETAL_STRIP_OBS_STEPS, "steps"),
            (BIMETAL_STRIP_OBS_OWED, "owed"),
            (BIMETAL_STRIP_OBS_TURN, "turn"),
        ] {
            if let Some((_, value)) = sink.values().iter().find(|(c, _)| *c == channel) {
                println!("{name} {:.8}", value.to_f64());
            }
        }
    }
    let strips = world
        .participant_kinds()
        .into_iter()
        .filter(|k| *k == BIMETAL_STRIP_PARTICIPANT_KIND)
        .count();
    println!("{strips} strips in the world");
    Ok(())
}
