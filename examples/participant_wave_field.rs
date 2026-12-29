//! A flat field of waves as a world participant: a row of sources sends a wave down a channel
//! with a slab of glass in it, frame by frame, and a frame too long for its limit is refused.
//!
//! The field keeps its own clock: a frame of any length takes the whole lattice steps that fit
//! into it and carries the rest over to the next frame.
//!
//! Run: `cargo run --example participant_wave_field`

use alice_physics_core::wave_field::{
    WaveAxis, WaveFieldConfig, WaveFieldParticipant, WaveSource, WAVE_FIELD_EDGE,
};
use alice_physics_core::world_participant::WorldFault;
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld};

const NX: usize = 96;
const NZ: usize = 24;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // cells of 0.5 m, waves of 60 m/s: a lattice step is 1/240 s, four go into a frame
    let mut eps = vec![Fix128::ONE; NX * NZ];
    for z in 0..NZ {
        for x in 45..55 {
            eps[x + NX * z] = Fix128::from_ratio(9, 4);
        }
    }
    let config = WaveFieldConfig {
        nx: NX,
        nz: NZ,
        cell: Fix128::from_ratio(1, 2),
        speed: Fix128::from_int(60),
        open_x: true,
        open_z: false,
        eps,
        sigma: Vec::new(),
        sources: vec![WaveSource {
            x: WAVE_FIELD_EDGE + 2,
            z: 1,
            along: WaveAxis::Z,
            nodes: NZ - 1,
            amplitude: Fix128::from_ratio(1, 2),
            period: Fix128::from_ratio(1, 8),
        }],
    };
    // a frame of more than 16 lattice steps is refused instead of run
    let field = WaveFieldParticipant::new(&config)
        .map_err(|e| format!("field: {e:?}"))?
        .with_step_limit(16);
    let mut world = PhysicsWorld::new(PhysicsConfig::default());
    let index = world
        .add_participant_typed(field)
        .map_err(|e| format!("register: {e:?}"))?;

    for frame in 1..=90 {
        world
            .step(Fix128::from_ratio(1, 60))
            .map_err(|e| format!("step: {e:?}"))?;
        if frame % 30 == 0 {
            world
                .with_participant_mut::<WaveFieldParticipant, _>(index, |f| {
                    let at = |x: usize| f.field(x, NZ / 2).map_or(f64::NAN, Fix128::to_f64);
                    println!(
                        "frame {frame}: {} lattice steps, field before the glass {:+.3}, in it {:+.3}, behind it {:+.3}",
                        f.steps(),
                        at(35),
                        at(50),
                        at(70)
                    );
                })
                .map_err(|e| format!("field: {e:?}"))?;
        }
    }

    let refused = world.step(Fix128::ONE).is_err();
    let named = matches!(world.fault(), Some(WorldFault::Participant { .. }));
    world.clear_fault();
    let steps = world
        .with_participant_mut::<WaveFieldParticipant, _>(index, |f| f.steps())
        .map_err(|e| format!("field: {e:?}"))?;
    println!("a frame of 1 s: refused {refused}, fault recorded {named}, still at {steps} steps");
    Ok(())
}
