//! A soft block as a world participant: it drops, lands, slides and comes to rest on the ground;
//! a poke sets it moving again, and a world whose gravity would press it flat is refused.
//!
//! The block takes one step for each frame of 1/60 s and carries what is left of other frames
//! over to the next one; a frame long enough for more than four steps is refused.
//!
//! Run: `cargo run --example participant_soft_block`

use alice_physics_core::soft_block::{SoftBlockConfig, SoftBlockParticipant};
use alice_physics_core::world_participant::WorldFault;
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, Vec3Fix};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ratio = Fix128::from_ratio;
    // 10 × 10 × 10 cm of soft rubber foam, half a metre up
    let config = SoftBlockConfig {
        cubes: [2, 2, 2],
        cell: ratio(1, 20),
        corner: Vec3Fix::new(Fix128::ZERO, ratio(1, 2), Fix128::ZERO),
        ground: Fix128::ZERO,
        young: Fix128::from_int(30_000),
        poisson: ratio(3, 10),
        density: Fix128::from_int(200),
        damping: ratio(1, 200),
        friction: ratio(1, 2),
    };
    let mut block = SoftBlockParticipant::new(&config)
        .map_err(|e| format!("block: {e}"))?
        .with_step_limit(4);
    // the way it is thrown: every vertex 1 m/s along x
    let along = Vec3Fix::new(Fix128::ONE, Fix128::ZERO, Fix128::ZERO);
    block
        .poke(config.corner, Fix128::ONE, along)
        .map_err(|e| format!("throw: {e}"))?;
    let mut world = PhysicsWorld::new(PhysicsConfig::default());
    let index = world
        .add_participant_typed(block)
        .map_err(|e| format!("register: {e:?}"))?;

    let frame = SoftBlockParticipant::clock_step();
    for n in 1..=240 {
        if n == 121 {
            let up = Vec3Fix::new(Fix128::ZERO, Fix128::from_int(4), Fix128::ZERO);
            world
                .with_participant_mut::<SoftBlockParticipant, _>(index, |b| {
                    let corner = b.vertex([0, 0, 0]).and_then(|n| b.places().nth(n));
                    let corner = corner.unwrap_or(Vec3Fix::ZERO);
                    b.poke(corner, ratio(3, 50), up)
                })
                .map_err(|e| format!("block: {e:?}"))?
                .map_err(|e| format!("poke: {e}"))?;
        }
        world.step(frame).map_err(|e| format!("step: {e:?}"))?;
        if n % 30 == 0 {
            world
                .with_participant_mut::<SoftBlockParticipant, _>(index, |b| {
                    let (mut low, mut high, mut x) = (f64::MAX, f64::MIN, 0.0);
                    for p in b.places() {
                        low = low.min(p.y.to_f64());
                        high = high.max(p.y.to_f64());
                        x += p.x.to_f64() / b.places().len() as f64;
                    }
                    let touching = b.pushes().filter(|p| p.y > Fix128::ZERO).count();
                    let rising = b.velocities().map(|v| v.y.to_f64()).fold(f64::MIN, f64::max);
                    println!(
                        "frame {n}, step {}, {:.4} s owed: from {low:+.4} to {high:+.4} m high, middle at x = {x:+.4} m, fastest upwards {rising:+.4} m/s, {touching} vertices on the ground",
                        b.steps(),
                        b.owed().to_f64()
                    );
                })
                .map_err(|e| format!("block: {e:?}"))?;
        }
    }

    world.config.gravity = Vec3Fix::new(Fix128::ZERO, Fix128::from_int(-900), Fix128::ZERO);
    let refused = world.step(frame).is_err();
    let named = matches!(world.fault(), Some(WorldFault::Participant { .. }));
    println!("under 900 m/s²: refused {refused}, fault recorded {named}");
    Ok(())
}
