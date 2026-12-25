//! Drops That Hang Under a Bar Example
//!
//! Rain falls on a level round bar of 6 mm. The water runs round it, hangs below in drops, and a
//! drop falls in part once it is heavier than the bar can hold. The digest at the end covers the
//! whole state of the rain, so two runs can be compared bit for bit.
//!
//! ```bash
//! cargo run --example particle_rain_held_drops --features std
//! ```

use alice_physics_core::hanging_drop::{HoldRule, Holding};
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::particle::{HeldTarget, LandingTarget, Particle, ParticleSystem, RunOff};
use alice_physics_core::rng::DeterministicRng;
use alice_physics_core::sdf_collider::ClosureSdf;

fn main() {
    // along x, 60 mm long; the ends are round
    let nearest = |x: f32| x.clamp(-0.03, 0.03);
    let bar = ClosureSdf::new(
        move |x, y, z| {
            let x = x - nearest(x);
            (x * x + y * y + z * z).sqrt() - 0.003
        },
        move |x, y, z| {
            let x = x - nearest(x);
            let l = (x * x + y * y + z * z).sqrt().max(1e-9);
            (x / l, y / l, z / l)
        },
    );
    let targets = [LandingTarget::Field(&bar)];
    let held = [HeldTarget {
        holding: Holding::Field,
        motion: None,
    }];
    // water at a contact angle of 60 degrees; no two drops hang closer than 18.1 mm when they form
    let rule = HoldRule::new(
        Fix128::from_ratio(728, 10_000),
        Fix128::from_int(998),
        Fix128::from_ratio(1, 2),
        Fix128::from_ratio(1, 20),
        Fix128::from_ratio(181, 10_000),
        64,
    )
    .expect("the values of water are in range");
    let run_off = RunOff {
        drag: Fix128::from_int(30),
        drip_cos: Fix128::from_ratio(1, 2),
    };

    let gravity = Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(-981, 100), Fix128::ZERO);
    let mut rain = ParticleSystem::new(4096, gravity);
    let mut rng = DeterministicRng::new(7);
    // the longest way between two looks for a landing: shorter than the bar is thick
    let max_travel = Fix128::from_ratio(1, 200);
    let parcel = Fix128::from_ratio(1, 100_000); // 10 mg
    let (mut joined, mut fallen) = (0, 0);
    for step in 0..1200_i64 {
        if step % 4 == 0 {
            // one after the other along the bar, 10 mm above it
            let x = Fix128::from_ratio(step * 7 % 60 - 30, 1000);
            let z = Fix128::from_ratio(step % 3 - 1, 1000);
            let at = Vec3Fix::new(x, Fix128::from_ratio(13, 1000), z);
            let life = Fix128::from_int(1000);
            rain.particles
                .push(Particle::new(at, Vec3Fix::ZERO, life, parcel));
        }
        let events = rain
            .step_with_held_drops(
                Fix128::from_ratio(1, 60),
                &mut rng,
                &targets,
                &held,
                max_travel,
                run_off,
                &rule,
            )
            .expect("the bar has no walls and its field reaches far enough");
        joined += events.joined.len();
        fallen += events.fallen.len();
    }
    let hanging: Vec<_> = (0..rain.particles.len())
        .filter_map(|i| rain.held_drop(i))
        .collect();
    for d in &hanging {
        println!(
            "at x = {:6.1} mm: {:5.1} mg of at most {:5.1} mg ({:?})",
            d.place.x.to_f64() * 1e3,
            d.mass.to_f64() * 1e6,
            d.limit.to_f64() * 1e6,
            d.limit_basis,
        );
        // `Particle::velocity` of a held drop is counted from its place; in the room the speed of
        // the bar comes on top, and this bar rests
        assert_eq!(
            rain.room_velocity(d.particle),
            Some(Vec3Fix::ZERO),
            "a drop that hangs from a resting bar rests"
        );
    }
    println!(
        "joined {joined}, fallen {fallen}, hanging now {}",
        hanging.len()
    );
    assert!(
        joined > 0 && fallen > 0 && !hanging.is_empty(),
        "drops must join, fall and hang"
    );
    let hex: String = rain
        .state_digest(&rng)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    println!("digest {hex}");
}
