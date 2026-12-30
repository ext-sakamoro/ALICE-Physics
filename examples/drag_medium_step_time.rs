//! What the drag media ([`DragMedium`]) add to a step of the world, by how many there are and how
//! many bodies each reaches.
//!
//! One line a scene: the median step with the media (their check before the step counted in, as
//! the WebAssembly entrance makes it) and without them, in microseconds, the difference, and the
//! difference for one body in one substep in nanoseconds, a medium counted as one body more. The
//! weights of the shared budget (`addDragMedium`) come from these lines, taken in WebAssembly.
//!
//! ```text
//! cargo run --release --example drag_medium_step_time
//! ```

use std::time::Instant;

use alice_physics_core::coupling_medium::DragMedium;
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::sleeping::SleepConfig;
use alice_physics_core::{PhysicsConfig, PhysicsWorld, RigidBody};

const FRAMES: usize = 200;
const SUBSTEPS: usize = 8;

fn now() -> Instant {
    #[expect(
        clippy::disallowed_methods,
        reason = "timing harness: this program measures wall time; nothing it steps reads the clock"
    )]
    let t = Instant::now();
    t
}

/// The median and the 95th percentile of a step (µs) of `media` media with `reach` balls each,
/// or of the balls alone.
fn step_time(media: usize, reach: usize, with_media: bool) -> [f64; 2] {
    let mut world = PhysicsWorld::new(PhysicsConfig {
        gravity: Vec3Fix::ZERO,
        substeps: SUBSTEPS,
        ..PhysicsConfig::default()
    });
    world.set_sleep_config(SleepConfig {
        time_to_sleep: Fix128::from_int(1 << 40),
        ..SleepConfig::default()
    });
    let third = Fix128::from_ratio(1, 3);
    let mut baths = Vec::new();
    for m in 0..media {
        let start = Vec3Fix::new(third, -third, third + third);
        let mut bath = DragMedium::new(Fix128::from_ratio(10_001, 7), start).expect("a medium");
        for k in 0..reach {
            let n = (m * reach + k) as i64;
            let mass = Fix128::from_ratio(3 + n % 5, 7);
            let place = Vec3Fix::from_int(100 * (n % 16), 100 * (n / 16), 0);
            let mut ball = RigidBody::new_dynamic(place, mass);
            ball.velocity = Vec3Fix::new(third * mass, -third, third);
            let index = world.add_body(ball);
            bath.couple(index, Fix128::from_ratio(1 + n % 3, 9))
                .expect("a new body");
        }
        if with_media {
            world.add_participant_typed(bath.clone()).expect("register");
            baths.push(bath);
        }
    }
    let frame = Fix128::from_ratio(1, 60);
    let h = frame / Fix128::from_int(SUBSTEPS as i64);
    let mut times: Vec<f64> = (0..FRAMES)
        .map(|_| {
            let start = now();
            if with_media {
                let mut shares = vec![Fix128::ZERO; world.bodies.len()];
                for bath in &baths {
                    bath.check_step(&world.bodies, h, &mut shares)
                        .expect("a gentle drag");
                }
            }
            world.step(frame).expect("nothing here is refused");
            (now() - start).as_secs_f64() * 1e6
        })
        .collect();
    times.sort_by(f64::total_cmp);
    [times[FRAMES / 2], times[FRAMES * 95 / 100]]
}

fn main() {
    for (media, reach) in [
        (1, 1),
        (1, 4),
        (1, 16),
        (1, 64),
        (1, 256),
        (4, 1),
        (16, 1),
        (64, 1),
        (16, 16),
    ] {
        let [with, slow] = step_time(media, reach, true);
        let [without, _] = step_time(media, reach, false);
        let shares = (media * (reach + 1) * SUBSTEPS) as f64;
        println!(
            "MEDIUM|media={media}|reach={reach}|with={with:.1}|p95={slow:.1}|without={without:.1}|added={:.1}|ns_each={:.0}",
            with - without,
            (with - without) * 1e3 / shares
        );
    }
}
