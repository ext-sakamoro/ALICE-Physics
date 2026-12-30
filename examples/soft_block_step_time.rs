//! What a step of [`SoftBlockParticipant`] costs inside a world, by the shape of the block and by
//! how many of its vertices touch the ground.
//!
//! The blocks of two cubes and more stand on a small end: a touching vertex costs the more the
//! earlier it is numbered, and the numbers begin there.
//!
//! One line a scene: the median and the 95th percentile over the frames, in microseconds a step,
//! with the vertices, the elements, the numbers in a row of the matrix and the touching vertices,
//! which are counted after each step. The weights of the shared budget (`addSoftBlock`) come from
//! these lines, taken in WebAssembly.
//!
//! ```text
//! cargo run --release --example soft_block_step_time
//! ```

use std::time::Instant;

use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::soft_block::{SoftBlockConfig, SoftBlockParticipant};
use alice_physics_core::world_participant::Participant;
use alice_physics_core::{PhysicsConfig, PhysicsWorld};

const FRAMES: usize = 60;
/// Bytes of a state before the vertices, of a vertex, and of a vertex before its push along y.
const HEAD: usize = 36;
const VERTEX: usize = 144;
const PUSH_Y: usize = 112;

fn now() -> Instant {
    #[expect(
        clippy::disallowed_methods,
        reason = "timing harness: this program measures wall time; nothing it steps reads the clock"
    )]
    let t = Instant::now();
    t
}

fn main() {
    for cubes in [
        [1, 1, 1],
        [2, 1, 1],
        [3, 1, 1],
        [4, 1, 1],
        [5, 1, 1],
        [6, 1, 1],
        [7, 1, 1],
        [8, 1, 1],
        [2, 2, 1],
        [3, 2, 1],
        [4, 2, 1],
        [5, 2, 1],
        [6, 2, 1],
        [3, 3, 1],
        [4, 3, 1],
        [2, 2, 2],
        [2, 3, 2],
        [2, 4, 2],
        [2, 5, 2],
        [3, 3, 2],
        [2, 3, 3],
    ] {
        for grounded in [false, true] {
            let config = SoftBlockConfig {
                cubes,
                cell: Fix128::from_ratio(1, 20),
                corner: Vec3Fix::new(
                    Fix128::ZERO,
                    Fix128::from_int(if grounded { 0 } else { 100 }),
                    Fix128::ZERO,
                ),
                ground: Fix128::ZERO,
                young: Fix128::from_int(100_000),
                poisson: Fix128::from_ratio(3, 10),
                density: Fix128::from_int(1000),
                damping: Fix128::from_ratio(1, 200),
                friction: Fix128::from_ratio(1, 2),
            };
            let block = SoftBlockParticipant::new(&config).expect("a block within its limits");
            let vertices = block.masses().len();
            let elements = 6 * cubes.iter().product::<usize>();
            let mut shape = cubes;
            shape.sort_unstable();
            let band = 3 * ((shape[0] + 1) * (shape[1] + 1) + shape[0] + 2) + 2;
            let mut state = Vec::new();
            block.write_state(&mut state);
            if grounded {
                // a push of 1 N on every vertex: the step takes as many as it may
                for n in 0..vertices {
                    state[HEAD + VERTEX * n + PUSH_Y..][..8].copy_from_slice(&1_i64.to_le_bytes());
                }
            }
            let mut world = PhysicsWorld::new(PhysicsConfig::default());
            world.add_participant_typed(block).expect("register");
            let frame = SoftBlockParticipant::clock_step();
            let mut times: Vec<f64> = (0..FRAMES)
                .map(|_| {
                    world
                        .with_participant_mut::<SoftBlockParticipant, _>(0, |b| {
                            b.check_state(&state).expect("a state within its limits");
                            b.read_state(&state);
                        })
                        .expect("the block");
                    let start = now();
                    world.step(frame).expect("nothing here is refused");
                    (now() - start).as_secs_f64() * 1e6
                })
                .collect();
            times.sort_by(f64::total_cmp);
            let pushed = world
                .with_participant_mut::<SoftBlockParticipant, _>(0, |b| {
                    b.pushes().filter(|p| p.y > Fix128::ZERO).count()
                })
                .expect("the block");
            let thin = shape[0] == 1;
            let face = (shape[1] + 1) * (shape[2] + 1);
            let taken = match (grounded, thin) {
                (false, _) => 0,
                (true, true) => vertices,
                (true, false) => face,
            };
            println!(
                "SOFT|{cubes:?}|vertices={vertices}|elements={elements}|band={band}|taken={taken}|pushed={pushed}|median={:.0}|p95={:.0}",
                times[FRAMES / 2],
                times[FRAMES * 95 / 100]
            );
        }
    }
}
