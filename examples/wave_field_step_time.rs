//! What a lattice step of [`WaveFieldParticipant`] costs inside a world: by the shape of the
//! field, by what lies in it and by its sources.
//!
//! One line a scene: the median and the 95th percentile over the frames, in nanoseconds a
//! lattice step (a frame takes four), and the number of samples the wave has reached, so that
//! no scene is timed at rest. The weights of the shared budget (`addWaveField`) come from
//! these lines, taken in WebAssembly.
//!
//! ```text
//! cargo run --release --example wave_field_step_time
//! ```

use std::time::Instant;

use alice_physics_core::math::Fix128;
use alice_physics_core::wave_field::{
    WaveAxis, WaveFieldConfig, WaveFieldParticipant, WaveSource, WAVE_FIELD_EDGE,
};
use alice_physics_core::{PhysicsConfig, PhysicsWorld};

const FRAMES: usize = 240;
const STEPS_A_FRAME: i64 = 4;

/// Cells of 1 m, 30 m/s: a lattice step is 1/60 s.
fn scene(nx: usize, nz: usize, open: bool, filled: bool, sources: &[usize]) -> WaveFieldConfig {
    let tau = Fix128::from_ratio(1, 60);
    let edge = WAVE_FIELD_EDGE;
    let cells = if filled { nx * nz } else { 0 };
    let mut config = WaveFieldConfig {
        nx,
        nz,
        cell: Fix128::ONE,
        speed: Fix128::from_int(30),
        open_x: open,
        open_z: open,
        eps: vec![Fix128::ONE; cells],
        sigma: vec![Fix128::ZERO; cells],
        sources: Vec::new(),
    };
    if filled {
        // every cell the edges leave free: glass, and every fourth row metal
        for z in edge..nz - edge {
            for x in edge..nx - edge {
                if z % 4 == 0 {
                    config.sigma[x + nx * z] = Fix128::from_int(1000);
                } else {
                    config.eps[x + nx * z] = Fix128::from_ratio(9, 4);
                }
            }
        }
    }
    let along = if nx >= nz { WaveAxis::X } else { WaveAxis::Z };
    for (n, &nodes) in sources.iter().enumerate() {
        let across = edge + 1 + n % (nx.min(nz) - 2 * edge - 1);
        let (x, z) = match along {
            WaveAxis::X => (edge, across),
            WaveAxis::Z => (across, edge),
        };
        config.sources.push(WaveSource {
            x,
            z,
            along,
            nodes,
            amplitude: Fix128::ONE,
            period: tau * Fix128::from_int(24 + n as i64),
        });
    }
    config
}

fn now() -> Instant {
    #[expect(
        clippy::disallowed_methods,
        reason = "timing harness: this program measures wall time; nothing it steps reads the clock"
    )]
    let t = Instant::now();
    t
}

fn main() {
    let long = |nx: usize, nz: usize| nx.max(nz) - 2 * WAVE_FIELD_EDGE;
    for (nx, nz) in [(64, 64), (128, 128), (256, 128), (1024, 24), (24, 1024)] {
        for (name, open, filled, rows) in [
            ("free, closed", false, false, vec![1]),
            ("free, open", true, false, vec![1]),
            ("filled, closed", false, true, vec![1]),
            ("filled, open", true, true, vec![1]),
            ("filled, open, 8 points", true, true, vec![1; 8]),
            ("filled, open, 8 rows", true, true, vec![long(nx, nz); 8]),
        ] {
            let mut world = PhysicsWorld::new(PhysicsConfig::default());
            let field = WaveFieldParticipant::new(&scene(nx, nz, open, filled, &rows))
                .expect("a field within its limits");
            world.add_participant_typed(field).expect("register");
            let frame = Fix128::from_ratio(STEPS_A_FRAME, 60);
            // the wave needs no longer than this to reach every free cell of the square ones
            for _ in 0..nx.min(nz) {
                world.step(frame).expect("nothing here is refused");
            }
            let mut times: Vec<f64> = (0..FRAMES)
                .map(|_| {
                    let start = now();
                    world.step(frame).expect("nothing here is refused");
                    (now() - start).as_secs_f64() * 1e9 / STEPS_A_FRAME as f64
                })
                .collect();
            times.sort_by(f64::total_cmp);
            let lit = world
                .with_participant_mut::<WaveFieldParticipant, _>(0, |w| {
                    let node = |i: usize| w.field(i % (nx + 1), i / (nx + 1));
                    (0..(nx + 1) * (nz + 1))
                        .filter(|&i| node(i).is_some_and(|e| !e.is_zero()))
                        .count()
                })
                .expect("the field");
            println!(
                "WAVE|{nx}|{nz}|{name}|{}|{}|median={:.0}|p95={:.0}|lit={lit}",
                rows.len(),
                rows.iter().sum::<usize>(),
                times[FRAMES / 2],
                times[FRAMES * 95 / 100]
            );
        }
    }
}
