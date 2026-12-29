//! How long one frame of 1/60 s takes for a world that holds one smoke as the
//! browser bindings add it, called once a frame with walls that take heat
//! ([`SmokePlume::set_one_call_a_frame`], [`SmokePlume::set_wall_heat_loss`]), by box and by
//! how hard the source heats.
//!
//!   FRAME|box=<nx>x<ny>x<nz>|cells=<n>|cell_mm=<l>|g=<m/s²>|heat=<K/s>|source=<small|floor>|
//!   top=<closed|open>|frames=<n>|
//!   median=<ms>|p95=<ms>|max=<ms>|over=<frames above 16.7 ms>|worst3=<ms>|first=<ms>
//!   BY|…|steps=<velocity steps>|transport=<m>|spread=<d>|frames=<n>|median=<ms>
//!
//! `worst3` is the largest median of three frames in a row: a frame that a busy machine
//! interrupts doesn't count there, a run of slow ones does. `BY` groups the frames by the
//! substeps the smoke took for its transport and its diffusion in the last velocity step.
//!
//! Run with `cargo run --release --example smoke_step_time [frames]` (default 600).
//!
//! Author: Moroya Sakamoto

use alice_physics_core::smoke_plume::{CellBox, SmokeConfig, SmokePlume, SmokeSource, SourceKind};
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld};
use std::collections::BTreeMap;
use std::time::Instant;

fn now() -> Instant {
    #[expect(
        clippy::disallowed_methods,
        reason = "timing harness: this program measures wall time; nothing it steps reads the clock"
    )]
    let t = Instant::now();
    t
}

fn median(ms: &[f64]) -> f64 {
    let mut s = ms.to_vec();
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

/// One scene to time
#[derive(Clone, Copy)]
struct Scene {
    extents: [usize; 3],
    cell_mm: i64,
    /// Gravity (m/s²) as a fraction
    gravity: (i64, i64),
    /// Heat of the source (K/s)
    heat: i64,
    /// A source over the whole floor, otherwise 2 x 1 x 2 cells one above it
    floor: bool,
    open: bool,
}

fn run(scene: Scene, frames: usize) {
    let Scene {
        extents: [nx, ny, nz],
        cell_mm,
        gravity,
        heat,
        floor,
        open,
    } = scene;
    let mut config = SmokeConfig::air();
    config.gravity_m_s2 = Fix128::from_ratio(gravity.0, gravity.1);
    let mut plume = SmokePlume::new(nx, ny, nz, Fix128::from_ratio(cell_mm, 1000), config)
        .expect("a box the smoke takes");
    let (lo, hi) = if floor {
        ([0, 0, 0], [nx, 1, nz])
    } else {
        ([nx / 2 - 1, 1, nz / 2 - 1], [nx / 2 + 1, 2, nz / 2 + 1])
    };
    plume
        .add_source(SmokeSource {
            cells: CellBox { lo, hi },
            kind: SourceKind::Rates {
                heat_k_per_s: Fix128::from_int(heat),
                soot_kg_m3_s: Fix128::from_ratio(1, 1000),
            },
        })
        .expect("a source inside the box");
    if open {
        plume.set_open_top().expect("before the first step");
    }
    plume.set_one_call_a_frame().expect("before the first step");
    plume.set_wall_heat_loss().expect("before the first step");
    // the timed plume is the one a page gets, or the times below are of another law
    assert!(plume.one_call_a_frame() && plume.wall_heat_loss());
    let mut world = PhysicsWorld::new(PhysicsConfig::default());
    let at = world.add_participant_typed(plume).expect("one smoke");
    let mut ms = Vec::with_capacity(frames);
    let mut by: BTreeMap<(u32, u32, u32), Vec<f64>> = BTreeMap::new();
    let mut end = "";
    for _ in 0..frames {
        let t = now();
        let stepped = world.step(Fix128::from_ratio(1, 60));
        let took = now().duration_since(t).as_secs_f64() * 1e3;
        if stepped.is_err() {
            end = "|refused";
            break;
        }
        let key = world
            .with_participant_mut(at, |p: &mut SmokePlume| {
                (
                    p.last_steps(),
                    p.last_transport_substeps(),
                    p.last_diffusion_substeps(),
                )
            })
            .expect("the smoke");
        ms.push(took);
        by.entry(key).or_default().push(took);
    }
    let name = format!(
        "box={nx}x{ny}x{nz}|cells={}|cell_mm={cell_mm}|g={}|heat={heat}|source={}|top={}",
        nx * ny * nz,
        gravity.0 as f64 / gravity.1 as f64,
        if floor { "floor" } else { "small" },
        if open { "open" } else { "closed" },
    );
    if ms.len() < 20 {
        println!("FRAME|{name}|frames={}{end}", ms.len());
        return;
    }
    let mut sorted = ms.clone();
    sorted.sort_by(f64::total_cmp);
    let worst3 = ms.windows(3).map(median).fold(0.0, f64::max);
    println!(
        "FRAME|{name}|frames={}|median={:.3}|p95={:.3}|max={:.3}|over={}|worst3={worst3:.3}|first={:.3}{end}",
        ms.len(),
        median(&ms),
        sorted[sorted.len() * 95 / 100],
        sorted[sorted.len() - 1],
        ms.iter().filter(|&&t| t > 16.7).count(),
        ms[0],
    );
    for ((steps, transport, spread), t) in &by {
        println!(
            "BY|{name}|steps={steps}|transport={transport}|spread={spread}|frames={}|median={:.3}",
            t.len(),
            median(t),
        );
    }
}

fn main() {
    let frames: usize = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(600)
        .max(20);
    for extents in [[8, 8, 8], [8, 16, 4], [8, 16, 8]] {
        for cell_mm in [10, 1] {
            for gravity in [(980_665, 100_000), (30, 1)] {
                for (floor, open) in [(false, true), (true, false), (true, true)] {
                    let scene = Scene {
                        extents,
                        cell_mm,
                        gravity,
                        heat: 3000,
                        floor,
                        open,
                    };
                    run(scene, frames);
                }
            }
        }
    }
}
