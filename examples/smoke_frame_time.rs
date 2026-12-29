//! How long one frame of 1/60 s takes for a world that holds one smoke called once a frame
//! ([`SmokePlume::set_one_call_a_frame`]), by box and by how hard the source heats.
//!
//!   FRAME|box=<nx>x<ny>x<nz>|cells=<n>|cell_mm=<l>|heat=<K/s>|top=<closed|open>|frames=<n>|
//!   median=<ms>|p95=<ms>|max=<ms>|over=<frames above 16.7 ms>|worst3=<ms>|first=<ms>
//!   BY|box=…|cells=…|heat=…|steps=<velocity steps>|transport=<m>|spread=<d>|frames=<n>|median=<ms>
//!
//! `worst3` is the largest median of three frames in a row: a frame that a busy machine
//! interrupts doesn't count there, a run of slow ones does. `BY` groups the frames by the
//! substeps the smoke took for its transport and its diffusion in the last velocity step.
//!
//! Run with `cargo run --release --example smoke_frame_time [frames]` (default 600).
//!
//! Author: Moroya Sakamoto

use alice_physics_core::smoke_plume::{CellBox, SmokeConfig, SmokePlume, SmokeSource, SourceKind};
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld};
use std::collections::BTreeMap;
use std::time::Instant;

#[expect(
    clippy::disallowed_methods,
    reason = "the measured quantity is wall-clock time; nothing of the simulation reads it"
)]
fn now() -> Instant {
    Instant::now()
}

fn median(ms: &[f64]) -> f64 {
    let mut s = ms.to_vec();
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

fn run([nx, ny, nz]: [usize; 3], cell_mm: i64, heat: i64, open: bool, frames: usize) {
    let mut plume = SmokePlume::new(
        nx,
        ny,
        nz,
        Fix128::from_ratio(cell_mm, 1000),
        SmokeConfig::air(),
    )
    .expect("a box the smoke takes");
    let middle = |n: usize| (3 * n / 8, (5 * n / 8).max(3 * n / 8 + 1));
    let ((x0, x1), (z0, z1)) = (middle(nx), middle(nz));
    plume
        .add_source(SmokeSource {
            cells: CellBox {
                lo: [x0, 1, z0],
                hi: [x1, 2, z1],
            },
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
    let cells = nx * ny * nz;
    if ms.len() < 20 {
        println!(
            "FRAME|box={nx}x{ny}x{nz}|cells={cells}|cell_mm={cell_mm}|heat={heat}|frames={}{end}",
            ms.len()
        );
        return;
    }
    let mut sorted = ms.clone();
    sorted.sort_by(f64::total_cmp);
    let worst3 = ms.windows(3).map(median).fold(0.0, f64::max);
    println!(
        "FRAME|box={nx}x{ny}x{nz}|cells={cells}|cell_mm={cell_mm}|heat={heat}|top={}|frames={}|median={:.3}|p95={:.3}|max={:.3}|over={}|worst3={worst3:.3}|first={:.3}{end}",
        if open { "open" } else { "closed" },
        ms.len(),
        median(&ms),
        sorted[sorted.len() * 95 / 100],
        sorted[sorted.len() - 1],
        ms.iter().filter(|&&t| t > 16.7).count(),
        ms[0],
    );
    for ((steps, transport, spread), t) in &by {
        println!(
            "BY|box={nx}x{ny}x{nz}|cells={cells}|heat={heat}|steps={steps}|transport={transport}|spread={spread}|frames={}|median={:.3}",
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
    for extents in [
        [4, 8, 4],
        [8, 8, 8],
        [8, 16, 4],
        [8, 16, 8],
        [8, 32, 8],
        [16, 16, 8],
        [16, 16, 16],
    ] {
        run(extents, 10, 100, false, frames);
        run(extents, 10, 3000, true, frames);
    }
    // small cells: more substeps for the same flow
    run([8, 16, 8], 1, 3000, true, frames);
    run([8, 16, 8], 2, 3000, true, frames);
}
