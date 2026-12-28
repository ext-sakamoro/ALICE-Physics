//! Step time of a smoke plume in a world, by box, top and heat of its source: under the
//! default solver (8 world substeps per step), timed over world steps of 1/60 s after 10
//! warm-up steps. Prints one line per case:
//!
//!   SMOKE|top=<t>|heat_k_s=<r>|cell_mm=<l>|box=<nx>x<ny>x<nz>|cells=<n>|cycles=<c>|
//!   steps=<s>|transport=<m>|diffusion=<d>|median_ms=<t>|max_ms=<t>|ns_per_cell_step=<t>|
//!   once_ms=<t>|once_max_ms=<t>|once_steps=<s>|once_transport=<m>|
//!   frames=<f>|ledger=<l>|twin=<w>
//!
//! (on one line). `cycles` is the projection's multigrid cycles per velocity step, `steps`
//! the most velocity steps in one world substep, `transport` and `diffusion` the most
//! substeps of the scalars in one velocity step, `ns_per_cell_step` the median time over
//! cells times velocity steps in a world step. The maxima are over every world substep: they
//! are read from a twin of the plume, advanced beside the world without being timed, because
//! after a world step only its last substep can be read. `twin` says whether the plume in the
//! world and the twin end in the same state, byte for byte. `ledger` compares the sums over
//! the cells with what the plume must hold after every step: the number of steps compared, or
//! `off@<frame>`. The `once` figures are for a third plume that advances by the whole 1/60 s in
//! one call instead of once per world substep: it takes the velocity steps its own limit asks
//! for (`once_steps`) and no more.
//!
//! The source is a plate a quarter of the box wide, one cell above the floor, and gives heat
//! at the printed rate and soot at 1e-3 kg/(m³·s). The times say what a step costs; they
//! prove nothing about how a plume rises (see the MODEL of `smoke_plume`).
//!
//! A step the plume refuses ends the case with `refused=<frame>`. A case that has run longer
//! than the time budget of this program, 120 s with the other two plumes, ends with `cut=<frame>`: that
//! is the program's own limit and not a refusal.
//!
//! Run with `cargo run --release --example smoke_step_time [steps timed]` (default 50).
//!
//! Author: Moroya Sakamoto

use alice_physics_core::math::Fix128;
use alice_physics_core::smoke_plume::{CellBox, SmokeConfig, SmokePlume, SmokeSource, SourceKind};
use alice_physics_core::solver::{PhysicsWorld, SolverConfig};
use alice_physics_core::world_participant::Participant;
use std::time::Instant;

/// World steps before the timing starts
const WARM_UP: usize = 10;
/// Wall-clock limit of one case, all three plumes together (s)
const BUDGET_S: f64 = 120.0;

/// One case to time
#[derive(Clone, Copy)]
struct Case {
    extents: [usize; 3],
    /// Cell side (mm)
    cell_mm: i64,
    /// Heat of the source (K/s)
    heat_k_s: i64,
    open_top: bool,
}

/// The most substeps of each kind in any advance so far
#[derive(Default)]
struct Most {
    steps: u32,
    transport: u32,
    diffusion: u32,
}

impl Most {
    fn see(&mut self, p: &SmokePlume) {
        self.steps = self.steps.max(p.last_steps());
        self.transport = self.transport.max(p.last_transport_substeps());
        self.diffusion = self.diffusion.max(p.last_diffusion_substeps());
    }
}

/// The middle and the largest of the times, NaN for none
fn median_max(ms: &mut [f64]) -> (f64, f64) {
    ms.sort_by(f64::total_cmp);
    match (ms.get(ms.len() / 2), ms.last()) {
        (Some(a), Some(b)) => (*a, *b),
        _ => (f64::NAN, f64::NAN),
    }
}

fn plume(case: &Case, gravity: Fix128) -> SmokePlume {
    let [nx, ny, nz] = case.extents;
    let mut config = SmokeConfig::air();
    config.gravity_m_s2 = gravity;
    let cell = Fix128::from_ratio(case.cell_mm, 1000);
    let mut p = SmokePlume::new(nx, ny, nz, cell, config).expect("a box the plume takes");
    if case.open_top {
        p.set_open_top().expect("not stepped yet");
    }
    // the middle quarter of the floor along x and z
    let middle = |n: usize| (3 * n / 8, 5 * n / 8);
    let ((x0, x1), (z0, z1)) = (middle(nx), middle(nz));
    p.add_source(SmokeSource {
        cells: CellBox {
            lo: [x0, 1, z0],
            hi: [x1, 2, z1],
        },
        kind: SourceKind::Rates {
            heat_k_per_s: Fix128::from_int(case.heat_k_s),
            soot_kg_m3_s: Fix128::from_ratio(1, 1000),
        },
    })
    .expect("a source inside the box");
    p
}

/// Whether the cells hold what the plume was given less what left, both scalars, and
/// something was given at all
fn ledger_closes(p: &SmokePlume) -> bool {
    p.ledger().heat_added > 0
        && p.ledger().soot_added > 0
        && p.heat().total() == Some(p.heat_held_expected())
        && p.soot().total() == Some(p.soot_held_expected())
}

fn state(p: &SmokePlume) -> Vec<u8> {
    let mut bytes = Vec::new();
    p.write_state(&mut bytes);
    bytes
}

fn main() {
    let timed: usize = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(50);
    for extents in [[16, 16, 16], [16, 32, 16], [32, 16, 32], [32, 32, 32]] {
        for (heat_k_s, open_top) in [(100, false), (100, true), (2000, true)] {
            run(
                &Case {
                    extents,
                    cell_mm: 10,
                    heat_k_s,
                    open_top,
                },
                timed,
            );
        }
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "the measured quantity is wall-clock time; nothing of the simulation reads it"
)]
fn run(case: &Case, timed: usize) {
    let mut w = PhysicsWorld::new(SolverConfig::default());
    let gravity = -w.config.gravity.y;
    let mut twin = plume(case, gravity);
    let mut once = twin.clone();
    let cycles = twin.config().multigrid_cycles;
    let index = w
        .add_participant_typed(plume(case, gravity))
        .expect("registered");
    let substeps = w.config.substeps;
    let dt = Fix128::from_ratio(1, 60);
    // the division the world makes, so the twin takes the same substeps to the last bit
    let h = dt / Fix128::from_int(substeps as i64);

    let mut most = Most::default();
    let mut once_most = Most::default();
    let mut once_ms: Vec<f64> = Vec::new();
    let mut ms: Vec<f64> = Vec::new();
    let mut compared = 0usize;
    let mut off = None;
    let mut end = String::new();
    let start = Instant::now();
    for frame in 0..WARM_UP + timed {
        let t = Instant::now();
        let stepped = w.step(dt);
        let took = t.elapsed().as_secs_f64() * 1e3;
        if stepped.is_err() {
            end = format!("|refused={frame}");
            break;
        }
        if frame >= WARM_UP {
            ms.push(took);
        }
        for _ in 0..substeps {
            twin.advance(h)
                .expect("the world's plume took this substep");
            most.see(&twin);
        }
        let t = Instant::now();
        let advanced = once.advance(dt);
        let took = t.elapsed().as_secs_f64() * 1e3;
        if advanced.is_err() {
            end = format!("|once_refused={frame}");
            break;
        }
        once_most.see(&once);
        if frame >= WARM_UP {
            once_ms.push(took);
        }
        let closes = w
            .with_participant_mut::<SmokePlume, _>(index, |p| ledger_closes(p))
            .expect("the plume");
        compared += 1;
        if !closes && off.is_none() {
            off = Some(frame);
        }
        if start.elapsed().as_secs_f64() > BUDGET_S {
            end = format!("|cut={frame}");
            break;
        }
    }

    let same = w
        .with_participant_mut::<SmokePlume, _>(index, |p| state(p))
        .expect("the plume")
        == state(&twin);
    let ledger = match off {
        Some(frame) => format!("off@{frame}"),
        None => format!("{compared}"),
    };
    let (median, max) = median_max(&mut ms);
    let (once_median, once_max) = median_max(&mut once_ms);
    let [nx, ny, nz] = case.extents;
    let cells = nx * ny * nz;
    let work = cells as f64 * substeps as f64 * f64::from(most.steps);
    println!(
        "SMOKE|top={}|heat_k_s={}|cell_mm={}|box={nx}x{ny}x{nz}|cells={cells}|cycles={cycles}|steps={}|transport={}|diffusion={}|median_ms={median:.3}|max_ms={max:.3}|ns_per_cell_step={:.1}|once_ms={once_median:.3}|once_max_ms={once_max:.3}|once_steps={}|once_transport={}|frames={}|ledger={ledger}|twin={}{end}",
        if case.open_top { "open" } else { "closed" },
        case.heat_k_s,
        case.cell_mm,
        most.steps,
        most.transport,
        most.diffusion,
        median * 1e6 / work,
        once_most.steps,
        once_most.transport,
        ms.len(),
        if same { "same" } else { "differs" },
    );
}
