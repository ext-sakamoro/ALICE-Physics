//! Does a smoke in ordinary use ever stop? A minute of simulated time for every mix of heating
//! rate, source, top, cell size and gravity, with walls that take heat.
//!
//!   RUN|cell_mm=…|g=…|heat=…|source=<small|floor>|top=<closed|open>|frames=<done>|end=<ok|refused>|
//!   hottest=<K, at any time>|hottest_end=<K>|transport_most=<m>|last=<m of the last ten frames>|
//!   walls=<share of the heat given>|left=<share>|median=<ms>|max=<ms>
//!   BY|…|transport=<m>|frames=<n>|median=<ms>|max=<ms>
//!
//! `cargo run --release --example smoke_ordinary_use [frames] [lowest heat]`
//!
//! Author: Moroya Sakamoto

use alice_physics_core::smoke_plume::{
    CellBox, SmokeConfig, SmokePlume, SmokeSource, SourceKind, HEAT_QUANTUM_BITS,
};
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
    s.get(s.len() / 2).copied().unwrap_or(0.0)
}

struct Case {
    cell_mm: i64,
    gravity: (i64, i64),
    heat: i64,
    floor: bool,
    open: bool,
}

fn run(case: &Case, frames: usize) -> bool {
    let (nx, ny, nz) = (8, 16, 8);
    let mut config = SmokeConfig::air();
    config.gravity_m_s2 = Fix128::from_ratio(case.gravity.0, case.gravity.1);
    let mut plume = SmokePlume::new(nx, ny, nz, Fix128::from_ratio(case.cell_mm, 1000), config)
        .expect("a box the smoke takes");
    let cells = if case.floor {
        CellBox {
            lo: [0, 0, 0],
            hi: [nx, 1, nz],
        }
    } else {
        CellBox {
            lo: [3, 1, 3],
            hi: [5, 2, 5],
        }
    };
    plume
        .add_source(SmokeSource {
            cells,
            kind: SourceKind::Rates {
                heat_k_per_s: Fix128::from_int(case.heat),
                soot_kg_m3_s: Fix128::from_ratio(1, 1000),
            },
        })
        .expect("a source inside the box");
    if case.open {
        plume.set_open_top().expect("before the first step");
    }
    plume.set_wall_heat_loss().expect("before the first step");
    plume.set_one_call_a_frame().expect("before the first step");
    let mut world = PhysicsWorld::new(PhysicsConfig::default());
    let at = world.add_participant_typed(plume).expect("one smoke");
    let kelvin = |q: i64| q as f64 / (1u64 << HEAT_QUANTUM_BITS) as f64;
    let look = |p: &mut SmokePlume| {
        (
            p.last_transport_substeps(),
            p.heat().quanta().iter().copied().max().unwrap_or(0),
            p.ledger().heat_added,
            p.heat_to_walls(),
            p.outflow().heat_left,
        )
    };
    let mut ms = Vec::with_capacity(frames);
    let mut by: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
    let (mut hottest, mut last, mut recent, mut end) = (0, (0, 0, 0, 0, 0), Vec::new(), "ok");
    for _ in 0..frames {
        let t = now();
        let stepped = world.step(Fix128::from_ratio(1, 60));
        let took = now().duration_since(t).as_secs_f64() * 1e3;
        if let Err(e) = stepped {
            println!("STOP|{e:?}");
            end = "refused";
            break;
        }
        last = world.with_participant_mut(at, look).expect("the smoke");
        hottest = hottest.max(last.1);
        recent.push(last.0);
        ms.push(took);
        by.entry(last.0).or_default().push(took);
    }
    let name = format!(
        "cell_mm={}|g={}|heat={}|source={}|top={}",
        case.cell_mm,
        case.gravity.0 as f64 / case.gravity.1 as f64,
        case.heat,
        if case.floor { "floor" } else { "small" },
        if case.open { "open" } else { "closed" },
    );
    let given = (last.2 as f64).max(1.0);
    println!(
        "RUN|{name}|frames={}|end={end}|hottest={:.1}|hottest_end={:.1}|transport_most={}|last={:?}|walls={:.3}|left={:.3}|median={:.3}|max={:.3}",
        ms.len(),
        kelvin(hottest),
        kelvin(last.1),
        by.keys().max().copied().unwrap_or(0),
        &recent[recent.len().saturating_sub(10)..],
        last.3 as f64 / given,
        last.4 as f64 / given,
        median(&ms),
        ms.iter().copied().fold(0.0, f64::max),
    );
    for (transport, t) in &by {
        println!(
            "BY|{name}|transport={transport}|frames={}|median={:.3}|max={:.3}",
            t.len(),
            median(t),
            t.iter().copied().fold(0.0, f64::max)
        );
    }
    end == "ok"
}

fn main() {
    let number = |n: usize, or: i64| {
        std::env::args()
            .nth(n)
            .and_then(|a| a.parse().ok())
            .unwrap_or(or)
    };
    let frames = number(1, 3600) as usize;
    let lowest = number(2, 0);
    let (mut ran, mut stopped) = (0, 0);
    for cell_mm in [10, 1, 100] {
        for gravity in [(980_665, 100_000), (30, 1)] {
            for heat in [100, 500, 3000] {
                for floor in [false, true] {
                    for open in [false, true] {
                        if heat < lowest {
                            continue;
                        }
                        ran += 1;
                        stopped += u32::from(!run(
                            &Case {
                                cell_mm,
                                gravity,
                                heat,
                                floor,
                                open,
                            },
                            frames,
                        ));
                    }
                }
            }
        }
    }
    println!("TOTAL|ran={ran}|stopped={stopped}");
}
