//! Where the time of one velocity step of a smoke plume goes, by box. A plume is warmed up
//! by 30 steps of 1/60 s, then each part of its step is timed on copies of the state it has
//! reached, so nothing timed here changes the next measurement. One line per case:
//!
//!   PARTS|box=<nx>x<ny>x<nz>|cells=<n>|transport=<m>|whole_ms=<t>|clone_ms=<t>|
//!   flow_ms=<t>|project6_ms=<t>|project1_ms=<t>|cycle_ms=<t>|advect_ms=<t>|
//!   advect_plain_ms=<t>|viscosity_ms=<t>|carry_ms=<t>|spread_ms=<t>|sum_over_whole=<r>
//!
//! `whole` is `step_once` (one velocity step), `clone` the copy that `advance` makes, `flow`
//! the solver's step with six multigrid cycles, `project6` and `project1` the pressure
//! projection alone with six cycles and one, `cycle` a fifth of their difference, `advect`
//! what is left of `flow` without viscosity and projection, `advect_plain` the same with the
//! one-pass scheme, `viscosity` what the diffusion of the velocity adds, `carry` heat and
//! soot moved by the flow in all their substeps, `spread` the diffusion of the heat.
//! `sum_over_whole` is `(flow + carry + spread) / whole`: far from 1 means that a part is
//! missing or counted twice, and the line then says nothing.
//!
//! A second line gives the largest divergence left by 1 to 6 cycles, from the same field, and
//! from the same field with its pressure set to zero, over the largest before:
//!
//!   LEFT|box=…|kept=<r1>,…,<r6>|zero=<r1>,…,<r6>
//!
//! and one line at the start the time of the arithmetic, in ns per operation:
//!
//!   OPS|add=<t>|mul=<t>|div=<t>
//!
//! Run with `cargo run --release --example smoke_step_parts [repetitions]` (default 30).
//!
//! Author: Moroya Sakamoto

use alice_physics_core::cfd_solver::{AdvectionScheme, CfdSolver};
use alice_physics_core::eulerian_grid::{project_pressure_multigrid, MacGrid};
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::smoke_plume::{
    CellBox, QuantaField, SmokeConfig, SmokePlume, SmokeSource, SourceKind,
};
use std::hint::black_box;
use std::time::Instant;

/// The median time in ms of `f` on a fresh copy of `state`; the copy is not timed
#[expect(
    clippy::disallowed_methods,
    reason = "the measured quantity is wall-clock time; nothing of the simulation reads it"
)]
fn time<S: Clone, R>(reps: usize, state: &S, mut f: impl FnMut(&mut S) -> R) -> f64 {
    let mut ms: Vec<f64> = (0..reps)
        .map(|_| {
            let mut s = state.clone();
            let t = Instant::now();
            black_box(f(&mut s));
            let took = t.elapsed().as_secs_f64() * 1e3;
            black_box(&s);
            took
        })
        .collect();
    ms.sort_by(f64::total_cmp);
    ms[ms.len() / 2]
}

/// The time of one operation in ns over a chain in which each needs the one before
fn op_ns(reps: usize, f: impl Fn(Fix128, Fix128) -> Fix128) -> f64 {
    const CHAIN: usize = 100_000;
    let y = black_box(Fix128::from_ratio(1_000_003, 1_000_000));
    let ms = time(reps, &Fix128::from_ratio(7, 5), |x| {
        for _ in 0..CHAIN {
            *x = f(*x, y);
        }
    });
    ms * 1e6 / CHAIN as f64
}

/// The largest divergence of any cell, without sign
fn most_divergence(g: &MacGrid) -> f64 {
    let mut most = 0.0_f64;
    for k in 0..g.nz {
        for j in 0..g.ny {
            for i in 0..g.nx {
                most = most.max(g.divergence(i, j, k).to_f64().abs());
            }
        }
    }
    most
}

fn main() {
    let reps: usize = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(30)
        .max(1);
    println!(
        "OPS|add={:.2}|mul={:.2}|div={:.2}",
        op_ns(reps, |a, b| a + b),
        op_ns(reps, |a, b| a * b),
        op_ns(reps, |a, b| a / b),
    );
    for extents in [
        [8, 8, 8],
        [8, 16, 8],
        [16, 16, 16],
        [16, 32, 16],
        [32, 32, 32],
    ] {
        run(extents, reps);
    }
}

fn run([nx, ny, nz]: [usize; 3], reps: usize) {
    let config = SmokeConfig::air();
    let cell = Fix128::from_ratio(1, 100);
    let mut plume = SmokePlume::new(nx, ny, nz, cell, config).expect("a box the plume takes");
    let middle = |n: usize| (3 * n / 8, 5 * n / 8);
    let ((x0, x1), (z0, z1)) = (middle(nx), middle(nz));
    plume
        .add_source(SmokeSource {
            cells: CellBox {
                lo: [x0, 1, z0],
                hi: [x1, 2, z1],
            },
            kind: SourceKind::Rates {
                heat_k_per_s: Fix128::from_int(100),
                soot_kg_m3_s: Fix128::from_ratio(1, 1000),
            },
        })
        .expect("a source inside the box");
    for _ in 0..30 {
        plume
            .advance(Fix128::from_ratio(1, 60))
            .expect("the warm-up");
    }
    let config = *plume.config();
    let dt = config.step_max;
    let whole = time(reps, &plume, |p| p.step_once(dt).expect("one step"));
    let clone = time(reps, &plume, |p| p.clone());

    // the plume's solver, set up as `SmokePlume::new` does, on the field it has reached
    let mut solver = CfdSolver::new(nx, ny, nz, cell);
    solver.grid = plume.velocity().clone();
    solver.density_kg_m3 = config.density_kg_m3;
    solver.dynamic_viscosity_pas = config.viscosity_pas;
    solver.gravity = Vec3Fix::ZERO;
    solver.advection_scheme = AdvectionScheme::Bfecc;
    let cycles = config.multigrid_cycles;
    let flow = time(reps, &solver, |s| s.step_multigrid(dt, cycles));
    let mut inviscid = solver.clone();
    inviscid.dynamic_viscosity_pas = Fix128::ZERO;
    let without = time(reps, &inviscid, |s| s.step_multigrid(dt, cycles));
    inviscid.advection_scheme = AdvectionScheme::SemiLagrangian;
    let plain = time(reps, &inviscid, |s| s.step_multigrid(dt, cycles));

    // a field to project: the buoyancy of one step, as the plume adds it before the solver
    let mut pushed = plume.velocity().clone();
    let kick = config.beta_per_k * config.gravity_m_s2 * dt;
    for k in 0..nz {
        for j in 1..ny {
            for i in 0..nx {
                let mean = (plume.excess_k(i, j - 1, k) + plume.excess_k(i, j, k)).half();
                let at = i + nx * (j + (ny + 1) * k);
                pushed.v[at] = pushed.v[at] + mean * kick;
            }
        }
    }
    let project = |n: u32| {
        time(reps, &pushed, |g| {
            project_pressure_multigrid(g, dt, config.density_kg_m3, n);
        })
    };
    let (six, one) = (project(6), project(1));

    let courant = QuantaField::max_out_courant(plume.velocity(), dt);
    let sub = (courant * Fix128::from_int(2)).ceil().hi.max(1);
    let sdt = dt.div_int(sub);
    let scalars = (plume.heat().clone(), plume.soot().clone());
    let carry = time(reps, &scalars, |(heat, soot)| {
        for _ in 0..sub {
            heat.step(plume.velocity(), sdt, false);
            soot.step(plume.velocity(), sdt, false);
        }
    });
    let d = config.heat_diffusivity_m2_s * dt / (cell * cell);
    let times = (d * Fix128::from_int(6)).ceil().hi.max(1);
    let spread = time(reps, plume.heat(), |heat| {
        for _ in 0..times {
            heat.diffuse(d.div_int(times), false);
        }
    });

    println!(
        "PARTS|box={nx}x{ny}x{nz}|cells={}|transport={sub}|whole_ms={whole:.4}|clone_ms={clone:.4}|flow_ms={flow:.4}|project6_ms={six:.4}|project1_ms={one:.4}|cycle_ms={:.4}|advect_ms={:.4}|advect_plain_ms={:.4}|viscosity_ms={:.4}|carry_ms={carry:.4}|spread_ms={spread:.4}|sum_over_whole={:.3}",
        nx * ny * nz,
        (six - one) / 5.0,
        without - six,
        plain - six,
        flow - without,
        (flow + carry + spread) / whole,
    );

    let before = most_divergence(&pushed);
    assert!(before > 0.0, "nothing to project");
    let left = |start: &MacGrid| {
        (1..=6)
            .map(|n| {
                let mut g = start.clone();
                project_pressure_multigrid(&mut g, dt, config.density_kg_m3, n);
                format!("{:.2e}", most_divergence(&g) / before)
            })
            .collect::<Vec<_>>()
            .join(",")
    };
    let kept = left(&pushed);
    pushed.pressure.iter_mut().for_each(|p| *p = Fix128::ZERO);
    println!("LEFT|box={nx}x{ny}x{nz}|kept={kept}|zero={}", left(&pushed));
}
