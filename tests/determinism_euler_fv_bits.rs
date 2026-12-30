//! Pins the bits of `euler_fv`: every solver, reconstruction, integrator and pair of ends.
//!
//! These digests say only that a change left the results as they were. Whether the results are
//! right is the business of `analytic_euler_fv` and `indep_euler_fv_riemann`. The values were
//! read from a run of the code before `euler_fv` was made generic over its arithmetic.

#![cfg(feature = "std")]

use alice_physics_core::euler_fv::{
    exact_riemann, numerical_flux, Boundary, Conserved, EulerConfig, EulerFv1d, Limiter, Primitive,
    Reconstruction, RiemannSolver, TimeIntegrator,
};
use alice_physics_core::math::Fix128;

const CELLS: i64 = 24;
const STEPS: usize = 12;

const SOLVERS: [RiemannSolver; 2] = [RiemannSolver::Exact, RiemannSolver::Hllc];
const RECONSTRUCTIONS: [Reconstruction; 3] = [
    Reconstruction::FirstOrder,
    Reconstruction::Muscl(Limiter::Minmod),
    Reconstruction::Muscl(Limiter::VanLeer),
];
const INTEGRATORS: [TimeIntegrator; 2] = [TimeIntegrator::ForwardEuler, TimeIntegrator::SspRk2];
const ENDS: [(Boundary, Boundary); 5] = [
    (Boundary::Transmissive, Boundary::Transmissive),
    (Boundary::ReflectiveWall, Boundary::ReflectiveWall),
    (Boundary::Transmissive, Boundary::ReflectiveWall),
    (Boundary::ReflectiveWall, Boundary::Transmissive),
    (Boundary::Periodic, Boundary::Periodic),
];

/// One digest per solver and reconstruction, in the order of the two lists above.
const RUNS: [u64; 6] = [
    0x0bfc_b646_d743_7ca5,
    0xd1d3_9254_8c9d_0ea8,
    0xda0b_ee4e_4e0f_6428,
    0xbb27_073d_6a67_4845,
    0x1939_b706_7ad4_e049,
    0xfffb_e74d_64a8_41a8,
];
/// The Riemann problem alone: star states, samples and interface fluxes.
const RIEMANN: u64 = 0xea64_87bf_fa4d_faee;

struct Fnv(u64);

impl Fnv {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn number(&mut self, v: Fix128) {
        for b in v.hi.to_le_bytes().into_iter().chain(v.lo.to_le_bytes()) {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn cell(&mut self, c: &Conserved) {
        self.number(c.rho);
        self.number(c.mom);
        self.number(c.energy);
    }
}

fn state(rho: (i64, i64), u: (i64, i64), p: (i64, i64)) -> Primitive {
    Primitive {
        rho: Fix128::from_ratio(rho.0, rho.1),
        u: Fix128::from_ratio(u.0, u.1),
        p: Fix128::from_ratio(p.0, p.1),
    }
}

/// A jump in the middle, a slope in every quantity, and gas that moves at both ends.
fn initial() -> Vec<Primitive> {
    (0..CELLS)
        .map(|i| {
            if i < CELLS / 2 {
                state((100 + i, 100), (30 + 2 * i, 100), (110 - i, 100))
            } else {
                state((12 + i, 100), (-(i + 3), 90), (4 + i, 200))
            }
        })
        .collect()
}

fn run(config: EulerConfig) -> EulerFv1d {
    let mut tube = EulerFv1d::new(config, Fix128::from_ratio(1, CELLS), &initial())
        .expect("the start is a valid gas");
    for _ in 0..STEPS {
        tube.step().expect("the run stays a valid gas");
    }
    tube
}

#[test]
fn every_configuration_keeps_its_bits() {
    let mut got = Vec::new();
    let mut each = Vec::new();
    for solver in SOLVERS {
        for reconstruction in RECONSTRUCTIONS {
            let mut group = Fnv::new();
            for time in INTEGRATORS {
                for (left, right) in ENDS {
                    let tube = run(EulerConfig {
                        gamma: Fix128::from_ratio(7, 5),
                        solver,
                        reconstruction,
                        time,
                        cfl: Fix128::from_ratio(2, 5),
                        left,
                        right,
                    });
                    let mut own = Fnv::new();
                    own.number(tube.time());
                    for c in tube.cells() {
                        own.cell(c);
                        group.cell(c);
                    }
                    group.number(tube.time());
                    each.push(own.0);
                }
            }
            println!("EULERBITS|{solver:?}|{reconstruction:?}|{:#018x}", group.0);
            got.push(group.0);
        }
    }
    // Each setting has to reach the result, or its pin would say nothing.
    assert_eq!(each.len(), 60);
    let runs = each.len();
    each.sort_unstable();
    each.dedup();
    assert_eq!(each.len(), runs, "two settings gave the same cells");
    assert_eq!(got, RUNS);
}

#[test]
fn the_riemann_problem_keeps_its_bits() {
    let gamma = Fix128::from_ratio(7, 5);
    // Two rarefactions, two shocks, one of each both ways round, and equal states.
    let pairs = [
        (
            state((1, 1), (-1, 2), (1, 1)),
            state((1, 1), (1, 2), (1, 1)),
        ),
        (
            state((1, 1), (3, 4), (1, 1)),
            state((1, 2), (-3, 4), (4, 5)),
        ),
        (
            state((1, 1), (0, 1), (1, 1)),
            state((1, 8), (0, 1), (1, 10)),
        ),
        (
            state((1, 8), (1, 7), (1, 10)),
            state((1, 1), (1, 9), (1, 1)),
        ),
        (
            state((3, 7), (2, 9), (5, 11)),
            state((3, 7), (2, 9), (5, 11)),
        ),
    ];
    let mut all = Fnv::new();
    let mut read = 0;
    for (l, r) in &pairs {
        let star = exact_riemann(gamma, l, r).expect("a star state exists");
        all.number(star.p);
        all.number(star.u);
        for k in -8..=8 {
            let w = star.sample(gamma, l, r, Fix128::from_ratio(k, 4));
            all.number(w.rho);
            all.number(w.u);
            all.number(w.p);
            read += 1;
        }
        for solver in SOLVERS {
            all.cell(&numerical_flux(solver, gamma, l, r).expect("a flux exists"));
            read += 1;
        }
    }
    assert_eq!(read, 95);
    println!("EULERBITS|riemann|{:#018x}", all.0);
    assert_eq!(all.0, RIEMANN);
}
