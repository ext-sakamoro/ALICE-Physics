//! A stiff elastic solid, one frame at a time, by the two integrators on the same
//! tetrahedra: the implicit Newmark solve at one step per frame reaches the static sag with a
//! tenth of the work XPBD spends and still misses it by more.
//!
//! MODEL (`src/deformable.rs`, Approximations; `src/dynamic_fem.rs`). (a) [`DeformableBody`]
//! with `Material::NeoHookean`: XPBD at the substeps its Gauss–Seidel convergence needs
//! (`h ≲ 1/√(Σ w|∇C|²)`, 64 per frame at 1.25 cm cells for this material), first order in
//! the substep. (b) [`dynamic_fem::TransientSolver`]: Newmark average acceleration on P1
//! tetrahedra, one step per frame, each a `Fix128` conjugate gradient solve.
//!
//! Reference: the static linear elastic solve on the same mesh, the sag of a fixed-base
//! column under its own weight (`tests/analytic_deformable_static_sag.rs` holds that solve
//! against the closed form `ρ g H² / (2E)` within the base layer's share).
//!
//! oracle, accuracy: the Newmark run has no damping, so each mode oscillates about the static
//! value with the same amplitude, its phase advancing `θ = 2 atan(ω Δt / 2)` a step (average
//! acceleration keeps `|λ| = 1`). The mean of `N` consecutive samples of `A cos(kθ + φ)` is
//! at most `A / (N sin(θ / 2))`; with the largest deviation `R` seen in the window standing
//! for `A`, and `θ` of the column's slowest axial mode (the fixed-free rod,
//! `ω = π / (2H) · √(E/ρ)`, the slowest so the smallest `sin(θ/2)`), the mean sag of the
//! second half of the run lies within `R / (N sin(θ/2))` of the static sag, plus the
//! solve's tolerance.
//!
//! oracle, work (deterministic, no clock): one pass over the tetrahedra is one XPBD
//! iteration of one substep, or one conjugate gradient iteration (one stiffness product). A
//! conjugate gradient solve on `n` free unknowns ends within `n` iterations, so a Newmark
//! frame costs at most `n` passes (`n` = 48 on this column). The test compares XPBD's 64
//! substeps × 8 iterations = 512 passes a frame with the largest iteration count the run's
//! own solves returned, not with the bound `n`: XPBD spends at least ten times that, and
//! its sag is further from the reference.
//!
//! Measured on this column: Newmark mean sag +0.6 % of the static sag with 43 iterations a
//! step; XPBD 64 × 8 +24.5 %, 128 × 8 +8 % (`examples/deformable_integrators_cost.rs`
//! prints these with the wall clock).
#![cfg(feature = "std")]

use alice_physics_core::deformable::{DeformableBody, DeformableConfig, Material, NeoHookeanLaw};
use alice_physics_core::dynamic_fem::{DynamicsConfig, MassLumping, TransientSolver};
use alice_physics_core::linear_elastic_fem::{
    self, Axis, BoundaryConditions, ElasticMaterial, SolverConfig,
};
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::sdf_fem_mesh::SdfTetMesh;

#[path = "support/deformable_column.rs"]
mod column;
use column::{base_vertices, column_mesh, height, lumped_masses, max_y, top_vertices};

const SHEAR_MODULUS_PA: f64 = 4.27e5;
const POISSON: f64 = 0.49;
const YOUNG_PA: f64 = 2.0 * SHEAR_MODULUS_PA * (1.0 + POISSON);
const DENSITY: f64 = 1100.0;
const G: f64 = 9.81;
/// the conjugate gradient's relative tolerance
const CG_TOLERANCE: f64 = 1e-6;

/// the mesh in mm with the finite element boundary conditions (base fixed, gravity loads)
fn fem_setup(mesh: &SdfTetMesh) -> (SdfTetMesh, ElasticMaterial, BoundaryConditions) {
    let mm = SdfTetMesh {
        vertices: mesh
            .vertices
            .iter()
            .map(|v| [v[0] * 1000.0, v[1] * 1000.0, v[2] * 1000.0])
            .collect(),
        tets: mesh.tets.clone(),
    };
    let material =
        ElasticMaterial::new(Fix128::from_f64(YOUNG_PA * 1e-6), Fix128::from_f64(POISSON))
            .expect("E > 0, ν in range");
    let mut bc = BoundaryConditions::new();
    for i in base_vertices(mesh) {
        bc.fix(i as u32);
    }
    for (i, m) in lumped_masses(mesh, DENSITY).iter().enumerate() {
        bc.add_load(i as u32, Axis::Y, Fix128::from_f64(-m * G));
    }
    (mm, material, bc)
}

/// static sag, metres, positive downward
fn static_sag(mesh: &SdfTetMesh) -> f64 {
    let (mm, material, bc) = fem_setup(mesh);
    let sol = linear_elastic_fem::solve(&mm, &material, &bc, &SolverConfig::default())
        .expect("the column solves");
    let top = top_vertices(mesh);
    top.iter()
        .map(|&i| -sol.displacements[i][1].to_f64())
        .sum::<f64>()
        / top.len() as f64
        * 1e-3
}

fn top_sag_of_body(mesh: &SdfTetMesh, body: &DeformableBody) -> f64 {
    let top = top_vertices(mesh);
    let rest = f64::from(max_y(mesh));
    top.iter()
        .map(|&i| rest - body.positions[i].y.to_f64())
        .sum::<f64>()
        / top.len() as f64
}

fn xpbd_body(mesh: &SdfTetMesh, substeps: usize, iterations: usize) -> DeformableBody {
    let positions: Vec<Vec3Fix> = mesh
        .vertices
        .iter()
        .map(|v| {
            Vec3Fix::new(
                Fix128::from_f32(v[0]),
                Fix128::from_f32(v[1]),
                Fix128::from_f32(v[2]),
            )
        })
        .collect();
    let tets: Vec<[usize; 4]> = mesh
        .tets
        .iter()
        .map(|t| {
            [
                t.vertices[0] as usize,
                t.vertices[1] as usize,
                t.vertices[2] as usize,
                t.vertices[3] as usize,
            ]
        })
        .collect();
    let surface: Vec<[usize; 3]> = mesh
        .boundary_faces()
        .expect("a closed mesh has boundary faces")
        .iter()
        .map(|f| [f[0] as usize, f[1] as usize, f[2] as usize])
        .collect();
    let mut body = DeformableBody::new(positions, &tets, surface, Fix128::ONE);
    body.config = DeformableConfig {
        material: Material::NeoHookean(
            NeoHookeanLaw::new(Fix128::from_f64(YOUNG_PA), Fix128::from_f64(POISSON))
                .expect("E > 0, ν in range"),
        ),
        iterations,
        substeps,
        gravity: Vec3Fix::new(Fix128::ZERO, Fix128::from_f64(-G), Fix128::ZERO),
        damping: Fix128::from_ratio(90, 100),
        ..DeformableConfig::default()
    };
    for (i, m) in lumped_masses(mesh, DENSITY).iter().enumerate() {
        body.inv_masses[i] = Fix128::ONE / Fix128::from_f64(*m);
    }
    for i in base_vertices(mesh) {
        body.inv_masses[i] = Fix128::ZERO;
    }
    body
}

/// top sag of an XPBD Neo-Hookean body after `frames` frames, metres
fn xpbd_sag(mesh: &SdfTetMesh, substeps: usize, iterations: usize, frames: usize) -> f64 {
    let mut body = xpbd_body(mesh, substeps, iterations);
    let dt = Fix128::from_ratio(1, 60);
    for _ in 0..frames {
        body.step(dt);
    }
    top_sag_of_body(mesh, &body)
}

/// (top sag after every frame, metres; conjugate gradient iterations of every step), one
/// Newmark step a frame
fn newmark_run(mesh: &SdfTetMesh, frames: usize) -> (Vec<f64>, Vec<u32>) {
    let (mm, material, bc) = fem_setup(mesh);
    // tonne per mm³: 1100 kg/m³ = 1.1e-9 t/mm³
    let dynamics = DynamicsConfig::try_new(
        Fix128::from_f64(DENSITY * 1e-12),
        Fix128::from_ratio(1, 60),
        MassLumping::Lumped,
    )
    .expect("density and dt positive");
    let config = SolverConfig::try_new(20_000, Fix128::from_f64(CG_TOLERANCE))
        .expect("budget and tolerance");
    let mut solver =
        TransientSolver::new(&mm, &material, &bc, &dynamics, &config).expect("the column starts");
    let top = top_vertices(mesh);
    let mut sags = Vec::with_capacity(frames);
    let mut iterations = Vec::with_capacity(frames);
    for _ in 0..frames {
        iterations.push(solver.step().expect("a Newmark step solves"));
        let u = solver.displacements();
        sags.push(
            top.iter().map(|&i| -u[3 * i + 1].to_f64()).sum::<f64>() / top.len() as f64 * 1e-3,
        );
    }
    (sags, iterations)
}

#[test]
fn one_newmark_step_a_frame_reaches_the_static_sag_with_a_tenth_of_the_xpbd_work() {
    let mesh = column_mesh(0.0125, 0.00625, 0.025);
    let fem = static_sag(&mesh);
    assert!(fem > 0.0, "the column sags under its weight: {fem:e}");

    // accuracy
    let frames = 120;
    let (sags, iterations) = newmark_run(&mesh, frames);
    let window = &sags[frames / 2..];
    let n = window.len() as f64;
    let mean = window.iter().sum::<f64>() / n;
    let amplitude = window.iter().map(|s| (s - fem).abs()).fold(0.0, f64::max);
    let omega = std::f64::consts::PI / (2.0 * height(&mesh)) * (YOUNG_PA / DENSITY).sqrt();
    #[allow(
        clippy::disallowed_methods,
        reason = "analytic reference: the phase a step of the slowest mode and the bound on the window's mean, in f64 from the closed form, never by the code under test"
    )]
    let bound = {
        let theta = 2.0 * (omega / 60.0 / 2.0).atan();
        amplitude / (n * (theta / 2.0).sin()) + CG_TOLERANCE * fem
    };
    assert!(
        amplitude > 0.0,
        "the undamped run oscillates about the static sag (else the bound is vacuous)"
    );
    assert!(
        (mean - fem).abs() <= bound,
        "Newmark mean sag {mean:e} m vs static {fem:e} m: off by {:e}, bound {bound:e} (R {amplitude:e})",
        (mean - fem).abs()
    );

    // work
    let free = 3 * (mesh.vertices.len() - base_vertices(&mesh).len());
    let most = iterations.iter().copied().max().expect("frames > 0") as usize;
    assert!(
        most <= free,
        "a conjugate gradient solve on {free} free unknowns took {most} iterations"
    );
    let (substeps, xpbd_iterations) = (64, 8);
    let xpbd_work = substeps * xpbd_iterations;
    assert!(
        most > 0,
        "the Newmark run solved something (else the ratio is vacuous)"
    );
    assert!(
        xpbd_work >= 10 * most,
        "XPBD's {xpbd_work} passes a frame are at least ten times the {most} the run's own Newmark solves took at most"
    );
    let xpbd = xpbd_sag(&mesh, substeps, xpbd_iterations, 60);
    assert!(
        (xpbd - fem).abs() > (mean - fem).abs(),
        "XPBD at {xpbd_work} passes a frame ({xpbd:e} m) is further from the static sag {fem:e} m than Newmark ({mean:e} m)"
    );
}
