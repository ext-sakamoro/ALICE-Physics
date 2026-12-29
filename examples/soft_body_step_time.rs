//! What a step of a soft body on the ground costs: a block of tetrahedra dropped on a plane,
//! by its size, its stiffness, the length of the step and the tolerance of its solver.
//!
//! ```text
//! cargo run --release --example soft_body_step_time
//! ```

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "timing harness: it reads the clock and nothing here is stepped by it"
)]

use std::time::Instant;

use alice_physics_core::damping_rayleigh::RayleighCoefficients;
use alice_physics_core::dynamic_fem::{CorotationalTransientSolver, DynamicsConfig, MassLumping};
use alice_physics_core::linear_elastic_fem::{
    Axis, BoundaryConditions, ElasticMaterial, SolverConfig,
};
use alice_physics_core::math::Fix128;
use alice_physics_core::sdf_fem_mesh::{SdfTetMesh, Tetrahedron};

const DENSITY: f64 = 1e-9; // t/mm³, water

/// `n` cubes of `cell` mm along each axis from the plane `y = 20` up, six tetrahedra each
fn block(n: [usize; 3], cell: f32) -> SdfTetMesh {
    let at = |i: usize, j: usize, k: usize| ((i * (n[1] + 1) + j) * (n[2] + 1) + k) as u32;
    let mut mesh = SdfTetMesh::default();
    for i in 0..=n[0] {
        for j in 0..=n[1] {
            for k in 0..=n[2] {
                mesh.vertices
                    .push([i as f32 * cell, 20.0 + j as f32 * cell, k as f32 * cell]);
            }
        }
    }
    let paths = [
        [(1, 0, 0), (1, 1, 0)],
        [(1, 0, 0), (1, 0, 1)],
        [(0, 1, 0), (1, 1, 0)],
        [(0, 1, 0), (0, 1, 1)],
        [(0, 0, 1), (1, 0, 1)],
        [(0, 0, 1), (0, 1, 1)],
    ];
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                for [(a, b, c), (d, e, f)] in paths {
                    mesh.tets.push(Tetrahedron {
                        vertices: [
                            at(i, j, k),
                            at(i + a, j + b, k + c),
                            at(i + d, j + e, k + f),
                            at(i + 1, j + 1, k + 1),
                        ],
                    });
                }
            }
        }
    }
    mesh
}

fn main() {
    for (name, n, cell) in [
        ("cube 2", [2usize, 2, 2], 50.0f32),
        ("cube 3", [3, 3, 3], 33.0),
        ("cube 4", [4, 4, 4], 25.0),
        ("cube 6", [6, 6, 6], 17.0),
        ("tower 2x8", [2, 8, 2], 25.0),
    ] {
        let mesh = block(n, cell);
        let share = DENSITY * f64::from(cell).powi(3) / 24.0;
        for (young, poisson) in [(0.01, 0.3), (0.1, 0.3), (0.1, 0.45), (1.0, 0.3)] {
            for steps in [1i64, 2, 4] {
                for tolerance in [1e-3, 1e-5] {
                    let mut bc = BoundaryConditions::new();
                    for t in &mesh.tets {
                        for &v in &t.vertices {
                            bc.add_load(v, Axis::Y, Fix128::from_f64(-9810.0 * share));
                        }
                    }
                    let dt = Fix128::from_ratio(1, 60 * steps);
                    let label = format!(
                        "SOFT|{name}|{}|{}|E={young}|nu={poisson}|{steps}|tol={tolerance:e}",
                        mesh.tets.len(),
                        mesh.vertices.len()
                    );
                    let made = CorotationalTransientSolver::new(
                        &mesh,
                        &ElasticMaterial::new(Fix128::from_f64(young), Fix128::from_f64(poisson))
                            .expect("a material"),
                        &bc,
                        &DynamicsConfig::try_new(
                            Fix128::from_f64(DENSITY),
                            dt,
                            MassLumping::Lumped,
                        )
                        .expect("dynamics"),
                        &SolverConfig::try_new(2000, Fix128::from_f64(tolerance)).expect("solver"),
                    );
                    let mut body = match made {
                        Ok(b) => b,
                        Err(e) => {
                            println!("{label}|refused {e:?}");
                            continue;
                        }
                    };
                    body.set_ground(Some(Fix128::ZERO));
                    body.set_damping(Some(RayleighCoefficients {
                        alpha: Fix128::ZERO,
                        beta: Fix128::from_ratio(1, 200),
                    }));
                    let (mut ms, mut its, mut stop) = (Vec::new(), Vec::new(), None);
                    for step in 0..60 * steps {
                        let start = Instant::now();
                        let r = body.step();
                        ms.push(start.elapsed().as_secs_f64() * 1e3);
                        match r {
                            Ok(i) => its.push(i),
                            Err(e) => {
                                stop = Some(format!("step {step}: {e:?}"));
                                break;
                            }
                        }
                    }
                    let low = (0..mesh.vertices.len())
                        .map(|i| {
                            f64::from(mesh.vertices[i][1])
                                + body.displacements()[3 * i + 1].to_f64()
                        })
                        .fold(f64::INFINITY, f64::min);
                    ms.sort_by(f64::total_cmp);
                    its.sort_unstable();
                    println!(
                        "{label}|median={:.3}|p95={:.3}|max={:.3} ms|iterations median={:?} max={:?}|lowest={low:.3} mm|stop={stop:?}",
                        ms[ms.len() / 2],
                        ms[ms.len() * 95 / 100],
                        ms[ms.len() - 1],
                        its.get(its.len() / 2),
                        its.last()
                    );
                }
            }
        }
    }
}
