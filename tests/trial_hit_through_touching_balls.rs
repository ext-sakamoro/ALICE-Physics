//! Trial, prints only: which contacts are in the solve when a ball hits a row of
//! touching balls, or a ball resting on a static one, and the speeds after each
//! substep.

#![cfg(feature = "std")]

use alice_physics_core::material::{PhysicsMaterial, DEFAULT_MATERIAL};
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::solver::{PhysicsWorld, RigidBody, SolverBackend, SolverConfig};

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}

fn world(backend: SolverBackend, g: f64, iterations: usize) -> (PhysicsWorld, u16) {
    let mut w = PhysicsWorld::new(SolverConfig {
        gravity: Vec3Fix::new(Fix128::ZERO, fx(-g), Fix128::ZERO),
        solver_backend: backend,
        substeps: 1,
        iterations,
        damping_rate: Fix128::ZERO,
        ..SolverConfig::default()
    });
    let m = w
        .material_table
        .register(PhysicsMaterial::new(0, Fix128::ZERO, Fix128::ONE));
    w.material_table
        .set_pair_override(m, m, Fix128::ZERO, Fix128::ONE);
    w.material_table
        .set_pair_override(m, DEFAULT_MATERIAL, Fix128::ZERO, Fix128::ONE);
    (w, m)
}

/// Three balls of radius 0.25 along x, the first at 1 m/s and 1/64 short of the
/// second, the last two with their surfaces `gap` apart (negative: overlapping).
fn row(backend: SolverBackend, g: f64, gap: f64, iterations: usize) -> usize {
    let (mut w, m) = world(backend, g, iterations);
    let ids: Vec<usize> = [-0.015_625, 0.5, 1.0 + gap]
        .iter()
        .enumerate()
        .map(|(k, &x)| {
            let mut b = RigidBody::new_dynamic(
                Vec3Fix::new(fx(x), Fix128::ZERO, Fix128::ZERO),
                Fix128::ONE,
            );
            if k == 0 {
                b.velocity = Vec3Fix::UNIT_X;
            }
            let id = w.add_body_with_radius(b, fx(0.25));
            w.set_body_material(id, m);
            id
        })
        .collect();
    println!("ROW {backend:?} g {g} gap {gap:e} iterations {iterations}");
    let mut last = vec![1.0, 0.0, 0.0];
    let mut changes = 0;
    for s in 1..=40 {
        w.step(Fix128::from_ratio(1, 480)).expect("not refused");
        let v: Vec<f64> = ids
            .iter()
            .map(|&i| w.bodies[i].velocity.x.to_f64())
            .collect();
        if v.iter().zip(&last).any(|(a, b)| (a - b).abs() > 1e-6) {
            changes += 1;
            println!(
                "  substep {s}: contacts {} speeds {:.6} {:.6} {:.6}",
                w.contact_constraints.len(),
                v[0],
                v[1],
                v[2]
            );
        }
        last = v;
    }
    println!("  end: {:.6} {:.6} {:.6}", last[0], last[1], last[2]);
    changes
}

/// A 3 kg ball at 3 m/s down on a 2 kg ball touching a static one.
fn stack(backend: SolverBackend, g: f64, iterations: usize) -> usize {
    let (mut w, m) = world(backend, g, iterations);
    let at = |y: f64| Vec3Fix::new(Fix128::ZERO, fx(y), Fix128::ZERO);
    w.add_body_with_radius(RigidBody::new_static(at(0.0)), fx(0.5));
    let lower = w.add_body_with_radius(RigidBody::new_dynamic(at(1.0), fx(2.0)), fx(0.5));
    let upper = w.add_body_with_radius(RigidBody::new_dynamic(at(2.0), fx(3.0)), fx(0.5));
    w.set_body_material(lower, m);
    w.set_body_material(upper, m);
    w.get_body_mut(upper).expect("upper").velocity = at(-3.0);
    println!("STACK {backend:?} g {g} iterations {iterations}");
    for s in 1..=3 {
        w.step(Fix128::from_ratio(1, 240)).expect("not refused");
        println!(
            "  substep {s}: contacts {} lower {:.6} upper {:.6}",
            w.contact_constraints.len(),
            w.get_body(lower).expect("lower").velocity.y.to_f64(),
            w.get_body(upper).expect("upper").velocity.y.to_f64()
        );
    }
    3
}

#[test]
fn print_the_hits() {
    let mut hits = 0;
    for backend in [SolverBackend::Xpbd, SolverBackend::Tgs] {
        for (g, gap) in [
            (0.0, 0.0),
            (0.0, -1e-9),
            (0.0, -1e-6),
            (0.0, 1e-6),
            (9.81, 0.0),
        ] {
            for iterations in [4, 64] {
                let n = row(backend, g, gap, iterations);
                assert!(n > 0, "the first ball never hit");
                hits += n;
            }
        }
        for g in [9.81, 0.0] {
            hits += stack(backend, g, 64);
        }
    }
    println!("HITS {hits}");
}
