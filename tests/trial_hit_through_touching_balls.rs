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

/// One case of the two-ball hit: the upper ball comes down at 3 m/s on a 2 kg ball
/// `gap` above a static one.
struct Case {
    backend: SolverBackend,
    upper: f64,
    g: f64,
    gap: f64,
    e: f64,
    substeps: usize,
    iterations: usize,
}

/// Kinetic energy plus height, before the hit and the most and the last of 60 steps
/// of 1/240 s. Returns the largest rise over the start.
fn energy(c: &Case) -> (f64, f64) {
    let (mut w, _) = world(c.backend, c.g, c.iterations);
    w.config.substeps = c.substeps;
    let m = w
        .material_table
        .register(PhysicsMaterial::new(0, Fix128::ZERO, fx(c.e)));
    for other in [m, DEFAULT_MATERIAL] {
        w.material_table
            .set_pair_override(m, other, Fix128::ZERO, fx(c.e));
    }
    let at = |y: f64| Vec3Fix::new(Fix128::ZERO, fx(y), Fix128::ZERO);
    w.add_body_with_radius(RigidBody::new_static(at(0.0)), fx(0.5));
    let lower = w.add_body_with_radius(RigidBody::new_dynamic(at(1.0 + c.gap), fx(2.0)), fx(0.5));
    let upper = w.add_body_with_radius(
        RigidBody::new_dynamic(at(2.0 + c.gap), fx(c.upper)),
        fx(0.5),
    );
    w.set_body_material(lower, m);
    w.set_body_material(upper, m);
    w.get_body_mut(upper).expect("upper").velocity = at(-3.0);
    let total = |w: &PhysicsWorld| -> f64 {
        [(lower, 2.0), (upper, c.upper)]
            .iter()
            .map(|&(i, mass)| {
                let b = &w.bodies[i];
                let v = b.velocity.y.to_f64();
                mass * (0.5 * v * v + c.g * b.position.y.to_f64())
            })
            .sum()
    };
    let start = total(&w);
    let (mut most, mut when) = (f64::NEG_INFINITY, 0);
    let (mut before, mut jump) = (start, f64::NEG_INFINITY);
    let mut first = Vec::new();
    for s in 1..=60 {
        w.step(Fix128::from_ratio(1, 240)).expect("not refused");
        let e = total(&w);
        jump = jump.max(e - before);
        before = e;
        if s <= 3 {
            let v = |i: usize| w.bodies[i].velocity.y.to_f64();
            first.push(format!(
                "{}c {:.3}/{:.3}",
                w.contact_constraints.len(),
                v(lower),
                v(upper)
            ));
        }
        if e > most {
            most = e;
            when = s;
        }
    }
    println!(
        "ENERGY {:?} upper {} g {} gap {} e {} substeps {} iterations {} | start {start:.4} rise {:+.4} at step {when} last {:+.4} most in one step {jump:+.4} | {}",
        c.backend,
        c.upper,
        c.g,
        c.gap,
        c.e,
        c.substeps,
        c.iterations,
        most - start,
        total(&w) - start,
        first.join(" ; ")
    );
    (most - start, jump)
}

/// The contacts of the row in every substep up to the hit, for the rows whose last
/// two balls overlap at the start.
fn list(gap: f64) -> usize {
    let (mut w, m) = world(SolverBackend::Xpbd, 0.0, 4);
    for (k, x) in [-0.015_625, 0.5, 1.0 + gap].into_iter().enumerate() {
        let mut b =
            RigidBody::new_dynamic(Vec3Fix::new(fx(x), Fix128::ZERO, Fix128::ZERO), Fix128::ONE);
        if k == 0 {
            b.velocity = Vec3Fix::UNIT_X;
        }
        let id = w.add_body_with_radius(b, fx(0.25));
        w.set_body_material(id, m);
    }
    let mut seen = 0;
    for s in 1..=9 {
        w.step(Fix128::from_ratio(1, 480)).expect("not refused");
        let gap_now = (w.bodies[2].position.x - w.bodies[1].position.x).to_f64() - 0.5;
        let pairs: Vec<String> = w
            .contact_constraints
            .iter()
            .map(|c| {
                format!(
                    "{}-{} depth {:.3e}",
                    c.body_a,
                    c.body_b,
                    c.contact.depth.to_f64()
                )
            })
            .collect();
        seen += pairs.len();
        println!(
            "LIST gap {gap:e} substep {s}: [{}] last pair apart {gap_now:.3e}",
            pairs.join(", ")
        );
    }
    seen
}

#[test]
fn print_the_hits() {
    let (mut cases, mut rises) = (0, 0);
    for backend in [SolverBackend::Xpbd, SolverBackend::Tgs] {
        for upper in [3.0, 1.0] {
            for (g, gap) in [(0.0, 0.0), (9.81, 0.0), (9.81, 0.01)] {
                for e in [1.0, 0.8, 0.5, 0.2] {
                    for substeps in [1, 4, 8] {
                        for iterations in [1, 64] {
                            let (rise, _) = energy(&Case {
                                backend,
                                upper,
                                g,
                                gap,
                                e,
                                substeps,
                                iterations,
                            });
                            cases += 1;
                            rises += usize::from(rise > 0.01 * 4.5 * upper);
                        }
                    }
                }
            }
        }
    }
    for upper in [3.0, 1.0] {
        let near: &[f64] = if upper > 2.0 {
            &[0.66, 0.67, 0.69, 0.70, 0.73, 0.75, 1.0]
        } else {
            &[0.83, 0.86, 0.90, 0.92, 1.0]
        };
        for &e in near {
            let mut first = [None, None];
            for iterations in [1, 2, 3, 4, 5, 6, 8, 12, 16, 32, 64] {
                let (rise, jump) = energy(&Case {
                    backend: SolverBackend::Xpbd,
                    upper,
                    g: 0.0,
                    gap: 0.0,
                    e,
                    substeps: 1,
                    iterations,
                });
                cases += 1;
                for (f, x) in first.iter_mut().zip([jump, rise]) {
                    if f.is_none() && x > 1e-4 {
                        *f = Some(iterations);
                    }
                }
            }
            println!(
                "PASSES upper {upper} e {e}: a step gains from {:?}, above the start from {:?}",
                first[0], first[1]
            );
        }
    }
    let seen: usize = [-1e-6, -1e-9, 0.0].into_iter().map(list).sum();
    assert!(seen > 0, "no contact was ever listed");
    for g in [0.0, 9.81] {
        for iterations in [1, 64] {
            row(SolverBackend::Xpbd, g, 0.0, iterations);
        }
    }
    stack(SolverBackend::Xpbd, 0.0, 64);
    assert_eq!(cases, 420);
    println!("CASES {cases} RISES over 1 % of the start {rises}");
}
