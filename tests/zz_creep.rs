//! scratch: a block that friction must hold on a slope; how fast does it creep, and does that follow the sweeps?
//! CELL (m), SWEEPS, SPLIT (the step divided by this), DEG, MU, SECS, WARM (1: start from the last step's impulses) from the environment: one run a process
use alice_physics_core::math::Fix128;
use alice_physics_core::mpm2d::{probe, Mpm2d, Mpm2dConfig, Mpm2dMaterial, Mpm2dModel, V2};
fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}
fn get(key: &str) -> f64 {
    std::env::var(key)
        .unwrap_or_else(|_| panic!("{key} is not set"))
        .parse()
        .unwrap_or_else(|e| panic!("{key}: {e}"))
}
/// least-squares slope of y over t
fn slope(p: &[(f64, f64)]) -> f64 {
    let n = p.len() as f64;
    let (mt, my) = (
        p.iter().map(|q| q.0).sum::<f64>() / n,
        p.iter().map(|q| q.1).sum::<f64>() / n,
    );
    p.iter().map(|q| (q.0 - mt) * (q.1 - my)).sum::<f64>()
        / p.iter().map(|q| (q.0 - mt).powi(2)).sum::<f64>()
}
#[test]
fn creep() {
    let (cell, sweeps, split, deg, mu, secs) = (
        get("CELL"),
        get("SWEEPS"),
        get("SPLIT"),
        get("DEG"),
        get("MU"),
        get("SECS"),
    );
    let (s, c) = deg.to_radians().sin_cos();
    let (t, n, p0) = ([c, s], [-s, c], [0.32, 0.22]);
    let dt = cell / (1.0e5 / (0.91 * 1000.0f64)).sqrt() / 3.0 / split;
    let nodes = (0.64 / cell).round() as usize;
    let mut w = Mpm2d::new(
        Mpm2dConfig {
            origin: [Fix128::ZERO; 2],
            cell: fx(cell),
            nodes: [nodes, nodes],
            gravity: [Fix128::ZERO; 2],
            dt: fx(dt),
            ground: None,
        },
        Mpm2dMaterial::new(fx(1.0e5), fx(0.3), fx(1000.0), Mpm2dModel::FixedCorotated),
    )
    .expect("world");
    let warm = get("WARM") != 0.0;
    probe::set([5.0, sweeps, 1.0, 1.0, 0.0, 0.0]);
    probe::set_warm(warm);
    let (p, q) = ([fx(p0[0]), fx(p0[1])], [fx(n[0]), fx(n[1])]);
    w.set_walls(
        move |x: V2| ((x[0] - p[0]) * q[0] + (x[1] - p[1]) * q[1], q),
        fx(mu),
    )
    .expect("walls");
    let (na, nb) = (
        (0.08 / cell).round() as usize * 2,
        (0.04 / cell).round() as usize * 2,
    );
    for i in 0..na {
        for j in 0..nb {
            let (x, h) = ((i as f64 + 0.5) * cell / 2.0, j as f64 * cell / 2.0);
            w.add_particle(
                [
                    fx(p0[0] + x * t[0] + h * n[0]),
                    fx(p0[1] + x * t[1] + h * n[1]),
                ],
                [Fix128::ZERO; 2],
                fx(cell * cell / 4.0),
            );
        }
    }
    let count = (na * nb) as f64;
    let along = |w: &Mpm2d| {
        w.particles()
            .iter()
            .map(|p| (p.x[0].to_f64() - p0[0]) * t[0] + (p.x[1].to_f64() - p0[1]) * t[1])
            .sum::<f64>()
            / count
            * 1e6
    };
    let from = along(&w);
    let clock = std::time::Instant::now();
    let name = format!("dx {cell} sweeps {sweeps} step/{split} deg {deg} mu {mu} warm {warm}");
    let (mut seen, mut worst, mut mark) = (vec![], vec![], 0.0);
    let total = (secs / dt) as usize;
    for k in 0..total {
        let now = (k + 1) as f64 * dt;
        let g = 9.81 * (now / 0.2).min(1.0);
        let loads: Vec<(usize, V2)> = w
            .particles()
            .iter()
            .enumerate()
            .map(|(i, p)| (i, [Fix128::ZERO, -(p.mass * fx(g))]))
            .collect();
        if let Err(why) = w.step_with_loads(&loads) {
            println!("CREEP {name}: refused {why:?} at {now:.4} s");
            return;
        }
        let at = along(&w) - from;
        seen.push((now, at));
        let z = probe::last();
        worst.push((z[0], z[1]));
        if now >= mark {
            println!(
                "CREEP line {name}: {now:.3} s {at:+.4} um, kinetic {:.3e} J/m, residual {:.1e} {:.1e} m/s",
                w.particles().iter().map(|p| 0.5 * p.mass.to_f64() * (p.v[0].to_f64().powi(2) + p.v[1].to_f64().powi(2))).sum::<f64>(),
                z[0], z[1]
            );
            mark += secs / 15.0;
        }
    }
    let rest = secs * 0.2;
    let part = (secs - rest) / 3.0;
    let mut out = vec![];
    for q in 0..3 {
        let (a, b) = (rest + q as f64 * part, rest + (q + 1) as f64 * part);
        let pick: Vec<usize> = (0..total)
            .filter(|&k| seen[k].0 >= a && seen[k].0 < b)
            .collect();
        let pts: Vec<(f64, f64)> = pick.iter().map(|&k| seen[k]).collect();
        let rt = pick.iter().map(|&k| worst[k].1).sum::<f64>() / pick.len() as f64;
        out.push(format!(
            "{:+.4} um/s (mean largest tangential residual {rt:.2e} m/s)",
            slope(&pts)
        ));
    }
    println!(
        "CREEP {name}: {}; {total} steps, {:.0} s of wall time",
        out.join("; "),
        clock.elapsed().as_secs_f64()
    );
}
