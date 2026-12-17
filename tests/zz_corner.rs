//! scratch: the corner rule, a particle as a disc of a quarter cell. WARM=1 and SWEEPS (30) from the environment.
//! MUTANT=start (the face at the start place), uncapped (a deep disc leaves at once), point (radius 0)
use alice_physics_core::math::Fix128;
use alice_physics_core::mpm2d::{probe, Mpm2d, Mpm2dConfig, Mpm2dMaterial, Mpm2dModel, V2};
fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}
const Z: Fix128 = Fix128::ZERO;
const L: f64 = 0.08;
const H: f64 = 0.04;
fn env(key: &str, d: f64) -> f64 {
    std::env::var(key).map_or(d, |v| {
        v.parse().unwrap_or_else(|e| panic!("{key}={v}: {e}"))
    })
}
fn rule(radius: f64) {
    let m = std::env::var("MUTANT").unwrap_or_default();
    assert!(
        ["", "start", "uncapped", "point"].contains(&m.as_str()),
        "MUTANT={m}"
    );
    if std::env::var("RULE").is_ok_and(|r| r == "today") {
        // the released wall rule: no contact solve at all
        probe::set([0.0, 30.0, 1.0, 1.0, 0.0, 0.0]);
        return;
    }
    probe::set([6.0, env("SWEEPS", 30.0), 1.0, 1.0, 0.0, 0.0]);
    probe::set_warm(env("WARM", 0.0) != 0.0);
    let radius = if m == "point" {
        0.0
    } else {
        radius * 2.0 / env("PER", 2.0)
    };
    probe::set_corner(radius, m == "start", m == "uncapped", 4);
}
/// the outside of the solid x < 0, y < 0 (an edge at the origin)
fn edge(p: V2) -> (Fix128, V2) {
    let (a, b) = (p[0], p[1]);
    if a > Z && b > Z {
        // a few units from the edge the squares are 0: the normal is then the bisector
        let r = (a * a + b * b).sqrt();
        (r, if r == Z { [Fix128::ONE; 2] } else { [a, b] })
    } else if a > b {
        (a, [Fix128::ONE, Z])
    } else {
        (b, [Z, Fix128::ONE])
    }
}
/// the same solid with its edge rounded to `r` (m): the top face y = 0 ends at x = 0, the side is x = r
fn round(p: V2, r: f64) -> (Fix128, V2) {
    let r = fx(r);
    let (a, b) = (p[0], p[1] + r);
    if a > Z && b > Z {
        let h = (a * a + b * b).sqrt();
        (h - r, if h == Z { [Fix128::ONE; 2] } else { [a, b] })
    } else if a - r > p[1] {
        (a - r, [Fix128::ONE, Z])
    } else {
        (p[1], [Z, Fix128::ONE])
    }
}
fn round10(p: V2) -> (Fix128, V2) {
    round(p, 0.01)
}
fn round5(p: V2) -> (Fix128, V2) {
    round(p, 0.005)
}
/// EDGE=10 or 5 (mm), else sharp
fn chosen_edge() -> fn(V2) -> (Fix128, V2) {
    match std::env::var("EDGE").ok().as_deref() {
        None => edge,
        Some("10") => round10,
        Some("5") => round5,
        Some(e) => panic!("EDGE={e}"),
    }
}
/// the room x > 0, y > 0 (an inside corner at the origin)
fn nook(p: V2) -> (Fix128, V2) {
    let (a, b) = (p[0], p[1]);
    if a < Z && b < Z {
        let r = (a * a + b * b).sqrt();
        (-r, if r == Z { [Fix128::ONE; 2] } else { [-a, -b] })
    } else if a < b {
        (a, [Fix128::ONE, Z])
    } else {
        (b, [Z, Fix128::ONE])
    }
}
struct Body {
    w: Mpm2d,
    dt: f64,
    origin: [f64; 2],
    low: Vec<usize>,
    mass: f64,
}
/// the block with its lower left corner (the material's, not the row's) at `at` from the walls' origin, which lies `place` cells past a node
fn body(
    cell: f64,
    place: f64,
    at: [f64; 2],
    mu: f64,
    walls: fn(V2) -> (Fix128, V2),
    lift: f64,
) -> Body {
    // SPLIT divides the step
    let dt = cell / (1.0e5 / (0.91 * 1000.0f64)).sqrt() / 3.0 / env("SPLIT", 1.0);
    let (n, o) = ((0.5 / cell).round(), (0.2 / cell).round());
    let origin = [(o + place) * cell, o * cell];
    let mut w = Mpm2d::new(
        Mpm2dConfig {
            origin: [Z; 2],
            cell: fx(cell),
            nodes: [n as usize; 2],
            gravity: [Z; 2],
            dt: fx(dt),
            ground: None,
        },
        Mpm2dMaterial::new(fx(1.0e5), fx(0.3), fx(1000.0), Mpm2dModel::FixedCorotated),
    )
    .expect("world");
    let face = [fx(origin[0]), fx(origin[1]) + fx(lift)];
    let field = move |x: V2| walls([x[0] - face[0], x[1] - face[1]]);
    w.set_walls(field, fx(mu)).expect("walls");
    w.zz_field(field);
    // PER: particles along a cell (2); a disc's radius is half their distance
    let per = env("PER", 2.0);
    let (na, nb) = (
        (L / cell * per).round() as usize,
        (H / cell * per).round() as usize,
    );
    for i in 0..na {
        for j in 0..nb {
            let x = [
                fx(origin[0] + at[0] + (i as f64 + 0.5) * cell / per),
                fx(origin[1] + at[1] + (j as f64 + 0.5) * cell / per),
            ];
            w.add_particle(x, [Z; 2], fx(cell * cell / per / per));
        }
    }
    let mass = w.mass().to_f64();
    Body {
        w,
        dt,
        origin,
        low: (0..na).map(|i| i * nb).collect(),
        mass,
    }
}
impl Body {
    /// one step under the acceleration `g`; the walls' force over the body's mass
    fn step(&mut self, g: [f64; 2]) -> [f64; 2] {
        let loads: Vec<(usize, V2)> = self
            .w
            .particles()
            .iter()
            .enumerate()
            .map(|(i, p)| (i, [p.mass * fx(g[0]), p.mass * fx(g[1])]))
            .collect();
        self.w
            .step_with_loads(&loads)
            .unwrap_or_else(|e| panic!("refused: {e:?}, {:?}", probe::last_corner()));
        let f = probe::last_corner();
        [f[3] / self.mass / self.dt, f[4] / self.mass / self.dt]
    }
    /// what a particle keeps of its speed (and of the gradient of it)
    fn drain(&mut self, keep: f64, add: [f64; 2]) {
        let k = fx(keep);
        let old: Vec<_> = self
            .w
            .particles()
            .iter()
            .map(|p| (p.x, p.v, p.f, p.c))
            .collect();
        for (i, (x, v, f, c)) in old.into_iter().enumerate() {
            self.w
                .zz_move(i, x, [v[0] * k + fx(add[0]), v[1] * k + fx(add[1])]);
            self.w.zz_set(i, f, c.map(|r| r.map(|q| q * k)));
        }
    }
    fn place(&self, i: usize) -> [f64; 2] {
        let p = &self.w.particles()[i];
        [
            p.x[0].to_f64() - self.origin[0],
            p.x[1].to_f64() - self.origin[1],
        ]
    }
    /// energy of the mean motion, of the rest of it (the affine part included), elastic, and in a gravity of 9.81, over the body's mass
    fn energy(&self) -> [f64; 4] {
        let u = self.speed();
        let (g, l) = (1.0e5 / 2.6, 1.0e5 * 0.3 / (1.3 * 0.4));
        let cell = self.w.config().cell.to_f64();
        let mut e = [0.5 * (u[0] * u[0] + u[1] * u[1]), 0.0, 0.0, 0.0];
        for p in self.w.particles() {
            let (m, f, c) = (
                p.mass.to_f64() / self.mass,
                p.f.map(|r| r.map(|q| q.to_f64())),
                p.c.map(|r| r.map(|q| q.to_f64())),
            );
            let v = [p.v[0].to_f64() - u[0], p.v[1].to_f64() - u[1]];
            let spin: f64 = c.iter().flatten().map(|q| q * q).sum();
            e[1] += 0.5 * m * (v[0] * v[0] + v[1] * v[1] + spin * cell * cell / 4.0);
            let j = f[0][0] * f[1][1] - f[0][1] * f[1][0];
            let h = (f[0][0] + f[1][1]).hypot(f[1][0] - f[0][1]);
            // |F - R|^2 = |F|^2 - 2 (s1 + s2) + 2
            let off = f.iter().flatten().map(|q| q * q).sum::<f64>() - 2.0 * h + 2.0;
            e[2] += m / 1000.0 * (g * off + 0.5 * l * (j - 1.0) * (j - 1.0));
            e[3] += m * 9.81 * (p.x[1].to_f64() - self.origin[1]);
        }
        e
    }
    fn speed(&self) -> [f64; 2] {
        let m = self.w.momentum();
        [m[0].to_f64() / self.mass, m[1].to_f64() / self.mass]
    }
}
#[test]
fn a_disc_on_a_flat_face_is_a_point_on_the_face_moved() {
    fn flat(p: V2) -> (Fix128, V2) {
        (p[1], [Z, Fix128::ONE])
    }
    let cell = 1.0 / 128.0;
    rule(0.25);
    let mut a = body(cell, 0.0, [0.0, 0.0], 0.3, flat, 0.0);
    let (mut pushed, mut steps) = (0, 0);
    let mut seen = vec![];
    for k in 0..1500 {
        let f = a.step([
            -2.0 * f64::from(u8::from(k > 400)),
            -9.8125 * (f64::from(k + 1) / 256.0).min(1.0),
        ]);
        pushed += usize::from(f[1] > 0.0);
        seen.push(a.w.particles().to_vec());
    }
    probe::set_corner(0.0, false, false, 4);
    let mut b = body(cell, 0.0, [0.0, 0.0], 0.3, flat, cell / 4.0);
    for (k, was) in seen.iter().enumerate() {
        b.step([
            -2.0 * f64::from(u8::from(k > 400)),
            -9.8125 * ((k + 1) as f64 / 256.0).min(1.0),
        ]);
        assert_eq!(b.w.particles(), &was[..], "step {k}");
        steps += 1;
    }
    println!("CORNER bits: {steps} steps of {} particles equal, the wall pushed in {pushed}, moved {:+.3} mm", seen[0].len(), (b.place(0)[0] - cell / 4.0) * 1e3);
    assert!(pushed > 1000);
}
#[test]
fn far_from_the_walls_nothing_changes() {
    rule(0.25);
    let mut a = body(0.01, 0.0, [0.03, 0.03], 0.3, nook, 0.0);
    let mut b = body(0.01, 0.0, [0.03, 0.03], 0.3, nook, 0.0);
    b.w.clear_walls();
    probe::set_corner(0.25, false, false, 4);
    for k in 0..200 {
        let g = [0.5 * f64::from(k % 7) - 1.5, 0.5 * f64::from(k % 5) - 1.0];
        a.step(g);
        let loads: Vec<(usize, V2)> =
            b.w.particles()
                .iter()
                .enumerate()
                .map(|(i, p)| (i, [p.mass * fx(g[0]), p.mass * fx(g[1])]))
                .collect();
        b.w.step_with_loads(&loads).expect("free");
        assert_eq!(a.w.particles(), b.w.particles(), "step {k}");
    }
    println!("CORNER far: 200 steps equal to no walls");
}
/// a load held by walls: means over the second half of `secs`, the speed drained so that it comes to rest
fn rest(b: &mut Body, g: [f64; 2], secs: f64) -> ([f64; 2], f64, usize) {
    let total = (secs / b.dt) as usize;
    let (mut f, mut n, mut deep, mut rounds) = ([0.0; 2], 0.0, 0.0f64, 0);
    for k in 0..total {
        let s = ((k + 1) as f64 * b.dt / 0.1).min(1.0);
        let got = b.step([g[0] * s, g[1] * s]);
        let z = probe::last_corner();
        deep = deep.min(z[1]);
        rounds = rounds.max(z[0] as usize);
        b.drain(1.0 - 40.0 * b.dt, [0.0; 2]);
        if k >= total / 2 {
            f = [f[0] + got[0], f[1] + got[1]];
            n += 1.0;
        }
    }
    ([f[0] / n, f[1] / n], deep, rounds)
}
#[test]
fn an_inside_corner_carries_each_part_of_the_load() {
    rule(0.25);
    for cell in [0.01, 0.005] {
        for mu in [0.0, 0.3] {
            let mut b = body(cell, 0.3, [0.0, 0.0], mu, nook, 0.0);
            let g = [-4.0, -9.0];
            let (f, deep, rounds) = rest(&mut b, g, 0.5);
            let ok = if mu == 0.0 {
                (f[0] / 4.0 - 1.0).abs() <= 1e-3 && (f[1] / 9.0 - 1.0).abs() <= 1e-3
            } else {
                (f[0] + g[0]).abs() <= 1e-3 * 4.0 && (f[1] + g[1]).abs() <= 1e-3 * 9.0
            };
            println!("CORNER inside dx {cell} mu {mu}: walls carry {:.5} of 4 and {:.5} of 9 m/s2, deepest {deep:+.2e} cell, rounds up to {rounds}: {}", f[0], f[1], if ok { "green" } else { "RED" });
        }
    }
}
#[test]
fn an_edge_under_an_overhang_carries_the_weight_under_the_centre() {
    rule(0.25);
    for cell in [0.01, 0.005] {
        for place in [0.0, 0.25, 0.5, 0.75] {
            let mut b = body(cell, place, [-0.75 * L, 0.0], 0.0, edge, 0.0);
            let (f, deep, rounds) = rest(&mut b, [0.0, -9.81], 0.5);
            // the centre of the push: each low particle's kept impulse is its own (no friction, so all of it is normal)
            let (mut m, mut t) = (0.0, 0.0);
            for &i in &b.low {
                let j = b.w.zz_contact()[i][0].to_f64();
                m += j * b.place(i)[0];
                t += j;
            }
            let c = (0..b.w.particles().len())
                .map(|i| b.place(i)[0])
                .sum::<f64>()
                / b.w.particles().len() as f64;
            let off = (m / t - c) / cell;
            println!("CORNER overhang dx {cell} edge at {place}: walls carry {:+.5} of 9.81 up, {:+.5} along; centre of the push {off:+.5} cell from the centre of mass; deepest {deep:+.2e} cell, rounds up to {rounds}: {}", f[1], f[0], if (f[1] / 9.81 - 1.0).abs() <= 1e-3 && off.abs() <= 0.01 { "green" } else { "RED" });
        }
    }
}
#[test]
fn a_loaded_block_slides_back_over_an_edge() {
    rule(0.25);
    // CELL and SPEED together: that one case, whatever it is; one of them: the cases of the list that have it
    let list = [
        (0.01, 1.0),
        (0.005, 1.0),
        (0.01, 0.2),
        (0.005, 0.2),
        (0.0025, 0.2),
    ];
    let cases: Vec<(f64, f64)> = if std::env::var("CELL").is_ok() && std::env::var("SPEED").is_ok()
    {
        vec![(env("CELL", 0.0), env("SPEED", 0.0))]
    } else {
        list.into_iter()
            .filter(|&(c, v)| env("CELL", c) == c && env("SPEED", v) == v)
            .collect()
    };
    assert!(!cases.is_empty(), "no case of the list");
    for (cell, v) in cases {
        let mut all = vec![];
        // PLACES=new: four places nobody had run when the rule was written. FLAT=1: the same run far from the edge
        let shift = if std::env::var("PLACES").is_ok_and(|p| p == "new") {
            0.125
        } else {
            0.0
        };
        let from = if env("FLAT", 0.0) == 0.0 {
            -0.75 * L
        } else {
            -1.5 * L
        };
        for place in [0.0, 0.25, 0.5, 0.75].map(|p| p + shift) {
            let mut b = body(cell, place, [from, 0.0], 0.0, chosen_edge(), 0.0);
            rest(&mut b, [0.0, -9.81], 0.25);
            b.drain(1.0, [-v, 0.0]);
            let p0 = b.speed()[0];
            let (e0, mut took, mut lost) = (b.energy(), 0.0, 0.0);
            let mut before = e0[0] + e0[1];
            // the transfer's loss by place: within two cells of the edge, the rest of the two lowest cells, above them; [to the grid, back]
            let mut by = [[0.0f64; 2]; 3];
            let flat = if env("FLAT", 0.0) == 0.0 {
                0
            } else {
                (0.235 * L / v / b.dt) as usize
            };
            let (mut hit, mut n, mut deep, mut rounds) = (0.0, 0, 0.0f64, 0);
            while (b.low.iter().any(|&i| b.place(i)[0] > -0.1 * cell) || n < flat)
                && (n as f64) * b.dt < 0.12 * (0.2 / v).max(1.0)
            {
                hit += b.step([0.0, -9.81])[0] * b.dt;
                n += 1;
                let z = probe::last_corner();
                deep = deep.min(z[1]);
                rounds = rounds.max(z[0] as usize);
                took += z[5] / b.mass;
                for (i, q) in probe::last_lost().iter().enumerate() {
                    let x = b.place(i);
                    let at = if x[1] >= 2.0 * cell {
                        2
                    } else {
                        usize::from(x[0].abs() >= 2.0 * cell)
                    };
                    by[at][0] += q[0] / b.mass;
                    by[at][1] += q[1] / b.mass;
                }
                // particles to grid and back
                let e = b.energy();
                lost += z[6] / b.mass - before + e[0] + e[1] - z[7] / b.mass;
                before = e[0] + e[1];
            }
            let back = b.low.iter().all(|&i| b.place(i)[0] <= 0.0);
            println!("CORNER slide back dx {cell} at {v} m/s edge at {place}: the walls took {:.3} % of the speed, left {:.5} of it, {n} steps, {}, deepest {deep:+.2e} cell, rounds up to {rounds}", 100.0 * hit / v, b.speed()[0] / p0, if back { "all came back" } else { "NOT back" });
            let e1 = b.energy();
            let whole = 0.5 * v * v;
            let d = [0, 1, 2, 3].map(|q| 100.0 * (e1[q] - e0[q]) / whole);
            let (sum, took, lost) = (
                d.iter().sum::<f64>(),
                100.0 * took / whole,
                100.0 * lost / whole,
            );
            println!("CORNER energy dx {cell} at {v} m/s edge at {place} ({}, the top face ends at x = 0) step/{} flat {}, % of the first motion: mean motion {:+.4}, rest of the motion {:+.4}, elastic {:+.4}, gravity {:+.4}, sum {sum:+.4} = contact {took:+.4}, particles to grid and back {lost:+.4}, left over {:+.4}; {n} steps", std::env::var("EDGE").map_or("sharp".into(), |e| format!("round {e} mm")), env("SPLIT", 1.0), flat > 0, d[0], d[1], d[2], d[3], sum - took - lost);
            let w = |q: f64| 100.0 * q / whole;
            println!("CORNER place dx {cell} edge at {place}: transfer's loss to the grid / back, within two cells of the edge {:.4} / {:.4}, rest of the two lowest cells {:.4} / {:.4}, above {:.4} / {:.4}; sum {:.4}", w(by[0][0]), w(by[0][1]), w(by[1][0]), w(by[1][1]), w(by[2][0]), w(by[2][1]), w(by.iter().flatten().sum()));
            all.push(100.0 * hit / v);
        }
        let mean = all.iter().sum::<f64>() / 4.0;
        println!(
            "CORNER slide back MEAN dx {cell} at {v} m/s: {mean:.3} %, spread {:.3} %",
            all.iter().copied().fold(f64::MIN, f64::max)
                - all.iter().copied().fold(f64::MAX, f64::min)
        );
    }
}
#[test]
fn a_block_that_starts_inside_comes_out_slowly() {
    fn flat(p: V2) -> (Fix128, V2) {
        (p[1], [Z, Fix128::ONE])
    }
    rule(0.25);
    for cell in [0.01, 0.005] {
        let mut b = body(cell, 0.0, [0.0, -0.5 * cell], 0.0, flat, 0.0);
        let cap = 1e-3 * cell / b.dt;
        let (mut fast, mut jump) = (0.0f64, 0.0f64);
        let mut was = b.place(b.low[0])[1];
        for _ in 0..1500 {
            b.step([0.0, 0.0]);
            fast = fast.max(b.speed()[1]);
            let now = b.place(b.low[0])[1];
            jump = jump.max((now - was) / cell);
            was = now;
        }
        println!("CORNER from inside dx {cell}: not refused, centre of mass up to {:.3} of the limit speed (at most 2), a step up to {jump:.5} cell, row ends {:+.4} cell over the face: {}", fast / cap, was / cell - 0.25, if fast <= 2.0 * cap { "green" } else { "RED" });
    }
}
#[test]
fn a_block_tips_over_an_edge_and_sinks_between_discs() {
    rule(0.25);
    for cell in [0.01, 0.005] {
        let mut b = body(cell, 0.3, [-0.44 * L, 0.0], 0.0, edge, 0.0);
        let mut least = f64::MAX;
        for k in 0..(0.15 / b.dt) as usize {
            b.step([0.0, -9.81 * ((k + 1) as f64 * b.dt / 0.05).min(1.0)]);
            // how far the edge stands inside the line through the two low particles beside it
            for q in b.low.windows(2) {
                let (p, r) = (b.place(q[0]), b.place(q[1]));
                let d = [r[0] - p[0], r[1] - p[1]];
                let l = d[0].hypot(d[1]);
                let s = -(p[0] * d[0] + p[1] * d[1]) / (l * l);
                if (0.0..=1.0).contains(&s) {
                    least = least.min((p[1] * d[0] - p[0] * d[1]) / l);
                }
            }
        }
        println!("CORNER tipping dx {cell}: the row's line comes as near as {:+.4} cell to the edge (a disc keeps 0.25; between two it may fall to {:.4})", least / cell, 0.0);
    }
}
/// a contact that starts at once: nothing is kept from a step before it. MODE=5 (points) or 6 (discs)
#[test]
fn a_block_lands_at_one_metre_a_second() {
    fn flat(p: V2) -> (Fix128, V2) {
        (p[1], [Z, Fix128::ONE])
    }
    let mode = env("MODE", 6.0);
    for cell in [0.01, 0.005] {
        let mut base: Option<Vec<[f64; 2]>> = None;
        for (warm, sweeps) in [(false, 300.0), (true, 100.0), (true, 30.0), (true, 10.0)] {
            probe::set([mode, sweeps, 1.0, 1.0, 0.0, 0.0]);
            probe::set_warm(warm);
            probe::set_corner(0.25, false, false, 4);
            // 0.3 cell over the place where the contact begins, so that the first touch falls inside a step
            let rests = if mode == 5.0 { 0.25 } else { 0.0 };
            let mut b = body(cell, 0.0, [0.0, (0.3 - rests) * cell], 0.3, flat, 0.0);
            let home = b.low.iter().map(|&i| b.place(i)[1]).sum::<f64>() / b.low.len() as f64;
            b.drain(1.0, [0.3, -1.0]);
            let (mut low, mut rn, mut rt, mut line) = (f64::MAX, 0.0f64, 0.0f64, vec![]);
            for _ in 0..(0.03 / b.dt) as usize {
                b.w.step().unwrap_or_else(|e| panic!("refused {e:?}"));
                for &i in &b.low {
                    low = low.min(b.place(i)[1] - (home - 0.3 * cell));
                }
                if mode == 5.0 {
                    let z = probe::last();
                    rn = rn.max(z[0]);
                    rt = rt.max(z[1]);
                }
                line.push(b.speed());
            }
            let off = base.as_ref().map_or(0.0, |q| {
                q.iter()
                    .zip(&line)
                    .map(|(a, c)| (a[0] - c[0]).hypot(a[1] - c[1]))
                    .fold(0.0, f64::max)
            });
            let end = line.last().copied().unwrap_or_default();
            println!("CORNER landing mode {mode} dx {cell} warm {warm} sweeps {sweeps}: deepest {:+.3e} cell, leaves at {:+.5} up {:+.5} along m/s, largest residual {rn:.1e} {rt:.1e} m/s, the body's speed differs by at most {off:.2e} m/s from 300 sweeps", low / cell, end[1], end[0]);
            if base.is_none() {
                base = Some(line);
            }
        }
    }
}
/// the way back over the edge without weight, the row at three heights: the path never enters the wall by more than the contract allows
#[test]
fn a_weightless_block_slides_back_over_an_edge() {
    rule(0.25);
    for cell in [0.01, 0.005] {
        for lift in [0.0, 0.01, -5e-4] {
            let mut all = vec![];
            for place in [0.0, 0.25, 0.5, 0.75] {
                let mut b = body(cell, place, [-0.75 * L, lift * cell], 0.0, edge, 0.0);
                b.drain(1.0, [-1.0, 0.0]);
                let (mut hit, mut up, mut n) = (0.0, 0.0, 0);
                while b.low.iter().any(|&i| b.place(i)[0] > -0.1 * cell) && n < 4000 {
                    let f = b.step([0.0; 2]);
                    hit += f[0] * b.dt;
                    up += f[1] * b.dt;
                    n += 1;
                }
                all.push((hit, up, n));
            }
            let worst = all.iter().map(|a| a.0.abs()).fold(0.0, f64::max);
            println!("CORNER weightless dx {cell} row at {lift:+} cell, 1 m/s: the walls took {:?} of the speed, at most {:.4} %, pushed up {:.2e} m/s at most", all.iter().map(|a| format!("{:.2e}", a.0)).collect::<Vec<_>>(), 100.0 * worst, all.iter().map(|a| a.1.abs()).fold(0.0, f64::max));
        }
    }
}
/// the same scenes read the same way under RULE=today or the discs: from the body's momentum and the test's own distance, not from the solver.
/// SCENE=slide (CELL, SPEED, EDGE; four new places) | light (no weight, 1 m/s) | inside | overhang (CELL)
#[test]
fn table() {
    let today = std::env::var("RULE").is_ok_and(|r| r == "today");
    let name = if today { "today" } else { "disc" };
    let (cell, v, scene) = (env("CELL", 0.01), env("SPEED", 0.2), std::env::var("SCENE").expect("SCENE"));
    rule(0.25);
    let walls: fn(V2) -> (Fix128, V2) = if scene == "inside" { nook } else { chosen_edge() };
    let mut rows = vec![];
    for place in [0.125, 0.375, 0.625, 0.875] {
        let at = match scene.as_str() {
            "inside" => [0.0, 0.0],
            _ => [-0.75 * L, 0.0],
        };
        let g = match scene.as_str() {
            "inside" => [-4.0, -9.0],
            "light" => [0.0; 2],
            _ => [0.0, -9.81],
        };
        let mut b = body(cell, place, at, 0.0, walls, 0.0);
        // how far a centre is past the wall, and how far a disc of a quarter cell reaches into it, in cells
        let past = |b: &Body| {
            (0..b.w.particles().len())
                .map(|i| {
                    let x = b.place(i);
                    -walls([fx(x[0]), fx(x[1])]).0.to_f64() / cell
                })
                .fold(f64::MIN, f64::max)
        };
        let (mut deep, mut steps) = (f64::MIN, 0);
        let settle = if scene == "light" { 0.0 } else if scene == "slide" { 0.25 } else { 0.5 };
        for k in 0..(settle / b.dt) as usize {
            let s = ((k + 1) as f64 * b.dt / 0.1).min(1.0);
            b.step([g[0] * s, g[1] * s]);
            b.drain(1.0 - 40.0 * b.dt, [0.0; 2]);
            deep = deep.max(past(&b));
            steps += 1;
        }
        if scene == "slide" || scene == "light" {
            b.drain(1.0, [-v, 0.0]);
            let p0 = b.speed()[0];
            let mut n = 0;
            while b.low.iter().any(|&i| b.place(i)[0] > -0.1 * cell) && (n as f64) * b.dt < 0.18 * (0.2 / v).max(1.0) {
                b.step(g);
                deep = deep.max(past(&b));
                n += 1;
            }
            let back = b.low.iter().all(|&i| b.place(i)[0] <= 0.0);
            rows.push((100.0 * (1.0 - b.speed()[0] / p0), deep, n, back, b.speed()[1]));
        } else {
            let u = b.speed();
            rows.push((u[0].hypot(u[1]), deep, steps, true, u[1]));
        }
    }
    let list = |f: &dyn Fn(&(f64, f64, usize, bool, f64)) -> String| rows.iter().map(f).collect::<Vec<_>>().join(" ");
    let mean = rows.iter().map(|r| r.0).sum::<f64>() / 4.0;
    let deep = rows.iter().map(|r| r.1).fold(f64::MIN, f64::max);
    println!(
        "TABLE {scene} {name} dx {} edge {} {}: {} {} mean {mean:.4}; deepest centre past the wall {} cell, at most {deep:+.4} (a disc of a quarter cell: {:+.2e}); steps {}; {}",
        cell * 1e3,
        std::env::var("EDGE").unwrap_or("sharp".into()),
        if scene == "slide" || scene == "light" { format!("{v} m/s") } else { "at rest".into() },
        if scene == "slide" || scene == "light" { "speed lost %" } else { "speed left m/s" },
        list(&|r| format!("{:.4}", r.0)),
        list(&|r| format!("{:+.4}", r.1)),
        deep + 0.25,
        list(&|r| r.2.to_string()),
        if rows.iter().all(|r| r.3) { "all came back" } else { "NOT ALL back" }
    );
}
/// the block at rest on a flat face, disc or side: the strain along the height by rows, over a free-standing bar's in plane strain
#[test]
fn flat_rows() {
    fn flat(p: V2) -> (Fix128, V2) {
        (p[1], [Z, Fix128::ONE])
    }
    let per = env("PER", 2.0);
    for side in [false, true] {
        for cell in [0.01, 0.005] {
            rule(0.25);
            probe::set_side(side.then(|| (fx(0.5 * cell / per), vec![])));
            let mut b = body(cell, 0.125, [0.0, 0.0], 0.0, flat, 0.0);
            let (_, deep, _) = rest(&mut b, [0.0, -9.81], 0.5);
            let nb = (H / cell * per).round() as usize;
            let na = b.w.particles().len() / nb;
            let rows: Vec<String> = (0..4).map(|j| {
                let y = (j as f64 + 0.5) * cell / per;
                let exact = -1000.0 * 9.81 * (H - y) * (1.0 - 0.09) / 1.0e5;
                let mid: Vec<f64> = (na / 4..3 * na / 4).map(|i| (b.w.particles()[i * nb + j].f[1][1].to_f64() - 1.0) / exact).collect();
                format!("{:.3}", mid.iter().sum::<f64>() / mid.len() as f64)
            }).collect();
            println!("ROWS {} dx {} per {per}: strain over the exact bar's, rows from the floor {}; deepest {deep:+.1e} cell", if side { "side" } else { "disc" }, cell * 1e3, rows.join(" "));
        }
    }
}
