//! Comparison (A): The candidate contact's growth of the slow sliding mode against the reference's.
//! Two worlds in step, both from the reference's steady state, one with a little of a mode added; the difference of their
//! particles' places is written to a file per run. Reading the rate from it is done elsewhere.
use alice_physics_core::math::Fix128;
use alice_physics_core::mpm2d::{probe, Mpm2d, Mpm2dConfig, Mpm2dMaterial, Mpm2dModel, V2};
const DATA: &str = include_str!("zz_growth_case.txt");
const PI: f64 = std::f64::consts::PI;
fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}
/// u, Re phi, Im phi, Re l, Im l, each (along, off) at a 2.5 mm node of the 80 x 40 mm block
type Node = [f64; 10];
struct Case {
    mu: f64,
    rate: f64,
    omega: f64,
    at: Vec<Vec<Node>>,
}
fn cases() -> Vec<Case> {
    let mut out: Vec<Case> = vec![];
    let mut rows = vec![];
    for l in DATA.lines() {
        if let Some(h) = l.strip_prefix("CASE ") {
            let w: Vec<&str> = h.split_whitespace().collect();
            let get = |k: &str| {
                let i = w.iter().position(|x| *x == k).expect("key");
                w[i + 1].parse::<f64>().expect("number")
            };
            out.push(Case {
                mu: get("mu"),
                rate: get("rate"),
                omega: get("omega").abs(),
                at: vec![],
            });
            continue;
        }
        let v: Vec<f64> = l
            .split_whitespace()
            .map(|x| x.parse().expect("number"))
            .collect();
        rows.push(<Node>::try_from(v).expect("ten numbers"));
        if rows.len() == 17 {
            out.last_mut()
                .expect("case")
                .at
                .push(std::mem::take(&mut rows));
        }
    }
    assert!(
        out.len() == 4 && out.iter().all(|c| c.at.len() == 33),
        "case file"
    );
    out
}
impl Case {
    fn read(&self, x: f64, y: f64) -> Node {
        let (gx, gy) = (x / 0.0025, y / 0.0025);
        let (i, j) = (
            (gx.max(0.0) as usize).min(31),
            (gy.max(0.0) as usize).min(15),
        );
        let (a, c) = (gx - i as f64, gy - j as f64);
        std::array::from_fn(|r| {
            (1.0 - a) * (1.0 - c) * self.at[i][j][r]
                + a * (1.0 - c) * self.at[i + 1][j][r]
                + (1.0 - a) * c * self.at[i][j + 1][r]
                + a * c * self.at[i + 1][j + 1][r]
        })
    }
    /// the gradient over the particle's own square, g[component][direction]
    fn slope(&self, x: f64, y: f64, h: f64) -> [[f64; 2]; 10] {
        let (e, w) = (self.read(x + h, y), self.read(x - h, y));
        let (n, s) = (self.read(x, y + h), self.read(x, y - h));
        std::array::from_fn(|r| [(e[r] - w[r]) / (2.0 * h), (n[r] - s[r]) / (2.0 * h)])
    }
}
struct Run {
    name: &'static str,
    cell: f64,
    case: usize,
    mu: f64,
    part: f64,
    sweeps: f64,
    visc: f64,
    give: f64,
    /// a share of every solved normal impulse, given once more after the solve
    extra: f64,
    /// how far down the slope the block starts, in cells
    start: f64,
    /// the weight, over the full one: at 1/1000 everything is in the linear range
    weight: f64,
}
/// RULE=disc: a particle is a disc of a quarter cell and the block's first row stands that far off the face; WARM and SWEEPS are then
/// the solver's own (the list's 100 sweeps mean SWEEPS, its 300 three times that, its 30 a third)
fn disc() -> bool {
    match std::env::var("RULE").ok().as_deref() {
        None => false,
        Some("disc") => true,
        Some(other) => panic!("RULE={other}: disc or nothing"),
    }
}
/// the commit this was built from, with `-dirty` if the tree differs from it in any file
fn code() -> String {
    let git = |a: &[&str]| {
        let o = std::process::Command::new("git")
            .args(a)
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()
            .expect("git");
        assert!(
            o.status.success(),
            "git {a:?}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
        String::from_utf8(o.stdout)
            .expect("text")
            .trim()
            .to_string()
    };
    let (sha, changed) = (git(&["rev-parse", "HEAD"]), git(&["status", "--porcelain"]));
    assert_eq!(sha.len(), 40);
    if changed.is_empty() {
        sha
    } else {
        format!("{sha}-dirty")
    }
}
#[test]
fn growth() {
    let cases = cases();
    let mut runs = vec![];
    let visc = 2.0 * 0.02 * 6.704e-3 / (2.0 * PI);
    for cell in [0.01, 0.005, 0.0025] {
        let one = |name, case: usize, start, sweeps| Run {
            name,
            cell,
            case,
            mu: if case < 2 { 0.5 } else { 0.0 },
            part: 1.0,
            sweeps,
            visc: 0.0,
            give: 0.0,
            extra: 0.0,
            start,
            weight: 1e-3,
        };
        for start in [0.0, 0.3, 0.6, 0.9] {
            // 100 sweeps is judged; 300 must agree with it; 30 is printed only
            for sweeps in [100.0, 300.0, 30.0] {
                runs.push(one("52Hz", 0, start, sweeps));
            }
            runs.push(Run {
                weight: 1.0,
                ..one("52Hz full weight", 0, start, 100.0)
            });
            runs.push(Run {
                part: 0.5,
                ..one("52Hz half size", 0, start, 100.0)
            });
            if cell == 0.005 {
                for (name, mu, visc, give) in [
                    ("MUTANT friction x0.99", 0.495, 0.0, 0.0),
                    ("MUTANT friction x0.95", 0.475, 0.0, 0.0),
                    ("MUTANT viscosity zeta 0.02", 0.5, visc, 0.0),
                    ("MUTANT gives way 30 rho c", 0.5, 0.0, 30.0),
                ] {
                    runs.push(Run {
                        mu,
                        visc,
                        give,
                        ..one(name, 0, start, 100.0)
                    });
                }
            }
        }
        runs.push(one("no friction 53Hz", 2, 0.0, 100.0));
        runs.push(one("no friction 55Hz", 3, 0.0, 100.0));
    }
    // PART=x11: only the rule with every normal impulse a tenth too large; unset: the 82 runs, without it
    match std::env::var("PART").ok().as_deref() {
        None => {}
        Some("x11") => {
            runs = [0.0, 0.3, 0.6, 0.9]
                .map(|start| Run {
                    name: "MUTANT normal x1.1",
                    cell: 0.005,
                    case: 0,
                    mu: 0.5,
                    part: 1.0,
                    sweeps: 100.0,
                    visc: 0.0,
                    give: 0.0,
                    extra: 0.1,
                    start,
                    weight: 1e-3,
                })
                .into();
        }
        // the solver started from the last step's impulses, with fewer sweeps; read as the 100-sweep runs are
        Some("warm") => {
            probe::set_warm(true);
            let mut list = vec![];
            for cell in [0.01, 0.005, 0.0025] {
                for sweeps in [10.0, 30.0, 100.0] {
                    for start in [0.0, 0.3, 0.6, 0.9] {
                        list.push(Run {
                            name: "warm 52Hz",
                            cell,
                            case: 0,
                            mu: 0.5,
                            part: 1.0,
                            sweeps,
                            visc: 0.0,
                            give: 0.0,
                            extra: 0.0,
                            start,
                            weight: 1e-3,
                        });
                    }
                }
            }
            runs = list;
        }
        Some(other) => panic!("PART={other}: x11, warm or nothing"),
    }
    // WARM=1: the same list with each step started from the last step's impulses
    if std::env::var("WARM").is_ok_and(|v| v == "1") {
        probe::set_warm(true);
    }
    println!(
        "HARNESS list {} runs, warm {}, {}, the list's 100 sweeps are {}",
        runs.len(),
        probe::warm(),
        if disc() { "discs" } else { "points" },
        std::env::var("SWEEPS").unwrap_or("100".into())
    );
    // what the verdict reads comes first, what is only printed comes last (the sort keeps the order within each)
    runs.sort_by_key(|r| match r.name {
        "52Hz" if r.sweeps >= 100.0 => 0,
        n if n.starts_with("MUTANT") => 1,
        _ => 2,
    });
    // ONLY=<cell size>, START=<start>: one part of the list; a value that is not a number stops the run
    let pick = |key: &str| {
        std::env::var(key).ok().map(|v| {
            v.parse::<f64>()
                .unwrap_or_else(|e| panic!("{key}={v}: {e}"))
        })
    };
    let (only, from) = (pick("ONLY"), pick("START"));
    let out = std::env::var("GROWTH_OUT").expect("GROWTH_OUT: where the run files go");
    std::fs::create_dir_all(&out).expect("folder");
    let code = code();
    println!("HARNESS code {code}");
    let mut done = 0;
    for r in runs
        .iter()
        .filter(|r| only.map_or(true, |c| (r.cell - c).abs() < 1e-9))
        .filter(|r| from.map_or(true, |s| (r.start - s).abs() < 1e-9))
    {
        let k = &cases[r.case];
        assert!((k.mu == 0.0) == (r.mu == 0.0));
        let cell = r.cell;
        let dt = cell / (1.0e5 / (0.91 * 1000.0f64)).sqrt() / 3.0;
        let (s, c) = 33f64.to_radians().sin_cos();
        let (t, n, p0) = ([c, s], [-s, c], [0.5, 0.42]);
        let turn = |g: [[f64; 2]; 2]| -> [[f64; 2]; 2] {
            let q = [[t[0], n[0]], [t[1], n[1]]];
            std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    (0..2)
                        .map(|a| (0..2).map(|b| q[i][a] * g[a][b] * q[j][b]).sum::<f64>())
                        .sum()
                })
            })
        };
        let (na, nb) = (
            (0.08 / cell).round() as usize * 2,
            (0.04 / cell).round() as usize * 2,
        );
        let spot =
            |i: usize, j: usize| ((i as f64 + 0.5) * cell / 2.0, (j as f64 + 0.5) * cell / 2.0);
        let grid = (0.80 / cell).round() as usize;
        // phi's largest part is 1, so a mode of size a is a * Re phi; its velocity is the step's own difference
        let amp = 1.8e-6 * r.part * r.weight;
        let back = (
            (-k.rate * dt).exp() * (k.omega * dt).cos(),
            -(-k.rate * dt).exp() * (k.omega * dt).sin(),
        );
        let make = |a: f64| -> Mpm2d {
            let mut w = Mpm2d::new(
                Mpm2dConfig {
                    origin: [Fix128::ZERO; 2],
                    cell: fx(cell),
                    nodes: [grid, grid],
                    gravity: [Fix128::ZERO, fx(-9.81 * r.weight)],
                    dt: fx(dt),
                    ground: None,
                },
                Mpm2dMaterial::new(fx(1.0e5), fx(0.3), fx(1000.0), Mpm2dModel::FixedCorotated),
            )
            .expect("world");
            let (p, q) = ([fx(p0[0]), fx(p0[1])], [fx(n[0]), fx(n[1])]);
            w.set_walls(
                move |x: V2| ((x[0] - p[0]) * q[0] + (x[1] - p[1]) * q[1], q),
                fx(r.mu),
            )
            .expect("walls");
            if disc() {
                w.zz_field(move |x: V2| ((x[0] - p[0]) * q[0] + (x[1] - p[1]) * q[1], q));
                probe::set_corner(0.25, false, false, 4);
            }
            for i in 0..na {
                for j in 0..nb {
                    let (x, y) = spot(i, j);
                    let (z, g) = (k.read(x, y), k.slope(x, y, cell / 4.0));
                    // (1 - 1 / e^(s dt)) / dt, times phi
                    let v = |q: usize, z: &dyn Fn(usize) -> f64| {
                        a * ((1.0 - back.0) * z(2 + q) + back.1 * z(4 + q)) / dt
                    };
                    let mut d = [r.weight * z[0] + a * z[2], r.weight * z[1] + a * z[3]];
                    let mut u = [-0.3 + v(0, &|m| z[m]), v(1, &|m| z[m])];
                    // the contact holds the row of particles, so that row starts on the face and does not leave it
                    if j == 0 {
                        d[1] = 0.0;
                        u[1] = 0.0;
                    }
                    let (along, off) = (
                        x - r.start * cell + d[0],
                        y - if disc() { 0.0 } else { cell / 4.0 } + d[1],
                    );
                    let id = w.add_particle(
                        [
                            fx(p0[0] + along * t[0] + off * n[0]),
                            fx(p0[1] + along * t[1] + off * n[1]),
                        ],
                        [fx(u[0] * t[0] + u[1] * n[0]), fx(u[0] * t[1] + u[1] * n[1])],
                        fx(cell * cell / 4.0),
                    );
                    let f = turn(std::array::from_fn(|q| {
                        std::array::from_fn(|e| {
                            f64::from(u8::from(q == e)) + r.weight * g[q][e] + a * g[2 + q][e]
                        })
                    }));
                    let c = turn(std::array::from_fn(|q| {
                        std::array::from_fn(|e| v(q, &|m| g[m][e]))
                    }));
                    w.zz_set(id, f.map(|r| r.map(fx)), c.map(|r| r.map(fx)));
                }
            }
            w
        };
        // the weights, per particle, of the mode followed and of the other reading at this friction
        let own = std::env::var("SWEEPS").map_or(100.0, |v| v.parse::<f64>().expect("SWEEPS"));
        probe::set([
            if disc() { 6.0 } else { 5.0 },
            (r.sweeps * own / 100.0).round(),
            1.0,
            if r.give > 0.0 { 0.0 } else { 1.0 },
            r.visc,
            r.give,
        ]);
        probe::set_extra(r.extra);
        let (mut still, mut moved) = (make(0.0), make(amp));
        let steps = (2.0 * 2.0 * PI / k.omega / dt) as usize + 1;
        let (mut same, mut sets, mut last, mut rn, mut rt) = (true, 0usize, 0u64, 0.0f64, 0.0f64);
        let mut why = None;
        let mut raw: Vec<u8> = Vec::with_capacity(steps * (1 + 2 * na * nb) * 8);
        for step in 0..steps {
            raw.extend_from_slice(&(step as f64 * dt).to_le_bytes());
            for (a, b) in moved.particles().iter().zip(still.particles()) {
                // subtracted in fixed point: the difference is far below the rounding of a place held as f64
                let z = [(a.x[0] - b.x[0]).to_f64(), (a.x[1] - b.x[1]).to_f64()];
                raw.extend_from_slice(&(z[0] * t[0] + z[1] * t[1]).to_le_bytes());
                raw.extend_from_slice(&(z[0] * n[0] + z[1] * n[1]).to_le_bytes());
            }
            if let Err(e) = still.step() {
                why = Some(e);
                break;
            }
            let ha = probe::touching();
            let z = probe::last();
            rn = rn.max(z[0]);
            rt = rt.max(z[1]);
            if let Err(e) = moved.step() {
                why = Some(e);
                break;
            }
            same &= ha == probe::touching();
            sets += usize::from(step > 0 && ha != last);
            last = ha;
        }
        done += 1;
        let label = r.name.replace(' ', "_");
        if let Some(e) = why {
            println!(
                "HARNESS {label} dx {cell} start {} sweeps {}: NO READING, refused {e:?}",
                r.start, r.sweeps
            );
            continue;
        }
        let file = format!("{out}/{label}_{cell}_{}_{}.bin", r.start, r.sweeps);
        let mut bytes = format!(
            "RUN name={label} dx={cell} start={} sweeps={} weight={} case={} particles={} steps={steps} code={code}\n",
            r.start, r.sweeps, r.weight, r.case, na * nb
        )
        .into_bytes();
        bytes.extend_from_slice(&raw);
        // under its own name only once it is whole
        std::fs::write(format!("{file}.part"), bytes).expect("run file");
        std::fs::rename(format!("{file}.part"), &file).expect("run file");
        println!(
            "HARNESS {label} dx {cell} start {} sweeps {}: {steps} steps written, contact set changed in {sets}, same in both runs {same}, residual {rn:.1e} {rt:.1e} m/s",
            r.start, r.sweeps
        );
    }
    assert!(done > 0);
    println!("HARNESS rows {done}");
}
