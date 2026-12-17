//! scratch: scene (B), 5 degrees, friction 0.05, where the base of an elastic block must not lift in 0.2 to 0.5 s
use alice_physics_core::math::Fix128;
use alice_physics_core::mpm2d::{Mpm2d, Mpm2dConfig, Mpm2dMaterial, Mpm2dModel, V2};
fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}
const E: f64 = 1.0e5;
const NU: f64 = 0.3;
const RHO: f64 = 1000.0;
/// how high the bottom row starts above the face, in cells: each rule at its own standing height
/// (RULE=disc: the first row stands its discs' radius off the face)
fn start() -> f64 {
    if disc() {
        0.25
    } else {
        0.0
    }
}
fn disc() -> bool {
    match std::env::var("RULE").ok().as_deref() {
        None => false,
        Some("disc") => true,
        Some(other) => panic!("RULE={other}: disc or nothing"),
    }
}
/// the rule as it is, and two that must not pass
#[derive(Clone, Copy, PartialEq)]
enum Rule {
    Sound,
    /// the face gives way like a damper of 30 rho c and nothing brings a particle back
    GivesWay,
    /// every normal impulse a tenth too large
    PushesMore,
}
fn set_rule(r: Rule) {
    use alice_physics_core::mpm2d::probe;
    let (back, give) = if r == Rule::GivesWay {
        (0.0, 30.0)
    } else {
        (1.0, 0.0)
    };
    // SWEEPS (100 when unset) and WARM=1: the solver's own settings, for the whole run
    let set = |key: &str, d: f64| {
        std::env::var(key).map_or(d, |v| {
            v.parse().unwrap_or_else(|e| panic!("{key}={v}: {e}"))
        })
    };
    probe::set_corner(0.25, false, false, 4);
    probe::set([
        if disc() { 6.0 } else { 5.0 },
        set("SWEEPS", 100.0),
        1.0,
        back,
        0.0,
        give,
    ]);
    probe::set_warm(set("WARM", 0.0) != 0.0);
    probe::set_extra(if r == Rule::PushesMore { 0.1 } else { 0.0 });
}
#[derive(Clone, Copy)]
struct Scene {
    cell: f64,
    deg: f64,
    mu: f64,
    /// how far down the slope the block starts, in cells
    shift: f64,
    /// a speed off the face given to the bottom row alone, in the step at 0.35 s
    kick: f64,
    walls: bool,
    rule: Rule,
}
struct Seen {
    mean: f64,
    top: f64,
    low: f64,
    when: f64,
    /// least total normal impulse of a step over the weight's, in the window
    least: f64,
    flights: usize,
    count: usize,
    /// most bottom particles further from the face than they started, by more than 0.0002 mm
    off: usize,
    travel: f64,
    line: String,
    refused: Option<String>,
    secs: f64,
}
fn run(a: Scene) -> Seen {
    let cell = a.cell;
    let (s, c) = a.deg.to_radians().sin_cos();
    let (t, n, p0) = ([c, s], [-s, c], [0.5, 0.42]);
    let dt = cell / (E / ((1.0 - NU * NU) * RHO)).sqrt() / 3.0;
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
        Mpm2dMaterial::new(fx(E), fx(NU), fx(RHO), Mpm2dModel::FixedCorotated),
    )
    .expect("world");
    set_rule(a.rule);
    if a.walls {
        let (p, q) = ([fx(p0[0]), fx(p0[1])], [fx(n[0]), fx(n[1])]);
        w.set_walls(
            move |x: V2| ((x[0] - p[0]) * q[0] + (x[1] - p[1]) * q[1], q),
            fx(a.mu),
        )
        .expect("walls");
        if disc() {
            w.zz_field(move |x: V2| ((x[0] - p[0]) * q[0] + (x[1] - p[1]) * q[1], q));
        }
    }
    let (na, nb) = (
        (0.08 / cell).round() as usize * 2,
        (0.04 / cell).round() as usize * 2,
    );
    for i in 0..na {
        for j in 0..nb {
            let (x, h) = (
                0.02 - a.shift * cell + (i as f64 + 0.5) * cell / 2.0,
                (start() + j as f64 / 2.0) * cell,
            );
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
    // (height of each bottom particle above its start, mm; mean travel, mm)
    let look = |w: &Mpm2d| {
        let (mut up, mut on) = (vec![], 0.0);
        for p in w.particles().iter().step_by(nb) {
            let d = [p.x[0].to_f64() - p0[0], p.x[1].to_f64() - p0[1]];
            up.push((d[0] * n[0] + d[1] * n[1] - start() * cell) * 1e3);
            on += d[0] * t[0] + d[1] * t[1];
        }
        (up, on / na as f64 * 1e3)
    };
    let mean = |u: &[f64]| u.iter().sum::<f64>() / u.len() as f64;
    let push = |w: &Mpm2d| {
        let p = w.momentum();
        p[0].to_f64() * n[0] + p[1].to_f64() * n[1]
    };
    let mass = w.mass().to_f64();
    let from = look(&w);
    assert!(
        mean(&from.0).abs() < 1e-9,
        "the bottom row starts at {} mm",
        mean(&from.0)
    );
    let mut o = Seen {
        mean: 0.0,
        top: f64::MIN,
        low: f64::MAX,
        when: 0.0,
        least: f64::MAX,
        flights: 0,
        count: 0,
        off: 0,
        travel: 0.0,
        line: String::new(),
        refused: None,
        secs: 0.0,
    };
    let clock = std::time::Instant::now();
    let (mut mark, mut kicked) = (0.0, a.kick == 0.0);
    let stop = if a.walls { 0.5 } else { 0.25 };
    for k in 0..(stop / dt) as usize {
        let g = 9.81 * ((k + 1) as f64 * dt / 0.1).min(1.0);
        let mut loads: Vec<(usize, V2)> = w
            .particles()
            .iter()
            .enumerate()
            .map(|(i, p)| (i, [Fix128::ZERO, -(p.mass * fx(g))]))
            .collect();
        let mut given = -mass * g * c * dt;
        if !kicked && k as f64 * dt >= 0.35 {
            kicked = true;
            for i in 0..na {
                let m = w.particles()[i * nb].mass.to_f64();
                loads.push((
                    i * nb,
                    [fx(m * a.kick * n[0] / dt), fx(m * a.kick * n[1] / dt)],
                ));
                given += m * a.kick;
            }
        }
        let before = push(&w);
        if let Err(why) = w.step_with_loads(&loads) {
            o.refused = Some(format!("{why:?} at {:.4} s", k as f64 * dt));
            break;
        }
        // what the walls gave: the change of the momentum off the face, less what the loads gave
        let wall = (push(&w) - before - given) / (mass * g * c * dt);
        let now = (k + 1) as f64 * dt;
        let (up, on) = look(&w);
        o.travel = on - from.1;
        if now >= mark {
            o.line += &format!(" {:.0}ms:{:.2}/{:+.4}", now * 1e3, o.travel, mean(&up));
            mark += 0.02;
        }
        if now < 0.2 {
            continue;
        }
        let z = mean(&up);
        o.mean += z;
        o.count += 1;
        o.low = o.low.min(z);
        if z > o.top {
            (o.top, o.when) = (z, now);
        }
        o.least = o.least.min(wall);
        o.flights += usize::from(wall <= 1e-6);
        o.off = o.off.max(up.iter().filter(|u| **u > 2e-4).count());
    }
    o.mean /= o.count.max(1) as f64;
    o.secs = clock.elapsed().as_secs_f64();
    o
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
/// every verdict given, by name: gates and the free-fall reading
type Told = Vec<(String, &'static str)>;
fn say(name: &str, a: Scene, r: &Seen) {
    println!(
        "NOHOP {name} dx {} {} deg mu {} start {}: bottom row mean {:+.5} lowest {:+.5} highest {:+.5} swing {:.5} mm at {:.3} s; least wall impulse {:+.3e} of the weight's, none in {} of {} steps; up to {} bottom particles off; travel {:.2} mm; refused {:?}; {:.1} s of wall time",
        a.cell, a.deg, a.mu, a.shift, r.mean, r.low, r.top, r.top - r.low, r.when, r.least, r.flights, r.count, r.off, r.travel, r.refused, r.secs
    );
    println!(
        "NOHOP line {name} dx {} start {}, time:travel/height mm:{}",
        a.cell, a.shift, r.line
    );
}
/// a block at rest on the 5 degree slope, and whether it gave a reading
fn held(name: &str, cell: f64, shift: f64, rule: Rule) -> (f64, bool) {
    let a = Scene {
        cell,
        deg: 5.0,
        mu: 0.5,
        shift,
        kick: 0.0,
        walls: true,
        rule,
    };
    let r = run(a);
    say(name, a, &r);
    (r.mean, r.refused.is_none() && r.count > 100)
}
/// gates 2, 3 and 4: the sliding block against the held block of the same rule and the same start
fn slide(
    name: &str,
    cell: f64,
    limit: f64,
    kick: f64,
    rule: Rule,
    stand: (f64, bool),
    told: &mut Told,
) {
    let a = Scene {
        cell,
        deg: 5.0,
        mu: 0.05,
        shift: 0.0,
        kick,
        walls: true,
        rule,
    };
    let r = run(a);
    say(name, a, &r);
    let (rise, sink) = (r.top - stand.0, r.low - stand.0);
    let ok = r.refused.is_none() && r.count > 100 && stand.1;
    let word = |red: bool| {
        if !ok {
            "NO READING"
        } else if red {
            "RED"
        } else {
            "green"
        }
    };
    let at = [word(rise > limit), word(r.flights > 0), word(sink < -limit)];
    println!("NOHOP GATE {name} dx {cell} kick {kick} m/s: rise {rise:+.5} mm over the held block, limit {limit}: {}; wall impulse: {}; lowest {sink:+.5} mm from the held block, limit -{limit}: {}", at[0], at[1], at[2]);
    for (gate, v) in ["2 rise", "3 wall impulse", "4 sinking"].iter().zip(at) {
        told.push((format!("{name} dx {cell} gate {gate}"), v));
    }
}
/// PART=mutants runs the two mutants and nothing of the rule itself; PART=m5 runs the rule itself and no mutant
#[test]
fn nohop() {
    let part = std::env::var("PART").expect("PART=mutants or PART=m5");
    println!(
        "NOHOP code {} part {part} rule {} sweeps {} warm {}",
        code(),
        if disc() { "disc" } else { "point" },
        std::env::var("SWEEPS").unwrap_or("100".into()),
        std::env::var("WARM").unwrap_or("0".into())
    );
    let mut told: Told = vec![];
    let expected = match part.as_str() {
        "mutants" => {
            mutants(&mut told);
            3 * 2 * 3
        }
        "m5" => {
            sound(&mut told);
            3 * (1 + 3 + 3) + 1
        }
        other => panic!("PART={other}: mutants or m5"),
    };
    let of = |v: &str| -> Vec<&str> {
        told.iter()
            .filter(|t| t.1 == v)
            .map(|t| t.0.as_str())
            .collect()
    };
    let (red, none) = (of("RED"), of("NO READING"));
    println!(
        "NOHOP TALLY {part}: {} verdicts of {expected} expected, {} green, {} red, {} without a reading",
        told.len(), of("green").len(), red.len(), none.len()
    );
    println!("NOHOP TALLY red: {}", red.join("; "));
    println!("NOHOP TALLY no reading: {}", none.join("; "));
    assert_eq!(told.len(), expected);
    assert_eq!(of("green").len() + red.len() + none.len(), expected);
}
/// each against its own held block: the same mutant, the same start
fn mutants(told: &mut Told) {
    for (name, rule) in [
        ("MUTANT gives way", Rule::GivesWay),
        ("MUTANT normal x1.1", Rule::PushesMore),
    ] {
        for (cell, limit, _) in KICKS {
            let stand = held(&format!("{name} held"), cell, 0.0, rule);
            slide(name, cell, limit, 0.0, rule, stand, told);
        }
    }
}
fn sound(told: &mut Told) {
    for (cell, limit, kick) in KICKS {
        let stand = [0.0, 0.25, 0.5, 0.75].map(|shift| held("held", cell, shift, Rule::Sound));
        let spread = stand.iter().map(|z| z.0).fold(f64::MIN, f64::max)
            - stand.iter().map(|z| z.0).fold(f64::MAX, f64::min);
        let at = if !stand.iter().all(|z| z.1) {
            "NO READING"
        } else if spread > limit {
            "RED"
        } else {
            "green"
        };
        println!("NOHOP GATE held dx {cell}: the four starts differ by {spread:.5} mm, limit {limit}: {at}");
        told.push((format!("held dx {cell} gate 1 one rest height"), at));
        slide("slide", cell, limit, 0.0, Rule::Sound, stand[0], told);
        slide("KICK slide", cell, limit, kick, Rule::Sound, stand[0], told);
    }
    // the readings themselves: no wall, so no impulse; and a scene known to lift
    let a = Scene {
        cell: 0.01,
        deg: 5.0,
        mu: 0.05,
        shift: 0.0,
        kick: 0.0,
        walls: false,
        rule: Rule::Sound,
    };
    let r = run(a);
    say("free fall", a, &r);
    let flies = r.count > 20 && r.flights == r.count;
    println!(
        "NOHOP GATE free fall: none in {} of {} steps: {}",
        r.flights,
        r.count,
        if flies {
            "reads flight"
        } else {
            "THE READING IS WRONG"
        }
    );
    told.push((
        "the free-fall reading".into(),
        if flies { "green" } else { "RED" },
    ));
    let a = Scene {
        cell: 0.01,
        deg: 33.0,
        mu: 0.5,
        shift: 0.0,
        kick: 0.0,
        walls: true,
        rule: Rule::Sound,
    };
    say("33 degrees", a, &run(a));
}
/// cell (m), the most the row may rise over the held block (mm), the kick (m/s): all from the reference
const KICKS: [(f64, f64, f64); 3] = [
    (0.01, 0.0075, 0.45578),
    (0.005, 0.0038, 0.80518),
    (0.0025, 0.0019, 1.47799),
];
