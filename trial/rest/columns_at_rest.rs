//! Four resting columns of balls hit from above, with and without sleeping: when do the balls
//! that came to rest move again, and does a body fall asleep or wake at that step?
//!
//! Run: `columns_at_rest <before|law|repair>`; the name picks the figures written down
//! beforehand (`repair` is held against those of `law`).
//!
//!   SCENE|…   the greatest speed up of a resting ball, the fastest speed of the last second
//!   SLEEP|…   a body falls asleep or wakes
//!   JUMP|…    the fastest ball is suddenly faster; then every body, five steps either way
//!   WAKES|…   how many wake-ups fall inside the last second (written down: at least one with
//!             the law, 8 kg, ground first, 1 substep)
//!   EXPECT|…  the two figures against the ones written down

use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::sleeping::SleepConfig;
use alice_physics_core::solver::{PhysicsWorld, RigidBody, SolverBackend, SolverConfig};

/// The last second of the first four, in which the scenes were read before, and the four
/// seconds after it.
const LAST_SECOND: std::ops::Range<usize> = 180..240;
const STEPS: usize = 480;

/// The rule, balls in the column, mass of the hitting ball, whether the ground was added
/// first, substeps; then, in m/s, the greatest speed up of a resting ball in the first four
/// seconds and the fastest speed of the last second of them.
type Figures = (&'static str, u32, f64, bool, usize, f64, f64);

/// Written down before the first run, from a calculation of the same scenes that knows no
/// sleeping.
const WITHOUT_SLEEPING: [Figures; 48] = [
    ("before", 2, 1.0, false, 1, 0.5709, 0.0000),
    ("before", 2, 1.0, false, 2, 1.2495, 0.0000),
    ("before", 2, 1.0, false, 4, 0.0145, 0.0000),
    ("before", 2, 1.0, false, 8, 0.0216, 0.0000),
    ("before", 2, 1.0, false, 16, 0.0083, 0.0000),
    ("before", 2, 1.0, false, 64, 0.0006, 0.0000),
    ("before", 2, 8.0, true, 1, 1.1047, 0.0008),
    ("before", 2, 8.0, true, 2, 1.0729, 0.0000),
    ("before", 2, 8.0, true, 4, 1.1120, 0.0000),
    ("before", 2, 8.0, true, 8, 1.0607, 0.0000),
    ("before", 2, 8.0, true, 16, 1.1446, 0.0000),
    ("before", 2, 8.0, true, 64, 1.1791, 0.0000),
    ("before", 3, 8.0, true, 1, 1.8700, 0.0263),
    ("before", 3, 8.0, true, 2, 1.8625, 0.0004),
    ("before", 3, 8.0, true, 4, 1.7725, 0.0000),
    ("before", 3, 8.0, true, 8, 1.9213, 0.0000),
    ("before", 3, 8.0, true, 16, 1.6982, 0.0000),
    ("before", 3, 8.0, true, 64, 1.8711, 0.0000),
    ("before", 3, 8.0, false, 1, 1.9019, 0.0286),
    ("before", 3, 8.0, false, 2, 1.9269, 0.0005),
    ("before", 3, 8.0, false, 4, 1.8601, 0.0000),
    ("before", 3, 8.0, false, 8, 1.9783, 0.0000),
    ("before", 3, 8.0, false, 16, 1.7486, 0.0000),
    ("before", 3, 8.0, false, 64, 1.9258, 0.0000),
    ("law", 2, 1.0, false, 1, 0.5715, 0.0000),
    ("law", 2, 1.0, false, 2, 0.4949, 0.0000),
    ("law", 2, 1.0, false, 4, 0.0866, 0.0000),
    ("law", 2, 1.0, false, 8, 0.0361, 0.0000),
    ("law", 2, 1.0, false, 16, 0.0614, 0.0000),
    ("law", 2, 1.0, false, 64, 0.0627, 0.0000),
    ("law", 2, 8.0, true, 1, 1.1047, 0.0000),
    ("law", 2, 8.0, true, 2, 0.4154, 0.0000),
    ("law", 2, 8.0, true, 4, 0.3702, 0.0000),
    ("law", 2, 8.0, true, 8, 0.3951, 0.0000),
    ("law", 2, 8.0, true, 16, 0.3340, 0.0000),
    ("law", 2, 8.0, true, 64, 0.3595, 0.0000),
    ("law", 3, 8.0, true, 1, 0.7370, 0.0000),
    ("law", 3, 8.0, true, 2, 0.7460, 0.0000),
    ("law", 3, 8.0, true, 4, 0.7107, 0.0000),
    ("law", 3, 8.0, true, 8, 0.7397, 0.0000),
    ("law", 3, 8.0, true, 16, 0.6985, 0.0000),
    ("law", 3, 8.0, true, 64, 0.7248, 0.0000),
    ("law", 3, 8.0, false, 1, 0.7471, 0.0000),
    ("law", 3, 8.0, false, 2, 0.7455, 0.0000),
    ("law", 3, 8.0, false, 4, 0.6959, 0.0000),
    ("law", 3, 8.0, false, 8, 0.7356, 0.0000),
    ("law", 3, 8.0, false, 16, 0.7270, 0.0000),
    ("law", 3, 8.0, false, 64, 0.6901, 0.0000),
];

/// What the engine gave for these scenes in the runs before this one, sleeping on. If they do
/// not come back, these are not the same scenes.
const WITH_SLEEPING: [Figures; 24] = [
    ("before", 2, 1.0, false, 1, 0.5709, 0.4578),
    ("law", 2, 1.0, false, 1, 0.5715, 0.1090),
    ("before", 2, 1.0, false, 4, 0.0282, 0.0282),
    ("law", 2, 1.0, false, 4, 0.0866, 0.0008),
    ("before", 2, 1.0, false, 8, 0.0216, 0.0059),
    ("law", 2, 1.0, false, 8, 0.0361, 0.0001),
    ("before", 2, 8.0, true, 1, 1.1047, 0.0282),
    ("law", 2, 8.0, true, 1, 1.1047, 0.1480),
    ("before", 2, 8.0, true, 4, 1.1232, 0.0992),
    ("law", 2, 8.0, true, 4, 0.3709, 0.0000),
    ("before", 2, 8.0, true, 8, 1.0700, 0.0219),
    ("law", 2, 8.0, true, 8, 0.3959, 0.0024),
    ("before", 3, 8.0, true, 1, 1.8810, 0.0260),
    ("law", 3, 8.0, true, 1, 0.7405, 0.2252),
    ("before", 3, 8.0, true, 4, 1.7887, 0.0690),
    ("law", 3, 8.0, true, 4, 0.7163, 0.0128),
    ("before", 3, 8.0, true, 8, 1.9434, 0.0278),
    ("law", 3, 8.0, true, 8, 0.7444, 0.0000),
    ("before", 3, 8.0, false, 1, 2.3231, 1.7782),
    ("law", 3, 8.0, false, 1, 0.7480, 0.2927),
    ("before", 3, 8.0, false, 4, 1.8601, 0.0374),
    ("law", 3, 8.0, false, 4, 0.6959, 0.0168),
    ("before", 3, 8.0, false, 8, 1.9797, 0.0265),
    ("law", 3, 8.0, false, 8, 0.7362, 0.0033),
];

fn fx(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

struct Scene {
    balls: u32,
    mass: f64,
    speed: f64,
    ground_first: bool,
}

const SCENES: [Scene; 4] = [
    Scene {
        balls: 2,
        mass: 1.0,
        speed: 3.0,
        ground_first: false,
    },
    Scene {
        balls: 2,
        mass: 8.0,
        speed: 1.0,
        ground_first: true,
    },
    Scene {
        balls: 3,
        mass: 8.0,
        speed: 3.0,
        ground_first: true,
    },
    Scene {
        balls: 3,
        mass: 8.0,
        speed: 3.0,
        ground_first: false,
    },
];

fn add_ball(w: &mut PhysicsWorld, mass: Option<f64>, y: f64, v: f64) -> usize {
    let at = Vec3Fix::new(Fix128::ZERO, fx(y), Fix128::ZERO);
    let mut body = mass.map_or_else(
        || RigidBody::new_static(at),
        |mass| RigidBody::new_dynamic(at, fx(mass)),
    );
    body.velocity = Vec3Fix::new(Fix128::ZERO, fx(v), Fix128::ZERO);
    body.friction = Fix128::ZERO;
    body.restitution = fx(0.8);
    w.add_body_with_radius(body, fx(0.5))
}

/// One step: the height and the velocity of every ball, and whether it sleeps.
type Seen = Vec<(f64, [f64; 3], bool)>;

fn course(s: &Scene, substeps: usize, sleeping: bool) -> Vec<Seen> {
    let mut w = PhysicsWorld::new(SolverConfig {
        gravity: Vec3Fix::new(Fix128::ZERO, fx(-9.81), Fix128::ZERO),
        solver_backend: SolverBackend::Xpbd,
        substeps,
        iterations: 1,
        damping_rate: Fix128::ZERO,
        ..SolverConfig::default()
    });
    if !sleeping {
        // No speed is below 0: nothing is ever idle.
        w.set_sleep_config(SleepConfig {
            linear_threshold: Fix128::ZERO,
            angular_threshold: Fix128::ZERO,
            ..SleepConfig::default()
        });
    }
    if s.ground_first {
        add_ball(&mut w, None, -0.5, 0.0);
    }
    let mut ids: Vec<usize> = (0..s.balls)
        .map(|k| add_ball(&mut w, Some(1.0), 0.5 + f64::from(k), 0.0))
        .collect();
    ids.push(add_ball(
        &mut w,
        Some(s.mass),
        1.0 + f64::from(s.balls),
        -s.speed,
    ));
    if !s.ground_first {
        add_ball(&mut w, None, -0.5, 0.0);
    }
    let mut seen = Vec::new();
    for _ in 0..STEPS {
        w.step(Fix128::from_ratio(1, 60))
            .expect("nothing in these scenes is refused");
        seen.push(
            ids.iter()
                .map(|&i| {
                    let b = &w.bodies[i];
                    let v = [b.velocity.x, b.velocity.y, b.velocity.z].map(Fix128::to_f64);
                    (b.position.y.to_f64(), v, w.is_sleeping(i))
                })
                .collect(),
        );
    }
    seen
}

fn fastest(seen: &Seen) -> f64 {
    seen.iter().map(|b| b.1[1].abs()).fold(0.0, f64::max)
}

fn print_step(t: usize, seen: &Seen) {
    let balls: Vec<String> = seen
        .iter()
        .enumerate()
        .map(|(k, (y, v, asleep))| {
            let state = if *asleep { "asleep" } else { "awake" };
            format!(
                "ball {k} y {y:.6} v ({:.3e}, {:+.5}, {:.3e}) {state}",
                v[0], v[1], v[2]
            )
        })
        .collect();
    println!("  step {t}: {}", balls.join(" | "));
}

fn main() {
    let rule = std::env::args().nth(1).expect("before, law or repair");
    let table = if rule == "repair" {
        "law"
    } else {
        rule.as_str()
    };
    let (mut compared, mut differ) = (0, 0);
    for s in &SCENES {
        for substeps in [1, 2, 4, 8, 16, 64] {
            for sleeping in [true, false] {
                let seen = course(s, substeps, sleeping);
                let name = format!(
                    "{rule}|column of {}, {} kg with {} m/s, ground {}|substeps {substeps}|sleeping {}",
                    s.balls,
                    s.mass,
                    s.speed,
                    if s.ground_first { "first" } else { "last" },
                    if sleeping { "on" } else { "off" }
                );
                let top = s.balls as usize;
                let up = seen[..LAST_SECOND.end]
                    .iter()
                    .flat_map(|t| t[..top].iter().map(|b| b.1[1]))
                    .fold(f64::MIN, f64::max);
                let late = seen[LAST_SECOND].iter().map(fastest).fold(0.0, f64::max);
                let after = seen[LAST_SECOND.end..]
                    .iter()
                    .map(fastest)
                    .fold(0.0, f64::max);
                let falls_asleep = seen.iter().filter(|t| t.iter().any(|b| b.2)).count();
                println!(
                    "SCENE|{name}|up {up:.4}|last second {late:.4}|the four seconds after {after:.4}|steps with a sleeper {falls_asleep}"
                );
                assert!(sleeping || falls_asleep == 0, "a body slept: {name}");
                let mut shown = 0;
                let mut wakes = 0;
                for t in 1..STEPS {
                    for (k, (was, now)) in seen[t - 1].iter().zip(&seen[t]).enumerate() {
                        if was.2 != now.2 {
                            wakes += usize::from(was.2 && LAST_SECOND.contains(&t));
                            let what = if now.2 { "falls asleep" } else { "wakes" };
                            println!("SLEEP|{name}|step {t}|ball {k} {what}");
                        }
                    }
                    let (was, now) = (fastest(&seen[t - 1]), fastest(&seen[t]));
                    // After the hit has died down: three times the speed of the step before.
                    if t > 45 && now > 3.0 * was + 0.005 {
                        let (k, ball) = seen[t]
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1 .1[1].abs().total_cmp(&b.1 .1[1].abs()))
                            .expect("a ball");
                        let way = if ball.1[1] > 0.0 { "up" } else { "down" };
                        println!("JUMP|{name}|step {t}|ball {k} {way}|{was:.5} to {now:.5}");
                        for at in t.saturating_sub(5).max(shown)..(t + 6).min(STEPS) {
                            print_step(at, &seen[at]);
                            shown = at + 1;
                        }
                    }
                }
                println!("WAKES|{name}|inside the last second {wakes}");
                let written: &[Figures] = if sleeping {
                    &WITH_SLEEPING
                } else {
                    &WITHOUT_SLEEPING
                };
                let row = written.iter().find(|r| {
                    r.0 == table
                        && r.1 == s.balls
                        && r.2.to_bits() == s.mass.to_bits()
                        && r.3 == s.ground_first
                        && r.4 == substeps
                });
                let Some(row) = row else {
                    assert!(sleeping, "no figures for {name}");
                    continue;
                };
                // The engine's own figures, rounded to 4 places, have to come back; the
                // calculated ones within 0.001 m/s, and only those of the last second.
                let fits = if sleeping {
                    (late - row.6).abs() <= 6e-5 && (up - row.5).abs() <= 6e-5
                } else {
                    (late - row.6).abs() <= 0.001
                };
                compared += 1;
                differ += u32::from(!fits);
                println!(
                    "EXPECT|{name}|last second {late:.4}, written down {:.4}|up {up:.4}, written down {:.4}|{}",
                    row.6,
                    row.5,
                    if fits { "fits" } else { "DIFFERS" }
                );
            }
        }
    }
    println!("EXPECT {rule}: compared {compared}, differ {differ}");
}
