//! PROBE (not the final oracle): which part of a consumer's bounce scene loses the rebound.
//!
//! The scene: a ball of radius 1/2 dropped from 1 m onto a static sphere of radius `big`,
//! both of one material (restitution 0.5), default configuration except gravity and
//! damping. Varied one at a time: the ground's radius, a static friction on the material,
//! a sleep configuration that never sleeps, the gravity. Printed: the speed the ball
//! leaves with and the apex, against `e v` and `e² h`.

use alice_physics_core::material::PhysicsMaterial;
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::sleeping::SleepConfig;
use alice_physics_core::solver::{PhysicsConfig, PhysicsWorld, RigidBody};

const E: f64 = 0.5;
const R: f64 = 0.5;

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}

#[derive(Clone, Copy, Debug)]
struct Scene {
    g: f64,
    big: f64,
    static_friction: Option<f64>,
    never_sleep: Option<f64>,
    ground_first: bool,
    h: f64,
}

/// The ball's (lowest point, vertical speed) at the end of each of 180 frames
fn trace_of(s: Scene) -> Vec<(f64, f64)> {
    let mut w = PhysicsWorld::new(PhysicsConfig {
        gravity: Vec3Fix::new(Fix128::ZERO, fx(-s.g), Fix128::ZERO),
        damping_rate: Fix128::ZERO,
        ..PhysicsConfig::default()
    });
    if let Some(seconds) = s.never_sleep {
        w.set_sleep_config(SleepConfig {
            time_to_sleep: fx(seconds),
            ..SleepConfig::default()
        });
    }
    let mut material = PhysicsMaterial::new(0, fx(0.0), fx(E));
    if let Some(mu) = s.static_friction {
        material = material.with_static_friction(fx(mu));
    }
    let ground_body = RigidBody::new_static(Vec3Fix::new(Fix128::ZERO, fx(-s.big), Fix128::ZERO));
    let ball_body = RigidBody::new_dynamic(
        Vec3Fix::new(Fix128::ZERO, fx(R + s.h), Fix128::ZERO),
        Fix128::ONE,
    );
    let (ground, ball) = if s.ground_first {
        let g = w.add_body_with_radius(ground_body, fx(s.big));
        let b = w.add_body_with_radius(ball_body, fx(R));
        (g, b)
    } else {
        let b = w.add_body_with_radius(ball_body, fx(R));
        let g = w.add_body_with_radius(ground_body, fx(s.big));
        (g, b)
    };
    let id = w.material_table.register(material);
    w.set_body_material(ground, id);
    w.set_body_material(ball, id);
    let mut trace = Vec::with_capacity(180);
    for _ in 0..180 {
        w.step(fx(1.0 / 60.0));
        let body = &w.bodies[ball];
        trace.push((body.position.y.to_f64() - R, body.velocity.y.to_f64()));
    }
    trace
}

/// (the speed the ball first rises with, the apex of its lowest point after the landing),
/// the landing taken as the first frame that ends with the ball within 1 cm of the ground
fn bounce(s: Scene) -> (f64, f64) {
    let trace = trace_of(s);
    let hit = trace
        .iter()
        .position(|&(y, _)| y < 1e-2)
        .expect("it landed");
    let leaves = trace[hit..]
        .iter()
        .map(|&(_, v)| v)
        .fold(f64::NEG_INFINITY, f64::max);
    let apex = trace[hit..]
        .iter()
        .map(|&(y, _)| y)
        .fold(f64::NEG_INFINITY, f64::max);
    (leaves, apex)
}

#[test]
fn probe_which_part_of_the_scene_loses_the_rebound() {
    let base = Scene {
        g: 10.0,
        big: 1000.0,
        static_friction: None,
        never_sleep: None,
        ground_first: true,
        h: 1.0,
    };
    let cases = [
        ("base (g 10, ground 1000)", base),
        ("ground 1e4", Scene { big: 1.0e4, ..base }),
        ("ground 100", Scene { big: 100.0, ..base }),
        ("g 9.81", Scene { g: 9.81, ..base }),
        (
            "static friction 0",
            Scene {
                static_friction: Some(0.0),
                ..base
            },
        ),
        (
            "static friction 0.5",
            Scene {
                static_friction: Some(0.5),
                ..base
            },
        ),
        (
            "sleep after 4294967295 s",
            Scene {
                never_sleep: Some(4_294_967_295.0),
                ..base
            },
        ),
        (
            "sleep after 1e15 s",
            Scene {
                never_sleep: Some(1.0e15),
                ..base
            },
        ),
        (
            "ball added first",
            Scene {
                ground_first: false,
                ..base
            },
        ),
    ];
    let mut n = 0;
    for (name, scene) in cases {
        let (leaves, apex) = bounce(scene);
        let v = (2.0 * scene.g * scene.h).sqrt();
        println!(
            "[bounce probe] {name}: leaves at {leaves:.4} m/s (e v = {:.4}), apex {apex:.4} m (e² h = {:.4})",
            E * v,
            E * E
        );
        n += 1;
    }
    assert_eq!(n, 9);
}

#[test]
fn probe_the_rebound_over_drop_heights() {
    let substeps = PhysicsConfig::default().substeps;
    println!("[height probe] default substeps {substeps}");
    for g in [10.0, 9.81] {
        let mut line = Vec::new();
        for i in 0..=40 {
            let h = 0.90 + 0.005 * f64::from(i);
            let (leaves, _) = bounce(Scene {
                g,
                big: 1000.0,
                static_friction: None,
                never_sleep: None,
                ground_first: true,
                h,
            });
            line.push(format!("{h:.3}:{:.2}", leaves / (2.0 * g * h).sqrt()));
        }
        println!(
            "[height probe] g {g}: leaving speed / impact speed (e = 0.5) by drop height: {}",
            line.join(" ")
        );
    }
}

#[test]
fn probe_the_first_rise_over_drop_heights() {
    for g in [10.0, 9.81] {
        let mut line = Vec::new();
        let mut worst = 0.0f64;
        for i in 0..=40 {
            let h = 0.90 + 0.005 * f64::from(i);
            let trace = trace_of(Scene {
                g,
                big: 1000.0,
                static_friction: None,
                never_sleep: None,
                ground_first: true,
                h,
            });
            // the first frame that ends moving up, and the apex of that rise
            let up = trace.iter().position(|&(_, v)| v > 0.0).expect("it rose");
            let apex = trace[up..]
                .iter()
                .take_while(|&&(_, v)| v > -1.0e-9)
                .map(|&(y, _)| y)
                .fold(f64::NEG_INFINITY, f64::max);
            let low = trace[..up]
                .iter()
                .map(|&(y, _)| y)
                .fold(f64::INFINITY, f64::min);
            worst = worst.max((apex / h - E * E).abs());
            line.push(format!("{h:.3}:{:.3}/{low:+.3}", apex / h));
        }
        println!("[first rise] g {g}: apex / h (e² = 0.25) / lowest frame-end height before the rise, by drop height: {}", line.join(" "));
        println!("[first rise] g {g}: worst |apex / h - e²| = {worst:.4}");
    }
}
