//! A ball lies on another one that something else holds in the air. In which portions does
//! the contact hand its weight over, substep by substep?
//!
//! # Scene
//!
//! World step 1/60 s at 1, 2, 4, 8 and 16 substeps, `g = 9.81`, no bounce, friction 0.3,
//! default backend. The held ball has 0.208 kg and 18.5 mm. Before every substep it gets
//! the speed that lets the free step end at rest: either where it is now, or back at the
//! place it is held at. That is what a holding force would do. A second ball of a quarter,
//! the same, twice or eight times the mass is laid on top without a gap or falls 5 mm.
//! Two seconds; the last one is counted. Nothing falls asleep in the counted rows. A second
//! test runs 8 and 16 substeps with the world's sleep rule on and off.
//!
//! # Expectation
//!
//! oracle: momentum balance of the upper ball. Over a time `T` the pushes add up to
//! `m g T + m (v_end - v_start)`, so the mean push over the weight is
//! `1 + (v_end - v_start) / (g T)`. The size of a single push is what is measured here; no
//! bar stands on it.
//!
//! # Tolerance
//!
//! A product or quotient in `Fix128` is off by at most 2^-64, and a speed from a place by
//! that over `h`. 32 of them in each of at most 960 substeps, over `g h`, stay under 1e-9.

use alice_physics_core::material::PhysicsMaterial;
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::sleeping::SleepConfig;
use alice_physics_core::solver::{PhysicsWorld, RigidBody, SolverConfig};

const G: f64 = 9.81;
const HELD_KG: f64 = 0.208;
const HELD_R: f64 = 0.0185;
/// Upper mass over the held one's, and the upper radius `0.0185 * cbrt(ratio)`.
const UPPER: [(f64, f64); 4] = [
    (0.25, 0.011_654_269_711_527_577),
    (1.0, 0.0185),
    (2.0, 0.023_308_539_423_055_153),
    (8.0, 0.037),
];

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}

fn up(y: Fix128) -> Vec3Fix {
    Vec3Fix::new(Fix128::ZERO, y, Fix128::ZERO)
}

struct Row {
    /// Pushes on the held ball over `m g h` of the upper one: mean, smallest, largest.
    mean: f64,
    least: f64,
    most: f64,
    /// The mean the momentum balance asks for.
    due: f64,
    /// Substeps counted, and those without a push.
    counted: usize,
    none: usize,
    /// Largest push since the upper ball was laid on, over the same.
    first_most: f64,
    /// How far the held ball sank in all, in metre.
    sank: f64,
    /// Fastest the upper ball moved in the counted time.
    fastest: f64,
    first: Vec<f64>,
    /// First substep whose two balances don't agree, the upper ball's speed before it and the
    /// speeds of both after it.
    stopped: Option<(usize, [f64; 3])>,
}

fn run(ratio: f64, radius: f64, gap: f64, substeps: usize, back: bool, sleep: bool) -> Row {
    let h = Fix128::from_ratio(1, 60) / Fix128::from_int(substeps as i64);
    let hf = h.to_f64();
    let g = Fix128::from_ratio(981, 100);
    let mut w = PhysicsWorld::new(SolverConfig {
        gravity: up(-g),
        substeps: 1,
        ..SolverConfig::default()
    });
    w.set_sleep_config(SleepConfig {
        time_to_sleep: Fix128::from_int(if sleep { 1 } else { 1000 }),
        ..SleepConfig::default()
    });
    let m = w
        .material_table
        .register(PhysicsMaterial::new(0, fx(0.3), Fix128::ZERO));
    w.material_table
        .set_pair_override(m, m, fx(0.3), Fix128::ZERO);
    let place = Fix128::ONE;
    let held = w.add_body_with_radius(RigidBody::new_dynamic(up(place), fx(HELD_KG)), fx(HELD_R));
    let top = place + fx(HELD_R) + fx(radius) + fx(gap);
    let upper = w.add_body_with_radius(
        RigidBody::new_dynamic(up(top), fx(HELD_KG * ratio)),
        fx(radius),
    );
    w.set_body_material(held, m);
    w.set_body_material(upper, m);
    let n = 120 * substeps;
    let weight = HELD_KG * ratio * G * hf;
    let mut r = Row {
        mean: 0.0,
        least: f64::INFINITY,
        most: f64::NEG_INFINITY,
        due: 0.0,
        counted: 0,
        none: 0,
        first_most: 0.0,
        sank: 0.0,
        fastest: 0.0,
        first: Vec::new(),
        stopped: None,
    };
    let mut from = 0.0;
    for k in 0..n {
        let way = if back {
            place - w.bodies[held].position.y
        } else {
            Fix128::ZERO
        };
        let still = way / h;
        w.bodies[held].velocity = up(still + g * h);
        let before = w.bodies[upper].velocity.y;
        w.step(h).expect("nothing in this scene is refused");
        // the upper ball's own balance and the held ball's, which have to agree
        let on_upper = HELD_KG * ratio * ((w.bodies[upper].velocity.y - before).to_f64() + G * hf);
        let on_held = -HELD_KG * (w.bodies[held].velocity.y - still).to_f64();
        if (on_upper - on_held).abs() >= 1e-9 {
            let speeds = [
                before,
                w.bodies[upper].velocity.y,
                w.bodies[held].velocity.y,
            ];
            r.stopped = Some((k, speeds.map(Fix128::to_f64)));
            return r;
        }
        let kick = on_held / weight;
        r.first_most = r.first_most.max(kick);
        if k < 12 {
            r.first.push(kick);
        }
        if k == n / 2 {
            from = before.to_f64();
        }
        if k >= n / 2 {
            r.counted += 1;
            r.mean += kick;
            r.least = r.least.min(kick);
            r.most = r.most.max(kick);
            r.none += usize::from(kick.abs() < 1e-9);
            r.fastest = r.fastest.max(w.bodies[upper].velocity.y.to_f64().abs());
        }
    }
    r.mean /= r.counted as f64;
    r.due = 1.0 + (w.bodies[upper].velocity.y.to_f64() - from) / (G * hf * r.counted as f64);
    r.sank = (place - w.bodies[held].position.y).to_f64();
    r
}

#[test]
fn the_pushes_of_a_resting_ball_add_up_to_its_weight() {
    let mut rows = 0;
    for back in [false, true] {
        for substeps in [1, 2, 4, 8, 16] {
            for (ratio, radius) in UPPER {
                for gap in [0.0, 0.005] {
                    let r = run(ratio, radius, gap, substeps, back, false);
                    assert_eq!(r.stopped, None, "action and reaction differ");
                    rows += 1;
                    println!(
                        "{} | {substeps:2} substeps, {ratio:4} x the mass, gap {:.0} mm | push over the weight: mean {:.6} (due {:.6}), least {:.6}, MOST {:.6}, without a push {} of {} | most since it was laid on {:.3} | held ball sank {:.4} mm | upper at most {:.3e} m/s | first {:.3?}",
                        if back { "put back" } else { "left    " },
                        gap * 1e3,
                        r.mean,
                        r.due,
                        r.least,
                        r.most,
                        r.none,
                        r.counted,
                        r.first_most,
                        r.sank * 1e3,
                        r.fastest,
                        r.first,
                    );
                    assert_eq!(r.counted, 60 * substeps);
                    assert!(r.none < r.counted, "the balls never touched");
                    assert!((r.mean - r.due).abs() < 1e-9);
                }
            }
        }
    }
    assert_eq!(rows, 80);
}

/// Is it the sleep rule that stops a slowly sinking pair without a push?
///
/// oracle: the rule itself. A body under 0.01 m/s for one second is stopped, so the first
/// substep with unequal balances comes after a second, the speed before it is under that
/// limit, and both speeds after it are zero. With the rule out of reach there is none.
#[test]
fn only_the_sleep_rule_stops_a_sinking_pair() {
    let (mut rows, mut stopped) = (0, 0);
    for back in [false, true] {
        for substeps in [8, 16] {
            for (ratio, radius) in UPPER {
                for gap in [0.0, 0.005] {
                    let on = run(ratio, radius, gap, substeps, back, true).stopped;
                    let off = run(ratio, radius, gap, substeps, back, false).stopped;
                    println!("back {back} | {substeps} substeps, {ratio} x the mass, gap {gap} m | sleep on: {on:?} | off: {off:?}");
                    rows += 1;
                    assert_eq!(off, None);
                    if let Some((k, [before, upper, held])) = on {
                        stopped += 1;
                        assert!(k + 1 >= 60 * substeps, "stopped after {k} substeps");
                        assert!(before.abs() < 0.01, "{before}");
                        assert!(upper.abs().max(held.abs()) < 1e-15, "{upper} {held}");
                    }
                }
            }
        }
    }
    println!("rows {rows}, stopped {stopped}");
    assert_eq!(rows, 32);
    assert!(stopped > 0, "the sleep rule never acted");
}
