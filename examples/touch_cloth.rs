//! A touch on a cloth held to its rest shape: grab a point, draw it aside, let go, and watch it spring back. The touches
//! go into a log; the log's code replays to the same cloth.
//!
//!     cargo run --release --example touch_cloth
//!
//! Author: Moroya Sakamoto

use alice_physics_core::cloth::Cloth;
use alice_physics_core::input_log::InputLog;
use alice_physics_core::touch::{Grabbable, Hand, Touch};
use alice_physics_core::{Fix128, Vec3Fix};

fn sheet() -> Cloth {
    let mut c = Cloth::new_grid(
        Vec3Fix::ZERO,
        Fix128::ONE,
        Fix128::ONE,
        5,
        5,
        Fix128::from_ratio(1, 10),
    );
    c.config.gravity = Vec3Fix::ZERO;
    let w = Fix128::from_int(12);
    let m = Fix128::from_ratio(1, 10);
    c.set_rest_tether(
        m * w * w,
        Fix128::from_int(2) * m * w * Fix128::from_ratio(2, 5),
    );
    c
}

/// Play `log` for `steps`, calling `seen` after each step with the step, the bodies and the hand
fn play<B: Grabbable>(
    bodies: &mut [B],
    log: &InputLog<Touch>,
    steps: u64,
    step: impl Fn(&mut B),
    mut seen: impl FnMut(u64, &[B], &Hand),
) -> Vec<u8> {
    let mut hand = Hand::new(Fix128::from_ratio(1, 5));
    let mut next = 0;
    for s in 0..steps {
        while let Some((_, t)) = log.entries().get(next).filter(|(at, _)| *at == s) {
            hand.apply(bodies, t);
            next += 1;
        }
        for b in bodies.iter_mut() {
            step(b);
        }
        seen(s, bodies, &hand);
    }
    hand.state_bytes()
}

fn main() {
    let mut log = InputLog::new();
    let p = |x: f64, y: f64| Vec3Fix::new(Fix128::from_f64(x), Fix128::from_f64(y), Fix128::ZERO);
    log.record(5, Touch::grab(0, p(0.5, 0.0)))
        .expect("in order");
    log.record(6, Touch::drag(p(0.5, 0.3))).expect("in order");
    log.record(30, Touch::Release).expect("in order");
    let dt = Fix128::from_ratio(1, 60);
    let mut bodies = vec![sheet()];
    let hand = play(
        &mut bodies,
        &log,
        90,
        |c: &mut Cloth| c.step(dt),
        |s, b, h| {
            if s == 29 {
                println!(
                    "held {:?}: the middle of the edge at y = {:.4}",
                    h.held(),
                    b[0].positions[2].y.to_f64()
                );
            }
        },
    );
    println!(
        "a second after it is let go: y = {:.6}",
        bodies[0].positions[2].y.to_f64()
    );
    let code = log.to_code(&bodies[0].state_digest());
    let (_, again) = InputLog::<Touch>::from_code(&code).expect("a code");
    let mut replay = vec![sheet()];
    let hand_again = play(
        &mut replay,
        &again,
        90,
        |c: &mut Cloth| c.step(dt),
        |_, _, _| {},
    );
    println!(
        "the code {code} replays to the same cloth and hand: {}",
        replay[0].state_digest() == bodies[0].state_digest() && hand_again == hand
    );
    // a finite grip: the hand pulls the point with a spring of 4 N/m and lets go past 0.05 N, so a long drag slips
    let mut cloth = vec![sheet()];
    let mut hand = Hand::with_grip(
        Fix128::from_ratio(1, 5),
        Fix128::from_int(4),
        Fix128::from_ratio(1, 20),
    );
    hand.apply(&mut cloth, &Touch::grab(0, p(0.5, 0.0)));
    let mut slipped = None;
    for s in 1..=300u32 {
        hand.apply(&mut cloth, &Touch::drag(p(0.5, f64::from(s) * 0.001)));
        if !hand.pull(&mut cloth, dt) {
            slipped = Some(s);
            break;
        }
        cloth[0].step(dt);
    }
    match slipped {
        Some(s) => println!(
            "a grip of 0.05 N slipped with the hand {:.3} away, the point at y = {:.4}",
            f64::from(s) * 0.001,
            cloth[0].positions[2].y.to_f64()
        ),
        None => println!("the grip held the whole drag"),
    }
    // a hand that keeps its offset: touched 0.05 beside the point, the point stays where it is, then moves as far as
    // the hand does
    let mut cloth = vec![sheet()];
    let mut hand = Hand::keeping_offset(Fix128::from_ratio(1, 5));
    let start = cloth[0].positions[2];
    hand.apply(&mut cloth, &Touch::grab(0, p(0.55, 0.0)));
    let touched = cloth[0].positions[2];
    hand.apply(&mut cloth, &Touch::drag(p(0.55, 0.25)));
    println!(
        "a hand that keeps its offset: touched, the point moved {:.4}; the hand drawn 0.2500, the point moved {:.4}",
        (touched - start).length().to_f64(),
        (cloth[0].positions[2] - start).length().to_f64()
    );
}
