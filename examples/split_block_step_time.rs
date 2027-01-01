//! Time of a ball that splits a block (`split_block::SplitFall`): the slowest frame of each of 75
//! drops over frictions and throws, at 4, 5, 6 and 8 substeps a frame, and the time of one look at
//! where the ball touches.
//!
//! Run: `cargo run --release --example split_block_step_time`

use alice_physics_core::split_block::{
    SplitArms, SplitBlock, SplitBlockConfig, SplitFall, SplitPlace,
};
use alice_physics_core::Fix128;
use std::hint::black_box;
use std::time::Instant;

fn now() -> Instant {
    #[expect(
        clippy::disallowed_methods,
        reason = "timing harness: this program measures wall time; nothing it steps reads the clock"
    )]
    let t = Instant::now();
    t
}

fn ms(from: Instant) -> f64 {
    (now() - from).as_secs_f64() * 1000.0
}

/// Arms of 10 mm, a cut of 190 mm, a steel ball of 18.5 mm.
fn arms(friction: Fix128) -> SplitArms {
    let ratio = Fix128::from_ratio;
    let int = Fix128::from_int;
    SplitBlock::new(&SplitBlockConfig {
        arm: ratio(1, 100),
        width: ratio(5, 1000),
        height: ratio(3, 10),
        notch: ratio(8325, 1_000_000),
        notch_depth: ratio(15, 1000),
        cut: ratio(19, 100),
        stiffness: int(1_820_000_000),
        toughness: int(380),
        density: int(1190),
        strength: int(160_000_000),
        friction,
    })
    .and_then(|block| block.with_ball(ratio(2082, 10_000), ratio(185, 10_000)))
    .expect("the block is within its limits")
}

fn main() {
    let ratio = Fix128::from_ratio;
    let gravity = ratio(981, 100);
    for substeps in [4, 5, 6, 8] {
        let mut slowest = Vec::new();
        let mut rest = Vec::new();
        let mut ends = [0_usize; 2];
        for friction in 0..5 {
            for throw in 0..15 {
                let arms = arms(ratio(200 + 15 * friction, 1000));
                let h = ratio(1, 60) / Fix128::from_int(substeps);
                let fall = SplitFall::new(&arms, gravity, h).expect("the substep is short enough");
                let speed = ratio(1400 + 40 * throw, 1000);
                // let go at rest, so high that it touches with this speed
                let height = speed * speed / (gravity + gravity);
                let mut ball = fall.start(arms.first_touch() - height, Fix128::ZERO);
                let mut most = 0.0_f64;
                for _ in 0..90 {
                    let held = ball.at == SplitPlace::Held;
                    let start = now();
                    for _ in 0..substeps {
                        fall.step(&mut ball, [Fix128::ZERO; 3]);
                    }
                    let took = ms(start);
                    if held {
                        rest.push(took);
                    } else {
                        most = most.max(took);
                    }
                }
                ends[usize::from(ball.at == SplitPlace::Through)] += 1;
                slowest.push(most);
            }
        }
        slowest.sort_by(f64::total_cmp);
        rest.sort_by(f64::total_cmp);
        let n = slowest.len();
        println!(
            "{substeps} substeps: {n} drops, {} held, {} through | slowest frame of a drop: \
             median {:.3} ms, p95 {:.3} ms, most {:.3} ms | {} frames at rest: median {:.4} ms",
            ends[0],
            ends[1],
            slowest[n / 2],
            slowest[n * 95 / 100],
            slowest[n - 1],
            rest.len(),
            rest[rest.len() / 2],
        );
    }
    let arms = arms(ratio(24, 100));
    let tip = ratio(19, 100);
    for (what, down) in [
        ("crack at rest", ratio(1, 1000)),
        ("crack going", ratio(5, 100)),
    ] {
        let rounds = 2000;
        let start = now();
        for _ in 0..rounds {
            black_box(arms.touch(black_box(down), black_box(tip)));
        }
        let each = ms(start) * 1000.0 / f64::from(rounds);
        println!("one look at the contact, {what}: {each:.2} us");
    }
}
