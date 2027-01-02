//! Time of a ball that splits a block (`split_block::SplitFall`): drops over frictions and throws, at
//! 4, 5, 6 and 8 substeps a frame, by the step alone and as a resident of a world, balls that are
//! thrown up or that others touch, and the time of one look at where the ball touches.
//!
//! The whole list is gone through five times, and a frame's time is the middle of its five: a
//! disturbance of the machine hits a frame once or twice, work of the block in every round. The state
//! after a frame is the same in all five, or the program stops.
//!
//! Run: `cargo run --release --example split_block_step_time`; with `-- rows` it prints every frame.

use alice_physics_core::split_block::{
    SplitArms, SplitBall, SplitBlock, SplitBlockConfig, SplitBlockParticipant, SplitFall,
    SplitPlace,
};
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, RigidBody, Vec3Fix};
use std::hint::black_box;
use std::time::Instant;

#[path = "../tests/lib/split_block_timed_scenes.rs"]
mod scenes;

use scenes::{block, every_frame, on_a_ball, Frame, Watch};

const ROUNDS: usize = 5;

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

/// A frame, its state and its times (ms), one a round.
struct Row {
    frame: Frame,
    state: u64,
    times: [f64; ROUNDS],
}

impl Row {
    fn middle(&self) -> f64 {
        let mut times = self.times;
        times.sort_by(f64::total_cmp);
        times[ROUNDS / 2]
    }
}

/// The clock: the rows of the first round, filled in by the later ones.
struct Clock {
    rows: Vec<Row>,
    round: usize,
    at: usize,
    took: f64,
}

impl Watch for Clock {
    fn step(&mut self, work: &mut dyn FnMut()) {
        let start = now();
        work();
        self.took = ms(start);
    }

    fn after(&mut self, frame: Frame, state: u64) {
        if self.round == 0 {
            let times = [0.0; ROUNDS];
            self.rows.push(Row {
                frame,
                state,
                times,
            });
        }
        let row = &mut self.rows[self.at];
        assert!(
            row.frame == frame && row.state == state,
            "{frame:?} isn't the same computation in round {}",
            self.round
        );
        row.times[self.round] = self.took;
        self.at += 1;
    }
}

fn main() {
    let mut clock = Clock {
        rows: Vec::new(),
        round: 0,
        at: 0,
        took: 0.0,
    };
    for round in 0..ROUNDS {
        (clock.round, clock.at) = (round, 0);
        every_frame(&mut clock);
        assert_eq!(clock.at, clock.rows.len(), "a round of another length");
    }
    if std::env::args().any(|word| word == "rows") {
        for Row {
            frame,
            state,
            times,
        } in &clock.rows
        {
            let (friction, other) = frame.drop;
            println!(
                "time\t{}\t{}\t{friction}\t{other}\t{}\t{}\t{state:016x}\t{}",
                frame.group,
                frame.substeps,
                frame.frame,
                u8::from(frame.held),
                times.map(|t| format!("{t:.6}")).join("\t")
            );
        }
    }
    for part in clock
        .rows
        .chunk_by(|a, b| (a.frame.group, a.frame.substeps) == (b.frame.group, b.frame.substeps))
    {
        let moving = || part.iter().filter(|row| !row.frame.held);
        let dearest = moving()
            .max_by(|a, b| a.middle().total_cmp(&b.middle()))
            .expect("a frame in motion");
        let single = part
            .iter()
            .flat_map(|row| row.times)
            .fold(0.0_f64, f64::max);
        println!(
            "{} substeps, {}: {} frames, {} of them in motion | dearest {:.3} ms, drop {:?}, frame \
             {} | largest single time {single:.3} ms | the very first frame {:.3} ms",
            dearest.frame.substeps,
            dearest.frame.group,
            part.len(),
            moving().count(),
            dearest.middle(),
            dearest.frame.drop,
            dearest.frame.frame,
            part[0].times[0],
        );
    }
    let ratio = Fix128::from_ratio;
    let arms = on_a_ball(&block(ratio(24, 100)));
    for (what, down) in [
        ("crack at rest (one look)", ratio(1, 1000)),
        ("crack going (two looks)", ratio(5, 100)),
    ] {
        let rounds = 2000;
        let start = now();
        for _ in 0..rounds {
            black_box(arms.touch(black_box(down), black_box(ratio(19, 100))));
        }
        let each = ms(start) * 1000.0 / f64::from(rounds);
        println!("one contact, {what}: {each:.2} us");
    }
    // off the middle, where the step looks for a contact and doesn't know the one in the slit, and in
    // the middle, where it reads it off: each with the few sums of the books
    let fall = SplitFall::new(&arms, ratio(981, 100), ratio(1, 480)).expect("a short substep");
    for (what, down, across) in [
        (
            "off the middle, crack at rest (one look)",
            ratio(1, 1000),
            ratio(2, 1000),
        ),
        (
            "off the middle, crack going (two looks)",
            ratio(5, 100),
            ratio(2, 1000),
        ),
        (
            "in the middle, crack going (read off)",
            ratio(5, 100),
            Fix128::ZERO,
        ),
    ] {
        let mut ball = fall.start(down, Fix128::ZERO);
        ball.across = across;
        let rounds = 2000;
        let start = now();
        for _ in 0..rounds {
            black_box(fall.total(black_box(&ball)));
        }
        let each = ms(start) * 1000.0 / f64::from(rounds);
        println!("one contact, {what}: {each:.2} us");
    }
}
