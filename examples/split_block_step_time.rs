//! Time of a ball that splits a block (`split_block::SplitFall`): the slowest frame of each of 75
//! drops over frictions and throws, at 4, 5, 6 and 8 substeps a frame, by the step alone and as a
//! resident of a world, balls that are thrown up or that others touch, and the time of one look at where
//! the ball touches.
//!
//! Run: `cargo run --release --example split_block_step_time`

use alice_physics_core::split_block::{
    SplitArms, SplitBlock, SplitBlockConfig, SplitBlockParticipant, SplitFall, SplitPlace,
};
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, RigidBody, Vec3Fix};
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

/// Arms of 10 mm and a cut of 190 mm.
fn block(friction: Fix128) -> SplitBlockConfig {
    let ratio = Fix128::from_ratio;
    let int = Fix128::from_int;
    SplitBlockConfig {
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
    }
}

/// The arms of a block on a steel ball of 18.5 mm.
fn on_a_ball(config: &SplitBlockConfig) -> SplitArms {
    let ratio = Fix128::from_ratio;
    SplitBlock::new(config)
        .and_then(|block| block.with_ball(ratio(2082, 10_000), ratio(185, 10_000)))
        .expect("the block is within its limits")
}

/// The block whose notch the ball meets on its face before the corner.
fn face_first(cut: Fix128) -> SplitArms {
    let ratio = Fix128::from_ratio;
    on_a_ball(&SplitBlockConfig {
        height: ratio(36, 100),
        notch: ratio(132, 10_000),
        notch_depth: ratio(6, 1000),
        arm: ratio(14, 1000),
        cut,
        friction: ratio(1, 10),
        ..block(ratio(1, 10))
    })
}

/// Each drop's slowest frame, sorted, and the frames at rest.
struct Times {
    slowest: Vec<f64>,
    rest: Vec<f64>,
}

impl Times {
    fn show(mut self, what: &str) {
        self.slowest.sort_by(f64::total_cmp);
        self.rest.sort_by(f64::total_cmp);
        let n = self.slowest.len();
        println!(
            "{what}: {n} drops | slowest frame of a drop: median {:.3} ms, p95 {:.3} ms, most \
             {:.3} ms | {} frames at rest: median {:.4} ms",
            self.slowest[n / 2],
            self.slowest[n * 95 / 100],
            self.slowest[n - 1],
            self.rest.len(),
            self.rest.get(self.rest.len() / 2).unwrap_or(&f64::NAN),
        );
    }
}

/// The same drops with the block as a resident and its ball in a world that holds nothing else.
fn in_a_world(substeps: i64) {
    let ratio = Fix128::from_ratio;
    let g = ratio(981, 100);
    let mut times = Times {
        slowest: Vec::new(),
        rest: Vec::new(),
    };
    // milliseconds, friction, throw and frame: whether a slow frame comes back in another run
    let mut dearest = Vec::new();
    for friction in 0..5 {
        for throw in 0..15 {
            let config = block(ratio(200 + 15 * friction, 1000));
            let arms = on_a_ball(&config);
            let mut world = PhysicsWorld::new(PhysicsConfig {
                substeps: usize::try_from(substeps).expect("a few"),
                gravity: Vec3Fix::new(Fix128::ZERO, -g, Fix128::ZERO),
                ..PhysicsConfig::default()
            });
            let speed = ratio(1400 + 40 * throw, 1000);
            let down = arms.first_touch() - speed * speed / g.double();
            let place = Vec3Fix::new(Fix128::ZERO, -down, Fix128::ZERO);
            let ball = RigidBody::new_dynamic(place, arms.mass());
            let index = world.add_body_with_radius(ball, arms.radius());
            let id = world.body_stable_id(index).expect("an id");
            let mut resident =
                SplitBlockParticipant::new(&config, Vec3Fix::ZERO).expect("within limits");
            resident
                .add_ball(id, arms.mass(), arms.radius(), place)
                .expect("within limits");
            world.add_participant_typed(resident).expect("register");
            let mut most = 0.0_f64;
            for frame in 0..90 {
                let held = world
                    .with_participant_mut::<SplitBlockParticipant, _>(0, |b| {
                        b.ball().is_some_and(|b| b.at == SplitPlace::Held)
                    })
                    .expect("the block");
                let start = now();
                world.step(ratio(1, 60)).expect("a step that is taken");
                let took = ms(start);
                if held {
                    times.rest.push(took);
                } else {
                    most = most.max(took);
                    dearest.push((took, friction, throw, frame));
                }
            }
            times.slowest.push(most);
        }
    }
    times.show(&format!("{substeps} substeps, in a world"));
    dearest.sort_by(|a, b| b.0.total_cmp(&a.0));
    dearest.truncate(3);
    println!("  the dearest: ms, friction, throw, frame {dearest:.3?}");
}

/// A block that throws the ball up in every substep at 8 of them: of 2800 random ones in a separate
/// program of the same step it asked for the most places of contact, before ways up were summed
/// coarsely first.
fn thrown_up_every_time() -> SplitArms {
    let ratio = Fix128::from_ratio;
    SplitBlock::new(&SplitBlockConfig {
        arm: ratio(1891, 100_000),
        width: ratio(1505, 100_000),
        height: ratio(4397, 10_000),
        notch: ratio(399, 100_000),
        notch_depth: ratio(3651, 1_000_000),
        cut: ratio(2839, 10_000),
        stiffness: Fix128::from_int(1_413_000_000),
        toughness: ratio(9883, 10),
        ..block(ratio(1181, 100_000))
    })
    .and_then(|block| block.with_ball(ratio(2256, 10_000), ratio(1757, 100_000)))
    .expect("the block is within its limits")
}

/// Blocks that throw the ball up: one met on its face first, with the crack moving from the touch on
/// and with one that rests, and one of a list.
fn thrown_up(substeps: i64) {
    let ratio = Fix128::from_ratio;
    let (above, throw) = (ratio(1, 50), ratio(17, 10));
    for (what, arms, above, throw) in [
        (
            "face first, the crack moves",
            face_first(ratio(11, 100)),
            above,
            throw,
        ),
        (
            "face first, the crack rests",
            face_first(ratio(25, 100)),
            above,
            throw,
        ),
        (
            "up in every substep",
            thrown_up_every_time(),
            ratio(152, 10_000),
            ratio(259, 100),
        ),
    ] {
        let h = ratio(1, 60) / Fix128::from_int(substeps);
        let fall = SplitFall::new(&arms, ratio(981, 100), h).expect("the substep is short enough");
        let mut in_full = 0;
        let mut times = Times {
            slowest: Vec::new(),
            rest: Vec::new(),
        };
        // the same drop 15 times over, as one has a single slowest frame
        for _ in 0..15 {
            let mut ball = fall.start(arms.first_touch() - above, throw);
            let mut most = 0.0_f64;
            for _ in 0..60 {
                let held = ball.at == SplitPlace::Held;
                let start = now();
                for _ in 0..substeps {
                    let said = fall.step(&mut ball, [Fix128::ZERO; 3]);
                    assert!(!said.shut);
                    in_full += said.in_full;
                }
                let took = ms(start);
                if held {
                    times.rest.push(took);
                } else {
                    most = most.max(took);
                }
            }
            times.slowest.push(most);
        }
        times.show(&format!(
            "{substeps} substeps, {what}, {in_full} ends searched in full"
        ));
    }
}

/// The page's block with a ball that others touch: set down in the notch by hand, pushed up in
/// flight, both, and off the middle, which asks for the most places of contact.
fn touched(substeps: i64) {
    let ratio = Fix128::from_ratio;
    let zero = Fix128::ZERO;
    let h = ratio(1, 60) / Fix128::from_int(substeps);
    for (what, by_hand, up, aside) in [
        ("set down by hand", true, zero, zero),
        ("pushed up", false, ratio(3, 2), zero),
        ("set down by hand, pushed up", true, ratio(3, 2), zero),
        ("off the middle", false, zero, ratio(1432, 1_000_000)),
    ] {
        let mut in_full = 0;
        let mut times = Times {
            slowest: Vec::new(),
            rest: Vec::new(),
        };
        for friction in 0..5 {
            let arms = on_a_ball(&block(ratio(200 + 15 * friction, 1000)));
            let fall =
                SplitFall::new(&arms, ratio(981, 100), h).expect("the substep is short enough");
            for deep in 1..=5 {
                let mut ball = if by_hand {
                    fall.put(arms.first_touch() + ratio(deep, 100))
                        .expect("the block bears it")
                } else {
                    fall.start(arms.first_touch() - ratio(deep, 100), ratio(185, 100))
                };
                ball.across = aside;
                let mut most = 0.0_f64;
                for frame in 0..60 {
                    let held = ball.at == SplitPlace::Held;
                    let start = now();
                    for n in 0..substeps {
                        let by = if n == 0 && frame % 10 == 4 { up } else { zero };
                        in_full += fall.step(&mut ball, [-by, zero, zero]).in_full;
                    }
                    let took = ms(start);
                    if held {
                        times.rest.push(took);
                    } else {
                        most = most.max(took);
                    }
                }
                times.slowest.push(most);
            }
        }
        times.show(&format!(
            "{substeps} substeps, {what}, {in_full} ends searched in full"
        ));
    }
}

fn main() {
    let ratio = Fix128::from_ratio;
    let gravity = ratio(981, 100);
    for substeps in [4, 5, 6, 8] {
        let mut slowest = Vec::new();
        let mut rest = Vec::new();
        let mut ends = [0_usize; 2];
        let mut shut = 0;
        for friction in 0..5 {
            for throw in 0..15 {
                let arms = on_a_ball(&block(ratio(200 + 15 * friction, 1000)));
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
                        shut += usize::from(fall.step(&mut ball, [Fix128::ZERO; 3]).shut);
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
        assert_eq!(shut, 0, "friction closed on a way");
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
    for substeps in [4, 5, 6, 8] {
        thrown_up(substeps);
        touched(substeps);
        in_a_world(substeps);
    }
    let arms = on_a_ball(&block(ratio(24, 100)));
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
