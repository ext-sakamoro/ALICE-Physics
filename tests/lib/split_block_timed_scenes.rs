//! The frames whose time is measured and whose looks are counted: one list for the timing example,
//! which can't see the looks, and for the library's test, which counts them and measures no time. A
//! frame has the same name, and its ball the same state, in both.

use super::{
    Fix128, PhysicsConfig, PhysicsWorld, RigidBody, SplitArms, SplitBall, SplitBlock,
    SplitBlockConfig, SplitBlockParticipant, SplitFall, SplitPlace, Vec3Fix,
};

/// A frame's name, and whether its ball is at rest when it begins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frame {
    /// What the ball does.
    pub group: &'static str,
    /// Substeps of the frame.
    pub substeps: i64,
    /// The drop: its friction, and its throw or its height.
    pub drop: (i64, i64),
    /// The frame of the drop.
    pub frame: u32,
    /// Held by friction as the frame begins.
    pub held: bool,
}

/// Who watches the frames: by the clock, or by the count of looks.
pub trait Watch {
    /// Does the work of one frame.
    fn step(&mut self, work: &mut dyn FnMut());
    /// Is told which frame it was and what came of it.
    fn after(&mut self, frame: Frame, state: u64);
}

fn ratio(above: i64, below: i64) -> Fix128 {
    Fix128::from_ratio(above, below)
}

fn gravity() -> Fix128 {
    ratio(981, 100)
}

/// Arms of 10 mm and a cut of 190 mm.
pub fn block(friction: Fix128) -> SplitBlockConfig {
    SplitBlockConfig {
        arm: ratio(1, 100),
        width: ratio(5, 1000),
        height: ratio(3, 10),
        notch: ratio(8325, 1_000_000),
        notch_depth: ratio(15, 1000),
        cut: ratio(19, 100),
        stiffness: Fix128::from_int(1_820_000_000),
        toughness: Fix128::from_int(380),
        density: Fix128::from_int(1190),
        strength: Fix128::from_int(160_000_000),
        friction,
    }
}

/// The arms of a block on a steel ball of 18.5 mm.
pub fn on_a_ball(config: &SplitBlockConfig) -> SplitArms {
    SplitBlock::new(config)
        .and_then(|block| block.with_ball(ratio(2082, 10_000), ratio(185, 10_000)))
        .expect("the block is within its limits")
}

/// The block whose notch the ball meets on its face before the corner.
fn face_first(cut: Fix128) -> SplitArms {
    on_a_ball(&SplitBlockConfig {
        height: ratio(36, 100),
        notch: ratio(132, 10_000),
        notch_depth: ratio(6, 1000),
        arm: ratio(14, 1000),
        cut,
        ..block(ratio(1, 10))
    })
}

/// A block that throws the ball up in every substep at 8 of them: of 2800 random ones in a separate
/// program of the same step it asked for the most places of contact, before ways up were summed
/// coarsely first.
fn thrown_up_every_time() -> SplitArms {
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

/// Every bit of a state in one number.
fn bits(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |all, &byte| {
        (all ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// One drop, frame after frame, pushed up by `up` in one substep of every tenth frame.
fn a_drop(
    watch: &mut dyn Watch,
    (group, substeps, drop, frames): (&'static str, i64, (i64, i64), u32),
    fall: &SplitFall,
    mut ball: SplitBall,
    up: Fix128,
) {
    let zero = Fix128::ZERO;
    for frame in 0..frames {
        let held = ball.at == SplitPlace::Held;
        watch.step(&mut || {
            for n in 0..substeps {
                let by = if n == 0 && frame % 10 == 4 { up } else { zero };
                let said = fall.step(&mut ball, [-by, zero, zero]);
                assert!(!said.shut, "friction closed on a way");
            }
        });
        let name = Frame {
            group,
            substeps,
            drop,
            frame,
            held,
        };
        watch.after(name, bits(format!("{ball:?}").as_bytes()));
    }
}

/// Let go at rest, so high that it touches with the speed of `throw`.
fn start(arms: &SplitArms, throw: i64) -> Fix128 {
    let speed = ratio(1400 + 40 * throw, 1000);
    arms.first_touch() - speed * speed / gravity().double()
}

/// The ball thrown, over frictions and throws: by the step alone.
fn thrown(watch: &mut dyn Watch, substeps: i64, h: Fix128) {
    for friction in 0..5 {
        let arms = on_a_ball(&block(ratio(200 + 15 * friction, 1000)));
        let fall = SplitFall::new(&arms, gravity(), h).expect("the substep is short enough");
        for throw in 0..15 {
            let ball = fall.start(start(&arms, throw), Fix128::ZERO);
            let what = ("thrown", substeps, (friction, throw), 90);
            a_drop(watch, what, &fall, ball, Fix128::ZERO);
        }
    }
}

/// Blocks that throw the ball up: one met on its face first, with the crack moving from the touch on
/// and with one that rests, and one of a list.
fn thrown_up(watch: &mut dyn Watch, substeps: i64, h: Fix128) {
    let (above, throw) = (ratio(1, 50), ratio(17, 10));
    let moves = face_first(ratio(11, 100));
    let rests = face_first(ratio(25, 100));
    for (group, arms, above, throw) in [
        ("face first, the crack moves", moves, above, throw),
        ("face first, the crack rests", rests, above, throw),
        (
            "up in every substep",
            thrown_up_every_time(),
            ratio(152, 10_000),
            ratio(259, 100),
        ),
    ] {
        let fall = SplitFall::new(&arms, gravity(), h).expect("the substep is short enough");
        let ball = fall.start(arms.first_touch() - above, throw);
        a_drop(
            watch,
            (group, substeps, (0, 0), 60),
            &fall,
            ball,
            Fix128::ZERO,
        );
    }
}

/// A ball that others touch: set down in the notch by hand, pushed up in flight, both, and off the
/// middle, which asks for the most places of contact.
fn touched(watch: &mut dyn Watch, substeps: i64, h: Fix128) {
    let zero = Fix128::ZERO;
    for (group, by_hand, up, aside) in [
        ("set down by hand", true, zero, zero),
        ("pushed up", false, ratio(3, 2), zero),
        ("set down by hand, pushed up", true, ratio(3, 2), zero),
        ("off the middle", false, zero, ratio(1432, 1_000_000)),
    ] {
        for friction in 0..5 {
            let arms = on_a_ball(&block(ratio(200 + 15 * friction, 1000)));
            let fall = SplitFall::new(&arms, gravity(), h).expect("the substep is short enough");
            for deep in 1..=5 {
                let mut ball = if by_hand {
                    fall.put(arms.first_touch() + ratio(deep, 100))
                        .expect("the block bears it")
                } else {
                    fall.start(arms.first_touch() - ratio(deep, 100), ratio(185, 100))
                };
                ball.across = aside;
                a_drop(
                    watch,
                    (group, substeps, (friction, deep), 60),
                    &fall,
                    ball,
                    up,
                );
            }
        }
    }
}

/// The ball thrown, with the block as a resident and the ball in a world that holds nothing else.
fn in_a_world(watch: &mut dyn Watch, substeps: i64) {
    for friction in 0..5 {
        let config = block(ratio(200 + 15 * friction, 1000));
        let arms = on_a_ball(&config);
        for throw in 0..15 {
            let mut world = PhysicsWorld::new(PhysicsConfig {
                substeps: usize::try_from(substeps).expect("a few"),
                gravity: Vec3Fix::new(Fix128::ZERO, -gravity(), Fix128::ZERO),
                ..PhysicsConfig::default()
            });
            let place = Vec3Fix::new(Fix128::ZERO, -start(&arms, throw), Fix128::ZERO);
            let ball = RigidBody::new_dynamic(place, arms.mass());
            let index = world.add_body_with_radius(ball, arms.radius());
            let id = world.body_stable_id(index).expect("an id");
            let mut resident =
                SplitBlockParticipant::new(&config, Vec3Fix::ZERO).expect("within limits");
            resident
                .add_ball(id, arms.mass(), arms.radius(), place)
                .expect("within limits");
            world.add_participant_typed(resident).expect("register");
            for frame in 0..90 {
                let held = world
                    .with_participant_mut::<SplitBlockParticipant, _>(0, |b| {
                        b.ball().is_some_and(|b| b.at == SplitPlace::Held)
                    })
                    .expect("the block");
                watch.step(&mut || world.step(ratio(1, 60)).expect("a step that is taken"));
                let name = Frame {
                    group: "in a world",
                    substeps,
                    drop: (friction, throw),
                    frame,
                    held,
                };
                watch.after(name, bits(&world.state_digest()));
            }
        }
    }
}

/// The whole list once, at 4, 5, 6 and 8 substeps.
pub fn every_frame(watch: &mut dyn Watch) {
    for substeps in [4, 5, 6, 8] {
        let h = ratio(1, 60) / Fix128::from_int(substeps);
        thrown(watch, substeps, h);
        thrown_up(watch, substeps, h);
        touched(watch, substeps, h);
        in_a_world(watch, substeps);
    }
}
