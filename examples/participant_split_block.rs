//! A ball that splits a slit block as a world participant: three throws into three blocks with
//! their friction and how deep each crack runs, a second ball that is let go in a slit by hand, and
//! a step that is refused.
//!
//! A step a split block refuses ends with a fault and has written the world: a caller takes the
//! world back to the snapshot it took before, as the browser entrances do by themselves.
//!
//! Run: `cargo run --release --example participant_split_block`

use alice_physics_core::split_block::{
    SplitArms, SplitBlock, SplitBlockConfig, SplitBlockError, SplitBlockParticipant, SplitFall,
    SPLIT_BLOCK_OBS_DOWN, SPLIT_BLOCK_OBS_TIP, SPLIT_BLOCK_PARTICIPANT_KIND,
};
use alice_physics_core::world_participant::Observed;
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, RigidBody, Vec3Fix};

type Failed = Box<dyn std::error::Error>;

/// A steel ball of 37 mm across.
fn ball() -> (Fix128, Fix128) {
    (
        Fix128::from_ratio(2082, 10_000),
        Fix128::from_ratio(185, 10_000),
    )
}

/// 300 mm high, two arms of 10 mm, an open notch and a slit of 190 mm.
fn block(friction: i64) -> SplitBlockConfig {
    let milli = |n: i64| Fix128::from_ratio(n, 1000);
    SplitBlockConfig {
        arm: milli(10),
        width: milli(5),
        height: milli(300),
        notch: Fix128::from_ratio(8325, 1_000_000),
        notch_depth: milli(15),
        cut: milli(190),
        stiffness: Fix128::from_int(1_820_000_000),
        toughness: Fix128::from_int(380),
        density: Fix128::from_int(1190),
        strength: Fix128::from_int(160_000_000),
        friction: Fix128::from_ratio(friction, 100),
    }
}

/// A body of the ball's size at `place`.
fn drop_ball(world: &mut PhysicsWorld, place: Vec3Fix) -> usize {
    let (mass, radius) = ball();
    world.add_body_with_radius(RigidBody::new_dynamic(place, mass), radius)
}

/// Put body `body` on the list of block `block`.
fn list(world: &mut PhysicsWorld, block: usize, body: usize) -> Result<(), Failed> {
    let id = world.body_stable_id(body).ok_or("no such body")?;
    let place = world.bodies[body].position;
    let (mass, radius) = ball();
    world
        .with_participant_mut::<SplitBlockParticipant, _>(block, |b| {
            b.add_ball(id, mass, radius, place)
        })
        .map_err(|e| format!("{e:?}"))?
        .map_err(|why| format!("not taken: {why}").into())
}

/// Print what it takes to move a ball that touches with its centre `down` under the top, and what the
/// rest of the block is worth where it falls apart.
fn push(arms: &SplitArms, down: Fix128, tip: Fix128) {
    let Some(at) = arms.touch(down, tip) else {
        println!("    the ball touches nothing");
        return;
    };
    let newton = |v: Option<Fix128>| v.map_or("none".into(), |v| format!("{:.2} N", v.to_f64()));
    println!(
        "    jammed at the first touch: {}; down it takes {}, rubbing takes {}; the arms push up with {:.2} N, rubbing takes {:.2} N of a way up",
        arms.jams(),
        newton(arms.down(&at)),
        newton(arms.rubbed_down(&at)),
        arms.up(&at).to_f64(),
        arms.rubbed_up(&at).to_f64()
    );
    if let Some(rest) = arms.falls_apart(&at) {
        println!(
            "    it falls apart: the rest takes {:.1} mJ, {:.1} mJ swing free",
            rest.split.to_f64() * 1e3,
            rest.lost.to_f64() * 1e3
        );
    }
}

/// Print how block `index` and its ball stand.
fn tell(world: &mut PhysicsWorld, index: usize) -> Result<(), Failed> {
    world
        .with_participant_mut::<SplitBlockParticipant, _>(index, |b| {
            let milli = |v: Fix128| v.to_f64() * 1e3;
            let books = b.ledger();
            println!(
                "  friction {:.2}, upper face at {:.2} m: crack at {:.1} mm, splitting {:.1} mJ, rubbed {:.1} mJ, lost {:.1} mJ, from others {:.1} mJ, in the arms {:.1} mJ",
                b.block().config().friction.to_f64(),
                b.top().y.to_f64(),
                milli(b.tip()),
                milli(books.split),
                milli(books.rubbed),
                milli(books.lost),
                milli(books.others),
                milli(b.held_energy()),
            );
            if let Some(ball) = b.ball() {
                let marks = b.outside().map_or("the law's", |why| why.word());
                println!(
                    "    the ball is {} at {:.1} mm, its end is {marks}, held against arms with mass: {}",
                    ball.at.word(),
                    milli(ball.down),
                    b.compared()
                );
            }
            if let (Some(arms), Some(ball)) = (b.arms(), b.ball()) {
                push(arms, ball.down, b.tip());
            }
            println!(
                "    long searches: {} for the end of a way up, {} for a contact",
                b.searched_in_full(),
                b.searched_by_halving()
            );
            if let Some(bend) = b.bend() {
                println!(
                    "    it touches {:.1} mm deep, arms of {:.1} mm stand {:.2} and {:.2} mm out",
                    milli(bend.depth),
                    milli(bend.length),
                    milli(bend.left),
                    milli(bend.right)
                );
            }
        })
        .map_err(|e| format!("no block there: {e:?}").into())
}

fn main() -> Result<(), Failed> {
    // a slit that ends too near the lower end
    let deep = SplitBlockConfig {
        cut: Fix128::from_ratio(29, 100),
        ..block(24)
    };
    match SplitBlock::new(&deep) {
        Err(why @ SplitBlockError::Through) => {
            println!("no block ({}): {why}", why.word().unwrap_or("range"));
        }
        other => return Err(format!("that block should be refused: {other:?}").into()),
    }
    let (mass, radius) = ball();
    let arms = SplitBlock::new(&block(24))?.with_ball(mass, radius)?;
    println!(
        "the ball touches with its centre {:.1} mm over the block, at most {:.2} m/s fast; a hand lets go down to {:.1} mm",
        -arms.first_touch().to_f64() * 1e3,
        arms.fastest(block(24).cut).to_f64(),
        arms.deepest_by_hand().to_f64() * 1e3
    );
    // the law by itself, without a world: a ball a hand lets go in a fresh block
    let law = SplitFall::new(
        &arms,
        Fix128::from_ratio(981, 100),
        Fix128::from_ratio(1, 480),
    )?;
    let let_go = law
        .put(Fix128::from_ratio(3, 100))
        .ok_or("30 mm is too deep for a hand")?;
    println!(
        "let go 30 mm deep in a fresh block: the crack runs to {:.1} mm, the hand pays {:.1} mJ",
        let_go.tip.to_f64() * 1e3,
        let_go.others.to_f64() * 1e3
    );

    let mut world = PhysicsWorld::new(PhysicsConfig {
        gravity: Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(-981, 100), Fix128::ZERO),
        ..PhysicsConfig::default()
    });
    let top = Fix128::from_int(2);
    for (n, (friction, speed)) in [(26, 14), (24, 17), (20, 20)].into_iter().enumerate() {
        let x = Fix128::from_int(n as i64);
        let at = |down: Fix128| Vec3Fix::new(x, top - down, Fix128::ZERO);
        let resident = SplitBlockParticipant::new(&block(friction), at(Fix128::ZERO))?;
        let index = world
            .add_participant_typed(resident)
            .map_err(|e| format!("register: {e:?}"))?;
        // as high as a fall to this speed needs
        let speed = Fix128::from_ratio(speed, 10);
        let fall = speed * speed / Fix128::from_ratio(1962, 100);
        let body = drop_ball(&mut world, at(arms.first_touch() - fall));
        list(&mut world, index, body)?;
    }
    let frame = Fix128::from_ratio(1, 60);
    for _ in 0..90 {
        world.step(frame).map_err(|e| format!("step: {e:?}"))?;
    }
    println!("thrown with 1.4, 1.7 and 2.0 m/s:");
    for index in 0..3 {
        tell(&mut world, index)?;
    }

    // the first ball leaves the list, and another is let go in the open slit
    let first = world.body_stable_id(0).ok_or("no ball")?;
    let gone = world
        .with_participant_mut::<SplitBlockParticipant, _>(0, |b| b.remove_ball(first))
        .map_err(|e| format!("{e:?}"))?;
    println!("the first ball is off the list: {gone}");
    world.bodies[0].position.z = Fix128::from_int(5);
    let second = drop_ball(
        &mut world,
        Vec3Fix::new(Fix128::ZERO, top - Fix128::from_ratio(3, 100), Fix128::ZERO),
    );
    list(&mut world, 0, second)?;
    for _ in 0..30 {
        world.step(frame).map_err(|e| format!("step: {e:?}"))?;
    }
    println!("a ball let go 30 mm deep by hand:");
    tell(&mut world, 0)?;

    if let Some(Observed::Exact(sink)) = world.observe_participant(0) {
        for (channel, name) in [
            (SPLIT_BLOCK_OBS_TIP, "crack"),
            (SPLIT_BLOCK_OBS_DOWN, "ball"),
        ] {
            if let Some((_, value)) = sink.values().iter().find(|(c, _)| *c == channel) {
                println!("observed: {name} {:.8} m deep", value.to_f64());
            }
        }
    }
    let blocks = world
        .participant_kinds()
        .into_iter()
        .filter(|k| *k == SPLIT_BLOCK_PARTICIPANT_KIND)
        .count();
    println!("{blocks} blocks in the world");

    // a step too long for the blocks
    let before = world.snapshot_world();
    if world.step(Fix128::from_ratio(1, 10)).is_ok() {
        return Err("a step of 0.1 s should be refused".into());
    }
    world.clear_fault();
    let why = (0..3).find_map(|index| {
        world
            .with_participant_mut::<SplitBlockParticipant, _>(index, |b| b.last_refusal().copied())
            .ok()
            .flatten()
    });
    let why = why.ok_or("no block says why")?;
    println!("refused ({}): {}", why.reason.word(), why.reason);
    world
        .restore_world(&before)
        .map_err(|e| format!("restore: {e:?}"))?;
    world.step(frame).map_err(|e| format!("step: {e:?}"))?;
    Ok(())
}
