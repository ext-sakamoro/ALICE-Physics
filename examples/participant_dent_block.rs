//! A steel ball falls on clay, lead and aluminium: the harder the block, the smaller the dent and
//! the higher the rebound. In the clay a second ball is then laid on the first one: up to the
//! weight of the lower ball the block carries it, a heavier one is refused by name.
//!
//! Run: `cargo run --release --example participant_dent_block`

use alice_physics_core::dent_block::{
    dent_block_longest_substep, DentBlockConfig, DentBlockParticipant, DentError,
    DENT_BLOCK_MAX_BALLS, DENT_BLOCK_MAX_LOOKS, DENT_BLOCK_MAX_SIDE, DENT_BLOCK_MIN_REACH,
    DENT_BLOCK_MIN_SIDE, DENT_BLOCK_MIN_SUBSTEPS, DENT_BLOCK_OBS_DEEPEST, DENT_BLOCK_OBS_PRESSED,
    DENT_BLOCK_PARTICIPANT_KIND,
};
use alice_physics_core::world_participant::Observed;
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, RigidBody, Vec3Fix};

type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

const SIDE: usize = 48;

/// A square block of cells of `cell` around the middle of the world, its upper face at 0.
fn block(cell: Fix128, hardness: i64, stiffness: i64) -> DentBlockConfig {
    let corner = cell * Fix128::from_int(-(SIDE as i64) / 2);
    DentBlockConfig {
        cells: [SIDE; 2],
        cell,
        corner: Vec3Fix::new(corner, Fix128::ZERO, corner),
        thickness: Fix128::from_ratio(1, 5),
        hardness: Fix128::from_int(hardness),
        stiffness: Fix128::from_int(stiffness),
        spring_keep: Fix128::from_ratio(4, 5),
        friction: Fix128::from_ratio(3, 10),
    }
}

/// A world with a block, and the block's number in it.
fn world_with(config: &DentBlockConfig) -> Fallible<(PhysicsWorld, usize)> {
    let mut world = PhysicsWorld::new(PhysicsConfig {
        gravity: Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(-981, 100), Fix128::ZERO),
        ..PhysicsConfig::default()
    });
    let block = world
        .add_participant_typed(DentBlockParticipant::new(config)?)
        .map_err(|e| format!("register: {e:?}"))?;
    Ok((world, block))
}

fn look<R>(
    world: &mut PhysicsWorld,
    block: usize,
    f: impl FnOnce(&mut DentBlockParticipant) -> R,
) -> Fallible<R> {
    Ok(world
        .with_participant_mut::<DentBlockParticipant, _>(block, f)
        .map_err(|e| format!("{e:?}"))?)
}

/// A ball of `mass` at the height `y`; the block holds it if it is `listed`.
fn ball(
    world: &mut PhysicsWorld,
    block: usize,
    y: Fix128,
    mass: Fix128,
    listed: bool,
) -> Fallible<usize> {
    let radius = Fix128::from_ratio(1, 20);
    let place = Vec3Fix::new(Fix128::ZERO, y, Fix128::ZERO);
    let body = world.add_body_with_radius(RigidBody::new_dynamic(place, mass), radius);
    let id = world.body_stable_id(body).ok_or("a body has an id")?;
    if listed {
        look(world, block, |b| b.add_ball(id, mass, radius))??;
    }
    Ok(body)
}

fn frames(world: &mut PhysicsWorld, count: usize) -> Fallible<()> {
    for _ in 0..count {
        world
            .step(Fix128::from_ratio(1, 60))
            .map_err(|e| format!("step: {e:?}"))?;
    }
    Ok(())
}

/// The surface along a line through the middle of the block, in tenths of the deepest dent.
fn profile(b: &DentBlockParticipant) -> String {
    let [nx, nz] = b.config().cells;
    let row = &b.heights()[nz / 2 * nx..][..nx];
    let low = row.iter().copied().min().unwrap_or(Fix128::ZERO);
    row.iter()
        .map(|h| {
            if h.is_zero() {
                return '_';
            }
            let tenth = (*h * Fix128::from_int(9) / low).hi.clamp(0, 9);
            char::from(b'0' + tenth as u8)
        })
        .collect()
}

fn main() -> Fallible<()> {
    println!(
        "a block has {DENT_BLOCK_MIN_SIDE} to {DENT_BLOCK_MAX_SIDE} cells a side and holds up to {DENT_BLOCK_MAX_BALLS} balls of at least {DENT_BLOCK_MIN_REACH} cells in radius; with a ball a step has {DENT_BLOCK_MIN_SUBSTEPS} substeps or more of at most {:.6} s, each of at most {DENT_BLOCK_MAX_LOOKS} half radii",
        dent_block_longest_substep().to_f64()
    );
    match DentBlockParticipant::new(&block(Fix128::ZERO, 100_000, 10_000_000)) {
        Err(why @ DentError::Cell) => println!("cells without a width: {why} ({})", why.word()),
        other => return Err(format!("such a block should be refused: {other:?}").into()),
    }

    println!("a steel ball of 4 kg and 5 cm falls by half a metre");
    for (name, tenth_mm, hardness, stiffness) in [
        ("clay", 40, 200_000, 20_000_000),
        ("lead", 8, 50_000_000, 16_000_000_000),
        ("aluminium", 5, 300_000_000, 70_000_000_000),
    ] {
        let config = block(Fix128::from_ratio(tenth_mm, 10_000), hardness, stiffness);
        let (mut world, index) = world_with(&config)?;
        let start = Fix128::from_ratio(55, 100);
        let body = ball(&mut world, index, start, Fix128::from_int(4), true)?;
        let mut hit = None;
        for _ in 0..120 {
            frames(&mut world, 1)?;
            hit = look(&mut world, index, |b| b.last_hit().copied())?;
            if hit.is_some() {
                break;
            }
        }
        let hit = hit.ok_or("no hit in 2 s")?;
        let up = world.bodies[body].velocity.y.to_f64();
        let line = look(&mut world, index, |b| profile(b))?;
        println!(
            "  {name:9} dent {:7.3} mm deep, {:3} cells in contact{}, off at {up:.2} m/s  {line}",
            hit.depth.to_f64() * 1000.0,
            hit.cells,
            if hit.is_coarse() { " (coarse)" } else { "" }
        );
    }

    let config = block(Fix128::from_ratio(1, 250), 200_000, 20_000_000);
    let (mut world, index) = world_with(&config)?;
    let first = ball(
        &mut world,
        index,
        Fix128::from_ratio(3, 10),
        Fix128::ONE,
        true,
    )?;
    let id = world.body_stable_id(first).ok_or("a body has an id")?;
    frames(&mut world, 240)?;
    for mass in [1, 3] {
        let y = world.bodies[first].position.y + Fix128::from_ratio(1, 10);
        let upper = ball(&mut world, index, y, Fix128::from_int(mass), false)?;
        let mut refused = None;
        for frame in 0..240 {
            let before = world.snapshot_world();
            if world.step(Fix128::from_ratio(1, 60)).is_err() {
                refused = Some(frame);
                let why = look(&mut world, index, |b| b.last_refusal().copied())?;
                let why = why.ok_or("the block names its reason")?;
                println!(
                    "{mass} kg on it: refused at step {frame}: {}",
                    why.reason.word()
                );
                assert_eq!(why.ball, id);
                // the step is taken back
                world
                    .restore_world(&before)
                    .map_err(|e| format!("restore: {e:?}"))?;
                break;
            }
        }
        if refused.is_none() {
            println!("{mass} kg on it: carried");
        }
        world.remove_body(upper);
        frames(&mut world, 1)?;
    }

    look(&mut world, index, |b| {
        let l = b.ledger();
        println!(
            "pressed into dents {:.3} J, lost in the block {:.3}, rubbed away {:.3}, into spin {:.3}, from other contacts {:.3}; the {} ball now has {:.3}, and the ground took {:.2} N s",
            l.pressed.to_f64(),
            l.lost.to_f64(),
            l.rubbed.to_f64(),
            l.spun.to_f64(),
            l.others.to_f64(),
            b.balls().count(),
            b.balls_energy().to_f64(),
            l.push.y.to_f64()
        );
        println!("taken off the list: {}", b.remove_ball(id));
    })?;
    if let Some(Observed::Exact(sink)) = world.observe_participant(index) {
        for (channel, name) in [
            (DENT_BLOCK_OBS_PRESSED, "pressed (J)"),
            (DENT_BLOCK_OBS_DEEPEST, "deepest (m)"),
        ] {
            if let Some((_, value)) = sink.values().iter().find(|(c, _)| *c == channel) {
                println!("{name} {:.4}", value.to_f64());
            }
        }
    }
    let blocks = world
        .participant_kinds()
        .into_iter()
        .filter(|k| *k == DENT_BLOCK_PARTICIPANT_KIND)
        .count();
    println!("{blocks} block in the world");
    Ok(())
}
