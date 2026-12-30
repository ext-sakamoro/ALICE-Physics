//! A land as a world participant: an almost flat square rises out of the sea, and its rivers cut
//! valleys into it from the coast inwards. A hand then digs a hole, which fills to a lake and
//! drains again as its outlet wears.
//!
//! The land keeps its own clock, in years: a frame of any length takes the whole steps that fit
//! into it and carries the rest over to the next frame.
//!
//! Run: `cargo run --release --example participant_river_land`

use alice_physics_core::river_land::{
    LandChangeError, RiverLandConfig, RiverLandError, RiverLandParticipant, RIVER_LAND_MAX_CELLS,
    RIVER_LAND_MAX_HEIGHT, RIVER_LAND_MAX_PACE, RIVER_LAND_MAX_SIDE, RIVER_LAND_MAX_STEPS,
    RIVER_LAND_MAX_TOTAL, RIVER_LAND_MIN_CELLS, RIVER_LAND_OBS_OWED, RIVER_LAND_OBS_STEPS,
    RIVER_LAND_OBS_TOP, RIVER_LAND_PARTICIPANT_KIND,
};
use alice_physics_core::world_participant::Observed;
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld};

const SIDE: usize = 40;

/// Bumps of up to a metre, the same on every machine: without them the water would lean towards
/// low cell numbers.
fn bumps() -> Vec<Fix128> {
    let mut n: i64 = 1;
    (0..SIDE * SIDE)
        .map(|_| {
            n = n * 48_271 % 2_147_483_647;
            Fix128::from_ratio(n % 1000, 1000)
        })
        .collect()
}

fn config(open: [bool; 4]) -> RiverLandConfig {
    RiverLandConfig {
        cells: [SIDE; 2],
        cell: Fix128::from_int(100),
        erodibility: Fix128::from_ratio(7, 10_000),
        area_exponent: Fix128::from_ratio(4, 10),
        creep: Fix128::from_ratio(1, 100),
        uplift: Fix128::from_ratio(1, 1000),
        years_per_step: Fix128::from_int(1000),
        pace: Fix128::from_int(20_000),
        open,
        sea: Fix128::ZERO,
        heights: bumps(),
    }
}

/// Rows of the map: the sea `~`, a lake `o`, a river `#`, else the height in tenths of the top.
fn map(land: &RiverLandParticipant) {
    let [nx, _] = land.cells();
    let top = land.heights().iter().copied().max().unwrap_or(Fix128::ONE);
    let rows = land
        .heights()
        .chunks(nx)
        .zip(land.water_levels().chunks(nx))
        .zip(land.areas().chunks(nx));
    for ((heights, levels), areas) in rows.step_by(2) {
        let row: String = heights
            .iter()
            .zip(levels)
            .zip(areas)
            .map(|((z, level), area)| {
                if *z < land.sea() {
                    '~'
                } else if level > z {
                    'o'
                } else if *area >= 40 {
                    '#'
                } else {
                    let tenth = (*z * Fix128::from_int(9) / top).hi.clamp(0, 9);
                    char::from(b'0' + tenth as u8)
                }
            })
            .collect();
        println!("      {row}");
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "a land has {RIVER_LAND_MIN_CELLS} to {RIVER_LAND_MAX_CELLS} cells, {RIVER_LAND_MAX_SIDE} at most a side, heights within {RIVER_LAND_MAX_HEIGHT} m and a pace of at most {RIVER_LAND_MAX_PACE} years a second; a world step takes at most {RIVER_LAND_MAX_STEPS} steps, and ledgers and clock end at {RIVER_LAND_MAX_TOTAL}"
    );
    match RiverLandParticipant::new(&config([false; 4])) {
        Err(why @ RiverLandError::Shut) => {
            println!("no edge open ({}): {why}", why.word().unwrap_or("number"));
        }
        other => return Err(format!("a shut land should be refused: {other:?}").into()),
    }
    let land = RiverLandParticipant::new(&config([true, true, true, false]))?;
    let mut world = PhysicsWorld::new(PhysicsConfig::default());
    let land = world
        .add_participant_typed(land)
        .map_err(|e| format!("register: {e:?}"))?;

    for second in 1..=16 {
        for _ in 0..60 {
            world
                .step(Fix128::from_ratio(1, 60))
                .map_err(|e| format!("step: {e:?}"))?;
        }
        world
            .with_participant_mut::<RiverLandParticipant, _>(land, |l| {
                let lake = l
                    .heights()
                    .iter()
                    .zip(l.water_levels())
                    .filter(|(z, level)| level > z)
                    .count();
                let top = l.heights().iter().copied().max().unwrap_or(Fix128::ZERO);
                println!(
                    "{second} s: {:.0} years, top {:.1} m, longest river gathers {} cells, {lake} cells under water",
                    l.years().to_f64(),
                    top.to_f64(),
                    l.areas().iter().max().unwrap_or(&0)
                );
                if [2, 10].contains(&second) {
                    map(l);
                }
                if second == 10 {
                    let at = Fix128::from_int(2000);
                    match l.raise(at, at, at, Fix128::from_int(-2 * RIVER_LAND_MAX_HEIGHT)) {
                        Err(why @ LandChangeError::Limit) => {
                            println!("      not dug ({}): {why}", why.word());
                        }
                        other => return other,
                    }
                    return l.raise(at, at, Fix128::from_int(400), Fix128::from_int(-30));
                }
                if second == 14 {
                    l.set_uplift(Fix128::ZERO)?;
                    return l.set_sea(Fix128::from_int(5));
                }
                Ok(())
            })
            .map_err(|e| format!("{e:?}"))??;
    }

    world
        .with_participant_mut::<RiverLandParticipant, _>(land, |l| {
            println!(
                "in metres summed over cells of {} m: {:.0} at the start, {:.0} risen, {:.0} cut by rivers, {:.0} crept over the edges, {:.0} by hand",
                l.cell().to_f64(),
                l.at_start().to_f64(),
                l.from_uplift().to_f64(),
                l.cut_by_rivers().to_f64(),
                l.crept_out().to_f64(),
                l.from_hand().to_f64()
            );
            println!(
                "{} steps of {:.0} years, owed {:.0}, pace {:.0}, uplift now {}, and a frame takes {:?} more",
                l.steps(),
                l.step_length().to_f64(),
                l.owed().to_f64(),
                l.pace().to_f64(),
                l.uplift().to_f64(),
                l.steps_due(Fix128::from_ratio(1, 60))
            );
        })
        .map_err(|e| format!("{e:?}"))?;
    if let Some(Observed::Exact(sink)) = world.observe_participant(land) {
        for (channel, name) in [
            (RIVER_LAND_OBS_STEPS, "steps"),
            (RIVER_LAND_OBS_OWED, "years owed"),
            (RIVER_LAND_OBS_TOP, "top"),
        ] {
            if let Some((_, value)) = sink.values().iter().find(|(c, _)| *c == channel) {
                println!("{name} {:.3}", value.to_f64());
            }
        }
    }
    let lands = world
        .participant_kinds()
        .into_iter()
        .filter(|k| *k == RIVER_LAND_PARTICIPANT_KIND)
        .count();
    println!("{lands} land in the world");
    Ok(())
}
