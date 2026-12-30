//! Time of one step of a block that takes dents (`dent_block::DentBlockParticipant`) in a world of
//! its own, by the cells under a ball, the number of balls and what the balls do.
//!
//! Every scene is run several times from the same start: the middle time of each step is taken over
//! the rounds, then the mean over the steps and the dearest step are printed. What a ball does
//! decides the cost: one beside the block looks at no cell, a fast one looks at the surface every
//! half radius, one that comes in from beside searches the place where it meets the block, and one
//! that lies, slides or presses joins the cells under it from the highest down.
//!
//! Run: `cargo run --release --example dent_block_step_time`

use alice_physics_core::dent_block::{DentBlockConfig, DentBlockParticipant};
use alice_physics_core::filter::CollisionFilter;
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, RigidBody, Vec3Fix};
use std::time::Instant;

/// World steps of a scene
const STEPS: usize = 40;
/// Times each scene is run
const ROUNDS: usize = 5;
const SUBSTEPS: usize = 4;
/// Radius of every ball (m)
const RADIUS: (i64, i64) = (1, 10);

fn now() -> Instant {
    #[expect(
        clippy::disallowed_methods,
        reason = "timing harness: this program measures wall time; nothing it steps reads the clock"
    )]
    let t = Instant::now();
    t
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Beside the block: no cell under the ball
    Away,
    /// High over the block
    Above,
    /// Over the block at 7 radii a substep, back to its start before every step
    Fast,
    /// In its own dent
    Lying,
    /// Pushed along the surface before every step
    Sliding,
    /// Thrown down into the block before every step
    Pressing,
    /// From beside, falling onto the rim of the block, back to its start before every step
    Rim,
}

struct Scene {
    kind: Kind,
    /// Cells along a side
    side: usize,
    /// Cells in the radius of a ball
    reach: i64,
    balls: usize,
}

fn text(e: impl core::fmt::Debug) -> String {
    format!("{e:?}")
}

impl Scene {
    /// Times (µs) of the steps of one round, and how many cells ended below the start.
    fn round(&self) -> Result<(Vec<f64>, usize), Box<dyn std::error::Error>> {
        let ratio = Fix128::from_ratio;
        let radius = ratio(RADIUS.0, RADIUS.1);
        let cell = radius / Fix128::from_int(self.reach);
        let wide = cell * Fix128::from_int(self.side as i64);
        let config = DentBlockConfig {
            cells: [self.side; 2],
            cell,
            corner: Vec3Fix::ZERO,
            thickness: Fix128::from_int(10),
            hardness: Fix128::from_int(1_000_000),
            stiffness: Fix128::from_int(100_000_000),
            spring_keep: ratio(1, 2),
            friction: ratio(3, 10),
        };
        let mut world = PhysicsWorld::new(PhysicsConfig {
            substeps: SUBSTEPS,
            ..PhysicsConfig::default()
        });
        let index = world
            .add_participant_typed(DentBlockParticipant::new(&config)?)
            .map_err(text)?;
        let half = wide * ratio(1, 2);
        let place = match self.kind {
            Kind::Away => Vec3Fix::new(wide + radius.double(), radius, half),
            Kind::Above => Vec3Fix::new(half, Fix128::from_int(100), half),
            Kind::Fast => Vec3Fix::new(half, radius * ratio(3, 2), half),
            Kind::Rim => Vec3Fix::new(-radius * ratio(6, 5), radius * ratio(11, 10), half),
            Kind::Lying | Kind::Sliding | Kind::Pressing => Vec3Fix::new(half, radius, half),
        };
        // the balls stand in the same place and do not meet each other
        for _ in 0..self.balls {
            let body = world.add_body(RigidBody::new_dynamic(place, Fix128::ONE));
            world.set_body_collision_radius(body, radius);
            world.set_body_filter(body, CollisionFilter::NONE);
            let id = world.body_stable_id(body).ok_or("a body has an id")?;
            world
                .with_participant_mut::<DentBlockParticipant, _>(index, |b| {
                    b.add_ball(id, Fix128::ONE, radius)
                })
                .map_err(text)??;
        }
        let frame = ratio(1, 60);
        if self.kind == Kind::Lying {
            for _ in 0..120 {
                world.step(frame).map_err(text)?;
            }
        }
        let start = world.snapshot_world();
        let mut times = Vec::with_capacity(STEPS);
        for k in 0..STEPS {
            if matches!(self.kind, Kind::Fast | Kind::Rim) {
                world.restore_world(&start).map_err(text)?;
            }
            for body in &mut world.bodies {
                match self.kind {
                    Kind::Away | Kind::Above | Kind::Lying => {}
                    Kind::Fast => body.velocity.x = Fix128::from_int(160),
                    Kind::Sliding => {
                        body.velocity.x = if k % 4 < 2 { ratio(3, 2) } else { -ratio(3, 2) }
                    }
                    Kind::Pressing => body.velocity.y = -Fix128::from_int(2),
                    Kind::Rim => {
                        body.velocity =
                            Vec3Fix::new(Fix128::from_int(20), Fix128::from_int(-1), Fix128::ZERO)
                    }
                }
            }
            let begin = now();
            world.step(frame).map_err(text)?;
            times.push((now() - begin).as_secs_f64() * 1e6);
        }
        let pressed = world
            .with_participant_mut::<DentBlockParticipant, _>(index, |b| {
                b.heights().iter().filter(|h| h.is_negative()).count()
            })
            .map_err(text)?;
        Ok((times, pressed))
    }

    fn measure(&self) -> Result<(), Box<dyn std::error::Error>> {
        let mut rounds = Vec::with_capacity(ROUNDS);
        let mut pressed = 0;
        for _ in 0..ROUNDS {
            let (times, count) = self.round()?;
            rounds.push(times);
            pressed = count;
        }
        let as_meant = match self.kind {
            Kind::Away | Kind::Above | Kind::Fast => pressed == 0,
            Kind::Lying | Kind::Sliding | Kind::Pressing | Kind::Rim => pressed > 0,
        };
        if !as_meant {
            return Err(format!("{pressed} cells are pressed").into());
        }
        let steps: Vec<f64> = (0..STEPS)
            .map(|k| {
                let mut same: Vec<f64> = rounds.iter().map(|r| r[k]).collect();
                same.sort_by(f64::total_cmp);
                same[ROUNDS / 2]
            })
            .collect();
        let mean = steps.iter().sum::<f64>() / STEPS as f64;
        let dearest = steps.iter().copied().fold(0.0, f64::max);
        println!(
            "DENT|{:?}|side={}|reach={}|balls={}|substeps={SUBSTEPS}|pressed={pressed}|mean={mean:.2}|dearest={dearest:.2}",
            self.kind, self.side, self.reach, self.balls
        );
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let kinds = [
        Kind::Away,
        Kind::Above,
        Kind::Fast,
        Kind::Lying,
        Kind::Sliding,
        Kind::Pressing,
        Kind::Rim,
    ];
    let mut refused = 0;
    for (side, reach, balls) in [
        (16, 8, 1),
        (32, 8, 1),
        (32, 16, 1),
        (64, 8, 1),
        (64, 16, 1),
        (64, 32, 1),
        (64, 16, 4),
        (64, 32, 4),
        // not for the fit: they show whether it holds for others
        (48, 12, 2),
        (64, 24, 1),
    ] {
        for kind in kinds {
            let scene = Scene {
                kind,
                side,
                reach,
                balls,
            };
            // a scene that fails is named, and the others are still measured
            if let Err(why) = scene.measure() {
                println!("REFUSED|{kind:?}|{side}|{reach}|{balls}|{why}");
                refused += 1;
            }
        }
    }
    if refused > 0 {
        return Err(format!("{refused} scenes were not measured").into());
    }
    Ok(())
}
