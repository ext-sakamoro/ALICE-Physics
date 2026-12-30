//! Oracles for `dent_block::DentBlockParticipant`, a block that balls press lasting dents into, as
//! a resident of the world. Every step is made by `PhysicsWorld::step`; what is expected is written
//! here from the formulas of a ball and a flat face, or read from the bodies of the world.
//!
//! | what | expected from |
//! |---|---|
//! | depth of a dropped and of a laid ball | root of `H V + W = m g (fall + depth)` with `H A ≥ m g`, `V` and `A` of a cap |
//! | rebound | the share kept of `W(A)` over the bottom of the dent |
//! | swing in a cup | `2 π √((R − r) / g)`, times `√(7/5)` when rolling |
//! | slide into rolling | `5/7` of the speed |
//! | a ball on a ball | the depth that carries both, and that of one ball with both masses |
//! | energy, spin, momentum, volume | positions, speeds and heights, summed here |
//! | beside, from the side, restored | the same bits as a world without the block, or not halted |
//!
//! # What the grid may do
//!
//! The middles of square cells of side `c` within a circle of radius `a` stand for an area between
//! `π (a − c/√2)²` and `π (a + c/√2)²`: half a diagonal of a cell each way. Everything that follows
//! from the area is expected between the two answers of these areas. The cell next to the middle is
//! at most `c/√2` away, where a ball of radius `R` reaches `c² / (4 R)` less deep; twice that covers
//! the next order and the parabola between the cells (`rim`).
#![cfg(feature = "std")]
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: f64 closed forms of a ball in a flat block"
)]

use alice_physics_core::dent_block::{
    dent_block_longest_substep, DentBlockConfig, DentBlockParticipant, DentError, DentHit,
    DentReason, DentRefusal, DENT_BLOCK_MAX_BALLS, DENT_BLOCK_OBS_DEEPEST, DENT_BLOCK_OBS_PRESSED,
    DENT_BLOCK_PARTICIPANT_KIND,
};
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::world_participant::{Observed, Participant, StateError};
use alice_physics_core::{PhysicsConfig, PhysicsWorld, RigidBody};
use std::f64::consts::PI;

const G: f64 = 9.81;
/// A 2⁻³⁰ part past a limit: far more than the rounding of a decimal number.
const BEYOND: f64 = 1.0 + 1.0 / 1_073_741_824.0;
/// Sums of some thousand products, each off by a few 2⁻⁶⁴, read as `f64`.
const ROUNDING: f64 = 1e-11;

fn fix(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

fn int(x: i64) -> Fix128 {
    Fix128::from_int(x)
}

fn at(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(fix(x), fix(y), fix(z))
}

fn block(cell: f64, hardness: f64, stiffness: f64) -> DentBlockConfig {
    DentBlockConfig {
        cells: [64, 64],
        cell: fix(cell),
        corner: at(-32.0 * cell, 0.0, -32.0 * cell),
        thickness: fix(0.3),
        hardness: fix(hardness),
        stiffness: fix(stiffness),
        spring_keep: fix(0.8),
        friction: Fix128::ZERO,
    }
}

/// Soft enough that a ball of 1 kg sinks by a third of its radius.
fn clay(cell: f64) -> DentBlockConfig {
    block(cell, 1e5, 1e7)
}

/// A metal: dents of a fraction of a millimetre.
fn metal(cell: f64) -> DentBlockConfig {
    block(cell, 3e8, 7e10)
}

struct Scene {
    world: PhysicsWorld,
    dt: Fix128,
}

impl Scene {
    /// Steps of 1/60 s.
    fn new(config: &DentBlockConfig, substeps: usize) -> Self {
        let mut world = empty(substeps);
        let block = DentBlockParticipant::new(config).expect("a block within its limits");
        world.add_participant_typed(block).expect("register");
        Self {
            world,
            dt: Fix128::from_ratio(1, 60),
        }
    }

    fn with<R>(&mut self, look: impl FnOnce(&mut DentBlockParticipant) -> R) -> R {
        self.world
            .with_participant_mut::<DentBlockParticipant, _>(0, look)
            .expect("the block")
    }

    fn id(&self, body: usize) -> u64 {
        self.world.body_stable_id(body).expect("an id")
    }

    /// A ball the block knows.
    fn ball(&mut self, place: Vec3Fix, mass: f64, radius: f64) -> usize {
        let body = stranger(&mut self.world, place, mass, radius);
        let id = self.id(body);
        self.with(|b| b.add_ball(id, fix(mass), fix(radius)))
            .expect("a ball within its limits");
        body
    }

    fn step(&mut self) {
        let done = self.world.step(self.dt);
        if done.is_err() {
            let why = self.why();
            panic!("refused: {done:?} {why:?}");
        }
    }

    fn seconds(&mut self, seconds: f64) {
        for _ in 0..(seconds * 60.0).round() as usize {
            self.step();
        }
    }

    /// Why the block stopped the world. The world lets nobody at a resident while a fault is noted.
    fn why(&mut self) -> Option<DentRefusal> {
        assert!(self.world.fault().is_some(), "the world is not stopped");
        self.world.clear_fault();
        self.with(|b| b.last_refusal().copied())
    }

    /// A step that is taken back when it is refused: the reason and the ball.
    fn try_step(&mut self) -> Option<(DentReason, u64)> {
        let before = self.world.snapshot_world();
        if self.world.step(self.dt).is_ok() {
            assert!(self.with(|b| b.last_refusal().is_none()));
            return None;
        }
        let why = self.why().expect("the block names its reason");
        self.world.restore_world(&before).expect("its own snapshot");
        assert!(
            self.world.snapshot_world() == before,
            "not the world before the step"
        );
        Some((why.reason, why.ball))
    }

    /// The first refusal within so many seconds.
    fn refusal_within(&mut self, seconds: f64) -> Option<(DentReason, u64)> {
        (0..(seconds * 60.0).round() as usize).find_map(|_| self.try_step())
    }

    fn heights(&mut self) -> Vec<Fix128> {
        self.with(|b| b.heights().to_vec())
    }

    fn deepest(&mut self) -> f64 {
        -self
            .heights()
            .iter()
            .min()
            .expect("there are cells")
            .to_f64()
    }

    fn until_hit(&mut self) -> DentHit {
        for _ in 0..600 {
            self.step();
            if let Some(hit) = self.with(|b| b.last_hit().copied()) {
                return hit;
            }
        }
        panic!("no hit in 10 s");
    }

    fn h(&self) -> f64 {
        self.dt.to_f64() / self.world.config.substeps as f64
    }

    /// Energy of a body in the form its fall keeps: a substep takes `g h` from the speed first and
    /// moves with what is left, so `v²/2 + g y − g h v/2` stays.
    fn energy(&self, body: usize) -> f64 {
        let b = &self.world.bodies[body];
        let [x, y, z] = [b.velocity.x, b.velocity.y, b.velocity.z].map(Fix128::to_f64);
        let m = 1.0 / b.inv_mass.to_f64();
        m * ((x * x + y * y + z * z) / 2.0 + G * b.position.y.to_f64() - G * self.h() * y / 2.0)
    }

    /// `m (g h)² / 8`, what a turn on a slope within a substep may be off by
    fn turn(&self, mass: f64) -> f64 {
        mass * (G * self.h()).powi(2) / 8.0
    }
}

fn empty(substeps: usize) -> PhysicsWorld {
    PhysicsWorld::new(PhysicsConfig {
        substeps,
        gravity: at(0.0, -G, 0.0),
        ..PhysicsConfig::default()
    })
}

/// A ball only the world knows, without bounce or friction.
fn stranger(world: &mut PhysicsWorld, place: Vec3Fix, mass: f64, radius: f64) -> usize {
    let mut body = RigidBody::new_dynamic(place, fix(mass));
    body.restitution = Fix128::ZERO;
    body.friction = Fix128::ZERO;
    world.add_body_with_radius(body, fix(radius))
}

/// A ball in a flat face, with areas half a diagonal of a cell wider or narrower.
#[derive(Clone, Copy)]
struct Cap {
    radius: f64,
    hardness: f64,
    stiffness: f64,
    /// Added to the radius of the area
    wider: f64,
}

impl Cap {
    /// oracle: `π a²`, `a² = 2 R d − d²`
    fn area(&self, d: f64) -> f64 {
        let a = (2.0 * self.radius * d - d * d).max(0.0).sqrt();
        PI * (a + self.wider).max(0.0).powi(2)
    }

    /// The integral of the area over the depth; for the narrower one a bound from below, which
    /// leaves out the square of what is taken off.
    fn volume(&self, d: f64) -> f64 {
        let r = self.radius;
        let half_segment =
            (r * r * (1.0 - d / r).acos() - (r - d) * (2.0 * r * d - d * d).max(0.0).sqrt()) / 2.0;
        PI * (d * d * (r - d / 3.0)
            + 2.0 * self.wider * half_segment
            + self.wider.max(0.0) * self.wider * d)
    }

    /// `3 P² / (10 a E*)` with `P = H A` and `a` the radius of a circle of that area
    fn spring(&self, d: f64) -> f64 {
        let area = self.area(d);
        if area <= 0.0 {
            return 0.0;
        }
        3.0 * (self.hardness * area).powi(2) / (10.0 * (area / PI).sqrt() * self.stiffness)
    }

    /// The first depth that carries the weight and has taken up the fall.
    fn depth(&self, weight: f64, fall: f64) -> f64 {
        let (mut a, mut b) = (0.0, self.radius);
        for _ in 0..80 {
            let d = (a + b) / 2.0;
            let holds = self.hardness * self.area(d) >= weight
                && self.hardness * self.volume(d) + self.spring(d) >= weight * (fall + d);
            if holds {
                b = d;
            } else {
                a = d;
            }
        }
        b
    }
}

/// The caps with the wider and the narrower area.
fn caps(c: &DentBlockConfig, radius: f64) -> [Cap; 2] {
    let half = c.cell.to_f64() / 2.0_f64.sqrt();
    [half, -half].map(|wider| Cap {
        radius,
        hardness: c.hardness.to_f64(),
        stiffness: c.stiffness.to_f64(),
        wider,
    })
}

fn rim(c: &DentBlockConfig, radius: f64) -> f64 {
    c.cell.to_f64().powi(2) / (2.0 * radius)
}

/// Between which depths of the lowest cell a ball of `mass` ends that falls by `fall`.
fn depths(c: &DentBlockConfig, radius: f64, mass: f64, fall: f64) -> [f64; 2] {
    let [wide, narrow] = caps(c, radius);
    let rim = rim(c, radius);
    [
        wide.depth(mass * G, fall - rim) - rim,
        narrow.depth(mass * G, fall + rim),
    ]
}

fn between(x: f64, [least, most]: [f64; 2], what: &str) {
    assert!(
        least <= x && x <= most,
        "{what}: {x:e} is not within {least:e} and {most:e}"
    );
}

#[test]
fn a_dropped_ball_stops_where_its_fall_is_spent() {
    // radius, mass, cell
    let cases = [
        (clay(0.0047), 0.5),
        (clay(0.0015), 0.5),
        (clay(0.0015), 0.1),
        (metal(0.000_25), 0.5),
        (metal(0.000_25), 1.0),
        (metal(0.000_5), 1.0),
    ];
    for (c, fall) in cases {
        let mut s = Scene::new(&c, 4);
        s.ball(at(0.0, 0.05 + fall, 0.0), 1.0, 0.05);
        let hit = s.until_hit();
        let expected = depths(&c, 0.05, 1.0, fall);
        between(hit.depth.to_f64(), expected, "depth");
        let deepest = s.deepest();
        assert!((deepest - hit.depth.to_f64()).abs() < 1e-9, "{deepest:e}");
        assert!((hit.energy.to_f64() - G * fall).abs() <= G * rim(&c, 0.05));
        assert!(!hit.is_coarse(), "{}", hit.cells);
        let cell = c.cell.to_f64();
        let area = f64::from(hit.cells) * cell * cell;
        let [wide, narrow] = caps(&c, 0.05);
        let rim = rim(&c, 0.05);
        between(
            area,
            [narrow.area(deepest - rim), wide.area(deepest + rim)],
            "area",
        );
    }
}

#[test]
fn a_ball_springs_back_by_the_share_kept() {
    for (c, fall) in [(clay(0.0015), 0.5), (metal(0.000_25), 0.5)] {
        for keep in [0.3, 0.8, 1.0] {
            let c = DentBlockConfig {
                spring_keep: fix(keep),
                ..c
            };
            let mut s = Scene::new(&c, 4);
            let ball = s.ball(at(0.0, 0.05 + fall, 0.0), 1.0, 0.05);
            let depth = s.until_hit().depth.to_f64();
            let bottom = 0.05 - depth;
            let rise = s.energy(ball) / G - bottom;
            let rim = rim(&c, 0.05);
            let [wide, narrow] = caps(&c, 0.05);
            let expected = [
                keep * narrow.spring(depth - rim) / G - 2.0 * rim,
                keep * wide.spring(depth + rim) / G + 2.0 * rim,
            ];
            between(rise, expected, "rise");
            assert!(rise < fall, "higher than it came from");
        }
    }
}

#[test]
fn a_ball_laid_on_sinks_until_it_is_carried() {
    let c = clay(0.0015);
    for mass in [1.0, 5.0, 20.0] {
        let mut s = Scene::new(&c, 4);
        s.ball(at(0.0, 0.05, 0.0), mass, 0.05);
        s.seconds(3.0);
        between(s.deepest(), depths(&c, 0.05, mass, 0.0), "laid on");
    }
    // a heavier one into the dent of a lighter
    let mut s = Scene::new(&c, 4);
    let light = s.ball(at(0.0, 0.05, 0.0), 1.0, 0.05);
    s.seconds(2.0);
    let first = s.deepest();
    s.world.remove_body(light);
    s.ball(at(0.0, 0.05, 0.0), 5.0, 0.05);
    s.seconds(2.0);
    let touched = s.heights().iter().filter(|h| h.is_negative()).count() as f64;
    assert!(touched * 1e5 * 0.0015 * 0.0015 >= 5.0 * G);
    assert!(s.deepest() > first);
    assert_eq!(s.with(|b| b.balls().count()), 1, "the body is gone");
}

#[test]
fn the_step_length_does_not_show_in_the_dent() {
    let c = clay(0.0015);
    let mut first: Option<(f64, f64)> = None;
    for substeps in [4, 8, 16, 32] {
        let mut s = Scene::new(&c, substeps);
        let ball = s.ball(at(0.0, 0.55, 0.0), 1.0, 0.05);
        let mut fastest = 0.0_f64;
        while s.with(|b| b.last_hit().is_none()) {
            s.step();
            fastest = fastest.max(s.world.bodies[ball].velocity.length().to_f64());
        }
        let depth = s.deepest();
        let pressed = s.with(|b| b.ledger().pressed.to_f64());
        // the fall, and a substep of gravity the world shows on top
        assert!(fastest <= (2.0 * G * (0.5 + depth)).sqrt() + G * s.h());
        let (d, p) = *first.get_or_insert((depth, pressed));
        assert!((depth - d).abs() < 1e-9 && (pressed - p).abs() < 1e-9);
    }
}

#[test]
fn a_ball_does_not_press_its_own_dent_deeper_and_comes_to_rest() {
    let mut s = Scene::new(&clay(0.0015), 8);
    let ball = s.ball(at(0.0, 0.55, 0.0), 1.0, 0.05);
    s.until_hit();
    let dent = s.heights();
    s.seconds(4.0);
    assert!(s.heights() == dent, "a weaker hit changed the dent");
    let place = s.world.bodies[ball].position;
    let still = Fix128::from_raw(0, 1 << 24);
    for _ in 0..1000 {
        s.step();
        let b = &s.world.bodies[ball];
        assert!((b.position - place).length() <= still && b.velocity.length() <= still);
    }
    assert!(s.heights() == dent);
    // more gravity than the dent carries wakes it
    let carried = dent.iter().filter(|h| h.is_negative()).count() as f64 * 1e5 * 0.0015 * 0.0015;
    s.world.config.gravity = at(0.0, -1.5 * carried, 0.0);
    s.seconds(0.5);
    let more = s.deepest();
    assert!(more > -dent.iter().min().expect("cells").to_f64());
    // and so does a speed
    s.world.config.gravity = at(0.0, -G, 0.0);
    s.seconds(2.0);
    s.world.bodies[ball].velocity = at(0.0, -5.0, 0.0);
    s.seconds(0.5);
    assert!(s.deepest() > more);
}

/// A round cup of `radius`, pressed by a ball that is gone again, in a block of cells of `cell`.
fn cup(friction: f64, substeps: usize) -> Scene {
    let c = DentBlockConfig {
        spring_keep: Fix128::ZERO,
        friction: fix(friction),
        ..metal(0.002_35)
    };
    let mut s = Scene::new(&c, substeps);
    let big = s.ball(at(0.0, 2.2, 0.0), 1000.0, 0.2);
    s.until_hit();
    s.world.remove_body(big);
    s
}

#[test]
fn a_ball_swings_in_a_cup_like_a_pendulum() {
    let (cup_radius, r, cell) = (0.2, 0.02, 0.002_35_f64);
    for (friction, slower) in [(0.0, 1.0), (0.5, (7.0_f64 / 5.0).sqrt())] {
        for substeps in [8, 16, 32] {
            let mut s = cup(friction, substeps);
            let arm = cup_radius - r;
            let out = 0.02;
            let middle = cup_radius - s.deepest();
            let y = middle - (arm * arm - out * out).sqrt();
            let ball = s.ball(at(out, y + cell * cell / (4.0 * r), 0.0), 0.26, r);
            let mut crossed = Vec::new();
            let mut x0 = out;
            for k in 1..=300 {
                s.step();
                let x = s.world.bodies[ball].position.x.to_f64();
                if x0 < 0.0 && x >= 0.0 {
                    crossed.push((f64::from(k) - x / (x - x0)) / 60.0);
                }
                x0 = x;
            }
            let swings = crossed.len() - 1;
            assert!(swings >= 3, "{swings}");
            let period = (crossed[swings] - crossed[0]) / swings as f64;
            // near a turning point a height off by `d` moves the time by `√(2 d / g) / sin`
            let lean = out / arm;
            let expected = 2.0 * PI * (arm / G).sqrt() * slower * (1.0 + lean * lean / 16.0);
            let d = G * s.h().powi(2) / 8.0 + 5.0 * cell.powi(4) / (32.0 * r.powi(3));
            let band = 2.0 * (2.0 * d / G).sqrt() / lean;
            assert!(
                (period - expected).abs() <= band,
                "{friction} {substeps}: {period} {expected} {band}"
            );
        }
    }
}

#[test]
fn a_sliding_ball_ends_up_rolling_at_five_sevenths() {
    let (r, cell) = (0.02, 0.002_35_f64);
    for substeps in [4, 8, 16] {
        let c = DentBlockConfig {
            friction: fix(0.3),
            ..metal(cell)
        };
        let mut s = Scene::new(&c, substeps);
        let ball = s.ball(at(-0.05, r, 0.0), 0.26, r);
        s.world.bodies[ball].velocity = at(0.5, 0.0, 0.0);
        // it slides for 2/7 v / (mu g) = 0.05 s
        s.seconds(0.15);
        let b = &s.world.bodies[ball];
        let v = b.velocity.x.to_f64();
        let end = 0.5 * 5.0 / 7.0;
        let d = G * s.h().powi(2) / 8.0 + 5.0 * cell.powi(4) / (32.0 * r.powi(3));
        assert!((v - end).abs() <= 2.0 * G * d / end, "{substeps}: {v}");
        // without slip the spin is −v / r about z
        let slip = v + b.angular_velocity.z.to_f64() * r;
        assert!(slip.abs() <= 2.0 * G * d / end, "{slip}");
    }
}

#[test]
fn from_the_side_a_ball_passes_through_and_off_the_edge_it_falls() {
    let c = clay(0.0047);
    let mut s = Scene::new(&c, 8);
    let mut bare = empty(8);
    let place = at(-0.4, -0.05, 0.0);
    let ball = s.ball(place, 1.0, 0.05);
    stranger(&mut bare, place, 1.0, 0.05);
    for world in [&mut s.world, &mut bare] {
        world.bodies[0].velocity = at(5.0, 0.0, 0.0);
    }
    for _ in 0..20 {
        s.step();
        bare.step(s.dt).expect("an empty world");
        assert_eq!(s.world.bodies[ball].position, bare.bodies[0].position);
        assert_eq!(s.world.bodies[ball].velocity, bare.bodies[0].velocity);
    }
    assert!(s.world.bodies[ball].position.x.to_f64() > 0.5);
    assert_eq!(s.deepest(), 0.0);

    // listed inside the block: it is let out
    let mut s = Scene::new(&c, 8);
    let ball = s.ball(at(0.0, -0.05, 0.0), 1.0, 0.05);
    s.seconds(1.0);
    assert!(s.world.bodies[ball].position.y.to_f64() < -2.0);
    assert_eq!(s.deepest(), 0.0);

    let mut s = Scene::new(&metal(0.0047), 8);
    let ball = s.ball(at(0.1, 0.05, 0.0), 1.0, 0.05);
    s.world.bodies[ball].velocity = at(1.0, 0.0, 0.0);
    s.seconds(1.0);
    let b = &s.world.bodies[ball];
    assert!(b.position.y.to_f64() < -1.0 && b.position.x.to_f64() > 0.15);
}

/// Numbers in [−1, 1), the same on every machine.
struct Dice(u64);

impl Dice {
    fn roll(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 40) as f64 / f64::from(1 << 23) - 1.0
    }
}

#[test]
fn energy_momentum_and_volume_add_up_and_no_hit_gives_energy() {
    let mut dice = Dice(1);
    let (mut hits, mut slanted) = (0, 0);
    for case in 0..24 {
        let mut c = if case % 3 == 2 {
            metal(0.0047)
        } else {
            clay(0.0047)
        };
        c.friction = fix([0.0, 0.3][case % 2]);
        let mut s = Scene::new(&c, [4, 8, 32][case / 2 % 3]);
        // a used block
        for _ in 0..3 {
            let place = at(0.06 * dice.roll(), 0.35, 0.06 * dice.roll());
            let ball = s.ball(place, 1.0, 0.05);
            s.until_hit();
            s.world.remove_body(ball);
            s.step();
        }
        let m = 0.7;
        let ball = s.ball(at(-0.1, 0.2, 0.05 * dice.roll()), m, 0.05);
        let v = [1.5 + dice.roll(), -2.0 + dice.roll(), dice.roll()];
        s.world.bodies[ball].velocity = at(v[0], v[1], v[2]);
        let start = s.energy(ball);
        let books = |s: &mut Scene| {
            s.with(|b| {
                let l = *b.ledger();
                (l, l.pressed + l.lost + l.rubbed + l.spun)
            })
        };
        let (l0, sinks0) = books(&mut s);
        let turn = s.turn(m);
        for k in 1..=60 {
            s.step();
            let (l, sinks) = books(&mut s);
            let gone = (sinks - sinks0).to_f64();
            let has = s.with(|b| b.balls_energy().to_f64());
            assert!(
                (has + gone - start).abs() < ROUNDING,
                "case {case} step {k}"
            );
            assert!((l.others - l0.others).to_f64().abs() < ROUNDING);
            // what the world shows is never more than what is left
            assert!(s.energy(ball) <= has + turn + ROUNDING, "case {case} {k}");
            let b = &s.world.bodies[ball];
            let w = b.angular_velocity.length().to_f64();
            let spin = 0.4 * m * 0.05 * 0.05 * w * w / 2.0;
            assert!((spin - (l.spun - l0.spun).to_f64()).abs() < ROUNDING);
            let push = l.push - l0.push;
            let t = f64::from(k) / 60.0;
            for (p, now, was, fall) in [
                (push.x, b.velocity.x, v[0], 0.0),
                (push.y, b.velocity.y, v[1], G * t),
                (push.z, b.velocity.z, v[2], 0.0),
            ] {
                let expected = m * (now.to_f64() - was + fall);
                assert!((p.to_f64() - expected).abs() < ROUNDING, "case {case} {k}");
            }
        }
        // H c² times all that is missing
        let missing: f64 = s.heights().iter().map(|h| -h.to_f64()).sum();
        let pressed = s.with(|b| b.ledger().pressed.to_f64());
        let counted = c.hardness.to_f64() * c.cell.to_f64().powi(2) * missing;
        assert!((pressed - counted).abs() <= 1e-9 * counted);
        let id = s.id(ball);
        let hit = s.with(|b| b.last_hit().copied()).expect("a hit");
        if hit.ball == id {
            hits += 1;
            slanted += usize::from(hit.energy.to_f64() < start * 0.9);
        }
    }
    assert!(hits > 12 && slanted > 6, "{hits} {slanted}");
}

/// From a ball pressed in too deep: put higher, or taken off the list, the world goes on.
fn both_ways_out(s: &mut Scene, ball: usize) {
    let stuck = s.world.snapshot_world();
    let old = s.world.bodies[ball].position.y;
    s.world.bodies[ball].position.y = old + fix(0.06);
    s.world.bodies[ball].velocity = Vec3Fix::ZERO;
    assert_eq!(s.try_step(), None, "put higher");
    s.world.restore_world(&stuck).expect("its own snapshot");
    let id = s.id(ball);
    assert!(s.with(|b| b.remove_ball(id)));
    assert_eq!(s.try_step(), None, "off the list");
    s.world.restore_world(&stuck).expect("its own snapshot");
}

#[test]
fn a_ball_far_too_heavy_is_refused_and_both_ways_out_work() {
    for mass in [19.0, 22.0] {
        let (mut s, low, high) = pair(mass, 4);
        let id = s.id(low);
        let mut found = None;
        for k in 0..180 {
            found = s.try_step().map(|why| (k, why));
            if found.is_some() {
                break;
            }
        }
        let (k, (reason, ball)) = found.expect("a refusal");
        assert_eq!(ball, id);
        assert!(matches!(reason, DentReason::Moved | DentReason::Load));
        assert_eq!(s.try_step(), Some((reason, id)), "nothing has changed");
        both_ways_out(&mut s, low);
        s.world.remove_body(high);
        let alone = s.try_step();
        println!("HEAVY|{mass}|frame {k}|{reason:?}|without the upper ball {alone:?}");
    }
}

#[test]
fn a_lying_ball_that_is_moved_down_is_lifted_and_presses_nothing() {
    for c in [clay(0.0047), metal(0.0047)] {
        for substeps in [4, 8, 32] {
            let mut s = Scene::new(&c, substeps);
            let ball = s.ball(at(0.0, 0.06, 0.0), 1.0, 0.05);
            s.seconds(4.0);
            let dent = s.heights();
            let place = s.world.bodies[ball].position;
            for down in [0.0001, 0.001, 0.005] {
                s.world.bodies[ball].position.y = place.y - fix(down);
                s.seconds(0.5);
                assert!(s.heights() == dent);
                let now = s.world.bodies[ball].position;
                assert!((now - place).length().to_f64() < 1e-9, "{down}");
            }
            // pressed with a speed it makes a dent and stays above it
            s.world.bodies[ball].velocity.y = fix(-1.0);
            s.seconds(1.0);
            assert!(s.deepest() > -dent.iter().min().expect("cells").to_f64());
            // it lies over the corner of four cells, `c / √2` from the nearest middle; the parabola
            // between the cells lifts it by 0.1112 mm at most (these cells, this radius)
            let y = s.world.bodies[ball].position.y.to_f64();
            let least = (0.05_f64.powi(2) - 0.0047_f64.powi(2) / 2.0).sqrt() - s.deepest();
            between(y, [least - 1e-9, least + 0.000_111_2], "where it lies");
            // more than a radius is refused
            s.world.bodies[ball].position.y = fix(y - 0.051);
            let id = s.id(ball);
            assert_eq!(s.try_step(), Some((DentReason::Moved, id)));
            both_ways_out(&mut s, ball);
        }
    }
}

/// A ball of 1 kg that lies on clay, and one of `mass` that touches it from above.
fn pair(mass: f64, substeps: usize) -> (Scene, usize, usize) {
    let mut s = Scene::new(&clay(0.0047), substeps);
    let low = s.ball(at(0.0, 0.05, 0.0), 1.0, 0.05);
    s.seconds(2.0);
    let y = s.world.bodies[low].position.y.to_f64();
    let high = stranger(&mut s.world, at(0.0, y + 0.1, 0.0), mass, 0.05);
    (s, low, high)
}

#[test]
fn a_ball_carries_its_own_weight_again() {
    for mass in [0.25, 0.5, 0.9, 1.0] {
        for substeps in [4, 5, 8, 32] {
            let (mut s, _, _) = pair(mass, substeps);
            assert_eq!(s.refusal_within(3.0), None, "{mass} {substeps}");
            // from "carries both" to "both masses laid on as one ball"
            let c = clay(0.0047);
            let [wide, _] = caps(&c, 0.05);
            let (mut a, mut b) = (0.0, 0.05);
            for _ in 0..60 {
                let d = (a + b) / 2.0;
                if wide.hardness * wide.area(d) >= (1.0 + mass) * G {
                    b = d;
                } else {
                    a = d;
                }
            }
            let least = b - rim(&c, 0.05);
            let [_, most] = depths(&c, 0.05, 1.0 + mass, 0.0);
            between(s.deepest(), [least, most], "a ball on a ball");
        }
    }
}

#[test]
fn more_than_its_own_weight_is_refused_by_name() {
    for mass in [1.2, 2.0, 8.0] {
        for substeps in [4, 7, 16] {
            let (mut s, low, high) = pair(mass, substeps);
            let id = s.id(low);
            let refused = Some((DentReason::Load, id));
            // three averaging times of 1/4 s, one more if it presses unevenly
            assert_eq!(s.refusal_within(0.70), None, "{mass} {substeps}");
            assert_eq!(s.refusal_within(1.3), refused, "{mass} {substeps}");
            assert_eq!(s.try_step(), refused, "nothing has changed");
            // taken away, one step, and another that is light enough
            s.world.remove_body(high);
            assert_eq!(s.try_step(), None);
            let y = s.world.bodies[low].position.y.to_f64();
            let light = stranger(&mut s.world, at(0.0, y + 0.12, 0.0), 1.0, 0.05);
            assert_eq!(s.refusal_within(3.0), None, "{mass} {substeps}");
            // the heavy one again: counted anew
            s.world.remove_body(light);
            assert_eq!(s.try_step(), None);
            let y = s.world.bodies[low].position.y.to_f64();
            stranger(&mut s.world, at(0.0, y + 0.1, 0.0), mass, 0.05);
            assert_eq!(s.refusal_within(0.70), None);
            assert_eq!(s.refusal_within(1.3), refused);
            // off the list it goes on
            assert!(s.with(|b| b.remove_ball(id)));
            assert_eq!(s.refusal_within(1.0), None);
            assert!(!s.with(|b| b.remove_ball(id)));
        }
    }
}

#[test]
fn an_equal_ball_that_rocks_and_rolls_on_it_is_never_refused() {
    let mut dice = Dice(7);
    let mut pressed = 0;
    for case in 0..12 {
        let (mut s, low, high) = pair(1.0, [4, 6, 16][case % 3]);
        let y = s.world.bodies[high].position.y;
        let (mut frames, mut carried, mut row, mut longest) = (0, 0.0, 0, 0);
        // four fixed balls at its own height keep it from rolling off: they never press it down
        for (x, z) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
            let far = 0.1 + 0.001 + 0.003 * (case as f64 / 12.0);
            let post = RigidBody::new_static(Vec3Fix::new(fix(x * far), y, fix(z * far)));
            s.world.add_body_with_radius(post, fix(0.05));
        }
        for k in 0..12 {
            let v = s.world.bodies[high].velocity;
            s.world.bodies[high].velocity =
                Vec3Fix::new(fix(0.3 * dice.roll()), v.y, fix(0.3 * dice.roll()));
            for _ in 0..30 {
                let before = s.world.bodies[high].velocity.y;
                assert_eq!(s.refusal_within(1.0 / 60.0), None, "case {case} {k}");
                // what holds the upper ball up in this step, in shares of its weight: the lower
                // ball presses back on nothing else, the posts stand at its side
                let after = s.world.bodies[high].velocity.y;
                let on_top = s.world.bodies[high].position.y - s.world.bodies[low].position.y;
                let held = (after - before).to_f64() * 60.0 / G + 1.0;
                carried += if on_top.to_f64() > 0.08 { held } else { 0.0 };
                frames += 1;
                if frames == 15 {
                    // one averaging time of 1/4 s
                    row = if carried / 15.0 > 0.5 { row + 1 } else { 0 };
                    longest = longest.max(row);
                    (frames, carried) = (0, 0.0);
                }
            }
        }
        let up = s.world.bodies[high].position.y - s.world.bodies[low].position.y;
        println!(
            "ROCK|{case}|{}|{longest} averaging times in a row",
            up.to_f64()
        );
        // a heavier ball would have been refused here
        pressed += usize::from(longest >= 3);

        // and rolling off
        let (mut s, _, high) = pair(1.0, [4, 6, 16][case % 3]);
        s.world.bodies[high].velocity = at(0.2 * dice.roll(), 0.0, 0.2 * dice.roll());
        assert_eq!(s.refusal_within(3.0), None, "rolling off, case {case}");
    }
    assert!(pressed > 6, "{pressed} pressed long enough to be refused");
}

#[test]
fn a_blow_is_no_load() {
    // balls of 3 m and 30 t
    let c = DentBlockConfig {
        thickness: int(10),
        ..clay(0.35)
    };
    let mut s = Scene::new(&c, 4);
    s.ball(at(0.0, 3.0, 0.0), 30_000.0, 3.0);
    s.seconds(4.0);
    let y = s.world.bodies[0].position.y.to_f64();
    let high = stranger(&mut s.world, at(0.0, y + 6.01, 0.0), 30_000.0, 3.0);
    s.world.bodies[high].velocity = at(0.0, -6.0, 0.0);
    assert_eq!(s.refusal_within(6.0), None);

    for mass in [1.0, 4.0, 19.0] {
        for speed in [3.0, 10.0] {
            let (mut s, _, high) = pair(mass, 8);
            s.world.bodies[high].velocity = at(0.0, -speed, 0.0);
            let first = s.refusal_within(0.25);
            assert_ne!(first.map(|f| f.0), Some(DentReason::Load));
            if first.is_none() {
                s.world.remove_body(high);
                assert_eq!(s.refusal_within(2.0), None, "{mass} {speed}");
            }
        }
    }
}

#[test]
fn one_push_is_at_most_a_radius_deep_and_the_dent_no_deeper_than_the_block() {
    let c = clay(0.0047);
    let mut s = Scene::new(&c, 8);
    let ball = s.ball(at(0.0, 0.05, 0.0), 1.0, 0.05);
    s.seconds(1.0);
    for _ in 0..12 {
        s.world.bodies[ball].velocity = at(0.0, -4.0, 0.0);
        s.seconds(1.0);
    }
    assert!(s.deepest() > 0.05, "{}", s.deepest());

    let mut s = Scene::new(&c, 8);
    let ball = s.ball(at(0.0, 0.1, 0.0), 1.0, 0.05);
    let id = s.id(ball);
    // H 2/3 π R³ = 26 J fill half a ball
    s.world.bodies[ball].velocity = at(0.0, -9.0, 0.0);
    assert_eq!(s.refusal_within(0.2), Some((DentReason::Deep, id)));
    assert_eq!(s.deepest(), 0.0);
    s.world.bodies[ball].velocity = at(0.0, -1.0, 0.0);
    assert_eq!(s.refusal_within(1.0), None);

    let thin = DentBlockConfig {
        thickness: fix(0.01),
        ..c
    };
    let mut s = Scene::new(&thin, 8);
    let ball = s.ball(at(0.0, 0.55, 0.0), 1.0, 0.05);
    let id = s.id(ball);
    assert_eq!(s.refusal_within(1.0), Some((DentReason::Through, id)));
    assert!(s.deepest() <= 0.01);
}

#[test]
fn another_contact_that_holds_the_ball_above_leaves_the_block_whole() {
    let mut s = Scene::new(&clay(0.0047), 8);
    let post = RigidBody::new_static(at(0.0, -0.04, 0.0));
    s.world.add_body_with_radius(post, fix(0.05));
    let ball = s.ball(at(0.0, 0.2, 0.0), 1.0, 0.05);
    s.seconds(2.0);
    // the world parts bodies after the block has acted: up to its own depth of a substep
    let sunk = 0.06 - s.world.bodies[ball].position.y.to_f64();
    assert!(sunk < 0.001, "{sunk}");
    assert_eq!(s.deepest(), 0.0);
}

#[test]
fn a_step_out_of_range_is_refused_by_name() {
    let c = clay(0.0047);
    let lying = |substeps: usize| {
        let mut s = Scene::new(&c, substeps);
        let ball = s.ball(at(0.0, 0.05, 0.0), 1.0, 0.05);
        let id = s.id(ball);
        (s, ball, id)
    };
    assert_eq!(dent_block_longest_substep(), Fix128::from_ratio(1, 240));
    let (mut s, _, id) = lying(4);
    assert_eq!(s.try_step(), None);
    s.dt = fix(BEYOND / 60.0);
    assert_eq!(s.try_step(), Some((DentReason::Substep, id)));
    s.with(|b| b.remove_ball(id));
    assert_eq!(s.try_step(), None, "no ball, no limit");
    let (mut s, _, id) = lying(1);
    s.dt = Fix128::from_ratio(1, 480);
    assert_eq!(s.try_step(), Some((DentReason::Substep, id)));

    for g in [at(0.1, -G, 0.0), at(0.0, G, 0.0), at(0.0, 0.0, 0.0)] {
        let (mut s, _, id) = lying(4);
        s.world.config.gravity = g;
        assert_eq!(s.try_step(), Some((DentReason::Gravity, id)));
    }
    let (mut s, ball, id) = lying(4);
    s.world.bodies[ball].gravity_scale = int(200);
    assert_eq!(s.try_step(), Some((DentReason::Gravity, id)));

    let (mut s, ball, id) = lying(4);
    s.world.set_body_collision_radius(ball, fix(0.02));
    assert_eq!(s.try_step(), Some((DentReason::Ball, id)));
    let (mut s, ball, id) = lying(4);
    s.world.bodies[ball].inv_mass = fix(1e6);
    assert_eq!(s.try_step(), Some((DentReason::Ball, id)));

    // 8 radii a substep are 96 m/s
    let (mut s, ball, id) = lying(4);
    s.world.bodies[ball].velocity = at(95.0, 0.0, 0.0);
    assert_eq!(s.try_step(), None);
    s.world.bodies[ball].velocity = at(97.0, 0.0, 0.0);
    assert_eq!(s.try_step(), Some((DentReason::Far, id)));
    let (mut s, ball, id) = lying(4);
    s.world.bodies[ball].velocity = at(3e9, 0.0, 0.0);
    assert_eq!(s.try_step(), Some((DentReason::Range, id)));
}

#[test]
fn limits_of_block_and_ball() {
    let c = clay(0.005);
    type Set = fn(&mut DentBlockConfig, f64);
    let cases: [(Set, f64, f64, DentError); 5] = [
        (|c, v| c.cell = fix(v), 1.0 / 16384.0, 1.25, DentError::Cell),
        (|c, v| c.hardness = fix(v), 1e3, 1e7, DentError::Hardness),
        (|c, v| c.stiffness = fix(v), 1e5, 1e12, DentError::Stiffness),
        (|c, v| c.spring_keep = fix(v), 0.0, 1.0, DentError::Keep),
        (|c, v| c.friction = fix(v), 0.0, 10.0, DentError::Friction),
    ];
    let made = |set: &dyn Fn(&mut DentBlockConfig)| {
        let mut c = c;
        set(&mut c);
        DentBlockParticipant::new(&c).map(|_| ()).err()
    };
    for (set, least, most, why) in cases {
        // the hardness ends at the stiffness here: that error comes from the other limit
        let above = if why == DentError::Hardness {
            DentError::Stiffness
        } else {
            why
        };
        assert_eq!(made(&|c| set(c, least)), None, "{why}");
        assert_eq!(made(&|c| set(c, most)), None, "{why}");
        assert_eq!(made(&|c| set(c, least / BEYOND - 1e-9)), Some(why));
        assert_eq!(made(&|c| set(c, most * BEYOND)), Some(above));
    }
    let hard = |h: f64| made(&|c| (c.hardness, c.stiffness) = (fix(h), fix(1e12)));
    assert_eq!(hard(1e10), None);
    assert_eq!(hard(1e10 * BEYOND), Some(DentError::Hardness));
    for n in [0, 1, 65, usize::MAX] {
        assert_eq!(made(&|c| c.cells[0] = n), Some(DentError::Cells));
        assert_eq!(made(&|c| c.cells[1] = n), Some(DentError::Cells));
    }
    assert_eq!(made(&|c| c.cells = [2, 64]), None);
    for axis in [Vec3Fix::UNIT_X, Vec3Fix::UNIT_Y, Vec3Fix::UNIT_Z] {
        assert_eq!(made(&|c| c.corner = axis * int(-1_000_000)), None);
        let far = axis * fix(1e6 * BEYOND);
        assert_eq!(made(&|c| c.corner = far), Some(DentError::Place));
    }
    for t in [0.0, -1.0, 1000.0 * BEYOND] {
        assert_eq!(made(&|c| c.thickness = fix(t)), Some(DentError::Thickness));
    }

    let mut b = DentBlockParticipant::new(&c).expect("a block");
    let (m, r) = (int(1), fix(0.05));
    // 8 cells of 5 mm
    assert_eq!(b.add_ball(1, m, fix(0.0399)), Err(DentError::Radius));
    assert_eq!(b.add_ball(1, m, fix(10.0 * BEYOND)), Err(DentError::Radius));
    assert_eq!(b.add_ball(1, m, Fix128::ZERO), Err(DentError::Radius));
    for bad in [0.0, -1.0, 1e-5 / BEYOND - 1e-9, 1e7 * BEYOND] {
        assert_eq!(b.add_ball(1, fix(bad), r), Err(DentError::Mass));
    }
    assert_eq!(b.add_ball(1, fix(1e-5), fix(0.04)), Ok(()));
    assert_eq!(b.add_ball(1, m, r), Err(DentError::Listed));
    assert_eq!(b.add_ball(2, fix(1e7), int(10)), Ok(()));
    for id in 3..=DENT_BLOCK_MAX_BALLS as u64 {
        assert_eq!(b.add_ball(id, m, r), Ok(()));
    }
    assert_eq!(b.add_ball(99, m, r), Err(DentError::Balls));
    assert!(b.balls().eq(1..=16));
    let fine = DentBlockConfig {
        cell: fix(0.0001),
        ..c
    };
    let mut b = DentBlockParticipant::new(&fine).expect("a block");
    assert_eq!(b.add_ball(1, m, fix(0.000_999)), Err(DentError::Radius));
    assert_eq!(b.add_ball(1, m, fix(0.001)), Ok(()));
}

fn payload(b: &DentBlockParticipant) -> Vec<u8> {
    let mut out = Vec::new();
    b.write_state(&mut out);
    out
}

/// Two listed balls that fall, one on the other.
fn two_balls() -> Scene {
    let mut c = clay(0.0047);
    c.friction = fix(0.3);
    let mut s = Scene::new(&c, 8);
    let first = s.ball(at(0.0, 0.2, 0.0), 1.0, 0.05);
    s.ball(at(0.01, 0.5, 0.0), 0.8, 0.05);
    s.world.bodies[first].velocity = at(0.4, 0.0, 0.1);
    s
}

#[test]
fn a_restored_block_goes_on_with_the_same_bits() {
    let mut s = two_balls();
    let mut stops = Vec::new();
    for _ in 0..90 {
        stops.push(s.world.snapshot_world());
        s.step();
    }
    let end = s.world.snapshot_world();
    let mut compared = 0;
    for k in (0..90).step_by(7) {
        let mut other = two_balls();
        other.world.restore_world(&stops[k]).expect("a snapshot");
        assert!(other.world.snapshot_world() == stops[k]);
        for _ in k..90 {
            other.step();
        }
        assert!(other.world.snapshot_world() == end, "from step {k}");
        compared += 1;
    }
    assert!(compared > 10 && s.deepest() > 0.0);
}

#[test]
fn a_spoiled_payload_is_refused_and_changes_nothing() {
    /// Bytes before the heights: version, digest, count, ledger, last hit with its flag
    const HEAD: usize = 4 + 8 + 4 + 8 * 16 + 1 + 8 + 4 * 16 + 4;
    const FLAG: usize = 4 + 8 + 4 + 8 * 16;
    let mut s = two_balls();
    s.seconds(0.3);
    let good = s.with(|b| payload(b));
    let balls = HEAD + 64 * 64 * 16;
    let ball = (good.len() - balls) / 2;
    s.with(|b| {
        assert_eq!(b.check_state(&good), Ok(()));
        let mut spoiled = |change: &dyn Fn(&mut Vec<u8>)| {
            let mut bytes = good.clone();
            change(&mut bytes);
            let e = b.check_state(&bytes);
            b.read_state(&bytes);
            assert!(payload(b) == good, "a refused payload changed the block");
            e
        };
        for cut in [0, 3, HEAD - 1, HEAD, balls, good.len() - 1] {
            assert!(matches!(
                spoiled(&|p| p.truncate(cut)),
                Err(StateError::Length { .. })
            ));
        }
        assert!(matches!(
            spoiled(&|p| p.push(0)),
            Err(StateError::Length { .. })
        ));
        let wrong = Err(StateError::InvalidValue);
        // version, digest, flag of the hit, a height above the face and one through the block
        for at in [0, 4, FLAG] {
            assert_eq!(spoiled(&|p| p[at] ^= 2), wrong, "byte {at}");
        }
        assert_eq!(spoiled(&|p| p[HEAD] = 1), wrong);
        assert_eq!(spoiled(&|p| p[HEAD..HEAD + 8].fill(0xf0)), wrong);
        // the energy pressed is no debt
        assert_eq!(spoiled(&|p| p[16..24].fill(0xff)), wrong);
        // the same ball twice; its flags; its count of heavy times
        assert_eq!(
            spoiled(&|p| p.copy_within(balls..balls + 8, balls + ball)),
            wrong
        );
        for at in 8..13 {
            assert_eq!(spoiled(&|p| p[balls + at] = 9), wrong, "flag {at}");
        }
        // a number out of range
        assert_eq!(spoiled(&|p| p[balls + 13 + 7] = 0x7f), wrong);
    });
    // another block does not take it
    let other = DentBlockParticipant::new(&metal(0.0047)).expect("a block");
    assert_eq!(other.check_state(&good), Err(StateError::InvalidValue));
}

#[test]
fn what_the_block_tells_the_world() {
    let mut s = two_balls();
    s.seconds(0.5);
    let deepest = s.deepest();
    let pressed = s.with(|b| b.ledger().pressed);
    let Some(Observed::Exact(seen)) = s.world.observe_participant(0) else {
        panic!("a block without a fault is observed");
    };
    let read = |channel: u32| {
        let found: Vec<Fix128> = seen
            .values()
            .iter()
            .filter(|v| v.0 == channel)
            .map(|v| v.1)
            .collect();
        assert_eq!(found.len(), 1);
        found[0]
    };
    assert_eq!(read(DENT_BLOCK_OBS_PRESSED), pressed);
    let lowest = s.heights().into_iter().min().expect("cells");
    assert_eq!(read(DENT_BLOCK_OBS_DEEPEST), -lowest);
    assert!(deepest > 0.0);
    assert!(s
        .world
        .participant_kinds()
        .contains(&DENT_BLOCK_PARTICIPANT_KIND));
}
