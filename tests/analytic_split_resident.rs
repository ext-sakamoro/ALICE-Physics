//! Oracles for a splitting block as a resident of a world: everything goes through
//! `PhysicsWorld::step` with the world's own defaults.
//!
//! | what | expected from |
//! |---|---|
//! | nobody pushes | the push is exactly 0 in every substep: no mark and nothing booked for others |
//! | the drop | the step alone, `SplitFall::step`, from the state the world had at the touch |
//! | a push in contact | the step alone with the same push in the same substep; with the push turned round it parts |
//! | a ball at rest | a twin in a world that never sleeps, substep by substep, to the last bit |
//! | pushes | each way of pushing sets the mark, one last place included; the same before the touch doesn't |
//! | refusals | the block's bytes, its books and the world's digest before the call |
//! | saving and loading | the same world carried on without it |
//! | the books | motion, height, what the arms hold and all that was booked, added up here |
#![cfg(feature = "std")]
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: f64 figures of a block, a throw and a free fall"
)]

use alice_physics_core::force::{ForceField, ForceFieldInstance};
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::sleeping::SleepConfig;
use alice_physics_core::split_block::{
    SplitArms, SplitBall, SplitBlock, SplitBlockConfig, SplitBlockError, SplitBlockParticipant,
    SplitFall, SplitLedger, SplitOutside, SplitPlace, SplitReason,
};
use alice_physics_core::world_participant::{
    ObservationSink, Participant, ParticipantFault, ParticipantKind, StateError, SubstepCtx,
};
use alice_physics_core::{PhysicsConfig, PhysicsWorld, RigidBody};
use std::sync::{Arc, Mutex};

const G: f64 = 9.81;
const MASS: f64 = 0.2082;
const RADIUS: f64 = 0.0185;
/// The block's upper face (m), so that a ball that gets through has room below.
const TOP: f64 = 2.0;
const LAST_PLACE: Fix128 = Fix128::from_raw(0, 1);

fn fix(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

fn at(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(fix(x), fix(y), fix(z))
}

fn usual(friction: f64) -> SplitBlockConfig {
    SplitBlockConfig {
        arm: fix(0.01),
        width: fix(0.005),
        height: fix(0.3),
        notch: fix(0.008_325),
        notch_depth: fix(0.015),
        cut: fix(0.19),
        stiffness: fix(1.82e9),
        toughness: fix(380.0),
        density: fix(1190.0),
        strength: fix(1.6e8),
        friction: fix(friction),
    }
}

fn arms(config: &SplitBlockConfig) -> SplitArms {
    SplitBlock::new(config)
        .and_then(|block| block.with_ball(fix(MASS), fix(RADIUS)))
        .expect("the usual block")
}

struct Scene {
    world: PhysicsWorld,
    dt: Fix128,
    ball: usize,
}

impl Scene {
    /// The block alone, steps of 1/60 s.
    fn block(config: &SplitBlockConfig, substeps: usize) -> Self {
        let mut world = PhysicsWorld::new(PhysicsConfig {
            substeps,
            gravity: at(0.0, -G, 0.0),
            ..PhysicsConfig::default()
        });
        let block =
            SplitBlockParticipant::new(config, at(0.0, TOP, 0.0)).expect("a block within limits");
        world.add_participant_typed(block).expect("register");
        Self {
            world,
            dt: Fix128::from_ratio(1, 60),
            ball: usize::MAX,
        }
    }

    /// The same with a listed ball whose centre is `down` under the upper face.
    fn with_ball(
        config: &SplitBlockConfig,
        substeps: usize,
        [down, across, along]: [f64; 3],
    ) -> Self {
        let mut s = Self::block(config, substeps);
        s.ball = s.body(at(across, TOP - down, along));
        s.list(s.ball).expect("a ball within limits");
        s
    }

    /// The usual ball let go at rest so high that it touches with `throw` (m/s).
    fn thrown(friction: f64, substeps: usize, throw: f64) -> Self {
        let first = arms(&usual(friction)).first_touch().to_f64();
        let down = first - throw * throw / (2.0 * G);
        Self::with_ball(&usual(friction), substeps, [down, 0.0, 0.0])
    }

    fn body(&mut self, place: Vec3Fix) -> usize {
        let mut body = RigidBody::new_dynamic(place, fix(MASS));
        body.restitution = Fix128::ZERO;
        body.friction = Fix128::ZERO;
        self.world.add_body_with_radius(body, fix(RADIUS))
    }

    fn id(&self, body: usize) -> u64 {
        self.world.body_stable_id(body).expect("an id")
    }

    fn list(&mut self, body: usize) -> Result<(), SplitBlockError> {
        let (id, place) = (self.id(body), self.world.bodies[body].position);
        self.with(|b| b.add_ball(id, fix(MASS), fix(RADIUS), place))
    }

    fn with<R>(&mut self, look: impl FnOnce(&mut SplitBlockParticipant) -> R) -> R {
        self.world
            .with_participant_mut::<SplitBlockParticipant, _>(0, look)
            .expect("the block")
    }

    fn place(&mut self) -> SplitPlace {
        self.with(|b| b.ball().expect("a ball").at)
    }

    fn outside(&mut self) -> Option<SplitOutside> {
        self.with(|b| b.outside())
    }

    fn step(&mut self) {
        let done = self.world.step(self.dt);
        if done.is_err() {
            self.world.clear_fault();
            let why = self.with(|b| b.last_refusal().copied());
            panic!("refused: {done:?} {why:?}");
        }
    }

    fn steps(&mut self, n: usize) {
        for _ in 0..n {
            self.step();
        }
    }

    fn until(&mut self, what: impl Fn(SplitPlace) -> bool) {
        for _ in 0..600 {
            if what(self.place()) {
                return;
            }
            self.step();
        }
        panic!("it never came to that: {:?}", self.place());
    }

    fn state(&mut self) -> Vec<u8> {
        self.with(|b| {
            let mut out = Vec::new();
            b.write_state(&mut out);
            out
        })
    }

    /// A step that has to be refused: the reason. The block has to be as it was, name the ball, and
    /// the world is taken back to the last bit.
    fn refused(&mut self) -> SplitReason {
        let (bytes, digest) = (self.world.snapshot_world(), self.world.state_digest());
        let (state, books) = (self.state(), self.with(|b| b.ledger()));
        assert!(self.world.step(self.dt).is_err(), "the step was taken");
        assert!(self.world.fault().is_some());
        self.world.clear_fault();
        assert!(state == self.state(), "the block changed");
        let (id, after) = (self.id(self.ball), self.with(|b| b.ledger()));
        assert_eq!(books, after);
        let why = self.with(|b| b.last_refusal().copied()).expect("a reason");
        assert_eq!(why.ball, id);
        self.world.restore_world(&bytes).expect("its own snapshot");
        assert!(bytes == self.world.snapshot_world(), "the world changed");
        assert_eq!(digest, self.world.state_digest());
        why.reason
    }

    fn velocity(&mut self) -> &mut Vec3Fix {
        &mut self.world.bodies[self.ball].velocity
    }
}

/// A resident that writes down one body at the start of every substep.
struct Watch {
    body: usize,
    seen: Arc<Mutex<Vec<[Fix128; 6]>>>,
}

impl Participant for Watch {
    fn kind(&self) -> ParticipantKind {
        ParticipantKind::new(u32::from_be_bytes(*b"zzzz"))
    }

    fn substep(&mut self, ctx: &mut SubstepCtx<'_>, _: Fix128) -> Result<(), ParticipantFault> {
        let b = &ctx.bodies()[self.body];
        let (p, v) = (b.position, b.velocity);
        self.seen
            .lock()
            .expect("one thread")
            .push([p.x, p.y, p.z, v.x, v.y, v.z]);
        Ok(())
    }

    fn observe(&self, _: &mut ObservationSink) {}

    fn write_state(&self, _: &mut Vec<u8>) {}

    fn check_state(&self, _: &[u8]) -> Result<(), StateError> {
        Ok(())
    }

    fn read_state(&mut self, _: &[u8]) {}
}

/// The whole range of the page: nobody pushes, so what the law takes for a push is exactly 0 in all
/// three directions, substep by substep, and no mark is set.
#[test]
fn nobody_pushes_and_the_push_is_exactly_0() {
    let (mut drops, mut frames, mut through, mut held) = (0, 0, 0, 0);
    for substeps in [4, 5, 6, 8] {
        for friction in [0.20, 0.22, 0.24, 0.26] {
            for throw in [1.4, 1.55, 1.7, 1.85, 2.0] {
                let mut s = Scene::thrown(friction, substeps, throw);
                for _ in 0..90 {
                    s.step();
                    let what = format!("{substeps} substeps, {friction}, {throw} m/s");
                    assert_eq!(s.outside(), None, "{what}");
                    assert_eq!(s.with(|b| b.ledger().others), Fix128::ZERO, "{what}");
                    frames += 1;
                }
                match s.place() {
                    SplitPlace::Held => held += 1,
                    SplitPlace::Through => through += 1,
                    other => panic!("{other:?} after 1.5 s"),
                }
                drops += 1;
            }
        }
    }
    println!("drops {drops}, held {held}, through {through}, frames {frames}, marks 0");
    assert_eq!((drops, frames), (80, 7200));
    assert!(held > 0 && through > 0);
}

/// oracle: the step alone, from the state the world's ball had at the end of the frame before it
/// touched.
#[test]
fn a_drop_in_a_world_is_the_drop_of_the_step_alone() {
    let (mut worst, mut compared) = (0.0_f64, 0);
    for substeps in [4, 8] {
        for (friction, throw) in [(0.20, 2.0), (0.24, 1.7), (0.26, 1.4)] {
            let mut s = Scene::thrown(friction, substeps, throw);
            let fall = SplitFall::new(
                &arms(&usual(friction)),
                fix(G),
                s.dt / Fix128::from_int(substeps as i64),
            )
            .expect("within limits");
            let b = s.world.bodies[s.ball];
            let mut alone = fall.start(fix(TOP) - b.position.y, -b.velocity.y);
            for frame in 0..90 {
                s.step();
                for _ in 0..substeps {
                    assert!(!fall.step(&mut alone, [Fix128::ZERO; 3]).shut);
                }
                let b = s.world.bodies[s.ball];
                let ball = s.with(|b| *b.ball().expect("a ball"));
                if ball.at == SplitPlace::Free || ball.at == SplitPlace::Through {
                    continue;
                }
                assert_eq!(ball.at, alone.at, "frame {frame}");
                for (got, want) in [
                    (fix(TOP) - b.position.y, alone.down),
                    (-b.velocity.y, alone.speed_down),
                    (ball.down, alone.down),
                    (ball.tip, alone.tip),
                    (ball.store, alone.store),
                    (ball.split, alone.split),
                    (ball.rubbed, alone.rubbed),
                    (ball.lost, alone.lost),
                ] {
                    worst = worst.max((got - want).to_f64().abs());
                    compared += 1;
                }
                // the body stays straight to the last bit
                assert!(b.position.x.is_zero() && b.position.z.is_zero());
            }
        }
    }
    println!("compared {compared}, off by {worst:.1e} at most");
    assert!(compared > 2000, "{compared}");
    assert!(worst < 1.0e-10, "{worst:e}");
}

fn figures(ball: &SplitBall) -> [Fix128; 12] {
    [
        ball.down,
        ball.across,
        ball.along,
        ball.speed_down,
        ball.speed_across,
        ball.speed_along,
        ball.tip,
        ball.store,
        ball.split,
        ball.rubbed,
        ball.lost,
        ball.others,
    ]
}

/// What the body of a pushed ball is compared in, and then the figures of the step.
const PUSHED: [&str; 18] = [
    "body down",
    "body across",
    "body along",
    "body speed down",
    "body speed across",
    "body speed along",
    "down",
    "across",
    "along",
    "speed down",
    "speed across",
    "speed along",
    "tip",
    "store",
    "split",
    "rubbed",
    "lost",
    "others",
];

/// The speed others give the body in contact reaches the step as it was given: as much, in its own
/// direction, once, in the substep that follows.
///
/// oracle: the step alone with that push, from the state the world's ball had before it. The body's
/// speed is the way of the last substep over its length, by the places of the step alone. Across,
/// that is the mean of the speeds before and after, and not the step's own speed: the two have to
/// differ. Off the middle the last figures of a drop grow along the way, so the push across is
/// followed for ten frames and the others for sixty. Turned round, the same push has to part.
#[test]
fn a_push_in_a_world_is_the_push_of_the_step_alone() {
    // down, across, along (m/s), and the frames compared
    let pushes: [(&str, [f64; 3], usize); 4] = [
        ("down", [0.3, 0.0, 0.0], 60),
        ("up", [-0.3, 0.0, 0.0], 60),
        ("across", [0.0, 0.02, 0.0], 10),
        ("along", [0.0, 0.0, 0.05], 60),
    ];
    let still = [Fix128::ZERO; 3];
    let (mut compared, mut red) = (0, Vec::new());
    for (what, push, frames) in pushes {
        let (mut worst, mut rows, mut own) = ([0.0_f64; 18], 0, 0.0_f64);
        let mut nearest = f64::INFINITY;
        for substeps in [4, 8] {
            let mut s = Scene::thrown(0.24, substeps, 1.7);
            s.until(|p| p == SplitPlace::In);
            let h = s.dt / Fix128::from_int(substeps as i64);
            let fall = SplitFall::new(&arms(&usual(0.24)), fix(G), h).expect("within limits");
            let mut alone = s.with(|b| *b.ball().expect("a ball"));
            let mut turned = alone;
            let given = push.map(fix);
            let back = given.map(|v| Fix128::ZERO - v);
            let v = s.velocity();
            *v = *v + Vec3Fix::new(given[1], back[0], given[2]);
            let mut parted = 0.0_f64;
            for frame in 0..frames {
                s.step();
                let mut before = alone;
                for substep in 0..substeps {
                    let first = frame == 0 && substep == 0;
                    let (one, other) = if first { (given, back) } else { (still, still) };
                    before = alone;
                    assert!(!fall.step(&mut alone, one).shut);
                    assert!(!fall.step(&mut turned, other).shut);
                }
                let b = s.world.bodies[s.ball];
                let ball = s.with(|b| *b.ball().expect("a ball"));
                assert_eq!(ball.at, alone.at, "{what}, frame {frame}");
                let (p, v) = (b.position, b.velocity);
                let body = [fix(TOP) - p.y, p.x, p.z, Fix128::ZERO - v.y, v.x, v.z];
                let want = [
                    alone.down,
                    alone.across,
                    alone.along,
                    (alone.down - before.down) / h,
                    (alone.across - before.across) / h,
                    (alone.along - before.along) / h,
                ];
                let (seen, wanted) = (figures(&ball), figures(&alone));
                let pairs = body.iter().chain(&seen).zip(want.iter().chain(&wanted));
                for (worst, (got, want)) in worst.iter_mut().zip(pairs) {
                    *worst = worst.max((*got - *want).to_f64().abs());
                    compared += 1;
                }
                rows += 1;
                own = own.max((v.x - alone.speed_across).to_f64().abs());
                for (other, want) in figures(&turned).iter().zip(&wanted) {
                    parted = parted.max((*other - *want).to_f64().abs());
                }
            }
            nearest = nearest.min(parted);
        }
        println!("pushed {what}: {rows} of each, turned it parts by {nearest:.3e} at least");
        for (name, off) in PUSHED.iter().zip(worst) {
            println!("  {name}: off by {off:.1e} at most");
            if off >= 1.0e-10 {
                red.push(format!("{what}, {name}: {off:e}"));
            }
        }
        println!("  the body's speed across parts from the step's own by {own:.3e} at most");
        assert!(
            nearest > 0.01,
            "{what}: turned it parts by {nearest:e} only"
        );
        if what == "across" {
            assert!(own > 1.0e-4, "{own:e}");
        }
    }
    println!("compared {compared}, red {}", red.len());
    assert_eq!(compared, 2 * (60 + 60 + 10 + 60) * 18);
    assert!(red.is_empty(), "{red:#?}");
}

/// The count of substeps in which the ball is asleep while it touches: 0. Counted by a twin in a
/// world whose time to sleep is never up. A substep slept through would not move the ball as the
/// twin's, and the two would part in the last place at least.
#[test]
fn a_ball_held_for_five_seconds_sleeps_through_no_substep() {
    for substeps in [4, 8] {
        let run = |sleeps: bool| {
            let mut s = Scene::thrown(0.24, substeps, 1.7);
            if !sleeps {
                s.world.set_sleep_config(SleepConfig {
                    time_to_sleep: Fix128::from_int(1_000_000),
                    ..SleepConfig::default()
                });
            }
            let seen = Arc::new(Mutex::new(Vec::new()));
            let watch = Watch {
                body: s.ball,
                seen: Arc::clone(&seen),
            };
            s.world.add_participant_typed(watch).expect("register");
            s.until(|p| p == SplitPlace::Held);
            let mut asleep = 0;
            for _ in 0..300 {
                asleep += usize::from(s.world.is_sleeping(s.ball));
                s.step();
            }
            assert_eq!(s.place(), SplitPlace::Held);
            assert_eq!(s.outside(), None);
            assert_eq!(s.with(|b| b.ledger().others), Fix128::ZERO);
            let seen = seen.lock().expect("one thread").clone();
            (s, asleep, seen)
        };
        let (mut s, asleep, seen) = run(true);
        let (_, never, awake) = run(false);
        assert_eq!(seen.len(), awake.len());
        let slept_through = seen.iter().zip(&awake).filter(|(a, b)| a != b).count();
        println!(
            "{substeps} substeps: {} substeps, {slept_through} slept through in contact, \
             {asleep} frames begun with the ball reported asleep",
            seen.len()
        );
        assert!(seen.len() > 300 * substeps);
        assert_eq!(slept_through, 0);
        // without that the 0 would show nothing
        assert!(asleep > 0, "the world never reported the ball asleep");
        assert_eq!(never, 0);
        // woken by hand nothing changes either
        s.world.wake_body(s.ball);
        s.steps(5);
        assert_eq!(s.outside(), None);
        assert_eq!(s.place(), SplitPlace::Held);
    }
}

/// Every way of pushing a ball that the world knows sets the mark, and none does before the touch.
#[test]
fn a_push_in_contact_marks_and_one_in_the_air_does_not() {
    type Push = fn(&mut Scene);
    let pushes: [(&str, Push); 8] = [
        ("one last place down", |s| {
            s.velocity().y = s.velocity().y - LAST_PLACE;
        }),
        ("one last place up", |s| {
            s.velocity().y = s.velocity().y + LAST_PLACE;
        }),
        ("one last place across", |s| {
            s.velocity().x = LAST_PLACE;
        }),
        ("one last place along", |s| {
            s.velocity().z = LAST_PLACE;
        }),
        ("an impulse", |s| {
            let b = s.ball;
            s.world.bodies[b].apply_impulse(at(0.0, 0.01, 0.0));
        }),
        ("damping", |s| {
            let b = s.ball;
            s.world.bodies[b].linear_damping_rate = fix(0.5);
        }),
        ("another place, by the last bit", |s| {
            let b = s.ball;
            s.world.bodies[b].position.y = s.world.bodies[b].position.y + LAST_PLACE;
        }),
        ("a field", |s| {
            s.world
                .add_force_field(ForceFieldInstance::new(ForceField::Directional {
                    direction: at(0.0, 1.0, 0.0),
                    strength: fix(0.1),
                }));
        }),
    ];
    let mut compared = 0;
    for (what, push) in pushes {
        // while it splits the block
        let mut s = Scene::thrown(0.24, 8, 1.7);
        s.until(|p| p == SplitPlace::In);
        assert_eq!(s.outside(), None);
        push(&mut s);
        s.steps(2);
        let why = s.outside();
        assert!(
            matches!(why, Some(SplitOutside::Pushed | SplitOutside::Aside)),
            "{what}: {why:?}"
        );
        // the first reason stays
        s.steps(60);
        assert_eq!(s.outside(), why, "{what}");
        compared += 1;
    }
    for (what, push) in &pushes[..5] {
        if what.contains("across") {
            continue;
        }
        let mut s = Scene::thrown(0.24, 8, 1.7);
        s.step();
        assert_eq!(s.place(), SplitPlace::Free);
        push(&mut s);
        s.until(|p| p == SplitPlace::Held);
        assert_eq!(s.outside(), None, "{what} in the air");
        compared += 1;
    }
    // at rest, where a push this small moves nothing
    let mut s = Scene::thrown(0.24, 8, 1.7);
    s.until(|p| p == SplitPlace::Held);
    s.steps(90);
    s.velocity().y = s.velocity().y + LAST_PLACE;
    s.step();
    assert_eq!(s.outside(), Some(SplitOutside::Pushed));
    compared += 1;
    assert_eq!(compared, 13);
}

/// A second ball that lands on the first pushes it.
#[test]
fn another_ball_on_top_marks() {
    let mut s = Scene::thrown(0.24, 8, 1.7);
    s.until(|p| p == SplitPlace::Held);
    let place = s.world.bodies[s.ball].position + at(0.0, 2.0 * RADIUS + 0.01, 0.0);
    let other = s.body(place);
    s.steps(30);
    assert_eq!(s.outside(), Some(SplitOutside::Pushed));
    assert!(s.world.bodies[other].position.y > s.world.bodies[s.ball].position.y);
}

/// The length of a substep is free as long as nothing is touched, and may not change after that.
#[test]
fn another_substep_in_contact_marks() {
    for (change, marks) in [
        (Fix128::ZERO, false),
        (LAST_PLACE.double().double().double(), true),
    ] {
        let mut s = Scene::thrown(0.24, 8, 1.7);
        s.until(|p| p == SplitPlace::In);
        s.dt = s.dt + change;
        s.step();
        assert_eq!(
            s.outside(),
            marks.then_some(SplitOutside::Substep),
            "{change:?}"
        );
    }
    let mut s = Scene::thrown(0.24, 8, 1.7);
    s.step();
    s.dt = Fix128::from_ratio(1, 70);
    s.until(|p| p == SplitPlace::Held);
    assert_eq!(s.outside(), None);
}

#[test]
fn faster_than_the_arms_swing_or_off_the_middle_marks() {
    let mut s = Scene::thrown(0.24, 8, 6.0);
    let fastest = arms(&usual(0.24)).fastest(fix(0.19)).to_f64();
    assert!(fastest < 6.0, "{fastest} m/s");
    s.until(|p| p != SplitPlace::Free);
    assert_eq!(s.outside(), Some(SplitOutside::Fast));
    // one last place aside is aside
    let config = usual(0.24);
    for across in [0.001, LAST_PLACE.to_f64()] {
        let mut s = Scene::with_ball(&config, 8, [-0.1, across, 0.0]);
        s.until(|p| p != SplitPlace::Free);
        assert_eq!(s.outside(), Some(SplitOutside::Aside), "{across} m");
    }
}

/// `compared` needs every one of its conditions: each alone turns it to no, and no figure changes
/// that could show it.
#[test]
fn compared_is_said_only_of_the_drops_that_were() {
    let compared = |config: &SplitBlockConfig, substeps: usize, throw: f64, g: f64| {
        let first = arms(config).first_touch().to_f64();
        let mut s = Scene::with_ball(
            config,
            substeps,
            [first - throw * throw / (2.0 * g), 0.0, 0.0],
        );
        s.world.config.gravity = at(0.0, -g, 0.0);
        assert!(!s.with(|b| b.compared()), "before the touch");
        s.until(|p| p != SplitPlace::Free);
        let is = s.with(|b| b.compared());
        (is, s)
    };
    let of = |change: fn(&mut SplitBlockConfig)| {
        let mut c = usual(0.24);
        change(&mut c);
        compared(&c, 8, 1.7, G).0
    };
    assert!(of(|_| ()));
    assert!(compared(&usual(0.20), 8, 1.95, G).0);
    assert!(compared(&usual(0.26), 8, 1.45, G).0);
    let alone: [fn(&mut SplitBlockConfig); 11] = [
        |c| c.arm = fix(0.0101),
        |c| c.width = fix(0.0051),
        |c| c.height = fix(0.301),
        |c| c.notch = fix(0.0083),
        |c| c.notch_depth = fix(0.0151),
        |c| c.cut = fix(0.191),
        |c| c.stiffness = fix(1.83e9),
        |c| c.toughness = fix(381.0),
        |c| c.density = fix(1200.0),
        |c| c.friction = fix(0.19),
        |c| c.friction = fix(0.27),
    ];
    for (n, change) in alone.into_iter().enumerate() {
        assert!(!of(change), "condition {n}");
    }
    assert!(!compared(&usual(0.24), 7, 1.7, G).0);
    assert!(!compared(&usual(0.24), 8, 1.35, G).0);
    assert!(!compared(&usual(0.24), 8, 2.05, G).0);
    assert!(!compared(&usual(0.24), 8, 1.7, 9.8).0);
    // a push takes the word back
    let (is, mut s) = compared(&usual(0.24), 8, 1.7, G);
    assert!(is);
    s.velocity().y = s.velocity().y + LAST_PLACE;
    s.step();
    assert!(!s.with(|b| b.compared()));
    // and a second ball in the same block never has it
    let (_, mut s) = compared(&usual(0.24), 8, 1.7, G);
    s.until(|p| p == SplitPlace::Held);
    let id = s.id(s.ball);
    assert!(s.with(|b| b.remove_ball(id)));
    s.world.remove_body(s.ball);
    let down = arms(&usual(0.24)).first_touch().to_f64() - 1.7 * 1.7 / (2.0 * G);
    s.ball = s.body(at(0.0, TOP - down, 0.0));
    s.list(s.ball).expect("the block is free again");
    s.until(|p| p != SplitPlace::Free);
    assert!(!s.with(|b| b.compared()));
}

#[test]
fn a_refused_step_changes_nothing_and_names_ball_and_reason() {
    let air = || {
        let mut s = Scene::thrown(0.24, 8, 1.7);
        s.step();
        assert_eq!(s.place(), SplitPlace::Free);
        s
    };
    let contact = || {
        let mut s = air();
        s.until(|p| p == SplitPlace::In);
        s
    };
    let mut all = 0;
    let mut check = |mut s: Scene, change: &dyn Fn(&mut Scene), why: SplitReason| {
        change(&mut s);
        assert_eq!(s.refused(), why);
        all += 1;
    };
    // the longest substep is 1/240 s, the shortest 1e-5 s
    check(
        air(),
        &|s| s.dt = Fix128::from_ratio(8, 239),
        SplitReason::Substep,
    );
    check(
        contact(),
        &|s| s.dt = Fix128::from_ratio(8, 100_001),
        SplitReason::Substep,
    );
    // at 1/240 s a friction of 0.5 lets the crack's end be off by more than 3.3 mm, by the closed form
    let rough = |substeps| {
        let mut s = Scene::thrown(0.5, 2 * substeps, 1.7);
        s.step();
        s.world.config.substeps = substeps;
        s
    };
    check(rough(4), &|_| (), SplitReason::Coarse);
    let g = |x: f64, y: f64, z: f64| move |s: &mut Scene| s.world.config.gravity = at(x, y, z);
    check(air(), &g(0.1, -G, 0.0), SplitReason::Gravity);
    check(air(), &g(0.0, -G, 0.1), SplitReason::Gravity);
    check(air(), &g(0.0, G, 0.0), SplitReason::Gravity);
    check(air(), &g(0.0, 0.0, 0.0), SplitReason::Gravity);
    check(air(), &g(0.0, -1000.5, 0.0), SplitReason::Gravity);
    check(contact(), &g(0.0, -1000.5, 0.0), SplitReason::Gravity);
    check(contact(), &g(0.1, -G, 0.0), SplitReason::Gravity);
    let body = |change: fn(&mut RigidBody)| {
        move |s: &mut Scene| {
            let b = s.ball;
            change(&mut s.world.bodies[b]);
        }
    };
    check(
        air(),
        &body(|b| b.gravity_scale = fix(0.5)),
        SplitReason::Scale,
    );
    check(
        contact(),
        &body(|b| b.gravity_scale = Fix128::ONE + LAST_PLACE),
        SplitReason::Scale,
    );
    check(air(), &body(|b| b.inv_mass = fix(4.0)), SplitReason::Ball);
    check(
        air(),
        &body(|b| b.velocity.y = fix(-1000.5)),
        SplitReason::Range,
    );
    check(
        contact(),
        &body(|b| b.velocity.x = fix(1000.5)),
        SplitReason::Range,
    );
    check(
        contact(),
        &body(|b| b.position.y = b.position.y + fix(0.05)),
        SplitReason::Moved,
    );
    check(
        air(),
        &body(|b| b.position.y = fix(TOP - 0.05)),
        SplitReason::Moved,
    );
    check(
        air(),
        &body(|b| b.position.x = fix(4.1e6)),
        SplitReason::Range,
    );
    assert_eq!(all, 18);
    // put back to the last bit it goes on as if nothing had been, and the name says so
    let mut s = contact();
    let (b, place) = (s.ball, s.world.bodies[s.ball].position);
    s.world.bodies[b].position.y = place.y + fix(0.05);
    assert_eq!(s.refused(), SplitReason::Moved);
    let help = SplitReason::Moved.to_string();
    assert!(
        help.contains("put it back") && help.contains("off the list"),
        "{help}"
    );
    s.world.bodies[b].position = place;
    s.step();
    assert_eq!(s.outside(), None);
    // a place the block can't see that far from can't be listed either
    let mut s = Scene::block(&usual(0.24), 8);
    s.ball = s.body(at(4.1e6, TOP, 0.0));
    assert_eq!(s.list(s.ball), Err(SplitBlockError::Place));
    assert_eq!(s.with(|b| b.listed()), None);
}

#[test]
fn a_hand_lets_go_above_the_line_and_in_the_middle_only() {
    let config = usual(0.24);
    let deepest = arms(&config).deepest_by_hand();
    assert!((deepest.to_f64() - 0.0978).abs() < 1.0e-4, "{deepest:?}");
    // listing it there is refused, and nothing is changed
    let mut all = 0;
    for down in [0.098, 0.15, 0.28, 0.29] {
        let mut s = Scene::block(&config, 8);
        s.ball = s.body(at(0.0, TOP - down, 0.0));
        let (bytes, digest) = (s.world.snapshot_world(), s.world.state_digest());
        assert_eq!(s.list(s.ball), Err(SplitBlockError::Deep), "{down} m");
        assert!(bytes == s.world.snapshot_world());
        assert_eq!(digest, s.world.state_digest());
        assert_eq!(s.with(|b| b.listed()), None);
        all += 1;
    }
    // one that was carried there after it was listed above the block, before the first step
    for (down, across, why) in [
        (0.098, 0.0, SplitReason::Deep),
        (0.29, 0.0, SplitReason::Deep),
        (0.05, 0.001, SplitReason::Aside),
    ] {
        let mut s = Scene::with_ball(&config, 8, [-0.1, 0.0, 0.0]);
        let b = s.ball;
        s.world.bodies[b].position = at(across, TOP - down, 0.0);
        assert_eq!(s.refused(), why, "{down} m");
        all += 1;
    }
    // above the line it is taken, splits nothing over its own balance and stays in the law
    for down in [0.0, 0.03, 0.0978] {
        let mut s = Scene::with_ball(&config, 8, [down, 0.0, 0.0]);
        s.steps(30);
        assert_eq!(s.place(), SplitPlace::Held, "{down} m");
        assert_eq!(s.outside(), None, "{down} m");
        all += 1;
    }
    // a second ball is refused by name
    let mut s = Scene::thrown(0.24, 8, 1.7);
    let second = s.body(at(0.5, TOP, 0.0));
    assert_eq!(s.list(second), Err(SplitBlockError::Listed));
    assert_eq!(all, 10);
}

/// The reading for a picture against [`SplitArms::touch`], to the last bit. That is the crate's own
/// contact, so this shows that the right figures come out, not that the contact is right: the tests
/// of the contact do. Off the middle, from the shape alone: with both arms touched they stand as far
/// apart as the ball is off it twice, and with one touched the other isn't bent at all.
#[test]
fn the_arms_are_bent_as_the_contact_says() {
    let (mut compared, mut apart) = (0, 0);
    for (friction, throw) in [(0.24, 1.7), (0.26, 1.4), (0.2, 2.0)] {
        let law = arms(&usual(friction));
        let mut s = Scene::thrown(friction, 1, throw);
        s.dt = Fix128::from_ratio(1, 480);
        for _ in 0..600 {
            s.step();
            let digest = s.world.state_digest();
            let (bend, ball, tip) = s.with(|b| (b.bend(), *b.ball().expect("a ball"), b.tip()));
            assert_eq!(digest, s.world.state_digest());
            let touch = law.touch(ball.down, tip);
            let Some(bend) = bend else {
                let none = matches!(ball.at, SplitPlace::Free | SplitPlace::Through);
                assert!(none || touch.is_none(), "{:?}", ball.at);
                continue;
            };
            let touch = touch.expect("a contact");
            let want = [touch.depth, touch.open, touch.open, touch.arm];
            assert_eq!([bend.depth, bend.left, bend.right, bend.length], want);
            compared += 1;
        }
    }
    let mut alone = [0, 0];
    for (side, off) in [0.003, -0.003].into_iter().enumerate() {
        let mut s = Scene::with_ball(&usual(0.24), 1, [-0.03, off, 0.0]);
        // so short that the ball is seen before it has reached the other arm
        s.dt = Fix128::from_ratio(1, 4800);
        for _ in 0..600 {
            s.step();
            let (bend, across) = s.with(|b| (b.bend(), b.ball().expect("a ball").across));
            let Some(bend) = bend else { continue };
            // off to larger x, that arm is the near one
            let (near, far) = if off > 0.0 {
                (bend.right, bend.left)
            } else {
                (bend.left, bend.right)
            };
            assert!(near > Fix128::ZERO, "{near:?}");
            if far.is_zero() {
                alone[side] += 1;
            } else {
                let wrong = (bend.right - bend.left - across.double()).abs();
                assert!(wrong <= LAST_PLACE.double(), "{wrong:?}");
                apart += 1;
            }
        }
    }
    println!("bent as the contact says: {compared} substeps; off the middle both arms {apart}, one {alone:?}");
    assert!(compared > 900 && apart > 500, "{compared} {apart}");
    assert!(alone.iter().all(|n| *n > 15), "{alone:?}");
}

/// oracle: the same world carried on without saving and loading. Every frame of every way is saved,
/// loaded into a world of its own and carried on; none may be refused.
#[test]
fn a_loaded_world_goes_on_as_if_it_had_not_been_saved() {
    let (mut states, mut through, mut aside) = (0, 0, 0);
    let scenes: [fn() -> Scene; 8] = [
        || Scene::thrown(0.24, 1, 1.7),
        || Scene::thrown(0.20, 1, 2.0),
        || Scene::thrown(0.24, 1, 3.5),
        || Scene::thrown(0.3, 1, 1.7),
        || Scene::with_ball(&usual(0.24), 1, [0.03, 0.0, 0.0]),
        || Scene::with_ball(&usual(0.24), 1, [-0.1, 0.002, 0.0005]),
        || Scene::with_ball(&usual(0.24), 1, [-0.1, 0.05, 0.0]),
        || Scene::with_ball(&usual(0.05), 1, [0.02, 0.0, 0.0]),
    ];
    for (n, scene) in scenes.into_iter().enumerate() {
        let (mut s, mut fresh) = (scene(), scene());
        // one substep a step, so that every substep is a state of its own
        s.dt = Fix128::from_ratio(1, 240);
        fresh.dt = s.dt;
        for i in 0..280 {
            if i == 60 && n == 0 {
                *s.velocity() = at(0.3, 0.4, 0.1);
            }
            let bytes = s.world.snapshot_world();
            fresh
                .world
                .restore_world(&bytes)
                .unwrap_or_else(|e| panic!("scene {n}, substep {i}: {e:?}"));
            assert_eq!(fresh.world.state_digest(), s.world.state_digest());
            s.step();
            fresh.step();
            assert_eq!(
                fresh.world.state_digest(),
                s.world.state_digest(),
                "scene {n}, substep {i}"
            );
            states += 1;
        }
        through += usize::from(s.place() == SplitPlace::Through);
        aside += usize::from(s.outside() == Some(SplitOutside::Aside));
    }
    println!("states {states}, 0 refused, through {through}, aside {aside}");
    assert_eq!(states, 8 * 280);
    assert!(through > 0 && aside > 0);
}

/// Bytes that no step writes: cut off, too long, of another block, or with a number out of place.
#[test]
fn a_state_nobody_reaches_is_refused() {
    let mut s = Scene::thrown(0.24, 8, 1.7);
    s.until(|p| p == SplitPlace::In);
    let bytes = s.state();
    assert_eq!(s.with(|b| b.check_state(&bytes)), Ok(()));
    for cut in [0, 1, 50, bytes.len() - 1] {
        assert!(
            s.with(|b| b.check_state(&bytes[..cut])).is_err(),
            "{cut} bytes"
        );
    }
    let mut longer = bytes.clone();
    longer.push(0);
    assert!(s.with(|b| b.check_state(&longer)).is_err());
    // version, digest of the block, a tip over the cut, a flag that is no flag
    for (place, what) in [(0, "version"), (4, "digest"), (16 + 7, "tip"), (96, "flag")] {
        let mut other = bytes.clone();
        other[place] = 0x7f;
        assert!(s.with(|b| b.check_state(&other)).is_err(), "{what}");
    }
    // a block of other size doesn't take it
    let mut other = Scene::thrown(0.25, 8, 1.7);
    assert!(other.with(|b| b.check_state(&bytes)).is_err());
}

fn energy(s: &mut Scene, fall: &SplitFall) -> f64 {
    s.with(|b| fall.total(b.ball().expect("a ball")).to_f64())
}

/// What was booked adds up over a drop, a second ball falls into the crack the first one left, and a
/// ball taken out leaves what the arms held in `lost`.
#[test]
fn the_books_close_over_two_balls() {
    let mut s = Scene::thrown(0.24, 8, 1.7);
    let fall = SplitFall::new(&arms(&usual(0.24)), fix(G), Fix128::from_ratio(1, 480))
        .expect("within limits");
    // from the first substep in contact to the end
    s.until(|p| p == SplitPlace::In);
    let first = energy(&mut s, &fall);
    s.until(|p| p == SplitPlace::Held);
    let after = energy(&mut s, &fall);
    assert!((first - after).abs() < 1.0e-12, "{first} {after}");
    let (one, tip) = s.with(|b| (b.ledger(), b.tip()));
    let split = 380.0 * 0.005 * (tip.to_f64() - 0.19);
    assert!((one.split.to_f64() - split).abs() < 1.0e-12);
    assert!(tip > fix(0.19));
    // out in the middle of it
    let touch = s.with(|b| {
        let (arms, ball) = (*b.arms().expect("arms"), *b.ball().expect("a ball"));
        arms.touch(ball.down, ball.tip).map(|t| arms.held(&t))
    });
    let store = s.with(|b| b.ball().expect("a ball").store);
    let id = s.id(s.ball);
    assert!(s.with(|b| b.remove_ball(id)));
    assert!(!s.with(|b| b.remove_ball(id)));
    let out = s.with(|b| b.ledger());
    let held = touch.expect("it touches") + store;
    assert!((out.lost - one.lost - held).abs() < fix(1.0e-15));
    assert_eq!(s.with(|b| b.tip()), tip);
    // the second one
    s.world.remove_body(s.ball);
    // slower: with the longer arms 1.7 m/s would be faster than they swing
    let down = arms(&usual(0.24)).first_touch().to_f64() - 1.0 / (2.0 * G);
    s.ball = s.body(at(0.0, TOP - down, 0.0));
    s.list(s.ball).expect("the block is free again");
    s.until(|p| p == SplitPlace::Held);
    let (two, deeper) = s.with(|b| (b.ledger(), b.tip()));
    assert!(deeper >= tip);
    let split = 380.0 * 0.005 * (deeper.to_f64() - 0.19);
    assert!((two.split.to_f64() - split).abs() < 1.0e-12);
    assert!(two.rubbed > out.rubbed);
    assert_eq!(s.outside(), None);
    assert_ne!(two, SplitLedger::default());
}

/// A ball whose body leaves the world is off the list with the next substep.
#[test]
fn a_ball_taken_out_of_the_world_is_off_the_list() {
    let mut s = Scene::thrown(0.24, 8, 1.7);
    s.until(|p| p == SplitPlace::In);
    s.world.remove_body(s.ball);
    s.step();
    assert_eq!(s.with(|b| b.listed()), None);
    assert!(s.with(|b| b.ledger().lost) > Fix128::ZERO);
}

/// Through the block a ball falls on freely and nothing it meets there is a push on the block.
#[test]
fn below_the_block_the_ball_is_the_worlds_again() {
    let mut s = Scene::thrown(0.20, 8, 2.0);
    let floor = RigidBody::new_static(at(0.0, 0.0, 0.0));
    s.world.add_body_with_radius(floor, Fix128::ONE);
    s.until(|p| p == SplitPlace::Through);
    // the speed it left with is handed over in the substep after
    s.step();
    let b = s.world.bodies[s.ball];
    let (world_down, world_speed) = (fix(TOP) - b.position.y, -b.velocity.y);
    s.step();
    let b = s.world.bodies[s.ball];
    // from then on gravity alone: v + g t, and h (v + g h) a substep, added up over 8 of them
    let (h, n) = (s.dt.to_f64() / 8.0, 8.0);
    let speed_after = world_speed.to_f64() + G * s.dt.to_f64();
    let way = h * n * world_speed.to_f64() + G * h * h * n * (n + 1.0) / 2.0;
    assert!((-b.velocity.y.to_f64() - speed_after).abs() < 1.0e-12);
    assert!((TOP - b.position.y.to_f64() - world_down.to_f64() - way).abs() < 1.0e-12);
    s.steps(200);
    assert_eq!(s.outside(), None);
    let b = s.world.bodies[s.ball];
    assert!(
        b.position.y > fix(1.0),
        "it lies on the floor: {:?}",
        b.position
    );
}

/// A ball that slides along the width takes its friction back while it slows down and can be shut
/// in on its way. The step is taken, the ball stops there, the block is outside the law for good,
/// and the mark goes with a copy and with a saved world. The substep is the second one in a separate
/// program of the same step. At 180 substeps a frame the world takes this block.
#[test]
fn a_ball_shut_in_on_the_way_is_marked_for_good() {
    let config = SplitBlockConfig {
        arm: fix(0.004_110_53),
        width: fix(0.010_778_9),
        height: fix(0.371_626_9),
        notch: fix(0.003_905_01),
        notch_depth: fix(0.006_142_37),
        cut: fix(0.071_626_9),
        stiffness: fix(5.4034e10),
        toughness: fix(1083.195),
        density: fix(1190.0),
        strength: fix(1.0e12),
        friction: fix(0.9306),
    };
    let (mass, radius) = (fix(0.013_376_5), fix(0.007_067_17));
    let arms = SplitBlock::new(&config)
        .and_then(|block| block.with_ball(mass, radius))
        .expect("a block within its limits");
    let h = Fix128::from_ratio(1, 60 * 180);
    let fall = SplitFall::new(&arms, fix(G), h).expect("a short substep");
    let scene = |substeps: usize| {
        let mut s = Scene::block(&config, substeps);
        s.dt = h * Fix128::from_int(substeps as i64);
        let down = arms.first_touch() - fix(9.1e-5);
        let place = Vec3Fix::new(Fix128::ZERO, fix(TOP) - down, Fix128::ZERO);
        let mut body = RigidBody::new_dynamic(place, mass);
        body.restitution = Fix128::ZERO;
        body.friction = Fix128::ZERO;
        body.velocity = at(0.0, -1.615, 2.979);
        s.ball = s.world.add_body_with_radius(body, radius);
        let id = s.id(s.ball);
        s.with(|b| b.add_ball(id, mass, radius, place))
            .expect("a ball within its limits");
        s
    };
    // a whole frame is taken
    let mut frame = scene(180);
    frame.step();
    assert_eq!(frame.outside(), Some(SplitOutside::Shut));
    assert_eq!(SplitOutside::Shut.word(), "shut");
    assert!(!frame.with(|b| b.compared()));
    // and substep by substep
    let (mut s, mut fresh) = (scene(1), scene(1));
    s.step();
    assert_eq!(s.outside(), None);
    let first = energy(&mut s, &fall);
    let mut rubbed = s.with(|b| b.ledger().rubbed);
    for n in 2..=60 {
        s.step();
        if n > 2 {
            fresh.step();
            assert!(
                fresh.world.snapshot_world() == s.world.snapshot_world(),
                "substep {n}"
            );
        }
        assert_eq!(s.outside(), Some(SplitOutside::Shut), "substep {n}");
        let after = energy(&mut s, &fall);
        assert!(
            (first - after).abs() < 1.0e-12,
            "substep {n}: {first} {after}"
        );
        let now = s.with(|b| b.ledger().rubbed);
        assert!(now >= rubbed, "substep {n}: heat fell");
        rubbed = now;
        // what is saved and loaded, with a copy of the block put in, goes on the same
        let (bytes, copy) = (s.world.snapshot_world(), s.with(|b| b.clone()));
        fresh.world.restore_world(&bytes).expect("its own snapshot");
        fresh.with(|b| *b = copy);
        assert_eq!(fresh.outside(), Some(SplitOutside::Shut));
        assert_eq!(fresh.world.state_digest(), s.world.state_digest());
    }
}

/// A ball let go by hand at 50 mm in a tough block that hardly rubs: the arms throw it out. In a
/// separate program of the same step it leaves in substep 69 and is back in substep 149.
fn thrown_out() -> Scene {
    let config = SplitBlockConfig {
        cut: fix(0.195),
        toughness: fix(900.0),
        ..usual(0.02)
    };
    let first = arms(&config).first_touch();
    let mut s = Scene::with_ball(&config, 8, [0.05, 0.0, 0.0]);
    for _ in 0..30 {
        s.step();
        if s.with(|b| b.ball().expect("a ball").down) < first - fix(0.01) {
            assert_eq!(s.outside(), None);
            return s;
        }
    }
    panic!("the ball never left the block");
}

/// The law holds for a ball nobody pushes from the first touch on, in the air too. Another length
/// of the substep is free there, another gravity isn't.
#[test]
fn after_a_bounce_a_push_in_the_air_marks_and_another_substep_does_not() {
    type Change = fn(&mut Scene);
    let changes: [(Change, Option<SplitOutside>); 5] = [
        (|_| (), None),
        (|s| s.dt = Fix128::from_ratio(1, 70), None),
        (
            |s| s.velocity().y = s.velocity().y - LAST_PLACE,
            Some(SplitOutside::Pushed),
        ),
        (
            |s| {
                let b = s.ball;
                s.world.bodies[b].position.y = s.world.bodies[b].position.y + LAST_PLACE;
            },
            Some(SplitOutside::Pushed),
        ),
        (
            |s| s.world.config.gravity.y = s.world.config.gravity.y - LAST_PLACE,
            Some(SplitOutside::Gravity),
        ),
    ];
    for (n, (change, mark)) in changes.into_iter().enumerate() {
        let mut s = thrown_out();
        change(&mut s);
        s.step();
        assert_eq!(s.outside(), mark, "change {n}");
        // and back in the block, where it comes to rest
        s.until(|p| p == SplitPlace::Held);
        assert_eq!(s.outside(), mark, "change {n}");
    }
}

/// In the first substep in the air the ball still has the store of two units from the touch. Units
/// that are smaller from then on are a mark too, and no refusal.
#[test]
fn a_change_right_after_leaving_marks_as_the_store_no_longer_fits() {
    let config = SplitBlockConfig {
        cut: fix(0.195),
        toughness: fix(900.0),
        ..usual(0.02)
    };
    let first = arms(&config).first_touch();
    for (shorter, mark) in [
        (true, SplitOutside::Substep),
        (false, SplitOutside::Gravity),
    ] {
        let mut s = Scene::with_ball(&config, 1, [0.05, 0.0, 0.0]);
        s.dt = Fix128::from_ratio(1, 480);
        // a separate program of the same step has it leave in substep 70
        for _ in 0..90 {
            s.step();
            if s.with(|b| b.ball().expect("a ball").down) <= first {
                break;
            }
        }
        let ball = s.with(|b| *b.ball().expect("a ball"));
        assert!(ball.down <= first && ball.store > Fix128::ZERO, "{ball:?}");
        assert_eq!(s.outside(), None);
        if shorter {
            s.dt = Fix128::from_ratio(1, 600);
        } else {
            s.world.config.gravity = at(0.0, -9.0, 0.0);
        }
        s.step();
        assert_eq!(s.outside(), Some(mark));
        s.until(|p| p == SplitPlace::Held);
    }
}

/// Another gravity after the first touch is a mark and no refusal. Each substep closes its books
/// under the gravity it ran with, and no heat comes back.
#[test]
fn another_gravity_after_the_touch_marks_and_the_books_still_close() {
    let mut changed = 0;
    for from in [SplitPlace::In, SplitPlace::Held] {
        let mut s = Scene::thrown(0.24, 1, 1.7);
        s.dt = Fix128::from_ratio(1, 480);
        s.until(|p| p == from);
        assert_eq!(s.outside(), None);
        for g in [9.0, 12.0, 30.0, 1.0, 200.0, 0.5, G] {
            s.world.config.gravity = at(0.0, -g, 0.0);
            let arms = arms(&usual(0.24));
            let fall = SplitFall::new(&arms, fix(g), s.dt).expect("within limits");
            for n in 0..5 {
                let (before, heat) = (energy(&mut s, &fall), s.with(|b| b.ledger().rubbed));
                s.step();
                let after = energy(&mut s, &fall);
                assert!(
                    (before - after).abs() < 1.0e-12,
                    "{g}, {n}: {before} {after}"
                );
                assert!(
                    s.with(|b| b.ledger().rubbed) >= heat - fix(1.0e-15),
                    "{g}, {n}: heat came back"
                );
                assert_eq!(s.outside(), Some(SplitOutside::Gravity), "{g}, {n}");
                if s.place() == SplitPlace::Through {
                    break;
                }
            }
            if s.place() == SplitPlace::Through {
                break;
            }
            changed += 1;
        }
    }
    println!("changes of gravity in contact: {changed}");
    assert!(changed >= 6, "{changed}");
}

/// oracle: `F / W = Γ B (1 + μ / T) / ((1 − μ T) m g)`, `T⁴ (1 + T²) = (3 R / 4)² Γ B / (E I)`, worked
/// out in `f64` by a separate program for four toughnesses. The mark stands from 1 up to 1.006622.
#[test]
fn a_block_near_balance_marks_and_one_just_beyond_does_not() {
    for (toughness, ratio, marks) in [
        (125.911_299_223_521_98, 0.995, false),
        (127.120_900_500_375_43, 1.003, true),
        (127.665_762_024_752_38, 1.0066, true),
        (127.670_303_942_699_8, 1.006_63, false),
    ] {
        let config = SplitBlockConfig {
            toughness: fix(toughness),
            ..usual(0.24)
        };
        let first = arms(&config).first_touch().to_f64();
        let mut s = Scene::with_ball(&config, 8, [first - 0.8 * 0.8 / (2.0 * G), 0.0, 0.0]);
        s.until(|p| p != SplitPlace::Free);
        assert_eq!(
            s.outside(),
            marks.then_some(SplitOutside::Balance),
            "{ratio}"
        );
    }
}

/// A touch whose substep can reach below the line of a hand is marked, and a micrometre of block
/// more isn't. The way of the substep is `h (v + g h)`.
#[test]
fn a_touch_too_near_the_end_marks_and_one_just_above_does_not() {
    let of = |height: f64| SplitBlockConfig {
        height: fix(height),
        cut: fix(0.1),
        toughness: fix(160.0),
        ..usual(0.05)
    };
    // a ball of 2 kg: the usual one would stop too coarsely in so weak a block
    let heavy = |height: f64| {
        SplitBlock::new(&of(height))
            .and_then(|block| block.with_ball(fix(2.0), fix(RADIUS)))
            .expect("within limits")
    };
    let h = 1.0 / 240.0;
    let down = heavy(0.2).first_touch().to_f64() - 0.0005;
    let reach = down + h * (1.0 + G * h);
    let (mut low, mut high) = (0.1201, 0.3);
    for _ in 0..60 {
        let middle = f64::midpoint(low, high);
        if heavy(middle).deepest_by_hand().to_f64() < reach {
            low = middle;
        } else {
            high = middle;
        }
    }
    // a separate program has it at 135.78 mm
    assert!((low - 0.13578).abs() < 1.0e-5, "{low}");
    for (height, marks) in [(low - 1.0e-6, true), (high + 1.0e-6, false)] {
        let mut s = Scene::block(&of(height), 4);
        let place = at(0.0, TOP - down, 0.0);
        s.ball = s
            .world
            .add_body_with_radius(RigidBody::new_dynamic(place, fix(2.0)), fix(RADIUS));
        let id = s.id(s.ball);
        s.with(|b| b.add_ball(id, fix(2.0), fix(RADIUS), place))
            .expect("within limits");
        *s.velocity() = at(0.0, -1.0, 0.0);
        s.step();
        assert_ne!(s.place(), SplitPlace::Free);
        assert_eq!(
            s.outside(),
            marks.then_some(SplitOutside::End),
            "{height} m"
        );
    }
}

/// Every number of a saved state is needed: with any one left out the state is refused, or the world
/// goes on otherwise. Five states together have each number other than 0.
#[test]
fn a_saved_state_without_any_one_of_its_numbers_is_noticed() {
    // thrown into a block that stands off the world's middle
    let plain = || {
        let mut s = Scene::thrown(0.24, 1, 1.7);
        let mut world = PhysicsWorld::new(s.world.config);
        let top = at(0.5, TOP, 0.25);
        let block = SplitBlockParticipant::new(&usual(0.24), top).expect("within limits");
        world.add_participant_typed(block).expect("register");
        s.world = world;
        s.dt = Fix128::from_ratio(1, 480);
        let down = arms(&usual(0.24)).first_touch().to_f64() - 0.1;
        s.ball = s.body(at(0.5, TOP - down, 0.25));
        s.list(s.ball).expect("within limits");
        s.until(|p| p == SplitPlace::In);
        s.step();
        s
    };
    // off the middle, sliding, and pushed
    let aside = || {
        let mut s = Scene::with_ball(&usual(0.24), 1, [-0.1, 0.002, 0.002]);
        s.dt = Fix128::from_ratio(1, 480);
        *s.velocity() = at(0.005, 0.0, -0.01);
        s.until(|p| p == SplitPlace::In);
        s.step();
        s.velocity().y = s.velocity().y - fix(0.1);
        s.step();
        s
    };
    // the substep changed in contact
    let uneven = || {
        let mut s = Scene::thrown(0.24, 1, 1.7);
        s.dt = Fix128::from_ratio(1, 480);
        s.until(|p| p == SplitPlace::In);
        s.dt = Fix128::from_ratio(1, 600);
        s.step();
        s
    };
    // out below, where what was left in the arms is lost
    let through = || {
        let mut s = Scene::thrown(0.20, 8, 2.0);
        s.until(|p| p == SplitPlace::Through);
        s
    };
    // a second ball, after one that was pushed and taken out
    let second = || {
        let mut s = Scene::thrown(0.24, 1, 1.7);
        s.dt = Fix128::from_ratio(1, 480);
        s.until(|p| p == SplitPlace::In);
        s.velocity().y = s.velocity().y - fix(0.1);
        s.steps(20);
        let id = s.id(s.ball);
        assert!(s.with(|b| b.remove_ball(id)));
        let down = arms(&usual(0.24)).first_touch().to_f64() - 0.05;
        s.world.bodies[s.ball].position = at(5.0, TOP, 0.0);
        s.ball = s.body(at(0.0, TOP - down, 0.0));
        s.list(s.ball).expect("the block is free again");
        s.until(|p| p == SplitPlace::In);
        s
    };
    let mut numbers = vec![("balls that touched", 12, 4), ("tip of the block", 16, 16)];
    numbers.extend(
        [
            "split before",
            "rubbed before",
            "lost before",
            "others before",
        ]
        .into_iter()
        .zip([32, 48, 64, 80])
        .map(|(name, from)| (name, from, 16)),
    );
    numbers.extend([
        ("id", 97, 8),
        ("mass", 105, 16),
        ("radius", 121, 16),
        ("place", 137, 1),
    ]);
    let figures = [
        "down",
        "across",
        "along",
        "speed down",
        "speed across",
        "speed along",
        "tip",
        "store",
        "split",
        "rubbed",
        "lost",
        "others",
    ];
    let named = |from: usize| move |(n, name): (usize, &'static str)| (name, from + 16 * n, 16);
    numbers.extend(figures.into_iter().enumerate().map(named(138)));
    numbers.push(("kept or not", 330, 1));
    let kept = [
        "kept speed x",
        "kept speed y",
        "kept speed z",
        "kept place x",
        "kept place y",
        "kept place z",
        "substep",
        "gravity",
    ];
    numbers.extend(kept.into_iter().enumerate().map(named(331)));
    numbers.extend([
        ("uneven", 459, 1),
        ("touched", 460, 1),
        ("mark", 461, 1),
        ("compared", 462, 1),
    ]);
    assert_eq!(numbers.len(), 35);
    assert_eq!(
        numbers.iter().map(|n| n.2).sum::<usize>() + 13,
        463,
        "all but version, digest, flag"
    );

    let mut noticed = vec![0; numbers.len()];
    let scenes: [&dyn Fn() -> Scene; 5] = [&plain, &aside, &uneven, &through, &second];
    for scene in scenes {
        let (mut s, mut twin) = (scene(), scene());
        let (world, state) = (s.world.snapshot_world(), s.state());
        assert_eq!(state.len(), 463);
        s.step();
        let goes_on = s.state();
        for (count, (name, from, long)) in noticed.iter_mut().zip(&numbers) {
            let mut without = state.clone();
            without[*from..from + long].fill(0);
            if without == state {
                continue;
            }
            twin.world.restore_world(&world).expect("its own snapshot");
            let differs = twin.with(|b| {
                let refused = b.check_state(&without).is_err();
                if !refused {
                    b.read_state(&without);
                }
                refused
            }) || twin.world.step(twin.dt).is_err()
                || twin.state() != goes_on;
            if twin.world.fault().is_some() {
                twin.world.clear_fault();
            }
            println!("{name}: noticed {differs}");
            *count += u32::from(differs);
        }
    }
    for (count, (name, ..)) in noticed.iter().zip(&numbers) {
        assert!(*count > 0, "{name} left out is never noticed");
    }
}
