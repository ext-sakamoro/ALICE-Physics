//! Oracles for `soft_block::SoftBlockParticipant`, the soft block as a resident of the world.
//! Every motion is made by `PhysicsWorld::step`; what is expected is written here from the
//! formula, in `f64` or in whole numbers.
//!
//! | what | expected from |
//! |---|---|
//! | fall | `g h² n (n + 1) / 2`, the sum of backward Euler steps |
//! | column under its weight | `ρ g L² / 2E`, edges weighted 2:1:1:2 |
//! | ringing bar | the discrete root of the chain's lowest mode, damping included |
//! | sliding | Coulomb's law summed over steps; a slope just below and just above `μ` |
//! | landing, spin, poke | a separate program in `f64` with dense matrices |
//! | turned block | the same landing seen from another side |
//! | clock | whole numbers |
#![cfg(feature = "std")]
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: f64 closed forms of falls, columns and ringing bars"
)]

use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::soft_block::{
    SoftBlockConfig, SoftBlockError, SoftBlockParticipant, SOFT_BLOCK_MAX_PLACE,
    SOFT_BLOCK_MAX_SPEED, SOFT_BLOCK_PARTICIPANT_KIND,
};
use alice_physics_core::world_participant::{
    Participant, ParticipantFault, StateError, WorldFault,
};
use alice_physics_core::{PhysicsConfig, PhysicsWorld, WorldSnapshotError};
use std::f64::consts::PI;

/// Bytes before the vertices, and of one vertex.
const HEAD: usize = 36;
const VERTEX: usize = 144;
const H: f64 = 1.0 / 60.0;

type V = [f64; 3];

fn f(x: Fix128) -> f64 {
    if x.is_negative() {
        -(-x).to_f64()
    } else {
        x.to_f64()
    }
}

fn fix(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

fn vec3(v: V) -> Vec3Fix {
    Vec3Fix::new(fix(v[0]), fix(v[1]), fix(v[2]))
}

fn plain(v: Vec3Fix) -> V {
    [f(v.x), f(v.y), f(v.z)]
}

fn less(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn frame() -> Fix128 {
    fix(H)
}

/// 1000 kg/m³ and 10⁵ Pa, in cubes of 5 cm, on the ground at 0.
fn block(cubes: [usize; 3]) -> SoftBlockConfig {
    SoftBlockConfig {
        cubes,
        cell: Fix128::from_ratio(1, 20),
        corner: Vec3Fix::ZERO,
        ground: Fix128::ZERO,
        young: Fix128::from_int(100_000),
        poisson: Fix128::from_ratio(3, 10),
        density: Fix128::from_int(1000),
        damping: Fix128::from_ratio(1, 200),
        friction: Fix128::from_ratio(1, 2),
    }
}

/// The block 50 m up.
fn high(cubes: [usize; 3]) -> SoftBlockConfig {
    let corner = Vec3Fix::new(Fix128::ZERO, Fix128::from_int(50), Fix128::ZERO);
    SoftBlockConfig {
        corner,
        ..block(cubes)
    }
}

struct Scene {
    world: PhysicsWorld,
}

impl Scene {
    fn new(config: &SoftBlockConfig, gravity: V) -> Self {
        let mut world = PhysicsWorld::new(PhysicsConfig {
            gravity: vec3(gravity),
            ..PhysicsConfig::default()
        });
        let soft = SoftBlockParticipant::new(config).expect("a block within its limits");
        world.add_participant_typed(soft).expect("register");
        Self { world }
    }

    fn step(&mut self) {
        self.world.step(frame()).expect("nothing here is refused");
    }

    fn steps(&mut self, n: usize) {
        for _ in 0..n {
            self.step();
        }
    }

    fn with<R>(&mut self, look: impl FnOnce(&mut SoftBlockParticipant) -> R) -> R {
        self.world
            .with_participant_mut::<SoftBlockParticipant, _>(0, look)
            .expect("the soft block")
    }

    /// Give every vertex the place and velocity `of` its present place and number.
    fn put(&mut self, of: impl Fn(V, usize) -> (V, V)) {
        self.with(|b| {
            let mut state = payload(b);
            for (n, place) in b.places().map(plain).enumerate().collect::<Vec<_>>() {
                let (place, velocity) = of(place, n);
                for c in 0..3 {
                    put(&mut state, HEAD + VERTEX * n + 16 * c, fix(place[c]));
                    put(
                        &mut state,
                        HEAD + VERTEX * n + 48 + 16 * c,
                        fix(velocity[c]),
                    );
                }
            }
            b.check_state(&state).expect("a state within its limits");
            b.read_state(&state);
        });
    }

    fn places(&mut self) -> Vec<V> {
        self.with(|b| b.places().map(plain).collect())
    }

    fn velocities(&mut self) -> Vec<V> {
        self.with(|b| b.velocities().map(plain).collect())
    }

    fn masses(&mut self) -> Vec<f64> {
        self.with(|b| b.masses().iter().map(|&m| f(m)).collect())
    }

    /// Mean of `values` by mass.
    fn mean(&mut self, values: &[V]) -> V {
        let masses = self.masses();
        let all: f64 = masses.iter().sum();
        let mut mean = [0.0; 3];
        for (m, v) in masses.iter().zip(values) {
            for c in 0..3 {
                mean[c] += m * v[c] / all;
            }
        }
        mean
    }

    fn centre(&mut self) -> V {
        let places = self.places();
        self.mean(&places)
    }

    fn drift(&mut self) -> V {
        let velocities = self.velocities();
        self.mean(&velocities)
    }

    /// Angular momentum about the centre of mass.
    fn spin(&mut self) -> V {
        let centre = self.centre();
        let (places, velocities, masses) = (self.places(), self.velocities(), self.masses());
        let mut sum = [0.0; 3];
        for ((x, v), m) in places.iter().zip(&velocities).zip(&masses) {
            let l = cross(less(*x, centre), *v);
            for c in 0..3 {
                sum[c] += m * l[c];
            }
        }
        sum
    }

    fn lowest(&mut self) -> f64 {
        let places = self.places();
        places.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min)
    }

    /// The fastest vertex up or down, and the speed of the centre of mass along the ground.
    fn creep(&mut self) -> (f64, f64) {
        let up = |m: f64, v: &V| v[1].abs().max(m);
        let up = self.velocities().iter().fold(0.0, up);
        let drift = self.drift();
        (up, drift[0].hypot(drift[2]))
    }

    fn fastest(&mut self) -> f64 {
        let velocities = self.velocities();
        velocities.iter().flatten().fold(0.0, |m, v| v.abs().max(m))
    }
}

fn payload(b: &SoftBlockParticipant) -> Vec<u8> {
    let mut out = Vec::new();
    b.write_state(&mut out);
    out
}

fn put(state: &mut [u8], at: usize, x: Fix128) {
    state[at..at + 8].copy_from_slice(&x.hi.to_le_bytes());
    state[at + 8..at + 16].copy_from_slice(&x.lo.to_le_bytes());
}

/// `v` turned by 0.5 about z, then by 0.4 about x.
fn tilted(v: V) -> V {
    let ((sz, cz), (sx, cx)) = (0.5_f64.sin_cos(), 0.4_f64.sin_cos());
    let [x, y] = [cz * v[0] - sz * v[1], sz * v[0] + cz * v[1]];
    [x, cx * y - sx * v[2], sx * y + cx * v[2]]
}

/// Put the block down tilted, its middle over the origin, its lowest vertex at `low`.
fn tilt(s: &mut Scene, low: f64, velocity: V) {
    let places = s.places();
    let mut middle = [0.0; 3];
    for p in &places {
        for c in 0..3 {
            middle[c] += p[c] / places.len() as f64;
        }
    }
    let turned = |p: V| tilted(less(p, middle));
    let least = places
        .iter()
        .map(|&p| turned(p)[1])
        .fold(f64::INFINITY, f64::min);
    s.put(|p, _| {
        let t = turned(p);
        ([t[0], t[1] - least + low, t[2]], velocity)
    });
}

const G: f64 = 9.81;
const DOWN: V = [0.0, -G, 0.0];

/// oracle: backward Euler falls `g h² n (n + 1) / 2` in `n` steps, and goes on sideways at the
/// speed it has. The bound: a step's solve is off by at most the rounding of its band, here far
/// below 10⁻¹², so 60 steps stay below 10⁻⁹.
#[test]
fn a_tilted_block_falls_as_the_sum_of_its_steps() {
    let mut s = Scene::new(&high([2, 1, 3]), DOWN);
    tilt(&mut s, 60.0, [1.5, 2.0, -0.5]);
    let start = s.centre();
    for n in 1..=60 {
        s.step();
        let t = f64::from(n) * H;
        let fall = G * H * H * f64::from(n) * f64::from(n + 1) / 2.0;
        let due = [
            start[0] + 1.5 * t,
            start[1] + 2.0 * t - fall,
            start[2] - 0.5 * t,
        ];
        let now = s.centre();
        for c in 0..3 {
            assert!((now[c] - due[c]).abs() < 1e-9, "step {n}: {now:?} {due:?}");
        }
    }
    let drift = s.drift();
    assert!((drift[1] - (2.0 - G)).abs() < 1e-9, "{drift:?}");
}

/// A block that nothing touches keeps its bits: its edges are the cell exactly and `F` is one,
/// also for a cell that is no short binary fraction.
#[test]
fn a_block_left_alone_keeps_its_bits() {
    for cell in [
        Fix128::from_ratio(1, 20),
        fix(0.1) / Fix128::from_int(3),
        fix(0.007),
        Fix128::ONE,
    ] {
        let config = SoftBlockConfig {
            cell,
            corner: vec3([0.3, 7.1, -12.7]),
            ..block([3, 1, 2])
        };
        let mut s = Scene::new(&config, [0.0; 3]);
        let before = s.with(|b| b.places().collect::<Vec<_>>());
        s.steps(5);
        assert_eq!(s.with(|b| b.places().collect::<Vec<_>>()), before);
        assert_eq!(s.with(|b| b.steps()), 5);
        assert!(s.with(|b| b.velocities().all(|v| v == Vec3Fix::ZERO)));
    }
}

/// The same landing far from the origin, over a ground at another height, bit for bit.
#[test]
fn a_landing_is_the_same_everywhere() {
    let run = |away: [i64; 3]| {
        let away = Vec3Fix::new(
            Fix128::from_int(away[0]),
            Fix128::from_int(away[1]),
            Fix128::from_int(away[2]),
        );
        let corner = Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(1, 64), Fix128::ZERO);
        let config = SoftBlockConfig {
            corner: corner + away,
            ground: away.y,
            ..block([1, 2, 2])
        };
        let mut s = Scene::new(&config, [1.0, -9.0, 0.5]);
        s.with(|b| {
            b.poke(
                corner + away,
                Fix128::from_ratio(1, 50),
                vec3([2.0, -5.0, 1.0]),
            )
        })
        .expect("a poke at a corner");
        s.steps(40);
        s.with(|b| b.places().map(|p| p - away).collect::<Vec<_>>())
    };
    assert_eq!(run([0, 0, 0]), run([700, -300, 999]));
}

/// oracle: `ρ g L² / 2E` for a standing column without cross contraction. The four edges along it
/// carry 2, 1, 1 and 2 of the six tetrahedra around a cube, so the mean goes by these weights.
#[test]
fn a_column_is_shortened_by_its_weight() {
    let config = SoftBlockConfig {
        young: Fix128::from_int(1_000_000),
        poisson: Fix128::ZERO,
        friction: Fix128::ZERO,
        ..block([1, 6, 1])
    };
    let mut s = Scene::new(&config, DOWN);
    s.steps(400);
    // without friction it keeps the 4.6·10⁻⁸ rad/s about the vertical that the first ten steps
    // give it (the rotations are frozen over a step), so its vertices do not all stop; it neither
    // sinks nor slides
    let (up, along) = s.creep();
    assert!(up < 1e-9 && along < 1e-9, "{up} {along}");
    let places = s.places();
    let length = |x: usize, z: usize| {
        let at = |y: usize| {
            let n = SoftBlockParticipant::new(&config)
                .expect("block")
                .vertex([x, y, z]);
            places[n.expect("a vertex")][1]
        };
        at(6) - at(0)
    };
    let mean = (2.0 * length(0, 0) + length(0, 1) + length(1, 0) + 2.0 * length(1, 1)) / 6.0;
    let due = 1000.0 * G * 0.3 * 0.3 / (2.0 * 1e6);
    let ratio = (0.3 - mean) / due;
    // strain at the foot is ρ g L / E = 3e-3
    assert!((ratio - 1.0).abs() < 3e-3, "{ratio}");
    // and the ground carries the weight
    let push: f64 = s.with(|b| b.pushes().map(|p| f(p.y)).sum());
    let weight = 1000.0 * 6.0 * 0.05_f64.powi(3) * G;
    assert!((push / weight - 1.0).abs() < 1e-9, "{push} {weight}");
}

/// The rest that the landing and the column ask for is not blind: a creep of 10⁻⁷ m/s of the
/// whole block or of one vertex is over it.
#[test]
fn a_planted_creep_is_not_taken_for_rest() {
    let creep = |of: fn(usize) -> V| {
        let mut s = Scene::new(&block([1, 2, 1]), DOWN);
        s.steps(400);
        let (up, along) = s.creep();
        assert!(s.fastest() < 1e-9 && up < 1e-9 && along < 1e-9);
        s.put(|p, n| (p, of(n)));
        let (up, along) = s.creep();
        (s.fastest() >= 1e-9, up >= 1e-9, along >= 1e-9)
    };
    assert_eq!(creep(|_| [1e-7, 0.0, 0.0]), (true, false, true));
    assert_eq!(creep(|_| [0.0, 0.0, -1e-7]), (true, false, true));
    assert_eq!(creep(|_| [0.0, -1e-7, 0.0]), (true, true, false));
    let one = |n| [0.0, if n == 5 { -1e-7 } else { 0.0 }, 0.0];
    assert_eq!(creep(one), (true, true, false));
}

/// oracle: a free bar without cross contraction is a chain of planes; its lowest mode has
/// `ω² = 4E / (ρ cell²) sin²(π / 2n)`, and backward Euler with the damping `β` takes
/// `v' (1 + (h² + β h) ω²) = v − h ω² a`, `a' = a + h v'`. The end planes carry their mass
/// unevenly over their corners, which is left out: 2·10⁻³ with 16 cubes, by a dense program.
#[test]
fn a_bar_rings_and_dies_out_as_its_lowest_mode() {
    for (young, damping) in [
        (10_000_i64, 0.0),
        (10_000, 0.01),
        (100_000, 0.0),
        (100_000, 0.01),
    ] {
        let n = 16_usize;
        let config = SoftBlockConfig {
            young: Fix128::from_int(young),
            poisson: Fix128::ZERO,
            damping: fix(damping),
            ..high([1, 1, n])
        };
        let mut s = Scene::new(&config, [0.0; 3]);
        let length = 0.05 * n as f64;
        let shape: Vec<f64> = s
            .places()
            .iter()
            .map(|p| (PI * p[2] / length).cos())
            .collect();
        let rest = s.places();
        s.put(|p, i| (p, [0.0, 0.0, 1e-3 * shape[i]]));
        let masses = s.masses();
        let weigh = |of: &dyn Fn(usize) -> f64| -> f64 {
            (0..masses.len())
                .map(|i| masses[i] * shape[i] * of(i))
                .sum()
        };
        let norm = weigh(&|i| shape[i]);
        let w2 = 4.0 * young as f64 / (1000.0 * 0.05 * 0.05) * (PI / 2.0 / n as f64).sin().powi(2);
        let (mut a, mut v, mut most, mut off) = (0.0_f64, 1e-3_f64, 0.0_f64, 0.0_f64);
        for _ in 0..60 {
            s.step();
            v = (v - H * w2 * a) / (1.0 + (H * H + damping * H) * w2);
            a += H * v;
            let places = s.places();
            let seen = weigh(&|i| places[i][2] - rest[i][2]) / norm;
            most = most.max(a.abs());
            off = off.max((seen - a).abs());
        }
        assert!(off < 4e-3 * most, "{young} {damping}: {off} of {most}");
    }
}

/// oracle: Coulomb's law in steps of `h`: the speed falls by `μ g h` a step, the way is the sum.
/// A block leans while it slides, so 5 % either way.
#[test]
fn a_sliding_block_stops_where_coulomb_says() {
    let mut s = Scene::new(&block([2, 2, 2]), DOWN);
    s.steps(60);
    let start = s.centre();
    s.put(|p, _| (p, [1.0, 0.0, 0.0]));
    s.steps(60);
    let (mut speed, mut due) = (1.0_f64, 0.0);
    while speed > 0.0 {
        speed = (speed - 0.5 * G * H).max(0.0);
        due += speed * H;
    }
    let gone = s.centre()[0] - start[0];
    assert!((gone / due - 1.0).abs() < 0.05, "{gone} {due}");
    assert!(s.fastest() < 1e-3, "{}", s.fastest());
}

/// oracle: gravity leaning by `0.95 μ` moves nothing for good, by `1.05 μ` it speeds the block up
/// by the `0.05 μ g` that are left.
#[test]
fn a_slope_below_the_friction_holds_and_one_above_does_not() {
    let along = |share: f64| [0.6 * share * 0.5 * G, -G, 0.8 * share * 0.5 * G];
    let mut held = Scene::new(&block([2, 1, 2]), along(0.95));
    held.steps(60);
    let start = held.centre();
    held.steps(120);
    let end = held.centre();
    assert!(dot(less(end, start), less(end, start)).sqrt() < 1e-4);
    let mut slides = Scene::new(&block([2, 1, 2]), along(1.05));
    slides.steps(60);
    let from = slides.drift();
    slides.steps(120);
    let gain = less(slides.drift(), from);
    let due = 0.05 * 0.5 * G * 2.0;
    assert!((gain[0] / (0.6 * due) - 1.0).abs() < 0.02, "{gain:?}");
    assert!((gain[2] / (0.8 * due) - 1.0).abs() < 0.02, "{gain:?}");
}

/// Without friction nothing slows a block down.
#[test]
fn without_friction_a_block_slides_on() {
    let config = SoftBlockConfig {
        friction: Fix128::ZERO,
        ..block([1, 1, 2])
    };
    let mut s = Scene::new(&config, DOWN);
    s.steps(60);
    s.put(|p, _| (p, [0.5, 0.0, 0.25]));
    let start = s.centre();
    s.steps(60);
    let gone = less(s.centre(), start);
    assert!(
        (gone[0] - 0.5).abs() < 1e-9 && (gone[2] - 0.25).abs() < 1e-9,
        "{gone:?}"
    );
}

/// oracle: a separate program in `f64` (dense matrices, singular values for the rotations, its own
/// contact loop) with the same start: places after 5, 20, 60 and 240 steps. The figures hold for
/// 30 sweeps in the order in which the vertices are numbered here: at step 20 that is 0.6·10⁻⁶ m
/// from the answer of finished sweeps, and sweeps in the order x, y, z move the middle by
/// 0.8·10⁻⁶ m.
#[test]
fn a_tilted_landing_follows_the_dense_program() {
    let config = SoftBlockConfig {
        cell: fix(0.04),
        young: Fix128::from_int(30_000),
        density: Fix128::from_int(800),
        damping: fix(0.004),
        friction: fix(0.4),
        ..block([1, 2, 2])
    };
    let mut s = Scene::new(&config, DOWN);
    tilt(&mut s, 0.002, [0.7, -3.0, 0.2]);
    // (steps, centre of mass, first vertex, last vertex)
    let due: [(usize, V, V, V); 4] = [
        (
            5,
            [
                0.02340408714396392,
                0.04207409052750295,
                -0.02058810342487896,
            ],
            [0.005986251948849492, 0.0, -0.05959770335628016],
            [0.04083472792007172, 0.0845587912844491, 0.01861785582679932],
        ),
        (
            20,
            [
                0.033717756332259124,
                0.039542736663301825,
                -0.030370569860418285,
            ],
            [
                0.012361975576415628,
                2.9376618733076287e-08,
                -0.0695651414000743,
            ],
            [
                0.05515652253404842,
                0.07922770785464472,
                0.008826071410223698,
            ],
        ),
        (
            60,
            [
                0.03419228353297642,
                0.03951433615769337,
                -0.03043482327981579,
            ],
            [0.012322882810082522, 0.0, -0.0695852167904797],
            [
                0.05613529443460124,
                0.07905702452355905,
                0.008697776414757765,
            ],
        ),
        (
            240,
            [
                0.034192283480313855,
                0.03951433615862946,
                -0.030434823269424673,
            ],
            [0.012322882810209016, 0.0, -0.06958521679065126],
            [
                0.05613529431972292,
                0.07905702453560307,
                0.008697776439937277,
            ],
        ),
    ];
    let mut taken = 0;
    for (n, centre, first, last) in due {
        s.steps(n - taken);
        taken = n;
        let places = s.places();
        for (seen, due) in [(s.centre(), centre), (places[0], first), (places[17], last)] {
            let off = less(seen, due);
            assert!(dot(off, off).sqrt() < 1e-9, "step {n}: {seen:?} {due:?}");
        }
    }
    // it lies still and the ground carries it
    assert!(s.fastest() < 1e-9, "{}", s.fastest());
    let push: f64 = s.with(|b| b.pushes().map(|p| f(p.y)).sum());
    assert!((push - 2.009088).abs() < 1e-9, "{push}");
}

/// oracle: the same program. The rotations are frozen over a step, so the spin is not kept; this
/// pins how much of it goes, and that momentum stays.
#[test]
fn a_spinning_block_loses_as_much_spin_as_the_dense_program() {
    let mut s = Scene::new(&high([2, 2, 2]), [0.0; 3]);
    let middle = [0.05, 50.05, 0.05];
    s.put(|p, _| (p, cross([0.0, 0.0, 20.0], less(p, middle))));
    let (start, drift) = (s.spin(), s.drift());
    s.steps(60);
    let end = s.spin().map(|l| l / start[2]);
    let due = [
        -0.08698705000292417,
        -0.08969332675466127,
        0.9984600917682622,
    ];
    for c in 0..3 {
        assert!((end[c] - due[c]).abs() < 1e-9, "{end:?}");
    }
    let off = less(s.drift(), drift);
    assert!(dot(off, off).sqrt() < 1e-12, "{off:?}");
}

/// oracle: the same program: a poke of 10 m/s at one corner in the air costs a single soft cube
/// half of its spin. The poke itself adds the momentum of the vertices it reaches.
#[test]
fn a_poke_adds_its_momentum_and_half_of_its_spin_goes() {
    let config = SoftBlockConfig {
        cell: Fix128::from_ratio(1, 10),
        young: Fix128::from_int(10_000),
        poisson: Fix128::from_ratio(9, 20),
        ..high([1, 1, 1])
    };
    let mut s = Scene::new(&config, [0.0; 3]);
    let corner = vec3([0.1, 50.1, 0.1]);
    let poked = s.with(|b| b.poke(corner, fix(0.05), vec3([10.0, -10.0, 10.0])));
    assert_eq!(poked, Ok(1));
    // the far corner of the cube has six of its 24 quarters of a tetrahedron
    let drift = s.drift();
    for (seen, due) in drift.iter().zip([2.5, -2.5, 2.5]) {
        assert!((seen - due).abs() < 1e-12, "{drift:?}");
    }
    let start = s.spin();
    s.steps(60);
    let end = s.spin();
    let kept = (dot(end, end) / dot(start, start)).sqrt();
    assert!((kept - 0.4815377629968812).abs() < 1e-9, "{kept}");
    let off = less(s.drift(), drift);
    assert!(dot(off, off).sqrt() < 1e-12, "{off:?}");
}

/// Seen from another side the same landing is the same landing. The start is turned, not the
/// mesh, whose tetrahedra lean one way.
#[test]
fn a_quarter_turn_about_the_vertical_turns_the_answer() {
    let config = block([1, 2, 3]);
    let run = |turn: bool| {
        let quarter = |v: V| if turn { [v[2], v[1], -v[0]] } else { v };
        let gravity = quarter([1.0, -G, 0.5]);
        let mut s = Scene::new(&config, gravity);
        tilt(&mut s, 0.002, [0.7, -4.0, 0.2]);
        s.put(|p, _| (quarter(p), quarter([0.7, -4.0, 0.2])));
        s.steps(90);
        s.places()
    };
    let (straight, turned) = (run(false), run(true));
    for (a, b) in straight.iter().zip(&turned) {
        let off = less([a[2], a[1], -a[0]], *b);
        assert!(dot(off, off).sqrt() < 1e-9, "{a:?} {b:?}");
    }
}

/// A block pressed flat and one with a corner pushed through its middle come back to their shape:
/// every edge along an axis of the mesh has its length again.
#[test]
fn flat_and_turned_in_elements_come_back() {
    let config = high([2, 2, 2]);
    let edges = |s: &mut Scene| {
        let places = s.places();
        let number = SoftBlockParticipant::new(&config).expect("block");
        let mut worst = 0.0_f64;
        for c in 0..27 {
            let at = [c % 3, c / 3 % 3, c / 9];
            for axis in 0..3 {
                let mut next = at;
                next[axis] += 1;
                let Some(b) = number.vertex(next) else {
                    continue;
                };
                let a = number.vertex(at).expect("a vertex");
                let edge = less(places[b], places[a]);
                worst = worst.max((dot(edge, edge).sqrt() / 0.05 - 1.0).abs());
            }
        }
        worst
    };
    let mut flat = Scene::new(&config, [0.0; 3]);
    flat.put(|p, _| ([p[0], 50.05, p[2]], [0.0; 3]));
    assert!(edges(&mut flat) > 0.99);
    flat.steps(240);
    assert!(edges(&mut flat) < 1e-3, "{}", edges(&mut flat));
    let mut through = Scene::new(&config, [0.0; 3]);
    let corner = through.with(|b| b.vertex([2, 2, 2])).expect("a corner");
    through.put(|p, n| {
        let q = if n == corner { [0.02, 50.02, 0.03] } else { p };
        (q, [0.0; 3])
    });
    assert!(edges(&mut through) > 0.5);
    through.steps(240);
    assert!(edges(&mut through) < 1e-3, "{}", edges(&mut through));
}

/// How deep blocks get, dropped tilted at 3 and 8 m/s: a block one cube thick takes all its
/// vertices and stays at the ground, a thicker one takes as many as its largest face has.
#[test]
fn the_depth_of_a_landing_is_what_the_doc_says() {
    let deepest = |cubes: [usize; 3], speed: f64| {
        let longest = cubes.iter().copied().fold(0, usize::max) as f64;
        let config = SoftBlockConfig {
            cell: fix(0.1 / longest),
            young: Fix128::from_int(10_000),
            ..block(cubes)
        };
        let mut s = Scene::new(&config, DOWN);
        tilt(&mut s, 0.002, [1.0, -speed, 0.0]);
        let mut deepest = 0.0_f64;
        for _ in 0..120 {
            s.step();
            deepest = deepest.max(-s.lowest());
        }
        // back on the ground
        assert!(
            s.lowest() > -1e-4 * 0.1 / longest,
            "{cubes:?} {}",
            s.lowest()
        );
        deepest * longest / 0.1
    };
    for cubes in [[1, 1, 1], [4, 1, 1], [6, 1, 1], [3, 2, 1], [1, 2, 4]] {
        for speed in [3.0, 8.0] {
            let depth = deepest(cubes, speed);
            println!("DEPTH|{cubes:?}|{speed}|{depth:.4}");
            assert!(depth < 0.05, "{cubes:?} at {speed}: {depth}");
        }
    }
    for (cubes, most) in [([2, 2, 2], [0.05, 0.75]), ([4, 2, 2], [0.1, 1.6])] {
        for (speed, most) in [3.0, 8.0].into_iter().zip(most) {
            let depth = deepest(cubes, speed);
            println!("DEPTH|{cubes:?}|{speed}|{depth:.4}");
            assert!(depth < most, "{cubes:?} at {speed}: {depth}");
        }
    }
}

/// oracle: whole numbers. World steps of 1/60 s take one step each; others the whole steps that
/// fit into the time there was.
#[test]
fn the_clock_takes_any_frame_and_loses_nothing() {
    let raw = |x: Fix128| (i128::from(x.hi) << 64) | i128::from(x.lo);
    let tick = raw(SoftBlockParticipant::clock_step());
    assert_eq!(raw(frame()), tick);
    let mut s = Scene::new(&high([1, 1, 1]), DOWN);
    for n in 1..=50 {
        s.step();
        assert_eq!(s.with(|b| (b.steps(), b.owed())), (n, Fix128::ZERO));
    }
    let mut time = 50 * tick;
    for frame in [0.02, 0.001, 0.05, 1.0 / 60.0, 0.016, 0.0333, 1e-9, 0.1] {
        let frame = fix(frame);
        s.world.step(frame).expect("a frame");
        time += raw(frame);
        let (steps, owed) = s.with(|b| (b.steps(), b.owed()));
        assert_eq!(i128::from(steps), time / tick);
        assert_eq!(raw(owed), time % tick);
    }
}

/// The motion depends on the number of steps, not on how the time was cut.
#[test]
fn two_frames_in_one_are_two_frames() {
    let run = |frames: usize, frame: Fix128| {
        let mut s = Scene::new(&block([1, 2, 1]), DOWN);
        tilt(&mut s, 0.01, [0.0, -2.0, 1.0]);
        for _ in 0..frames {
            s.world.step(frame).expect("a frame");
        }
        s.with(|b| payload(b))
    };
    assert_eq!(run(40, frame()), run(20, frame().double()));
}

#[test]
fn a_step_that_cannot_be_taken_changes_nothing() {
    let refused = |config: &SoftBlockConfig, gravity: V, speed: f64, dt: Fix128, limit: u64| {
        let mut s = Scene::new(config, gravity);
        s.put(|p, _| (p, [speed, 0.0, 0.0]));
        let soft = s.with(|b| b.clone().with_step_limit(limit));
        s.with(|b| *b = soft);
        let before = s.with(|b| payload(b));
        s.world.step(dt).expect_err("refused");
        let fault = s.world.fault();
        assert!(
            matches!(
                fault,
                Some(WorldFault::Participant {
                    fault: ParticipantFault::OutOfRange,
                    ..
                })
            ),
            "{fault:?}"
        );
        s.world.clear_fault();
        assert_eq!(s.with(|b| payload(b)), before);
    };
    let config = high([1, 1, 2]);
    // three steps with a limit of two, and a time past counting
    refused(&config, DOWN, 0.0, frame() * Fix128::from_int(3), 2);
    refused(&config, DOWN, 0.0, Fix128::from_int(i64::MAX), u64::MAX);
    // 1000 kg/m³ · g · 0.1 m over 5·10⁴ Pa
    refused(&config, [0.0, -500.1, 0.0], 0.0, frame(), 1);
    refused(&config, [300.0, 0.0, 401.0], 0.0, frame(), 1);
    refused(&config, [0.0, 1000.5, 0.0], 0.0, frame(), 1);
    // over the speed limit in the second of two steps: the first is taken back too
    refused(
        &config,
        [30.0, 0.0, 0.0],
        1000.0 - 0.75,
        frame().double(),
        2,
    );
}

#[test]
fn the_weight_limit_stands_at_half_of_the_stiffness() {
    // 1000 · g · 0.1 = 5·10⁴ at g = 500
    let soft = SoftBlockParticipant::new(&block([1, 2, 1])).expect("block");
    let under = |g: V| soft.check_weight(vec3(g));
    assert_eq!(under([0.0, -499.99, 0.0]), Ok(()));
    assert_eq!(under([0.0, -500.01, 0.0]), Err(SoftBlockError::Weight));
    // the longest side counts, whichever way it lies, and the length of the gravity
    assert_eq!(under([299.9, 0.0, 399.9]), Ok(()));
    assert_eq!(under([300.1, 0.0, 400.1]), Err(SoftBlockError::Weight));
    let extreme = Vec3Fix::new(Fix128::from_raw(i64::MIN, 0), Fix128::ZERO, Fix128::ZERO);
    assert_eq!(soft.check_weight(extreme), Err(SoftBlockError::Weight));
}

/// The outer skin: closed, one way round, around the whole volume.
#[test]
fn the_surface_is_closed_and_faces_out() {
    for cubes in [[1, 1, 1], [2, 1, 3], [3, 4, 2]] {
        let config = SoftBlockConfig {
            cell: Fix128::ONE,
            ..block(cubes)
        };
        let soft = SoftBlockParticipant::new(&config).expect("block");
        let places: Vec<V> = soft.places().map(plain).collect();
        let surface = soft.surface();
        let [a, b, c] = cubes;
        assert_eq!(surface.len(), 4 * (a * b + b * c + c * a));
        let mut open = std::collections::BTreeSet::new();
        let mut volume = 0.0;
        for [p, q, r] in surface {
            for (from, to) in [(p, q), (q, r), (r, p)] {
                if !open.remove(&(to, from)) {
                    assert!(open.insert((from, to)), "edge {from} {to} twice");
                }
            }
            volume += dot(places[p], cross(places[q], places[r])) / 6.0;
        }
        assert!(open.is_empty(), "{cubes:?}: {open:?}");
        assert!((volume - (a * b * c) as f64).abs() < 1e-9, "{volume}");
        let mass: f64 = soft.masses().iter().map(|&m| f(m)).sum();
        assert!((mass - 1000.0 * volume).abs() < 1e-9, "{mass}");
        assert_eq!(soft.vertex([a, b, c + 1]), None);
        assert_eq!(soft.kind(), SOFT_BLOCK_PARTICIPANT_KIND);
    }
}

/// A block with everything at an unusual value, on its way down.
fn mixed() -> (SoftBlockConfig, V) {
    let config = SoftBlockConfig {
        cubes: [2, 3, 1],
        cell: Fix128::from_ratio(1, 30),
        corner: vec3([0.1, 0.55, -0.2]),
        ground: Fix128::from_ratio(1, 2),
        young: Fix128::from_int(40_000),
        poisson: Fix128::from_ratio(2, 5),
        density: Fix128::from_int(700),
        damping: Fix128::from_ratio(1, 300),
        friction: Fix128::from_ratio(3, 5),
    };
    (config, [0.7, -9.0, 0.3])
}

fn mixed_scene() -> Scene {
    let (config, gravity) = mixed();
    let mut s = Scene::new(&config, gravity);
    s.with(|b| b.poke(vec3([0.1, 0.6, -0.2]), fix(0.06), vec3([1.0, -2.0, 0.5])))
        .expect("a poke");
    s
}

#[test]
fn a_restored_block_runs_on_bit_for_bit() {
    let uneven = Fix128::from_ratio(1, 50);
    let mut a = mixed_scene();
    for _ in 0..20 {
        a.world.step(uneven).expect("a frame");
    }
    assert!(!a.with(|b| b.owed()).is_zero(), "with time owed");
    let pushed = a.with(|b| b.pushes().filter(|p| p.y > Fix128::ZERO).count());
    assert!(pushed > 0, "on the ground");
    let snap = a.world.snapshot_world();
    let (config, gravity) = mixed();
    let mut b = Scene::new(&config, gravity);
    b.world.restore_world(&snap).expect("restore");
    for _ in 0..40 {
        a.world.step(uneven).expect("a frame");
        b.world.step(uneven).expect("a frame");
        assert_eq!(a.world.snapshot_world(), b.world.snapshot_world());
    }
}

/// Changed on purpose only.
#[test]
fn a_block_ends_on_the_pinned_digest() {
    let mut s = mixed_scene();
    s.steps(90);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.with(|b| payload(b)) {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    println!("payload digest {h:#018x}");
    assert_eq!(h, 0xb1ad_eec2_0d0d_6565, "{h:#018x}");
}

#[test]
fn every_setting_is_in_the_digest() {
    let (own, gravity) = mixed();
    let digest = |c: &SoftBlockConfig| {
        payload(&SoftBlockParticipant::new(c).expect("within the limits"))[4..12].to_vec()
    };
    type Change = fn(&mut SoftBlockConfig);
    let changes: [(&str, Change); 9] = [
        ("cubes", |c| c.cubes = [2, 1, 3]),
        ("one cube more", |c| c.cubes = [2, 3, 2]),
        ("cell", |c| c.cell = Fix128::from_ratio(1, 31)),
        ("ground", |c| c.ground = Fix128::from_ratio(1, 3)),
        ("young", |c| c.young = Fix128::from_int(40_001)),
        ("poisson", |c| c.poisson = Fix128::ZERO),
        ("density", |c| c.density = Fix128::from_int(701)),
        ("damping", |c| c.damping = Fix128::ZERO),
        ("friction", |c| c.friction = Fix128::ONE),
    ];
    let mut seen = vec![digest(&own)];
    let mut s = mixed_scene();
    s.steps(5);
    let snap = s.world.snapshot_world();
    for (name, change) in changes {
        let mut c = own;
        change(&mut c);
        assert!(!seen.contains(&digest(&c)), "{name}");
        seen.push(digest(&c));
        let mut other = Scene::new(&c, gravity);
        let before = other.world.snapshot_world();
        assert!(
            matches!(
                other.world.restore_world(&snap),
                Err(WorldSnapshotError::ParticipantState { index: 0, .. })
            ),
            "{name}"
        );
        assert_eq!(other.world.snapshot_world(), before, "{name}");
    }
    // where it began is state, not setting
    let mut c = own;
    c.corner = vec3([0.0, 0.9, 0.0]);
    assert_eq!(digest(&c), seen[0]);
}

#[test]
fn a_damaged_state_is_refused() {
    let mut s = mixed_scene();
    s.steps(20);
    let good = s.with(|b| payload(b));
    let soft = SoftBlockParticipant::new(&mixed().0).expect("block");
    soft.check_state(&good).expect("its own state");
    let bit = Fix128::from_raw(0, 1);
    let tick = SoftBlockParticipant::clock_step();
    let place = Fix128::from_int(SOFT_BLOCK_MAX_PLACE);
    let speed = Fix128::from_int(SOFT_BLOCK_MAX_SPEED);
    let push = Fix128::from_int(1 << 50);
    let last = good.len() - VERTEX;
    // (name, place, the last value taken, the first one refused)
    let limits = [
        ("owed", 20, tick - bit, tick),
        ("owed below", 20, Fix128::ZERO, -bit),
        ("place", HEAD, place, place + bit),
        ("last place", last + 32, -place, -place - bit),
        ("speed", HEAD + 48, speed, speed + bit),
        ("last speed", last + 80, -speed, -speed - bit),
        ("push", HEAD + 112, push, push + bit),
        ("a pull", HEAD + 112, Fix128::ZERO, -bit),
        ("push along", last + 128, -push, -push - bit),
        (
            "the lowest number",
            last,
            Fix128::ZERO,
            Fix128::from_raw(i64::MIN, 0),
        ),
    ];
    let keep = |bad: &[u8], name: &str| {
        assert!(soft.check_state(bad).is_err(), "{name} must be refused");
        let mut kept = soft.clone();
        kept.read_state(bad);
        assert_eq!(payload(&kept), payload(&soft), "{name} was read");
    };
    for (name, at, taken, refused) in limits {
        let mut b = good.clone();
        put(&mut b, at, taken);
        assert_eq!(soft.check_state(&b), Ok(()), "{name} at its limit");
        put(&mut b, at, refused);
        assert_eq!(
            soft.check_state(&b),
            Err(StateError::InvalidValue),
            "{name}"
        );
        keep(&b, name);
    }
    let mut version = good.clone();
    version[0] = 2;
    keep(&version, "version");
    keep(&good[..good.len() - 1], "a byte short");
    keep(&[], "nothing");
    keep(&[&good[..], &[0]].concat(), "a byte long");
}

/// A state torn beyond 1024 cells is taken, but the next step refuses it and keeps it.
#[test]
fn a_torn_block_is_refused_and_kept() {
    let mut s = Scene::new(&high([1, 1, 1]), [0.0; 3]);
    s.put(|p, n| (if n == 7 { [52.0, 50.0, 0.0] } else { p }, [0.0; 3]));
    let before = s.with(|b| payload(b));
    s.world.step(frame()).expect_err("torn");
    s.world.clear_fault();
    assert_eq!(s.with(|b| payload(b)), before);
}

#[test]
fn what_is_outside_the_limits_is_refused_by_name() {
    use SoftBlockError as E;
    let bit = Fix128::from_raw(0, 1);
    let ratio = Fix128::from_ratio;
    let whole = Fix128::from_int;
    let (none, one) = (Fix128::ZERO, Fix128::ONE);
    type Set = fn(&mut SoftBlockConfig, Fix128);
    // the ends as a caller writes them; both floats lie above the quotient they stand for
    let (squeeze, damp) = (Fix128::from_f64(0.45), Fix128::from_f64(0.1));
    assert!(squeeze > ratio(9, 20) && damp > ratio(1, 10));
    // (setting, its least and its largest value, the refusal)
    let ranges: [(Set, Fix128, Fix128, E); 9] = [
        (|c, v| c.cell = v, ratio(1, 200), one, E::Cell),
        (
            |c, v| c.young = v,
            whole(10_000),
            whole(10_000_000),
            E::Young,
        ),
        (|c, v| c.poisson = v, none, squeeze, E::Poisson),
        (|c, v| c.density = v, whole(10), whole(5000), E::Density),
        (|c, v| c.damping = v, none, damp, E::Damping),
        (|c, v| c.friction = v, none, one, E::Friction),
        (|c, v| c.corner.x = v, whole(-1000), whole(1000), E::Place),
        (|c, v| c.corner.y = v, none, whole(1000), E::Place),
        (|c, v| c.corner.z = v, whole(-1000), whole(1000), E::Place),
    ];
    for (set, end, error) in [
        (ranges[2].0, 0.45_f64, E::Poisson),
        (ranges[4].0, 0.1, E::Damping),
    ] {
        let mut c = block([1, 2, 1]);
        set(&mut c, Fix128::from_f64(f64::from_bits(end.to_bits() + 1)));
        assert_eq!(SoftBlockParticipant::new(&c).map(|_| ()), Err(error));
    }
    let extreme = [
        Fix128::from_raw(i64::MIN, 0),
        Fix128::from_raw(i64::MAX, u64::MAX),
    ];
    for (set, least, most, error) in ranges {
        let with = |v: Fix128| {
            let mut c = block([1, 2, 1]);
            set(&mut c, v);
            SoftBlockParticipant::new(&c).map(|_| ())
        };
        assert_eq!([with(least), with(most)], [Ok(()); 2], "{error}");
        for v in [least - bit, most + bit, extreme[0], extreme[1]] {
            assert_eq!(with(v), Err(error), "{v:?}");
        }
    }
    let sized = |cubes| SoftBlockParticipant::new(&block(cubes)).map(|_| ());
    assert_eq!([sized([1, 1, 16]), sized([16, 1, 1])], [Ok(()); 2]);
    for cubes in [[0, 1, 1], [1, 1, 0], [17, 1, 1], [1, usize::MAX, 1]] {
        assert_eq!(sized(cubes), Err(E::Size), "{cubes:?}");
    }
    let mut below = block([1, 1, 1]);
    below.ground = whole(-1001);
    assert_eq!(SoftBlockParticipant::new(&below).map(|_| ()), Err(E::Place));

    let mut soft = SoftBlockParticipant::new(&block([1, 1, 1])).expect("block");
    let before = payload(&soft);
    let still = Vec3Fix::ZERO;
    let quick = |v: Fix128| Vec3Fix::new(none, v, none);
    for (centre, radius, velocity, error) in [
        (still, -bit, still, E::Poke),
        (still, whole(1000) + bit, still, E::Poke),
        (still, one, quick(whole(10) + bit), E::Poke),
        (still, one, quick(extreme[0]), E::Poke),
        (quick(extreme[1]), one, still, E::Poke),
        (quick(-ratio(1, 10)), ratio(1, 11), still, E::Missed),
    ] {
        assert_eq!(soft.poke(centre, radius, velocity), Err(error));
        assert_eq!(payload(&soft), before);
    }
    // the corner itself with radius 0, and all eight with the largest
    assert_eq!(soft.poke(still, none, quick(whole(-10))), Ok(1));
    assert_eq!(soft.poke(still, whole(1000), quick(whole(10))), Ok(8));
    // pokes add up to the speed limit and not past it
    for _ in 0..99 {
        assert_eq!(soft.poke(still, one, quick(whole(10))), Ok(8));
    }
    let before = payload(&soft);
    assert_eq!(soft.poke(still, one, quick(whole(10))), Err(E::OutOfRange));
    assert_eq!(payload(&soft), before);
    // every refusal says something else
    let named = [
        E::Size,
        E::Cell,
        E::Place,
        E::Young,
        E::Poisson,
        E::Density,
        E::Damping,
        E::Friction,
        E::Weight,
        E::Poke,
        E::Missed,
        E::OutOfRange,
        E::Torn,
        E::Pivot,
    ];
    let texts: std::collections::BTreeSet<String> = named.iter().map(E::to_string).collect();
    assert_eq!(texts.len(), named.len());
}
