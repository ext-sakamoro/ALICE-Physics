//! Oracles for `bimetal_strip::BimetalStripParticipant`, the strip of two metals that bends with
//! its heat as a resident of the world. Every step is made by `PhysicsWorld::step`; what is
//! expected is written here from the formula, in `f64` or in whole numbers.
//!
//! | what | expected from |
//! |---|---|
//! | curvature | the closed forms of 1925 and of 1863 |
//! | shape of an evenly warm strip | a circle, the drawn points on one a little larger |
//! | strip held warm at one end | the straight fin, `cosh` along the strip |
//! | turn and place of its end | that profile summed along the strip |
//! | cooling | the factor of a step, and `exp` |
//! | heat | elements = start + ends + air + hand, equal bits; joules counted from temperatures |
//! | extremes | the warmest and coldest there were, and the counted units of rounding |
//! | mirror images, clock, restored strip | the same bits |
#![cfg(feature = "std")]
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: f64 closed forms of the bend, the fin and the cooling"
)]

use alice_physics_core::bimetal_strip::{
    BimetalStripConfig, BimetalStripError, BimetalStripParticipant, StripLayer, StripWarmError,
    BIMETAL_STRIP_MAX_STEPS, BIMETAL_STRIP_MAX_TIME, BIMETAL_STRIP_OBS_OWED,
    BIMETAL_STRIP_OBS_STEPS, BIMETAL_STRIP_OBS_TURN, BIMETAL_STRIP_PARTICIPANT_KIND,
};
use alice_physics_core::math::Fix128;
use alice_physics_core::world_participant::{
    Observed, Participant, ParticipantFault, StateError, WorldFault,
};
use alice_physics_core::{PhysicsConfig, PhysicsWorld};
use std::collections::BTreeMap;
use std::f64::consts::PI;

/// Bytes before the elements.
const HEAD: usize = 116;
const ULP: Fix128 = Fix128::from_raw(0, 1);
/// The last place of a `Fix128`.
const UNIT: f64 = 1.0 / 18_446_744_073_709_551_616.0;

/// A 2⁻³⁰ part past a limit: far more than the rounding of a decimal number.
const BEYOND: f64 = 1.0 + 1.0 / 1_073_741_824.0;

fn fix(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

fn raw(x: Fix128) -> i128 {
    (i128::from(x.hi) << 64) | i128::from(x.lo)
}

/// Thickness, modulus, expansion, conductivity, capacity.
type Layer = [f64; 5];

const BRASS: Layer = [4e-4, 1.0e11, 1.9e-5, 110.0, 3.2e6];
const IRON_NICKEL: Layer = [6e-4, 1.45e11, 1.2e-6, 13.0, 4.1e6];

fn layer([thickness, modulus, expansion, conductivity, capacity]: Layer) -> StripLayer {
    StripLayer {
        thickness: fix(thickness),
        modulus: fix(modulus),
        expansion: fix(expansion),
        conductivity: fix(conductivity),
        capacity: fix(capacity),
    }
}

/// 100 mm long, straight at 20 where it was bonded, in air of 20, shut ends, one second of the
/// strip in a second of the world.
fn config(
    layers: [Layer; 2],
    elements: usize,
    mut at: impl FnMut(usize) -> f64,
) -> BimetalStripConfig {
    BimetalStripConfig {
        layers: layers.map(layer),
        length: fix(0.1),
        coil: Fix128::ZERO,
        loss: fix(10.0),
        bonded_at: fix(20.0),
        air: fix(20.0),
        pace: Fix128::ONE,
        ends: [None; 2],
        temperatures: (0..elements).map(|i| fix(at(i))).collect(),
    }
}

/// Capacity and conductance along the strip, for a metre of width.
fn sums([l, r]: [Layer; 2]) -> (f64, f64) {
    (l[4] * l[0] + r[4] * r[0], l[3] * l[0] + r[3] * r[0])
}

/// oracle: Timoshenko 1925, as given in arXiv 1504.03010, Appendix B: curvature for each kelvin.
/// Above 0 when the right layer grows more: the strip then turns to the left.
fn closed_1925([l, r]: [Layer; 2]) -> f64 {
    let (m, n) = (l[0] / r[0], l[1] / r[1]);
    let square = (1.0 + m) * (1.0 + m);
    6.0 * (r[2] - l[2]) * square
        / ((l[0] + r[0]) * (3.0 * square + (1.0 + m * n) * (m * m + 1.0 / (m * n))))
}

/// oracle: Villarceau 1863.
fn closed_1863([l, r]: [Layer; 2]) -> f64 {
    let h = l[0] + r[0];
    let apart = l[1] * l[0] * l[0] - r[1] * r[0] * r[0];
    let both = 4.0 * l[1] * l[0] * r[1] * r[0] * h * h;
    1.5 * (r[2] - l[2]) / h / (1.0 + apart * apart / both)
}

struct Scene {
    world: PhysicsWorld,
}

impl Scene {
    fn new(config: &BimetalStripConfig) -> Self {
        Self::of(BimetalStripParticipant::new(config).expect("a strip within its limits"))
    }

    fn of(strip: BimetalStripParticipant) -> Self {
        let mut world = PhysicsWorld::new(PhysicsConfig::default());
        world.add_participant_typed(strip).expect("register");
        Self { world }
    }

    fn with<R>(&mut self, look: impl FnOnce(&mut BimetalStripParticipant) -> R) -> R {
        self.world
            .with_participant_mut::<BimetalStripParticipant, _>(0, look)
            .expect("the strip")
    }

    fn step(&mut self, dt: Fix128) {
        self.world.step(dt).expect("nothing here is refused");
    }

    /// World steps of `each` steps of the strip, for a pace of 1.
    fn strip_steps(&mut self, times: usize, each: i64) {
        let (dt, before) = self.with(|b| (b.step_length(), b.steps()));
        for _ in 0..times {
            self.step(dt * Fix128::from_int(each));
        }
        assert_eq!(
            self.with(|b| b.steps()),
            before + times as u64 * each as u64
        );
    }

    fn temperatures(&mut self) -> Vec<f64> {
        self.with(|b| b.temperatures())
            .into_iter()
            .map(Fix128::to_f64)
            .collect()
    }

    /// Place and angle at each end of an element.
    fn shape(&mut self) -> Vec<[f64; 3]> {
        self.with(|b| b.shape())
            .into_iter()
            .map(|p| [p.x, p.y, p.angle].map(Fix128::to_f64))
            .collect()
    }
}

fn payload(b: &BimetalStripParticipant) -> Vec<u8> {
    let mut out = Vec::new();
    b.write_state(&mut out);
    out
}

/// The numbers of a payload from the byte `at` on.
fn numbers(bytes: &[u8], at: usize) -> Vec<Fix128> {
    bytes[at..]
        .chunks_exact(16)
        .map(|b| {
            let word = |at: usize| u64::from_le_bytes(b[at..at + 8].try_into().expect("8 bytes"));
            Fix128::from_raw(word(0) as i64, word(8))
        })
        .collect()
}

/// Kelvins of each element over the temperature of bonding, as the payload holds them.
fn excess(b: &BimetalStripParticipant) -> Vec<Fix128> {
    numbers(&payload(b), HEAD)
}

fn put(state: &mut [u8], at: usize, x: Fix128) {
    state[at..at + 16].copy_from_slice(&[x.hi.to_le_bytes(), x.lo.to_le_bytes()].concat());
}

/// Numbers in [0, 1), the same on every machine.
struct Dice(u64);

impl Dice {
    fn roll(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 40) as f64 / f64::from(1 << 24)
    }

    fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.roll()
    }
}

/// What rounding may do to the curvature for each kelvin, as a part of it. The balances are
/// solved in parts of the whole thickness and of the larger modulus, where every term is at most
/// 1: 20 units on the numerator `n` and on the determinant `d`. The expansions are read to a unit
/// each, and their difference over the thickness is cut to a unit.
fn bend_rounding([l, r]: [Layer; 2]) -> f64 {
    let (h, top) = (l[0] + r[0], l[1].max(r[1]));
    let part = |x: Layer| (x[1] / top, x[0] / h);
    let ((el, tl), (er, tr)) = (part(l), part(r));
    let n = el * tl * er * tr / 2.0;
    let area = el * tl + er * tr;
    let first = (er * tr * tr - el * tl * tl) / 2.0;
    let second = (er * tr * tr * tr + el * tl * tl * tl) / 3.0;
    let d = area * second - first * first;
    let apart = (r[2] - l[2]).abs();
    1e-13 + UNIT * (20.0 / n + 20.0 / d + 4.0 / apart + 4.0 / h + h / apart)
}

/// oracle: the turn of an evenly warm strip is its length times the closed curvature, and to the
/// left when the right layer grows more.
#[test]
fn an_evenly_warm_strip_bends_as_the_closed_forms_say() {
    let mut pairs = vec![
        [BRASS, IRON_NICKEL],
        [IRON_NICKEL, BRASS],
        // one layer a thousand times the other, soft on stiff and stiff on soft
        [[1e-5, 1e12, 2e-5, 50.0, 3e6], [1e-2, 1e8, 1e-5, 50.0, 3e6]],
        [[1e-5, 1e8, 2e-5, 50.0, 3e6], [1e-2, 1e12, 1e-5, 50.0, 3e6]],
        [
            [1e-2, 1e12, -1e-5, 50.0, 3e6],
            [1e-5, 1e12, 3e-5, 50.0, 3e6],
        ],
    ];
    let mut dice = Dice(7);
    for _ in 0..200 {
        pairs.push([(); 2].map(|()| {
            [
                10f64.powf(dice.between(-4.5, -2.5)),
                10f64.powf(dice.between(8.0, 12.0)),
                dice.between(-5e-6, 2.4e-5),
                dice.between(20.0, 400.0),
                dice.between(1e6, 4e6),
            ]
        }));
    }
    let (mut left, mut right, mut worst) = (0, 0, 0.0_f64);
    for (k, pair) in pairs.into_iter().enumerate() {
        let whole = pair[0][0] + pair[1][0];
        let (kelvins, coil) = if k % 2 == 0 {
            (75.0, 0.005 / whole)
        } else {
            (-60.0, -0.004 / whole)
        };
        let length = (12.0 * whole).max(1e-3);
        let mut c = config(pair, 100, |_| 20.0 + kelvins);
        c.air = fix(20.0 + kelvins);
        c.length = fix(length);
        c.coil = fix(coil);
        let (a, b) = (closed_1925(pair), closed_1863(pair));
        assert!((a - b).abs() <= 1e-9 * a.abs(), "{a} and {b}");
        let mut s = Scene::new(&c);
        s.strip_steps(1, 3);
        let turn = s.with(|b| b.turn().to_f64());
        // a unit for each element's product and sum, and 100 kelvins times a unit in the bend
        let allowed = (b * kelvins * length).abs() * bend_rounding(pair) + 1e3 * UNIT + 1e-14;
        let off = (turn - (coil + b * kelvins) * length).abs();
        assert!(
            off <= allowed,
            "{k}: {turn}, off by {off} against {allowed}"
        );
        worst = worst.max(off / allowed);
        let per_kelvin = s.with(|b| b.bend().to_f64());
        assert_eq!(per_kelvin > 0.0, pair[1][2] > pair[0][2]);
        if per_kelvin > 0.0 {
            left += 1;
        } else {
            right += 1;
        }
    }
    println!("{left} turn left, {right} right, worst {worst:.3} of the tolerance");
    assert!(left > 50 && right > 50, "{left} and {right}");
}

/// Two layers that grow alike never bend, whatever their moduli: 0, not nearly 0.
#[test]
fn layers_that_grow_alike_do_not_bend() {
    for stiff in [1e8, 3.3e10, 1e12] {
        let l = [3e-4, stiff, 1.7e-5, 30.0, 3e6];
        let r = [7e-4, 2e11, 1.7e-5, 60.0, 4e6];
        let mut c = config([l, r], 40, |i| 20.0 + 9.0 * i as f64);
        c.ends[0] = Some(fix(300.0));
        let mut s = Scene::new(&c);
        s.strip_steps(3, 7);
        assert!(s.with(|b| b.bend()).is_zero());
        assert!(s.shape().iter().all(|p| p[1] == 0.0 && p[2] == 0.0));
    }
}

/// oracle: an evenly warm strip is an arc of radius `1 / k`. The drawn points are the corners of
/// a line with sides `ds`, on a circle larger by `x / sin x`, `x` half an element's turn. So a
/// point is off the arc by at most twice the difference of the radii.
#[test]
fn an_evenly_warm_strip_is_an_arc_and_can_close_to_rings() {
    // the two metals a tenth as thick: 27 a metre for 100 kelvins
    let pair = FIN.map(|[t, rest @ ..]| [t / 10.0, rest[0], rest[1], rest[2], rest[3]]);
    let mut compared = 0;
    for (coil, kelvins, elements) in [
        (0.0, 100.0, 64),
        (62.83, 0.0, 80),
        (200.0, 100.0, 100),
        (-200.0, -400.0, 128),
    ] {
        let mut c = config(pair, elements, |_| 20.0 + kelvins);
        c.air = fix(20.0 + kelvins);
        c.coil = fix(coil);
        let k = coil + closed_1925(pair) * kelvins;
        let mut s = Scene::new(&c);
        s.step(Fix128::ONE);
        let ds = 0.1 / elements as f64;
        let x = k * ds / 2.0;
        let drawn = ds / (2.0 * x.sin());
        let shape = s.shape();
        assert_eq!(shape.len(), elements + 1);
        for (j, p) in shape.iter().enumerate() {
            let turn = 2.0 * x * j as f64;
            assert!((p[2] - turn).abs() < 1e-11, "{} against {turn}", p[2]);
            let want = [drawn * turn.sin(), drawn * (1.0 - turn.cos())];
            assert!((p[0] - want[0]).abs() < 1e-12 && (p[1] - want[1]).abs() < 1e-12);
            let arc = [turn.sin() / k, (1.0 - turn.cos()) / k];
            let off = (p[0] - arc[0]).hypot(p[1] - arc[1]);
            assert!(off <= 2.0 * (drawn - 1.0 / k).abs() + 1e-12, "{off}");
            compared += 1;
        }
    }
    assert_eq!(compared, 65 + 81 + 101 + 129);
}

/// The fin: one end held at 120, the other shut, air of 35, bonded at 20, wound with 20 a metre.
struct Fin {
    scene: Scene,
    ds: f64,
    /// `m`, of `m² = 2 h / Q`
    m: f64,
    /// What is left of the way to the steady state, at most, in kelvins
    rest: f64,
}

const FIN: [Layer; 2] = [BRASS, IRON_NICKEL];
const HELD: f64 = 120.0;
const AIR: f64 = 35.0;
const COIL: f64 = 20.0;

fn fin(elements: usize) -> Fin {
    let mut c = config(FIN, elements, |_| 20.0);
    c.air = fix(AIR);
    c.coil = fix(COIL);
    c.ends[0] = Some(fix(HELD));
    let (capacity, along) = sums(FIN);
    let ds = 0.1 / elements as f64;
    let m = (2.0 * 10.0 / along).sqrt();
    let mut scene = Scene::new(&c);
    let dt = scene.with(|b| b.step_length().to_f64());
    // The slowest shape is a quarter of a wave with its foot at the held end. It dies by `rate`
    // a step, and no shape dies slower.
    let quarter = PI / (2.0 * elements as f64);
    let rate =
        20.0 * dt / capacity + 2.0 * along * dt / (capacity * ds * ds) * (1.0 - quarter.cos());
    let steps = (34.0 / rate) as i64;
    scene.strip_steps(steps as usize / 4000 + 1, 4000);
    // the start is off by at most 100 in each element, so by √N times that in all shapes
    let rest = 100.0 * (elements as f64).sqrt() * (-34.0_f64).exp();
    assert!(rest < 1e-11);
    Fin { scene, ds, m, rest }
}

/// oracle: the straight fin with a shut end, `cosh(m (L − s)) / cosh(m L)` of the end's excess
/// over the air. Tolerance: `(m ds)² / 8` of that excess, proved for the steady state of the
/// elements, plus the rest of the way there. That the tolerance is nearly reached shows that it
/// is no wider than it has to be. The heat through the held end is `Q m tanh(m L)` times the
/// excess, and goes to the air: each sum of the elements is low by at most `(m ds)² / 6`.
#[test]
fn a_strip_held_warm_at_one_end_is_a_fin() {
    for elements in [16, 64] {
        let Fin {
            mut scene,
            ds,
            m,
            rest,
        } = fin(elements);
        let e = m * ds;
        let over = HELD - AIR;
        let mut worst = 0.0_f64;
        for (i, t) in scene.temperatures().into_iter().enumerate() {
            let s = (i as f64 + 0.5) * ds;
            let want = AIR + over * (m * (0.1 - s)).cosh() / (m * 0.1).cosh();
            worst = worst.max((t - want).abs());
        }
        let allowed = over * e * e / 8.0 + rest + 1e-11;
        println!(
            "{elements}: off by {worst:.3e}, {:.3} of it",
            worst / allowed
        );
        assert!(worst <= allowed, "{worst} against {allowed}");
        assert!(worst > 0.8 * allowed, "{worst} against {allowed}");

        let books = |s: &mut Scene| {
            s.with(|b| [b.heat_from_ends(), b.heat_from_air(), b.time()].map(Fix128::to_f64))
        };
        let before = books(&mut scene);
        scene.strip_steps(1, 1000);
        let after = books(&mut scene);
        let time = after[2] - before[2];
        let (_, along) = sums(FIN);
        let want = along * m * (m * 0.1).tanh() * over;
        for (k, sign) in [(0, 1.0), (1, -1.0)] {
            let got = sign * (after[k] - before[k]) / time;
            let short = 1.0 - got / want;
            assert!(short > -1e-9 && short < e * e / 6.0 + 1e-9, "{k}: {short}");
        }
    }
}

/// oracle: along the fin the curvature is `coil + b (T − T0)`, so its angle is
/// `coil s + b (T_held − T_air) (sinh(m L) − sinh(m (L − s))) / (m cosh(m L)) + b (T_air − T0) s`.
///
/// The turn of the end sees a bend taken from one element. It cannot see a bend taken from the
/// mean, since a sum of angles is the mean times the length: the place of the end does.
/// Tolerances. Turn: `e² / 6` of the middle term, `e = m ds`, and always short. Place:
/// `L · |b ΔT| L e² / 6` for the angles, and for each element
/// `ds ((k ds)² / 24 + |k'| ds² / 12)` for a straight side in place of the arc.
#[test]
fn uneven_heat_puts_the_end_where_the_fin_says() {
    let b = closed_1925(FIN);
    let length = 0.1;
    for elements in [16, 64] {
        let Fin {
            mut scene,
            ds,
            m,
            rest,
        } = fin(elements);
        let e = m * ds;
        let over = HELD - AIR;
        let angle = |s: f64| {
            COIL * s
                + b * over * ((m * length).sinh() - (m * (length - s)).sinh())
                    / (m * (m * length).cosh())
                + b * (AIR - 20.0) * s
        };
        let curve = |s: f64| {
            COIL + b * (AIR - 20.0) + b * over * (m * (length - s)).cosh() / (m * length).cosh()
        };
        let slope = |s: f64| (b * over * m * (m * (length - s)).sinh() / (m * length).cosh()).abs();
        // the middle of 20,000 pieces: off by about 1e-11 of the length
        let place = |angle: &dyn Fn(f64) -> f64| {
            let d = length / 20_000.0;
            (0..20_000).fold([0.0; 2], |[x, y], i| {
                let a = angle((f64::from(i) + 0.5) * d);
                [x + d * a.cos(), y + d * a.sin()]
            })
        };
        let end = *scene.shape().last().expect("points");
        let spare = b.abs() * length * rest + 1e-10;

        let short = (b * over * (m * length).tanh() / m).abs() * e * e / 6.0;
        let off = (end[2] - angle(length)) / b.signum();
        println!("{elements}: turn {} short {off:.3e} of {short:.3e}", end[2]);
        assert!(
            off <= spare && off >= -short - spare,
            "{off} against {short}"
        );

        let want = place(&angle);
        let sides: f64 = (0..elements)
            .map(|i| {
                let s = i as f64 * ds;
                let k = curve(s).abs().max(curve(s + ds).abs());
                ds * ((k * ds).powi(2) / 24.0 + slope(s) * ds * ds / 12.0)
            })
            .sum();
        let allowed = length * (b * over).abs() * length * e * e / 6.0 + sides + spare;
        let far = (end[0] - want[0]).hypot(end[1] - want[1]);
        println!("{elements}: end {far:.3e} m off, {allowed:.3e} allowed");
        assert!(far <= allowed, "{far} against {allowed}");

        // teeth: a strip bent evenly by its mean ends elsewhere, by far more than that
        let mean = |s: f64| angle(length) * s / length;
        let other = place(&mean);
        let apart = (other[0] - want[0]).hypot(other[1] - want[1]);
        assert!(apart > 4.0 * allowed, "{apart} against {allowed}");
    }
}

/// oracle: with shut ends an even part dies by `2 h dt / C` a step, and half a wave along the
/// strip by `2 Q dt / (C ds²) (1 − cos(π / N))` more. Against
/// `exp(−(a k² + 2 h / C) t)` what is left out in `dt` and `ds²` is counted.
#[test]
fn half_a_wave_and_the_mean_die_at_their_own_pace() {
    let n = 32;
    let wave = |i: usize| (PI * (i as f64 + 0.5) / n as f64).cos();
    let mut c = config(FIN, n, |i| 35.0 + 60.0 + 25.0 * wave(i));
    c.air = fix(35.0);
    let mut s = Scene::new(&c);
    let dt = s.with(|b| b.step_length().to_f64());
    let (capacity, along) = sums(FIN);
    let ds = 0.1 / n as f64;
    let loss = 20.0 * dt / capacity;
    let flow = along * dt / (capacity * ds * ds);
    assert!(
        (flow - 0.1).abs() < 1e-9,
        "conduction sets the step: {flow}"
    );
    let slow = PI / n as f64;
    let steps = 1500;
    s.strip_steps(3, steps / 3);
    let mean = (1.0 - loss).powi(steps as i32);
    let shape = (1.0 - loss - 2.0 * flow * (1.0 - slow.cos())).powi(steps as i32);
    let time = dt * steps as f64;
    let rates = [
        20.0 / capacity,
        20.0 / capacity + along / capacity * (PI / 0.1).powi(2),
    ];
    let exact = rates.map(|r| (-r * time).exp());
    // −ln(1 − x) − x is at most x² / 2 / (1 − x); 1 − cos x falls short of x² / 2 by x⁴ / 24
    let left_out = |x: f64, wave: f64| {
        steps as f64 * (x * x / 2.0 / (1.0 - x) + 2.0 * flow * wave.powi(4) / 24.0)
    };
    assert!((mean / exact[0] - 1.0).abs() < 1.1 * left_out(loss, 0.0));
    assert!((shape / exact[1] - 1.0).abs() < 1.1 * left_out(rates[1] * dt, slow));
    assert!(
        mean > 0.05 && shape > 0.05 && shape < 0.9 * mean,
        "{mean} {shape}"
    );
    for (i, t) in s.temperatures().into_iter().enumerate() {
        let want = 35.0 + 60.0 * mean + 25.0 * shape * wave(i);
        assert!((t - want).abs() < 1e-10, "{t} against {want}");
    }
}

/// oracle: even cooling is `exp(−2 h t / C)` towards the air, first the one and then the other.
/// Once for a strip whose step is set by conduction, once by the loss: long, thin and coarse.
#[test]
fn even_cooling_follows_the_air_that_there_is() {
    let thin = [
        [1e-4, 1e11, 2e-5, 110.0, 3e6],
        [1e-4, 2e11, 2e-5, 13.0, 4e6],
    ];
    for (pair, length, elements, by_loss) in [(FIN, 0.1, 10, false), (thin, 10.0, 80, true)] {
        let mut c = config(pair, elements, |_| 220.0);
        c.length = fix(length);
        c.air = fix(-15.0);
        let mut s = Scene::new(&c);
        let dt = s.with(|b| b.step_length().to_f64());
        let (capacity, along) = sums(pair);
        let ds = length / elements as f64;
        let bounds = [ds * ds * capacity / (10.0 * along), capacity / 200.0];
        assert_eq!(bounds[1] < bounds[0], by_loss);
        assert!((dt / bounds[0].min(bounds[1]) - 1.0).abs() < 1e-9);
        let part = 20.0 * dt / capacity;
        let steps = (0.7 / part) as i32;
        let mut want = 220.0;
        let mut exact = 220.0;
        for air in [-15.0, 130.0] {
            s.with(|b| b.set_air(fix(air))).expect("within the limits");
            assert_eq!(s.with(|b| b.air()), fix(air));
            s.strip_steps(1, i64::from(steps));
            want = air + (want - air) * (1.0 - part).powi(steps);
            exact = air + (exact - air) * (-part * f64::from(steps)).exp();
            for t in s.temperatures() {
                assert!((t - want).abs() < 1e-10, "{t} against {want}");
            }
        }
        // each part of the way is off by at most `x² / 2 / (1 − x)` a step
        let left_out = f64::from(2 * steps) * part * part / 2.0 / (1.0 - part);
        assert!((want - exact).abs() < 235.0 * left_out, "{want} {exact}");
    }
}

/// Every setting used: unequal layers, a coil, both ends held, a pace, air of its own.
fn mixed() -> BimetalStripConfig {
    let mut dice = Dice(11);
    let mut c = config(FIN, 37, |_| dice.between(-80.0, 160.0));
    c.coil = fix(12.5);
    c.loss = fix(45.0);
    c.bonded_at = fix(12.5);
    c.air = fix(31.25);
    c.pace = fix(3.25);
    c.ends = [Some(fix(150.0)), Some(fix(-70.0))];
    c
}

/// In mid-run, with time owed, heat in all ledgers and air that has changed.
fn mixed_scene() -> Scene {
    let mut s = Scene::new(&mixed());
    for n in 0..40 {
        s.step(Fix128::from_ratio(1, 50));
        if n % 9 == 4 {
            let heat = if n % 2 == 0 { 900.0 } else { -400.0 };
            s.with(|b| b.warm(fix(0.02), fix(0.045), fix(heat)))
                .expect("within the limits");
        }
        if n == 21 {
            s.with(|b| b.set_air(fix(-8.75)))
                .expect("within the limits");
        }
    }
    assert!(s.with(|b| b.owed() > Fix128::ZERO
        && b.steps() > 40
        && !b.heat_from_hand().is_zero()
        && !b.heat_from_air().is_zero()
        && !b.heat_from_ends().is_zero()));
    s
}

/// The ledgers hold to the last bit, and in joules against a count from temperatures, which
/// knows nothing of the ledgers.
#[test]
fn heat_is_what_the_ends_the_air_and_the_hand_gave() {
    let (capacity, _) = sums(FIN);
    let joules =
        |s: &mut Scene| -> f64 { s.temperatures().iter().sum::<f64>() * capacity * 0.1 / 37.0 };
    let before = joules(&mut Scene::new(&mixed()));
    let mut s = mixed_scene();
    let state = s.with(|b| payload(b));
    let head = numbers(&state[..HEAD], 20);
    let elements: i128 = numbers(&state, HEAD).into_iter().map(raw).sum();
    let ledgers: i128 = head[2..].iter().copied().map(raw).sum();
    assert_eq!(elements, ledgers);
    let gave =
        s.with(|b| [b.heat_from_ends(), b.heat_from_air(), b.heat_from_hand()].map(Fix128::to_f64));
    let gained = joules(&mut s) - before;
    println!("gained {gained} J, ends, air and hand {gave:?}");
    let all: f64 = gave.iter().map(|x| x.abs()).sum();
    assert!(gave.iter().all(|x| x.abs() > 1.0));
    assert!((gained - gave.iter().sum::<f64>()).abs() < 1e-9 * all);
    // the hand by itself: at n = 4 and 22 it gave 900, at 13 and 31 it took 400
    assert!((gave[2] - 1000.0).abs() < 1e-9, "{}", gave[2]);
}

/// oracle: a step gives every element a mean of old values. It gets at most three flows, each
/// rounded to half a unit, so it passes the extremes by at most 2 units a step.
#[test]
fn no_element_passes_the_warmest_or_the_coldest() {
    let mut c = mixed();
    c.pace = Fix128::ONE;
    c.temperatures[0] = fix(200.0);
    c.temperatures[36] = fix(-90.0);
    let mut s = Scene::new(&c);
    let start = s.with(|b| excess(b));
    let (high, low) = (raw(start[0]), raw(start[36]));
    assert!(start.iter().all(|h| (low..=high).contains(&raw(*h))));
    let mut last = start;
    for k in 1..=400 {
        s.strip_steps(1, 1);
        let now = s.with(|b| excess(b));
        assert_ne!(now, last);
        assert!(now
            .iter()
            .all(|h| (low - 2 * k..=high + 2 * k).contains(&raw(*h))));
        last = now;
    }
    // at the very limits a strip takes its own snapshot back
    for limit in [1000.0, -1000.0] {
        let mut dice = Dice(3);
        let mut c = config(FIN, 64, |_| 20.0 + limit * dice.between(0.99, 1.0));
        c.air = fix(20.0 + limit);
        c.ends = [Some(fix(20.0 + limit)); 2];
        let mut s = Scene::new(&c);
        for _ in 0..20 {
            s.strip_steps(1, 500);
            s.with(|b| b.check_state(&payload(b))).expect("its own");
        }
    }
}

/// The layers exchanged and the coil wound the other way give the image in a mirror: the same
/// temperatures and the opposite turn, bit for bit, and places turned over but for rounding.
/// The strip read from its other end holds the same temperatures backwards, bit for bit.
#[test]
fn mirror_images_stay_mirror_images() {
    let c = mixed();
    let run = |c: &BimetalStripConfig| {
        let mut s = Scene::new(c);
        for _ in 0..30 {
            s.step(Fix128::from_ratio(1, 50));
        }
        s
    };
    let mut own = run(&c);
    let mut over = c.clone();
    over.layers.swap(0, 1);
    over.coil = -c.coil;
    let mut over = run(&over);
    let mut back = c.clone();
    back.temperatures.reverse();
    back.ends.swap(0, 1);
    let mut back = run(&back);
    let want = own.with(|b| excess(b));
    assert_eq!(over.with(|b| excess(b)), want);
    let mut turned = back.with(|b| excess(b));
    turned.reverse();
    assert_eq!(turned, want);
    let turn = own.with(|b| b.turn());
    assert!(!turn.is_zero());
    assert_eq!(over.with(|b| b.turn()), -turn);
    for (p, q) in own.shape().iter().zip(over.shape()) {
        assert!((p[0] - q[0]).abs() < 1e-15 && (p[1] + q[1]).abs() < 1e-15);
        assert!((p[2] + q[2]).abs() < 1e-15);
    }
}

/// `steps · step + owed` is the sum of all frames times the pace, and the elements after a number
/// of steps are the same whatever the frames were.
#[test]
fn the_clock_owes_what_is_left_and_frames_do_not_matter() {
    let c = mixed();
    let mut seen: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
    let mut shared = 0;
    let uneven: Vec<Fix128> = (0..50)
        .map(|n| Fix128::from_ratio(3 + n * n % 31, 1000))
        .collect();
    for frames in [
        vec![Fix128::from_ratio(1, 60)],
        vec![Fix128::from_ratio(1, 50)],
        uneven,
    ] {
        let mut s = Scene::new(&c);
        let mut sum = Fix128::ZERO;
        for k in 0..100 {
            let dt = frames[k % frames.len()];
            sum = sum + dt * c.pace;
            s.step(dt);
            let (steps, step, owed, state) =
                s.with(|b| (b.steps(), b.step_length(), b.owed(), payload(b)));
            assert_eq!(raw(step) * i128::from(steps) + raw(owed), raw(sum));
            assert!(!owed.is_negative() && owed < step);
            assert_eq!(s.with(|b| b.time() + b.owed()), sum);
            let elements = state[HEAD..].to_vec();
            if let Some(other) = seen.get(&steps) {
                assert_eq!(*other, elements, "after {steps} steps");
                shared += 1;
            }
            seen.insert(steps, elements);
        }
    }
    println!("{shared} compared");
    assert!(shared > 50, "{shared}");
}

#[test]
fn a_long_frame_is_a_fault_and_leaves_the_strip() {
    let b = BimetalStripParticipant::new(&config(FIN, 16, |_| 90.0)).expect("a strip");
    let step = b.step_length();
    let longest = step * Fix128::from_int(BIMETAL_STRIP_MAX_STEPS) + step - ULP;
    assert_eq!(b.steps_due(longest), Some(1 << 16));
    assert_eq!(b.steps_due(longest + ULP), None);
    assert_eq!(b.steps_due(step - ULP), Some(0));
    assert_eq!(b.steps_due(step), Some(1));
    let before = payload(&b);
    let mut s = Scene::of(b);
    s.world.step(longest + ULP).expect_err("too many steps");
    assert_eq!(
        s.world.fault(),
        Some(WorldFault::Participant {
            index: 0,
            kind: BIMETAL_STRIP_PARTICIPANT_KIND,
            fault: ParticipantFault::OutOfRange,
        })
    );
    s.world.clear_fault();
    assert_eq!(s.with(|b| payload(b)), before);
}

/// The strip's own clock ends at 2³⁰ s, before a ledger could leave the number range. Here a step
/// is `1.25² · 10⁷ / (10 · 0.01)`, 1.56 × 10⁸ s: six fit, and a seventh doesn't.
#[test]
fn the_clock_of_a_strip_ends_before_its_ledgers_can() {
    let poor = [1e-3, 1e11, 1e-5, 0.01, 1e7];
    let mut c = config([poor; 2], 8, |i| 20.0 + i as f64);
    c.length = fix(10.0);
    c.loss = Fix128::ZERO;
    let mut s = Scene::new(&c);
    let step = s.with(|b| b.step_length());
    assert!((step.to_f64() / 1.5625e8 - 1.0).abs() < 1e-9);
    assert_eq!(BIMETAL_STRIP_MAX_TIME, 1 << 30);
    s.strip_steps(6, 1);
    let before = s.with(|b| payload(b));
    assert_eq!(s.with(|b| b.steps_due(step - ULP)), Some(0));
    assert_eq!(s.with(|b| b.steps_due(step)), None);
    s.world.step(step).expect_err("past the end of the clock");
    s.world.clear_fault();
    assert_eq!(s.with(|b| payload(b)), before);
    let mut late = before;
    late[12..20].copy_from_slice(&7_u64.to_le_bytes());
    assert_eq!(
        s.with(|b| b.check_state(&late)),
        Err(StateError::InvalidValue)
    );
}

/// oracle: the heat is shared by the elements whose middle lies in the stretch, counted here, and
/// warms each by its share over its capacity.
#[test]
fn a_hand_warms_the_elements_in_its_stretch() {
    let n = 40;
    let mut s = Scene::new(&config(FIN, n, |_| -30.0));
    let (from, to) = (0.0213, 0.0601);
    let inside = |i: usize| {
        let middle = (i as f64 + 0.5) * 0.0025;
        from <= middle && middle <= to
    };
    let count = (0..n).filter(|i| inside(*i)).count();
    assert_eq!(count, 15);
    s.with(|b| b.warm(fix(from), fix(to), fix(750.0)))
        .expect("within the limits");
    let warmer = 750.0 / (count as f64 * 0.0025 * sums(FIN).0);
    assert!(warmer > 1.0);
    for (i, t) in s.temperatures().into_iter().enumerate() {
        let want = if inside(i) { warmer - 30.0 } else { -30.0 };
        assert!((t - want).abs() < 1e-9, "{i}: {t}");
    }
    let hand = |s: &mut Scene| s.with(|b| b.heat_from_hand().to_f64());
    assert!((hand(&mut s) - 750.0).abs() < 1e-9);
    s.with(|b| b.warm(fix(from), fix(to), fix(-750.0)))
        .expect("within the limits");
    assert!(hand(&mut s).abs() < 1e-9);
}

#[test]
fn a_hand_past_a_limit_is_refused_by_name_and_changes_nothing() {
    let mut s = Scene::new(&config(FIN, 16, |_| 20.0));
    let before = s.with(|b| payload(b));
    let far = Fix128::from_raw(i64::MAX, 0);
    let mut tried = 0;
    let mut refuse = |from: Fix128, to: Fix128, heat: Fix128, want: StripWarmError| {
        assert_eq!(s.with(|b| b.warm(from, to, heat)), Err(want));
        assert_eq!(s.with(|b| payload(b)), before);
        tried += 1;
    };
    let one = Fix128::ONE;
    // between two middles, the wrong way round, beside the strip
    refuse(fix(0.0035), fix(0.009), one, StripWarmError::Miss);
    refuse(fix(0.08), fix(0.02), one, StripWarmError::Miss);
    refuse(-far, -ULP, one, StripWarmError::Miss);
    refuse(fix(0.1), far, one, StripWarmError::Miss);
    // the whole strip takes 374 J for a kelvin
    refuse(-far, far, fix(3.75e5), StripWarmError::Limit);
    refuse(-far, far, fix(-3.75e5), StripWarmError::Limit);
    refuse(-far, far, far, StripWarmError::Limit);
    refuse(
        -far,
        far,
        Fix128::from_raw(i64::MIN, 0),
        StripWarmError::Limit,
    );
    assert_eq!(tried, 8);
    for wrong in [
        fix(1020.0 + 1000.0 * (BEYOND - 1.0)),
        fix(-980.0 - 1000.0 * (BEYOND - 1.0)),
        far,
        Fix128::from_raw(i64::MIN, 0),
    ] {
        assert_eq!(
            s.with(|b| b.set_air(wrong)),
            Err(StripWarmError::Limit),
            "{wrong:?}"
        );
        assert_eq!(s.with(|b| payload(b)), before);
    }
    for right in [1020.0, -980.0] {
        s.with(|b| b.set_air(fix(right))).expect("at the limit");
    }
    s.with(|b| b.warm(-far, far, fix(3.7e5)))
        .expect("within the limits");

    // the ledger of the hand near its end, 2⁶⁰ kelvins of an element
    let mut own = BimetalStripParticipant::new(&config(FIN, 16, |_| 20.0)).expect("a strip");
    let state = payload(&own);
    let with = |ends: Fix128, hand: Fix128| {
        let mut s = state.clone();
        put(&mut s, 68, ends);
        put(&mut s, 100, hand);
        s
    };
    let most = Fix128::from_raw(1 << 60, 0);
    // an element takes 23.4 J for a kelvin, so the end in joules, 2⁶¹, comes first
    assert_eq!(
        own.check_state(&with(-most, most)),
        Err(StateError::InvalidValue)
    );
    let joules = 0.1 / 16.0 * sums(FIN).0;
    let end = Fix128::from_int((2f64.powi(61) / joules * (1.0 - 1e-12)) as i64);
    for sign in [one, -one] {
        let full = with(-end * sign, end * sign);
        own.check_state(&full).expect("just within");
        own.read_state(&full);
        assert_eq!(payload(&own), full);
        let past = end + end * fix(1e-11);
        assert_eq!(
            own.check_state(&with(-past * sign, past * sign)),
            Err(StateError::InvalidValue)
        );
    }
    let near = Fix128::from_int((2f64.powi(61) / joules) as i64 - 60_000);
    own.read_state(&with(-near, near));
    let full = payload(&own);
    assert_eq!(numbers(&full, 100)[0], near);
    // 13,000 kelvins of an element at a time: five pass the end, the elements staying cool
    let some = fix(13_000.0 * joules);
    let mut taken = 0;
    let last = loop {
        let kept = payload(&own);
        match own.warm(-far, far, some) {
            Ok(()) => taken += 1,
            Err(why) => break (why, kept),
        }
        let mut cool = payload(&own);
        for i in 0..16 {
            put(&mut cool, HEAD + 16 * i, Fix128::ZERO);
        }
        let from_hand = numbers(&cool, 100)[0];
        put(&mut cool, 68, -from_hand);
        own.read_state(&cool);
        assert!(taken < 9, "never refused");
    };
    assert_eq!((taken, last.0), (4, StripWarmError::Range));
    assert_eq!(payload(&own), last.1);
    own.warm(-far, far, -some).expect("away from the end");
    assert_eq!(
        [
            StripWarmError::Miss,
            StripWarmError::Limit,
            StripWarmError::Range
        ]
        .map(StripWarmError::word),
        ["miss", "limit", "range"]
    );
}

/// Every element and the air 1000 from the temperature of bonding, built so from decimals or
/// brought there by the hand: the saved state is one the strip takes back.
#[test]
fn a_strip_wholly_at_its_limit_takes_its_own_state_back() {
    let far = fix(1.0);
    let mut tried = 0;
    for tenths in [1, 2, 3, 4, 7] {
        let bonded = f64::from(tenths) / 10.0;
        for side in [-1.0, 1.0] {
            let end = f64::from(tenths + side as i32 * 10_000) / 10.0;
            let strip = |t: f64| {
                let mut c = config(FIN, 48, |_| t);
                c.bonded_at = fix(bonded);
                c.air = fix(end);
                BimetalStripParticipant::new(&c).expect("at the limit")
            };
            let whole = side * 1000.0 * 0.1 * sums(FIN).0;
            let mut warmed = strip(bonded);
            warmed
                .warm(-far, far, fix(whole))
                .expect("exactly to the limit");
            assert!((warmed.heat_from_hand().to_f64() - whole).abs() < 1e-9 * whole.abs());
            assert_eq!(
                strip(bonded).warm(-far, far, fix(whole * BEYOND)),
                Err(StripWarmError::Limit)
            );
            for own in [strip(end), warmed] {
                let state = payload(&own);
                own.check_state(&state).expect("its own state");
                let mut again = own.clone();
                again.read_state(&state);
                assert_eq!(payload(&again), state);
                tried += 1;
            }
        }
    }
    assert_eq!(tried, 20);
}

#[test]
fn a_strip_ends_on_the_pinned_digest() {
    let mut s = mixed_scene();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut add = |bytes: &[u8]| {
        for b in bytes {
            h = (h ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    add(&s.with(|b| payload(b)));
    // the shape is no state, so it is added here
    for p in s.with(|b| b.shape()) {
        for f in [p.x, p.y, p.angle] {
            add(&f.hi.to_le_bytes());
            add(&f.lo.to_le_bytes());
        }
    }
    println!("payload and shape digest {h:#018x}");
    assert_eq!(h, 0x86ab_d75f_4f2e_0afe, "{h:#018x}");
}

#[test]
fn a_restored_strip_runs_on_bit_for_bit() {
    let mut a = mixed_scene();
    let blob = a.world.snapshot_world();
    let mut b = Scene::new(&mixed());
    b.world.restore_world(&blob).expect("the same strip");
    assert_eq!(b.with(|b| b.air()), fix(-8.75));
    for _ in 0..20 {
        a.step(Fix128::from_ratio(1, 50));
        b.step(Fix128::from_ratio(1, 50));
        assert_eq!(a.world.snapshot_world(), b.world.snapshot_world());
    }
    assert_ne!(a.world.snapshot_world(), blob);
}

/// The turn is counted here from the temperatures, with the closed bend.
#[test]
fn the_observations_are_the_clock_and_the_turn() {
    let mut s = mixed_scene();
    let Some(Observed::Exact(seen)) = s.world.observe_participant(0) else {
        panic!("a strip without a fault is observed");
    };
    let of = |channel: u32| {
        let found: Vec<Fix128> = seen
            .values()
            .iter()
            .filter(|o| o.0 == channel)
            .map(|o| o.1)
            .collect();
        assert_eq!(found.len(), 1);
        found[0]
    };
    let (steps, owed, turn) = s.with(|b| (b.steps(), b.owed(), b.turn()));
    assert_eq!(of(BIMETAL_STRIP_OBS_STEPS), Fix128::from_int(steps as i64));
    assert_eq!(of(BIMETAL_STRIP_OBS_OWED), owed);
    assert_eq!(of(BIMETAL_STRIP_OBS_TURN), turn);
    let over: f64 = s.temperatures().iter().map(|t| t - 12.5).sum();
    let want = 0.1 * 12.5 + closed_1925(FIN) * over * 0.1 / 37.0;
    assert!((turn.to_f64() - want).abs() < 1e-12);
    let end = *s.shape().last().expect("points");
    assert!((end[2] - want).abs() < 1e-12);
}

/// A payload of another strip is refused: one setting changed at a time.
#[test]
fn every_setting_is_in_the_digest() {
    let c = mixed();
    let own = BimetalStripParticipant::new(&c).expect("a strip");
    let state = payload(&own);
    let more = |x: Fix128| x * fix(1.0625);
    let mut others = vec![c.clone(); 19];
    for side in 0..2 {
        let at = 5 * side;
        others[at].layers[side].thickness = more(c.layers[side].thickness);
        others[at + 1].layers[side].modulus = more(c.layers[side].modulus);
        others[at + 2].layers[side].expansion = more(c.layers[side].expansion);
        others[at + 3].layers[side].conductivity = more(c.layers[side].conductivity);
        others[at + 4].layers[side].capacity = more(c.layers[side].capacity);
    }
    others[10].length = more(c.length);
    others[11].coil = more(c.coil);
    others[12].loss = more(c.loss);
    others[13].bonded_at = more(c.bonded_at);
    others[14].pace = more(c.pace);
    // held at 0 is not shut
    others[15].ends[0] = None;
    others[16].ends[1] = Some(Fix128::ZERO);
    others[17].ends.swap(0, 1);
    others[18].layers.swap(0, 1);
    for (k, c) in others.iter().enumerate() {
        let other = BimetalStripParticipant::new(c).expect("a strip");
        assert_ne!(payload(&other)[4..12], state[4..12], "{k}");
        assert!(other.check_state(&state).is_err(), "{k}");
    }
    own.check_state(&state).expect("its own");
}

#[test]
fn a_damaged_payload_is_refused() {
    let mut s = mixed_scene();
    let (state, own) = s.with(|b| (payload(b), b.clone()));
    let expected = state.len();
    assert_eq!(expected, HEAD + 16 * 37);
    for len in [0, HEAD, expected - 1, expected + 1] {
        let mut cut = state.clone();
        cut.resize(len, 0);
        assert_eq!(
            own.check_state(&cut),
            Err(StateError::Length {
                expected,
                found: len
            })
        );
    }
    let mut tried = 0;
    let mut refuse = |what: &str, edits: &[(usize, Fix128)]| {
        let mut bad = state.clone();
        for (at, x) in edits {
            put(&mut bad, *at, *x);
        }
        assert_ne!(bad, state, "{what}");
        assert_eq!(
            own.check_state(&bad),
            Err(StateError::InvalidValue),
            "{what}"
        );
        tried += 1;
    };
    // owed, air, start, ends, air's heat, hand
    let head = numbers(&state[..HEAD], 20);
    let elements = numbers(&state, HEAD);
    refuse("owed below 0", &[(20, -ULP)]);
    refuse("a whole step owed", &[(20, own.step_length())]);
    refuse("air too warm", &[(36, fix(1000.0) + ULP)]);
    refuse("air too cold", &[(36, fix(-1000.0) - ULP)]);
    refuse("start", &[(52, head[2] + ULP)]);
    refuse("from the ends", &[(68, head[3] + ULP)]);
    refuse("from the air", &[(84, head[4] - ULP)]);
    refuse("from the hand", &[(100, head[5] - ULP)]);
    refuse(
        "one bit of an element",
        &[(HEAD + 16 * 17, elements[17] + ULP)],
    );
    // the sums hold in these, so that only the range can refuse them
    let much = Fix128::from_int(37_001) - head[2];
    refuse(
        "start past all elements",
        &[(52, head[2] + much), (68, head[3] - much)],
    );
    let last = HEAD + 16 * 36;
    for (what, x) in [("too hot", 1001), ("too cold", -1001)] {
        let x = Fix128::from_int(x);
        refuse(what, &[(last, x), (68, head[3] + x - elements[36])]);
    }
    let most = Fix128::from_raw(i64::MAX, 0);
    refuse("a sum out of range", &[(68, most), (84, most)]);
    assert_eq!(tried, 13);
    for (at, bytes) in [
        (0, &2_u32.to_le_bytes()[..]),
        (4, &[state[4] ^ 1][..]),
        (12, &u64::MAX.to_le_bytes()[..]),
        (12, &(i64::MAX as u64).to_le_bytes()[..]),
    ] {
        let mut bad = state.clone();
        bad[at..at + bytes.len()].copy_from_slice(bytes);
        assert_eq!(own.check_state(&bad), Err(StateError::InvalidValue));
        let mut kept = own.clone();
        kept.read_state(&bad);
        assert_eq!(payload(&kept), state);
    }
}

#[test]
fn a_strip_outside_its_limits_is_refused_by_the_first_one() {
    // wide limits for one number at a time: nearly alike metals, no loss
    let plain = [1e-3, 1e11, 1e-5, 50.0, 3e6];
    let base = || {
        let mut c = config([plain; 2], 64, |_| 20.0);
        c.loss = Fix128::ZERO;
        c
    };
    // how often each loop below runs, for the count at the end
    const LAYERS: usize = 2;
    const SIDES: [f64; 2] = [-1.0, 1.0];
    // what `both` tries, and on how many numbers: those of each layer and those of the strip
    const ENDS: usize = 4;
    const LAYER_RANGES: usize = 4;
    const STRIP_RANGES: usize = 4;
    const TENTHS: i32 = 40;
    // the air, an element and the two ends
    const PLACES: usize = 4;
    let mut tried = 0;
    let mut check = |edit: &dyn Fn(&mut BimetalStripConfig),
                     want: Result<(), BimetalStripError>| {
        let mut c = base();
        edit(&mut c);
        assert_eq!(
            BimetalStripParticipant::new(&c).map(|_| ()),
            want,
            "{tried}"
        );
        tried += 1;
    };
    let ratio = Fix128::from_ratio;
    let int = Fix128::from_int;
    check(&|_| {}, Ok(()));
    let counts = [
        (0, Err(BimetalStripError::Elements)),
        (7, Err(BimetalStripError::Elements)),
        (8, Ok(())),
        (256, Ok(())),
        (257, Err(BimetalStripError::Elements)),
    ];
    for (n, want) in counts {
        check(&|c| c.temperatures = vec![int(20); n], want);
    }
    // 10 mm as the ratio and as the `f64` 0.01 a page passes
    let thicknesses = [
        (ratio(1, 100), Ok(())),
        (fix(0.01), Ok(())),
        (fix(0.01 * BEYOND), Err(BimetalStripError::Layer)),
        (ratio(1, 100_000), Ok(())),
        (ratio(1, 100_000) - ULP, Err(BimetalStripError::Layer)),
    ];
    for k in 0..LAYERS {
        for (thickness, want) in thicknesses {
            let set = |c: &mut BimetalStripConfig| {
                c.layers[k].thickness = thickness;
                c.length = int(1);
            };
            check(&set, want);
        }
    }
    let mut both = |set: &dyn Fn(&mut BimetalStripConfig, Fix128),
                    [low, high]: [Fix128; 2],
                    why: BimetalStripError| {
        check(&|c| set(c, low), Ok(()));
        check(&|c| set(c, high), Ok(()));
        check(&|c| set(c, low - ULP), Err(why));
        check(&|c| set(c, high + ULP), Err(why));
    };
    let of = BimetalStripError::Layer;
    for k in 0..LAYERS {
        both(
            &|c, x| c.layers[k].modulus = x,
            [int(100_000_000), int(1_000_000_000_000)],
            of,
        );
        both(
            // the other grows nearly as much, else the strip is bent too strongly
            &|c, x| {
                c.layers[k].expansion = x;
                c.layers[1 - k].expansion = if x.is_negative() {
                    ratio(-9, 1_000_000)
                } else {
                    ratio(29, 1_000_000)
                };
            },
            [ratio(-1, 100_000), ratio(3, 100_000)],
            of,
        );
        both(
            &|c, x| c.layers[k].conductivity = x,
            [ratio(1, 100), int(1000)],
            of,
        );
        both(
            &|c, x| c.layers[k].capacity = x,
            [int(100_000), int(10_000_000)],
            of,
        );
    }
    both(
        &|c, x| {
            c.length = x;
            for l in &mut c.layers {
                l.thickness = ratio(1, 100_000);
            }
        },
        [ratio(1, 1000), int(10)],
        BimetalStripError::Size,
    );
    both(
        &|c, x| {
            c.loss = x;
            for l in &mut c.layers {
                l.conductivity = int(1000);
            }
        },
        [Fix128::ZERO, int(10_000)],
        BimetalStripError::Loss,
    );
    both(
        &|c, x| c.pace = x,
        [Fix128::ZERO, int(100_000)],
        BimetalStripError::Pace,
    );
    let hot = BimetalStripError::Temperature;
    both(
        &|c, x| {
            c.bonded_at = x;
            c.air = x;
            c.temperatures.fill(x);
        },
        [int(-10_000), int(10_000)],
        hot,
    );
    // 1000 from the temperature of bonding: exactly there, also when both are decimals and
    // their difference is off by their rounding, and not a 2⁻³⁰ part further
    let mut beside = 0;
    for tenths in 0..TENTHS {
        let bonded = f64::from(tenths) / 10.0;
        for side in SIDES {
            let end = f64::from(tenths + side as i32 * 10_000) / 10.0;
            beside += usize::from(fix(end) - fix(bonded) != fix(side * 1000.0));
            let beyond = end + side * 1000.0 * (BEYOND - 1.0);
            for (t, want) in [(end, Ok(())), (beyond, Err(hot))] {
                for place in 0..PLACES {
                    let set = |c: &mut BimetalStripConfig| {
                        c.bonded_at = fix(bonded);
                        match place {
                            0 => c.air = fix(t),
                            1 => c.temperatures[63] = fix(t),
                            k => c.ends[k - 2] = Some(fix(t)),
                        }
                    };
                    check(&set, want);
                }
            }
        }
    }
    assert!(beside > 20, "{beside}");
    // far off the scale, where a difference would wrap
    check(&|c| c.air = Fix128::from_raw(i64::MIN, 0), Err(hot));

    // exactly on the limits that combine two numbers, written as decimals
    // ten thicknesses
    let lengths = [
        (1e-4, 8e-4, 0.009),
        (3e-4, 4e-4, 0.007),
        (1e-3, 1e-3, 0.02),
        (7e-3, 1e-3, 0.08),
    ];
    for (left, right, length) in lengths {
        let of = |length: f64| {
            move |c: &mut BimetalStripConfig| {
                c.layers[0].thickness = fix(left);
                c.layers[1].thickness = fix(right);
                c.length = fix(length);
            }
        };
        check(&of(length), Ok(()));
        check(&of(length / BEYOND), Err(BimetalStripError::Size));
    }
    // loss times thickness a tenth of the conductivity
    let losses = [(2500.0, 1e-3, 50.0), (700.0, 1.5e-3, 21.0)];
    for (loss, each, conductivity) in losses {
        for k in 0..LAYERS {
            let of = |loss: f64| {
                move |c: &mut BimetalStripConfig| {
                    for l in &mut c.layers {
                        l.thickness = fix(each);
                        l.conductivity = int(1000);
                    }
                    c.layers[k].conductivity = fix(conductivity);
                    c.length = int(1);
                    c.loss = fix(loss);
                }
            };
            check(&of(loss), Ok(()));
            check(&of(loss * BEYOND), Err(BimetalStripError::Thick));
        }
    }
    // curvature times thickness 1/20, for layers that grow alike
    let coils = [(25.0, 1e-3), (50.0, 5e-4), (100.0, 2.5e-4), (2500.0, 1e-5)];
    for (coil, each) in coils {
        for sign in SIDES {
            let of = |coil: f64| {
                move |c: &mut BimetalStripConfig| {
                    for l in &mut c.layers {
                        l.thickness = fix(each);
                    }
                    c.length = fix((20.0 * each).max(1e-3));
                    c.coil = fix(coil * sign);
                }
            };
            check(&of(coil), Ok(()));
            check(&of(coil * BEYOND), Err(BimetalStripError::Bent));
        }
    }
    // and for a bend by heat of 7.5 a metre at 1000 kelvins beside a coil of 17.5
    let parts = [(1.0, Ok(())), (BEYOND, Err(BimetalStripError::Bent))];
    for (part, want) in parts {
        check(
            &|c| {
                c.layers[1].expansion = fix(2e-5);
                c.coil = fix(25.0 * part - 7.5);
            },
            want,
        );
    }
    // an element that turns by 1/2
    let turns = [(40.0, 0.1), (10.0, 0.4), (100.0, 0.04)];
    for (coil, length) in turns {
        let of = |length: f64| {
            move |c: &mut BimetalStripConfig| {
                for l in &mut c.layers {
                    l.thickness = fix(1e-4);
                }
                c.temperatures = vec![int(20); 8];
                c.coil = fix(coil);
                c.length = fix(length);
            }
        };
        check(&of(length), Ok(()));
        check(&of(length * BEYOND), Err(BimetalStripError::Coarse));
    }

    // h (tl + tr) / k over 0.1 for either layer: at 50 W/(m K) and 2 mm that is h = 2500
    for k in 0..LAYERS {
        let thick = |h: i64| {
            move |c: &mut BimetalStripConfig| {
                c.loss = int(h);
                c.layers[1 - k].conductivity = int(1000);
            }
        };
        check(&thick(2499), Ok(()));
        check(&thick(2501), Err(BimetalStripError::Thick));
    }
    // 2 mm: a curvature of 25 a metre is the most, and 64 elements then turn by 0.039 each
    let bent = BimetalStripError::Bent;
    for sign in SIDES {
        check(&|c| c.coil = fix(24.99 * sign), Ok(()));
        check(&|c| c.coil = fix(25.01 * sign), Err(bent));
    }
    check(&|c| c.coil = Fix128::from_raw(i64::MIN, 0), Err(bent));
    check(&|c| c.coil = Fix128::from_raw(i64::MAX, 0), Err(bent));
    // the bend by heat counts: 1.5 · 1e-5 · 1000 / 0.002 is 7.5 a metre, either way
    let heated = [(0, 1.0), (1, 1.0), (0, -1.0), (1, -1.0)];
    for (k, sign) in heated {
        let wound = |coil: f64| {
            move |c: &mut BimetalStripConfig| {
                c.layers[k].expansion = fix(2e-5);
                c.coil = fix(coil * sign);
            }
        };
        check(&wound(17.49), Ok(()));
        check(&wound(17.51), Err(bent));
    }
    // the coil of a dial thermometer: 0.2 mm, five turns of 10 mm, at 1000 K 72 rad
    let coil = |n: usize| {
        move |c: &mut BimetalStripConfig| {
            for l in &mut c.layers {
                *l = layer([1e-4, 1e11, 1e-5, 50.0, 3e6]);
            }
            c.layers[1].expansion = fix(2.7346e-5);
            c.length = fix(0.1 * PI);
            c.coil = int(100);
            c.temperatures = vec![int(20); n];
        }
    };
    check(&coil(145), Ok(()));
    check(&coil(144), Err(BimetalStripError::Coarse));
    check(&coil(64), Err(BimetalStripError::Coarse));
    // one within a limit and one past it
    let pair = 2;
    let alone = 1 // the scene itself
        + 1 // the air far off the scale
        + 2 // a coil at either end of the numbers
        + 3; // the dial thermometer
    let expected = alone
        + counts.len()
        + LAYERS * thicknesses.len()
        + (LAYERS * LAYER_RANGES + STRIP_RANGES) * ENDS
        + TENTHS as usize * SIDES.len() * pair * PLACES
        + lengths.len() * pair
        + losses.len() * LAYERS * pair
        + coils.len() * SIDES.len() * pair
        + parts.len()
        + turns.len() * pair
        + LAYERS * pair
        + SIDES.len() * pair
        + heated.len() * pair;
    assert_eq!(tried, expected);
    let words = [
        (BimetalStripError::Thick, Some("thick")),
        (BimetalStripError::Bent, Some("bent")),
        (BimetalStripError::Coarse, Some("coarse")),
        (BimetalStripError::Size, None),
        (BimetalStripError::Elements, None),
    ];
    for (why, word) in words {
        assert_eq!(why.word(), word);
    }
}

/// Every product of the law holds at the corners of the ranges: the step is the one of the
/// formula, and the strip steps, keeps its heat and takes its own snapshot back.
#[test]
fn the_corners_of_the_ranges_can_be_held() {
    let (mut built, mut thick, mut by_loss) = (0, 0, 0);
    for corner in 0..2048_u32 {
        let pick = |bit: u32, low: f64, high: f64| {
            if (corner >> bit) & 1 == 0 {
                low
            } else {
                high
            }
        };
        let of = |bit: u32| {
            [
                pick(bit, 1e-5, 1e-2),
                1e11,
                1e-5,
                pick(bit + 1, 0.01, 1000.0),
                pick(bit + 2, 1e5, 1e7),
            ]
        };
        let pair = [of(0), of(3)];
        let whole = pair[0][0] + pair[1][0];
        let length = pick(6, (10.001 * whole).max(1e-3), 10.0);
        let elements = if (corner >> 7) & 1 == 0 { 8 } else { 256 };
        let poorest = pair[0][3].min(pair[1][3]);
        let loss = pick(8, 0.0, (0.0999 * poorest / whole).min(1e4));
        let mut c = config(pair, elements, |i| if i % 2 == 0 { -980.0 } else { 1020.0 });
        c.length = fix(length);
        c.loss = fix(loss);
        c.air = fix(pick(9, -980.0, 1020.0));
        c.pace = fix(pick(10, 1.0, 100_000.0));
        c.ends = [Some(fix(1020.0)), Some(fix(-980.0))];
        let mut over = c.clone();
        over.loss = fix((0.1001 * poorest / whole).min(1e4));
        if 0.1001 * poorest / whole < 1e4 {
            let refused = BimetalStripParticipant::new(&over).map(|_| ());
            assert_eq!(refused, Err(BimetalStripError::Thick), "{corner}");
            thick += 1;
        }
        let (capacity, along) = sums(pair);
        let ds = length / elements as f64;
        let bounds = [
            ds * ds * capacity / (10.0 * along),
            capacity / (20.0 * loss),
        ];
        by_loss += usize::from(bounds[1] < bounds[0]);
        let mut s = Scene::new(&c);
        let step = s.with(|b| b.step_length());
        let want = bounds[0].min(bounds[1]);
        assert!(
            (step.to_f64() / want - 1.0).abs() < 1e-6,
            "{corner}: {want}"
        );
        // three steps, whatever they last
        s.step(step * Fix128::from_int(3) / c.pace + ULP);
        let (steps, state) = s.with(|b| (b.steps(), payload(b)));
        assert!((2..=3).contains(&steps), "{corner}: {steps}");
        s.with(|b| b.check_state(&state)).expect("its own");
        assert!(s
            .temperatures()
            .iter()
            .all(|t| (-980.001..1020.001).contains(t)));
        built += 1;
    }
    println!("{built} built, {thick} too thick, {by_loss} with a step set by the loss");
    assert_eq!(built, 2048);
    assert!(thick > 500 && by_loss > 50, "{thick} {by_loss}");
}
