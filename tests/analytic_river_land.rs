//! Oracles for `river_land::RiverLandParticipant`, land that rises while its rivers cut into it,
//! as a resident of the world. Every step is made by `PhysicsWorld::step`; what is expected is
//! written here from the formulas, or found by slow searches that share no code with the law.
//!
//! | what | expected from |
//! |---|---|
//! | a river standing still | the sum of `U l / (K Aᵐ)` from the sea to the cell, and its integral |
//! | the front that climbs a river | chances of independent geometric numbers, and `U min(t, T)` |
//! | a land standing still | `U d / (K Aᵐ)` over the water downstream, at every cell |
//! | creep | the parabola, and the factor of a sine for each step |
//! | water levels, ways and areas | relaxation, a search through all cells reached, walking |
//! | heights | start + uplift − rivers − creep + hand, equal bits |
//! | clock, restored land | the same bits |
//!
//! # What rounding may do
//!
//! One unit is 2⁻⁶⁴ m. A cut is a quotient, cut off: a cell ends less than 1 unit low, and an error
//! `e` downstream reaches it as `F e / (1 + F)`. The errors at rest so obey
//! `(1 + F) e = F e' + (1 + F)`: a cell adds at most `(1 + F) / F` units to those downstream, and
//! never more on the way there. `F` itself is off by some units, a part of 2⁻⁵⁸ at most here; that
//! is far below the `f64` numbers of the oracles, each of which is off by a part of 2⁻⁵³ (`HALF`)
//! for every operation. Creep adds two rounded products to a cell, 1 unit a step at most, and its
//! step is a mean with weights that are not negative, so errors never grow beyond their sum.
#![cfg(feature = "std")]
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: f64 closed forms of rivers and creep"
)]

use alice_physics_core::math::Fix128;
use alice_physics_core::river_land::{
    LandChangeError, RiverLandConfig, RiverLandError, RiverLandParticipant, RIVER_LAND_MAX_STEPS,
    RIVER_LAND_MAX_TOTAL, RIVER_LAND_OBS_OWED, RIVER_LAND_OBS_STEPS, RIVER_LAND_OBS_TOP,
    RIVER_LAND_PARTICIPANT_KIND,
};
use alice_physics_core::world_participant::{
    Observed, Participant, ParticipantFault, StateError, WorldFault,
};
use alice_physics_core::{PhysicsConfig, PhysicsWorld};
use std::collections::BTreeMap;
use std::f64::consts::PI;

/// Bytes before the heights, and where the numbers in them begin.
const HEAD: usize = 148;
const OWED: usize = 20;
const UPLIFT: usize = 36;
const SEA: usize = 52;
const START: usize = 68;
const RISEN: usize = 84;
const RIVERS: usize = 100;
const CREPT: usize = 116;
const HAND: usize = 132;

const ULP: Fix128 = Fix128::from_raw(0, 1);
/// The last place of a `Fix128`.
const UNIT: f64 = 1.0 / 18_446_744_073_709_551_616.0;
/// What one operation of `f64` is off by at most, as a part of its result.
const HALF: f64 = f64::EPSILON / 2.0;
/// A 2⁻³⁰ part past a limit: far more than the rounding of a decimal number.
const BEYOND: f64 = 1.0 + 1.0 / 1_073_741_824.0;

/// Open at the lowest x alone.
const LOW_X: [bool; 4] = [true, false, false, false];

fn fix(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

fn int(x: i64) -> Fix128 {
    Fix128::from_int(x)
}

fn floats(of: &[Fix128]) -> Vec<f64> {
    of.iter().map(|x| x.to_f64()).collect()
}

/// Rock, slopes and uplift of the examples, cells of 100 m, steps of 2000 years, and a pace at
/// which a second of the world is one step.
fn config(cells: [usize; 2], mut at: impl FnMut(usize, usize) -> f64) -> RiverLandConfig {
    let [nx, nz] = cells;
    RiverLandConfig {
        cells,
        cell: int(100),
        erodibility: fix(7e-4),
        area_exponent: fix(0.4),
        creep: Fix128::ZERO,
        uplift: fix(1e-3),
        years_per_step: int(2000),
        pace: int(2000),
        open: LOW_X,
        sea: Fix128::ZERO,
        heights: (0..nx * nz).map(|i| fix(at(i % nx, i / nx))).collect(),
    }
}

/// `F` of a cell with the water of `count` cells, over a side.
fn cut(c: &RiverLandConfig, count: f64) -> f64 {
    let l = c.cell.to_f64();
    let area = (count * l * l).powf(c.area_exponent.to_f64());
    c.erodibility.to_f64() * c.years_per_step.to_f64() * area / l
}

struct Scene {
    world: PhysicsWorld,
}

impl Scene {
    fn new(config: &RiverLandConfig) -> Self {
        Self::of(RiverLandParticipant::new(config).expect("a land within its limits"))
    }

    fn of(land: RiverLandParticipant) -> Self {
        let mut world = PhysicsWorld::new(PhysicsConfig::default());
        world.add_participant_typed(land).expect("register");
        Self { world }
    }

    fn with<R>(&mut self, look: impl FnOnce(&mut RiverLandParticipant) -> R) -> R {
        self.world
            .with_participant_mut::<RiverLandParticipant, _>(0, look)
            .expect("the land")
    }

    fn step(&mut self, dt: Fix128) {
        self.world.step(dt).expect("nothing here is refused");
    }

    /// Steps of the land, `each` in a step of the world.
    fn land_steps(&mut self, times: usize, each: i64) {
        let (dt, before) = self.with(|r| (r.step_length() / r.pace(), r.steps()));
        for _ in 0..times {
            self.step(dt * int(each));
        }
        assert_eq!(
            self.with(|r| r.steps()),
            before + times as u64 * each as u64
        );
    }

    fn heights(&mut self) -> Vec<Fix128> {
        self.with(|r| r.heights().to_vec())
    }

    /// Steps until the heights repeat bit for bit, and how many that took.
    fn until_it_stands(&mut self, most: usize) -> usize {
        for k in 0..most {
            let before = self.heights();
            self.land_steps(1, 1);
            if self.heights() == before {
                return k;
            }
        }
        panic!("still moving after {most} steps");
    }

    /// The heights are the ledger, bit for bit.
    fn balance(&mut self) {
        self.with(|r| {
            let sum = r.heights().iter().fold(Fix128::ZERO, |s, z| s + *z);
            let ledger =
                r.at_start() + r.from_uplift() - r.cut_by_rivers() - r.crept_out() + r.from_hand();
            assert_eq!(sum, ledger);
        });
    }
}

fn payload(r: &RiverLandParticipant) -> Vec<u8> {
    let mut out = Vec::new();
    r.write_state(&mut out);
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
}

/// Where the water stands and goes, found slowly.
struct Slow {
    level: Vec<Fix128>,
    /// The next cell and whether it lies across a corner; none where the water leaves the land
    to: Vec<Option<(usize, bool)>>,
    area: Vec<u32>,
}

/// The 8 neighbours of a cell in the order of the law: −x, +x, −z, +z, then the corners.
fn around([nx, nz]: [usize; 2], i: usize) -> Vec<(usize, bool)> {
    let (x, z) = ((i % nx) as i64, (i / nx) as i64);
    let ways = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (1, -1),
        (-1, 1),
        (1, 1),
    ];
    ways.iter()
        .map(|(dx, dz)| (x + dx, z + dz, dx * dz != 0))
        .filter(|(x, z, _)| (0..nx as i64).contains(x) && (0..nz as i64).contains(z))
        .map(|(x, z, corner)| (z as usize * nx + x as usize, corner))
        .collect()
}

fn open_sides(c: &RiverLandConfig, i: usize) -> usize {
    let [nx, nz] = c.cells;
    let (x, z) = (i % nx, i / nx);
    usize::from(c.open[0] && x == 0)
        + usize::from(c.open[1] && x + 1 == nx)
        + usize::from(c.open[2] && z == 0)
        + usize::from(c.open[3] && z + 1 == nz)
}

/// oracle: levels by relaxation from "infinitely high" downwards until nothing changes; the way
/// over level water by looking, again and again, through all cells reached for the lowest level
/// and then the lowest number; areas by walking to the sea from every cell.
fn slow(c: &RiverLandConfig, z: &[Fix128], sea: Fix128) -> Slow {
    let n = z.len();
    let high = int(1 << 40);
    let mut level = vec![high; n];
    loop {
        let mut changed = false;
        for (i, own) in z.iter().enumerate() {
            let mut least = if open_sides(c, i) > 0 { sea } else { high };
            for (j, _) in around(c.cells, i) {
                least = least.min(level[j]);
            }
            let now = least.max(*own);
            changed |= now != level[i];
            level[i] = now;
        }
        if !changed {
            break;
        }
    }
    let mut reached: Vec<Option<Option<(usize, bool)>>> = (0..n)
        .map(|i| (open_sides(c, i) > 0).then_some(None))
        .collect();
    let mut done = vec![false; n];
    for _ in 0..n {
        let i = (0..n)
            .filter(|i| reached[*i].is_some() && !done[*i])
            .min_by_key(|i| (level[*i], *i))
            .expect("one edge is open");
        done[i] = true;
        for (j, corner) in around(c.cells, i) {
            if reached[j].is_none() {
                reached[j] = Some(Some((i, corner)));
            }
        }
    }
    // a fall over a corner counts by 1/√2, the root of one half
    let shorter = Fix128::from_ratio(1, 2).sqrt();
    let to: Vec<Option<(usize, bool)>> = (0..n)
        .map(|i| {
            let mut falls = Vec::new();
            if open_sides(c, i) > 0 {
                falls.push((level[i] - sea, None));
            }
            for (j, corner) in around(c.cells, i) {
                let fall = level[i] - level[j];
                let fall = if corner { fall * shorter } else { fall };
                falls.push((fall, Some((j, corner))));
            }
            let most = falls.iter().map(|f| f.0).max().expect("a neighbour");
            if most > Fix128::ZERO {
                falls.iter().find(|f| f.0 == most).expect("the first").1
            } else {
                reached[i].expect("all are reached")
            }
        })
        .collect();
    let mut area = vec![0; n];
    for from in 0..n {
        let mut at = from;
        let mut steps = 0;
        loop {
            area[at] += 1;
            steps += 1;
            assert!(steps <= n, "the water runs in a ring");
            match to[at] {
                Some((next, _)) => at = next,
                None => break,
            }
        }
    }
    Slow { level, to, area }
}

/// A river one cell wide with its mouth at the highest z, in a sea of 12.5 m.
fn channel(cells: usize) -> RiverLandConfig {
    let mut c = config([1, cells], |_, _| 12.5);
    c.open = [false, false, false, true];
    c.sea = fix(12.5);
    c
}

/// Heights over the sea from the mouth upwards.
fn from_the_mouth(s: &mut Scene) -> Vec<f64> {
    let sea = s.with(|r| r.sea());
    s.heights()
        .iter()
        .rev()
        .map(|z| (*z - sea).to_f64())
        .collect()
}

/// oracle: at rest every cell stands `U h / F` over the next, so its height is the sum over the
/// cells from the sea to it; the cell `i` from the mouth of `n` gathers `n − i` cells. That sum
/// belongs to the integral of `U / (K Aᵐ)`, eq. 10 of Kwang and Parker 2017, which it nears from
/// below as the river gets more cells: the term of a cell is the least value in it, so the gap is
/// at most the difference of the values at both ends.
#[test]
fn a_river_at_rest_is_the_sum_of_its_slopes() {
    let mut half_way = Vec::new();
    for n in [32, 64] {
        let c = channel(n);
        let mut s = Scene::new(&c);
        let steps = s.until_it_stands(2000);
        let rise = 1e-3 * 2000.0;
        let (mut sum, mut units, mut worst) = (0.0, 0.0, 0.0_f64);
        for (i, z) in from_the_mouth(&mut s).into_iter().enumerate() {
            let f = cut(&c, (n - i) as f64);
            sum += rise / f;
            units += (1.0 + f) / f;
            // 9 operations for a term, i for the sum, one for the height read
            let off = units * UNIT + (i + 10) as f64 * HALF * sum;
            assert!((z - sum).abs() <= off, "{n} {i}: {z} {sum} {off}");
            worst = worst.max((z / sum - 1.0).abs());

            let slope = |cells: f64| rise / cut(&c, cells);
            let whole = |cells: f64| cells * slope(cells.max(1e-9)) / 0.6;
            let left = (n - i - 1) as f64;
            let smooth = whole(n as f64) - whole(left);
            assert!(smooth > z, "{n} {i}");
            if left > 0.0 {
                assert!(smooth - z < slope(left) - slope(n as f64), "{n} {i}");
            }
            if 2 * (i + 1) == n {
                half_way.push(1.0 - z / smooth);
            }
        }
        println!("{n} cells stand after {steps} steps, {worst:e} off");
    }
    println!("under the integral half way up: {half_way:?}");
    assert!(half_way[1] < 0.6 * half_way[0] && half_way[1] > 0.0);
}

/// oracle: a step read backwards is a walk. With the chance `q = 1 / (1 + F)` the walker spends a
/// step in the cell and gains `U h`, else it moves a cell downstream; the steps spent in a cell are
/// a geometric number, and the height after `k` steps is `U h Σ P(S > j)` for `j < k`, `S` the sum
/// of those numbers from the cell to the sea. The chances are worked out by convolution.
///
/// All terms are positive, so relative errors add: a chance of up to `steps` factors and sums is
/// off by a part of 10 · steps + 20 `HALF`s for each cell of the way at most; `P(S > j)` by that
/// absolutely, being at most 1.
#[test]
fn the_front_climbs_as_the_chances_say() {
    let (cells, steps) = (32, 300);
    let c = channel(cells);
    let rise = 1e-3 * 2000.0;
    let mut want = Vec::new();
    let mut sum = vec![0.0; steps];
    sum[0] = 1.0;
    for i in 0..cells {
        let f = cut(&c, (cells - i) as f64);
        let (q, p) = (1.0 / (1.0 + f), f / (1.0 + f));
        let alone: Vec<f64> = (0..steps).map(|k| p * q.powi(k as i32)).collect();
        sum = (0..steps)
            .map(|k| (0..=k).map(|j| sum[j] * alone[k - j]).sum())
            .collect();
        let (mut below, mut height) = (0.0, 0.0);
        want.push(
            sum.iter()
                .map(|chance| {
                    below += chance;
                    height += rise * (1.0 - below);
                    height
                })
                .collect::<Vec<f64>>(),
        );
    }
    let mut s = Scene::new(&c);
    let (mut compared, mut moving, mut worst, mut nearest) = (0, 0, 0.0_f64, 1.0_f64);
    for k in 1..=steps {
        s.land_steps(1, 1);
        let t = k as f64 * 2000.0;
        let (mut units, mut time, mut spread) = (0.0, 0.0, 0.0);
        for (i, z) in from_the_mouth(&mut s).into_iter().enumerate() {
            let f = cut(&c, (cells - i) as f64);
            units += (1.0 + f) / f;
            let part = ((i + 1) * (10 * steps + 20)) as f64 * HALF;
            // the numbers are chances of S > j for j = 0, 1, … and so hold from the first step on
            let height = want[i][k - 1];
            let off = units * UNIT + part * rise * k as f64;
            assert!((z - height).abs() <= off, "{k} {i}: {z} {height} {off}");
            worst = worst.max((z / height - 1.0).abs());
            compared += 1;

            // the smooth law: `U min(t, T)`, and how far the step may blur it
            time += 2000.0 / f;
            spread += 2000.0 / f * (2000.0 / f + 2000.0);
            let sharp = 1e-3 * t.min(time);
            let blur = 1e-3 * spread.sqrt() / 2.0;
            assert!(z <= sharp + off && z >= sharp - blur - off, "{k} {i}");
            moving += usize::from((t / time - 1.0).abs() < 0.2);
            nearest = nearest.min(1.0 - (sharp - z) / blur);
        }
    }
    println!("{compared} compared, {worst:e} off, {moving} near the front, blur left {nearest}");
    assert_eq!(compared, cells * steps);
    assert!(moving > 100, "{moving}");
}

/// oracle: at rest, without creep, each dry cell stands `U d / (K Aᵐ)` over the water downstream,
/// with the way and the area found by the slow search. The end is one of rounding, as above.
#[test]
fn a_land_at_rest_has_the_slope_of_its_area() {
    let mut compared = 0;
    let mut corners = 0;
    for (seed, cells, open) in [
        (1, [20, 17], [true, true, true, false]),
        (2, [32, 20], [false, true, false, false]),
        (3, [20, 17], [true, false, true, false]),
    ] {
        let mut dice = Dice(seed);
        let mut c = config(cells, |_, _| 12.5 + dice.roll());
        c.open = open;
        c.sea = fix(12.5);
        let mut s = Scene::new(&c);
        let steps = s.until_it_stands(3000);
        s.balance();
        let z = s.heights();
        let own = slow(&c, &z, c.sea);
        assert_eq!(s.with(|r| r.areas().to_vec()), own.area);
        assert_eq!(s.with(|r| r.water_levels().to_vec()), own.level);
        for (i, z) in z.iter().enumerate() {
            if own.level[i] != *z {
                continue;
            }
            let (below, far) = match own.to[i] {
                None => (c.sea, 1.0),
                Some((j, corner)) => (own.level[j], if corner { 2f64.sqrt() } else { 1.0 }),
            };
            let f = cut(&c, f64::from(own.area[i])) / far;
            let want = 2.0 / f;
            let off = (1.0 + f) / f * UNIT + 14.0 * HALF * want;
            let fall = (*z - below).to_f64();
            assert!((fall - want).abs() <= off, "{seed} {i}: {fall} {want}");
            compared += 1;
            corners += usize::from(far > 1.0);
        }
        println!("land {seed} stands after {steps} steps");
    }
    println!("{compared} dry cells, {corners} of them over a corner");
    assert_eq!(compared, 2 * 20 * 17 + 32 * 20);
    assert!(corners > 100, "{corners}");
}

/// oracle: `c (z₋ − 2 z + z₊) + U h = 0` with the sea one cell beyond each end has the parabola
/// `U x (X − x) / (2 D)`, `x` in cells from the sea, exactly. What is left of the start shrinks by
/// the factor of the slowest wave or faster: the parabola lies under 4/π times that wave of its own
/// height, and the step keeps "under". Rounding: a unit each step is a source like the uplift.
#[test]
fn creep_alone_rises_to_a_parabola() {
    let n = 20;
    let mut c = config([n, 1], |_, _| -3.0);
    c.open = [true, true, false, false];
    c.sea = fix(-3.0);
    c.erodibility = Fix128::ZERO;
    c.creep = Fix128::ONE;
    c.years_per_step = int(1000);
    c.pace = int(1000);
    let mut s = Scene::new(&c);
    let steps = 16_000;
    s.land_steps(steps / 100, 100);
    s.balance();
    let part = 1000.0 / 1e4;
    let width = (n + 1) as f64;
    let top = 1.0 / part * width * width / 8.0;
    let left = 4.0 / PI * top * (1.0 - 2.0 * part * (1.0 - (PI / width).cos())).powi(steps as i32);
    let mut worst = 0.0_f64;
    for (i, z) in s.heights().iter().enumerate() {
        let x = (i + 1) as f64;
        let want = x * (width - x) / (2.0 * part);
        let got = (*z + int(3)).to_f64();
        let off = left + top * UNIT + 8.0 * HALF * want;
        assert!((got - want).abs() <= off, "{i}: {got} {want} {off}");
        worst = worst.max((got / want - 1.0).abs());
    }
    println!("{worst:e} off, of the start at most {left:e} m left");
    assert!(left < 1e-12 && s.with(|r| r.cut_by_rivers()).is_zero());
}

/// oracle: a sine with its zeros at the sea on both sides keeps its form and shrinks by
/// `1 − 2 c (1 − cos(π / (n + 1)))` a step. Off by the rounding of the sine at the start, of the
/// factor in each step, and a unit a step.
#[test]
fn creep_alone_shrinks_a_sine_by_its_factor() {
    let n = 17;
    let wave = |i: usize| (PI * (i + 1) as f64 / (n + 1) as f64).sin();
    let mut c = config([1, n], |_, z| 40.0 * wave(z));
    c.open = [false, false, true, true];
    c.erodibility = Fix128::ZERO;
    c.uplift = Fix128::ZERO;
    c.creep = Fix128::ONE;
    c.years_per_step = int(1250);
    let part = 0.125;
    let mut s = Scene::new(&c);
    let factor = 1.0 - 2.0 * part * (1.0 - (PI / (n + 1) as f64).cos());
    let mut now = 40.0;
    for k in 1..=200 {
        s.land_steps(1, 1);
        now *= factor;
        let off = 40.0 * (6 * k + 12) as f64 * HALF + k as f64 * UNIT;
        for (i, z) in s.heights().iter().enumerate() {
            let want = now * wave(i);
            assert!((z.to_f64() - want).abs() <= off, "{k} {i}: {z:?} {want}");
        }
    }
    s.balance();
    assert!(now < 20.0, "{now}");
}

/// Water from a plane goes straight down, over the sides or over the corners, and the area of a
/// cell is the number of those above it.
#[test]
fn on_a_plane_the_area_is_what_lies_above() {
    let (nx, nz) = (9, 6);
    let mut s = Scene::new(&config([nx, nz], |x, _| x as f64));
    let areas = s.with(|r| r.areas().to_vec());
    for (i, a) in areas.iter().enumerate() {
        assert_eq!(*a as usize, nx - i % nx, "{i}");
    }
    let mut c = config([nx, nz], |x, z| (x + z) as f64);
    c.open = [true, false, true, false];
    c.sea = int(-5);
    let mut s = Scene::new(&c);
    let areas = s.with(|r| r.areas().to_vec());
    for (i, a) in areas.iter().enumerate() {
        assert_eq!(*a as usize, (nx - i % nx).min(nz - i / nx), "{i}");
    }
    assert_eq!(s.with(|r| r.water_levels().to_vec()), c.heights);
}

/// Written out by hand: all is level, so each cell sends its water to the one from which the queue
/// first reached it, which is the lowest number around it.
#[test]
fn over_level_land_the_way_is_the_one_of_the_queue() {
    let mut s = Scene::new(&config([5, 4], |_, _| 0.0));
    let want = [
        [14, 10, 6, 3, 1],
        [3, 3, 3, 2, 1],
        [2, 2, 2, 2, 1],
        [1, 1, 1, 1, 1],
    ];
    assert_eq!(s.with(|r| r.areas().to_vec()), want.concat());
}

#[test]
fn levels_ways_and_areas_are_those_of_the_slow_search() {
    let (mut wet, mut level_ways) = (0, 0);
    for seed in 0..24_u64 {
        let mut dice = Dice(seed);
        let cells = [3 + (seed as usize * 5) % 14, 2 + (seed as usize * 7) % 13];
        // whole metres, so that many are equal
        let steps = [4.0, 40.0][seed as usize % 2];
        let mut c = config(cells, |_, _| (dice.roll() * steps).floor());
        let edges = 1 + seed % 15;
        c.open = [1, 2, 4, 8].map(|bit| edges & bit != 0);
        c.sea = fix([-2.0, 0.0, 1.5][seed as usize % 3]);
        let own = slow(&c, &c.heights, c.sea);
        let mut s = Scene::new(&c);
        assert_eq!(s.with(|r| r.water_levels().to_vec()), own.level, "{seed}");
        assert_eq!(s.with(|r| r.areas().to_vec()), own.area, "{seed}");
        let whole: u32 = (0..own.to.len())
            .filter(|i| own.to[*i].is_none())
            .map(|i| own.area[i])
            .sum();
        assert_eq!(whole as usize, cells[0] * cells[1]);
        for (i, to) in own.to.iter().enumerate() {
            wet += usize::from(own.level[i] > c.heights[i]);
            level_ways += usize::from(to.is_some_and(|(j, _)| own.level[j] == own.level[i]));
        }
        // and after some steps, on heights that are no whole numbers
        s.land_steps(3, 1);
        let z = s.heights();
        let own = slow(&c, &z, c.sea);
        assert_eq!(s.with(|r| r.water_levels().to_vec()), own.level, "{seed}");
        assert_eq!(s.with(|r| r.areas().to_vec()), own.area, "{seed}");
        s.balance();
    }
    println!("{wet} cells under water, {level_ways} ways over level water");
    assert!(wet > 200 && level_ways > 200, "{wet} {level_ways}");
}

/// A basin of 5 m in a rim of 10 m, with a gap of 7 m towards the sea.
fn basin() -> RiverLandConfig {
    let (nx, nz) = (7, 5);
    let mut c = config([nx, nz], |x, z| {
        if (x, z) == (0, 2) {
            7.0
        } else if x == 0 || x == nx - 1 || z == 0 || z == nz - 1 {
            10.0
        } else {
            5.0 + (x + z) as f64 / 8.0
        }
    });
    c.uplift = Fix128::ZERO;
    // hard rock, so that the outlet wears through in many steps
    c.erodibility = fix(1e-5);
    c
}

#[test]
fn a_lake_drains_over_its_outlet_and_its_bed_is_not_cut() {
    let c = basin();
    let mut s = Scene::new(&c);
    let outlet = 2 * 7;
    let lake: Vec<usize> = (0..35)
        .filter(|i| c.heights[*i] < int(7) && *i != outlet)
        .collect();
    assert_eq!(lake.len(), 15);
    let levels = s.with(|r| r.water_levels().to_vec());
    for (i, level) in levels.iter().enumerate() {
        let want = if lake.contains(&i) {
            int(7)
        } else {
            c.heights[i]
        };
        assert_eq!(*level, want, "{i}");
    }
    // all but the four other cells of the open edge, which send theirs down to the sea at once
    assert_eq!(s.with(|r| r.areas()[outlet]), 35 - 4);
    let (mut before, mut wet_steps, mut last) = (c.heights.clone(), 0, int(7));
    for _ in 0..400 {
        let levels = s.with(|r| r.water_levels().to_vec());
        s.land_steps(1, 1);
        let now = s.heights();
        let mut wet = 0;
        for ((now, was), level) in now.iter().zip(&before).zip(&levels) {
            assert!(now <= was, "nothing is raised");
            if level > was {
                assert_eq!(now, was, "a bed is not cut");
                wet += 1;
            }
        }
        if wet > 0 {
            assert!(levels[lake[7]] <= last, "the lake only sinks");
            last = levels[lake[7]];
            wet_steps += 1;
        }
        before = now;
    }
    println!("{wet_steps} steps with a lake");
    assert!((3..400).contains(&wet_steps), "it drains, and not at once");
    assert_eq!(s.with(|r| r.water_levels().to_vec()), before);
    s.balance();
}

/// Level land over a low sea: all water leaves over the one open edge, and in one step of creep
/// only the cells on it sink, by `c` times their height over the sea.
#[test]
fn only_the_open_edge_lets_water_and_earth_out() {
    for side in 0..4 {
        let mut c = config([6, 5], |_, _| 0.0);
        c.open = [0, 1, 2, 3].map(|k| k == side);
        c.sea = int(-8);
        c.erodibility = Fix128::ZERO;
        c.uplift = Fix128::ZERO;
        c.creep = Fix128::ONE;
        c.years_per_step = int(1250);
        let mut s = Scene::new(&c);
        let areas = s.with(|r| r.areas().to_vec());
        s.land_steps(1, 1);
        let mut out = 0;
        for (i, z) in s.heights().iter().enumerate() {
            let (x, row) = (i % 6, i / 6);
            let edge = [x == 0, x == 5, row == 0, row == 4][side];
            assert_eq!(*z, int(-i64::from(edge)), "{side} {i}");
            out += if edge { areas[i] } else { 0 };
        }
        assert_eq!(out, 30, "{side}");
        s.balance();
    }
}

/// Under the sea nothing moves but by creep, and an even bed does not creep; the sea itself gives
/// nothing, neither to the bed nor to the ledger.
#[test]
fn a_sea_over_even_land_changes_nothing() {
    let mut c = config([6, 4], |_, _| 2.0);
    c.open = [true; 4];
    c.sea = int(9);
    c.creep = fix(0.5);
    c.uplift = Fix128::ZERO;
    let mut s = Scene::new(&c);
    s.land_steps(5, 1);
    assert_eq!(s.heights(), c.heights);
    s.with(|r| {
        assert!(r.crept_out().is_zero() && r.cut_by_rivers().is_zero());
        assert_eq!(r.water_levels(), &[int(9); 24]);
    });
}

/// oracle: every cell from its own neighbours, `c` times the differences at the start of the step,
/// and over an open edge only what stands above the sea.
#[test]
fn creep_leaves_over_an_edge_above_the_sea_and_never_returns() {
    let mut dice = Dice(5);
    let cells = [7, 5];
    let mut c = config(cells, |x, _| 3.0 * x as f64 - 8.0 + dice.roll());
    c.open = [true, true, true, false];
    c.erodibility = Fix128::ZERO;
    c.creep = Fix128::ONE;
    c.years_per_step = int(1250);
    c.uplift = Fix128::ZERO;
    let part = Fix128::from_ratio(1, 8);
    let mut s = Scene::new(&c);
    let mut z = c.heights.clone();
    let (mut out, mut held_back) = (Fix128::ZERO, 0);
    for _ in 0..12 {
        z = (0..z.len())
            .map(|i| {
                let mut now = z[i];
                for (j, corner) in around(cells, i) {
                    if !corner {
                        now = now + (z[j] - z[i]) * part;
                    }
                }
                let sides = open_sides(&c, i);
                if z[i] > Fix128::ZERO {
                    let flow = z[i] * part * int(sides as i64);
                    out = out + flow;
                    now = now - flow;
                } else {
                    held_back += sides;
                }
                now
            })
            .collect();
        s.land_steps(1, 1);
        assert_eq!(s.heights(), z);
        assert_eq!(s.with(|r| r.crept_out()), out);
        s.balance();
    }
    assert!(held_back > 20 && !out.is_zero(), "{held_back}");
}

/// oracle: the law knows heights only against the sea, so at rest the river is the same, lower.
/// Both ends of rounding lie within `(1 + F) / F` units a cell, as above.
#[test]
fn a_river_follows_a_falling_sea_down() {
    let c = channel(40);
    let mut s = Scene::new(&c);
    s.until_it_stands(2000);
    let high = s.heights();
    s.with(|r| r.set_sea(fix(12.5 - 30.0))).expect("a sea");
    let steps = s.until_it_stands(4000);
    let mut units = 0.0;
    for (i, (now, was)) in s.heights().iter().zip(&high).rev().enumerate() {
        let f = cut(&c, (40 - i) as f64);
        units += (1.0 + f) / f;
        let off = (*was - *now - int(30)).to_f64();
        assert!(off.abs() <= units * UNIT, "{i}: {off}");
    }
    println!("at rest again after {steps} steps");
    s.balance();
}

/// A land in which every part of the law is at work.
fn mixed() -> RiverLandConfig {
    let mut dice = Dice(11);
    let mut c = config([13, 9], |x, z| {
        let bowl = if (4..8).contains(&x) && (3..6).contains(&z) {
            -9.0
        } else {
            0.0
        };
        4.0 + 6.0 * dice.roll() + bowl
    });
    c.open = [true, false, false, true];
    c.creep = fix(0.3);
    c.sea = fix(1.25);
    c.years_per_step = int(1500);
    c.pace = int(100_000);
    c
}

/// That land after frames of uneven length, a hill and a hole made by hand, and a new sea and
/// uplift.
fn mixed_scene() -> Scene {
    let mut s = Scene::new(&mixed());
    for n in 0..30 {
        s.step(Fix128::from_ratio(3 + n * n % 31, 1000));
        s.with(|r| match n {
            7 => r.raise(int(900), int(300), int(210), fix(14.5)),
            11 => r.raise(int(500), int(500), int(120), int(-6)),
            15 => r.set_sea(fix(0.75)),
            19 => r.set_uplift(fix(2.5e-3)),
            // a lake that is still there at the end
            28 => r.raise(int(500), int(500), int(120), int(-25)),
            _ => Ok(()),
        })
        .expect("within the limits");
        s.balance();
    }
    s
}

#[test]
fn heights_are_what_the_ledger_tells() {
    let mut s = mixed_scene();
    s.with(|r| {
        assert!(r.steps() > 20 && !r.owed().is_zero());
        for part in [
            r.from_uplift(),
            r.cut_by_rivers(),
            r.crept_out(),
            r.from_hand(),
        ] {
            assert!(part > Fix128::ONE, "{part:?}");
        }
        assert!(r.heights().iter().zip(r.water_levels()).any(|(z, w)| z < w));
    });
}

/// `steps · step + owed` is the sum of all frames times the pace, and the heights after a number
/// of steps are the same whatever the frames were.
#[test]
fn the_clock_owes_what_is_left_and_frames_do_not_matter() {
    let c = mixed();
    let mut seen: BTreeMap<u64, Vec<Fix128>> = BTreeMap::new();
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
        for k in 0..60 {
            let dt = frames[k % frames.len()];
            sum = sum + dt * c.pace;
            s.step(dt);
            let (steps, owed, years) = s.with(|r| (r.steps(), r.owed(), r.years()));
            assert_eq!(int(1500 * steps as i64) + owed, sum);
            assert_eq!(years, int(1500 * steps as i64));
            assert!(!owed.is_negative() && owed < int(1500));
            let z = s.heights();
            if let Some(other) = seen.get(&steps) {
                assert_eq!(*other, z, "after {steps} steps");
                shared += 1;
            }
            seen.insert(steps, z);
        }
    }
    println!("{shared} compared");
    assert!(shared > 30, "{shared}");
}

fn refused(s: &mut Scene, dt: Fix128) {
    let before = s.with(|r| payload(r));
    s.world.step(dt).expect_err("refused");
    assert_eq!(
        s.world.fault(),
        Some(WorldFault::Participant {
            index: 0,
            kind: RIVER_LAND_PARTICIPANT_KIND,
            fault: ParticipantFault::OutOfRange,
        })
    );
    s.world.clear_fault();
    assert_eq!(s.with(|r| payload(r)), before);
}

#[test]
fn a_step_too_long_too_high_or_too_late_leaves_the_land() {
    // one second is one step
    let mut c = config([2, 2], |_, _| 0.0);
    c.uplift = Fix128::ZERO;
    let mut s = Scene::new(&c);
    // the step is 2000 years: a time cut off by a unit is 2000 units of a year short
    let longest = int(RIVER_LAND_MAX_STEPS + 1) - ULP;
    s.with(|r| {
        assert_eq!(r.steps_due(longest), Some(1 << 16));
        assert_eq!(r.steps_due(longest + ULP), None);
        assert_eq!(r.steps_due(Fix128::ONE - ULP), Some(0));
        assert_eq!(r.steps_due(Fix128::ONE), Some(1));
        assert_eq!(r.steps_due(Fix128::from_raw(i64::MAX, 0)), None);
    });
    refused(&mut s, longest + ULP);

    // 2 m a step from 99,997 m: one step fits, and two in one frame are both refused
    c.erodibility = Fix128::ZERO;
    c.uplift = fix(1e-3);
    c.heights[3] = int(99_997);
    let mut s = Scene::new(&c);
    refused(&mut s, int(2));
    s.step(Fix128::ONE);
    assert!((s.heights()[3].to_f64() - 99_999.0).abs() < 1e-9);
    refused(&mut s, Fix128::ONE);

    // the clock of the land ends at 2⁶⁰ years
    c.uplift = Fix128::ZERO;
    let mut s = Scene::new(&c);
    let last = (1_u64 << 60) / 2000;
    assert_eq!(RIVER_LAND_MAX_TOTAL, 1 << 60);
    let mut state = s.with(|r| payload(r));
    state[12..20].copy_from_slice(&(last + 1).to_le_bytes());
    assert_eq!(
        s.with(|r| r.check_state(&state)),
        Err(StateError::InvalidValue)
    );
    state[12..20].copy_from_slice(&(last - 1).to_le_bytes());
    s.with(|r| r.read_state(&state));
    s.step(Fix128::ONE);
    assert_eq!(s.with(|r| r.steps()), last);
    refused(&mut s, Fix128::ONE);
}

/// Each ledger up to 2⁶⁰ m, a step or a hand past it refused.
#[test]
fn a_ledger_ends_before_its_numbers_do() {
    let most = int(RIVER_LAND_MAX_TOTAL);
    let mut c = config([2, 2], |_, _| 5.0);
    c.creep = fix(0.5);
    c.open = [true; 4];
    let own = RiverLandParticipant::new(&c).expect("a land");
    let state = payload(&own);
    // what the two parts add and take cancels, so the sum still holds
    for (up, down) in [(RISEN, RIVERS), (RISEN, CREPT), (HAND, RIVERS)] {
        let with = |x: Fix128| {
            let mut full = state.clone();
            put(&mut full, up, x);
            put(&mut full, down, x);
            full
        };
        own.check_state(&with(most)).expect("just within");
        assert_eq!(
            own.check_state(&with(most + ULP)),
            Err(StateError::InvalidValue)
        );
        let mut s = Scene::of(own.clone());
        s.with(|r| r.read_state(&with(most)));
        refused(&mut s, Fix128::ONE);
        if up == HAND {
            let far = int(1000);
            let before = s.with(|r| payload(r));
            let more = s.with(|r| r.raise(far, far, far * int(2), Fix128::ONE));
            assert_eq!(more, Err(LandChangeError::Range));
            assert_eq!(s.with(|r| payload(r)), before);
            s.with(|r| r.raise(far, far, far * int(2), -Fix128::ONE))
                .expect("away from the end");
        }
    }
}

/// oracle: the cells whose middle lies in the circle, counted here.
#[test]
fn a_hand_raises_the_cells_in_its_circle() {
    let mut s = Scene::new(&config([12, 9], |x, z| (x * z) as f64));
    let before = floats(&s.heights());
    let (cx, cz, radius) = (430.0, 610.0, 245.0);
    s.with(|r| r.raise(fix(cx), fix(cz), fix(radius), fix(2.5)))
        .expect("within the limits");
    let mut count = 0;
    for (i, z) in floats(&s.heights()).into_iter().enumerate() {
        let x = 100.0 * ((i % 12) as f64 + 0.5) - cx;
        let y = 100.0 * ((i / 12) as f64 + 0.5) - cz;
        let inside = x.hypot(y) <= radius;
        count += i64::from(inside);
        assert_eq!(z, before[i] + if inside { 2.5 } else { 0.0 }, "{i}");
    }
    assert!((15..25).contains(&count), "{count}");
    let given = s.with(|r| r.from_hand());
    assert_eq!(given, fix(2.5) * int(count));
    // a circle that just reaches a middle, and one that just does not
    s.with(|r| r.raise(int(50), int(80), int(30), Fix128::ONE))
        .expect("on the circle");
    assert_eq!(s.with(|r| r.from_hand()), given + Fix128::ONE);
    assert_eq!(
        s.with(|r| r.raise(int(50), int(80), fix(29.9), Fix128::ONE)),
        Err(LandChangeError::Miss)
    );
    s.balance();
}

/// The water is worked out anew after a hand or a new sea, not only after a step.
#[test]
fn the_water_follows_the_hand_and_the_sea() {
    let c = basin();
    let mut s = Scene::new(&c);
    let level = |s: &mut Scene| s.with(|r| r.water_levels()[2 * 7 + 3]);
    assert_eq!(level(&mut s), int(7));
    // 2 m on the outlet
    s.with(|r| r.raise(int(50), int(250), int(10), int(2)))
        .expect("the outlet");
    assert_eq!(level(&mut s), int(9));
    s.with(|r| r.set_sea(fix(9.5))).expect("a sea");
    assert_eq!(level(&mut s), fix(9.5));
}

#[test]
fn a_change_past_a_limit_is_refused_by_name_and_changes_nothing() {
    let mut s = Scene::new(&config([12, 9], |x, z| (x * z) as f64));
    let before = s.with(|r| payload(r));
    let far = int(100_000_000);
    let most = Fix128::from_raw(i64::MAX, 0);
    let least = Fix128::from_raw(i64::MIN, 0);
    let one = Fix128::ONE;
    let mut tried = 0;
    for (x, z, radius, metres, want) in [
        (int(100), int(100), int(10), one, LandChangeError::Miss),
        (int(50), int(50), -one, one, LandChangeError::Miss),
        (far, far, int(1000), one, LandChangeError::Miss),
        (far + ULP, one, one, one, LandChangeError::Range),
        (one, -far - ULP, one, one, LandChangeError::Range),
        (one, one, most, one, LandChangeError::Range),
        (least, one, one, one, LandChangeError::Range),
        (one, one, far, int(100_000), LandChangeError::Limit),
        (one, one, far, int(-100_001), LandChangeError::Limit),
        (one, one, far, most, LandChangeError::Limit),
        (one, one, far, least, LandChangeError::Limit),
    ] {
        assert_eq!(s.with(|r| r.raise(x, z, radius, metres)), Err(want));
        assert_eq!(s.with(|r| payload(r)), before, "{tried}");
        tried += 1;
    }
    assert_eq!(tried, 11);
    for wrong in [fix(1e5 * BEYOND), fix(-1e5 * BEYOND), most, least] {
        assert_eq!(s.with(|r| r.set_sea(wrong)), Err(LandChangeError::Limit));
        assert_eq!(s.with(|r| payload(r)), before);
    }
    for wrong in [fix(0.1 * BEYOND), -ULP, most, least] {
        assert_eq!(s.with(|r| r.set_uplift(wrong)), Err(LandChangeError::Limit));
        assert_eq!(s.with(|r| payload(r)), before);
    }
    for right in [1e5, -1e5] {
        s.with(|r| r.set_sea(fix(right))).expect("at the limit");
        assert_eq!(s.with(|r| r.sea()), fix(right));
    }
    for right in [0.1, 0.0] {
        s.with(|r| r.set_uplift(fix(right))).expect("at the limit");
        assert!((s.with(|r| r.uplift().to_f64()) - right).abs() < 1e-17);
    }
    assert_eq!(
        [
            LandChangeError::Miss,
            LandChangeError::Limit,
            LandChangeError::Range
        ]
        .map(LandChangeError::word),
        ["miss", "limit", "range"]
    );
}

/// Built at its limits from decimals, or brought there by the hand: the saved state is one the
/// land takes back.
#[test]
fn a_land_at_its_limits_takes_its_own_state_back() {
    let mut tried = 0;
    for (from, by) in [(99_999.9, 0.1), (99_999.3, 0.7), (-99_999.8, -0.2)] {
        let side = f64::signum(by);
        let mut c = config([3, 2], |_, _| from);
        c.uplift = fix(0.1);
        c.sea = fix(1e5 * side);
        let mut raised = RiverLandParticipant::new(&c).expect("a land");
        raised
            .raise(int(100), int(100), int(1000), fix(by))
            .expect("to the limit");
        c.heights.fill(fix(1e5 * side));
        for own in [raised, RiverLandParticipant::new(&c).expect("a land")] {
            assert!(own
                .heights()
                .iter()
                .all(|z| (z.to_f64() - 1e5 * side).abs() < 1e-9));
            let state = payload(&own);
            own.check_state(&state).expect("its own state");
            let mut again = own.clone();
            again.read_state(&state);
            assert_eq!(payload(&again), state);
            tried += 1;
        }
    }
    assert_eq!(tried, 6);
}

#[test]
fn a_land_ends_on_the_pinned_digest() {
    let mut s = mixed_scene();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut add = |bytes: &[u8]| {
        for b in bytes {
            h = (h ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    add(&s.with(|r| payload(r)));
    // the water is no state, so it is added here
    for f in s.with(|r| r.water_levels().to_vec()) {
        add(&f.hi.to_le_bytes());
        add(&f.lo.to_le_bytes());
    }
    for a in s.with(|r| r.areas().to_vec()) {
        add(&a.to_le_bytes());
    }
    println!("payload and water digest {h:#018x}");
    assert_eq!(h, 0x7cfa_2457_9286_5626, "{h:#018x}");
}

/// The sea and the uplift set after the start are in the saved state.
#[test]
fn a_restored_land_runs_on_bit_for_bit() {
    let mut a = mixed_scene();
    let blob = a.world.snapshot_world();
    let mut b = Scene::new(&mixed());
    b.world.restore_world(&blob).expect("the same land");
    assert_eq!(b.with(|r| (r.sea(), r.uplift())), (fix(0.75), fix(2.5e-3)));
    for _ in 0..20 {
        a.step(Fix128::from_ratio(1, 50));
        b.step(Fix128::from_ratio(1, 50));
        assert_eq!(a.world.snapshot_world(), b.world.snapshot_world());
        assert_eq!(
            a.with(|r| r.water_levels().to_vec()),
            b.with(|r| r.water_levels().to_vec())
        );
    }
    assert_ne!(a.world.snapshot_world(), blob);
}

#[test]
fn the_observations_are_the_clock_and_the_top() {
    let mut s = mixed_scene();
    let Some(Observed::Exact(seen)) = s.world.observe_participant(0) else {
        panic!("a land without a fault is observed");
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
    let (steps, owed) = s.with(|r| (r.steps(), r.owed()));
    assert_eq!(of(RIVER_LAND_OBS_STEPS), int(steps as i64));
    assert_eq!(of(RIVER_LAND_OBS_OWED), owed);
    let mut z = s.heights();
    z.sort();
    assert_eq!(of(RIVER_LAND_OBS_TOP), z[z.len() - 1]);
}

/// A payload of another land is refused: one setting changed at a time. The sea, the uplift and
/// the heights can change, so they are in the payload itself.
#[test]
fn every_setting_is_in_the_digest() {
    let c = mixed();
    let own = RiverLandParticipant::new(&c).expect("a land");
    let state = payload(&own);
    let more = |x: Fix128| x * fix(1.0625);
    let mut others = vec![c.clone(); 10];
    others[0].cells = [9, 13];
    others[1].cell = more(c.cell);
    others[2].erodibility = more(c.erodibility);
    others[3].area_exponent = more(c.area_exponent);
    others[4].creep = more(c.creep);
    others[5].years_per_step = more(c.years_per_step);
    others[6].pace = more(c.pace);
    others[7].open = [true, false, true, false];
    others[8].open = [false, true, false, true];
    others[9].open = [true; 4];
    for (k, c) in others.iter().enumerate() {
        let other = RiverLandParticipant::new(c).expect("a land");
        assert_ne!(payload(&other)[4..12], state[4..12], "{k}");
        assert!(other.check_state(&state).is_err(), "{k}");
    }
    let mut same = c.clone();
    same.sea = int(3);
    same.uplift = Fix128::ZERO;
    same.heights.fill(int(8));
    let mut same = RiverLandParticipant::new(&same).expect("a land");
    same.read_state(&state);
    assert_eq!(payload(&same), state);
}

#[test]
fn a_damaged_payload_is_refused() {
    let mut s = mixed_scene();
    let (state, own) = s.with(|r| (payload(r), r.clone()));
    let expected = state.len();
    assert_eq!(expected, HEAD + 16 * 13 * 9);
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
    let was = |at: usize| numbers(&state[at..at + 16], 0)[0];
    let most = int(100_000);
    refuse("owed below 0", &[(OWED, -ULP)]);
    refuse("a whole step owed", &[(OWED, own.step_length())]);
    refuse("uplift below 0", &[(UPLIFT, -ULP)]);
    refuse(
        "uplift too fast",
        &[(UPLIFT, Fix128::from_ratio(1, 10) + ULP)],
    );
    refuse("sea too high", &[(SEA, most + ULP)]);
    refuse("sea too low", &[(SEA, -most - ULP)]);
    for at in [START, RISEN, RIVERS, CREPT, HAND, HEAD + 16 * 57] {
        refuse("one bit of a sum", &[(at, was(at) + ULP)]);
    }
    // the sums hold in these, so that only the range can refuse them
    let much = most * int(13 * 9) + Fix128::ONE;
    refuse(
        "start past all cells",
        &[(START, much), (HAND, was(HAND) + was(START) - much)],
    );
    for at in [RISEN, RIVERS, CREPT] {
        let sign = if at == RISEN { int(1) } else { int(-1) };
        refuse(
            "a part that cannot be below 0",
            &[(at, -ULP), (HAND, was(HAND) + sign * (was(at) + ULP))],
        );
    }
    let last = HEAD + 16 * 116;
    for x in [most + Fix128::ONE, -most - Fix128::ONE] {
        refuse("a height", &[(last, x), (HAND, was(HAND) + x - was(last))]);
    }
    let far = Fix128::from_raw(i64::MAX, 0);
    refuse("sums out of range", &[(RISEN, far), (RIVERS, far)]);
    assert_eq!(tried, 6 + 6 + 1 + 3 + 2 + 1);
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
fn a_land_outside_its_limits_is_refused_by_the_first_one() {
    // wide limits for one number at a time: no creep, and a rock that is hardly cut
    let mut tried = 0;
    let mut check = |edit: &dyn Fn(&mut RiverLandConfig), want: Result<(), RiverLandError>| {
        let mut c = config([4, 3], |_, _| 1.0);
        c.erodibility = fix(1e-9);
        edit(&mut c);
        assert_eq!(RiverLandParticipant::new(&c).map(|_| ()), want, "{tried}");
        tried += 1;
    };
    check(&|_| {}, Ok(()));
    let few = Err(RiverLandError::Cells);
    for (nx, nz, want) in [
        (0, 4, few),
        (4, 0, few),
        (3, 1, few),
        (4, 1, Ok(())),
        (1, 4, Ok(())),
        (128, 32, Ok(())),
        (32, 128, Ok(())),
        (129, 1, few),
        (1, 129, few),
        (128, 33, few),
        (usize::MAX, 2, few),
    ] {
        check(
            &|c| {
                c.cells = [nx, nz];
                c.heights = vec![Fix128::ONE; nx.saturating_mul(nz).min(5000)];
            },
            want,
        );
    }
    check(&|c| c.heights.truncate(11), few);
    check(&|c| c.heights.push(Fix128::ONE), few);
    let mut both =
        |set: &dyn Fn(&mut RiverLandConfig, Fix128), [low, high]: [i64; 2], why: RiverLandError| {
            check(&|c| set(c, int(low)), Ok(()));
            check(&|c| set(c, int(high)), Ok(()));
            check(&|c| set(c, int(low) - ULP), Err(why));
            check(&|c| set(c, int(high) + ULP), Err(why));
            check(&|c| set(c, Fix128::from_raw(i64::MIN, 0)), Err(why));
            check(&|c| set(c, Fix128::from_raw(i64::MAX, 0)), Err(why));
        };
    both(&|c, x| c.cell = x, [1, 10_000], RiverLandError::Cell);
    both(
        &|c, x| c.erodibility = x,
        [0, 1],
        RiverLandError::Erodibility,
    );
    both(
        &|c, x| c.area_exponent = x,
        [0, 1],
        RiverLandError::Exponent,
    );
    both(
        &|c, x| {
            c.creep = x;
            c.cell = int(10_000);
        },
        [0, 100],
        RiverLandError::Creep,
    );
    both(
        &|c, x| c.years_per_step = x,
        [1, 1_000_000],
        RiverLandError::Step,
    );
    both(&|c, x| c.pace = x, [0, 10_000_000], RiverLandError::Pace);
    // these are bounds of the state, so what is off by rounding is brought to them
    let rate = Err(RiverLandError::Uplift);
    for (x, want) in [
        (Fix128::ZERO, Ok(())),
        (-ULP, rate),
        (Fix128::from_ratio(1, 10), Ok(())),
        (fix(0.1), Ok(())),
        (fix(0.1 * BEYOND), rate),
        (Fix128::from_raw(i64::MIN, 0), rate),
    ] {
        check(&|c| c.uplift = x, want);
    }
    for sign in [1.0, -1.0] {
        for (x, want) in [(1.0, Ok(())), (BEYOND, Err(RiverLandError::Height))] {
            check(&|c| c.sea = fix(1e5 * sign * x), want);
            check(&|c| c.heights[11] = fix(1e5 * sign * x), want);
        }
    }
    check(&|c| c.open = [false; 4], Err(RiverLandError::Shut));
    // creep times step an eighth of the area, written as decimals
    for (creep, years, cell) in [
        (0.1, 12_500, 100),
        (0.01, 1250, 10),
        (0.7, 560, 56),
        (0.3, 1500, 60),
        (1.6, 500, 80),
    ] {
        let exact = f64::from(cell) * f64::from(cell) / 8.0 / f64::from(years);
        let within = (creep / exact - 1.0).abs() < 1e-14;
        let of = |creep: f64| {
            move |c: &mut RiverLandConfig| {
                c.creep = fix(creep);
                c.years_per_step = int(years.into());
                c.cell = int(cell.into());
            }
        };
        assert!(within, "{creep}");
        check(&of(creep), Ok(()));
        check(&of(exact), Ok(()));
        check(&of(exact * BEYOND), Err(RiverLandError::Loose));
    }
    // K h A / l for the water of 2048 cells of 1024 m in 2¹⁹ years is 2⁴⁰
    for (part, want) in [
        (1.0, Ok(())),
        (1.0 / BEYOND, Ok(())),
        (BEYOND, Err(RiverLandError::Swift)),
    ] {
        check(
            &|c| {
                c.cells = [64, 32];
                c.heights = vec![Fix128::ONE; 2048];
                c.erodibility = Fix128::ONE;
                c.area_exponent = Fix128::ONE;
                c.cell = int(1024);
                c.years_per_step = fix(f64::from(1 << 19) * part);
            },
            want,
        );
    }
    println!("{tried} tried");
    assert_eq!(tried, 1 + 11 + 2 + 6 * 6 + 6 + 8 + 1 + 15 + 3);
    let words = [
        (RiverLandError::Shut, Some("shut")),
        (RiverLandError::Loose, Some("loose")),
        (RiverLandError::Swift, Some("swift")),
        (RiverLandError::Cells, None),
        (RiverLandError::Height, None),
    ];
    for (why, word) in words {
        assert_eq!(why.word(), word);
    }
}

/// Every product of the law holds at the corners of the ranges: a step is made, the ledger closes,
/// no height leaves the range of the land, the sea and the uplift, and the land takes its own state
/// back.
#[test]
fn the_corners_of_the_ranges_can_be_held() {
    let (mut built, mut swift) = (0, 0);
    for corner in 0..256_u32 {
        let pick = |bit: u32, low: f64, high: f64| {
            if (corner >> bit) & 1 == 0 {
                low
            } else {
                high
            }
        };
        let cells = if (corner >> 7) & 1 == 0 {
            [2, 2]
        } else {
            [40, 3]
        };
        let (cell, years) = (pick(0, 1.0, 1e4), pick(1, 1.0, 1e6));
        let (rock, power) = (pick(2, 0.0, 1.0), pick(3, 0.0, 1.0));
        let mut c = config(cells, |x, z| if (x + z) % 2 == 0 { -1e5 } else { 0.0 });
        c.cell = fix(cell);
        c.years_per_step = fix(years);
        c.pace = int(10_000_000);
        c.erodibility = fix(rock);
        c.area_exponent = fix(power);
        c.uplift = fix(pick(4, 0.0, 0.1));
        c.creep = fix(pick(5, 0.0, (cell * cell / years / 8.0).min(100.0)));
        c.sea = fix(pick(6, -1e5, 0.0));
        c.open = [true; 4];
        let most = rock * years * ((cells[0] * cells[1]) as f64 * cell * cell).powf(power) / cell;
        if most > 2f64.powi(40) {
            let refused = RiverLandParticipant::new(&c).map(|_| ());
            assert_eq!(refused, Err(RiverLandError::Swift), "{corner}");
            swift += 1;
            continue;
        }
        let mut s = Scene::new(&c);
        s.step(c.years_per_step / c.pace + ULP);
        s.balance();
        let (steps, state) = s.with(|r| (r.steps(), payload(r)));
        assert_eq!(steps, 1, "{corner}");
        s.with(|r| r.check_state(&state)).expect("its own");
        assert!(s
            .heights()
            .iter()
            .all(|z| (int(-100_000)..=int(100_000)).contains(z)));
        built += 1;
    }
    println!("{built} built, {swift} too swift");
    assert_eq!(built + swift, 256);
    assert!(swift > 5 && built > 200, "{built} {swift}");
}
