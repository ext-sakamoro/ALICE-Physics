//! A gathered body of fluid on a level floor with friction: how far it slides, whether it stays in
//! place, and how it moves when left alone, pulled, flung or poked.
//!
//! 250 particles of spacing 0.053 m (37 l), viscosity 1, one substep of 4 iterations at 60 steps a
//! second, no confinement, gravity 7.6 m/s^2, and a pull toward the centre written into the
//! velocities once per step. `CONTROL` first shows that a fluid used again for another start gives
//! the same bits as a new one, otherwise the run stops.
//!
//! Arguments: `check` (only the comparison above), `one` (one start, timed), `all` (6 coefficients, 10 starts), `slow MU..` (slides at
//! 1 and 2 m/s), `long MU` (600 s). MU in tenths. Places are written to `places/` as `f32`
//! x, y, z in cm, y up, floor at 0.
//!
//! Author: Moroya Sakamoto

#![allow(dead_code)]

use alice_physics_core::fluid::{Fluid, FluidConfig, FrictionCoefficient};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use std::fs::{create_dir_all, File};
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::SystemTime;

type V = [f64; 3];
const RATE: usize = 60;
const COUNT: usize = 250;
const SPACING: f64 = 0.053;
const G: f64 = 7.6;
/// how far the floor's map reaches beyond the block sideways (m)
const REACH: f64 = 4.5;
/// half the width of the block the box is counted from (m)
const HALF: f64 = 0.265;
const DT: f64 = 1.0 / RATE as f64;

struct Draw(u64);
impl Draw {
    fn unit(&mut self) -> f64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn signed(&mut self) -> f64 {
        2.0 * self.unit() - 1.0
    }
    /// evenly distributed direction in N dimensions, by rejection
    fn direction<const N: usize>(&mut self) -> [f64; N] {
        loop {
            let mut v = [0.0; N];
            v.iter_mut().for_each(|c| *c = self.signed());
            let l = v.iter().map(|c| c * c).sum::<f64>();
            if l > 0.01 && l <= 1.0 {
                return v.map(|c| c / l.sqrt());
            }
        }
    }
}

struct Start {
    places: Vec<Vec3Fix>,
    /// horizontal direction of the fling, x and z
    fling: [f64; 2],
}

/// the 250 lattice points nearest to a centre, turned, each moved by up to 1 % of a spacing, the
/// lowest half a spacing above the floor
fn start(seed: u64) -> Start {
    let mut draw = Draw(seed);
    let mut cells: Vec<[i32; 3]> = Vec::new();
    for x in -6..=6 {
        for y in -6..=6 {
            for z in -6..=6 {
                cells.push([x, y, z]);
            }
        }
    }
    cells.sort_by_key(|c| (c.iter().map(|v| v * v).sum::<i32>(), *c));
    let [w, x, y, z] = draw.direction::<4>();
    let turn = [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ];
    let mut at: Vec<V> = Vec::with_capacity(COUNT);
    for c in &cells[..COUNT] {
        let off = draw.direction::<3>();
        let by = 0.01 * draw.unit();
        let mut p = [0.0; 3];
        for (a, row) in turn.iter().enumerate() {
            let on_lattice: f64 = row.iter().zip(c).map(|(m, v)| m * f64::from(*v)).sum();
            p[a] = SPACING * (on_lattice + by * off[a]);
        }
        at.push(p);
    }
    let low = at.iter().map(|p| p[1]).fold(f64::MAX, f64::min);
    let places = at
        .iter()
        .map(|p| fix([p[0], p[1] - low + SPACING / 2.0, p[2]]))
        .collect();
    Start {
        places,
        fling: draw.direction::<2>(),
    }
}

fn fix(v: V) -> Vec3Fix {
    Vec3Fix::new(
        Fix128::from_f64(v[0]),
        Fix128::from_f64(v[1]),
        Fix128::from_f64(v[2]),
    )
}
fn f64s(v: Vec3Fix) -> V {
    [v.x.to_f64(), v.y.to_f64(), v.z.to_f64()]
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn mean(v: &[Vec3Fix]) -> V {
    let sum = v.iter().fold(Vec3Fix::ZERO, |a, p| a + *p);
    f64s(sum * (Fix128::ONE / Fix128::from_int(v.len() as i64)))
}
fn median(values: &[f64]) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    let m = v.len() / 2;
    if v.len() % 2 == 1 {
        v[m]
    } else {
        (v[m - 1] + v[m]) / 2.0
    }
}
fn seconds(since: SystemTime) -> f64 {
    since.elapsed().map_or(f64::NAN, |d| d.as_secs_f64())
}

/// a fluid over the level floor; `reach` is how far its map goes beyond the block
fn build(reach: f64) -> Fluid {
    let s = Fix128::from_ratio(53, 1000);
    let h = s + s;
    let rho = Fix128::from_int(1000);
    let config = FluidConfig {
        kernel_radius: h,
        rest_spacing: s,
        particle_mass: FluidConfig::lattice_mass(rho, h, s),
        substeps: 1,
        iterations: 4,
        viscosity: Fix128::ONE,
        vorticity_strength: Fix128::ZERO,
        gravity: Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(-76, 10), Fix128::ZERO),
        ..FluidConfig::default()
    };
    let floor = SdfCollider::new_static(
        Box::new(ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0))),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a field without walls");
    let side = HALF + reach;
    Fluid::new(start(1).places, config)
        .with_sdf_body(
            floor,
            fix([-side, -3.0 * SPACING, -side]),
            fix([side, 4.0 * SPACING, side]),
        )
        .expect("the field has no walls")
}

#[derive(Clone)]
struct State {
    places: Vec<Vec3Fix>,
    speeds: Vec<Vec3Fix>,
}
fn set(fluid: &mut Fluid, s: &State) {
    fluid.positions.clone_from(&s.places);
    fluid.velocities.clone_from(&s.speeds);
}
fn get(fluid: &Fluid) -> State {
    State {
        places: fluid.positions.clone(),
        speeds: fluid.velocities.clone(),
    }
}

/// what is seen over all steps of a row
#[derive(Default)]
struct Watch {
    beyond: usize,
    steps: usize,
    hash: u64,
    slide: Option<Slide>,
}

/// a slide, from the fling on, whatever is read meanwhile
struct Slide {
    from: V,
    start: V,
    dir: [f64; 2],
    before: [f64; 2],
    given: [f64; 2],
    gap: f64,
    /// largest level change of the sum by the viscosity and by the cohesion in a step, and the steps with one (m/s)
    stages: [(f64, usize); 2],
    side: f64,
    path: Vec<Moment>,
}
#[derive(Clone, Copy)]
struct Moment {
    /// level distance from the start of the slide (m)
    way: f64,
    /// level and upward speed of the mean (m/s)
    level: f64,
    up: f64,
    /// height of the mean and of the highest particle (m)
    heights: [f64; 2],
    /// turning about the level axis across the path, forward positive (rad/s)
    turning: f64,
}

fn heights(fluid: &Fluid) -> [f64; 2] {
    let top = fluid
        .positions
        .iter()
        .map(|p| p.y.to_f64())
        .fold(f64::MIN, f64::max);
    [mean(&fluid.positions)[1], top]
}

impl Slide {
    /// gives every particle the same level speed and begins to watch
    fn fling(fluid: &mut Fluid, speed: f64, dir: [f64; 2]) -> Self {
        let kick = fix([speed * dir[0], 0.0, speed * dir[1]]);
        for v in &mut fluid.velocities {
            *v = *v + kick;
        }
        Self {
            from: mean(&fluid.positions),
            start: mean(&fluid.velocities),
            dir,
            before: heights(fluid),
            given: [0.0; 2],
            gap: 0.0,
            stages: [(0.0, 0); 2],
            side: 0.0,
            path: Vec::new(),
        }
    }

    fn after_step(&mut self, fluid: &Fluid) {
        let mass = fluid.config.particle_mass.to_f64() * COUNT as f64;
        let u = mean(&fluid.velocities);
        let impulse = f64s(fluid.body_impulses()[0]);
        self.given[0] += impulse[0];
        self.given[1] += impulse[2];
        // the pull, the pushes and the viscosity keep the sum: only the floor changes it
        self.gap = self
            .gap
            .max((u[0] - self.start[0] + self.given[0] / mass).abs())
            .max((u[2] - self.start[2] + self.given[1] / mass).abs());
        let sums = fluid.step_momentum();
        for (slot, s) in self.stages.iter_mut().zip([sums.viscosity, sums.cohesion]) {
            let s = f64s(s);
            let change = s[0].abs().max(s[2].abs()) / COUNT as f64;
            slot.0 = slot.0.max(change);
            slot.1 += usize::from(change > 1e-14);
        }
        let [a, b] = self.given;
        self.side = self.side.max((a * a + b * b).sqrt() / mass);
        self.path.push(Moment {
            way: level(mean(&fluid.positions), self.from),
            level: (u[0] * u[0] + u[2] * u[2]).sqrt(),
            up: u[1],
            heights: heights(fluid),
            turning: turning_about(fluid, [self.dir[1], -self.dir[0]]),
        });
    }

    /// prints the row; returns whether the mean had stopped by 5 s
    fn end(self, mu: i64, speed: f64, tag: &str) -> bool {
        let path = &self.path;
        println!(
            "STAGES {tag} steps {} viscosity {:.3e} in {} cohesion {:.3e} in {} gap {:.3e}",
            path.len(),
            self.stages[0].0,
            self.stages[0].1,
            self.stages[1].0,
            self.stages[1].1,
            self.gap
        );
        let first = (self.start[0] * self.start[0] + self.start[2] * self.start[2]).sqrt();
        let stop = (0..path.len()).find(|&t| {
            t + RATE <= path.len() && path[t..t + RATE].iter().all(|p| p.level < 0.05 * first)
        });
        // the shortest time friction allows, from the positions alone
        let bound = stop
            .filter(|_| mu > 0)
            .map(|t| (0.95 * first / (mu as f64 / 10.0) - (path[t].up - self.start[1])) / G);
        let time = |t: usize| (t + 1) as f64 * DT;
        let sliding = &path[..stop.map_or(path.len(), |t| t + 1)];
        let high = |k: usize| {
            sliding
                .iter()
                .map(|p| p.heights[k])
                .fold(self.before[k], f64::max)
        };
        let (mut angle, mut most) = (0.0_f64, 0.0_f64);
        for p in sliding {
            angle += p.turning * DT;
            most = most.max(angle.abs());
        }
        let last = path.last().expect("the slide has steps");
        let kept = match (stop, bound) {
            (Some(t), Some(b)) => u8::from(time(t) >= b).to_string(),
            _ => "none".to_string(),
        };
        println!(
            "SLIDE {tag} speed {speed} start {first:.5} distance_m {:.4} time_s {:.4} bound_s \
             {:.4} kept {kept} end_m {:.4} seconds {:.2} mean_height_m {:.4} {:.4} {:.4} top_m \
             {:.4} {:.4} {:.4} turned_deg {:.1} largest_deg {:.1} floor_gap {:.3e} floor_side \
             {:.3e}",
            stop.map_or(f64::NAN, |t| path[t].way),
            stop.map_or(f64::NAN, time),
            bound.unwrap_or(f64::NAN),
            last.way,
            time(path.len() - 1),
            self.before[0],
            high(0),
            last.heights[0],
            self.before[1],
            high(1),
            last.heights[1],
            angle.to_degrees(),
            most.to_degrees(),
            self.gap,
            self.side,
        );
        stop.is_some_and(|t| t < 5 * RATE)
    }
}

/// one step: the pull toward the centre, the hand's acceleration if there is one, then the crate;
/// what is watched is read after it
fn step(fluid: &mut Fluid, hand: Option<V>, watch: &mut Watch) {
    let dt = Fix128::from_ratio(1, RATE as i64);
    let n = fluid.positions.len();
    let sum = fluid.positions.iter().fold(Vec3Fix::ZERO, |a, p| a + *p);
    let middle = sum * (Fix128::ONE / Fix128::from_int(n as i64));
    let gain = Fix128::from_int(58) * dt;
    let upright = gain * Fix128::from_ratio(55, 100);
    let by_hand = hand.map_or(Vec3Fix::ZERO, |goal| {
        let m = f64s(middle);
        let mut a = [0.0; 3];
        for k in 0..3 {
            a[k] = ((goal[k] - m[k]) * 45.0).clamp(-15.0, 15.0) * DT;
        }
        fix(a)
    });
    for (v, p) in fluid.velocities.iter_mut().zip(&fluid.positions) {
        v.x = v.x + (middle.x - p.x) * gain + by_hand.x;
        v.y = v.y + (middle.y - p.y) * upright + by_hand.y;
        v.z = v.z + (middle.z - p.z) * gain + by_hand.z;
    }
    fluid.step(dt).expect("the solid has no walls");
    watch.steps += 1;
    let side = Fix128::from_f64(HALF + REACH);
    for p in &fluid.positions {
        if p.x < -side || p.x > side || p.z < -side || p.z > side {
            watch.beyond += 1;
        }
        for c in [p.x, p.y, p.z] {
            watch.hash = (watch.hash ^ c.lo ^ (c.hi as u64).rotate_left(32))
                .wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    if let Some(slide) = watch.slide.as_mut() {
        slide.after_step(fluid);
    }
}

struct Places(BufWriter<File>, usize);
impl Places {
    fn new(name: &str) -> Self {
        create_dir_all("places").expect("a directory for the places");
        let file = File::create(format!("places/{name}.f32")).expect("a file for the places");
        Self(BufWriter::new(file), 0)
    }
    fn add(&mut self, fluid: &Fluid) {
        for p in &fluid.positions {
            for c in f64s(*p) {
                self.0
                    .write_all(&((c * 100.0) as f32).to_le_bytes())
                    .expect("room for the places");
            }
        }
        self.1 += 1;
    }
    fn end(mut self) -> usize {
        self.0.flush().expect("room for the places");
        self.1
    }
}

/// rigid turning about the mean, about the axes x, y, z (rad/s), each from its own moment
fn turning(fluid: &Fluid) -> V {
    let (c, u) = (mean(&fluid.positions), mean(&fluid.velocities));
    let (mut l, mut i) = ([0.0; 3], [0.0; 3]);
    for (p, v) in fluid.positions.iter().zip(&fluid.velocities) {
        let (p, v) = (f64s(*p), f64s(*v));
        let r = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
        let w = [v[0] - u[0], v[1] - u[1], v[2] - u[2]];
        let t = cross(r, w);
        for a in 0..3 {
            l[a] += t[a];
            i[a] += r[(a + 1) % 3] * r[(a + 1) % 3] + r[(a + 2) % 3] * r[(a + 2) % 3];
        }
    }
    [l[0] / i[0], l[1] / i[1], l[2] / i[2]]
}
/// turning about one level axis `e` (x, z), with that axis' own moment
fn turning_about(fluid: &Fluid, e: [f64; 2]) -> f64 {
    let (c, u) = (mean(&fluid.positions), mean(&fluid.velocities));
    let axis = [e[0], 0.0, e[1]];
    let (mut l, mut i) = (0.0, 0.0);
    for (p, v) in fluid.positions.iter().zip(&fluid.velocities) {
        let (p, v) = (f64s(*p), f64s(*v));
        let arm = cross(axis, [p[0] - c[0], p[1] - c[1], p[2] - c[2]]);
        for a in 0..3 {
            l += arm[a] * (v[a] - u[a]);
            i += arm[a] * arm[a];
        }
    }
    l / i
}
fn rms_speed(fluid: &Fluid) -> f64 {
    let s: f64 = fluid
        .velocities
        .iter()
        .map(|v| f64s(*v).iter().map(|c| c * c).sum::<f64>())
        .sum();
    (s / fluid.velocities.len() as f64).sqrt()
}
fn level(a: V, b: V) -> f64 {
    ((a[0] - b[0]) * (a[0] - b[0]) + (a[2] - b[2]) * (a[2] - b[2])).sqrt()
}

/// `count` seconds left alone; writes the pictures at every whole second, 1 and 6 steps later, and
/// the closing one
fn alone(fluid: &mut Fluid, count: usize, tag: &str, every: Option<&str>, watch: &mut Watch) {
    let mut out = Places::new(&format!("{tag}-seconds"));
    let mut close = every.map(|e| Places::new(&format!("{tag}-{e}")));
    let origin = mean(&fluid.positions);
    let mut furthest = 0.0_f64;
    let (mut reached, mut ended, mut speeds) = (Vec::new(), Vec::new(), Vec::new());
    for t in 0..=count * RATE {
        if t % RATE == 0 || t % RATE == 1 || t % RATE == 6 {
            out.add(fluid);
        }
        if t <= 3 * RATE {
            if let Some(c) = close.as_mut() {
                c.add(fluid);
            }
        }
        if t == count * RATE {
            break;
        }
        if t % RATE == 0 {
            reached.push((get(fluid).places, vec![0.0_f64; COUNT]));
        }
        step(fluid, None, watch);
        let (from, far) = reached.last_mut().expect("a second has begun");
        for ((p, o), far) in fluid.positions.iter().zip(from.iter()).zip(far.iter_mut()) {
            let d = f64s(*p - *o);
            *far = far.max((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt());
        }
        if t % RATE == RATE - 1 {
            for (p, o) in fluid.positions.iter().zip(from.iter()) {
                let d = f64s(*p - *o);
                ended.push((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt());
            }
        }
        speeds.push(rms_speed(fluid));
        furthest = furthest.max(level(mean(&fluid.positions), origin));
    }
    let far: Vec<f64> = reached.iter().flat_map(|r| r.1.iter().copied()).collect();
    println!(
        "ALONE {tag} seconds {count} furthest_mm {:.2} end_mm {:.2} within_second_mm median {:.2} \
         largest {:.2} at_its_end_mm median {:.2} largest {:.2} rms_speed_median {:.5} pictures {} \
         close {}",
        furthest * 1e3,
        level(mean(&fluid.positions), origin) * 1e3,
        median(&far) * 1e3,
        far.iter().copied().fold(0.0, f64::max) * 1e3,
        median(&ended) * 1e3,
        ended.iter().copied().fold(0.0, f64::max) * 1e3,
        median(&speeds),
        out.end(),
        close.map_or(0, Places::end),
    );
}

/// the three touches, each from the same state; pictures from letting go to 3 s after
fn touches(fluid: &mut Fluid, rest: &State, tag: &str, watch: &mut Watch) {
    for (name, by, held) in [
        ("pull", [0.18, 0.24, 0.0], 30),
        ("fling", [0.32, 0.24, 0.0], 9),
        ("poke", [0.0; 3], 0),
    ] {
        set(fluid, rest);
        let (c0, u0) = (mean(&fluid.positions), mean(&fluid.velocities));
        let mut hit = 0;
        for i in 1..=held {
            let share = i as f64 / held as f64;
            let goal = [
                c0[0] + by[0] * share,
                c0[1] + by[1] * share,
                c0[2] + by[2] * share,
            ];
            step(fluid, Some(goal), watch);
        }
        if held == 0 {
            for (v, p) in fluid.velocities.iter_mut().zip(&fluid.positions) {
                let p = f64s(*p);
                let e = ((p[0] - c0[0]) * (p[0] - c0[0]) + (p[1] - c0[1]) * (p[1] - c0[1])).sqrt();
                if e < 0.13 {
                    let f = 2.6 * (1.0 - e / 0.13);
                    *v = *v + fix([0.0, 0.15 * f, -f]);
                    hit += 1;
                }
            }
        }
        let (c, u) = (mean(&fluid.positions), mean(&fluid.velocities));
        let mut out = Places::new(&format!("{tag}-{name}"));
        out.add(fluid);
        for _ in 0..3 * RATE {
            step(fluid, None, watch);
            out.add(fluid);
        }
        println!(
            "TOUCH {tag} {name} hit {hit} middle_gained {:.4} {:.4} {:.4} middle_moved {:.4} {:.4} \
             {:.4} pictures {}",
            u[0] - u0[0],
            u[1] - u0[1],
            u[2] - u0[2],
            c[0] - c0[0],
            c[1] - c0[1],
            c[2] - c0[2],
            out.end(),
        );
    }
}

fn settle(fluid: &mut Fluid, mu: i64, begin: &Start, watch: &mut Watch) -> State {
    let friction = FrictionCoefficient::new(Fix128::from_ratio(mu, 10)).expect("not negative");
    assert!(fluid.set_body_friction(0, friction));
    set(
        fluid,
        &State {
            places: begin.places.clone(),
            speeds: vec![Vec3Fix::ZERO; COUNT],
        },
    );
    for _ in 0..10 * RATE {
        step(fluid, None, watch);
    }
    get(fluid)
}

fn whole(fluid: &mut Fluid, mu: i64, seed: u64) {
    let began = SystemTime::now();
    let tag = format!("{mu:02}-{seed:02}");
    let begin = start(seed);
    let mut watch = Watch::default();
    let rest = settle(fluid, mu, &begin, &mut watch);
    alone(fluid, 60, &tag, Some("none"), &mut watch);
    watch.slide = Some(Slide::fling(fluid, 3.0, begin.fling));
    for _ in 0..if mu == 0 { RATE } else { 5 * RATE } {
        step(fluid, None, &mut watch);
    }
    if mu > 0 {
        alone(fluid, 20, &format!("{tag}-after"), None, &mut watch);
    }
    let slide = watch.slide.take().expect("a slide was begun");
    println!(
        "STOPPED {tag} by_5_s {}",
        u8::from(slide.end(mu, 3.0, &tag))
    );
    touches(fluid, &rest, &tag, &mut watch);
    println!(
        "ROW {tag} steps {} beyond_map {} digest {:016x} spent_s {:.1}",
        watch.steps,
        watch.beyond,
        watch.hash,
        seconds(began)
    );
}

fn slow(fluid: &mut Fluid, mu: i64, seed: u64) {
    for speed in [1.0, 2.0] {
        let tag = format!("{mu:02}-{seed:02}-at{speed}");
        let begin = start(seed);
        let mut watch = Watch::default();
        settle(fluid, mu, &begin, &mut watch);
        watch.slide = Some(Slide::fling(fluid, speed, begin.fling));
        for _ in 0..10 * RATE {
            step(fluid, None, &mut watch);
        }
        let slide = watch.slide.take().expect("a slide was begun");
        slide.end(mu, speed, &tag);
        println!(
            "ROW {tag} steps {} beyond_map {} digest {:016x}",
            watch.steps, watch.beyond, watch.hash
        );
    }
}

fn long(fluid: &mut Fluid, mu: i64) {
    let tag = format!("{mu:02}-long");
    let mut watch = Watch::default();
    settle(fluid, mu, &start(1), &mut watch);
    let origin = mean(&fluid.positions);
    let mut out = Places::new(&tag);
    for minute in 1..=10 {
        let (mut speeds, mut upright, mut lying) = (Vec::new(), Vec::new(), Vec::new());
        let mut furthest = 0.0_f64;
        for t in 0..60 * RATE {
            if t % RATE == 0 || t % RATE == 1 || t % RATE == 6 {
                out.add(fluid);
            }
            step(fluid, None, &mut watch);
            let w = turning(fluid);
            speeds.push(rms_speed(fluid));
            upright.push(w[1].abs());
            lying.push((w[0] * w[0] + w[2] * w[2]).sqrt());
            furthest = furthest.max(level(mean(&fluid.positions), origin));
        }
        println!(
            "MINUTE {tag} {minute} rms_speed {:.5} turning_upright {:.5} turning_level {:.5} \
             furthest_mm {:.2}",
            median(&speeds),
            median(&upright),
            median(&lying),
            furthest * 1e3
        );
    }
    out.add(fluid);
    println!(
        "ROW {tag} steps {} beyond_map {} digest {:016x} pictures {}",
        watch.steps,
        watch.beyond,
        watch.hash,
        out.end()
    );
}

/// a fluid used before gives the bits of a new one, and another coefficient gives others
fn control() {
    let run = |fluid: &mut Fluid, mu: i64, seed: u64| {
        let mut watch = Watch::default();
        let begin = start(seed);
        settle(fluid, mu, &begin, &mut watch);
        Slide::fling(fluid, 3.0, begin.fling);
        for _ in 0..RATE {
            step(fluid, None, &mut watch);
        }
        assert_ne!(begin.places, fluid.positions, "nothing moved");
        watch.hash
    };
    // the small map ends 1 m beyond the block: enough for all of them but the slide of friction 0
    let mut used = build(1.0);
    run(&mut used, 20, 2);
    let again = run(&mut used, 5, 1);
    let fresh = run(&mut build(1.0), 5, 1);
    assert_eq!(again, fresh, "a used fluid differs from a new one");
    assert_ne!(again, run(&mut used, 10, 1), "friction has no effect");
    println!("CONTROL a used fluid gives the bits of a new one");
}

/// the velocities get the pull toward the centre: the first half of `step`
fn pull(fluid: &mut Fluid) {
    let dt = Fix128::from_ratio(1, RATE as i64);
    let n = fluid.positions.len();
    let sum = fluid.positions.iter().fold(Vec3Fix::ZERO, |a, p| a + *p);
    let middle = sum * (Fix128::ONE / Fix128::from_int(n as i64));
    let gain = Fix128::from_int(58) * dt;
    let upright = gain * Fix128::from_ratio(55, 100);
    for (v, p) in fluid.velocities.iter_mut().zip(&fluid.positions) {
        v.x = v.x + (middle.x - p.x) * gain;
        v.y = v.y + (middle.y - p.y) * upright;
        v.z = v.z + (middle.z - p.z) * gain;
    }
}

fn lost(fluid: &Fluid) -> f64 {
    let s = f64s(fluid.step_momentum().viscosity);
    s[0].abs().max(s[2].abs()) / COUNT as f64
}

/// the state moved sideways by whole cells to the origin, over a floor of 1.2 m
fn small(s: &State) -> Fluid {
    let h = Fix128::from_ratio(53, 1000) + Fix128::from_ratio(53, 1000);
    let m = mean(&s.places);
    let cells = |c: f64| h * Fix128::from_int((c / h.to_f64()).round() as i64);
    let by = Vec3Fix::new(cells(m[0]), Fix128::ZERO, cells(m[2]));
    let mut fluid = build(0.6 - HALF);
    let friction = FrictionCoefficient::new(Fix128::from_int(2)).expect("not negative");
    assert!(fluid.set_body_friction(0, friction));
    fluid.positions = s.places.iter().map(|p| *p - by).collect();
    fluid.velocities.clone_from(&s.speeds);
    fluid
}

fn main() {
    let begin = start(9);
    let mut watch = Watch::default();
    let mut fluid = build(REACH);
    settle(&mut fluid, 20, &begin, &mut watch);
    alone(&mut fluid, 60, "x", None, &mut watch);
    let kick = fix([3.0 * begin.fling[0], 0.0, 3.0 * begin.fling[1]]);
    for v in &mut fluid.velocities {
        *v = *v + kick;
    }
    let dt = Fix128::from_ratio(1, RATE as i64);
    let mut kept = 0;
    for t in 0..300 {
        pull(&mut fluid);
        let state = get(&fluid);
        fluid.step(dt).expect("no walls");
        if lost(&fluid) <= 1e-14 {
            continue;
        }
        let mut again = small(&state);
        let far = again
            .positions
            .iter()
            .map(|p| f64s(*p))
            .fold(0.0_f64, |m, p| m.max(p[0].abs()).max(p[2].abs()));
        let bytes: Vec<u8> = again
            .positions
            .iter()
            .chain(&again.velocities)
            .flat_map(|v| [v.x, v.y, v.z])
            .flat_map(|c| [c.hi.to_le_bytes(), c.lo.to_le_bytes()].concat())
            .collect();
        again.step(dt).expect("no walls");
        println!(
            "MISSED step {t} long floor {:.3e} short floor {:.3e} farthest {far:.3}",
            lost(&fluid),
            lost(&again)
        );
        std::fs::write(format!("places/state-{t}.bin"), &bytes).expect("room");
        kept += 1;
    }
    println!("KEPT {kept}");
    assert!(kept > 0);
}
