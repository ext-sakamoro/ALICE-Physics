//! A gathered body of fluid on a level floor with friction: how far it slides, whether it stays in
//! place, and how it moves when left alone, pulled, flung or poked.
//!
//! 250 particles of spacing 0.053 m (37 l), viscosity 1, one substep of 4 iterations at 60 steps a
//! second, no confinement, gravity 7.6 m/s^2, and a pull toward the centre written into the
//! velocities once per step. `CONTROL` first shows that a fluid used again for another start gives
//! the same bits as a new one, otherwise the run stops.
//!
//! A ground resistance is written into the velocities as well: every particle loses the same share
//! of the mean level speed, `rate * dt * push of the floor / weight` (that ratio at most 1), the push being the
//! last step's. It takes nothing from the motion about the mean and nothing in the air.
//!
//! Arguments: `check` (only the comparison above), `one` (one start, timed), `all [ARM..]`
//! (10 starts), `air` (thrown from above the floor), `slow MU..` (slides at 1 and 2 m/s),
//! `long ARM..` (600 s, 10 starts), `probe SEED..` (on both grids: where a slightly changed pull
//! leaves the unchanged one). `fresh` before any of them: the grid is built again before the
//! viscosity reads it. MU in tenths; ARM = 100 MU + twice the rate in 1/s. Places are written to `places/` as `f32`
//! x, y, z in cm, y up, floor at 0.
//!
//! Author: Moroya Sakamoto

use alice_physics_core::fluid::{Fluid, FluidConfig, FrictionCoefficient, Seen};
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
fn build(reach: f64, fresh: bool) -> Fluid {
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
    let mut fluid = Fluid::new(start(1).places, config)
        .with_sdf_body(
            floor,
            fix([-side, -3.0 * SPACING, -side]),
            fix([side, 4.0 * SPACING, side]),
        )
        .expect("the field has no walls");
    fluid.fresh_grid = fresh;
    fluid
}

#[derive(Clone)]
struct State {
    places: Vec<Vec3Fix>,
    speeds: Vec<Vec3Fix>,
    /// the floor's upward push of the step before (N s), 0 at a new start
    load: Fix128,
}
fn set(fluid: &mut Fluid, s: &State, watch: &mut Watch) {
    fluid.positions.clone_from(&s.places);
    fluid.velocities.clone_from(&s.speeds);
    watch.load = s.load;
}
fn get(fluid: &Fluid, watch: &Watch) -> State {
    State {
        places: fluid.positions.clone(),
        speeds: fluid.velocities.clone(),
        load: watch.load,
    }
}

/// what is seen over all steps of a row
#[derive(Default)]
struct Watch {
    beyond: usize,
    steps: usize,
    hash: u64,
    slide: Option<Slide>,
    /// rate of the ground resistance (1/s)
    rate: Fix128,
    /// the floor's upward push of the step before (N s)
    load: Fix128,
    /// smallest and largest share of the mean level speed taken in one step
    shares: [f64; 2],
    trace: Option<Vec<[f64; COLUMNS]>>,
}
/// one line per step, after the line of the beginning: the floor's upward push (N s); the middle's
/// speed x, y, z (m/s); the hand's change of it x, y, z; the change of it by viscosity and cohesion
/// x, y, z; the fluid's level push on the floor x, z (N s); turning about the upright axis (rad/s);
/// height of the middle (m)
const COLUMNS: usize = 14;
impl Watch {
    /// `half_rate`: the rate in halves of 1/s
    fn new(half_rate: i64) -> Self {
        Self {
            rate: Fix128::from_ratio(half_rate, 2),
            ..Self::default()
        }
    }
    /// begins the lines of [`COLUMNS`] with what the first step reads
    fn begin(&mut self, fluid: &Fluid) {
        let u = mean(&fluid.velocities);
        let mut line = [0.0; COLUMNS];
        line[0] = self.load.to_f64();
        line[1..4].copy_from_slice(&u);
        line[13] = mean(&fluid.positions)[1];
        self.trace = Some(vec![line]);
    }
    fn end(&mut self, name: &str) {
        let lines = self.trace.take().expect("the lines were begun");
        create_dir_all("places").expect("a directory for the lines");
        let file = File::create(format!("places/{name}.f64")).expect("a file for the lines");
        let mut out = BufWriter::new(file);
        for c in lines.iter().flatten() {
            out.write_all(&c.to_le_bytes()).expect("room for the lines");
        }
        out.flush().expect("room for the lines");
    }
}

/// a slide, from the fling on, whatever is read meanwhile
struct Slide {
    from: V,
    start: V,
    dir: [f64; 2],
    before: [f64; 2],
    given: [f64; 2],
    gap: f64,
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
    // the ground resistance: every particle loses the same share of the mean level speed; the share
    // is rate * dt * (push of the floor / weight, at most 1), the push being the last step's
    let count = Fix128::from_int(n as i64);
    let mass = fluid.config.particle_mass * count;
    let weight = mass * -fluid.config.gravity.y;
    let dt_weight = weight * dt;
    let pressed = if watch.load < dt_weight {
        watch.load
    } else {
        dt_weight
    };
    let share = watch.rate * pressed / weight;
    let all = fluid.velocities.iter().fold(Vec3Fix::ZERO, |a, v| a + *v);
    let taken = Vec3Fix::new(all.x, Fix128::ZERO, all.z) * (share / count);
    let s = share.to_f64();
    assert!((0.0..=1.0).contains(&s), "a share of {s}");
    watch.shares = [watch.shares[0].min(s), watch.shares[1].max(s)];
    if let Some(slide) = watch.slide.as_mut() {
        // given to the ground, beside the floor's own push
        slide.given[0] += (taken.x * mass).to_f64();
        slide.given[1] += (taken.z * mass).to_f64();
    }
    for v in &mut fluid.velocities {
        *v = *v - taken;
    }
    for (v, p) in fluid.velocities.iter_mut().zip(&fluid.positions) {
        v.x = v.x + (middle.x - p.x) * gain + by_hand.x;
        v.y = v.y + (middle.y - p.y) * upright + by_hand.y;
        v.z = v.z + (middle.z - p.z) * gain + by_hand.z;
    }
    fluid.step(dt).expect("the solid has no walls");
    let given = fluid.body_impulses()[0];
    let push = -given.y;
    let turn = if watch.trace.is_some() {
        turning(fluid)[1]
    } else {
        0.0
    };
    if let Some(lines) = watch.trace.as_mut() {
        let stages = fluid.step_momentum();
        let (u, h) = (mean(&fluid.velocities), f64s(by_hand));
        let m = f64s((stages.viscosity + stages.cohesion) * (Fix128::ONE / count));
        let (fx, fz) = (given.x.to_f64(), given.z.to_f64());
        let y = mean(&fluid.positions)[1];
        lines.push([
            push.to_f64(),
            u[0],
            u[1],
            u[2],
            h[0],
            h[1],
            h[2],
            m[0],
            m[1],
            m[2],
            fx,
            fz,
            turn,
            y,
        ]);
    }
    watch.load = if push > Fix128::ZERO {
        push
    } else {
        Fix128::ZERO
    };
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
            reached.push((fluid.positions.clone(), vec![0.0_f64; COUNT]));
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
fn touches(fluid: &mut Fluid, rest: &State, tag: &str, side: Option<V>, watch: &mut Watch) {
    for (name, by, held) in [
        ("pull", [0.18, 0.24, 0.0], 30),
        ("fling", [0.32, 0.24, 0.0], 9),
        ("poke", [0.0; 3], 0),
    ] {
        if side.is_some() && name != "pull" {
            continue;
        }
        let file = side.map_or(name, |_| "side");
        set(fluid, rest, watch);
        if let Some(v) = side {
            // the same pull on a body that moves sideways as a whole
            let v = fix(v);
            for u in &mut fluid.velocities {
                *u = *u + v;
            }
        }
        watch.begin(fluid);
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
            // the lines begin after the push, the pull's before its first step
            watch.begin(fluid);
        }
        let (c, u) = (mean(&fluid.positions), mean(&fluid.velocities));
        let mut out = Places::new(&format!("{tag}-{file}"));
        out.add(fluid);
        for _ in 0..3 * RATE {
            step(fluid, None, watch);
            out.add(fluid);
        }
        println!(
            "TOUCH {tag} {file} hit {hit} middle_gained {:.4} {:.4} {:.4} middle_moved {:.4} {:.4} \
             {:.4} pictures {}",
            u[0] - u0[0],
            u[1] - u0[1],
            u[2] - u0[2],
            c[0] - c0[0],
            c[1] - c0[1],
            c[2] - c0[2],
            out.end(),
        );
        watch.end(&format!("{tag}-{file}"));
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
            load: Fix128::ZERO,
        },
        watch,
    );
    for _ in 0..10 * RATE {
        step(fluid, None, watch);
    }
    get(fluid, watch)
}

fn whole(fluid: &mut Fluid, arm: i64, seed: u64) {
    let (mu, half_rate) = (arm / 100, arm % 100);
    let began = SystemTime::now();
    let tag = format!("{arm:04}-{seed:02}");
    let begin = start(seed);
    let mut watch = Watch::new(half_rate);
    let rest = settle(fluid, mu, &begin, &mut watch);
    alone(fluid, 60, &tag, Some("none"), &mut watch);
    watch.slide = Some(Slide::fling(fluid, 3.0, begin.fling));
    watch.begin(fluid);
    for _ in 0..if arm == 0 { RATE } else { 5 * RATE } {
        step(fluid, None, &mut watch);
    }
    watch.end(&format!("{tag}-slide"));
    if arm > 0 {
        alone(fluid, 20, &format!("{tag}-after"), None, &mut watch);
    }
    let slide = watch.slide.take().expect("a slide was begun");
    println!(
        "STOPPED {tag} by_5_s {}",
        u8::from(slide.end(mu, 3.0, &tag))
    );
    touches(fluid, &rest, &tag, None, &mut watch);
    let digest = watch.hash;
    if arm == 0 {
        // after the digest, which is compared with a run that does not have this
        let v = [begin.fling[0], 0.0, begin.fling[1]];
        touches(fluid, &rest, &tag, Some(v), &mut watch);
    }
    println!(
        "ROW {tag} steps {} beyond_map {} digest {:016x} share {:.5} to {:.5} spent_s {:.1}",
        watch.steps,
        watch.beyond,
        digest,
        watch.shares[0],
        watch.shares[1],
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

fn long(fluid: &mut Fluid, arm: i64, seed: u64) {
    let tag = format!("{arm:04}-{seed:02}-long");
    let mut watch = Watch::new(arm % 100);
    settle(fluid, arm / 100, &start(seed), &mut watch);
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

/// wrong side: thrown at 3 m/s from half a metre above the floor, with the resistance and without.
/// The bits agree up to the step after the first push of the floor, and differ after it
fn air(fluid: &mut Fluid, half_rate: i64, seed: u64) {
    let begin = start(seed);
    let mut paths: Vec<(Vec<u64>, usize)> = Vec::new();
    // settled once, without the resistance: both are thrown from the same bits
    let rest = settle(fluid, 0, &begin, &mut Watch::default());
    for rate in [0, half_rate] {
        let mut watch = Watch::new(rate);
        set(fluid, &rest, &mut watch);
        let up = fix([0.0, 0.5, 0.0]);
        for p in &mut fluid.positions {
            *p = *p + up;
        }
        for v in &mut fluid.velocities {
            *v = fix([3.0 * begin.fling[0], 0.0, 3.0 * begin.fling[1]]);
        }
        watch.load = Fix128::ZERO;
        watch.hash = 0;
        watch.begin(fluid);
        let (mut hashes, mut pushed, mut speeds) = (Vec::new(), usize::MAX, Vec::new());
        for t in 0..RATE {
            step(fluid, None, &mut watch);
            hashes.push(watch.hash);
            let u = mean(&fluid.velocities);
            speeds.push((u[0] * u[0] + u[2] * u[2]).sqrt());
            if !watch.load.is_zero() {
                pushed = pushed.min(t);
            }
        }
        watch.end(&format!("air-{seed:02}-{rate}"));
        let at = |after: usize| speeds.get(pushed.saturating_add(after)).copied();
        println!(
            "AIR {seed:02} half_rate {rate} level_speed first {:.4} at_first_push {:?} after_0.1_s \
             {:?} after_0.5_s {:?} share_at_most {:.4}",
            speeds[0],
            at(0),
            at(6),
            at(30),
            watch.shares[1]
        );
        paths.push((hashes, pushed));
    }
    let differ = (0..RATE).find(|&t| paths[0].0[t] != paths[1].0[t]);
    println!(
        "AIR {seed:02} first_push {} {} first_difference {differ:?} right {}",
        paths[0].1,
        paths[1].1,
        u8::from(paths[0].1 < RATE && paths[0].1 == paths[1].1 && differ == Some(paths[0].1 + 1))
    );
}

/// a state of the pull and what its step read
struct Moved {
    places: Vec<Vec3Fix>,
    speeds: Vec<Vec3Fix>,
    seen: Seen,
}

/// the pull of [`touches`] from `rest`, with 1 m/s sideways or one particle moved by 1e-14 m;
/// the hash of all its steps
fn pull(
    fluid: &mut Fluid,
    rest: &State,
    side: Option<V>,
    moved: Option<usize>,
    record: bool,
    mut each: impl FnMut(usize, &mut Fluid),
) -> u64 {
    let mut watch = Watch::default();
    set(fluid, rest, &mut watch);
    if let Some(v) = side {
        let v = fix(v);
        for u in &mut fluid.velocities {
            *u = *u + v;
        }
    }
    if let Some(i) = moved {
        fluid.positions[i].x = fluid.positions[i].x + Fix128::from_f64(1e-14);
    }
    let c0 = mean(&fluid.positions);
    for t in 0..30 + 3 * RATE {
        let hand = (t < 30).then(|| {
            let share = (t + 1) as f64 / 30.0;
            [c0[0] + 0.18 * share, c0[1] + 0.24 * share, c0[2]]
        });
        fluid.seen = record.then(Seen::default);
        step(fluid, hand, &mut watch);
        each(t, fluid);
    }
    fluid.seen = None;
    watch.hash
}

/// largest difference of one particle between two sets, each seen from its own mean
fn apart(a: &[Vec3Fix], b: &[Vec3Fix]) -> (f64, usize) {
    let part = Fix128::ONE / Fix128::from_int(a.len() as i64);
    let middle = |s: &[Vec3Fix]| s.iter().fold(Vec3Fix::ZERO, |m, p| m + *p) * part;
    let (ma, mb) = (middle(a), middle(b));
    let mut most = (0.0_f64, 0);
    for (i, (p, q)) in a.iter().zip(b).enumerate() {
        let d = f64s((*p - ma) - (*q - mb));
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if l > most.0 {
            most = (l, i);
        }
    }
    most
}

/// all ordered pairs inside the radius, counted without a grid
fn within(places: &[Vec3Fix], h: Fix128) -> Vec<[u32; 2]> {
    let mut all = Vec::new();
    for (i, p) in places.iter().enumerate() {
        for (j, q) in places.iter().enumerate() {
            if i != j && (*p - *q).length_squared() < h * h {
                all.push([i as u32, j as u32]);
            }
        }
    }
    all
}
fn only<T: Ord + Copy>(a: &[T], b: &[T]) -> Vec<T> {
    let b: std::collections::BTreeSet<T> = b.iter().copied().collect();
    a.iter().copied().filter(|x| !b.contains(x)).collect()
}
fn gap(places: &[Vec3Fix], i: u32, j: u32, h: Fix128) -> f64 {
    ((places[i as usize] - places[j as usize]).length() - h).to_f64()
}

/// prints the pairs inside the radius in both runs that the viscosity found in one only
fn missed(tag: &str, t: usize, h: Fix128, a: &Moved, b: &Moved) {
    let lost = |m: &Moved| only(&within(&m.places, h), &m.seen.viscosity);
    for (who, lost, other) in [("a", lost(a), b), ("b", lost(b), a)] {
        let found: std::collections::BTreeSet<_> = other.seen.viscosity.iter().collect();
        for [i, j] in lost.iter().filter(|pair| found.contains(pair)) {
            println!(
                "MISSED {tag} step {t} by {who} only: {i} {j} distance less radius {:.3e} {:.3e}",
                gap(&a.places, *i, *j, h),
                gap(&b.places, *i, *j, h)
            );
        }
    }
}

/// prints how the lists of one step differ between the unchanged pull (a) and another (b)
fn lists(tag: &str, t: usize, h: Fix128, a: &Moved, b: &Moved) {
    let (all_a, all_b) = (within(&a.places, h), within(&b.places, h));
    let lost_a = only(&all_a, &a.seen.viscosity);
    let lost_b = only(&all_b, &b.seen.viscosity);
    println!(
        "LISTS {tag} step {t} pairs_within {} {} viscosity_found {} {} missed {} {} contacts {} {}",
        all_a.len(),
        all_b.len(),
        a.seen.viscosity.len(),
        b.seen.viscosity.len(),
        lost_a.len(),
        lost_b.len(),
        a.seen.contacts.len(),
        b.seen.contacts.len()
    );
    for (who, x, y) in [("a", &all_a, &all_b), ("b", &all_b, &all_a)] {
        for [i, j] in only(x, y) {
            let (ga, gb) = (gap(&a.places, i, j, h), gap(&b.places, i, j, h));
            println!("EDGE {tag} step {t} within in {who} only: {i} {j} distance less radius {ga:.3e} {gb:.3e}");
        }
    }
    for (what, x, y) in [
        ("active", &a.seen.active, &b.seen.active),
        ("near", &a.seen.near, &b.seen.near),
    ] {
        println!(
            "ITERATIONS {tag} step {t} {what} a only {:?} b only {:?}",
            only(x, y),
            only(y, x)
        );
    }
    println!(
        "ITERATIONS {tag} step {t} pairs a only {:?} b only {:?}",
        only(&a.seen.pairs, &b.seen.pairs),
        only(&b.seen.pairs, &a.seen.pairs)
    );
    println!(
        "CONTACTS {tag} step {t} a only {:?} b only {:?} same_order {}",
        only(&a.seen.contacts, &b.seen.contacts),
        only(&b.seen.contacts, &a.seen.contacts),
        a.seen.contacts == b.seen.contacts
    );
    let nearest = |places: &[Vec3Fix]| {
        let mut least = f64::MAX;
        for (i, p) in places.iter().enumerate() {
            for q in &places[..i] {
                least = least.min((*p - *q).length().to_f64());
            }
        }
        least
    };
    println!(
        "NEAREST {tag} step {t} pair {:.6} {:.6} m",
        nearest(&a.places),
        nearest(&b.places)
    );
}

/// start `seed` on one grid: where a pull with 1 m/s sideways, or with one particle moved by
/// 1e-14 m, leaves the unchanged pull, and what the steps there worked on
fn probe(fluid: &mut Fluid, seed: u64) {
    let grid = if fluid.fresh_grid { "fresh" } else { "old" };
    let begin = start(seed);
    let rest = settle(fluid, 0, &begin, &mut Watch::default());
    let h = fluid.config.kernel_radius;
    let plain = pull(fluid, &rest, None, None, false, |_, _| {});
    let mut base: Vec<Moved> = Vec::new();
    let mut out = Places::new(&format!("probe-{grid}-{seed:02}-pull"));
    let (mut read, mut missed) = (0, 0);
    let recorded = pull(fluid, &rest, None, None, true, |t, f| {
        if t >= 29 {
            out.add(f);
        }
        let seen = f.seen.take().expect("the step was recorded");
        let all = within(&f.positions, h);
        read += all.len();
        missed += only(&all, &seen.viscosity).len();
        assert!(
            only(&seen.viscosity, &all).is_empty(),
            "found beyond the radius"
        );
        base.push(Moved {
            places: f.positions.clone(),
            speeds: f.velocities.clone(),
            seen,
        });
    });
    out.end();
    assert_eq!(plain, recorded, "recording changes the bits");
    assert!(read > 0, "no pair was read");
    println!(
        "PROBE {grid} {seed:02} steps {} pairs {read} missed {missed}",
        base.len()
    );
    let v = [begin.fling[0], 0.0, begin.fling[1]];
    let mut runs = vec![("side".to_string(), Some(v), None)];
    runs.extend((0..10).map(|k| (format!("nudge{:03}", 25 * k), None, Some(25 * k))));
    for (name, side, moved) in runs {
        let tag = format!("{grid}-{seed:02}-{name}");
        let mut out = Places::new(&format!("probe-{tag}"));
        let (mut left, mut before, mut lost) = (None, None::<Moved>, 0);
        let mut first_list = None;
        let hash = pull(fluid, &rest, side, moved, true, |t, f| {
            if t >= 29 {
                out.add(f);
            }
            let now = Moved {
                places: f.positions.clone(),
                speeds: f.velocities.clone(),
                seen: f.seen.take().expect("the step was recorded"),
            };
            let a = &base[t];
            lost += only(&within(&now.places, h), &now.seen.viscosity).len();
            let sorted = |x: &Seen| {
                let mut v = x.viscosity.clone();
                v.sort_unstable();
                v
            };
            if first_list.is_none() && sorted(&a.seen) != sorted(&now.seen) {
                first_list = Some(t);
            }
            let (d, who) = apart(&a.places, &now.places);
            let (u, _) = apart(&a.speeds, &now.speeds);
            if t % 15 == 14 || (left.is_none() && d > 1e-9) {
                println!("APART {tag} step {t} place {d:.3e} m particle {who} speed {u:.3e} m/s");
            }
            if left.is_none() {
                missed(&tag, t, h, a, &now);
            }
            if left.is_none() && d > 1e-6 {
                left = Some(t);
                if let Some(b) = before.as_ref() {
                    lists(&tag, t - 1, h, &base[t - 1], b);
                }
                lists(&tag, t, h, a, &now);
            }
            before = Some(now);
        });
        println!(
            "LEFT {tag} step {left:?} first_other_viscosity_list {first_list:?} missed {lost} \
             same_bits {} pictures {}",
            u8::from(hash == plain),
            out.end()
        );
    }
}

/// a fluid used before gives the bits of a new one, with friction and with the ground resistance; and
/// another coefficient, another rate or the push of a run before give others
fn control(fresh: bool) {
    let run = |fluid: &mut Fluid, arm: i64, seed: u64, load: Fix128| {
        let mut watch = Watch::new(arm % 100);
        let begin = start(seed);
        let friction = FrictionCoefficient::new(Fix128::from_ratio(arm / 100, 10));
        assert!(fluid.set_body_friction(0, friction.expect("not negative")));
        // thrown from the first step on: only a body that moves shows which push was read
        let speed = fix([3.0 * begin.fling[0], 0.0, 3.0 * begin.fling[1]]);
        let first = State {
            places: begin.places,
            speeds: vec![speed; COUNT],
            load,
        };
        set(fluid, &first, &mut watch);
        watch.begin(fluid);
        for _ in 0..RATE {
            step(fluid, None, &mut watch);
        }
        assert_ne!(first.places, fluid.positions, "nothing moved");
        watch.end(&format!("check-{arm:04}"));
        (watch.hash, watch.load)
    };
    // the small map ends 1 m beyond the block; at friction 0 without resistance a body leaves it
    let mut used = build(1.0, fresh);
    let none = Fix128::ZERO;
    let (_, left) = run(&mut used, 2000, 2, none);
    assert!(left > none, "the run before left no push");
    for arm in [500, 20] {
        let again = run(&mut used, arm, 1, none).0;
        let fresh = run(&mut build(1.0, fresh), arm, 1, none).0;
        assert_eq!(again, fresh, "{arm}: a used fluid differs from a new one");
        let other = run(&mut used, arm + if arm == 20 { 5 } else { 500 }, 1, none).0;
        assert_ne!(
            again, other,
            "{arm}: the coefficient or the rate has no effect"
        );
    }
    let (right, _) = run(&mut used, 20, 1, none);
    let (stale, _) = run(&mut used, 20, 1, left);
    assert_ne!(right, stale, "the push of the run before is not seen");
    let mass = used.config.particle_mass.to_f64() * COUNT as f64;
    println!("MASS {mass:.17e}");
    println!("CONTROL a used fluid gives the bits of a new one, and an old push would show");
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let fresh = args.first().is_some_and(|a| a == "fresh");
    if fresh {
        args.remove(0);
    }
    println!("GRID {}", if fresh { "fresh" } else { "old" });
    let tenths: Vec<i64> = args
        .iter()
        .skip(1)
        .map(|a| a.parse().expect("tenths"))
        .collect();
    control(fresh);
    if args.first().is_some_and(|a| a == "check") {
        return;
    }
    let mut jobs: Vec<(char, i64, u64)> = Vec::new();
    match args.first().map(String::as_str) {
        Some("one") => jobs.push(('w', 1200, 1)),
        Some("air") => jobs.extend((1..=10).map(|seed| ('a', 20, seed))),
        Some("all") => {
            for seed in 1..=10 {
                for &mu in if tenths.is_empty() {
                    &[0, 15, 20, 515][..]
                } else {
                    &tenths
                } {
                    jobs.push(('w', mu, seed));
                }
            }
        }
        Some("slow") => {
            for &mu in &tenths {
                jobs.extend((1..=10).map(|seed| ('s', mu, seed)));
            }
        }
        Some("long") => {
            for &mu in &tenths {
                jobs.extend((1..=10).map(|seed| ('l', mu, seed)));
            }
        }
        Some("probe") => jobs.extend(tenths.iter().map(|&s| ('p', 0, s as u64))),
        _ => {}
    }
    if args.first().is_some_and(|a| a == "probe") {
        assert!(!jobs.is_empty(), "probe needs a start");
        let mut fluid = build(REACH, false);
        for &(_, _, seed) in &jobs {
            for fresh in [false, true] {
                fluid.fresh_grid = fresh;
                probe(&mut fluid, seed);
            }
        }
        println!("DONE {}", jobs.len());
        return;
    }
    assert!(
        !jobs.is_empty(),
        "nothing to run: one, all, air, slow MU.. or long ARM.."
    );
    println!("JOBS {}", jobs.len());
    // the timed start holds as many maps as the full run, so that its peak is the full run's
    let threads = if jobs.len() == 1 && jobs[0].0 == 'w' {
        4
    } else {
        jobs.len().min(4)
    };
    let fluids: Vec<Fluid> = (0..threads)
        .map(|_| {
            // one after the other: a map needs almost twice its size while it is built
            let built = SystemTime::now();
            let fluid = build(REACH, fresh);
            println!("BUILD spent_s {:.1}", seconds(built));
            fluid
        })
        .collect();
    let (next, jobs) = (AtomicUsize::new(0), &jobs);
    let work = |mut fluid: Fluid| {
        while let Some(&(kind, mu, seed)) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
            match kind {
                'w' => whole(&mut fluid, mu, seed),
                's' => slow(&mut fluid, mu, seed),
                'a' => air(&mut fluid, mu, seed),
                _ => long(&mut fluid, mu, seed),
            }
        }
    };
    std::thread::scope(|t| {
        let work = &work;
        for fluid in fluids {
            t.spawn(move || work(fluid));
        }
    });
    println!("DONE {}", jobs.len());
}
