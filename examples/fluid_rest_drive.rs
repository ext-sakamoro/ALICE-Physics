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
//! `long ARM..` (600 s, 10 starts), `probe SEED..` (on both grids: where a slightly changed
//! settling leaves the unchanged one), `moved [SEED..]` (the touches after a settling from which one
//! particle was moved by 1e-14 m, ten particles for each start, and without a move). A particle beyond the floor's map ends its run with a `RED` line and
//! the program with an error after the other runs. `fresh` before any of them: the grid is built again before the
//! viscosity reads it. MU in tenths; ARM = 100 MU + twice the rate in 1/s. Places are written to `places/` as `f32`
//! x, y, z in cm, y up, floor at 0. `violent [SEED..]`: throws of up to 4.2 m/s along one and two
//! axes, a hop, and a throw followed by 16 pokes and a hop, with the count of connected pieces at
//! every step (two particles nearer than the kernel radius are connected). `five [SEED..]`: five hops in a row. `touch [SEED..]`: pokes during a
//! hop. `cause-NAME`: the hand in time with the body with another setting of the body, see `setting`.
//! `roam`, `roam-soft`, `roam-band [SEED..]`: five minutes of hops and crawls. Before the list: `body-NAME`, another
//! setting of the body, and `every`, the places of every step are written.
//! `held [SEED..]`: a full pull at the landing of a hop, and a body held by the hand.
//!
//! Author: Moroya Sakamoto

use alice_physics_core::fluid::{Fluid, FluidConfig, FrictionCoefficient, Seen};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use std::collections::BTreeSet;
use std::fs::{create_dir_all, File};
use std::io::{BufWriter, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

type V = [f64; 3];

#[path = "quick_step/mod.rs"]
mod quick_step;
use quick_step::{wide, Scene};
/// `STEP_IN=double`: the step is the trial in doubles, everything around it as before; `stale`: the same with
/// a wrong limit for its list of near pairs, which the count must see; `one-sided`: in the 1000th step the bond of
/// one pair goes to one side only, which the balance must see
static IN_DOUBLES: OnceLock<String> = OnceLock::new();
/// The largest change of the mean speed in a step that neither the weight nor the floor gave, per axis, the steps
/// measured and those over the limit, and the largest sizes the limit rests on ([`wide::Body::most`])
static BALANCE: Mutex<(V, usize, usize, [V; 5])> = Mutex::new(([0.0; 3], 0, 0, [[0.0; 3]; 5]));
/// the rounding of the sums alone, level and upright (m/s), while the sizes keep to `SIZES`
const ROUNDING: V = [1.6e-12, 4.7e-12, 1.6e-12];
const SIZES: [f64; 5] = [5.0, 8.0, 0.106, 0.106, 24.0];
/// pairs in reach over all passes, those missed by the list, lists made, steps
static NEAR: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
std::thread_local! {
    static TRIAL: std::cell::RefCell<Option<(wide::Law, wide::Body)>> = const { std::cell::RefCell::new(None) };
}
/// one step of the trial from the fluid's state and back into it, both exact down to the last binary place of the
/// fixed point; gives what the floor gave the fluid (N s)
fn step_in_doubles(fluid: &mut Fluid) -> V {
    TRIAL.with_borrow_mut(|trial| {
        let (law, body) = trial.get_or_insert_with(|| {
            let c = &fluid.config;
            assert!(
                RATE == 60
                    && c.substeps == 1
                    && c.iterations == 4
                    && fluid.positions.len() == quick_step::N,
                "the trial knows this body alone"
            );
            let (sum, lo, inv, dims, nodes) = fluid.trial_parts();
            let law = wide::Law::new(&Scene {
                h: c.kernel_radius.to_f64(),
                mass: c.particle_mass.to_f64(),
                rho: c.rest_density.to_f64(),
                floor: c.epsilon.to_f64() * sum,
                viscosity: c.viscosity.to_f64(),
                tension: c.surface_tension.to_f64(),
                pull: c.gravity.y.to_f64(),
                lo,
                inv,
                dims,
                nodes,
            });
            let stale = IN_DOUBLES.get().is_some_and(|w| w == "stale");
            (if stale { law.stale() } else { law }, wide::Body::new())
        });
        let doubles = |v: &[Vec3Fix]| v.iter().map(|p| f64s(*p)).collect::<Vec<V>>();
        body.set(&doubles(&fluid.positions), &doubles(&fluid.velocities));
        let lists = body.lists();
        let one_sided = IN_DOUBLES.get().is_some_and(|w| w == "one-sided");
        body.one_sided = one_sided && NEAR[3].load(Ordering::Relaxed) == 999;
        let sum = |v: &[V]| v.iter().fold(Vec3Fix::ZERO, |a, v| a + fix(*v));
        let before = sum(&body.v);
        body.step::<false, true>(law);
        let (count, mass) = (
            Fix128::from_int(body.v.len() as i64),
            fluid.config.particle_mass,
        );
        let left = (sum(&body.v) - before) * (Fix128::ONE / count)
            - fix([0.0, law.fall, 0.0])
            - fix(body.given) * (Fix128::ONE / (count * mass));
        let left = f64s(left).map(f64::abs);
        let mut b = BALANCE.lock().expect("the balance");
        b.1 += 1;
        b.2 += usize::from((0..3).any(|c| !(left[c] <= ROUNDING[c])));
        for c in 0..3 {
            b.0[c] = b.0[c].max(left[c]);
            for (top, of) in b.3.iter_mut().zip(&body.most) {
                top[c] = top[c].max(of[c]);
            }
        }
        drop(b);
        for (to, of) in fluid.positions.iter_mut().zip(&body.x) {
            *to = fix(*of);
        }
        for (to, of) in fluid.velocities.iter_mut().zip(&body.v) {
            *to = fix(*of);
        }
        for (n, of) in NEAR
            .iter()
            .zip([body.pairs, body.missed, body.lists() - lists, 1])
        {
            n.fetch_add(of, Ordering::Relaxed);
        }
        body.given
    })
}

std::thread_local! {
    /// the letter of the case whose steps are recorded, 0 = none, and what is recorded
    static KEPT: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static BEGUN: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}
fn all_bits(fluid: &Fluid) -> (Vec<u8>, u64) {
    let mut bytes = Vec::with_capacity(COUNT * 96);
    for v in fluid.positions.iter().chain(&fluid.velocities) {
        for c in [v.x, v.y, v.z] {
            bytes.extend(c.hi.to_le_bytes());
            bytes.extend(c.lo.to_le_bytes());
        }
    }
    let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01B3)
    });
    (bytes, hash)
}
/// how many steps stand for one of 1/60 s: 1, or what `STEP_PARTS` was when this was built
const FINE: usize = match option_env!("STEP_PARTS") {
    Some(word) if !word.is_empty() => (word.as_bytes()[0] - b'0') as usize,
    _ => 1,
};
const RATE: usize = 60 * FINE;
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

fn level_floor() -> SdfCollider {
    SdfCollider::new_static(
        Box::new(ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0))),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a field without walls")
}

/// What the measurements of the cause change of the body
struct Setting {
    substeps: usize,
    passes: usize,
    /// the viscosity acts once per substep, so it is one over their number in 1/60 s
    thinner: i64,
    /// the viscosity acts in the last step of every 1/60 s alone, with its whole strength
    once: bool,
    /// the pull toward the middle (1/s^2)
    gather: i64,
    /// the bond between neighbours (m/s^2), none = the crate's own small one
    bond: Option<i64>,
}
static SETTING: OnceLock<Setting> = OnceLock::new();
/// the places of every step of every run are written
static EVERY: OnceLock<()> = OnceLock::new();
/// steps with the viscosity left out and with it, where it acts once per 1/60 s
static SMOOTHED: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

fn setting(name: &str) -> Setting {
    let (substeps, passes, fine, gather, bond) = match name {
        "today" => (1, 4, 1, 58, None),
        "sub2" => (2, 4, 1, 58, None),
        "sub4" => (4, 4, 1, 58, None),
        "pass8" => (1, 8, 1, 58, None),
        "pass16" => (1, 16, 1, 58, None),
        "dt120" => (1, 4, 2, 58, None),
        // the step of dt120, the viscosity as today
        "visc60-dt120" => (1, 4, 2, 58, None),
        "dt240" => (1, 4, 4, 58, None),
        "gather75" => (1, 4, 1, 75, None),
        "gather85" => (1, 4, 1, 85, None),
        "gather95" => (1, 4, 1, 95, None),
        // the stronger pull once more with a shorter step
        "gather75-sub2" => (2, 4, 1, 75, None),
        "gather85-sub2" => (2, 4, 1, 85, None),
        "gather95-sub2" => (2, 4, 1, 95, None),
        "gather75-dt120" => (1, 4, 2, 75, None),
        "gather85-dt120" => (1, 4, 2, 85, None),
        "gather95-dt120" => (1, 4, 2, 95, None),
        "bond10" => (1, 4, 1, 58, Some(10)),
        "bond30" => (1, 4, 1, 58, Some(30)),
        _ => panic!("no setting {name}"),
    };
    assert_eq!(fine, FINE, "{name}: built for another step");
    let once = name == "visc60-dt120";
    Setting {
        substeps,
        passes,
        thinner: if once { 1 } else { (substeps * fine) as i64 },
        once,
        gather,
        bond,
    }
}

/// a fluid over the level floor; `reach` is how far its map goes beyond the block
fn build(reach: f64, fresh: bool) -> Fluid {
    let s = Fix128::from_ratio(53, 1000);
    let h = s + s;
    let rho = Fix128::from_int(1000);
    let mut config = FluidConfig {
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
    if let Some(set) = SETTING.get() {
        (config.substeps, config.iterations) = (set.substeps, set.passes);
        config.viscosity = Fix128::from_ratio(1, set.thinner);
        if let Some(bond) = set.bond {
            config.surface_tension = Fix128::from_int(bond);
        }
    }
    let floor = level_floor();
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
    /// the hand of every run that begins from here damps the level speed whole at every height
    whole: bool,
}
fn set(fluid: &mut Fluid, s: &State, watch: &mut Watch) {
    fluid.positions.clone_from(&s.places);
    fluid.velocities.clone_from(&s.speeds);
    watch.load = s.load;
    watch.flat = s.whole;
}
fn get(fluid: &Fluid, watch: &Watch) -> State {
    State {
        places: fluid.positions.clone(),
        speeds: fluid.velocities.clone(),
        load: watch.load,
        whole: false,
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
    /// largest speed of a particle along each axis (m/s), and how many values were cut to it
    limit: Option<Fix128>,
    cut: usize,
    /// the hand's damping: the heights over which it sets in (m); none = the hand without it
    band: Option<[f64; 2]>,
    /// how far the damping up and down is moved from that of the band to the whole one, 0 to 1
    part: f64,
    /// the level part of the damping is whole at every height, not only over the band
    flat: bool,
    /// the hand's last share of damping, and its last acceleration (m/s^2)
    damped: f64,
    pull: V,
    /// the height the middle may reach under the hand (m); none = no such limit. An upward pull fades
    /// to nothing while the top the middle would reach by itself goes through the last 1 cm below it
    roof: Option<f64>,
    /// steps in which an upward pull was made smaller by it, and the first of them
    faded: (usize, Option<usize>),
    /// the hand never pulls down while the body is off the floor
    no_down: bool,
    /// it does not either in this many steps that begin with the body on the floor, from a touch on
    no_press: usize,
    /// steps since the last touch, the step after it being 1; 0 before the first
    since: usize,
    /// without a hand: every particle is slowed along the level speed of the middle by this much
    /// (m/s^2), and by no more than stops the middle
    brake: Option<f64>,
    /// the hand pulls along the floor alone
    level_hand: bool,
    /// a soft landing, held or let go: the speed of the touch it aims at (m/s); whether it is on; and
    /// the steps it acted in, each with the height of the lowest particle before it
    soft: Option<f64>,
    softened: bool,
    soft_steps: Vec<(usize, f64)>,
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
    let kept = KEPT.get();
    if kept != 0 {
        alice_physics_core::tally::take();
        alice_physics_core::tally::enter(alice_physics_core::tally::HAND);
    }
    let dt = Fix128::from_ratio(1, RATE as i64);
    let n = fluid.positions.len();
    let sum = fluid.positions.iter().fold(Vec3Fix::ZERO, |a, p| a + *p);
    let middle = sum * (Fix128::ONE / Fix128::from_int(n as i64));
    let gain = Fix128::from_int(SETTING.get().map_or(58, |set| set.gather)) * dt;
    let upright = gain * Fix128::from_ratio(55, 100);
    let mut by_hand = hand.map_or(Vec3Fix::ZERO, |goal| {
        let (m, u) = (f64s(middle), mean(&fluid.velocities));
        let s = watch
            .band
            .map_or(0.0, |band| set_in(low_mean(&fluid.positions), band));
        let s = watch.part + (1.0 - watch.part) * s;
        let mut a = [0.0; 3];
        for k in 0..3 {
            if watch.level_hand && k == 1 {
                watch.pull[k] = 0.0;
                continue;
            }
            // a hand without a band has no damping at all
            let s = if k != 1 && watch.flat && watch.band.is_some() {
                1.0
            } else {
                s
            };
            let mut pull = ((goal[k] - m[k]) * 45.0 - s * 6.7 * u[k]).clamp(-15.0, 15.0);
            let mut left = 1.0;
            if let (1, Some(roof)) = (k, watch.roof.filter(|_| pull > 0.0)) {
                left = under(roof, m[1], u[1]);
                if left < 1.0 {
                    watch.faded.0 += 1;
                    watch.faded.1.get_or_insert(watch.steps);
                }
                pull *= left;
            }
            let spared = watch.no_down && ends(&fluid.positions)[0] >= ON_FLOOR
                || (1..=watch.no_press).contains(&watch.since);
            if k == 1 && spared && pull < 0.0 {
                (pull, left) = (0.0, 0.0);
            }
            a[k] = pull * DT;
            watch.pull[k] = pull;
            // without damping it is the hand of the slides, bit for bit
            let plain = ((goal[k] - m[k]) * 45.0).clamp(-15.0, 15.0) * DT;
            assert!(
                s != 0.0 || left != 1.0 || a[k].to_bits() == plain.to_bits(),
                "another hand"
            );
        }
        watch.damped = s;
        fix(a)
    });
    if hand.is_none() {
        (watch.damped, watch.pull) = (0.0, [0.0; 3]);
        if let Some(most) = watch.brake {
            let u = mean(&fluid.velocities);
            let [x, z] = braked([u[0], u[2]], most);
            watch.pull = [x, 0.0, z];
            by_hand = fix(watch.pull.map(|a| a * DT));
        }
    }
    if let Some(v) = watch.soft {
        let (low, sinks) = (ends(&fluid.positions)[0], -mean(&fluid.velocities)[1]);
        if low >= ON_FLOOR && sinks > 0.0 {
            let need = soft_need(low, sinks, v);
            watch.softened |= need >= 10.0;
            if watch.softened {
                watch.pull[1] = watch.pull[1].max(need.clamp(0.0, 15.0));
                by_hand = fix(watch.pull.map(|a| a * DT));
                watch.soft_steps.push((watch.steps, low));
            }
        } else {
            watch.softened = false;
        }
    }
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
    if let Some(limit) = watch.limit {
        for v in &mut fluid.velocities {
            for c in [&mut v.x, &mut v.y, &mut v.z] {
                if *c > limit {
                    *c = limit;
                    watch.cut += 1;
                } else if *c < -limit {
                    *c = -limit;
                    watch.cut += 1;
                }
            }
        }
    }
    if SETTING.get().is_some_and(|set| set.once) {
        let acts = (watch.steps + 1) % FINE == 0;
        fluid.config.viscosity = if acts { Fix128::ONE } else { Fix128::ZERO };
        SMOOTHED[usize::from(acts)].fetch_add(1, Ordering::Relaxed);
    }
    let begun = (kept != 0).then(|| {
        alice_physics_core::tally::enter(alice_physics_core::tally::OUTSIDE);
        let (counts, _) = alice_physics_core::tally::take();
        (all_bits(fluid).0, counts[alice_physics_core::tally::HAND])
    });
    let trial = IN_DOUBLES.get().map(|_| step_in_doubles(fluid));
    if trial.is_none() {
        fluid.step(dt).expect("the solid has no walls");
    }
    if let Some((bytes, hand)) = begun {
        // the letter, the hand's work, the state before, the hash of the state after
        BEGUN.with_borrow_mut(|all| {
            all.extend(u64::from(kept).to_le_bytes());
            for n in hand {
                all.extend(n.to_le_bytes());
            }
            all.extend(bytes);
            all.extend(all_bits(fluid).1.to_le_bytes());
        });
    }
    let given = trial.map_or_else(|| fluid.body_impulses()[0], |g| fix(g.map(|c| -c)));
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
    let beyond = over(&fluid.positions);
    watch.beyond += beyond.len();
    assert!(
        beyond.is_empty(),
        "step {}: particles {beyond:?} beyond the floor's map",
        watch.steps
    );
    for p in &fluid.positions {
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

/// the longest edge of the shortest tree through all places: the reach needed to hold them
/// together, and the number of pieces at the reach `h` counted from the tree
fn tree(at: &[V], h: f64) -> (f64, usize) {
    let mut far: Vec<f64> = vec![f64::MAX; at.len()];
    let mut open: Vec<usize> = (1..at.len()).collect();
    let (mut last, mut longest, mut pieces) = (0, 0.0_f64, 1);
    while !open.is_empty() {
        let (mut best, mut slot) = (f64::MAX, 0);
        for (s, &i) in open.iter().enumerate() {
            let d: f64 = (0..3)
                .map(|k| (at[i][k] - at[last][k]) * (at[i][k] - at[last][k]))
                .sum();
            far[i] = far[i].min(d);
            if far[i] < best {
                (best, slot) = (far[i], s);
            }
        }
        last = open.swap_remove(slot);
        let edge = best.sqrt();
        longest = longest.max(edge);
        pieces += usize::from(edge >= h);
    }
    (longest, pieces)
}

/// the sizes of the pieces, by joining every pair nearer than `h`
fn joined(at: &[V], h: f64) -> Vec<usize> {
    let mut name: Vec<usize> = (0..at.len()).collect();
    for i in 0..at.len() {
        for j in 0..i {
            let d: f64 = (0..3)
                .map(|k| (at[i][k] - at[j][k]) * (at[i][k] - at[j][k]))
                .sum();
            if d.sqrt() < h && name[i] != name[j] {
                let (keep, drop) = (name[i].min(name[j]), name[i].max(name[j]));
                name.iter_mut()
                    .filter(|n| **n == drop)
                    .for_each(|n| *n = keep);
            }
        }
    }
    let mut sizes = vec![0; at.len()];
    name.iter().for_each(|&n| sizes[n] += 1);
    sizes.retain(|&s| s > 0);
    sizes.sort_unstable();
    sizes
}

/// what is seen of the pieces over the steps of one case
#[derive(Default)]
struct Pieces {
    steps: usize,
    most: usize,
    torn: Vec<usize>,
    /// pieces, and particles outside the largest one, at each torn step
    sizes: Vec<(usize, usize)>,
    /// torn steps before the pokes, during them and after the hop (a throw: all in the first)
    parts: [usize; 3],
    outside: usize,
    longest: f64,
    longest_at: usize,
    disagree: usize,
    half: usize,
}
impl Pieces {
    fn add(&mut self, places: &[Vec3Fix], part: usize) {
        let at: Vec<V> = places.iter().map(|p| f64s(*p)).collect();
        let (longest, pieces) = tree(&at, 2.0 * SPACING);
        let sizes = joined(&at, 2.0 * SPACING);
        if pieces != sizes.len() {
            self.disagree += 1;
        }
        self.most = self.most.max(pieces);
        if pieces > 1 {
            self.torn.push(self.steps);
            self.parts[part] += 1;
            let outside = at.len() - sizes[sizes.len() - 1];
            self.sizes.push((pieces, outside));
            self.outside = self.outside.max(outside);
        }
        if longest > self.longest {
            (self.longest, self.longest_at) = (longest, self.steps);
        }
        self.half = self.half.max(tree(&at, SPACING).1);
        self.steps += 1;
    }
}

/// a poke along the direction `d` (length 1) on a line through `o`
fn poke(fluid: &mut Fluid, o: V, d: V) -> usize {
    let mut hit = 0;
    for (v, p) in fluid.velocities.iter_mut().zip(&fluid.positions) {
        let p = f64s(*p);
        let off = [p[0] - o[0], p[1] - o[1], p[2] - o[2]];
        let c = cross(off, d);
        let e = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
        if e < 0.13 {
            let f = 2.6 * (1.0 - e / 0.13);
            *v = *v + fix([d[0] * f, d[1] * f + 0.15 * f, d[2] * f]);
            hit += 1;
        }
    }
    hit
}

fn hop(fluid: &mut Fluid, signs: [f64; 2], up: f64) {
    for (v, p) in fluid.velocities.iter_mut().zip(&fluid.positions) {
        let f = 0.55 + 0.45 * (f64s(*p)[1] / 0.18).min(1.0);
        *v = *v + fix([0.70 * f * signs[0], up * f, 0.45 * f * signs[1]]);
    }
}

/// throws, a hop and a sequence of them with pokes, every one from the one settled state
#[derive(Clone, Copy, PartialEq)]
enum Case {
    Along,
    Across,
    Hop,
    Line,
    Turning,
}

/// one case; the middle is brought back by whole 2 m when it is farther off than `back`
#[allow(clippy::too_many_arguments)]
fn case(
    fluid: &mut Fluid,
    rest: &State,
    case: Case,
    speed: f64,
    half_rate: i64,
    seed: u64,
    back: f64,
    name: &str,
    keep: bool,
) -> Vec<V> {
    let mut watch = Watch::new(half_rate);
    set(fluid, rest, &mut watch);
    watch.limit = Some(Fix128::from_ratio(42, 10));
    // the same draws at every speed, with and without the resistance
    let draws = seed ^ 0x5EED_0F70_C400;
    let mut draw = Draw(draws);
    let signs = [draw.signed().signum(), draw.signed().signum()];
    let sequence = matches!(case, Case::Line | Case::Turning);
    let by = match case {
        Case::Along => [speed, 0.0, 0.0],
        Case::Hop => [0.0; 3],
        _ => [speed, 0.0, speed],
    };
    let by = fix(by);
    fluid.velocities.iter_mut().for_each(|v| *v = *v + by);
    let mut pieces = Pieces::default();
    let mut out = keep.then(|| Places::new(name));
    let (mut moved, mut hits, mut pokes, mut last) = ([0i64; 2], Vec::new(), 0, 0);
    let mut highest = 0.0_f64;
    let mut t = 0;
    while t < last + 3 * RATE {
        let m = mean(&fluid.positions);
        if sequence && pokes < 16 && t == 6 + 15 * pokes / 2 {
            let (d, o) = if case == Case::Line {
                ([0.0, 0.0, -1.0], m)
            } else {
                let [x, z] = draw.direction::<2>();
                let (side, up) = (0.10 * draw.signed(), 0.10 * draw.signed());
                ([x, 0.0, z], [m[0] - z * side, m[1] + up, m[2] + x * side])
            };
            hits.push(poke(fluid, o, d));
            pokes += 1;
            last = t;
        }
        if (case == Case::Hop && t == 0) || (sequence && t == 126) {
            hop(fluid, signs, 3.3);
            last = t;
        }
        step(fluid, None, &mut watch);
        let m = mean(&fluid.positions);
        highest = highest.max(m[1]);
        let mut shift = [0.0; 3];
        for (k, axis) in [0, 2].into_iter().enumerate() {
            if m[axis].abs() > back {
                let turns = (m[axis] / 2.0).round();
                shift[axis] = -2.0 * turns;
                moved[k] += turns as i64;
            }
        }
        if shift != [0.0; 3] {
            let shift = fix(shift);
            fluid.positions.iter_mut().for_each(|p| *p = *p + shift);
        }
        let part = match case {
            Case::Along | Case::Across => 0,
            Case::Hop => 2,
            _ => usize::from(t >= 6) + usize::from(t >= 126),
        };
        pieces.add(&fluid.positions, part);
        if let Some(out) = out.as_mut() {
            out.add(fluid);
        }
        t += 1;
    }
    assert!(!sequence || pokes == 16, "{pokes} pokes");
    let end = mean(&fluid.positions);
    println!(
        "PIECES {name} draw {draws:016x} steps {} most {} torn_steps {} by_part {:?} first {:?} last {:?} outside {} \
         longest_cm {:.2} at {} disagree {} with_half_reach {} cut {} way_m {:.2} {:.2} \
         highest_middle_m {highest:.3} hits {hits:?} pictures {}",
        pieces.steps,
        pieces.most,
        pieces.torn.len(),
        pieces.parts,
        pieces.torn.first(),
        pieces.torn.last(),
        pieces.outside,
        pieces.longest * 100.0,
        pieces.longest_at,
        pieces.disagree,
        pieces.half,
        watch.cut,
        end[0] + 2.0 * moved[0] as f64,
        end[2] + 2.0 * moved[1] as f64,
        out.map_or(0, Places::end),
    );
    fluid
        .positions
        .iter()
        .map(|p| {
            let p = f64s(*p);
            [p[0] - end[0], p[1] - end[1], p[2] - end[2]]
        })
        .collect()
}

/// all cases of one start, with (`half_rate` 20) and without the ground resistance
fn violent(fluid: &mut Fluid, seed: u64) {
    let began = SystemTime::now();
    let rest = settle(fluid, 0, &start(seed), &mut Watch::default());
    // the counts themselves: one piece at rest, two when one particle is taken 0.2 m away
    let mut at: Vec<V> = rest.places.iter().map(|p| f64s(*p)).collect();
    let whole = (tree(&at, 2.0 * SPACING).1, joined(&at, 2.0 * SPACING));
    let top = (0..at.len())
        .max_by(|&a, &b| at[a][1].total_cmp(&at[b][1]))
        .expect("particles");
    // 0.2 m outside the outermost: every other particle is lower than it was
    at[top][1] += 0.2;
    let lost = (tree(&at, 2.0 * SPACING).1, joined(&at, 2.0 * SPACING));
    println!("COUNT {seed:02} at_rest {whole:?} one_taken_away {lost:?}");
    assert!(whole == (1, vec![COUNT]) && lost == (2, vec![1, COUNT - 1]));
    if seed == 1 {
        // the way back changes nothing but the place: 2 m or 1 m off before it is taken
        let far = case(
            fluid,
            &rest,
            Case::Along,
            3.0,
            20,
            seed,
            9.0,
            "back-never",
            false,
        );
        let near = case(
            fluid,
            &rest,
            Case::Along,
            3.0,
            20,
            seed,
            0.1,
            "back-soon",
            false,
        );
        let differ = far
            .iter()
            .zip(&near)
            .flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).abs()))
            .fold(0.0, f64::max);
        println!("BACK differ_mm {:.6}", differ * 1e3);
        assert!(differ < 1e-5, "the way back changes the shape");
    }
    for half_rate in [20, 0] {
        let mut run = |which: Case, text: &str, tenths: i64| {
            let name = format!("{text}-{tenths:02}-{half_rate:02}-{seed:02}");
            let speed = tenths as f64 / 10.0;
            let keep = tenths == 42;
            case(
                fluid, &rest, which, speed, half_rate, seed, 2.0, &name, keep,
            );
        };
        run(Case::Hop, "hop", 42);
        for tenths in [42, 36, 30, 24, 18, 12, 6] {
            run(Case::Along, "along", tenths);
            run(Case::Across, "across", tenths);
            run(Case::Line, "line", tenths);
            run(Case::Turning, "turning", tenths);
        }
    }
    println!("ROW {seed:02} spent_s {:.1}", seconds(began));
}

/// the three touches, each from the same state; pictures from letting go to 3 s after
fn touches(fluid: &mut Fluid, rest: &State, tag: &str, side: bool, watch: &mut Watch) {
    for (name, by, held) in [
        ("pull", [0.18, 0.24, 0.0], 30),
        ("fling", [0.32, 0.24, 0.0], 9),
        ("poke", [0.0; 3], 0),
    ] {
        if side && name != "pull" {
            continue;
        }
        let file = if side { "side" } else { name };
        set(fluid, rest, watch);
        if side {
            // the same pull on a body that moves across it as a whole
            let v = fix([0.0, 0.0, 1.0]);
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
            whole: false,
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
    touches(fluid, &rest, &tag, false, &mut watch);
    let digest = watch.hash;
    if arm == 0 {
        // after the digest, which is compared with a run that does not have this
        touches(fluid, &rest, &tag, true, &mut watch);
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
    if mu == 0 && half_rate > 0 {
        // the touches again, from the state settled without the resistance
        let rest = settle(fluid, 0, &begin, &mut Watch::default());
        let (mut watch, tag) = (Watch::new(half_rate), format!("{tag}-one"));
        touches(fluid, &rest, &tag, false, &mut watch);
        println!(
            "ROW {tag} steps {} beyond_map {} digest {:016x} share {:.5} to {:.5} spent_s {:.1}",
            watch.steps,
            watch.beyond,
            watch.hash,
            watch.shares[0],
            watch.shares[1],
            seconds(began)
        );
    }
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

/// one step of the settling: the places after it and the lists it worked on
struct Moved {
    places: Vec<Vec3Fix>,
    speeds: Vec<Vec3Fix>,
    seen: Seen,
}
const SETTLING: usize = 10 * RATE;
/// a particle is off (m): far above what rounding makes of the nine other starts (4e-8)
const OFF: f64 = 1e-6;

/// what one probe run changes: the rate in halves of 1/s, a particle moved by 1e-14 m along x at the
/// start, the step from which the grid is built again
#[derive(Clone, Copy, Default)]
struct Change {
    half_rate: i64,
    moved: Option<usize>,
    fresh_from: Option<usize>,
}

/// the settling of [`settle`] at friction 0, step by step; returns the hash of all its steps
fn settling(
    fluid: &mut Fluid,
    begin: &Start,
    change: Change,
    record: bool,
    mut each: impl FnMut(usize, &mut Fluid),
) -> u64 {
    let grid = fluid.fresh_grid;
    let mut watch = Watch::new(change.half_rate);
    assert!(fluid.set_body_friction(0, FrictionCoefficient::new(Fix128::ZERO).expect("zero")));
    let first = State {
        places: begin.places.clone(),
        speeds: vec![Vec3Fix::ZERO; COUNT],
        load: Fix128::ZERO,
        whole: false,
    };
    set(fluid, &first, &mut watch);
    if let Some(i) = change.moved {
        fluid.positions[i].x = fluid.positions[i].x + Fix128::from_f64(1e-14);
    }
    for t in 0..SETTLING {
        fluid.fresh_grid = grid || change.fresh_from.is_some_and(|from| t >= from);
        fluid.seen = record.then(Seen::default);
        step(fluid, None, &mut watch);
        each(t, fluid);
    }
    fluid.seen = None;
    fluid.fresh_grid = grid;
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
    let b: BTreeSet<T> = b.iter().copied().collect();
    a.iter().copied().filter(|x| !b.contains(x)).collect()
}
fn same<T: Ord + Copy>(a: &[T], b: &[T]) -> bool {
    let sorted = |x: &[T]| {
        let mut v = x.to_vec();
        v.sort_unstable();
        v
    };
    sorted(a) == sorted(b)
}
/// particles beyond the floor's map
fn over(places: &[Vec3Fix]) -> Vec<u32> {
    let side = Fix128::from_f64(HALF + REACH);
    let out = |c: Fix128| c < -side || c > side;
    (0..places.len() as u32)
        .filter(|&i| out(places[i as usize].x) || out(places[i as usize].z))
        .collect()
}

/// pairs inside the radius in both runs that the viscosity found in one only: missed by a, by b
fn missed_in_one(h: Fix128, a: &Moved, b: &Moved) -> [Vec<[u32; 2]>; 2] {
    let lost = |m: &Moved| only(&within(&m.places, h), &m.seen.viscosity);
    let found = |lost: Vec<[u32; 2]>, other: &Moved| {
        let theirs: BTreeSet<[u32; 2]> = other.seen.viscosity.iter().copied().collect();
        lost.into_iter().filter(|p| theirs.contains(p)).collect()
    };
    [found(lost(a), b), found(lost(b), a)]
}

/// prints how the lists of one step differ between the run without a change (a) and another (b)
fn lists(tag: &str, why: &str, t: usize, h: Fix128, a: &Moved, b: &Moved) {
    let gap = |m: &Moved, i: u32, j: u32| {
        ((m.places[i as usize] - m.places[j as usize]).length() - h).to_f64()
    };
    let (d, who) = apart(&a.places, &b.places);
    let (all_a, all_b) = (within(&a.places, h), within(&b.places, h));
    let head = format!("{tag} step {t}");
    println!(
        "LISTS {head} at {why}: place {d:.3e} m particle {who} speed {:.3e} m/s pairs_within {} {} \
         viscosity_found {} {} contacts {} {}",
        apart(&a.speeds, &b.speeds).0,
        all_a.len(),
        all_b.len(),
        a.seen.viscosity.len(),
        b.seen.viscosity.len(),
        a.seen.contacts.len(),
        b.seen.contacts.len()
    );
    for (who, x, y) in [("a", &all_a, &all_b), ("b", &all_b, &all_a)] {
        for [i, j] in only(x, y) {
            println!(
                "EDGE {head} within in {who} only: {i} {j} distance less radius {:.3e} {:.3e}",
                gap(a, i, j),
                gap(b, i, j)
            );
        }
    }
    let (x, y) = (&a.seen, &b.seen);
    println!(
        "DIFFER {head} viscosity a only {:?} b only {:?}",
        only(&x.viscosity, &y.viscosity),
        only(&y.viscosity, &x.viscosity)
    );
    println!(
        "DIFFER {head} iterations' pairs a only {:?} b only {:?}",
        only(&x.pairs, &y.pairs),
        only(&y.pairs, &x.pairs)
    );
    println!(
        "DIFFER {head} active a only {:?} b only {:?}",
        only(&x.active, &y.active),
        only(&y.active, &x.active)
    );
    println!(
        "DIFFER {head} floor's reach a only {:?} b only {:?}",
        only(&x.near, &y.near),
        only(&y.near, &x.near)
    );
    println!(
        "DIFFER {head} contacts a {:?} b {:?} over the map a {:?} b {:?}",
        x.contacts,
        y.contacts,
        over(&a.places),
        over(&b.places)
    );
}

/// one probe run against the unchanged one; returns the first step with a particle off, and the
/// first with a pair missed in one run only
fn compare(
    fluid: &mut Fluid,
    begin: &Start,
    tag: &str,
    change: Change,
    base: &[Moved],
) -> (Option<usize>, Option<usize>) {
    let h = fluid.config.kernel_radius;
    let mut out = Places::new(&format!("probe-{tag}"));
    let mut first: [Option<usize>; 6] = [None; 6];
    let (mut off, mut lost, mut one_sided) = (None, 0, None);
    let (mut before, mut most, mut last) = (None::<Moved>, 0.0_f64, 0.0);
    settling(fluid, begin, change, true, |t, f| {
        out.add(f);
        let now = Moved {
            places: f.positions.clone(),
            speeds: f.velocities.clone(),
            seen: f.seen.take().expect("the step was recorded"),
        };
        let a = &base[t];
        lost += only(&within(&now.places, h), &now.seen.viscosity).len();
        let (x, y) = (&a.seen, &now.seen);
        let differ = [
            !same(&x.pairs, &y.pairs),
            !same(&x.active, &y.active),
            !same(&x.near, &y.near),
            !same(&x.contacts, &y.contacts),
            !same(&x.viscosity, &y.viscosity),
            over(&a.places) != over(&now.places),
        ];
        let any = first.iter().all(Option::is_none) && differ.contains(&true);
        for (f, d) in first.iter_mut().zip(differ) {
            *f = f.or(d.then_some(t));
        }
        let (d, _) = apart(&a.places, &now.places);
        (most, last) = (most.max(d), d);
        let begins = off.is_none() && d > OFF;
        if off.is_none() {
            let [by_a, by_b] = missed_in_one(h, a, &now);
            if !by_a.is_empty() || !by_b.is_empty() {
                one_sided = one_sided.or(Some(t));
                println!("MISSED {tag} step {t} by a {by_a:?} by b {by_b:?} place {d:.3e} m");
            }
            if differ[3] || differ[5] {
                println!(
                    "TOUCHING {tag} step {t} contacts {} map {} place {d:.3e} m",
                    differ[3], differ[5]
                );
            }
        }
        if any {
            lists(tag, "the first other list", t, h, a, &now);
        }
        if begins {
            off = Some(t);
            if let Some(b) = before.as_ref() {
                lists(tag, "the step before", t - 1, h, &base[t - 1], b);
            }
            lists(tag, "the first particle off", t, h, a, &now);
        }
        if t % 60 == 59 || (d > 1e-9 && most <= 1e-3) {
            println!("APART {tag} step {t} place {d:.3e} m");
        }
        before = Some(now);
    });
    println!(
        "PARTED {tag} off {off:?} missed_in_one {one_sided:?} largest_m {most:.3e} last_m {last:.3e} \
         missed {lost} pictures {}",
        out.end()
    );
    println!(
        "FIRST {tag} pairs {:?} active {:?} reach {:?} contacts {:?} viscosity {:?} map {:?}",
        first[0], first[1], first[2], first[3], first[4], first[5]
    );
    (off, one_sided)
}

/// the settling of start `seed` on both grids: the resistance or 1e-14 m against no change, where
/// the paths part and what the steps there worked on; then the old grid up to a step before the
/// parting and the fresh one from there, for both runs
fn probe(fluid: &mut Fluid, seed: u64) {
    let begin = start(seed);
    let h = fluid.config.kernel_radius;
    let mut parted = Vec::new();
    for fresh in [false, true] {
        fluid.fresh_grid = fresh;
        let grid = if fresh { "fresh" } else { "old" };
        let plain = settling(fluid, &begin, Change::default(), false, |_, _| {});
        let mut base: Vec<Moved> = Vec::new();
        let mut out = Places::new(&format!("probe-{grid}-{seed:02}-0000"));
        let (mut read, mut lost) = (0, 0);
        let recorded = settling(fluid, &begin, Change::default(), true, |_, f| {
            out.add(f);
            let seen = f.seen.take().expect("the step was recorded");
            let all = within(&f.positions, h);
            read += all.len();
            lost += only(&all, &seen.viscosity).len();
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
        assert_eq!(plain, recorded, "recording changes the bits");
        println!(
            "PROBE {grid}-{seed:02} steps {} pairs {read} missed {lost} pictures {}",
            base.len(),
            out.end()
        );
        let mut runs: Vec<(String, Change)> = Vec::new();
        for half_rate in [15, 20] {
            runs.push((
                format!("{half_rate:04}"),
                Change {
                    half_rate,
                    ..Change::default()
                },
            ));
        }
        for k in 0..10 {
            runs.push((
                format!("nudge{:03}", 25 * k),
                Change {
                    moved: Some(25 * k),
                    ..Change::default()
                },
            ));
        }
        for (name, change) in runs {
            let tag = format!("{grid}-{seed:02}-{name}");
            let (off, one_sided) = compare(fluid, &begin, &tag, change, &base);
            let nudges = parted
                .iter()
                .filter(|(_, c, _, _): &&(String, Change, usize, Option<usize>)| c.moved.is_some())
                .count();
            if let Some(off) = off.filter(|_| !fresh && (change.moved.is_none() || nudges == 0)) {
                parted.push((tag, change, off, one_sided));
            }
        }
    }
    fluid.fresh_grid = false;
    for (tag, change, off, one_sided) in parted {
        let mut from = vec![("20", off.saturating_sub(20)), ("5", off.saturating_sub(5))];
        from.push(("1", off.saturating_sub(1)));
        from.extend(one_sided.map(|t| ("missed", t)));
        for (name, from) in from {
            let mut path: Vec<Vec<Vec3Fix>> = Vec::new();
            let plain = Change {
                fresh_from: Some(from),
                ..Change::default()
            };
            settling(fluid, &begin, plain, false, |_, f| {
                path.push(f.positions.clone())
            });
            let (mut most, mut last, mut first) = (0.0_f64, 0.0, None);
            let other = Change {
                fresh_from: Some(from),
                ..change
            };
            settling(fluid, &begin, other, false, |t, f| {
                let (d, _) = apart(&path[t], &f.positions);
                (most, last) = (most.max(d), d);
                if d > OFF {
                    first = first.or(Some(t));
                }
            });
            println!(
                "DIRECT {tag} before {name} off_on_old {off} fresh_from {from} off {first:?} \
                 largest_m {most:.3e} last_m {last:.3e}"
            );
        }
    }
}

/// the three touches after a settling at friction 0 without the resistance; `which` is 0 for the
/// unchanged settling, `k` for particle 25 (k - 1) moved by 1e-14 m along x at its beginning
fn moved(fluid: &mut Fluid, which: i64, seed: u64) {
    let began = SystemTime::now();
    let mut begin = start(seed);
    let tag = if which == 0 {
        format!("moved-{seed:02}-none")
    } else {
        let i = 25 * (which as usize - 1);
        begin.places[i].x = begin.places[i].x + Fix128::from_f64(1e-14);
        format!("moved-{seed:02}-{i:03}")
    };
    let mut watch = Watch::default();
    let rest = settle(fluid, 0, &begin, &mut watch);
    let mut out = Places::new(&format!("{tag}-settled"));
    out.add(fluid);
    out.end();
    let mut bits = 0xCBF2_9CE4_8422_2325_u64;
    for v in rest.places.iter().chain(&rest.speeds) {
        for c in [v.x, v.y, v.z] {
            bits =
                (bits ^ c.lo ^ (c.hi as u64).rotate_left(32)).wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    touches(fluid, &rest, &tag, false, &mut watch);
    println!(
        "ROW {tag} steps {} beyond_map {} settled {bits:016x} digest {:016x} spent_s {:.1}",
        watch.steps,
        watch.beyond,
        watch.hash,
        seconds(began)
    );
}

/// the count of missed pairs on a pair it must count: two particles across a cell border, one of
/// them put back by a wall after the last build of the grid. The old grid misses it from one side,
/// the fresh one from none
fn counter() {
    let dt = Fix128::from_ratio(1, 64);
    let h = Fix128::from_ratio(1, 5);
    let run = |fresh: bool| {
        let ends = [fix([-0.05, 0.1, 0.1]), fix([0.25, 0.1, 0.1])];
        let speeds = [fix([-1.0, 1.0, 0.5]), fix([0.0, -1.0, 0.3])];
        let config = FluidConfig {
            kernel_radius: h,
            iterations: 1,
            substeps: 1,
            gravity: Vec3Fix::ZERO,
            viscosity: Fix128::ONE,
            surface_tension: Fix128::ZERO,
            vorticity_strength: Fix128::ZERO,
            ..FluidConfig::default()
        };
        let wall = SdfCollider::new_static(
            Box::new(ClosureSdf::new(
                |x, _, _| x - 0.1,
                |_, _, _| (1.0, 0.0, 0.0),
            )),
            Vec3Fix::ZERO,
            QuatFix::IDENTITY,
        )
        .expect("a field without walls");
        let places = [0, 1].map(|i| ends[i] - speeds[i] * dt);
        // the map of the density stands far away: the contact alone holds the particle
        let mut fluid = Fluid::new(places.to_vec(), config)
            .with_sdf_body(wall, fix([20.0; 3]), fix([20.1; 3]))
            .expect("a field without walls");
        fluid.velocities.copy_from_slice(&speeds);
        fluid.fresh_grid = fresh;
        fluid.seen = Some(Seen::default());
        fluid.step(dt).expect("a field without walls");
        Moved {
            places: fluid.positions.clone(),
            speeds: fluid.velocities.clone(),
            seen: fluid.seen.take().expect("the step was recorded"),
        }
    };
    let (old, new) = (run(false), run(true));
    let lost = |m: &Moved| only(&within(&m.places, h), &m.seen.viscosity).len();
    let [by_old, by_new] = missed_in_one(h, &old, &new);
    println!(
        "COUNTER pairs {} old missed {} fresh missed {} in one only {by_old:?} {by_new:?}",
        within(&old.places, h).len(),
        lost(&old),
        lost(&new)
    );
    assert_eq!((lost(&old), lost(&new)), (1, 0), "the count is blind");
    assert_eq!((by_old.len(), by_new.len()), (1, 0), "the count is blind");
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
            whole: false,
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

/// heights of the lowest and of the highest particle of this step, whichever they are (m)
fn ends(places: &[Vec3Fix]) -> [f64; 2] {
    places.iter().fold([f64::MAX, f64::MIN], |[low, high], p| {
        let y = f64s(*p)[1];
        [low.min(y), high.max(y)]
    })
}

/// the body lies on the floor when its lowest particle is lower than this (m); at rest it is at 0
const ON_FLOOR: f64 = 0.01;

/// what one hop gave
struct Hopped {
    lift: f64,
    pieces: Pieces,
}
/// one hop of `up` m/s, from rest or after a throw and 16 pokes, followed for 5 s
fn one_hop(fluid: &mut Fluid, rest: &State, seed: u64, up: f64, poked: bool, text: &str) -> Hopped {
    let mut watch = Watch::new(20);
    set(fluid, rest, &mut watch);
    watch.limit = Some(Fix128::from_ratio(42, 10));
    let mut draw = Draw(seed ^ 0x5EED_0F70_C400);
    let signs = [draw.signed().signum(), draw.signed().signum()];
    let low = mean(&fluid.positions)[1];
    let rest_ends = ends(&fluid.positions);
    let mut pieces = Pieces::default();
    let mut before = 0;
    if poked {
        let by = fix([3.0, 0.0, 3.0]);
        fluid.velocities.iter_mut().for_each(|v| *v = *v + by);
        let mut pokes = 0;
        for t in 0..126 {
            if pokes < 16 && t == 6 + 15 * pokes / 2 {
                let m = mean(&fluid.positions);
                let [x, z] = draw.direction::<2>();
                let (side, rise) = (0.10 * draw.signed(), 0.10 * draw.signed());
                let o = [m[0] - z * side, m[1] + rise, m[2] + x * side];
                poke(fluid, o, [x, 0.0, z]);
                pokes += 1;
            }
            step(fluid, None, &mut watch);
            pieces.add(&fluid.positions, 0);
        }
        assert!(pokes == 16, "{pokes} pokes");
        before = pieces.steps;
    }
    let still = rms_speed(fluid);
    let middle_speed = |fluid: &Fluid| {
        let u = mean(&fluid.velocities);
        (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt()
    };
    let (began_speed, began_low) = (middle_speed(fluid), ends(&fluid.positions)[0]);
    hop(fluid, signs, up);
    let mut out = (text == "main")
        .then(|| Places::new(&format!("hop-{}-{seed:03}", if poked { "P" } else { "R" })));
    let mut highest = 0.0_f64;
    let mut rises = [f64::MIN; 2];
    // steps on the floor with the middle slower than 0.10 m/s: first step and length of each spell
    // after the body has left the floor, and the step at which 15 in a row are first reached
    let (mut spells, mut run, mut flown, mut allowed) =
        (Vec::<[usize; 2]>::new(), 0, false, None::<usize>);
    for t in 0..5 * RATE {
        step(fluid, None, &mut watch);
        let m = mean(&fluid.positions);
        assert!(
            m[0].abs() < 2.0 && m[2].abs() < 2.0,
            "the middle left at {m:?}"
        );
        highest = highest.max(m[1]);
        let now = ends(&fluid.positions);
        for k in 0..2 {
            rises[k] = rises[k].max(now[k] - rest_ends[k]);
        }
        flown |= now[0] >= ON_FLOOR;
        if flown && now[0] < ON_FLOOR && middle_speed(fluid) < 0.10 {
            if run == 0 {
                spells.push([t, 0]);
            }
            run += 1;
            spells.last_mut().expect("begun")[1] = run;
            if run == 15 && allowed.is_none() {
                allowed = Some(t);
            }
        } else {
            run = 0;
        }
        pieces.add(&fluid.positions, 2);
        if t < 120 {
            if let Some(out) = out.as_mut() {
                out.add(fluid);
            }
        }
    }
    let pictures = out.map_or(0, Places::end);
    let lift = highest - low;
    println!(
        "HOP {text} {seed:03} {} up {up:.2} lift_m {lift:.4} most {} torn_before {} torn_after {} \
         torn_steps {:?} outside {} reach_cm {:.2} at {} disagree {} compared {} cut {} \
         rms_before_mm {:.1} rms_end_mm {:.1} rise_lowest_m {:.4} rise_highest_m {:.4} \
         began_speed {began_speed:.4} began_lowest_m {began_low:.4} rest_lowest_m {:.4} flown {flown} \
         spells {spells:?} allowed {allowed:?} pictures {pictures}",
        if poked { "P" } else { "R" },
        pieces.most,
        pieces.parts[0],
        pieces.parts[2],
        pieces
            .torn
            .iter()
            .map(|t| *t as i64 - before as i64)
            .collect::<Vec<_>>(),
        pieces.outside,
        pieces.longest * 100.0,
        pieces.longest_at as i64 - before as i64,
        pieces.disagree,
        pieces.steps,
        watch.cut,
        still * 1e3,
        rms_speed(fluid) * 1e3,
        rises[0],
        rises[1],
        rest_ends[0],
    );
    assert!(
        pieces.disagree == 0 && pieces.steps > 0,
        "the two counts differ"
    );
    Hopped { lift, pieces }
}

/// the hop speed that lifts the middle by 0.2 m in starts 1 to 3; only the lift is looked at
fn lift_speed(fluid: &mut Fluid) -> f64 {
    let rests: Vec<State> = (1..=3)
        .map(|seed| settle(fluid, 0, &start(seed), &mut Watch::default()))
        .collect();
    for twentieths in 40..=60 {
        let up = f64::from(twentieths) / 20.0;
        let least = rests
            .iter()
            .zip(1..)
            .map(|(rest, seed)| one_hop(fluid, rest, seed, up, false, "lift").lift)
            .fold(f64::MAX, f64::min);
        if least >= 0.2 {
            println!("LIFT up {up:.2} least_m {least:.4}");
            return up;
        }
    }
    panic!("no speed up to 3 m/s lifts by 0.2 m");
}

/// all hops of one start: the lift of 0.2 m, then for the first 30 the speeds from 1.6 to 3.4
fn hops(fluid: &mut Fluid, lift_up: i64, seed: u64) {
    let rest = settle(fluid, 0, &start(seed), &mut Watch::default());
    let mut at: Vec<V> = rest.places.iter().map(|p| f64s(*p)).collect();
    let top = (0..at.len())
        .max_by(|&a, &b| at[a][1].total_cmp(&at[b][1]))
        .expect("particles");
    at[top][1] += 0.2;
    let lost = tree(&at, 2.0 * SPACING).1;
    println!("COUNT {seed:03} one_taken_away {lost}");
    assert!(lost == 2 && joined(&at, 2.0 * SPACING) == vec![1, COUNT - 1]);
    if seed <= 10 {
        let mut known = one_hop(fluid, &rest, seed, 3.3, false, "known").pieces.torn;
        // the run it is compared with ended after 3 s
        known.retain(|t| *t < 3 * RATE);
        let wanted: &[usize] = match seed {
            1 => &[43, 44, 45],
            9 => &[44, 45],
            _ => &[],
        };
        assert!(
            known == wanted,
            "start {seed} tears in {known:?}, not {wanted:?}"
        );
        println!("KNOWN {seed:03} as before");
    }
    for poked in [false, true] {
        one_hop(fluid, &rest, seed, lift_up as f64 / 100.0, poked, "main");
        if seed <= 30 {
            for tenths in (16..=34).step_by(2) {
                one_hop(fluid, &rest, seed, f64::from(tenths) / 10.0, poked, "speed");
            }
        }
    }
}

/// mean height of the lowest 5 % of the particles, the number rounded up; equal heights by index (m)
fn low_mean(places: &[Vec3Fix]) -> f64 {
    let mut at: Vec<(f64, usize)> = places.iter().map(|p| f64s(*p)[1]).zip(0..).collect();
    at.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let count = at.len().div_ceil(20);
    at[..count].iter().map(|a| a.0).sum::<f64>() / count as f64
}

/// the share of the damping at the height `z`: `3 u^2 - 2 u^3` over the band
fn set_in(z: f64, [low, high]: [f64; 2]) -> f64 {
    let u = ((z - low) / (high - low)).clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// what is left of an upward pull at the height `m` and the upward speed `u`: all of it up to 1 cm
/// below `roof`, nothing from there on, by the top `m + u^2 / 2g` a body with this speed reaches
fn under(roof: f64, m: f64, u: f64) -> f64 {
    let rise = u.max(0.0);
    1.0 - set_in(m + rise * rise / (2.0 * G), [roof - 0.01, roof])
}

/// the acceleration that takes the level speed `v` away: along it, of the length `most`, and no longer
/// than stops it in one step
fn braked(v: [f64; 2], most: f64) -> [f64; 2] {
    let speed = v[0].hypot(v[1]);
    if speed == 0.0 {
        return [0.0; 2];
    }
    v.map(|c| -c / speed * most.min(speed / DT))
}

/// the upward acceleration (m/s^2) that brings a body whose lowest particle is at `low` (m) and which
/// sinks at `sinks` (m/s) to the floor with `v` (m/s), against gravity
fn soft_need(low: f64, sinks: f64, v: f64) -> f64 {
    let low = low.max(0.005);
    (sinks * sinks + 2.0 * G * low - v * v) / (2.0 * low)
}

/// a band under the floor: the damping is whole at every height, up and down too
const EVERYWHERE: (&str, [f64; 2]) = ("W", [-2.0, -1.0]);
/// the first band, the damping up and down one and two thirds of the way to the whole one
const THIRDS: [(&str, [f64; 2]); 2] = [("P", BANDS[0].1), ("Q", BANDS[0].1)];

/// how far on the way that is, by the name of the band
fn part(band: &str) -> f64 {
    match band {
        "P" => 1.0 / 3.0,
        "Q" => 2.0 / 3.0,
        _ => 0.0,
    }
}
const BANDS: [(&str, [f64; 2]); 2] = [("A", [0.018, 0.068]), ("B", [0.010, 0.040])];

/// numbers in a line of a kept run: the mean height of the lowest particles, the damping's share, the
/// hand's acceleration, the place and the speed of the middle, on the floor or not, the number of
/// pieces, the longest reach needed (m)
const ROW: usize = 14;

/// the speeds downward (m/s) of the middle, of the lowest particle, and the mean of the 12 lowest
fn sinking(fluid: &Fluid) -> [f64; 3] {
    let mut low: Vec<(f64, f64)> = fluid
        .positions
        .iter()
        .zip(&fluid.velocities)
        .map(|(p, v)| (f64s(*p)[1], -f64s(*v)[1]))
        .collect();
    low.sort_by(|a, b| a.0.total_cmp(&b.0));
    let twelve = low[..12].iter().map(|l| l.1).sum::<f64>() / 12.0;
    [-mean(&fluid.velocities)[1], low[0].1, twelve]
}

/// one run of the second list, from the settled state
struct Run {
    watch: Watch,
    pieces: Pieces,
    /// the places of every step (cm); which of them are written is known at the end
    seen: Vec<Vec<[f32; 3]>>,
    /// how many steps from the beginning are written whatever happens, or all
    first: usize,
    landings: Vec<usize>,
    /// the speeds downward before each of them, see [`sinking`]
    touches: Vec<(usize, [f64; 3])>,
    rows: Vec<[f64; ROW]>,
    middle: V,
    speed: V,
    floor: bool,
    /// the largest share each band would have given, whether there was a hand or not
    shares: [f64; 2],
    /// steps off the floor from beginning to end without a cut speed: those without a push of the
    /// floor, the largest difference of the middle's change of speed from (pull - gravity) dt in
    /// them (m/s), those with a push from below, and the largest such push (weights)
    free: (usize, f64, usize, f64),
    /// the first step without the hand, and the height of the middle before it (m)
    gone: Option<(usize, f64)>,
    /// a sum over the bits of the places and speeds it began with
    from: u64,
}
impl Run {
    fn new(fluid: &mut Fluid, rest: &State, first: usize) -> Self {
        let mut watch = Watch::new(20);
        set(fluid, rest, &mut watch);
        watch.limit = Some(Fix128::from_ratio(42, 10));
        Self {
            watch,
            pieces: Pieces::default(),
            seen: Vec::new(),
            first,
            landings: Vec::new(),
            touches: Vec::new(),
            rows: Vec::new(),
            middle: mean(&fluid.positions),
            speed: mean(&fluid.velocities),
            floor: ends(&fluid.positions)[0] < ON_FLOOR,
            shares: [0.0; 2],
            free: (0, 0.0, 0, 0.0),
            gone: None,
            from: bits(fluid),
        }
    }
    fn step(&mut self, fluid: &mut Fluid, hand: Option<V>) {
        let (flew, cut) = (!self.floor, self.watch.cut);
        let (push_before, u) = (self.watch.load, mean(&fluid.velocities));
        let down = if flew { sinking(fluid) } else { [0.0; 3] };
        step(fluid, hand, &mut self.watch);
        if self.watch.since > 0 {
            self.watch.since += 1;
        }
        self.middle = mean(&fluid.positions);
        self.speed = mean(&fluid.velocities);
        self.floor = ends(&fluid.positions)[0] < ON_FLOOR;
        if flew && self.floor {
            self.landings.push(self.rows.len());
            self.touches.push((self.rows.len(), down));
            self.watch.since = 1;
        }
        if flew && !self.floor && cut == self.watch.cut {
            // the density map pushes from the kernel radius on, a touch is not needed
            let push = push_before.max(self.watch.load);
            if push == Fix128::ZERO {
                self.free.0 += 1;
                for k in 0..3 {
                    let g = if k == 1 { G } else { 0.0 };
                    let wanted = (self.watch.pull[k] - g) * DT;
                    self.free.1 = self.free.1.max((self.speed[k] - u[k] - wanted).abs());
                }
            } else {
                let weight = fluid.config.particle_mass.to_f64() * COUNT as f64 * G * DT;
                self.free.2 += 1;
                self.free.3 = self.free.3.max(push.to_f64() / weight);
            }
        }
        let z = low_mean(&fluid.positions);
        for (share, (_, band)) in self.shares.iter_mut().zip(BANDS) {
            *share = share.max(set_in(z, band));
        }
        let (so_far, longest) = (self.pieces.torn.len(), self.pieces.longest);
        // the reach of this step alone
        self.pieces.longest = 0.0;
        self.pieces.add(&fluid.positions, 0);
        let now = self.pieces.longest;
        self.pieces.longest = longest.max(now);
        let torn = self.pieces.torn.len() > so_far;
        let (a, m, u) = (self.watch.pull, self.middle, self.speed);
        self.rows.push([
            z,
            self.watch.damped,
            a[0],
            a[1],
            a[2],
            m[0],
            m[1],
            m[2],
            u[0],
            u[1],
            u[2],
            f64::from(u8::from(self.floor)),
            f64::from(u8::from(torn)),
            now,
        ]);
        let cm = |c: f64| (c * 100.0) as f32;
        self.seen
            .push(fluid.positions.iter().map(|p| f64s(*p).map(cm)).collect());
    }
    fn slow(&self) -> bool {
        barely_moves(self.floor, self.speed)
    }
    /// followed for 5 s without a hand: the step at which the 15th slow step in a row on the floor
    /// is reached
    fn leave(&mut self, fluid: &mut Fluid) -> Option<usize> {
        self.gone = Some((self.rows.len(), self.middle[1]));
        let (mut row, mut rest) = (0, None);
        for t in 0..5 * RATE {
            self.step(fluid, None);
            row = if self.slow() { row + 1 } else { 0 };
            if row == 15 * FINE && rest.is_none() {
                rest = Some(t);
            }
        }
        rest
    }
    /// writes the places (all of a torn run; otherwise the first ones and those from 10 steps
    /// before to 15 after every landing), and the lines if `lines`; gives what is printed
    fn end(self, name: &str, lines: bool) -> String {
        create_dir_all("places").expect("a directory for the places");
        let file = |end: &str| {
            BufWriter::new(File::create(format!("places/{name}.{end}")).expect("a file"))
        };
        let p = &self.pieces;
        assert!(p.disagree == 0 && p.steps > 0, "the two counts differ");
        let (mut out, mut steps, mut count) = (file("f32"), file("steps"), 0);
        for (t, places) in self.seen.iter().enumerate() {
            let near = |l: &usize| t + 10 >= *l && t <= l + 15;
            if EVERY.get().is_some()
                || t < self.first
                || !p.torn.is_empty()
                || self.landings.iter().any(near)
            {
                writeln!(steps, "{t}").expect("room for the steps");
                for c in places.iter().flatten() {
                    out.write_all(&c.to_le_bytes())
                        .expect("room for the places");
                }
                count += 1;
            }
        }
        out.flush().expect("room for the places");
        steps.flush().expect("room for the steps");
        if lines {
            let mut out = file("f64");
            for c in self.rows.iter().flatten() {
                out.write_all(&c.to_le_bytes()).expect("room for the lines");
            }
            out.flush().expect("room for the lines");
        }
        let (free, off, pushed, most) = self.free;
        let (thin, near, low) = shape(&self.seen);
        format!(
            "most {} torn_steps {:?} outside {} reach_cm {:.2} at {} compared {} cut {} pictures {count} \
             free {free} differ {off:.2e} pushed {pushed} push_weights {most:.3} \
             torn_sizes {:?} let_go {:?} go_cm {:.2} lowest_middle_cm {:.2} thin {} {} near_cm {:.3} {} \
             lowest_cm {:.4} {} level_damping {} touches {:?} from {:016x}",
            p.most,
            p.torn,
            p.outside,
            p.longest * 100.0,
            p.longest_at,
            p.steps,
            self.watch.cut,
            p.sizes,
            self.gone.map(|g| g.0),
            self.gone.map_or(0.0, |g| g.1 * 100.0),
            self.rows.iter().map(|r| r[6]).fold(f64::MAX, f64::min) * 100.0,
            thin.0,
            thin.1,
            near.0,
            near.1,
            low.0,
            low.1,
            self.watch.flat && self.watch.band.is_some(),
            self.touches,
            self.from,
        )
    }
}

/// a sum over the bits of all places and speeds (FNV-1a over 64 bits at a time)
fn bits(fluid: &Fluid) -> u64 {
    let all = fluid.positions.iter().chain(&fluid.velocities);
    all.flat_map(|p| [p.x, p.y, p.z])
        .flat_map(|c| [c.hi as u64, c.lo])
        .fold(0xCBF2_9CE4_8422_2325, |sum: u64, c| {
            (sum ^ c).wrapping_mul(0x0000_0100_0000_01B3)
        })
}

/// on the floor with the middle slower than 0.10 m/s in total
fn barely_moves(floor: bool, u: V) -> bool {
    floor && (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt() < 0.10
}

/// The moments of one hop, seen step by step. The landing step is the first one on the floor after
/// one off it. The flattest moment is the first step after it at which the middle no longer sinks,
/// after it has sunk since the landing: the tail can touch while the middle still rises
#[derive(Default)]
struct Moments {
    flown: bool,
    sank: bool,
    landed: Option<usize>,
    flattest: Option<usize>,
    /// upward speed of the middle at the landing step (m/s)
    up: f64,
    /// the longest row of slow steps on the floor up to the flattest moment, and the present one
    slow: usize,
    row: usize,
}
impl Moments {
    fn see(&mut self, t: usize, floor: bool, u: V) {
        let up = u[1];
        if self.flattest.is_none() {
            self.row = if barely_moves(floor, u) {
                self.row + 1
            } else {
                0
            };
            self.slow = self.slow.max(self.row);
        }
        self.flown |= !floor;
        if self.landed.is_none() {
            if !self.flown || !floor {
                return;
            }
            self.landed = Some(t);
            self.up = up;
        }
        if up < 0.0 {
            self.sank = true;
        } else if self.sank && self.flattest.is_none() {
            self.flattest = Some(t);
        }
    }
    /// steps from the landing to the flattest moment
    fn between(&self) -> Option<usize> {
        self.landed.zip(self.flattest).map(|(l, f)| f - l)
    }
}

/// the level signs of a start's hops, the same as in the single hops
fn hop_signs(seed: u64) -> [f64; 2] {
    let mut draw = Draw(seed ^ 0x5EED_0F70_C400);
    [draw.signed().signum(), draw.signed().signum()]
}
const HOP_UP: f64 = 2.4;

/// five hops in a row the same way: the next one after 15 slow steps on the floor, or (`flat`) at the
/// flattest moment
fn five(fluid: &mut Fluid, rest: &State, seed: u64, flat: bool) {
    let arm = if flat { "F" } else { "W" };
    let signs = hop_signs(seed);
    // the first hop is compared with the single hop of the same start
    let mut run = Run::new(fluid, rest, if seed <= 10 { usize::MAX } else { 120 });
    let (began, low) = (run.middle, run.middle[1]);
    for n in 1..=5 {
        let from = run.middle;
        let first = run.rows.len();
        hop(fluid, signs, HOP_UP);
        let (mut highest, mut seen) = (0.0_f64, Moments::default());
        let (mut row, mut short, mut waited) = (0, 0, None::<usize>);
        // the height of the highest particle from the landing on
        let mut tops = Vec::new();
        for t in 0..5 * RATE {
            run.step(fluid, None);
            highest = highest.max(run.middle[1]);
            seen.see(t, run.floor, run.speed);
            if seen.landed.is_some() {
                tops.push(ends(&fluid.positions)[1]);
            }
            if seen.landed.is_some() && run.slow() {
                row += 1;
            } else {
                if row < 15 {
                    short = short.max(row);
                }
                row = 0;
            }
            if row == 15 && waited.is_none() {
                waited = Some(t);
            }
            if n < 5 && if flat { seen.flattest } else { waited }.is_some() {
                break;
            }
        }
        let now = run.middle;
        let top_at = |t: Option<usize>| {
            seen.landed
                .zip(t)
                .and_then(|(l, t)| tops.get(t - l))
                .map_or(f64::NAN, |y| y * 100.0)
        };
        let least = tops.iter().take(15).copied().fold(f64::MAX, f64::min) * 100.0;
        println!(
            "FIVE {arm} {seed:03} hop {n} first_step {first} lift_m {:.4} way_m {:.4} landed {:?} \
             up_then {:.3} between {:?} false_row {} top_then_cm {:.2} top_least_cm {least:.2} rest {waited:?} steps {} \
             short_spell {short}",
            highest - low,
            level(now, from),
            seen.landed,
            seen.up,
            seen.between(),
            seen.slow,
            top_at(seen.flattest),
            run.rows.len() - first,
        );
    }
    let way = level(run.middle, began);
    let name = format!("five-{arm}-{seed:03}");
    println!(
        "RUN five-{arm} {seed:03} way_m {way:.4} {}",
        run.end(&name, seed <= 10)
    );
}

/// a poke on a level line: through the particle farthest from the middle in a drawn level direction
/// and at right angles to that direction, or (`through`) along it through the middle and so out over
/// the edge
fn edge_poke(fluid: &mut Fluid, seed: u64, through: bool) -> usize {
    let mut draw = Draw(seed ^ 0x0ED6_E0F0_B0D7);
    let [x, z] = draw.direction::<2>();
    let side = draw.signed().signum();
    let m = mean(&fluid.positions);
    let along = |p: &Vec3Fix| {
        let p = f64s(*p);
        (p[0] - m[0]) * x + (p[2] - m[2]) * z
    };
    let far = fluid
        .positions
        .iter()
        .max_by(|a, b| along(a).total_cmp(&along(b)))
        .expect("particles");
    let (at, d) = if through {
        (m, [x, 0.0, z])
    } else {
        (f64s(*far), [-z * side, 0.0, x * side])
    };
    let hit = poke(fluid, at, d);
    assert!(hit > 0, "the poke meets nothing");
    hit
}

/// a poke at the top of a hop, at its landing step, at its flattest moment, or on the resting body
fn poked_edge(fluid: &mut Fluid, rest: &State, seed: u64, when: char, through: bool) {
    let name = format!("edge-{when}{}-{seed:03}", if through { "m" } else { "e" });
    let mut run = Run::new(fluid, rest, if seed <= 10 { usize::MAX } else { 60 });
    let (mut at, mut seen) = (0, Moments::default());
    if when == 'S' {
        for _ in 0..RATE {
            run.step(fluid, None);
        }
        assert!(run.shares == [0.0; 2], "damping at rest: {:?}", run.shares);
    } else {
        hop(fluid, hop_signs(seed), HOP_UP);
        loop {
            run.step(fluid, None);
            seen.see(at, run.floor, run.speed);
            at += 1;
            let now = match when {
                'T' => run.speed[1] <= 0.0,
                'L' => seen.landed.is_some(),
                _ => seen.flattest.is_some(),
            };
            if now {
                break;
            }
            assert!(at < 2 * RATE, "the moment {when} did not come");
        }
    }
    let (middle, top) = (run.middle[1] * 100.0, ends(&fluid.positions)[1] * 100.0);
    let hit = edge_poke(fluid, seed, through);
    run.shares = [0.0; 2];
    let still = run.leave(fluid);
    let shares = run.shares;
    println!(
        "RUN {} {seed:03} at {at} between {:?} false_row {} up_then {:.3} middle_cm {middle:.2} top_cm {top:.2} \
         hit {hit} rest {still:?} shares {shares:?} {}",
        &name[..name.len() - 4],
        seen.between(),
        seen.slow,
        seen.up,
        run.end(&name, seed <= 10)
    );
}

/// what a hold gave: the turning points of the middle's height and the changes of the pull
fn held_line(rows: &[[f64; ROW]], from: usize, to: usize) -> String {
    let y: Vec<f64> = rows[..to].iter().map(|r| r[6]).collect();
    let mut turns: Vec<(usize, f64)> = Vec::new();
    for t in 1..to.saturating_sub(1) {
        if (y[t] - y[t - 1]) * (y[t + 1] - y[t]) < 0.0 {
            turns.push((t, (y[t] * 1e4).round() / 1e4));
        }
    }
    let window = &y[from..to];
    let swing = |steps: usize| {
        let y = &y[to - steps..to];
        let (low, high) = y
            .iter()
            .fold((f64::MAX, f64::MIN), |a, &y| (a.0.min(y), a.1.max(y)));
        (high - low) * 100.0
    };
    // the change of the pull at step t, up and level
    let change = |t: usize, k: usize| rows[t][2 + k] - rows[t - 1][2 + k];
    let (mut whole, mut late, mut back) = ([0.0_f64; 2], [0.0_f64; 2], [0; 2]);
    for t in 1..to {
        for k in 0..3 {
            let which = usize::from(k != 1);
            let c = change(t, k);
            whole[which] = whole[which].max(c.abs());
            if t >= from {
                late[which] = late[which].max(c.abs());
                if t > from {
                    let before = change(t - 1, k);
                    back[which] +=
                        usize::from(c * before < 0.0 && c.abs() > 0.15 && before.abs() > 0.15);
                }
            }
        }
    }
    // the steps the damping's share takes between 0.1 and 0.9, and how often it turns round by more than 0.1
    let s: Vec<f64> = rows[..to].iter().map(|r| r[1]).collect();
    let (mut fades, mut side, mut left) = (Vec::new(), None::<bool>, 0);
    for (t, &s) in s.iter().enumerate() {
        let now = if s >= 0.9 {
            Some(true)
        } else if s <= 0.1 {
            Some(false)
        } else {
            None
        };
        if let Some(now) = now {
            if side.is_some_and(|side| side != now) {
                fades.push(if now { 1 } else { -1 } * (t - left) as i64);
            }
            (side, left) = (Some(now), t);
        }
    }
    let (mut around, mut up, mut end) = (0, None::<bool>, s[0]);
    for &s in &s {
        match up {
            Some(true) if s > end => end = s,
            Some(false) if s < end => end = s,
            _ if (s - end).abs() > 0.1 => {
                around += usize::from(up.is_some());
                up = Some(s > end);
                end = s;
            }
            _ => {}
        }
    }
    let on = rows[from..to].iter().filter(|r| r[11] == 1.0).count();
    let share = |f: fn(f64, f64) -> f64, begin: f64| s[from..to].iter().copied().fold(begin, f);
    format!(
        "swing_cm {:.2} last_1.0_s_cm {:.2} last_0.5_s_cm {:.2} mean_cm {:.2} turns {turns:?} change_up {:.3} change_level {:.3} back_up {} \
         back_level {} whole_up {:.3} whole_level {:.3} on_floor {on} of {} s_least {:.3} s_most {:.3} \
         s_whole {:.3} fades {fades:?} s_turns {around} highest_cm {:.2}",
        swing(to - from),
        swing(RATE),
        swing(RATE / 2),
        window.iter().sum::<f64>() / window.len() as f64 * 100.0,
        late[0],
        late[1],
        back[0],
        back[1],
        whole[0],
        whole[1],
        to - from,
        share(f64::min, f64::MAX),
        share(f64::max, 0.0),
        s.iter().copied().fold(0.0, f64::max),
        y.iter().copied().fold(0.0, f64::max) * 100.0,
    )
}

/// the pull at full strength from the landing step of a hop on, or (`flat`) from its flattest
/// moment, towards a goal `up` above the floor
fn landing_pull(
    fluid: &mut Fluid,
    rest: &State,
    seed: u64,
    (band, heights): (&str, [f64; 2]),
    flat: bool,
    up: f64,
) {
    let arm = format!(
        "{}-{band}{}",
        if flat { "flat" } else { "land" },
        if up < 0.7 {
            format!("-{:.0}", up * 100.0)
        } else {
            String::new()
        }
    );
    let name = format!("{arm}-{seed:03}");
    let mut run = Run::new(fluid, rest, if seed <= 3 { usize::MAX } else { 60 });
    run.watch.band = Some(heights);
    hop(fluid, hop_signs(seed), HOP_UP);
    let mut seen = Moments::default();
    loop {
        run.step(fluid, None);
        seen.see(run.rows.len() - 1, run.floor, run.speed);
        if if flat { seen.flattest } else { seen.landed }.is_some() {
            break;
        }
        assert!(
            run.rows.len() < 2 * RATE,
            "the moment of the pull did not come"
        );
    }
    let at = run.rows.len();
    let mut draw = Draw(seed ^ 0x9A11_0F0D_2B17);
    // the first touch comes near the top, the middle still about 0.29 m up: 0.70 m asks for 18 m/s2
    // upward there, over the cap of 15; 0.60 m for 14 to 15
    let m = run.middle;
    let goal = [
        m[0] + 0.6 * draw.signed().signum(),
        up,
        m[2] + 0.6 * draw.signed().signum(),
    ];
    for _ in 0..2 * RATE {
        run.step(fluid, Some(goal));
    }
    let first = run.rows[at];
    assert!(
        up < 0.7 || first[2..5].iter().all(|a| a.abs() == 15.0),
        "the pull does not begin at full strength: {first:?}"
    );
    let line = held_line(&run.rows[at..], RATE / 2, 2 * RATE);
    let still = run.leave(fluid);
    println!(
        "RUN {arm} {seed:03} at {at} between {:?} false_row {} up_then {:.3} goal_m {up} first_up {:.2} \
         middle_cm {:.2} {line} rest {still:?} {}",
        seen.between(),
        seen.slow,
        seen.up,
        first[3],
        m[1] * 100.0,
        run.end(&name, true)
    );
}

/// a body held by the hand and let go; the goal's height `up` counts from the floor. Gives the highest
/// middle (m)
fn held(
    fluid: &mut Fluid,
    rest: &State,
    seed: u64,
    which: char,
    band: Option<(&str, [f64; 2])>,
    up: f64,
) -> f64 {
    let tag = format!("held-{which}{}", band.map_or("0", |b| b.0));
    let name = format!("{tag}-{seed:03}");
    let mut run = Run::new(fluid, rest, if seed <= 3 { usize::MAX } else { 60 });
    run.watch.band = band.map(|b| b.1);
    run.watch.part = band.map_or(0.0, |b| part(b.0));
    let mut draw = Draw(seed ^ 0x4E1D_0A17_66C3);
    let [x, z] = draw.direction::<2>();
    let signs = [draw.signed().signum(), draw.signed().signum()];
    let m = run.middle;
    let lift = ((up - m[1]) / 0.1 * RATE as f64).ceil() as usize;
    // 0.4 m along both axes at 1 m/s
    let back = (0.32_f64.sqrt() * RATE as f64).ceil() as usize;
    let steps = match which {
        'd' => lift + 2 * RATE,
        'e' => 3 * RATE,
        'f' => 3 * RATE / 2 + back + RATE,
        _ => 2 * RATE,
    };
    let goal = |t: usize| match which {
        'b' if t >= steps - RATE / 10 => [m[0] + 0.4 * x, up, m[2] + 0.4 * z],
        'd' => [m[0], (m[1] + 0.1 * (t + 1) as f64 * DT).min(up), m[2]],
        'e' => [m[0], 0.4, m[2]],
        'f' => {
            let away = if t < 3 * RATE / 2 {
                1.0
            } else {
                (1.0 - (t + 1 - 3 * RATE / 2) as f64 * DT / 0.32_f64.sqrt()).max(0.0)
            };
            [
                m[0] + 0.4 * signs[0] * away,
                m[1],
                m[2] + 0.4 * signs[1] * away,
            ]
        }
        _ => [m[0], up, m[2]],
    };
    for t in 0..steps {
        run.step(fluid, Some(goal(t)));
    }
    // the swing before the jump at the end, if there is one
    let to = if which == 'b' {
        steps - RATE / 10
    } else {
        steps
    };
    let line = held_line(&run.rows, to - 3 * RATE / 2, to);
    let hold = run.shares;
    let still = run.leave(fluid);
    let top = run.rows.iter().map(|r| r[6]).fold(f64::MIN, f64::max);
    println!(
        "RUN {tag} {seed:03} hold {steps} {line} would {hold:?} rest {still:?} {}",
        run.end(&name, true)
    );
    top
}

/// the largest level width between two particles, the farthest one from the middle and the farthest
/// one from `place`, each with the first step at which it is reached; level distances alone
fn spread(pictures: &[Vec<[f32; 3]>], place: [f64; 2]) -> [(f64, usize); 3] {
    let mut most = [(f64::MIN, 0); 3];
    let far = |a: [f64; 2], b: [f64; 2]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
    for (step, picture) in pictures.iter().enumerate() {
        let at: Vec<[f64; 2]> = picture
            .iter()
            .map(|p| [f64::from(p[0]), f64::from(p[2])])
            .collect();
        let sum = at.iter().fold([0.0; 2], |s, p| [s[0] + p[0], s[1] + p[1]]);
        let middle = sum.map(|s| s / at.len() as f64);
        let mut now = [0.0_f64; 3];
        for (i, &a) in at.iter().enumerate() {
            for &b in &at[..i] {
                now[0] = now[0].max(far(a, b));
            }
            now[1] = now[1].max(far(a, middle));
            now[2] = now[2].max(far(a, place));
        }
        for (most, now) in most.iter_mut().zip(now) {
            if now > most.0 {
                *most = (now, step);
            }
        }
    }
    most
}
fn known_spread() {
    // three particles, the heights without meaning; then the first one 3 further out along x
    let one = vec![[0.0, 9.0, 0.0], [3.0, 0.0, 0.0], [0.0, -5.0, 4.0_f32]];
    let mut two = one.clone();
    two[1][0] = 6.0;
    let got = spread(&[one.clone(), two, one], [0.0, -2.0]);
    // widths 5 and sqrt(52); middles (1, 4/3) and (2, 4/3), farthest sqrt(4 + 16/9) and
    // sqrt(16 + 16/9); from (0, -2): 6 to the third one and sqrt(40) to the second
    let wanted = [52.0_f64.sqrt(), (160.0_f64 / 9.0).sqrt(), 40.0_f64.sqrt()];
    println!("SPREAD {got:?} wanted {wanted:?} at step 1");
    // a path of 10 from (1, 2) along (0.6, 0.8): 13 along and 4 beside; 2 behind and 1 beside
    let seen = [vec![[12.0, 7.0, 10.0_f32]], vec![[0.6, 0.0, -0.2]]];
    let past = outside(&seen, [1.0, 2.0], [0.6, 0.8], 10.0);
    println!("OUTSIDE {past:?}");
    for (past, wanted) in past.iter().zip([3.0, 2.0, 4.0]) {
        assert!((past - wanted).abs() < 1e-6, "{past} outside, not {wanted}");
    }
    assert!(
        got.iter()
            .zip(wanted)
            .all(|(g, w)| (g.0 - w).abs() < 1e-12 && g.1 == 1),
        "not the level widths"
    );
}

/// the pull of arm a, but the hand lets go at the top: after the first step at which the middle,
/// having risen, no longer moves up. Compared with arm a in the same band up to there
fn let_go_at_the_top(
    fluid: &mut Fluid,
    rest: &State,
    seed: u64,
    (band, heights): (&str, [f64; 2]),
    up: f64,
) {
    let name = format!("held-g{band}-{seed:03}");
    let mut run = Run::new(fluid, rest, if seed <= 20 { usize::MAX } else { 60 });
    run.watch.band = Some(heights);
    let m = run.middle;
    let (mut rose, mut highest) = (false, (m[1], 0));
    loop {
        run.step(fluid, Some([m[0], up, m[2]]));
        if run.middle[1] > highest.0 {
            highest = (run.middle[1], run.rows.len() - 1);
        }
        if rose && run.speed[1] <= 0.0 {
            break;
        }
        rose |= run.speed[1] > 0.0;
        assert!(run.rows.len() < 2 * RATE, "the middle never stopped rising");
    }
    let (gone, from) = (run.rows.len(), run.middle);
    let still = run.leave(fluid);
    // the picture after the last step of the pull is the moment of the release, step 0
    let last = still.map_or(run.rows.len(), |t| gone + t + 1);
    let place = [from[0] * 100.0, from[2] * 100.0];
    let [width, middle, out] = spread(&run.seen[gone - 1..last], place);
    println!(
        "RUN held-g{band} {seed:03} goal_m {up} top_step {} top_cm {:.3} rest {still:?} width_cm {:.3} {} \
         from_middle_cm {:.3} {} from_release_cm {:.3} {} {}",
        highest.1,
        highest.0 * 100.0,
        width.0,
        width.1,
        middle.0,
        middle.1,
        out.0,
        out.1,
        run.end(&name, true)
    );
}

/// where the goal of a hand in time with the body stands after this step, `goal` being its height
/// before it. 'j': at once `up` while the middle does not sink and the floor (height 0) while it does.
/// Otherwise the hand of the page, 0.05 m a step at most: it wants the floor only while the body is
/// off it and sinks
fn swing_goal(kind: char, up: f64, goal: f64, (floor, sinks): (bool, bool)) -> f64 {
    let wanted = if sinks && (kind == 'j' || !floor) {
        0.0
    } else {
        up
    };
    if kind == 'j' {
        wanted
    } else {
        goal + (wanted - goal).clamp(-3.0 * DT, 3.0 * DT)
    }
}

/// a hand that pushes the body down: the course of the low case 'D' with 0.09 m and 1 m/s level. Its
/// goal stays where it stood in the step before the middle was first at 0.09 m or lower; the hand holds
/// on until 60 steps after the first touch on the way down
fn press(fluid: &mut Fluid, rest: &State, seed: u64, (soft, spared): (bool, bool)) {
    let arm = format!(
        "press-{}{}-A",
        if soft { "15" } else { "0" },
        if spared { "-free" } else { "" }
    );
    let name = format!("{arm}-{seed:03}");
    let mut run = Run::new(fluid, rest, usize::MAX);
    run.watch.band = Some(BANDS[0].1);
    run.watch.soft = soft.then_some(1.5);
    let mut draw = Draw(seed ^ 0x10_3FA5_71DE);
    let sign = draw.signed().signum();
    let dir = if draw.signed() < 0.0 {
        [sign, 0.0]
    } else {
        [0.0, sign]
    };
    let m = run.middle;
    let (begin, down) = (2 * RATE, 3 * RATE);
    let mut last = None;
    let touch = loop {
        let t = run.rows.len();
        let touch = run.landings.iter().copied().find(|&l| l >= down);
        if let Some(touch) = touch.filter(|&l| t == l + RATE + 1) {
            break touch;
        }
        assert!(t < 6 * RATE, "the body did not come down");
        if last.is_none() && t >= down && run.middle[1] <= 0.09 {
            last = Some(t);
        }
        let [way, y] = if t < begin {
            [0.0, 0.6]
        } else {
            low_goal('D', 0.09, 1.0, last.unwrap_or(t + 1) - begin)
        };
        // the touches of the way up do not count
        run.watch.no_press = if spared && t >= down { 19 } else { 0 };
        run.step(fluid, Some([m[0] + way * dir[0], y, m[2] + way * dir[1]]));
    };
    run.watch.no_press = 0;
    let still = run.leave(fluid);
    if soft {
        println!("SOFT {arm} {seed:03} {:?}", run.watch.soft_steps);
    }
    println!(
        "RUN {arm} {seed:03} goal_x {:?} goal_y {:?} goal_z {:?} dir_x {:?} dir_z {:?} touch {touch} \
         stopped {last:?} rest {still:?} {}",
        m[0],
        m[1],
        m[2],
        dir[0],
        dir[1],
        run.end(&name, true)
    );
}

/// the settled body left alone for 20 s: its shape at the beginning, the largest speeds of a particle and
/// of the middle in the first 10 s, the turn about the upright through the middle, and the most pieces
fn quiet(fluid: &mut Fluid, rest: &State, seed: u64) {
    let mut watch = Watch::new(20);
    set(fluid, rest, &mut watch);
    let middle = mean(&fluid.positions);
    let [low, top] = ends(&fluid.positions);
    let mut wide: Vec<f64> = fluid
        .positions
        .iter()
        .map(|p| level(f64s(*p), middle))
        .collect();
    wide.sort_by(f64::total_cmp);
    let (mut fast, mut drift, mut pieces) = (0.0_f64, 0.0_f64, Pieces::default());
    // the turn in each 5 s (degrees)
    let mut turned = [0.0; 4];
    for t in 0..20 * RATE {
        step(fluid, None, &mut watch);
        turned[t / (5 * RATE)] += (turning(fluid)[1] * DT).to_degrees();
        pieces.add(&fluid.positions, 0);
        if t < 10 * RATE {
            for v in &fluid.velocities {
                fast = fast.max(f64s(*v).iter().map(|c| c * c).sum::<f64>().sqrt());
            }
            let u = mean(&fluid.velocities);
            drift = drift.max((u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt());
        }
    }
    println!(
        "QUIET {seed:03} middle_cm {:.2} top_cm {:.2} lowest_cm {:.4} half_width_cm {:.2} fastest_m_per_s {fast:.4} \
         middle_m_per_s {drift:.5} turned_deg_each_5_s {turned:.2?} most_pieces {} torn_steps {}",
        middle[1] * 100.0,
        top * 100.0,
        low * 100.0,
        wide[237] * 100.0,
        pieces.most,
        pieces.torn.len()
    );
}

/// a hand in time with the body, see [`swing_goal`]; 'n' never pulls down off the floor, '5' and '8'
/// land softly, at 1.5 and 1.8 m/s. After 10 s it goes on
/// until the next turn off the floor: the first step that begins with the middle no longer
/// moving up while the step before began with it rising has no pull any more. Without a turn in 3 s
/// it lets go there. With `roof` under the limit of the height, without it the control
fn pump(
    fluid: &mut Fluid,
    rest: &State,
    seed: u64,
    (band, heights): (&str, [f64; 2]),
    up: f64,
    (kind, roof): (char, Option<f64>),
) {
    let word = match (kind, roof) {
        ('j', _) => "jump",
        ('n', _) => "nodown",
        ('5', _) => "soft-v15",
        ('8', _) => "soft-v18",
        ('6', _) => "soft-v15-free",
        ('4', _) => "pump-free",
        (_, None) => "free",
        _ => "pump",
    };
    let arm = format!("{word}-{band}");
    let name = format!("{arm}-{seed:03}");
    // the lowest particle of a soft landing is worked out again from the pictures
    let all = seed == 1 || matches!(kind, '5' | '6' | '8') || SETTING.get().is_some();
    let mut run = Run::new(fluid, rest, if all { usize::MAX } else { 60 });
    (run.watch.band, run.watch.roof) = (Some(heights), roof);
    run.watch.part = part(band);
    run.watch.no_down = kind == 'n';
    // in the 19 steps after every touch the hand does not pull down
    run.watch.no_press = if matches!(kind, '4' | '6') { 19 } else { 0 };
    run.watch.soft = match kind {
        '5' | '6' => Some(1.5),
        '8' => Some(1.8),
        _ => None,
    };
    let m = run.middle;
    let mut goal = 0.0;
    let turned = loop {
        // the first pull is upward, whatever the sign of the last bit of speed at rest
        let sinks = !run.rows.is_empty() && run.speed[1] < 0.0;
        let before = run.speed[1];
        goal = swing_goal(kind, up, goal, (run.floor, sinks));
        run.step(fluid, Some([m[0], goal, m[2]]));
        let long = run.rows.len();
        if long >= 10 * RATE && before > 0.0 && run.speed[1] <= 0.0 && !run.floor {
            break true;
        }
        if long == 13 * RATE {
            break false;
        }
    };
    let faded = run.watch.faded;
    run.watch.no_press = 0;
    let still = run.leave(fluid);
    if run.watch.soft.is_some() {
        println!("SOFT {arm} {seed:03} {:?}", run.watch.soft_steps);
    }
    println!(
        "RUN {arm} {seed:03} goal_m {up} roof_m {} goal_x {:?} goal_z {:?} turned {turned} faded {} first_faded {:?} \
         rest {still:?} {}",
        roof.unwrap_or(0.0),
        m[0],
        m[2],
        faded.0,
        faded.1,
        run.end(&name, true)
    );
}

/// the highest middle of every arm a of a list "swing": its band and the height (m)
static TOPS: Mutex<Vec<(&str, f64)>> = Mutex::new(Vec::new());
/// arms a that are over, ended early or not
static OVER: AtomicUsize = AtomicUsize::new(0);

/// the arms of the small trial with the page's hand, each limit of the height taken from the arms a
/// of the same damping
fn swings(fluid: &mut Fluid, rest: &State, seed: u64, up: f64, together: bool) {
    let highest = |(name, _): (&str, [f64; 2])| {
        let tops = TOPS.lock().expect("no thread ended in it");
        let of: Vec<f64> = tops.iter().filter(|t| t.0 == name).map(|t| t.1).collect();
        assert!(!of.is_empty(), "no arm a with this damping");
        Some(of.into_iter().fold(f64::MIN, f64::max) - 0.004)
    };
    let (own, all) = (BANDS[0], EVERYWHERE);
    if together {
        for (band, kind) in [(all, '5'), (own, '6'), (own, '4'), (own, '5')] {
            pump(fluid, rest, seed, band, up, (kind, highest(band)));
        }
        return;
    }
    for (band, hand) in [
        (own, ('p', highest(own))),
        (all, ('p', highest(all))),
        (own, ('n', highest(own))),
        (own, ('p', None)),
        (all, ('p', None)),
        (own, ('j', highest(own))),
    ] {
        pump(fluid, rest, seed, band, up, hand);
    }
    if up == 0.6 {
        for kind in ['5', '8'] {
            pump(fluid, rest, seed, own, up, (kind, highest(own)));
        }
    }
}

/// a body that is slowed by `most` (m/s^2) along its level speed for 60 steps, and by nothing after
/// it. Every particle begins with the level speed `v` in a direction drawn per start: 'F' on the
/// floor; 'A' lifted until its middle is at 0.30 m; 'L' lifted as well, slowed from the step after the
/// first one that ends on the floor
fn brake(fluid: &mut Fluid, rest: &State, seed: u64, (kind, v, most): (char, i64, f64)) {
    let word = match kind {
        'F' => "floor",
        'A' => "air",
        _ => "land",
    };
    let arm = format!(
        "{}-{word}-v{v}",
        if most == 15.0 { "brake" } else { "weak" }
    );
    let name = format!("{arm}-{seed:03}");
    let [x, z] = Draw(seed ^ 0xB2A6_E000_15A5).direction::<2>();
    let mut from = rest.clone();
    from.whole = false;
    from.speeds.fill(fix([x * v as f64, 0.0, z * v as f64]));
    if kind != 'F' {
        let up = Fix128::from_ratio(3, 10) - fix(mean(&rest.places)).y;
        for p in &mut from.places {
            p.y = p.y + up;
        }
        from.load = Fix128::ZERO;
    }
    let first = if seed <= 10 { usize::MAX } else { 0 };
    let mut run = Run::new(fluid, &from, first);
    while kind == 'L' && !run.floor {
        run.step(fluid, None);
        assert!(run.rows.len() < RATE, "the body never came down");
    }
    let (at, m, u) = (run.rows.len(), run.middle, run.speed);
    let v0 = u[0].hypot(u[2]);
    let dir = [u[0] / v0, u[2] / v0];
    run.watch.brake = Some(most);
    for _ in 0..RATE {
        run.step(fluid, None);
    }
    run.watch.brake = None;
    let along = |r: &[f64; ROW]| (r[5] - m[0]) * dir[0] + (r[7] - m[2]) * dir[1];
    let way = run.rows[at..].iter().map(along).fold(f64::MIN, f64::max);
    let back = run.rows[at..]
        .iter()
        .map(|r| r[8] * dir[0] + r[10] * dir[1])
        .fold(f64::MAX, f64::min);
    let end = run.rows.len();
    let still = run.leave(fluid);
    let last = still.map_or(run.rows.len(), |t| end + t + 1);
    let after = along(&run.rows[last - 1]) - along(&run.rows[end - 1]);
    let ahead = tail(&run.seen[at..end], dir.map(|c| -c), false).0;
    println!(
        "RUN {arm} {seed:03} at {at} most {most} from_x {:?} from_z {:?} speed_x {:?} speed_z {:?} middle_cm {:.3} \
         v0_m_per_s {v0:.5} way_cm {:.4} allowed_cm {:.4} least_m_per_s {back:.5} after_cm {:.4} \
         ahead_cm {:.2} {} rest {still:?} {}",
        m[0],
        m[2],
        u[0],
        u[2],
        m[1] * 100.0,
        way * 100.0,
        v0 * v0 / 30.0 * 100.0,
        after * 100.0,
        ahead.0,
        ahead.1 + at,
        run.end(&name, true)
    );
}

/// the pull with the body on the floor, or under it; [`drag_goal`] says where the goal is. Its level
/// way runs along a diagonal between the axes, so that the cap acts on both. Let go after `steps`,
/// or (`steps` = 0) at the first turn of the middle off the floor after 1 s of pressing
fn drag(
    fluid: &mut Fluid,
    rest: &State,
    seed: u64,
    (band, heights): (&str, [f64; 2]),
    (kind, high, steps): (char, f64, usize),
    (flat, pictures): (bool, bool),
) {
    let arm = match kind {
        'U' => format!("under-t{:02}-{band}", steps * 10 / RATE),
        'P' => format!("press-{band}"),
        'L' => format!("lift-{band}"),
        _ => format!(
            "drag-{kind}-h{:03.0}-t{:02}-{band}",
            high * 1000.0,
            steps * 10 / RATE
        ),
    };
    let name = format!("{arm}-{seed:03}");
    let mut run = Run::new(fluid, rest, if pictures { usize::MAX } else { 0 });
    (run.watch.band, run.watch.flat) = (Some(heights), flat);
    let mut draw = Draw(seed ^ 0x64D2_A6D2_A611);
    let dir = [draw.signed(), draw.signed()].map(|c| c.signum() * 0.5_f64.sqrt());
    let m = run.middle;
    let steps = steps + if kind == 'U' { down(m[1]) } else { 0 };
    let (mut fastest, mut end) = (0.0_f64, 0.0_f64);
    let mut turned;
    loop {
        let [way, y] = drag_goal(kind, high, m[1], run.rows.len() + 1);
        end = end.max(way);
        let before = run.speed[1];
        run.step(fluid, Some([m[0] + way * dir[0], y, m[2] + way * dir[1]]));
        fastest = fastest.max(run.speed[0].hypot(run.speed[2]));
        let long = run.rows.len();
        turned = kind == 'L' && long > RATE && before > 0.0 && run.speed[1] <= 0.0 && !run.floor;
        if turned || long == if kind == 'L' { 4 * RATE } else { steps } {
            break;
        }
    }
    let (gone, from, hold) = (run.rows.len(), run.middle, run.shares);
    let still = run.leave(fluid);
    let last = still.map_or(run.rows.len(), |t| gone + t + 1);
    let place = [from[0] * 100.0, from[2] * 100.0];
    let [width, _, out] = spread(&run.seen[gone - 1..last], place);
    let whole = spread(&run.seen[..last], place)[1];
    let begin = [m[0], m[2]].map(|c| c * 100.0);
    let past = outside(&run.seen[..last], begin, dir, end * 100.0);
    // under the pull, and from the letting go to rest
    let (under, after) = (&run.seen[..gone], &run.seen[gone..last]);
    let tails = [under, after].map(|seen| tail(seen, dir, kind == 'R'));
    let thins = [under, after].map(|seen| shape(seen).0);
    let rows = &run.rows[..last];
    let height = |rows: &[[f64; ROW]]| rows.iter().map(|r| r[6]).fold(f64::MIN, f64::max) * 100.0;
    let off = |rows: &[[f64; ROW]]| rows.iter().filter(|r| r[11] == 0.0).count();
    let to = rows[last - 1];
    println!(
        "RUN {arm} {seed:03} goal_x {:?} goal_y {:?} goal_z {:?} dir_x {:?} dir_z {:?} flat {flat} turned {turned} would {hold:?} \
         fastest_m_per_s {fastest:.3} before_cm {:.2} after_cm {:.2} highest_pull_cm {:.2} highest_after_cm {:.2} \
         off_floor_pull {} off_floor_after {} end_z_cm {:.4} rest {still:?} width_cm {:.3} {} from_release_cm {:.3} {} \
         from_middle_cm {:.3} {} path_cm {:.1} beyond_cm {:.2} behind_cm {:.2} beside_cm {:.2} \
         tail_pull_cm {:.2} {} far_behind_pull {} {} tail_after_cm {:.2} {} far_behind_after {} {} \
         thin_pull {} {} thin_after {} {} {}",
        m[0],
        m[1],
        m[2],
        dir[0],
        dir[1],
        level(from, m) * 100.0,
        level([to[5], to[6], to[7]], from) * 100.0,
        height(&rows[..gone]),
        height(&rows[gone..]),
        off(&rows[..gone]),
        off(&rows[gone..]),
        run.rows[run.rows.len() - 1][0] * 100.0,
        width.0,
        width.1,
        out.0,
        out.1,
        whole.0,
        whole.1,
        end * 100.0,
        past[0],
        past[1],
        past[2],
        tails[0].0 .0,
        tails[0].0 .1,
        tails[0].1 .0,
        tails[0].1 .1,
        tails[1].0 .0,
        tails[1].0 .1 + gone,
        tails[1].1 .0,
        tails[1].1 .1 + gone,
        thins[0].0,
        thins[0].1,
        thins[1].0,
        thins[1].1 + gone,
        run.end(&name, true)
    );
}
/// the goal goes 1 m along the x axis at 3 m/s and stands there for 5 s; never let go. `flat`: with
/// the whole level damping on the floor too
fn still(
    fluid: &mut Fluid,
    rest: &State,
    seed: u64,
    (band, heights): (&str, [f64; 2]),
    (high, flat): (f64, bool),
) {
    let which = if flat { 'f' } else { 'n' };
    let arm = format!("still-{which}-h{:03.0}-{band}", high * 1000.0);
    let name = format!("{arm}-{seed:03}");
    let mut run = Run::new(fluid, rest, usize::MAX);
    (run.watch.band, run.watch.flat) = (Some(heights), flat);
    let m = run.middle;
    for k in 1..=RATE / 3 + 5 * RATE {
        let [way, y] = drag_goal('W', high, m[1], k);
        run.step(fluid, Some([m[0] + way, y, m[2]]));
    }
    println!(
        "RUN {arm} {seed:03} goal_x {:?} goal_y {:?} goal_z {:?} dir_x 1.0 dir_z 0.0 flat {flat} {}",
        m[0],
        m[1],
        m[2],
        run.end(&name, true)
    );
}
/// the goal of [`low`] in its step `k`, counted from 1 when it begins to move: how far along the level
/// way, and its height (m). 'L' goes level at `high`; 'D' goes level at 0.60 m for 1 s and then down
/// to the floor as well, with 3 m/s in all, while its level part goes on
fn low_goal(kind: char, high: f64, v: f64, k: usize) -> [f64; 2] {
    let way = v * k as f64 * DT;
    if kind == 'L' {
        return [way, high];
    }
    let down = (9.0 - v * v).sqrt() * k.saturating_sub(RATE) as f64 * DT;
    [way, (0.6 - down).max(0.0)]
}
/// all cases of [`low`]: kind, height (m) of the goal ('L') or of the middle at the letting go ('D'),
/// level speed of the goal (m/s)
fn low_cases() -> Vec<(char, f64, f64)> {
    let mut cases = Vec::new();
    for (kind, heights, speeds) in [
        ('L', [0.26, 0.32, 0.37], [1.0, 2.0, 3.0]),
        ('D', [0.09, 0.15, 0.20], [1.0, 2.0, 2.6]),
    ] {
        for high in heights {
            cases.extend(speeds.map(|v| (kind, high, v)));
        }
    }
    cases
}
/// time (s) in which a middle at the height `m` with the upward speed `u` falls to 0.085 m
fn fall_time(m: f64, u: f64) -> f64 {
    (u + (u * u + 2.0 * G * (m - 0.085).max(0.0)).sqrt()) / G
}
/// a body let go low and fast, and no pull after it: 2 s under the hand at one place, then 'L' level
/// for 1 s, 'D' until the middle is at or under `high` in the state before a step (at the latest 2 s
/// after the goal began to go down), always along one world axis
fn low(
    fluid: &mut Fluid,
    rest: &State,
    seed: u64,
    (band, heights): (&str, [f64; 2]),
    (kind, high, v): (char, f64, f64),
) {
    let arm = format!(
        "low-{kind}-h{:03.0}-v{:02.0}-{band}",
        high * 1000.0,
        v * 10.0
    );
    let name = format!("{arm}-{seed:03}");
    let mut run = Run::new(fluid, rest, if seed <= 3 { usize::MAX } else { 0 });
    (run.watch.band, run.watch.flat) = (Some(heights), true);
    let mut draw = Draw(seed ^ 0x10_3FA5_71DE);
    let sign = draw.signed().signum();
    let dir = if draw.signed() < 0.0 {
        [sign, 0.0]
    } else {
        [0.0, sign]
    };
    let m = run.middle;
    let begin = 2 * RATE;
    let reached = loop {
        let t = run.rows.len();
        if kind == 'D' && t >= begin + RATE && run.middle[1] <= high {
            break true;
        }
        if t == begin + if kind == 'L' { RATE } else { 3 * RATE } {
            break kind == 'L';
        }
        let up = if kind == 'L' { high } else { 0.6 };
        let [way, y] = if t < begin {
            [0.0, up]
        } else {
            low_goal(kind, high, v, t + 1 - begin)
        };
        run.step(fluid, Some([m[0] + way * dir[0], y, m[2] + way * dir[1]]));
    };
    let (gone, from, u, on_floor) = (run.rows.len(), run.middle, run.speed, run.floor);
    let v0 = u[0].hypot(u[2]);
    let still = run.leave(fluid);
    let last = still.map_or(run.rows.len(), |t| gone + t + 1);
    // the level way along the direction the middle had when it was let go
    let along = |r: &[f64; ROW]| ((r[5] - from[0]) * u[0] + (r[7] - from[2]) * u[2]) / v0;
    let after = &run.rows[gone..last];
    let far = after.iter().map(along).fold(0.0, f64::max);
    let end = along(&run.rows[last - 1]);
    let fall = fall_time(from[1], u[1]);
    println!(
        "RUN {arm} {seed:03} goal_x {:?} goal_y {:?} goal_z {:?} dir_x {:?} dir_z {:?} reached {reached} \
         on_floor {on_floor} asked_m_per_s {v} v0_m_per_s {v0:.4} up_m_per_s {:.4} fall_s {fall:.5} \
         way_cm {:.3} largest_way_cm {:.3} slide_s {:.5} rest {still:?} {}",
        m[0],
        m[1],
        m[2],
        dir[0],
        dir[1],
        u[1],
        end * 100.0,
        far * 100.0,
        (far - v0 * fall) / v0,
        run.end(&name, true)
    );
}
/// all cases of [`drag`]: kind, height of the goal (m), steps
fn drag_cases() -> Vec<(char, f64, usize)> {
    let mut cases = Vec::new();
    for kind in ['J', 'S'] {
        for high in [0.0, 0.085, 0.17] {
            cases.extend([18, 36, 60].map(|steps| (kind, high, steps)));
        }
    }
    cases.push(('R', 0.085, 90));
    cases.extend([18, 36, 60].map(|steps| ('U', 0.0, steps)));
    cases.extend([('P', 0.0, 60), ('L', 0.0, 0)]);
    cases
}
/// the goal of [`drag`] in its step `k`, counted from 1: how far along the level way, and its height
/// (m), for a middle at rest at `from`. Everything but 'J' moves at 3 m/s: 'J' 1.5 m away at once,
/// 'S' away to 1.5 m, 'W' to 1.0 m, 'R' turning round every 18 steps, 'P' straight down to 1.5 m under the floor,
/// 'U' the same and then away as 'S', 'L' the same and after 1 s up to 0.60 m
fn drag_goal(kind: char, high: f64, from: f64, k: usize) -> [f64; 2] {
    let far = |k: usize| k as f64 * 3.0 * DT;
    let deep = (from - far(k)).max(-1.5);
    match kind {
        'J' => [1.5, high],
        'S' => [far(k).min(1.5), high],
        'W' => [far(k).min(1.0), high],
        'R' if k / 18 % 2 == 0 => [far(k % 18), high],
        'R' => [far(18 - k % 18), high],
        'U' => [far(k.saturating_sub(down(from))).min(1.5), deep],
        'L' if k > RATE => [0.0, (far(k - RATE) - 1.5).min(0.6)],
        _ => [0.0, deep],
    }
}
/// the steps a goal needs from the height `from` to 1.5 m under the floor
fn down(from: f64) -> usize {
    ((from + 1.5) / (3.0 * DT)).ceil() as usize
}
type Place = [f32; 3];
/// how far the rearmost particle is behind the middle along `dir` (cm), and how many are more than
/// 41.5 cm behind it, each with its first largest step; `both`: the same towards the other end
fn tail(pictures: &[Vec<Place>], dir: [f64; 2], both: bool) -> ((f64, usize), (usize, usize)) {
    let mut most = ((f64::MIN, 0), (0, 0));
    for (step, picture) in pictures.iter().enumerate() {
        let at = |p: &Place| f64::from(p[0]) * dir[0] + f64::from(p[2]) * dir[1];
        let middle = picture.iter().map(at).sum::<f64>() / picture.len() as f64;
        for way in [1.0, -1.0].into_iter().take(1 + usize::from(both)) {
            let behind = picture.iter().map(|p| (middle - at(p)) * way);
            let far = behind.clone().fold(f64::MIN, f64::max);
            if far > most.0 .0 {
                most.0 = (far, step);
            }
            let count = behind.filter(|&b| b > 41.5).count();
            if count > most.1 .0 {
                most.1 = (count, step);
            }
        }
    }
    most
}
/// the most particles with fewer than 4 others within 10.6 cm, the least distance of two particles
/// and the lowest particle (cm), each with its first step
fn shape(pictures: &[Vec<Place>]) -> ((usize, usize), (f64, usize), (f64, usize)) {
    let mut most = ((0, 0), (f64::MAX, 0), (f64::MAX, 0));
    for (step, picture) in pictures.iter().enumerate() {
        let mut near = vec![0; picture.len()];
        let mut least = f64::MAX;
        for (i, a) in picture.iter().enumerate() {
            for (j, b) in picture[..i].iter().enumerate() {
                let d = (0..3)
                    .map(|k| f64::from(a[k]) - f64::from(b[k]))
                    .map(|c| c * c)
                    .sum::<f64>();
                least = least.min(d);
                if d <= 10.6 * 10.6 {
                    near[i] += 1;
                    near[j] += 1;
                }
            }
        }
        let thin = near.iter().filter(|&&n| n < 4).count();
        let low = picture
            .iter()
            .map(|p| f64::from(p[1]))
            .fold(f64::MAX, f64::min);
        if thin > most.0 .0 {
            most.0 = (thin, step);
        }
        if least < most.1 .0 {
            most.1 = (least, step);
        }
        if low < most.2 .0 {
            most.2 = (low, step);
        }
    }
    most.1 .0 = most.1 .0.sqrt();
    most
}
/// the farthest that a particle comes beyond the end of a level path, behind its beginning and to
/// its side; the path is `long` from `from` on along `dir`
fn outside(pictures: &[Vec<[f32; 3]>], from: [f64; 2], dir: [f64; 2], long: f64) -> [f64; 3] {
    let mut most = [f64::MIN; 3];
    for p in pictures.iter().flatten() {
        let off = [f64::from(p[0]) - from[0], f64::from(p[2]) - from[1]];
        let along = off[0] * dir[0] + off[1] * dir[1];
        let side = (off[0] * dir[1] - off[1] * dir[0]).abs();
        for (most, now) in most.iter_mut().zip([along - long, -along, side]) {
            *most = most.max(now);
        }
    }
    most
}
/// where the crate leaves a particle that was put 1 cm inside the floor (m)
fn contact_height() -> f64 {
    let mut fluid = build(1.0, true);
    let at = fix([0.0, -0.01, 0.0]);
    let mut one = Fluid::new(vec![at], fluid.config.clone());
    one = one
        .with_sdf_body(level_floor(), fix([-0.5, -0.2, -0.5]), fix([0.5, 0.2, 0.5]))
        .expect("the field has no walls");
    one.fresh_grid = true;
    std::mem::swap(&mut one, &mut fluid);
    for _ in 0..RATE {
        fluid
            .step(Fix128::from_ratio(1, RATE as i64))
            .expect("the solid has no walls");
    }
    f64s(fluid.positions[0])[1]
}

/// what must hold before a run of the second list counts
fn known_values() {
    known_spread();
    let y = contact_height();
    let push = [0.0, 0.0325, 0.065, 0.0975, 0.1299, 0.1301].map(|off| {
        let mut one = Fluid::new(
            vec![fix([off, 0.0, 0.0])],
            FluidConfig {
                gravity: Vec3Fix::ZERO,
                ..FluidConfig::default()
            },
        );
        poke(&mut one, [0.0; 3], [0.0, 0.0, 1.0]);
        f64s(one.velocities[0])[2]
    });
    println!("POKE m_per_s at 0, 3.25, 6.5, 9.75, 12.99 and 13.01 cm from the line {push:.4?}");
    for (push, wanted) in push.iter().zip([2.6, 1.95, 1.3, 0.65, 0.002, 0.0]) {
        assert!(
            (push - wanted).abs() < 1e-9,
            "a push of {push}, not {wanted}"
        );
    }
    println!("CONTACT height_cm {:.4}", y * 100.0);
    // a step falls 2.1 mm into the floor, and the crate reads that depth as an f32: 1.2e-10 m
    assert!(y.abs() < 1.2e-10, "a touching particle rests at {y} m");
    for (name, [low, high]) in BANDS {
        let s = [0.0, 0.25, 0.5, 1.0].map(|u| set_in(low + u * (high - low), [low, high]));
        println!("BAND {name} {low} {high} shares {s:?}");
        for (s, wanted) in s.iter().zip([0.0, 0.15625, 0.5, 1.0]) {
            assert!((s - wanted).abs() < 1e-12, "a share of {s}, not {wanted}");
        }
    }
    // 1 cm and 0.5 cm below the roof, at it and above; 1.52 m/s rises 0.152 m by itself, a fall does not
    let left = [
        (0.47, 0.0),
        (0.475, 0.0),
        (0.48, 0.0),
        (0.6, 0.0),
        (0.323, 1.52),
        (0.323, -1.52),
    ]
    .map(|(m, u)| under(0.48, m, u));
    println!("ROOF left {left:?}");
    for (left, wanted) in left.iter().zip([1.0, 0.5, 0.0, 0.0, 0.5, 1.0]) {
        assert!((left - wanted).abs() < 1e-9, "{left} left, not {wanted}");
    }
    // a middle at 0.1 m needs 32 steps down to -1.5 m; 0.05 m a step
    let goals = [
        ('J', 1, [1.5, 0.2]),
        ('S', 1, [0.05, 0.2]),
        ('S', 60, [1.5, 0.2]),
        ('W', 19, [0.95, 0.2]),
        ('W', 320, [1.0, 0.2]),
        ('R', 18, [0.9, 0.2]),
        ('R', 27, [0.45, 0.2]),
        ('R', 36, [0.0, 0.2]),
        ('R', 90, [0.9, 0.2]),
        ('U', 32, [0.0, -1.5]),
        ('U', 33, [0.05, -1.5]),
        ('P', 1, [0.0, 0.05]),
        ('L', 60, [0.0, -1.5]),
        ('L', 61, [0.0, -1.45]),
        ('L', 102, [0.0, 0.6]),
        ('L', 200, [0.0, 0.6]),
    ];
    for (kind, k, wanted) in goals {
        let got = drag_goal(kind, 0.2, 0.1, k);
        println!("GOAL {kind} {k} {got:?}");
        assert!(
            got.iter().zip(wanted).all(|(g, w)| (g - w).abs() < 1e-12),
            "{kind} {k}: {got:?}, not {wanted:?}"
        );
    }
    // 3 m/s in all: 1.8 level leave 2.4 down, 4 cm a step; 0.6 m are gone in 15
    let goals = [
        ('L', 1, [0.03, 0.26]),
        ('L', 60, [1.8, 0.26]),
        ('D', 60, [1.8, 0.6]),
        ('D', 61, [1.83, 0.56]),
        ('D', 74, [2.22, 0.04]),
        ('D', 90, [2.7, 0.0]),
    ];
    for (kind, k, wanted) in goals {
        let got = low_goal(kind, 0.26, 1.8, k);
        println!("LOW GOAL {kind} {k} {got:?}");
        assert!(
            got.iter().zip(wanted).all(|(g, w)| (g - w).abs() < 1e-12),
            "{kind} {k}: {got:?}, not {wanted:?}"
        );
    }
    // 0.38 m above the lying height take sqrt(0.1) s; 1.52 m/s up come back after 0.4 s; at the lying
    // height or under it a sinking body is there already
    let falls =
        [(0.465, 0.0), (0.085, 1.52), (0.085, -1.0), (0.05, 0.0)].map(|(m, u)| fall_time(m, u));
    println!("FALL {falls:?}");
    for (got, wanted) in falls.iter().zip([0.1_f64.sqrt(), 0.4, 0.0, 0.0]) {
        assert!((got - wanted).abs() < 1e-12, "{got} s, not {wanted}");
    }
    assert!(low_cases().len() == 18, "not all cases");
    // 1 m/s along (0.6, 0.8): the whole 15; 0.1 m/s is gone in one step with 6 m/s2
    let slowed = [[0.6, 0.8], [0.06, 0.08], [0.0, 0.0]].map(|v| braked(v, 15.0));
    println!("BRAKED {slowed:?}");
    for (got, wanted) in slowed.iter().zip([[-9.0, -12.0], [-3.6, -4.8], [0.0, 0.0]]) {
        assert!(
            got.iter().zip(wanted).all(|(g, w)| (g - w).abs() < 1e-12),
            "{got:?}, not {wanted:?}"
        );
    }
    // 0.2 m to go at 2.2 m/s, 1.5 wanted: (4.84 + 3.04 - 2.25) / 0.4; and the least height
    let need = [soft_need(0.2, 2.2, 1.5), soft_need(0.001, 1.0, 1.0)];
    println!("SOFT NEED {need:?}");
    assert!((need[0] - 14.075).abs() < 1e-12 && (need[1] - G).abs() < 1e-12);
    // (on the floor, sinks): lying it rises; the way down begins only off the floor
    let goals = [
        ('p', 0.0, (true, true), 0.05),
        ('p', 0.58, (false, false), 0.6),
        ('p', 0.3, (false, true), 0.25),
        ('p', 0.02, (false, true), 0.0),
        ('j', 0.0, (true, true), 0.0),
        ('j', 0.0, (false, false), 0.6),
    ];
    for (kind, goal, seen, wanted) in goals {
        let got = swing_goal(kind, 0.6, goal, seen);
        println!("SWING GOAL {kind} {goal} {seen:?} {got:?}");
        assert!((got - wanted).abs() < 1e-12, "{got}, not {wanted}");
    }
    assert!(
        set_in(0.0, EVERYWHERE.1) == 1.0,
        "the damping is not whole on the floor"
    );
    // six particles 10 apart in a row: 2 others within 10.6 at most, 1 at the ends; then five of
    // them within 4 of each other and one 60 behind, whose own row is lowest
    let row: Vec<Place> = (0..6_u8).map(|i| [f32::from(i) * 10.0, 5.0, 0.0]).collect();
    let mut knot: Vec<Place> = (0..5_u8).map(|i| [f32::from(i), 3.0, 0.0]).collect();
    knot.push([-60.0, -1.0, 0.0]);
    let got = (
        shape(&[knot.clone(), row]),
        tail(&[knot], [1.0, 0.0], false),
    );
    println!("SHAPE {got:?}");
    let behind = 60.0 - 50.0 / 6.0;
    assert!(
        got.0 == ((6, 1), (1.0, 0), (-1.0, 0))
            && (got.1 .0 .0 - behind).abs() < 1e-9
            && got.1 .1 == (1, 0),
        "not the shape of these particles"
    );
    // the tail touches at step 2 while the middle still rises, and it sinks from step 4 on
    let mut seen = Moments::default();
    let made = [
        (true, 1.0),
        (false, 0.8),
        (true, 0.3),
        (true, 0.1),
        (true, -0.5),
        (true, -0.1),
        (true, 0.0),
        (true, 0.2),
    ];
    for (t, (floor, up)) in made.into_iter().enumerate() {
        seen.see(t, floor, [0.0, up, 0.0]);
    }
    let before = made
        .iter()
        .enumerate()
        .position(|(t, (_, up))| t >= 2 && *up >= 0.0);
    println!(
        "FLATTEST landed {:?} flattest {:?}, without the sinking {before:?}",
        seen.landed, seen.flattest
    );
    assert!(
        seen.landed == Some(2) && seen.flattest == Some(6) && before == Some(2) && seen.slow == 1,
        "not the flattest moment"
    );
    let heights: Vec<Vec3Fix> = (0..250)
        .map(|i| fix([0.0, f64::from((i * 7) % 250), 0.0]))
        .collect();
    assert!(low_mean(&heights) == 6.0, "not the lowest 13 of 250");
    known_moves();
}

/// the drawing of the moves and the target of a crawl against counts by hand
fn known_moves() {
    // 0.10 m at 0.20 m/s: 30 steps, half way after 15
    let crawl = Move {
        hop: false,
        dir: [1.0, 0.0],
        way: 0.1,
    };
    assert!(
        crawl.target_steps().abs_diff(30) <= 1 && (crawl.target(15) - 0.05).abs() < 1e-12,
        "the target does not move at 0.20 m/s"
    );
    let mut draw = Draw(7);
    let (mut hops, mut row, mut most, mut at) = (0, 0, 0, [2.0, 0.1, -3.0]);
    let start = at;
    let (mut short, mut long, mut out) = (f64::MAX, f64::MIN, 0.0_f64);
    for _ in 0..20_000 {
        let m = Move::draw(&mut draw, row, start, at);
        if m.hop {
            (hops, row) = (hops + 1, row + 1);
            most = most.max(row);
        } else {
            row = 0;
            (short, long) = (short.min(m.way), long.max(m.way));
        }
        assert!((m.dir[0] * m.dir[0] + m.dir[1] * m.dir[1] - 1.0).abs() < 1e-12);
        at = [at[0] + m.dir[0] * m.way, 0.1, at[2] + m.dir[1] * m.way];
        out = out
            .max((at[0] - start[0]).abs())
            .max((at[2] - start[2]).abs());
    }
    // hops in a row are cut at 3: 7 hops in 15 moves
    println!("MOVES hops {hops} of 20000, in a row {most}, crawls {short:.4} to {long:.4} m, out {out:.4} m");
    assert!(
        (hops as f64 / 20_000.0 - 7.0 / 15.0).abs() < 0.02
            && most == 3
            && (0.05..0.0502).contains(&short)
            && (0.2998..0.30).contains(&long)
            && (1.45..=SQUARE + 1e-9).contains(&out),
        "the moves are not drawn as written"
    );
}

/// no move begins from this step on
const ROAM_STEPS: usize = 300 * RATE;
/// how long the last move may take after the start of a hop or the last step of a crawl's target: the
/// 3 s in which a crawl arrives or is given up, and 3 s until 15 slow steps in a row
const LAST_MOVE: usize = 6 * RATE;
/// the steps with neither a pull nor a hop behind the last move
const QUIET: usize = RATE;
/// half the side of the square around the start in which every move ends (m)
const SQUARE: f64 = 1.5;
/// how far a hop is taken to go when its direction is drawn (m)
const HOP_WAY: f64 = 0.33;
const CRAWL_SPEED: f64 = 0.20;

/// one drawn move from `from`: hop or crawl, its level direction and its length
struct Move {
    hop: bool,
    dir: [f64; 2],
    way: f64,
}
impl Move {
    /// evenly a hop or a crawl, a fourth hop in a row is a crawl; direction and length are drawn
    /// again while the end lies outside the square around `start`
    fn draw(draw: &mut Draw, hops_before: usize, start: V, from: V) -> Self {
        let hop = draw.unit() < 0.5 && hops_before < 3;
        for _ in 0..10_000 {
            let dir = draw.direction::<2>();
            let way = if hop {
                HOP_WAY
            } else {
                0.05 + 0.25 * draw.unit()
            };
            let to = [from[0] + dir[0] * way, from[2] + dir[1] * way];
            if (to[0] - start[0]).abs() <= SQUARE && (to[1] - start[2]).abs() <= SQUARE {
                return Self { hop, dir, way };
            }
        }
        panic!("no move ends in the square from {from:?}");
    }
    /// how far the crawl's target is after `n` steps
    fn target(&self, n: usize) -> f64 {
        (CRAWL_SPEED * DT * n as f64).min(self.way)
    }
    /// the step at which the target stands at the goal
    fn target_steps(&self) -> usize {
        (1..)
            .find(|n| self.target(*n) == self.way)
            .expect("it moves")
    }
}

/// the hop of [`hop`] in any level direction, 0.83 m/s where that one has 0.70 and 0.45
fn leap(fluid: &mut Fluid, dir: [f64; 2], up: f64) {
    for (v, p) in fluid.velocities.iter_mut().zip(&fluid.positions) {
        let f = 0.55 + 0.45 * (f64s(*p)[1] / 0.18).min(1.0);
        *v = *v + fix([0.83 * f * dir[0], up * f, 0.83 * f * dir[1]]);
    }
}

/// five minutes alone: hops and crawls with rests between. The next move begins at the first step at
/// which the drawn rest since the end of the last one is over and 15 slow steps in a row lie behind.
/// After five minutes no move begins, the one under way goes to its 15 slow steps, and one second
/// without a pull or a hop follows: there it ends. A start that does not get there ends the program red
fn roam(fluid: &mut Fluid, seed: u64, arm: &str, (whole, soft): (bool, Option<f64>)) {
    assert_eq!(FINE, 1, "the moves are counted in steps of 1/60 s");
    let rest = settle(fluid, 0, &start(seed), &mut Watch::default());
    let mut run = Run::new(fluid, &rest, 0);
    run.watch.band = Some(BANDS[0].1);
    (run.watch.flat, run.watch.soft) = (whole, soft);
    run.watch.level_hand = true;
    let mut draw = Draw(seed ^ 0x0A3D_5EED_0F03);
    let (began, clock) = (run.middle, SystemTime::now());
    let (mut n, mut hops_before, mut end_before) = (0, 0, 0);
    let (mut angle, mut fastest) = (0.0_f64, 0.0_f64);
    let mut minutes = Vec::new();
    let (mut row, mut pause) = (0, 0);
    // the step at which the last move was over with 15 slow steps
    let mut last = None;
    let mut one = |run: &mut Run, fluid: &mut Fluid, hand: Option<V>, row: &mut usize| {
        run.step(fluid, hand);
        *row = if run.slow() { *row + 1 } else { 0 };
        let w = turning(fluid)[1];
        angle += w * DT;
        fastest = fastest.max(w.abs());
        if run.rows.len() % (60 * RATE) == 0 {
            minutes.push((angle.to_degrees(), fastest));
            (angle, fastest) = (0.0, 0.0);
        }
    };
    loop {
        // the rest: drawn, and 15 slow steps
        while run.rows.len() < ROAM_STEPS && (row < 15 || run.rows.len() < end_before + pause) {
            one(&mut run, fluid, None, &mut row);
        }
        if run.rows.len() >= ROAM_STEPS {
            break;
        }
        n += 1;
        let (first, from) = (run.rows.len(), run.middle);
        let wait = first - end_before;
        let what = Move::draw(&mut draw, hops_before, began, from);
        pause = ((0.5 + 2.0 * draw.unit()) * RATE as f64).ceil() as usize;
        hops_before = if what.hop { hops_before + 1 } else { 0 };
        let at = |way: f64| {
            [
                from[0] + what.dir[0] * way,
                0.0,
                from[2] + what.dir[1] * way,
            ]
        };
        let along =
            |m: V| (m[0] - from[0]) * what.dir[0] + (m[2] - from[2]) * what.dir[1] - what.way;
        // the rows before the move do not count for the next one
        row = 0;
        let (mut highest, mut lag, mut past, mut seen) =
            (from[1], 0.0_f64, f64::MIN, Moments::default());
        // the step the 3 s are counted from, the last step of the move, given up or not
        let (mut since, mut end, mut given_up) = (first, None, None);
        if what.hop {
            leap(fluid, what.dir, HOP_UP);
        } else {
            since = first + what.target_steps();
        }
        let mut ready = None;
        // the last move goes on over the end of the five minutes
        while ready.is_none() && run.rows.len() < ROAM_STEPS.max(since + LAST_MOVE) {
            let steps = run.rows.len() - first;
            let goal = (!what.hop && end.is_none()).then(|| at(what.target(steps + 1)));
            one(&mut run, fluid, goal, &mut row);
            let now = run.rows.len();
            highest = highest.max(run.middle[1]);
            past = past.max(along(run.middle));
            if let Some(goal) = goal {
                lag = lag.max(level(goal, run.middle));
                let u = run.speed;
                let speed = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
                let off = level(at(what.way), run.middle);
                if off < 0.02 && speed < 0.10 {
                    end = Some(now);
                } else if now == since + 3 * RATE {
                    given_up = Some((off, speed));
                    end = Some(now);
                }
            } else if what.hop && end.is_none() {
                seen.see(steps, run.floor, run.speed);
                end = seen.flattest.map(|_| now);
            }
            if end.is_some() && row >= 15 {
                ready = Some(now);
            }
        }
        let now = run.rows.len();
        println!(
            "MOVE {seed:03} {n} {} first {first} since {since} end {end:?} ready {ready:?} wait {wait} \
             pause {pause} way_cm {:.2} angle {:.1} lift_cm {:.3} level_cm {:.2} lag_cm {:.2} past_cm {:.2} \
             given_up {given_up:?} off_cm {:.2} rest_cm {:.3} out_cm {:.1}",
            if what.hop { "hop" } else { "crawl" },
            what.way * 100.0,
            what.dir[1].atan2(what.dir[0]).to_degrees(),
            (highest - from[1]) * 100.0,
            level(run.middle, from) * 100.0,
            lag * 100.0,
            past * 100.0,
            level(at(what.way), run.middle) * 100.0,
            run.middle[1] * 100.0,
            (run.middle[0] - began[0])
                .abs()
                .max((run.middle[2] - began[2]).abs())
                * 100.0,
        );
        end_before = end.unwrap_or(now);
        last = ready;
        if ready.is_none() {
            break;
        }
    }
    let moved = run.rows.len();
    if last.is_some() {
        for _ in 0..QUIET {
            one(&mut run, fluid, None, &mut row);
        }
    }
    // what is left over the last whole minute
    minutes.push((angle.to_degrees(), fastest));
    let spent = seconds(clock);
    let turned: Vec<String> = minutes
        .iter()
        .map(|(a, w)| format!("({a:.1}, {w:.3})"))
        .collect();
    let steps = run.rows.len();
    println!(
        "ROAM {arm} {seed:03} steps {steps} moves {n} last_ready {last:?} moved {moved} soft_steps {} \
         turned_deg_and_fastest_per_s [{}] step_ms {:.2} {}",
        run.watch.soft_steps.len(),
        turned.join(", "),
        spent * 1000.0 / steps as f64,
        run.end(&format!("roam-{arm}-{seed:03}"), true)
    );
    // after the places are written, so that what happened can be read
    assert!(last.is_some(), "roam {seed}: the last move has no end");
}

/// the second list for one start: the hops in a row, the pokes, or the pulls towards a goal `cm`
/// above the floor
fn second(fluid: &mut Fluid, which: char, cm: i64, seed: u64) {
    let record = which == 'C' && seed == 1;
    if record {
        KEPT.set(b's');
    }
    let mut rest = settle(fluid, 0, &start(seed), &mut Watch::default());
    KEPT.set(0);
    let z = low_mean(&rest.places) * 100.0;
    let share = BANDS.map(|(_, band)| set_in(low_mean(&rest.places), band));
    let picture = rest
        .places
        .iter()
        .map(|p| f64s(*p).map(|c| (c * 100.0) as f32));
    println!(
        "REST {seed:03} z_cm {z:.4} middle_cm {:.3} s {share:?} shape {:?}",
        mean(&rest.places)[1] * 100.0,
        shape(&[picture.collect()])
    );
    // a wrong zero height is what this is for: a tenth of the height at which the lower band begins
    // (with another setting of the body it is only printed)
    if SETTING.get().is_none() {
        assert!(z.abs() < 0.1, "the lowest rest at {z} cm");
        assert!(share == [0.0; 2], "the damping is on at rest: {share:?}");
    }
    // the lists from the pull along the floor on have the whole level damping
    rest.whole = matches!(
        which,
        'u' | 'r' | 'k' | 'n' | 'x' | 'y' | 'o' | 'W' | 'X' | 'Y' | 'H' | 'C' | 'f' | 'i'
    );
    if which == 'n' {
        for case in low_cases() {
            low(fluid, &rest, seed, BANDS[0], case);
        }
        return;
    }
    if which == 'k' {
        // the held list of one goal with the first band alone, from 1000 on with the damping whole up
        // and down too
        let band = if cm >= 1000 { EVERYWHERE } else { BANDS[0] };
        let goal = (cm % 1000) as f64 / 100.0;
        for flat in [false, true] {
            landing_pull(fluid, &rest, seed, band, flat, goal);
        }
        for which in ['a', 'b', 'd', 'e', 'f'] {
            held(fluid, &rest, seed, which, Some(band), goal);
        }
        held(fluid, &rest, seed, 'c', None, goal);
        let_go_at_the_top(fluid, &rest, seed, band, goal);
        return;
    }
    if which == 'i' {
        low(fluid, &rest, seed, BANDS[0], ('D', 0.09, 1.0));
        for spared in [false, true] {
            for soft in [false, true] {
                press(fluid, &rest, seed, (soft, spared));
            }
        }
        return;
    }
    if which == 'f' {
        landing_pull(fluid, &rest, seed, BANDS[0], false, cm as f64 / 100.0);
        return;
    }
    if matches!(which, 'x' | 'X' | 'H') {
        let bands = match which {
            'x' => vec![BANDS[0], EVERYWHERE],
            'X' => THIRDS.to_vec(),
            _ => vec![BANDS[0]],
        };
        for band in bands {
            let top = held(
                fluid,
                &rest,
                seed,
                'a',
                Some(band),
                (cm % 1000) as f64 / 100.0,
            );
            TOPS.lock()
                .expect("no thread ended in it")
                .push((band.0, top));
        }
        return;
    }
    if which == 'Q' {
        quiet(fluid, &rest, seed);
        return;
    }
    if which == 'C' {
        // the law as it is and the soft landing, both under the limit from this setting's own arms a
        let tops = TOPS.lock().expect("no thread ended in it");
        let roof = tops.iter().map(|t| t.1).fold(f64::MIN, f64::max) - 0.004;
        drop(tops);
        assert!(roof > 0.2, "no arm a");
        for kind in ['p', '5'] {
            let up = cm as f64 / 100.0;
            if record {
                KEPT.set(kind as u8);
            }
            pump(fluid, &rest, seed, BANDS[0], up, (kind, Some(roof)));
        }
        if record {
            KEPT.set(0);
            BEGUN.with_borrow_mut(|all| std::fs::write("begun.bin", all).expect("write"));
        }
        return;
    }
    if which == 'Y' {
        for band in THIRDS {
            let tops = TOPS.lock().expect("no thread ended in it");
            let of = tops.iter().filter(|t| t.0 == band.0).map(|t| t.1);
            let roof = of.fold(f64::MIN, f64::max) - 0.004;
            drop(tops);
            assert!(roof > 0.2, "no arm a with this damping");
            pump(
                fluid,
                &rest,
                seed,
                band,
                cm as f64 / 100.0,
                ('5', Some(roof)),
            );
        }
        return;
    }
    if which == 'W' {
        // one of the arms with the helps together, alone
        let (band, kind) = [
            (EVERYWHERE, '5'),
            (BANDS[0], '6'),
            (BANDS[0], '4'),
            (BANDS[0], '5'),
        ][(cm / 1000) as usize];
        let tops = TOPS.lock().expect("no thread ended in it");
        let of = tops.iter().filter(|t| t.0 == band.0).map(|t| t.1);
        let roof = of.fold(f64::MIN, f64::max) - 0.004;
        drop(tops);
        assert!(roof > 0.2, "no arm a with this damping");
        let up = (cm % 1000) as f64 / 100.0;
        pump(fluid, &rest, seed, band, up, (kind, Some(roof)));
        return;
    }
    if matches!(which, 'y' | 'o') {
        swings(fluid, &rest, seed, cm as f64 / 100.0, which == 'o');
        return;
    }
    if which == 'b' {
        for v in [2, 3, 4] {
            for kind in ['F', 'A', 'L'] {
                brake(fluid, &rest, seed, (kind, v, 15.0));
            }
            if seed <= 10 {
                brake(fluid, &rest, seed, ('A', v, 12.0));
            }
        }
        return;
    }
    if which == 'u' {
        // goal (cm), damping up and down (0: over the first band, 1: everywhere) and roof (0.01 cm) in
        // one number
        let (band, up) = (
            [BANDS[0], EVERYWHERE][usize::from(cm % 2000 >= 1000)],
            (cm % 1000) as f64 / 100.0,
        );
        let roof = Some((cm / 2000) as f64 / 1e4);
        held(fluid, &rest, seed, 'a', Some(band), up);
        pump(fluid, &rest, seed, band, up, ('p', roof));
        if seed <= 10 {
            pump(fluid, &rest, seed, band, up, ('p', None));
            pump(fluid, &rest, seed, band, up, ('j', roof));
        }
        return;
    }
    if which == 'z' {
        for (band, set) in [
            (BANDS[0], (0.3, false)),
            (BANDS[1], (0.3, false)),
            (BANDS[1], (0.3, true)),
            (BANDS[1], (0.0, false)),
        ] {
            still(fluid, &rest, seed, band, set);
        }
        return;
    }
    if which == 'r' {
        // the hops of list five and the plain pull along the floor stand beside, to compare with
        let band = if cm >= 1000 { EVERYWHERE } else { BANDS[0] };
        five(fluid, &rest, seed, false);
        held(fluid, &rest, seed, 'f', Some(band), 0.6);
        for case in drag_cases() {
            drag(fluid, &rest, seed, band, case, (true, seed <= 10));
        }
        return;
    }
    if which == 'c' {
        // one case with all its pictures: the case, 100 more for the first band and 200 for the damping
        // whole up and down, 1000 for the whole level damping
        let (case, n) = (drag_cases(), cm as usize);
        let band = [BANDS[1], BANDS[0], EVERYWHERE][n / 100 % 10];
        drag(fluid, &rest, seed, band, case[n % 100], (n >= 1000, true));
        return;
    }
    if which == '5' {
        for flat in [false, true] {
            five(fluid, &rest, seed, flat);
        }
        return;
    }
    if which == 't' {
        for through in [false, true] {
            for when in ['T', 'L', 'F', 'S'] {
                poked_edge(fluid, &rest, seed, when, through);
            }
        }
    } else {
        let goal = cm as f64 / 100.0;
        // 0.70 m was read once, beside 0.60; a lower goal stands alone
        let goals = if cm == 60 { vec![0.7, 0.6] } else { vec![goal] };
        if which == 'g' || cm != 60 {
            held(fluid, &rest, seed, 'a', Some(BANDS[1]), goal);
            for band in BANDS {
                let_go_at_the_top(fluid, &rest, seed, band, goal);
            }
        }
        if which == 'g' {
            held(fluid, &rest, seed, 'a', Some(BANDS[0]), goal);
            return;
        }
        for flat in [false, true] {
            for band in BANDS {
                for &up in &goals {
                    landing_pull(fluid, &rest, seed, band, flat, up);
                }
            }
        }
        for which in ['a', 'b', 'd', 'e', 'f'] {
            held(fluid, &rest, seed, which, Some(BANDS[0]), goal);
        }
        held(fluid, &rest, seed, 'c', None, goal);
        for which in ['d', 'e', 'f'] {
            held(fluid, &rest, seed, which, Some(BANDS[1]), goal);
        }
    }
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let fresh = args.first().is_some_and(|a| a == "fresh");
    if fresh {
        args.remove(0);
    }
    println!("GRID {}", if fresh { "fresh" } else { "old" });
    let inside = std::env::var("STEP_IN").ok();
    // another body for any list, and all places written
    let mut body = None;
    while let Some(word) = args.first().cloned() {
        if word == "every" {
            assert!(EVERY.set(()).is_ok(), "every: once");
        } else if let Some(name) = word.strip_prefix("body-") {
            assert!(body.is_none(), "one body only");
            body = Some(setting(name));
        } else {
            break;
        }
        args.remove(0);
    }
    let tenths: Vec<i64> = args
        .iter()
        .skip(1)
        .map(|a| a.parse().expect("tenths"))
        .collect();
    counter();
    control(fresh);
    if args.first().is_some_and(|a| a == "check") {
        known_values();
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
        Some("moved") => {
            let all: Vec<i64> = (1..=10).collect();
            for &seed in if tenths.is_empty() { &all } else { &tenths } {
                jobs.extend((0..=10).map(|which| ('m', which, seed as u64)));
            }
        }
        Some("violent") => {
            let all: Vec<i64> = (1..=10).collect();
            for &seed in if tenths.is_empty() { &all } else { &tenths } {
                jobs.push(('v', 0, seed as u64));
            }
        }
        Some("hops") => {
            let mut fluid = build(REACH, fresh);
            let up = (lift_speed(&mut fluid) * 100.0).round() as i64;
            let all: Vec<i64> = (1..=100).collect();
            for &seed in if tenths.is_empty() { &all } else { &tenths } {
                jobs.push(('h', up, seed as u64));
            }
        }
        Some(
            list @ ("five" | "touch" | "still" | "low" | "drag-flat" | "drag-both" | "brake"
            | "whole-60" | "whole-55" | "whole-50" | "both-60" | "both-55" | "both-50"
            | "swing-60" | "swing-55" | "swing-50" | "fall" | "part-55" | "part-50"
            | "press" | "mix-60" | "mix-55" | "mix-50" | "mixa-60" | "mixa-55" | "mixa-50"
            | "mixb-60" | "mixb-55" | "mixb-50" | "mixc-60" | "mixc-55" | "mixc-50"
            | "mixd-60" | "mixd-55" | "mixd-50" | "held" | "held-60" | "held-55"
            | "held-50"),
        ) => {
            known_values();
            let (which, starts) = match list {
                "five" => ("5", 100),
                "touch" => ("t", 100),
                "still" => ("z", 8),
                "low" => ("n", 10),
                "press" => ("i", 10),
                "drag-flat" | "drag-both" => ("r", 100),
                "brake" => ("b", 100),
                "fall" => ("f", 100),
                "held-60" => ("g", 100),
                // the arms a first, the limit of the height comes from them
                _ if list.starts_with("swing") => ("xy", 5),
                _ if list.starts_with("part") => ("XY", 5),
                _ if list.starts_with("mix-") => ("xo", 5),
                _ if list.starts_with("mix") => ("xW", 100),
                _ if list.starts_with("whole") || list.starts_with("both") => ("k", 100),
                _ => ("p", 100),
            };
            let cm = match list.split_once('-') {
                Some((_, "55")) => 55,
                Some((_, "50")) => 50,
                _ => 60,
            } + match list.as_bytes() {
                _ if list.contains("both") => 1000,
                [b'm', b'i', b'x', arm @ b'b'..=b'd', ..] => 1000 * i64::from(arm - b'a'),
                _ => 0,
            };
            let goals = if list == "fall" {
                vec![62, 64, 66, 68]
            } else {
                vec![cm]
            };
            let all: Vec<i64> = (1..=starts).collect();
            let seeds = if tenths.is_empty() { &all } else { &tenths };
            for kind in which.chars() {
                for &cm in &goals {
                    jobs.extend(seeds.iter().map(|&seed| (kind, cm, seed as u64)));
                }
            }
        }
        // five minutes: the level damping whole at every height, the same with a soft landing, and the
        // damping of the first band alone as it was in the runs before
        Some(list @ ("roam" | "roam-soft" | "roam-band")) => {
            known_values();
            let arm = ["roam", "roam-soft", "roam-band"]
                .iter()
                .position(|l| *l == list)
                .expect("one of them") as i64;
            let all: Vec<i64> = (1..=100).collect();
            let seeds = if tenths.is_empty() { &all } else { &tenths };
            jobs.extend(seeds.iter().map(|&seed| ('R', arm, seed as u64)));
        }
        // one setting of the body, five starts
        Some(list) if list.starts_with("cause-") => {
            if FINE == 1 {
                known_values();
            }
            let name = &list["cause-".len()..];
            let set = setting(name);
            let still = name == "today" || set.gather != 58 || set.bond.is_some();
            assert!(SETTING.set(set).is_ok(), "one setting only");
            assert!(tenths.is_empty(), "the starts are 1 to 5");
            for kind in if still { "HCQ" } else { "HC" }.chars() {
                jobs.extend((1..=5).map(|seed| (kind, 55, seed)));
            }
        }
        Some("pictures") => {
            known_values();
            // the case of `second` 'c' and the start in one number
            jobs.extend(tenths.iter().map(|&n| ('c', n / 1000, (n % 1000) as u64)));
        }
        Some("pump") => {
            known_values();
            let [cm, band, roof, starts @ ..] = &tenths[..] else {
                panic!(
                    "pump: the goal (cm), damping up and down (0, 1), the roof (0.01 cm), the starts"
                );
            };
            assert!(
                (30..=100).contains(cm) && (0..=1).contains(band) && (2000..=7000).contains(roof),
                "pump: {tenths:?}"
            );
            let all: Vec<i64> = (1..=100).collect();
            for &seed in if starts.is_empty() { &all[..] } else { starts } {
                jobs.push(('u', cm + 1000 * band + 2000 * roof, seed as u64));
            }
        }
        Some("probe") => jobs.extend(tenths.iter().map(|&s| ('q', 0, s as u64))),
        _ => {}
    }
    if args.first().is_some_and(|a| a == "probe") {
        assert!(!jobs.is_empty(), "probe needs a start");
        let mut fluid = build(REACH, false);
        for &(_, _, seed) in &jobs {
            probe(&mut fluid, seed);
        }
        println!("DONE {}", jobs.len());
        return;
    }
    assert!(
        !jobs.is_empty(),
        "nothing to run: one, all, air, moved, slow MU.. or long ARM.."
    );
    if let Some(set) = body {
        assert!(SETTING.set(set).is_ok(), "one setting only");
    }
    // after the known answers, which are the crate's
    if let Some(word) = &inside {
        assert!(
            ["double", "stale", "one-sided"].contains(&word.as_str()),
            "STEP_IN {word}"
        );
        assert!(IN_DOUBLES.set(word.clone()).is_ok(), "once");
        println!("STEP in doubles, {word}");
    }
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
    if let Some(set) = SETTING.get() {
        let c = &fluids[0].config;
        println!(
            "SETTING steps_a_second {RATE} substeps {} passes {} viscosity {} gather {} bond {}",
            c.substeps,
            c.iterations,
            c.viscosity.to_f64(),
            set.gather,
            c.surface_tension.to_f64()
        );
    }
    let (next, red, jobs) = (AtomicUsize::new(0), AtomicUsize::new(0), &jobs);
    let before = jobs
        .iter()
        .filter(|j| matches!(j.0, 'x' | 'X' | 'H'))
        .count();
    let work = |mut fluid: Fluid| {
        while let Some(&(kind, mu, seed)) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
            // the limit of the height needs every arm a
            while matches!(kind, 'y' | 'o' | 'W' | 'Y' | 'C')
                && OVER.load(Ordering::Acquire) < before
            {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            let run = catch_unwind(AssertUnwindSafe(|| match kind {
                'w' => whole(&mut fluid, mu, seed),
                's' => slow(&mut fluid, mu, seed),
                'a' => air(&mut fluid, mu, seed),
                'm' => moved(&mut fluid, mu, seed),
                'v' => violent(&mut fluid, seed),
                'h' => hops(&mut fluid, mu, seed),
                'R' => match mu {
                    0 => roam(&mut fluid, seed, "whole", (true, None)),
                    1 => roam(&mut fluid, seed, "soft", (true, Some(1.5))),
                    _ => roam(&mut fluid, seed, "band", (false, None)),
                },
                '5' | 't' | 'p' | 'g' | 'u' | 'r' | 'z' | 'c' | 'k' | 'n' | 'x' | 'y' | 'b'
                | 'f' | 'i' | 'o' | 'W' | 'X' | 'Y' | 'H' | 'C' | 'Q' => {
                    second(&mut fluid, kind, mu, seed)
                }
                _ => long(&mut fluid, mu, seed),
            }));
            if let Err(why) = run {
                let text = why.downcast_ref::<String>().cloned().unwrap_or_default();
                println!("RED {kind} {mu:04}-{seed:02} {text}");
                red.fetch_add(1, Ordering::Relaxed);
            }
            if matches!(kind, 'x' | 'X' | 'H') {
                OVER.fetch_add(1, Ordering::Release);
            }
        }
    };
    std::thread::scope(|t| {
        let work = &work;
        for fluid in fluids {
            t.spawn(move || work(fluid));
        }
    });
    if SETTING.get().is_some_and(|set| set.once) {
        let [without, with] = [0, 1].map(|i| SMOOTHED[i].load(Ordering::Relaxed));
        println!("SMOOTHED without {without} with {with}");
    }
    if inside.is_some() {
        let [pairs, missed, lists, steps] = [0, 1, 2, 3].map(|i| NEAR[i].load(Ordering::Relaxed));
        println!("NEAR pairs {pairs} missed {missed} lists {lists} steps {steps}");
        assert!(pairs > 0 && steps > 0, "nothing counted");
        let b = BALANCE.lock().expect("the balance");
        let kept =
            b.3.iter()
                .zip(SIZES)
                .all(|(of, cap)| of.iter().all(|c| *c <= cap));
        println!(
            "BALANCE steps {} over {} largest_m_s {:e} {:e} {:e} sizes_kept {kept} place {:?} speed {:?} pairs {:?} floor {:?} bonds {:?}",
            b.1, b.2, b.0[0], b.0[1], b.0[2], b.3[0], b.3[1], b.3[2], b.3[3], b.3[4]
        );
    }
    let red = red.load(Ordering::Relaxed);
    println!("DONE {} red {red}", jobs.len());
    assert!(red == 0, "{red} runs ended early");
}
