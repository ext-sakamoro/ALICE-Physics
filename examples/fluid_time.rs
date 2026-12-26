//! The time of one step of a gathered block of particles that rests, is pulled along the floor, hops, is held up and
//! falls: the crate's step in fixed point or the trial in floating point, one of them in one run and nothing beside it.
//!
//! Arguments: the pull toward the middle (1/s^2), 58 with a hard landing or 85 with a soft one; `fixed`, `double`,
//! `single`, `type` (the crate's step in doubles), or `count` (the trial, every pair counted again in every pass, then the same with a wrong limit that the
//! count must see); how many rounds. The first 10 s, in which the block comes to rest, are always stepped in doubles
//! and not timed, so every way begins from the same state. Two clocks: `TIME`, only the step; `FRAME`, the step with
//! what a page does around it in the same 1/60 s: the state read, the hand, the pull toward the middle, and the places
//! written as 32-bit numbers where a drawing takes them from. The hand's pull is worked out in every step, also in
//! those in which nobody holds the block; there it is not applied, so the motion is the same.
use alice_physics_core::fluid::{Fluid, FluidConfig, FrictionCoefficient};
use alice_physics_core::fluid_f64::FluidF64;
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use std::hint::black_box;
use std::time::Instant;

#[path = "quick_step/mod.rs"]
mod quick_step;
use quick_step::{narrow, wide, Scene, N};

type V = [f64; 3];
const DT: f64 = 1.0 / 60.0;
const G: f64 = 7.6;

fn fix(v: V) -> Vec3Fix {
    let [x, y, z] = v.map(Fix128::from_f64);
    Vec3Fix::new(x, y, z)
}
fn mean(v: &[V]) -> V {
    [0, 1, 2].map(|c| v.iter().map(|p| p[c]).sum::<f64>() / v.len() as f64)
}

/// The step that is timed
enum Way {
    Fixed(Box<Fluid>),
    Double(Box<(wide::Law, wide::Body)>),
    Single(Box<(narrow::Law, narrow::Body)>),
    Counted(Box<(wide::Law, wide::Body)>),
    Type(Box<FluidF64>),
}
/// the crate's step in doubles over the level floor at height 0
fn typed(x: &[V], v: &[V]) -> FluidF64 {
    let mut config = FluidF64::config();
    config.viscosity = Fix128::ONE;
    config.gravity = Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(-76, 10), Fix128::ZERO);
    FluidF64::new(&config, &level(), Fix128::ZERO, x, v).expect("a body this law takes")
}
impl Way {
    fn set(&mut self, x: &[V], v: &[V]) {
        match self {
            Self::Fixed(f) => {
                f.positions = x.iter().map(|p| fix(*p)).collect();
                f.velocities = v.iter().map(|p| fix(*p)).collect();
            }
            Self::Double(b) | Self::Counted(b) => b.1.set(x, v),
            Self::Single(b) => b.1.set(x, v),
            Self::Type(b) => **b = typed(x, v),
        }
    }
    fn state(&self) -> (Vec<V>, Vec<V>) {
        let doubles = |v: &[Vec3Fix]| {
            v.iter()
                .map(|p| [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()])
                .collect()
        };
        match self {
            Self::Fixed(f) => (doubles(&f.positions), doubles(&f.velocities)),
            Self::Double(b) | Self::Counted(b) => (b.1.places(), b.1.speeds()),
            Self::Single(b) => (b.1.places(), b.1.speeds()),
            Self::Type(b) => (b.places().to_vec(), b.speeds().to_vec()),
        }
    }
    fn draw(&self, to: &mut [[f32; 3]]) {
        match self {
            Self::Fixed(f) => {
                for (to, p) in to.iter_mut().zip(&f.positions) {
                    *to = [p.x, p.y, p.z].map(|c| c.to_f64() as f32);
                }
            }
            Self::Double(b) | Self::Counted(b) => {
                for (to, p) in to.iter_mut().zip(&b.1.x) {
                    *to = p.map(|c| c as f32);
                }
            }
            Self::Type(b) => {
                for (to, p) in to.iter_mut().zip(b.places()) {
                    *to = p.map(|c| c as f32);
                }
            }
            Self::Single(b) => {
                for (to, p) in to.iter_mut().zip(&b.1.x) {
                    *to = p.map(|c| c as f32);
                }
            }
        }
    }
    fn push(&mut self, dv: &[V]) {
        match self {
            Self::Fixed(f) => {
                for (v, d) in f.velocities.iter_mut().zip(dv) {
                    *v = *v + fix(*d);
                }
            }
            Self::Double(b) | Self::Counted(b) => {
                for (v, d) in b.1.v.iter_mut().zip(dv) {
                    for c in 0..3 {
                        v[c] += d[c];
                    }
                }
            }
            Self::Type(b) => b.add_speeds(dv).expect("finite speeds"),
            Self::Single(b) => {
                for (v, d) in b.1.v.iter_mut().zip(dv) {
                    for c in 0..3 {
                        v[c] += d[c] as f32;
                    }
                }
            }
        }
    }
    fn step(&mut self) {
        match self {
            Self::Fixed(f) => f.step(Fix128::from_ratio(1, 60)).expect("no walls"),
            Self::Double(b) => b.1.step::<false, false>(&b.0),
            Self::Single(b) => b.1.step::<false, false>(&b.0),
            Self::Type(b) => b.step(Fix128::from_ratio(1, 60)).expect("nothing refused"),
            Self::Counted(b) => b.1.step::<false, true>(&b.0),
        }
    }
}

/// what acts on the block in a step, beside its own pull toward its middle
#[derive(Clone, Copy)]
enum Hand {
    None,
    /// a pull toward a place, the level part alone when it has no height
    To([f64; 2], Option<f64>),
}

struct Scenario {
    way: Way,
    gather: f64,
    soft: Option<f64>,
    softened: bool,
    /// ms of every timed step by group, the step alone and with all around it
    times: Vec<(&'static str, [Vec<f64>; 2])>,
    /// the places as a drawing takes them
    drawn: Vec<[f32; 3]>,
    /// steps since the last touch of the floor from above
    since: usize,
    floor: bool,
    pieces: usize,
    torn: usize,
    steps: usize,
    pairs: usize,
    missed: usize,
    resting: Vec<[f64; 2]>,
}
impl Scenario {
    fn step(&mut self, hand: Hand, group: &'static str) -> V {
        let all = Instant::now();
        let (x, v) = self.way.state();
        let (m, u) = (mean(&x), mean(&v));
        let low = x.iter().map(|p| p[1]).fold(f64::MAX, f64::min);
        // worked out in every step, applied only while the block is held
        let (goal, up, held) = match hand {
            Hand::To(goal, up) => (goal, up, true),
            Hand::None => ([m[0], m[2]], Some(0.5), false),
        };
        let pull = |goal: f64, c: usize| ((goal - m[c]) * 45.0 - 6.7 * u[c]).clamp(-15.0, 15.0);
        let hand = black_box([
            pull(goal[0], 0),
            up.map_or(0.0, |y| pull(y, 1)),
            pull(goal[1], 2),
        ]);
        let mut a = if black_box(held) { hand } else { [0.0; 3] };
        // the soft landing of a body that falls
        if let Some(least) = self.soft {
            if low >= 0.01 && u[1] < 0.0 {
                let l = low.max(0.005);
                let need = (u[1] * u[1] + 2.0 * G * l - least * least) / (2.0 * l);
                self.softened |= need >= 10.0;
                if self.softened {
                    a[1] = a[1].max(need.clamp(0.0, 15.0));
                }
            } else {
                self.softened = false;
            }
        }
        let gain = [self.gather, 0.55 * self.gather, self.gather];
        let dv: Vec<V> = x
            .iter()
            .zip(&v)
            .map(|(x, v)| {
                [0, 1, 2].map(|c| {
                    let to = v[c] + ((m[c] - x[c]) * gain[c] + a[c]) * DT;
                    to.clamp(-4.2, 4.2) - v[c]
                })
            })
            .collect();
        self.way.push(&dv);
        let begin = Instant::now();
        self.way.step();
        let step = begin.elapsed();
        self.way.draw(&mut self.drawn);
        black_box(&self.drawn);
        let ms = [step, all.elapsed()].map(|t| t.as_nanos() as f64 / 1e6);
        if let Way::Counted(b) = &self.way {
            self.pairs += b.1.pairs;
            self.missed += b.1.missed;
        }
        let (x, _) = self.way.state();
        let floor = x.iter().any(|p| p[1] < 0.01);
        self.since = if floor && !self.floor {
            0
        } else {
            self.since + 1
        };
        self.floor = floor;
        let group = if self.since < 20 { "landing" } else { group };
        match self.times.iter_mut().find(|t| t.0 == group) {
            Some(t) => {
                t.1[0].push(ms[0]);
                t.1[1].push(ms[1]);
            }
            None => self.times.push((group, ms.map(|ms| vec![ms]))),
        }
        let pieces = groups(&x);
        self.pieces = self.pieces.max(pieces);
        self.torn += usize::from(pieces > 1);
        self.steps += 1;
        let m = mean(&x);
        if group == "rest" {
            self.resting
                .push([m[1], x.iter().map(|p| p[1]).fold(0.0, f64::max)]);
        }
        m
    }
}

/// groups of particles linked by less than the kernel
fn groups(x: &[V]) -> usize {
    let mut open: Vec<usize> = Vec::new();
    let mut left: Vec<usize> = (0..x.len()).collect();
    let mut found = 0;
    while let Some(first) = left.pop() {
        found += 1;
        open.push(first);
        while let Some(a) = open.pop() {
            left.retain(|&b| {
                let d = [0, 1, 2].map(|c| x[a][c] - x[b][c]);
                let near = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < 0.106 * 0.106;
                if near {
                    open.push(b);
                }
                !near
            });
        }
    }
    found
}

/// a block near the floor: the lattice points nearest to a centre, the block turned a little by whole numbers
fn block() -> Vec<V> {
    let mut cells: Vec<[i32; 3]> = Vec::new();
    for x in -6..=6 {
        for y in -6..=6 {
            for z in -6..=6 {
                cells.push([x, y, z]);
            }
        }
    }
    cells.sort_by_key(|c| (c.iter().map(|v| v * v).sum::<i32>(), *c));
    // the turn of the quaternion (5, 1, 2, 3) / sqrt(39)
    let turn = [
        [0.334, -0.666, 0.667],
        [0.871, 0.487, 0.05],
        [-0.359, 0.564, 0.744],
    ];
    let at: Vec<V> = cells[..N]
        .iter()
        .map(|c| turn.map(|row| (0..3).map(|k| row[k] * f64::from(c[k])).sum::<f64>() * 0.053))
        .collect();
    let low = at.iter().map(|p| p[1]).fold(f64::MAX, f64::min);
    at.iter()
        .map(|p| [p[0], p[1] - low + 0.0265, p[2]])
        .collect()
}

fn level() -> SdfCollider {
    SdfCollider::new_static(
        Box::new(ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0))),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a field without walls")
}

fn fluid() -> Fluid {
    let s = Fix128::from_ratio(53, 1000);
    let h = s + s;
    let config = FluidConfig {
        kernel_radius: h,
        rest_spacing: s,
        particle_mass: FluidConfig::lattice_mass(Fix128::from_int(1000), h, s),
        substeps: 1,
        iterations: 4,
        viscosity: Fix128::ONE,
        vorticity_strength: Fix128::ZERO,
        gravity: Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(-76, 10), Fix128::ZERO),
        ..FluidConfig::default()
    };
    let floor = level();
    let side = 0.265 + 2.5;
    let mut fluid = Fluid::new(block().into_iter().map(fix).collect(), config)
        .with_sdf_body(
            floor,
            fix([-side, -3.0 * 0.053, -side]),
            fix([side, 4.0 * 0.053, side]),
        )
        .expect("the field has no walls");
    assert!(fluid.set_body_friction(
        0,
        FrictionCoefficient::new(Fix128::ZERO).expect("not negative")
    ));
    fluid
}

fn run(way: Way, settled: &(Vec<V>, Vec<V>), gather: f64, rounds: usize) -> Scenario {
    let mut s = Scenario {
        way,
        gather,
        soft: (gather > 80.0).then_some(1.5),
        softened: false,
        times: Vec::new(),
        drawn: vec![[0.0; 3]; N],
        since: 1000,
        floor: true,
        pieces: 0,
        torn: 0,
        steps: 0,
        pairs: 0,
        missed: 0,
        resting: Vec::new(),
    };
    s.way.set(&settled.0, &settled.1);
    for round in 0..rounds {
        // to and fro, so that the block stays on the map of the floor
        let side = if round % 2 == 0 { 1.0 } else { -1.0 };
        let mut m = [0.0; 3];
        for _ in 0..60 {
            m = s.step(Hand::None, "rest");
        }
        let from = m;
        for n in 1..=90 {
            let way = (0.2 * DT * f64::from(n)).min(0.25) * side;
            m = s.step(Hand::To([from[0] + way, from[2]], None), "walking");
        }
        for _ in 0..60 {
            s.step(Hand::None, "rest");
        }
        let (x, _) = s.way.state();
        let leap: Vec<V> = x
            .iter()
            .map(|p| {
                let f = 0.55 + 0.45 * (p[1] / 0.18).min(1.0);
                [0.5 * f * side, 2.4 * f, 0.6 * f * side]
            })
            .collect();
        s.way.push(&leap);
        for _ in 0..90 {
            m = s.step(Hand::None, "hop");
        }
        let from = m;
        for n in 0..120 {
            // held at 0.5 m, from the 60th step on swung over 0.3 m and back
            let t = (f64::from(n) - 60.0) / 30.0;
            let swing = if n < 60 { 0.0 } else { 0.3 * t * (2.0 - t) };
            let goal = [from[0] - swing * side, from[2]];
            s.step(Hand::To(goal, Some(0.5)), "held");
        }
        for _ in 0..90 {
            s.step(Hand::None, "fall");
        }
    }
    s
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [gather, what, rounds] = &args[..] else {
        panic!("the pull, the way, the rounds");
    };
    let gather: f64 = gather.parse().expect("a number");
    let rounds: usize = rounds.parse().expect("a number");
    assert!(gather == 58.0 || gather == 85.0, "58 or 85");
    let fluid = fluid();
    let (sum, lo, inv, dims, nodes) = fluid.trial_parts();
    let c = &fluid.config;
    let scene = Scene {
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
    };
    let double = || Box::new((wide::Law::new(&scene), wide::Body::new()));

    let first = (block(), vec![[0.0; 3]; N]);
    let mut settling = run(Way::Double(double()), &first, gather, 0);
    for _ in 0..600 {
        settling.step(Hand::None, "settling");
    }
    let settled = settling.way.state();

    let way = match what.as_str() {
        "fixed" => Way::Fixed(Box::new(fluid)),
        "double" => Way::Double(double()),
        "single" => Way::Single(Box::new((narrow::Law::new(&scene), narrow::Body::new()))),
        "type" => Way::Type(Box::new(typed(&settled.0, &settled.1))),
        "count" => Way::Counted(double()),
        _ => panic!("no way {what}"),
    };
    let mut s = run(way, &settled, gather, rounds);
    for (group, both) in &mut s.times {
        for (t, name, limits) in both
            .iter_mut()
            .zip([("TIME", [2.0, 16.7]), ("FRAME", [2.5, 16.7])])
            .map(|(t, (name, limits))| (t, name, limits))
        {
            t.sort_by(f64::total_cmp);
            let over = limits.map(|limit| t.iter().filter(|ms| **ms > limit).count());
            println!(
                "{name} {gather} {what} {group} steps {} ms median {:.4} p95 {:.4} p99 {:.4} max {:.4} over_{}_ms {} over_{}_ms {}",
                t.len(),
                t[t.len() / 2],
                t[t.len() * 95 / 100],
                t[t.len() * 99 / 100],
                t[t.len() - 1],
                limits[0],
                over[0],
                limits[1],
                over[1]
            );
        }
    }
    let of =
        |c: usize| s.resting.iter().map(|r| r[c]).sum::<f64>() / s.resting.len() as f64 * 100.0;
    println!(
        "BODY {gather} {what} steps {} rest_middle_cm {:.3} rest_top_cm {:.3} most_pieces {} steps_in_pieces {}",
        s.steps, of(0), of(1), s.pieces, s.torn
    );
    let hash = |h: u64, c: f64| (h ^ c.to_bits()).wrapping_mul(0x0000_0100_0000_01B3);
    let (x, v) = s.way.state();
    let end = x
        .iter()
        .chain(&v)
        .flatten()
        .fold(0xcbf2_9ce4_8422_2325, |h, c| hash(h, *c));
    let mut lists = String::new();
    if let Way::Double(b) | Way::Counted(b) = &s.way {
        lists = format!(" lists {}", b.1.lists());
    }
    println!("END {gather} {what} {end:016x}{lists}");
    if let Way::Counted(_) = s.way {
        println!("COUNT {gather} pairs {} missed {}", s.pairs, s.missed);
        assert!(s.pairs > 0 && s.missed == 0, "pairs missed");
        let wrong = Box::new((wide::Law::new(&scene).stale(), wide::Body::new()));
        let s = run(Way::Counted(wrong), &settled, gather, rounds);
        println!("PLANT {gather} pairs {} missed {}", s.pairs, s.missed);
        assert!(s.missed > 0, "the count is blind");
    }
}
